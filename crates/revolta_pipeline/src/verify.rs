//! Pipeline entry points for input loading, frontend execution, graph checks, and solving.

use std::collections::HashMap;
use std::path::PathBuf;

use revolta_common::launch::LaunchFile;
use revolta_common::logging::info;
use revolta_common::timing::timed;
use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;
use revolta_graph::{EventGraph, GraphConclusion, check_graph};

use crate::backend::{
    Backend, CanonicalBackend, CanonicalSolution, LeanBackend, LeanSolution, NotProved,
};
use crate::error::PipelineError;
use crate::frontend::Isa;
use crate::input::{KernelInput, ResolvedSpec, SpecInput, read_file, read_file_if_exists};
use crate::result::{AnalyzedKernel, KernelVerification, StageTimes};
use crate::spec::{IndexCheckError, Spec, SpecBuildError};

/// Check a kernel for data races and synchronization errors without a spec.
pub fn verify_race(kernel_input: &KernelInput) -> Result<AnalyzedKernel, PipelineError> {
    let launch = kernel_input.launch_source.load()?;
    execute_and_check_graph(kernel_input, &launch, Lowering::Folded)
}

pub fn verify_kernel_canonical(
    kernel_input: &KernelInput,
    spec_input: &SpecInput,
    backend: &CanonicalBackend,
) -> Result<KernelVerification<CanonicalSolution>, PipelineError> {
    verify_kernel(kernel_input, spec_input, backend)
}

pub fn verify_kernel_lean(
    kernel_input: &KernelInput,
    spec_input: &SpecInput,
    backend: &LeanBackend,
) -> Result<KernelVerification<LeanSolution>, PipelineError> {
    verify_kernel(kernel_input, spec_input, backend)
}

fn verify_kernel<B: Backend>(
    kernel_input: &KernelInput,
    spec_input: &SpecInput,
    backend: &B,
) -> Result<KernelVerification<B::Solution>, PipelineError> {
    let launch = kernel_input.launch_source.load()?;

    // Load the spec first so an invalid spec fails before running the kernel.
    let spec = load_spec(spec_input, &launch)?;
    let mut analyzed_kernel = execute_and_check_graph(kernel_input, &launch, B::LOWERING)?;

    let (solve_result, solve_time) =
        timed(|| solve_against_spec(&mut analyzed_kernel.outputs, &spec, backend));

    match solve_result {
        Ok(solution) => Ok(KernelVerification {
            kernel: analyzed_kernel,
            solution,
            solve_time,
        }),
        Err(verdict) => Err(PipelineError::EquivalenceFailed {
            kernel: Box::new(analyzed_kernel),
            verdict,
        }),
    }
}

fn load_spec(spec_input: &SpecInput, launch: &LaunchFile) -> Result<Spec, PipelineError> {
    match spec_input.resolve(launch)? {
        ResolvedSpec::File {
            spec_text,
            spec_path,
            dims,
        } => parse_spec_file(&spec_text, spec_path, &dims),
        ResolvedSpec::TextOrPath { spec_arg, dims } => {
            // Try parsing as inline spec text first to avoid unnecessary disk lookups.
            match Spec::parse_and_instantiate_spec(&spec_arg, &dims) {
                Ok(spec) => Ok(spec),
                Err(SpecBuildError::Invalid(invalid)) => Err(PipelineError::InvalidSpec(invalid)),
                Err(SpecBuildError::Parse { message, span }) => {
                    // Fall back to treating `spec_arg` as a `.spec` file path on disk.
                    if let Some(file_text) = read_file_if_exists(&spec_arg)? {
                        return parse_spec_file(&file_text, PathBuf::from(&spec_arg), &dims);
                    }

                    let note = format!(
                        "'{spec_arg}' is not an existing file, so it was parsed as spec text"
                    );
                    Err(PipelineError::from_parse_error(
                        "spec parse error",
                        Some(message),
                        None,
                        &spec_arg,
                        span,
                        Some(note),
                    ))
                }
            }
        }
    }
}

fn parse_spec_file(
    spec_text: &str,
    spec_path: PathBuf,
    dims: &HashMap<String, u64>,
) -> Result<Spec, PipelineError> {
    Spec::parse_and_instantiate_spec(spec_text, dims).map_err(|err| match err {
        SpecBuildError::Parse { message, span } => PipelineError::from_parse_error(
            "spec parse error",
            Some(message),
            Some(spec_path),
            spec_text,
            span,
            None,
        ),
        SpecBuildError::Invalid(invalid) => PipelineError::InvalidSpec(invalid),
    })
}

fn execute_and_check_graph(
    kernel_input: &KernelInput,
    launch: &LaunchFile,
    lowering: Lowering,
) -> Result<AnalyzedKernel, PipelineError> {
    let kernel_path = &kernel_input.kernel_path;
    let isa = Isa::of_path(kernel_path)
        .ok_or_else(|| PipelineError::NotAKernelFile(kernel_path.clone()))?;
    let kernel_source = read_file(kernel_path)?;

    let kernel_name = kernel_input
        .kernel_name
        .as_deref()
        .or(launch.kernel.as_deref());
    let execution = isa
        .execute(&kernel_source, kernel_name, &launch.config)
        .map_err(|err| PipelineError::from_frontend_error(kernel_path, &kernel_source, err))?;

    let graph: EventGraph = execution.graph;
    info!(
        "[analysis] event graph extracted: {} events, trace {}",
        graph.events().len(),
        graph.terminal()
    );

    let (graph_report, graph_time) = timed(|| check_graph(&graph));
    info!("[graph] checks done in {:.3}s", graph_time.as_secs_f64());

    let (outputs, lift_time) = timed(|| match execution.outputs {
        Ok(full_outputs) => full_outputs
            .lower_as(lowering)
            .map_err(|err| err.to_string()),
        Err(reason) => Err(reason),
    });

    let graph_verified = graph_report.conclusion() == GraphConclusion::Verified;
    let stage_times = StageTimes {
        parse: execution.parse,
        execute: execution.execute,
        graph: graph_time,
        lift: lift_time,
    };
    let analyzed_kernel = AnalyzedKernel {
        isa,
        source: kernel_source,
        outputs,
        graph,
        graph_report,
        stage_times,
    };

    if graph_verified {
        Ok(analyzed_kernel)
    } else {
        Err(PipelineError::GraphCheckFailed(Box::new(analyzed_kernel)))
    }
}

fn solve_against_spec<B: Backend>(
    outputs: &mut Result<SymbolicOutputs, String>,
    spec: &Spec,
    backend: &B,
) -> Result<B::Solution, NotProved> {
    let kernel_outputs = outputs.as_mut().map_err(|reason| NotProved::Failed {
        reason: format!("kernel: {reason}"),
    })?;

    // Check the full output-index footprint first so sampling cannot hide missing writes.
    spec.verify_output_indices(kernel_outputs)
        .map_err(|err| match err {
            IndexCheckError::Footprint(reason) => NotProved::Failed { reason },
            IndexCheckError::Mismatch {
                array,
                unwritten,
                unexpected,
            } => NotProved::IndexSetMismatch {
                array,
                unwritten,
                unexpected,
            },
        })?;

    backend.solve(kernel_outputs, spec)
}
