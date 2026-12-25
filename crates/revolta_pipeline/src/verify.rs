//! Pipeline entry points for frontend execution, graph checks, and solving.

use std::collections::BTreeSet;

use revolta_common::launch::LaunchFile;
use revolta_common::logging::info;
use revolta_common::timing::timed;
use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;
use revolta_graph::{EventGraph, GraphConclusion, check_graph};

use crate::backend::{
    Backend, CanonicalBackend, CanonicalCoverage, CanonicalSolution, LeanBackend, LeanSolution,
    check_equivalence,
};
use crate::error::{EquivalenceFailure, PipelineError};
use crate::input::{KernelInput, SpecInput};
use crate::result::{AnalyzedKernel, KernelVerification, StageTimes};
use crate::spec::Spec;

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

/// Check that a kernel writes the same elements as `reference_input`'s kernel, with equal values.
/// Both must pass the graph checks; inputs and outputs correspond by name.
pub fn verify_against_kernel(
    kernel_input: &KernelInput,
    reference_input: &KernelInput,
    backend: &CanonicalBackend,
) -> Result<KernelVerification<CanonicalCoverage>, PipelineError> {
    let reference =
        verify_race(reference_input).map_err(|error| PipelineError::Reference(Box::new(error)))?;
    let kernel = verify_race(kernel_input)?;

    let (verdict, solve_time) = timed(|| compare_outputs(&reference, &kernel, backend));

    match verdict {
        Ok(solution) => Ok(KernelVerification {
            kernel,
            solution,
            solve_time,
        }),
        Err(cause) => Err(PipelineError::KernelsDiffer {
            kernel: Box::new(kernel),
            cause,
        }),
    }
}

fn compare_outputs(
    reference: &AnalyzedKernel,
    kernel: &AnalyzedKernel,
    backend: &CanonicalBackend,
) -> Result<CanonicalCoverage, EquivalenceFailure> {
    let reference = reference
        .outputs
        .as_ref()
        .map_err(|reason| EquivalenceFailure::OutputsUnavailable(format!("reference: {reason}")))?;
    let kernel = kernel
        .outputs
        .as_ref()
        .map_err(|reason| EquivalenceFailure::OutputsUnavailable(reason.clone()))?;

    let arrays: BTreeSet<String> = [reference, kernel]
        .iter()
        .flat_map(|outputs| &outputs.outputs)
        .filter(|(_, elements)| !elements.is_empty())
        .map(|(array, _)| array.clone())
        .collect();
    let arrays: Vec<String> = arrays.into_iter().collect();
    if arrays.is_empty() {
        return Err(EquivalenceFailure::OutputsUnavailable(
            "neither kernel writes an output".into(),
        ));
    }

    for array in &arrays {
        let [expected, written] =
            [reference, kernel].map(|outputs| written_indices(outputs, array));
        if expected != written {
            return Err(EquivalenceFailure::IndexSetMismatch {
                array: array.clone(),
                unwritten: expected.difference(&written).copied().collect(),
                unexpected: written.difference(&expected).copied().collect(),
            });
        }
    }

    check_equivalence(reference, kernel, &arrays, &backend.options)
        .map_err(EquivalenceFailure::Canonical)
}

fn written_indices(outputs: &SymbolicOutputs, array: &str) -> BTreeSet<u64> {
    outputs
        .outputs
        .iter()
        .filter(|(name, _)| name == array)
        .flat_map(|(_, elements)| elements.iter().map(|&(index, _)| index))
        .collect()
}

fn verify_kernel<B>(
    kernel_input: &KernelInput,
    spec_input: &SpecInput,
    backend: &B,
) -> Result<KernelVerification<B::Solution>, PipelineError>
where
    B: Backend,
    B::Error: Into<EquivalenceFailure>,
{
    let launch = kernel_input.launch_source.load()?;

    // Load the spec first so an invalid spec fails before running the kernel.
    let spec = spec_input.load(&launch)?;
    let analyzed_kernel = execute_and_check_graph(kernel_input, &launch, B::LOWERING)?;

    let (solve_result, solve_time) =
        timed(|| solve_against_spec(&analyzed_kernel.outputs, &spec, backend));

    match solve_result {
        Ok(solution) => Ok(KernelVerification {
            kernel: analyzed_kernel,
            solution,
            solve_time,
        }),
        Err(cause) => Err(PipelineError::EquivalenceFailed {
            kernel: Box::new(analyzed_kernel),
            cause,
        }),
    }
}

fn execute_and_check_graph(
    kernel_input: &KernelInput,
    launch: &LaunchFile,
    lowering: Lowering,
) -> Result<AnalyzedKernel, PipelineError> {
    let loaded = kernel_input.load(launch)?;
    let execution = loaded
        .isa
        .execute(
            &loaded.source,
            loaded.kernel_name.as_deref(),
            &launch.config,
        )
        .map_err(|err| {
            PipelineError::from_frontend(&kernel_input.kernel_path, &loaded.source, err)
        })?;

    let graph: EventGraph = execution.graph;
    info!(
        "[analysis] event graph extracted: {} events, trace {}",
        graph.events().len(),
        graph.terminal()
    );

    let (graph_report, graph_time) = timed(|| check_graph(&graph));
    info!("[graph] checks done in {:.3}s", graph_time.as_secs_f64());

    let (outputs, lift_time) = timed(|| match execution.outputs {
        Ok(full_outputs) => full_outputs.lower(lowering).map_err(|err| err.to_string()),
        Err(reason) => Err(reason),
    });

    let stage_times = StageTimes {
        parse: execution.parse,
        execute: execution.execute,
        graph: graph_time,
        lift: lift_time,
    };
    let analyzed_kernel = AnalyzedKernel {
        isa: loaded.isa,
        source: loaded.source,
        outputs,
        graph,
        graph_report,
        stage_times,
    };

    if analyzed_kernel.graph_report.conclusion() == GraphConclusion::Verified {
        Ok(analyzed_kernel)
    } else {
        Err(PipelineError::GraphCheckFailed(Box::new(analyzed_kernel)))
    }
}

fn solve_against_spec<B>(
    outputs: &Result<SymbolicOutputs, String>,
    spec: &Spec,
    backend: &B,
) -> Result<B::Solution, EquivalenceFailure>
where
    B: Backend,
    B::Error: Into<EquivalenceFailure>,
{
    let kernel_outputs = outputs
        .as_ref()
        .map_err(|reason| EquivalenceFailure::OutputsUnavailable(reason.clone()))?;

    // Check the full output-index footprint first so sampling cannot hide missing writes.
    spec.verify_output_indices(kernel_outputs)?;

    backend.solve(kernel_outputs, spec).map_err(Into::into)
}
