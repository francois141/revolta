//! The pipeline's two entry points, each calling the stages in order, and the kernel they
//! return. `verify_race` executes the kernel by its ISA's frontend, checks its event graph and
//! lowers its outputs, failing with `GraphCheck` unless every check passes; `verify_kernel`
//! goes on to a backend, failing with `Equivalence` unless it solves the outputs against the
//! spec.

use std::fmt;
use std::time::Duration;

use revolta_common::launch::LaunchFile;
use revolta_common::logging::info;
use revolta_common::timing::timed;
use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;
use revolta_graph::{EventGraph, GraphConclusion, GraphReport, check_graph};

use crate::backend::{Backend, NotProved};
use crate::error::PipelineError;
use crate::frontend::Isa;
use crate::input::{KernelInput, SpecInput, read};
use crate::spec::Spec;

/// A kernel run by its ISA's frontend, its outputs lowered and its graph checked.
pub struct AnalyzedKernel {
    pub isa: Isa,

    /// The kernel file's text, which the run's source spans index.
    pub source: String,

    pub run: KernelRun,
}

/// One kernel's execution after the shared steps: its outputs lowered as the backend reads
/// them, its event graph and the graph checks' report on it.
pub struct KernelRun {
    /// The written output elements, or why the run has none.
    pub outputs: Result<SymbolicOutputs, String>,

    /// Partial when the run aborted.
    pub graph: EventGraph,

    /// The graph branch's report on `graph`.
    pub report: GraphReport,

    pub times: StageTimes,
}

/// A kernel's stages before a backend. `execute` includes lowering to the frontend's IR: PTX's
/// `analyze` lowers and runs in one call, so the other frontends count their lowering there too.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageTimes {
    /// Source text to the frontend's AST.
    pub parse: Duration,

    /// IR lowering and symbolic execution, recording the event graph.
    pub execute: Duration,

    /// The graph branch's checks.
    pub graph: Duration,

    /// Lifting the written outputs to the simplified expressions the solvers decide.
    pub lift: Duration,
}

/// A kernel whose graph every check passed, and the backend's solution of it against a spec.
pub struct KernelVerification<S> {
    pub kernel: AnalyzedKernel,
    pub solution: S,

    /// The backend's wall time, with the shared steps around it.
    pub solve_time: Duration,
}

/// The kernel executed, its outputs lowered for display and its event graph checked; no spec
/// is read.
pub fn verify_race(input: &KernelInput) -> Result<AnalyzedKernel, PipelineError> {
    let launch = input.launch.load()?;

    execute_and_check(input, &launch, Lowering::Folded)
}

/// `verify_race`, then the outputs against `spec` by `backend`. The spec is read before the
/// kernel runs, so a spec that does not load costs no execution.
pub fn verify_kernel<B: Backend>(
    input: &KernelInput,
    spec: &SpecInput,
    backend: &B,
) -> Result<KernelVerification<B::Solution>, PipelineError> {
    
    let launch = input.launch.load()?;
    let spec = spec.load(&launch)?;
    let mut kernel = execute_and_check(input, &launch, B::LOWERING)?;

    let (solved, solve_time) = timed(|| solve(&mut kernel.run.outputs, &spec, backend));

    match solved {
        Ok(solution) => Ok(KernelVerification {
            kernel,
            solution,
            solve_time,
        }),
        Err(verdict) => Err(PipelineError::Equivalence {
            kernel: Box::new(kernel),
            verdict,
        }),
    }
}

/// Execute, check the graph, lower the outputs as `lowering` says: `GraphCheck` unless the
/// trace completed and every check passed on it.
fn execute_and_check(
    input: &KernelInput,
    launch: &LaunchFile,
    lowering: Lowering,
) -> Result<AnalyzedKernel, PipelineError> {
    let path = &input.path;
    let isa = Isa::of_path(path).ok_or_else(|| PipelineError::NotAKernelFile(path.clone()))?;
    let source = read(path)?;

    let kernel = input.kernel.as_deref().or(launch.kernel.as_deref());
    let execution = isa
        .execute(&source, kernel, &launch.config)
        .map_err(|error| PipelineError::frontend(path, &source, error))?;

    let graph: EventGraph = execution.graph;
    let events = graph.events().len();
    info!(
        "[analysis] event graph extracted: {events} events, trace {}",
        graph.terminal()
    );

    let (report, graph_time) = timed(|| check_graph(&graph));
    info!("[graph] checks done in {:.3}s", graph_time.as_secs_f64());

    let (outputs, lift) = timed(|| match execution.outputs {
        Ok(full) => full.lower_as(lowering).map_err(|why| why.to_string()),
        Err(why) => Err(why),
    });

    let verified = report.conclusion() == GraphConclusion::Verified;
    let times = StageTimes {
        parse: execution.parse,
        execute: execution.execute,
        graph: graph_time,
        lift,
    };
    let run = KernelRun {
        outputs,
        graph,
        report,
        times,
    };
    let kernel = AnalyzedKernel { isa, source, run };

    match verified {
        true => Ok(kernel),
        false => Err(PipelineError::GraphCheck(Box::new(kernel))),
    }
}

/// The steps around every backend: the kernel must write exactly the spec's elements, checked
/// on every element so that a backend's sampled prefix cannot hide an unwritten one.
fn solve<B: Backend>(
    outputs: &mut Result<SymbolicOutputs, String>,
    spec: &Spec,
    backend: &B,
) -> Result<B::Solution, NotProved> {
    let kernel = outputs.as_mut().map_err(|why| NotProved::Failed {
        reason: format!("kernel: {why}"),
    })?;

    spec.same_indices(kernel)?;

    backend.solve(kernel, spec)
}

impl fmt::Debug for AnalyzedKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} kernel", self.isa)
    }
}
