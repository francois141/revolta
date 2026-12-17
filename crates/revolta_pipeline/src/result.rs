//! Result types returned by race verification and solver backends.

use std::fmt;
use std::time::Duration;

use revolta_expr::SymbolicOutputs;
use revolta_graph::{EventGraph, GraphReport};

use crate::frontend::Isa;

pub struct AnalyzedKernel {
    pub isa: Isa,

    /// Original kernel source text, used to map event spans back to source lines.
    pub source: String,

    pub outputs: Result<SymbolicOutputs, String>,

    /// Event graph recorded during execution (only a prefix if execution aborted).
    pub graph: EventGraph,

    pub graph_report: GraphReport,
    pub stage_times: StageTimes,
}

/// Time spent in each stage before solving (`execute` includes frontend IR lowering).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageTimes {
    pub parse: Duration,
    pub execute: Duration,
    pub graph: Duration,
    pub lift: Duration,
}

pub struct KernelVerification<S> {
    pub kernel: AnalyzedKernel,
    pub solution: S,
    pub solve_time: Duration,
}

impl fmt::Debug for AnalyzedKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} kernel", self.isa)
    }
}
