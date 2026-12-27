//! Trainium kernel analysis for Revolta: NKI kernels, parsed (`frontend`),
//! lowered (`lower`, `ir`) and symbolically executed (`eval`).

pub mod frontend;

mod eval;
mod ir;
mod launch;
mod lower;

pub use eval::{
    Access, DynamicAccesses, EvalError, Execution, Location, Mode, NoReorder, OrderingPolicy,
    OutOfBandDmas, PARTITION_STRIDE, PlacedTiles, Reducer, Reductions, WriteAfterWrite, evaluate,
    evaluate_resolving, evaluate_sharing_aliases, footprints, footprints_resolving, record_graph,
};
pub use ir::{
    ActivationFunc, ArithOp, CoreId, Descriptors, ElementOp, Index, Initial, InstrId, IntegerOp,
    LoopId, LoopIteration, LoopKind, LoweredInstr, LoweredKernel, Memory, Mover, NoReorderId,
    Origin, Reordering, ScalarOperand, ScalarStep, Shape, Tensor, TensorId, TensorRegion,
};
pub use launch::{LoadError, TraceSource, TrainiumAnalysisConfig};
pub use lower::{LowerError, PatternProblem, StatementError, lower_kernel};
