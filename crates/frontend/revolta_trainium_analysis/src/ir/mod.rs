//! The lowered kernel between lowering and execution: a set of tensors, each
//! with its memory and shape, and the instructions over them.

mod activation;
mod arith;
mod compare;
mod instr;
mod kernel;
mod scalar;
mod tensor;

pub use crate::frontend::ast::{
    CoreId, LoopId, LoopIteration, LoopKind, NoReorderId, Origin, Reordering, RowBase,
};
pub use activation::ActivationFunc;
pub use arith::{ArithOp, ElementOp, IntegerOp, LogicalOp};
pub use compare::Comparison;
pub use instr::{
    Accumulation, Copied, CopySource, Descriptors, DynamicRows, InstrId, LoweredInstr, MatmulPass,
    Mover, Order, OutOfBounds, Reduction, Sign,
};
pub use kernel::LoweredKernel;
pub use scalar::{ScalarOperand, ScalarStep};
pub use tensor::{
    Address, Index, Initial, Layout, Memory, Selection, Shape, Tensor, TensorId, TensorRegion,
};
