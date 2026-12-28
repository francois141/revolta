//! Typed expressions kept as written, while tracking when a node simplifies to a constant,
//! operand, or input.

mod build;
mod node;
mod prmt;
mod value;

pub use node::*;
pub use prmt::{ByteTake, PrmtOperand, PrmtSelector, SourceByte};

pub(crate) use node::FloatSignMask;
