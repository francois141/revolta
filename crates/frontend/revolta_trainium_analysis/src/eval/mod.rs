//! Symbolic execution of NKI instructions.

mod alias;
mod error;
mod footprint;
mod interp;
mod record;
mod renew;
mod tensor;

pub use error::EvalError;
pub use footprint::{
    Access, Location, Mode, PARTITION_STRIDE, Reducer, footprints, footprints_resolving,
};
pub use interp::{DynamicAccesses, evaluate, evaluate_resolving, evaluate_sharing_aliases};
pub use record::{
    Execution, NoReorder, OrderingPolicy, OutOfBandDmas, PlacedTiles, Reductions, WriteAfterWrite,
    record_graph,
};
