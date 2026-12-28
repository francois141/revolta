//! Revolta's specification language: `.rvspec` source to one symbolic expression per output
//! element, in stages: [`syntax::parse`] to a syntax tree, [`resolve`] to per-element formulas,
//! [`instantiate`] at concrete sizes, and [`unfold`] into `revolta_expr` expressions.

pub mod core;
pub mod error;
pub mod instantiate;
mod limits;
mod resolve;
pub mod syntax;
pub mod unfold;

use std::collections::HashMap;

use revolta_expr::FullOutputs;

pub use crate::core::{Spec, TensorName};
pub use crate::error::{ErrorKind, SpecError};
pub use crate::instantiate::{Instance, instantiate};
pub use crate::resolve::resolve;
pub use crate::unfold::{Sample, footprint, unfold};

/// The resolved spec of `source`, ready to instantiate at any sizes.
pub fn compile(source: &str) -> Result<Spec, SpecError> {
    resolve(&syntax::parse(source)?)
}

/// Every output element of the spec `source`, with each dim valued from `dims` and each
/// index tensor's integers, row-major, from `indices`.
pub fn extract_expressions(
    source: &str,
    dims: &HashMap<String, u64>,
    indices: &HashMap<String, Vec<i64>>,
) -> Result<FullOutputs, SpecError> {
    let spec = compile(source)?;
    let instance = instantiate(&spec, dims, indices)?;
    unfold(&instance, Sample::All)
}
