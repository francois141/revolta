//! Revolta's specification language: `.rvspec` source to one symbolic expression per
//! output element. Each stage is a function of the one before:
//!
//! - [`syntax::parse`]: source to a syntax tree.
//! - [`resolve`]: names, shapes and tensor-level sugar to a [`Spec`] of per-element
//!   formulas.
//! - [`instantiate`]: a value for every dim and index tensor.
//! - [`unfold`]: every output element as a `revolta_expr` expression.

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
