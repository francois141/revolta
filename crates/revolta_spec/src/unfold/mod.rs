//! An instance unfolded into one expression per output element, built with the same
//! [`ExprArena`](revolta_expr::symbolic_full::ExprArena) constructors the kernel
//! interpreters use, so a kernel checks against its spec as against a second kernel.

mod evaluator;
mod footprint;
mod integers;

use revolta_expr::FullOutputs;

use crate::core::TensorName;
use crate::error::{Context, ErrorKind, SpecError};
use crate::instantiate::{Instance, Shape};

pub use footprint::footprint;

use evaluator::Evaluator;

/// Which elements of each output to unfold. Sample a kernel's outputs the same way, so
/// their indices pair up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sample {
    All,
    /// The first `n` written elements in row-major order.
    First(u64),
}

/// The sampled elements of every output of `instance`, over one shared arena so that
/// repeated reads share identity.
pub fn unfold(instance: &Instance, sample: Sample) -> Result<FullOutputs, SpecError> {
    let mut evaluator = Evaluator::new(instance);
    let mut outputs = Vec::with_capacity(instance.outputs.len());

    for tensor in &instance.outputs {
        let shape = &instance.tensors[tensor].shape;
        let limit = match sample {
            Sample::All => shape.size(),
            Sample::First(n) => shape.size().min(n),
        };

        let mut elements = Vec::with_capacity(limit as usize);
        for (flat, index) in shape.indices().enumerate() {
            if elements.len() as u64 == limit {
                break;
            }

            let value = evaluator
                .element(tensor, &index)
                .map_err(|e| at_element(e, tensor, &index))?;
            if !evaluator.arena().is_undefined(value) {
                elements.push((flat as u64, value));
            }
        }
        outputs.push((tensor.0.clone(), elements));
    }

    let arena = evaluator.into_arena();
    let dependence = arena.undefined_dependence();
    for (tensor, elements) in &outputs {
        if let Some(&(index, _)) = elements.iter().find(|&&(_, value)| dependence[value]) {
            let tensor = TensorName(tensor.clone());
            return Err(ErrorKind::UnwrittenInExpression { tensor, index }.into());
        }
    }

    Ok(FullOutputs { arena, outputs })
}

/// `error`, located at `tensor[index]` unless it is located already.
fn at_element(error: SpecError, tensor: &TensorName, index: &[i64]) -> SpecError {
    error.within(Context::Element {
        tensor: tensor.clone(),
        index: index.to_vec(),
    })
}

/// The error of reading a declared tensor at an `index` outside its shape.
fn outside_shape(tensor: &TensorName, index: &[i64], shape: &Shape) -> SpecError {
    let extents = shape.extents().iter().copied().map(Some).collect();
    out_of_bounds(tensor, index, extents)
}

/// Checks that `index` lies within a defined tensor's known extents.
fn within_definition(
    instance: &Instance,
    tensor: &TensorName,
    index: &[i64],
) -> Result<(), SpecError> {
    let extents = &instance.defined_extents[tensor];
    let inside = index
        .iter()
        .zip(extents)
        .all(|(&i, extent)| extent.is_none_or(|extent| u64::try_from(i).is_ok_and(|i| i < extent)));

    if inside {
        Ok(())
    } else {
        Err(out_of_bounds(tensor, index, extents.clone()))
    }
}

fn out_of_bounds(tensor: &TensorName, index: &[i64], shape: Vec<Option<u64>>) -> SpecError {
    ErrorKind::IndexOutOfBounds {
        tensor: tensor.clone(),
        index: index.to_vec(),
        shape,
    }
    .into()
}
