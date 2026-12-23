//! An instance unfolded into one expression per output element, built with the same
//! [`ExprArena`](revolta_expr::symbolic_full::ExprArena) constructors the kernel
//! interpreters use, so a kernel checks against its spec as against a second kernel.

mod evaluator;
mod footprint;
mod integers;

use revolta_expr::FullOutputs;

use crate::core::TensorName;
use crate::error::{Context, ErrorKind, SpecError};
use crate::instantiate::Instance;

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

            let within = |e: SpecError| {
                let (tensor, index) = (tensor.clone(), index.clone());
                e.within(Context::Element { tensor, index })
            };
            let value = evaluator.element(tensor, &index).map_err(within)?;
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
