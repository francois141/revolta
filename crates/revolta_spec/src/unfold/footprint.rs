//! Which elements of each output the kernel must write, decided without building values.

use crate::core::{Comparison, SpecExpr, TensorName};
use crate::error::{Context, SpecError};
use crate::instantiate::Instance;

use super::evaluator::Bindings;
use super::integers::Integers;

/// The flat indices each output writes: every element of its shape but those whose value
/// is `unwritten`, as `where`s on integer values decide.
pub fn footprint(instance: &Instance) -> Result<Vec<(TensorName, Vec<u64>)>, SpecError> {
    let mut footprint = Vec::with_capacity(instance.outputs.len());
    let mut integers = Integers::new(instance);

    for tensor in &instance.outputs {
        let definition = &instance.definitions[tensor];
        let shape = &instance.tensors[tensor].shape;

        let mut written = Vec::new();
        for (flat, index) in shape.indices().enumerate() {
            let bindings = definition
                .vars
                .iter()
                .cloned()
                .zip(index.iter().copied())
                .collect();
            let within = |e: SpecError| {
                let (tensor, index) = (tensor.clone(), index.clone());
                e.within(Context::Element { tensor, index })
            };
            if writes(&mut integers, &definition.body, &bindings).map_err(within)? {
                written.push(flat as u64);
            }
        }
        footprint.push((tensor.clone(), written));
    }

    Ok(footprint)
}

fn writes(
    integers: &mut Integers,
    expr: &SpecExpr,
    bindings: &Bindings,
) -> Result<bool, SpecError> {
    let SpecExpr::Where(select) = expr else {
        return Ok(!matches!(expr, SpecExpr::Unwritten));
    };

    let condition = &select.condition;
    let (Some(lhs), Some(rhs)) = (
        integers.of_value(&condition.lhs, bindings)?,
        integers.of_value(&condition.rhs, bindings)?,
    ) else {
        return Ok(true);
    };

    let holds = match condition.op {
        Comparison::Greater => lhs > rhs,
        Comparison::GreaterEq => lhs >= rhs,
        Comparison::Less => lhs < rhs,
        Comparison::LessEq => lhs <= rhs,
        Comparison::Equal => lhs == rhs,
        Comparison::NotEqual => lhs != rhs,
    };
    let taken = if holds {
        &select.then
    } else {
        &select.otherwise
    };
    writes(integers, taken, bindings)
}
