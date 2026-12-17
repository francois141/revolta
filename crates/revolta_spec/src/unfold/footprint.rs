//! Which elements of each output the kernel must write, decided without building values.

use crate::core::{Comparison, SpecExpr, TensorName};
use crate::error::SpecError;
use crate::instantiate::Instance;

use super::evaluator::{Bindings, integer};

/// The flat indices each output writes: every element of its shape but those whose value
/// is `unwritten`, as `where`s on integer values decide.
pub fn footprint(instance: &Instance) -> Result<Vec<(TensorName, Vec<u64>)>, SpecError> {
    let mut footprint = Vec::with_capacity(instance.outputs.len());

    for tensor in &instance.outputs {
        let definition = &instance.definitions[tensor];
        let shape = &instance.tensors[tensor].shape;

        let mut written = Vec::new();
        for (flat, index) in shape.indices().enumerate() {
            let bindings = definition.vars.iter().cloned().zip(index).collect();
            if writes(instance, &definition.body, &bindings)? {
                written.push(flat as u64);
            }
        }
        footprint.push((tensor.clone(), written));
    }

    Ok(footprint)
}

fn writes(instance: &Instance, expr: &SpecExpr, bindings: &Bindings) -> Result<bool, SpecError> {
    let SpecExpr::Where(select) = expr else {
        return Ok(!matches!(expr, SpecExpr::Unwritten));
    };

    let condition = &select.condition;
    let (Some(lhs), Some(rhs)) = (
        integer_value(instance, &condition.lhs, bindings)?,
        integer_value(instance, &condition.rhs, bindings)?,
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
    writes(instance, taken, bindings)
}

fn integer_value(
    instance: &Instance,
    expr: &SpecExpr,
    bindings: &Bindings,
) -> Result<Option<i64>, SpecError> {
    match expr {
        SpecExpr::Int(value) => Ok(Some(*value)),
        SpecExpr::Integer(index) => integer(instance, index, bindings).map(Some),
        _ => Ok(None),
    }
}
