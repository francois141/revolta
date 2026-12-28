//! Integer expressions at one element: subscripts, range bounds and conditions on
//! indices, each element of an integer intermediate computed once.

use std::collections::HashMap;

use crate::core::{Bindings, IndexExpr, Select, SpecExpr, TensorName};
use crate::error::SpecError;
use crate::instantiate::Instance;

use super::{outside_shape, within_definition};

pub(super) struct Integers<'a> {
    instance: &'a Instance,
    elements: HashMap<(TensorName, Vec<i64>), i64>,
}

impl<'a> Integers<'a> {
    pub(super) fn new(instance: &'a Instance) -> Self {
        Self {
            instance,
            elements: HashMap::new(),
        }
    }

    /// The branch a `where` takes, when its condition compares integers; such a where is
    /// decided while unfolding, so the branch it does not take may read past a tensor.
    pub(super) fn taken<'s>(
        &mut self,
        select: &'s Select,
        bindings: &Bindings,
    ) -> Result<Option<&'s SpecExpr>, SpecError> {
        let condition = &select.condition;
        let (Some(lhs), Some(rhs)) = (
            self.of_value(&condition.lhs, bindings)?,
            self.of_value(&condition.rhs, bindings)?,
        ) else {
            return Ok(None);
        };

        if condition.op.holds(lhs, rhs) {
            Ok(Some(&select.then))
        } else {
            Ok(Some(&select.otherwise))
        }
    }

    /// The value of `expr` when it is an integer.
    fn of_value(&mut self, expr: &SpecExpr, bindings: &Bindings) -> Result<Option<i64>, SpecError> {
        match expr {
            SpecExpr::Int(value) => Ok(Some(*value)),
            SpecExpr::Integer(index) => self.value(index, bindings).map(Some),
            _ => Ok(None),
        }
    }

    /// The value of an integer expression under `bindings`.
    pub(super) fn value(
        &mut self,
        expr: &IndexExpr,
        bindings: &Bindings,
    ) -> Result<i64, SpecError> {
        match expr {
            IndexExpr::Int(value) => Ok(*value),
            IndexExpr::Var(var) => Ok(bindings[var]),
            IndexExpr::Dim(dim) => Ok(self.instance.dims[dim]),
            IndexExpr::Read { tensor, indices } => {
                let index = indices
                    .iter()
                    .map(|i| self.value(i, bindings))
                    .collect::<Result<Vec<_>, _>>()?;
                self.element(tensor, &index)
            }
            IndexExpr::Binary(op, left, right) => {
                let (left, right) = (self.value(left, bindings)?, self.value(right, bindings)?);
                Ok(op.apply(left, right)?)
            }
        }
    }

    /// An element of an index tensor, or of an intermediate computed from index tensors.
    fn element(&mut self, tensor: &TensorName, index: &[i64]) -> Result<i64, SpecError> {
        let instance = self.instance;
        if let Some(values) = instance.indices.get(tensor) {
            let shape = &instance.tensors[tensor].shape;
            let flat = shape
                .flatten(index)
                .ok_or_else(|| outside_shape(tensor, index, shape))?;
            return Ok(values[flat as usize]);
        }

        let key = (tensor.clone(), index.to_vec());
        if let Some(&value) = self.elements.get(&key) {
            return Ok(value);
        }

        within_definition(instance, tensor, index)?;
        let definition = &instance.definitions[tensor];
        let SpecExpr::Integer(body) = &definition.body else {
            unreachable!("resolve reads only integer definitions in subscripts")
        };
        let value = self.value(body, &definition.bindings(index))?;

        self.elements.insert(key, value);
        Ok(value)
    }
}
