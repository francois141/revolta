//! Evaluating the resolved expressions of one instance into arena nodes.

use std::collections::{BTreeSet, HashMap};

use revolta_expr::symbolic_full::{ExprArena, ExprId, StringId, Type, Width};

use crate::core::{
    BinaryOp, Bindings, Comparison, IndexExpr, IndexVar, Padding, ReduceOp, Reduction, Select,
    SpecExpr, TensorName, UnaryOp,
};
use crate::error::{ErrorKind, SpecError};
use crate::instantiate::Instance;

use super::integers::Integers;
use super::{outside_shape, within_definition};

/// Every bitwise operation of a spec is on 32-bit words.
const WORD: Type = Type::Bits(Width(32));

/// A reduction's site, with the values of the variables it reads, so that a reduction
/// over a row is built once per row rather than once per element. The evaluator borrows
/// the instance throughout, so a reduction's address identifies its site.
type ReductionKey = (usize, Vec<(IndexVar, i64)>);

pub(super) struct Evaluator<'a> {
    instance: &'a Instance,
    integers: Integers<'a>,
    arena: ExprArena,
    tensor_ids: HashMap<TensorName, StringId>,
    elements: HashMap<(TensorName, Vec<i64>), ExprId>,
    reductions: HashMap<ReductionKey, ExprId>,
    free_vars: HashMap<usize, Vec<IndexVar>>,
}

impl<'a> Evaluator<'a> {
    pub(super) fn new(instance: &'a Instance) -> Self {
        Self {
            instance,
            integers: Integers::new(instance),
            arena: ExprArena::new(),
            tensor_ids: HashMap::new(),
            elements: HashMap::new(),
            reductions: HashMap::new(),
            free_vars: HashMap::new(),
        }
    }

    pub(super) fn arena(&self) -> &ExprArena {
        &self.arena
    }

    pub(super) fn into_arena(self) -> ExprArena {
        self.arena
    }

    /// The value of `tensor[index]`, a tensor the spec defines, built once.
    pub(super) fn element(
        &mut self,
        tensor: &TensorName,
        index: &[i64],
    ) -> Result<ExprId, SpecError> {
        let key = (tensor.clone(), index.to_vec());
        if let Some(&value) = self.elements.get(&key) {
            return Ok(value);
        }

        let definition = &self.instance.definitions[tensor];
        let value = self.value(&definition.body, &definition.bindings(index))?;

        self.elements.insert(key, value);
        Ok(value)
    }

    pub(super) fn value(
        &mut self,
        expr: &SpecExpr,
        bindings: &Bindings,
    ) -> Result<ExprId, SpecError> {
        match expr {
            SpecExpr::Int(value) => Ok(self.arena.int(*value)),
            SpecExpr::Real(value) => Ok(self.arena.float_from_f64(*value)?),
            SpecExpr::Param(name) => Ok(self.arena.param_symbol(name.0.clone())),
            SpecExpr::Integer(expr) => {
                let value = self.integers.value(expr, bindings)?;
                Ok(self.arena.int(value))
            }
            SpecExpr::Read { tensor, indices } => self.read(tensor, indices, bindings),
            SpecExpr::Unary(op, operand) => {
                let operand = self.value(operand, bindings)?;
                Ok(self.unary(*op, operand))
            }
            SpecExpr::Binary(op, left, right) => {
                let (left, right) = (self.value(left, bindings)?, self.value(right, bindings)?);
                if *op == BinaryOp::Div && self.arena.as_f64(right) == Some(0.0) {
                    return Err(ErrorKind::DivisionByZero.into());
                }
                Ok(self.binary(*op, left, right))
            }
            SpecExpr::Reduce(reduction) => self.reduce(reduction, bindings),
            SpecExpr::Where(select) => self.select(select, bindings),
            SpecExpr::Unwritten => Ok(self.arena.undefined()),
        }
    }

    fn read(
        &mut self,
        tensor: &TensorName,
        indices: &[IndexExpr],
        bindings: &Bindings,
    ) -> Result<ExprId, SpecError> {
        let index = indices
            .iter()
            .map(|i| self.integers.value(i, bindings))
            .collect::<Result<Vec<_>, _>>()?;

        if self.instance.definitions.contains_key(tensor) {
            within_definition(self.instance, tensor, &index)?;
            return self.element(tensor, &index);
        }

        let declared = &self.instance.tensors[tensor];
        match declared.shape.flatten(&index) {
            Some(flat) => {
                let id = self.tensor_id(tensor);
                Ok(self.arena.input_element(id, flat))
            }
            None if declared.padding() == Padding::Zero => Ok(self.arena.int(0)),
            None => Err(outside_shape(tensor, &index, &declared.shape)),
        }
    }

    fn tensor_id(&mut self, tensor: &TensorName) -> StringId {
        *self
            .tensor_ids
            .entry(tensor.clone())
            .or_insert_with(|| self.arena.intern_string(tensor.0.clone()))
    }

    fn unary(&mut self, op: UnaryOp, a: ExprId) -> ExprId {
        let arena = &mut self.arena;
        match op {
            UnaryOp::Neg => arena.neg(Type::Real, a),
            UnaryOp::Exp => arena.exp(Type::Real, a),
            UnaryOp::Log => arena.log(Type::Real, a),
            UnaryOp::Sqrt => arena.sqrt(Type::Real, a),
            UnaryOp::Abs => arena.abs(Type::Real, a),
            UnaryOp::Sign => arena.sign(Type::Real, a),
            UnaryOp::Erf => arena.erf(Type::Real, a),
            UnaryOp::BitNot => arena.bit_not(WORD, a),
            UnaryOp::Popc => arena.popc(WORD, a),
        }
    }

    fn binary(&mut self, op: BinaryOp, a: ExprId, b: ExprId) -> ExprId {
        let arena = &mut self.arena;
        match op {
            BinaryOp::Add => arena.add(Type::Real, a, b),
            BinaryOp::Sub => arena.sub(Type::Real, a, b),
            BinaryOp::Mul => arena.mul(Type::Real, a, b),
            BinaryOp::Div => arena.div(Type::Real, a, b),
            BinaryOp::Min => arena.min(Type::Real, a, b),
            BinaryOp::Max => arena.max(Type::Real, a, b),
            BinaryOp::BitAnd => arena.bit_and(WORD, a, b),
            BinaryOp::BitOr => arena.bit_or(WORD, a, b),
            BinaryOp::BitXor => arena.bit_xor(WORD, a, b),
            BinaryOp::Shl => arena.shl(WORD, a, b),
            BinaryOp::Shr => arena.lshr(WORD, a, b),
        }
    }

    fn reduce(&mut self, reduction: &Reduction, bindings: &Bindings) -> Result<ExprId, SpecError> {
        let key = self.reduction_key(reduction, bindings);
        if let Some(&cached) = self.reductions.get(&key) {
            return Ok(cached);
        }

        let start = self.integers.value(&reduction.start, bindings)?;
        let end = self.integers.value(&reduction.end, bindings)?;
        if start < 0 && end > start {
            let var = reduction.var.clone();
            return Err(ErrorKind::NegativeRangeStart { var, start }.into());
        }

        let (op, identity) = match reduction.op {
            ReduceOp::Sum => (BinaryOp::Add, self.arena.int(0)),
            ReduceOp::Max => (BinaryOp::Max, self.arena.float_from_f64(f64::NEG_INFINITY)?),
            ReduceOp::Min => (BinaryOp::Min, self.arena.float_from_f64(f64::INFINITY)?),
        };

        let mut acc = identity;
        let mut inner = bindings.clone();
        for i in start..end.max(start) {
            inner.insert(reduction.var.clone(), i);
            let term = self.value(&reduction.body, &inner)?;
            acc = self.binary(op, acc, term);
        }

        self.reductions.insert(key, acc);
        Ok(acc)
    }

    fn reduction_key(&mut self, reduction: &Reduction, bindings: &Bindings) -> ReductionKey {
        let site = reduction as *const Reduction as usize;
        let vars = self.free_vars.entry(site).or_insert_with(|| {
            let mut vars = BTreeSet::new();
            reduction_free_vars(reduction, &mut vars);
            vars.into_iter().collect()
        });

        let values = vars
            .iter()
            .filter_map(|var| bindings.get(var).map(|&value| (var.clone(), value)))
            .collect();
        (site, values)
    }

    fn select(&mut self, select: &Select, bindings: &Bindings) -> Result<ExprId, SpecError> {
        if let Some(taken) = self.integers.taken(select, bindings)? {
            return self.value(taken, bindings);
        }

        let condition = &select.condition;
        let lhs = self.value(&condition.lhs, bindings)?;
        let rhs = self.value(&condition.rhs, bindings)?;
        let arena = &mut self.arena;
        let holds = match condition.op {
            Comparison::Greater => arena.gt(Type::Real, lhs, rhs),
            Comparison::GreaterEq => arena.ge(Type::Real, lhs, rhs),
            Comparison::Less => arena.lt(Type::Real, lhs, rhs),
            Comparison::LessEq => arena.le(Type::Real, lhs, rhs),
            Comparison::Equal => arena.eq(Type::Real, lhs, rhs),
            Comparison::NotEqual => arena.ne(Type::Real, lhs, rhs),
        };

        let then = self.value(&select.then, bindings)?;
        let otherwise = self.value(&select.otherwise, bindings)?;
        Ok(self.arena.select(Type::Real, holds, then, otherwise))
    }
}

/// The variables a reduction reads from its enclosing scope.
fn reduction_free_vars(reduction: &Reduction, out: &mut BTreeSet<IndexVar>) {
    let mut inner = BTreeSet::new();
    value_free_vars(&reduction.body, &mut inner);
    inner.remove(&reduction.var);

    out.extend(inner);
    index_free_vars(&reduction.start, out);
    index_free_vars(&reduction.end, out);
}

fn value_free_vars(expr: &SpecExpr, out: &mut BTreeSet<IndexVar>) {
    if let SpecExpr::Reduce(reduction) = expr {
        return reduction_free_vars(reduction, out);
    }
    for index in expr.integers() {
        index_free_vars(index, out);
    }
    for child in expr.children() {
        value_free_vars(child, out);
    }
}

fn index_free_vars(expr: &IndexExpr, out: &mut BTreeSet<IndexVar>) {
    if let IndexExpr::Var(var) = expr {
        out.insert(var.clone());
    }
    for child in expr.children() {
        index_free_vars(child, out);
    }
}
