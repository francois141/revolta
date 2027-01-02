//! Unfold concrete array equations into symbolic output expressions and check their footprints.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::ops::Range;

use revolta_expr::symbolic_simplified::StringId;
use revolta_expr::{ExprArena, ExprId, NanError, SymbolicOutputs};

#[derive(Debug, Clone)]
pub struct OutputSpec {
    pub array: String,
    pub(crate) shape: Shape,
    pub(crate) vars: Vec<String>,
    pub(crate) body: SpecExpr,
}

#[derive(Debug, Clone, Default)]
pub struct SpecEnv {
    pub(crate) dims: HashMap<String, u64>,
    pub(crate) arrays: HashMap<String, Shape>,
    pub(crate) params: HashSet<String>,
    pub(crate) zero_padded: HashSet<String>,
    pub(crate) indices: HashMap<String, Vec<i64>>,
}

#[derive(Debug)]
pub enum SpecError {
    UnboundVar(String),
    UnwrittenInExpression {
        array: String,
        index: u64,
    },
    UnknownArray(String),
    ShapeVarMismatch {
        array: String,
        expected: usize,
        found: usize,
    },
    IndexRankMismatch {
        array: String,
        expected: usize,
        found: usize,
    },
    IndexOutOfBounds {
        array: String,
        index: Vec<i64>,
        shape: Vec<u64>,
    },
    NegativeRangeStart {
        var: String,
        start: i64,
    },
    NotAnIndexArray(String),
    IndexArrayAsValue(String),
    LetInSubscript(String),
    Nan(NanError),
}

impl fmt::Display for SpecError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnboundVar(name) => write!(formatter, "unbound variable '{name}'"),
            Self::UnwrittenInExpression { array, index } => write!(
                formatter,
                "'unwritten' inside an expression of {array}[{index}] \
                 (it must be the element's value)"
            ),
            Self::NegativeRangeStart { var, start } => {
                write!(formatter, "the range of '{var}' starts at {start}, below 0")
            }
            Self::UnknownArray(name) => write!(formatter, "unknown array '{name}'"),
            Self::NotAnIndexArray(name) => write!(
                formatter,
                "array '{name}' is read in a subscript, but only an index array's integers can be"
            ),
            Self::IndexArrayAsValue(name) => {
                write!(
                    formatter,
                    "index array '{name}' is read outside a subscript"
                )
            }
            Self::LetInSubscript(name) => write!(
                formatter,
                "let-bound '{name}' is a value, but it is read in a subscript"
            ),
            Self::ShapeVarMismatch {
                array,
                expected,
                found,
            } => write!(
                formatter,
                "output '{array}': {expected} shape dims but {found} bound variables"
            ),
            Self::IndexRankMismatch {
                array,
                expected,
                found,
            } => write!(
                formatter,
                "array '{array}': indexed with {found} indices but shape has rank {expected}"
            ),
            Self::IndexOutOfBounds {
                array,
                index,
                shape,
            } => write!(
                formatter,
                "array '{array}': index {index:?} out of bounds for shape {shape:?}"
            ),
            Self::Nan(_) => write!(formatter, "spec contains a NaN float literal"),
        }
    }
}

impl std::error::Error for SpecError {}

impl From<NanError> for SpecError {
    fn from(error: NanError) -> Self {
        Self::Nan(error)
    }
}

/// Unfold each output equation into symbolic expressions, keeping all written elements when
/// `sample` is 0 or at most `sample` per array otherwise.
pub fn unfold(
    specs: &[OutputSpec],
    env: &SpecEnv,
    sample: u64,
) -> Result<SymbolicOutputs, SpecError> {
    let mut state = UnfoldState::default();
    let mut outputs = Vec::with_capacity(specs.len());

    for spec in specs {
        let elements = state.unfold_output(spec, env, sample)?;
        outputs.push((spec.array.clone(), elements));
    }

    Ok(SymbolicOutputs {
        arena: state.arena,
        outputs,
    })
}

/// Return each output array's sorted written flat indices without building expressions.
pub fn footprint(
    specs: &[OutputSpec],
    env: &SpecEnv,
) -> Result<Vec<(String, Vec<u64>)>, SpecError> {
    let mut footprints = Vec::with_capacity(specs.len());

    for spec in specs {
        check_output_rank(spec)?;
        let written = if contains_unwritten(&spec.body) {
            sparse_footprint(spec, env)
        } else {
            (0..spec.shape.size()).collect()
        };
        footprints.push((spec.array.clone(), written));
    }

    Ok(footprints)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Shape(Vec<u64>);

impl Shape {
    pub(crate) fn new(dims: impl Into<Vec<u64>>) -> Self {
        Self(dims.into())
    }

    pub(crate) fn size(&self) -> u64 {
        self.0.iter().product()
    }

    fn fill_coordinates(&self, mut flat_index: u64, coordinates: &mut [u64]) {
        debug_assert_eq!(coordinates.len(), self.0.len());
        for (slot, &dim) in coordinates.iter_mut().zip(&self.0).rev() {
            *slot = flat_index % dim;
            flat_index /= dim;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReduceOp {
    Sum,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Comparison {
    Greater,
    GreaterEq,
    Less,
    LessEq,
    Equal,
    NotEqual,
}

impl Comparison {
    fn holds_for_indices(self, left: i64, right: i64) -> bool {
        match self {
            Self::Greater => left > right,
            Self::GreaterEq => left >= right,
            Self::Less => left < right,
            Self::LessEq => left <= right,
            Self::Equal => left == right,
            Self::NotEqual => left != right,
        }
    }

    fn build_expr(self, arena: &mut ExprArena, left: ExprId, right: ExprId) -> ExprId {
        match self {
            Self::Greater => arena.gt(left, right),
            Self::GreaterEq => arena.ge(left, right),
            Self::Less => arena.lt(left, right),
            Self::LessEq => arena.le(left, right),
            Self::Equal => arena.eq(left, right),
            Self::NotEqual => arena.ne(left, right),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Condition {
    pub(crate) op: Comparison,
    pub(crate) lhs: SpecExpr,
    pub(crate) rhs: SpecExpr,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum IndexExpr {
    Int(u64),
    Var(String),
    Read {
        array: String,
        indices: Vec<IndexExpr>,
    },
    Add(Box<IndexExpr>, Box<IndexExpr>),
    Sub(Box<IndexExpr>, Box<IndexExpr>),
    Mul(Box<IndexExpr>, Box<IndexExpr>),
}

impl IndexExpr {
    pub(crate) fn int(value: u64) -> Self {
        Self::Int(value)
    }

    pub(crate) fn var(name: impl Into<String>) -> Self {
        Self::Var(name.into())
    }
}

impl std::ops::Add for IndexExpr {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self::Add(Box::new(self), Box::new(other))
    }
}

impl std::ops::Sub for IndexExpr {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self::Sub(Box::new(self), Box::new(other))
    }
}

impl std::ops::Mul for IndexExpr {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self::Mul(Box::new(self), Box::new(other))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum SpecExpr {
    Int(i64),
    Real(f64),
    Var(String),
    Index {
        array: String,
        indices: Vec<IndexExpr>,
    },
    Add(Box<SpecExpr>, Box<SpecExpr>),
    Sub(Box<SpecExpr>, Box<SpecExpr>),
    Mul(Box<SpecExpr>, Box<SpecExpr>),
    Div(Box<SpecExpr>, Box<SpecExpr>),
    Neg(Box<SpecExpr>),
    Min(Box<SpecExpr>, Box<SpecExpr>),
    Max(Box<SpecExpr>, Box<SpecExpr>),
    Exp(Box<SpecExpr>),
    Log(Box<SpecExpr>),
    Sqrt(Box<SpecExpr>),
    Abs(Box<SpecExpr>),
    Sign(Box<SpecExpr>),
    Erf(Box<SpecExpr>),
    BitAnd(Box<SpecExpr>, Box<SpecExpr>),
    BitOr(Box<SpecExpr>, Box<SpecExpr>),
    BitXor(Box<SpecExpr>, Box<SpecExpr>),
    Shl(Box<SpecExpr>, Box<SpecExpr>),
    // Logical right shift.
    Shr(Box<SpecExpr>, Box<SpecExpr>),
    BitNot(Box<SpecExpr>),
    Popc(Box<SpecExpr>),
    Reduce {
        op: ReduceOp,
        var: String,
        start: IndexExpr,
        end: IndexExpr,
        body: Box<SpecExpr>,
    },
    Where {
        condition: Box<Condition>,
        then: Box<SpecExpr>,
        otherwise: Box<SpecExpr>,
    },
    // Marks an element omitted from the output footprint.
    Unwritten,
    Let {
        name: String,
        value: Box<SpecExpr>,
        body: Box<SpecExpr>,
    },
}

impl SpecExpr {
    pub(crate) fn int(value: i64) -> Self {
        Self::Int(value)
    }

    pub(crate) fn real(value: f64) -> Self {
        Self::Real(value)
    }

    pub(crate) fn var(name: impl Into<String>) -> Self {
        Self::Var(name.into())
    }

    pub(crate) fn index(array: impl Into<String>, indices: impl Into<Vec<IndexExpr>>) -> Self {
        Self::Index {
            array: array.into(),
            indices: indices.into(),
        }
    }

    pub(crate) fn min(self, other: Self) -> Self {
        Self::Min(Box::new(self), Box::new(other))
    }

    pub(crate) fn max(self, other: Self) -> Self {
        Self::Max(Box::new(self), Box::new(other))
    }

    pub(crate) fn exp(self) -> Self {
        Self::Exp(Box::new(self))
    }

    pub(crate) fn log(self) -> Self {
        Self::Log(Box::new(self))
    }

    pub(crate) fn sqrt(self) -> Self {
        Self::Sqrt(Box::new(self))
    }

    pub(crate) fn abs(self) -> Self {
        Self::Abs(Box::new(self))
    }

    pub(crate) fn sign(self) -> Self {
        Self::Sign(Box::new(self))
    }

    pub(crate) fn erf(self) -> Self {
        Self::Erf(Box::new(self))
    }

    pub(crate) fn select(condition: Condition, then: Self, otherwise: Self) -> Self {
        Self::Where {
            condition: Box::new(condition),
            then: Box::new(then),
            otherwise: Box::new(otherwise),
        }
    }

    pub(crate) fn bit_not(self) -> Self {
        Self::BitNot(Box::new(self))
    }

    pub(crate) fn popc(self) -> Self {
        Self::Popc(Box::new(self))
    }

    pub(crate) fn reduce(
        op: ReduceOp,
        var: impl Into<String>,
        start: IndexExpr,
        end: IndexExpr,
        body: Self,
    ) -> Self {
        Self::Reduce {
            op,
            var: var.into(),
            start,
            end,
            body: Box::new(body),
        }
    }
}

impl std::ops::Add for SpecExpr {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self::Add(Box::new(self), Box::new(other))
    }
}

impl std::ops::Sub for SpecExpr {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self::Sub(Box::new(self), Box::new(other))
    }
}

impl std::ops::Mul for SpecExpr {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self::Mul(Box::new(self), Box::new(other))
    }
}

impl std::ops::Div for SpecExpr {
    type Output = Self;

    fn div(self, other: Self) -> Self {
        Self::Div(Box::new(self), Box::new(other))
    }
}

impl std::ops::Neg for SpecExpr {
    type Output = Self;

    fn neg(self) -> Self {
        Self::Neg(Box::new(self))
    }
}

fn check_output_rank(spec: &OutputSpec) -> Result<(), SpecError> {
    let rank = spec.shape.0.len();
    if spec.vars.len() != rank {
        return Err(SpecError::ShapeVarMismatch {
            array: spec.array.clone(),
            expected: rank,
            found: spec.vars.len(),
        });
    }
    Ok(())
}

fn contains_unwritten(expr: &SpecExpr) -> bool {
    match expr {
        SpecExpr::Unwritten => true,
        SpecExpr::Int(_) | SpecExpr::Real(_) | SpecExpr::Var(_) | SpecExpr::Index { .. } => false,
        SpecExpr::Neg(operand)
        | SpecExpr::Exp(operand)
        | SpecExpr::Log(operand)
        | SpecExpr::Sqrt(operand)
        | SpecExpr::Abs(operand)
        | SpecExpr::Sign(operand)
        | SpecExpr::Erf(operand)
        | SpecExpr::BitNot(operand)
        | SpecExpr::Popc(operand)
        | SpecExpr::Reduce { body: operand, .. } => contains_unwritten(operand),
        SpecExpr::Add(left, right)
        | SpecExpr::Sub(left, right)
        | SpecExpr::Mul(left, right)
        | SpecExpr::Div(left, right)
        | SpecExpr::Min(left, right)
        | SpecExpr::Max(left, right)
        | SpecExpr::BitAnd(left, right)
        | SpecExpr::BitOr(left, right)
        | SpecExpr::BitXor(left, right)
        | SpecExpr::Shl(left, right)
        | SpecExpr::Shr(left, right)
        | SpecExpr::Let {
            value: left,
            body: right,
            ..
        } => contains_unwritten(left) || contains_unwritten(right),
        SpecExpr::Where {
            condition,
            then,
            otherwise,
        } => {
            contains_unwritten(&condition.lhs)
                || contains_unwritten(&condition.rhs)
                || contains_unwritten(then)
                || contains_unwritten(otherwise)
        }
    }
}

#[derive(Clone, Copy)]
enum FootprintValue {
    Index(i64),
    Written,
    Unwritten,
}

fn sparse_footprint(spec: &OutputSpec, env: &SpecEnv) -> Vec<u64> {
    let mut coordinates = vec![0u64; spec.shape.0.len()];
    let mut bindings: Vec<(String, FootprintValue)> = spec
        .vars
        .iter()
        .map(|name| (name.clone(), FootprintValue::Index(0)))
        .collect();
    let mut written = Vec::new();

    for flat_index in 0..spec.shape.size() {
        spec.shape.fill_coordinates(flat_index, &mut coordinates);
        for ((_, slot_value), &coord) in bindings.iter_mut().zip(&coordinates) {
            *slot_value = FootprintValue::Index(coord as i64);
        }

        if !matches!(
            eval_footprint(&spec.body, env, &mut bindings),
            FootprintValue::Unwritten
        ) {
            written.push(flat_index);
        }
    }

    written
}

fn eval_footprint(
    expr: &SpecExpr,
    env: &SpecEnv,
    bindings: &mut Vec<(String, FootprintValue)>,
) -> FootprintValue {
    match expr {
        SpecExpr::Unwritten => FootprintValue::Unwritten,
        SpecExpr::Int(value) => FootprintValue::Index(*value),
        SpecExpr::Var(name) => match lookup_binding(bindings, name) {
            Some(value) => value,
            None if env.params.contains(name) => FootprintValue::Written,
            None => env.dims.get(name).map_or(FootprintValue::Written, |&dim| {
                FootprintValue::Index(dim as i64)
            }),
        },
        SpecExpr::Add(left, right) => {
            eval_footprint_binary(left, right, env, bindings, i64::checked_add)
        }
        SpecExpr::Sub(left, right) => {
            eval_footprint_binary(left, right, env, bindings, i64::checked_sub)
        }
        SpecExpr::Mul(left, right) => {
            eval_footprint_binary(left, right, env, bindings, i64::checked_mul)
        }
        SpecExpr::Where {
            condition,
            then,
            otherwise,
        } => match (
            eval_footprint(&condition.lhs, env, bindings),
            eval_footprint(&condition.rhs, env, bindings),
        ) {
            (FootprintValue::Index(left_index), FootprintValue::Index(right_index)) => {
                let chosen = if condition.op.holds_for_indices(left_index, right_index) {
                    then
                } else {
                    otherwise
                };
                eval_footprint(chosen, env, bindings)
            }
            _ => FootprintValue::Written,
        },
        SpecExpr::Let { name, value, body } => {
            let bound = eval_footprint(value, env, bindings);
            bindings.push((name.clone(), bound));
            let evaluated = eval_footprint(body, env, bindings);
            bindings.pop();
            evaluated
        }
        _ => FootprintValue::Written,
    }
}

fn eval_footprint_binary(
    left: &SpecExpr,
    right: &SpecExpr,
    env: &SpecEnv,
    bindings: &mut Vec<(String, FootprintValue)>,
    combine: fn(i64, i64) -> Option<i64>,
) -> FootprintValue {
    let left_value = eval_footprint(left, env, bindings);
    let right_value = eval_footprint(right, env, bindings);
    match (left_value, right_value) {
        (FootprintValue::Index(left_index), FootprintValue::Index(right_index)) => {
            combine(left_index, right_index).map_or(FootprintValue::Written, FootprintValue::Index)
        }
        _ => FootprintValue::Written,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Bound {
    Index(u64),
    Value(Option<ExprId>),
}

#[derive(Default)]
struct UnfoldState {
    arena: ExprArena,
    array_ids: HashMap<String, StringId>,
    input_elements: HashMap<(StringId, u64), ExprId>,
    param_symbols: HashMap<String, ExprId>,
    reduce_free_vars: HashMap<usize, Vec<String>>,
    reduce_memo: HashMap<(usize, Vec<Option<Bound>>), ExprId>,
    current_array: String,
    current_index: u64,
}

impl UnfoldState {
    fn unfold_output(
        &mut self,
        spec: &OutputSpec,
        env: &SpecEnv,
        sample: u64,
    ) -> Result<Vec<(u64, ExprId)>, SpecError> {
        check_output_rank(spec)?;

        let shape_len = usize::try_from(spec.shape.size()).unwrap_or(usize::MAX);
        let limit = revolta_expr::outputs::sample_limit(shape_len, sample);
        let mut elements = Vec::with_capacity(limit);
        let mut coordinates = vec![0u64; spec.shape.0.len()];
        let mut bindings: Vec<(String, Bound)> = spec
            .vars
            .iter()
            .map(|name| (name.clone(), Bound::Index(0)))
            .collect();

        self.current_array.clone_from(&spec.array);
        for flat_index in 0..spec.shape.size() {
            if elements.len() >= limit {
                break;
            }

            self.current_index = flat_index;
            spec.shape.fill_coordinates(flat_index, &mut coordinates);
            for ((_, bound_slot), &coord) in bindings.iter_mut().zip(&coordinates) {
                *bound_slot = Bound::Index(coord);
            }

            if let Some(value) = self.eval_element(&spec.body, env, &mut bindings)? {
                elements.push((flat_index, value));
            }
        }

        Ok(elements)
    }

    fn input_element(&mut self, array: &str, index: u64) -> ExprId {
        let array_id = match self.array_ids.get(array) {
            Some(&existing) => existing,
            None => {
                let interned = self.arena.intern_string(array);
                self.array_ids.insert(array.to_owned(), interned);
                interned
            }
        };

        *self
            .input_elements
            .entry((array_id, index))
            .or_insert_with(|| self.arena.input_element(array_id, index))
    }

    fn param_symbol(&mut self, name: &str) -> ExprId {
        if let Some(&expr_id) = self.param_symbols.get(name) {
            return expr_id;
        }

        let expr_id = self.arena.param_symbol(name);
        self.param_symbols.insert(name.to_owned(), expr_id);
        expr_id
    }

    fn eval(
        &mut self,
        expr: &SpecExpr,
        env: &SpecEnv,
        bindings: &mut Vec<(String, Bound)>,
    ) -> Result<ExprId, SpecError> {
        self.eval_element(expr, env, bindings)?
            .ok_or_else(|| SpecError::UnwrittenInExpression {
                array: self.current_array.clone(),
                index: self.current_index,
            })
    }

    fn eval_element(
        &mut self,
        expr: &SpecExpr,
        env: &SpecEnv,
        bindings: &mut Vec<(String, Bound)>,
    ) -> Result<Option<ExprId>, SpecError> {
        match expr {
            SpecExpr::Int(value) => Ok(Some(self.arena.int(*value))),
            SpecExpr::Unwritten => Ok(None),
            SpecExpr::Real(value) => Ok(Some(self.arena.float_from_f64(*value)?)),
            SpecExpr::Var(name) => match lookup_binding(bindings, name) {
                Some(Bound::Value(value)) => Ok(value),
                Some(Bound::Index(index)) => Ok(Some(self.arena.int(index as i64))),
                None if env.params.contains(name) => Ok(Some(self.param_symbol(name))),
                None => {
                    let dim = env
                        .dims
                        .get(name)
                        .copied()
                        .ok_or_else(|| SpecError::UnboundVar(name.clone()))?;
                    Ok(Some(self.arena.int(dim as i64)))
                }
            },
            SpecExpr::Index { array, indices } => {
                if env.indices.contains_key(array) {
                    return Err(SpecError::IndexArrayAsValue(array.clone()));
                }
                match in_bounds(array, indices, env, bindings) {
                    Ok(flat_index) => Ok(Some(self.input_element(array, flat_index))),
                    Err(SpecError::IndexOutOfBounds { array: read, .. })
                        if read == *array && env.zero_padded.contains(array) =>
                    {
                        Ok(Some(self.arena.int(0)))
                    }
                    Err(error) => Err(error),
                }
            }
            SpecExpr::Add(left, right) => {
                self.eval_binary(left, right, env, bindings, ExprArena::add)
            }
            SpecExpr::Sub(left, right) => {
                self.eval_binary(left, right, env, bindings, ExprArena::sub)
            }
            SpecExpr::Mul(left, right) => {
                self.eval_binary(left, right, env, bindings, ExprArena::mul)
            }
            SpecExpr::Div(left, right) => {
                self.eval_binary(left, right, env, bindings, ExprArena::div)
            }
            SpecExpr::Min(left, right) => {
                self.eval_binary(left, right, env, bindings, ExprArena::min)
            }
            SpecExpr::Max(left, right) => {
                self.eval_binary(left, right, env, bindings, ExprArena::max)
            }
            SpecExpr::BitAnd(left, right) => {
                self.eval_binary(left, right, env, bindings, ExprArena::bit_and)
            }
            SpecExpr::BitOr(left, right) => {
                self.eval_binary(left, right, env, bindings, ExprArena::bit_or)
            }
            SpecExpr::BitXor(left, right) => {
                self.eval_binary(left, right, env, bindings, ExprArena::bit_xor)
            }
            SpecExpr::Shl(left, right) => {
                self.eval_binary(left, right, env, bindings, ExprArena::shl)
            }
            SpecExpr::Shr(left, right) => {
                self.eval_binary(left, right, env, bindings, ExprArena::lshr)
            }
            SpecExpr::Neg(operand) => self.eval_unary(operand, env, bindings, ExprArena::neg),
            SpecExpr::Exp(operand) => self.eval_unary(operand, env, bindings, ExprArena::exp),
            SpecExpr::Log(operand) => self.eval_unary(operand, env, bindings, ExprArena::log),
            SpecExpr::Sqrt(operand) => self.eval_unary(operand, env, bindings, ExprArena::sqrt),
            SpecExpr::Abs(operand) => self.eval_unary(operand, env, bindings, ExprArena::abs),
            SpecExpr::Sign(operand) => self.eval_unary(operand, env, bindings, ExprArena::sign),
            SpecExpr::Erf(operand) => self.eval_unary(operand, env, bindings, ExprArena::erf),
            SpecExpr::BitNot(operand) => {
                self.eval_unary(operand, env, bindings, ExprArena::bit_not)
            }
            SpecExpr::Popc(operand) => self.eval_unary(operand, env, bindings, ExprArena::popc),
            SpecExpr::Where {
                condition,
                then,
                otherwise,
            } => {
                let lhs = self.eval(&condition.lhs, env, bindings)?;
                let rhs = self.eval(&condition.rhs, env, bindings)?;
                let holds = condition.op.build_expr(&mut self.arena, lhs, rhs);

                // Concrete index conditions evaluate only the taken branch so the other may read
                // out of bounds.
                if let Some(decided) = self.arena.as_bool(holds) {
                    let taken = if decided { then } else { otherwise };
                    return self.eval_element(taken, env, bindings);
                }

                let then_id = self.eval(then, env, bindings)?;
                let otherwise_id = self.eval(otherwise, env, bindings)?;
                Ok(Some(self.arena.select(holds, then_id, otherwise_id)))
            }
            SpecExpr::Let { name, value, body } => {
                let bound_value = self.eval_element(value, env, bindings)?;
                bindings.push((name.clone(), Bound::Value(bound_value)));
                let evaluated = self.eval_element(body, env, bindings);
                bindings.pop();
                evaluated
            }
            SpecExpr::Reduce {
                op,
                var,
                start,
                end,
                body,
            } => {
                let memo_key = self.reduce_memo_key(expr, bindings);
                if let Some(&cached) = self.reduce_memo.get(&memo_key) {
                    return Ok(Some(cached));
                }

                let range = eval_reduce_range(var, start, end, env, bindings)?;
                let reduced = self.eval_reduction(*op, var, range, body, env, bindings)?;
                self.reduce_memo.insert(memo_key, reduced);
                Ok(Some(reduced))
            }
        }
    }

    fn eval_unary(
        &mut self,
        operand: &SpecExpr,
        env: &SpecEnv,
        bindings: &mut Vec<(String, Bound)>,
        build: fn(&mut ExprArena, ExprId) -> ExprId,
    ) -> Result<Option<ExprId>, SpecError> {
        let operand_id = self.eval(operand, env, bindings)?;
        Ok(Some(build(&mut self.arena, operand_id)))
    }

    fn eval_binary(
        &mut self,
        left: &SpecExpr,
        right: &SpecExpr,
        env: &SpecEnv,
        bindings: &mut Vec<(String, Bound)>,
        build: fn(&mut ExprArena, ExprId, ExprId) -> ExprId,
    ) -> Result<Option<ExprId>, SpecError> {
        let left_id = self.eval(left, env, bindings)?;
        let right_id = self.eval(right, env, bindings)?;
        Ok(Some(build(&mut self.arena, left_id, right_id)))
    }

    fn reduce_memo_key(
        &mut self,
        site: &SpecExpr,
        bindings: &[(String, Bound)],
    ) -> (usize, Vec<Option<Bound>>) {
        let site_id = site as *const SpecExpr as usize;
        let free_names = self.reduce_free_vars.entry(site_id).or_insert_with(|| {
            let mut names = HashSet::new();
            free_vars(site, &mut names);
            let mut sorted: Vec<String> = names.into_iter().collect();
            sorted.sort();
            sorted
        });

        let bound_values = free_names
            .iter()
            .map(|name| lookup_binding(bindings, name))
            .collect();
        (site_id, bound_values)
    }

    fn eval_reduction(
        &mut self,
        op: ReduceOp,
        var: &str,
        range: Range<u64>,
        body: &SpecExpr,
        env: &SpecEnv,
        bindings: &mut Vec<(String, Bound)>,
    ) -> Result<ExprId, SpecError> {
        let mut accumulator = match op {
            ReduceOp::Sum => self.arena.int(0),
            ReduceOp::Max => self.arena.float_from_f64(f64::NEG_INFINITY)?,
        };

        let slot = bindings.len();
        bindings.push((var.to_string(), Bound::Index(0)));
        for index in range {
            bindings[slot].1 = Bound::Index(index);
            let term = match self.eval(body, env, bindings) {
                Ok(term) => term,
                Err(error) => {
                    bindings.pop();
                    return Err(error);
                }
            };
            accumulator = match op {
                ReduceOp::Sum => self.arena.add(accumulator, term),
                ReduceOp::Max => self.arena.max(accumulator, term),
            };
        }
        bindings.pop();

        Ok(accumulator)
    }
}

fn lookup_binding<T: Copy>(bindings: &[(String, T)], name: &str) -> Option<T> {
    bindings
        .iter()
        .rev()
        .find(|(bound_name, _)| bound_name == name)
        .map(|&(_, bound)| bound)
}

fn eval_reduce_range(
    var: &str,
    start: &IndexExpr,
    end: &IndexExpr,
    env: &SpecEnv,
    bindings: &[(String, Bound)],
) -> Result<Range<u64>, SpecError> {
    let range_start = eval_index(start, env, bindings)?;
    let range_end = eval_index(end, env, bindings)?;
    if range_start < 0 && range_end > range_start {
        return Err(SpecError::NegativeRangeStart {
            var: var.to_string(),
            start: range_start,
        });
    }
    Ok(range_start.max(0) as u64..range_end.max(0) as u64)
}

fn eval_index(
    expr: &IndexExpr,
    env: &SpecEnv,
    bindings: &[(String, Bound)],
) -> Result<i64, SpecError> {
    // Signed arithmetic lets zero-padded border offsets evaluate below zero.
    match expr {
        IndexExpr::Int(value) => Ok(*value as i64),
        IndexExpr::Var(name) => match lookup_binding(bindings, name) {
            Some(Bound::Index(index)) => Ok(index as i64),
            Some(Bound::Value(_)) => Err(SpecError::LetInSubscript(name.clone())),
            None => env
                .dims
                .get(name)
                .map(|&dim| dim as i64)
                .ok_or_else(|| SpecError::UnboundVar(name.clone())),
        },
        IndexExpr::Read { array, indices } => {
            let Some(values) = env.indices.get(array) else {
                return Err(if env.arrays.contains_key(array) {
                    SpecError::NotAnIndexArray(array.clone())
                } else {
                    SpecError::UnknownArray(array.clone())
                });
            };
            let flat_index = in_bounds(array, indices, env, bindings)?;
            Ok(values[flat_index as usize])
        }
        IndexExpr::Add(left, right) => {
            Ok(eval_index(left, env, bindings)? + eval_index(right, env, bindings)?)
        }
        IndexExpr::Sub(left, right) => {
            Ok(eval_index(left, env, bindings)? - eval_index(right, env, bindings)?)
        }
        IndexExpr::Mul(left, right) => {
            Ok(eval_index(left, env, bindings)? * eval_index(right, env, bindings)?)
        }
    }
}

fn in_bounds(
    array: &str,
    indices: &[IndexExpr],
    env: &SpecEnv,
    bindings: &[(String, Bound)],
) -> Result<u64, SpecError> {
    let shape = env
        .arrays
        .get(array)
        .ok_or_else(|| SpecError::UnknownArray(array.to_string()))?;
    let rank = shape.0.len();
    if indices.len() != rank {
        return Err(SpecError::IndexRankMismatch {
            array: array.to_string(),
            expected: rank,
            found: indices.len(),
        });
    }

    let mut flat_index = 0u64;
    for (index_expr, &dim) in indices.iter().zip(&shape.0) {
        let coord = eval_index(index_expr, env, bindings)?;
        if coord < 0 || coord as u64 >= dim {
            let full_index = indices
                .iter()
                .map(|expr| eval_index(expr, env, bindings))
                .collect::<Result<Vec<_>, _>>()?;
            return Err(SpecError::IndexOutOfBounds {
                array: array.to_string(),
                index: full_index,
                shape: shape.0.clone(),
            });
        }
        flat_index = flat_index * dim + coord as u64;
    }

    Ok(flat_index)
}

fn free_vars(expr: &SpecExpr, out: &mut HashSet<String>) {
    match expr {
        SpecExpr::Int(_) | SpecExpr::Real(_) | SpecExpr::Unwritten => {}
        SpecExpr::Var(name) => {
            out.insert(name.clone());
        }
        SpecExpr::Index { indices, .. } => {
            for index_expr in indices {
                index_free_vars(index_expr, out);
            }
        }
        SpecExpr::Add(left, right)
        | SpecExpr::Sub(left, right)
        | SpecExpr::Mul(left, right)
        | SpecExpr::Div(left, right)
        | SpecExpr::Min(left, right)
        | SpecExpr::Max(left, right)
        | SpecExpr::BitAnd(left, right)
        | SpecExpr::BitOr(left, right)
        | SpecExpr::BitXor(left, right)
        | SpecExpr::Shl(left, right)
        | SpecExpr::Shr(left, right) => {
            free_vars(left, out);
            free_vars(right, out);
        }
        SpecExpr::Neg(operand)
        | SpecExpr::Exp(operand)
        | SpecExpr::Log(operand)
        | SpecExpr::Sqrt(operand)
        | SpecExpr::Abs(operand)
        | SpecExpr::Sign(operand)
        | SpecExpr::Erf(operand)
        | SpecExpr::BitNot(operand)
        | SpecExpr::Popc(operand) => {
            free_vars(operand, out);
        }
        SpecExpr::Reduce {
            var,
            start,
            end,
            body,
            ..
        } => {
            let mut inner = HashSet::new();
            free_vars(body, &mut inner);
            inner.remove(var);
            out.extend(inner);
            index_free_vars(start, out);
            index_free_vars(end, out);
        }
        SpecExpr::Where {
            condition,
            then,
            otherwise,
        } => {
            free_vars(&condition.lhs, out);
            free_vars(&condition.rhs, out);
            free_vars(then, out);
            free_vars(otherwise, out);
        }
        SpecExpr::Let { name, value, body } => {
            free_vars(value, out);
            let mut inner = HashSet::new();
            free_vars(body, &mut inner);
            inner.remove(name);
            out.extend(inner);
        }
    }
}

fn index_free_vars(expr: &IndexExpr, out: &mut HashSet<String>) {
    match expr {
        IndexExpr::Int(_) => {}
        IndexExpr::Var(name) => {
            out.insert(name.clone());
        }
        IndexExpr::Add(left, right) | IndexExpr::Sub(left, right) | IndexExpr::Mul(left, right) => {
            index_free_vars(left, out);
            index_free_vars(right, out);
        }
        IndexExpr::Read { indices, .. } => {
            for index_expr in indices {
                index_free_vars(index_expr, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use revolta_expr::ExprNode;

    use super::*;

    fn unfold_source(source: &str, dims: &[(&str, u64)]) -> Result<SymbolicOutputs, SpecError> {
        let parsed = crate::parse_spec(source).unwrap();
        let dim_map = dims
            .iter()
            .map(|&(name, value)| (name.to_string(), value))
            .collect();
        let (env, specs) = crate::instantiate(&parsed, &dim_map).unwrap();
        unfold(&specs, &env, 0)
    }

    fn input_indices(arena: &ExprArena, root_id: ExprId) -> Vec<u64> {
        fn walk(arena: &ExprArena, expr_id: ExprId, out: &mut Vec<u64>) {
            match arena.node(expr_id) {
                ExprNode::InputElement { index, .. } => out.push(*index),
                ExprNode::Add(left, right) => {
                    walk(arena, *left, out);
                    walk(arena, *right, out);
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        walk(arena, root_id, &mut out);
        out
    }

    #[test]
    fn unfold_rejects_unbound_variables_invalid_bounds_and_negative_ranges() {
        assert!(matches!(
            unfold_source(
                "dim N; array A[N, N]; array C[N, N]; C[i, j] = A[i, missing];",
                &[("N", 1)]
            ),
            Err(SpecError::UnboundVar(name)) if name == "missing"
        ));

        assert!(matches!(
            unfold_source(
                "dim M; dim N; array A[M]; array C[N]; C[i] = A[i];",
                &[("M", 3), ("N", 5)]
            ),
            Err(SpecError::IndexOutOfBounds { .. })
        ));

        assert!(matches!(
            unfold_source(
                "dim N; array out[N]; out[i] = sum(k in i - 1..1, 1);",
                &[("N", 1)]
            ),
            Err(SpecError::NegativeRangeStart { start: -1, .. })
        ));

        assert!(matches!(
            unfold_source("dim N; array out[N, N]; out[i] = 0;", &[("N", 1)]),
            Err(SpecError::ShapeVarMismatch {
                expected: 2,
                found: 1,
                ..
            })
        ));

        assert!(matches!(
            unfold_source("dim N; array out[N]; out[i] = 0 * unwritten;", &[("N", 1)]),
            Err(SpecError::UnwrittenInExpression { index: 0, .. })
        ));
    }

    #[test]
    fn operators_and_where_conditions_unfold_to_matching_arena_nodes() {
        let source = "\
            dim N; array a[N]; array c[N];\
            c[i] = where(exp(log(sqrt(abs(a[i])))) >= 20, a[i], 0);";
        let output = unfold_source(source, &[("N", 1)]).unwrap();
        let (_, root_id) = output.outputs[0].1[0];

        let ExprNode::Select(condition_id, _, _) = *output.arena.node(root_id) else {
            panic!("expected Select node");
        };
        let ExprNode::Ge(exp_id, _) = *output.arena.node(condition_id) else {
            panic!("expected Ge comparison");
        };
        let ExprNode::Exp(log_id) = *output.arena.node(exp_id) else {
            panic!("expected Exp node");
        };
        let ExprNode::Log(sqrt_id) = *output.arena.node(log_id) else {
            panic!("expected Log node");
        };
        let ExprNode::Sqrt(abs_id) = *output.arena.node(sqrt_id) else {
            panic!("expected Sqrt node");
        };
        assert!(matches!(output.arena.node(abs_id), ExprNode::Abs(_)));
    }

    #[test]
    fn max_reduction_memoizes_per_row_in_ascending_flat_order() {
        let source = "\
            dim M; dim N; array A[M, N]; array out[M, N];\
            out[i, k] = A[i, k] - max(j in 0..N, A[i, j]);";
        let output = unfold_source(source, &[("M", 2), ("N", 3)]).unwrap();
        let (_, elements) = &output.outputs[0];

        let indices: Vec<u64> = elements.iter().map(|&(flat_index, _)| flat_index).collect();
        assert_eq!(indices, vec![0, 1, 2, 3, 4, 5]);

        let row_max_id = |target_index: u64| {
            let &(_, expr_id) = elements
                .iter()
                .find(|&&(flat_index, _)| flat_index == target_index)
                .unwrap();
            let ExprNode::Sub(_, max_id) = *output.arena.node(expr_id) else {
                panic!("expected Sub node");
            };
            max_id
        };

        let first_row: Vec<_> = (0..3).map(row_max_id).collect();
        let second_row: Vec<_> = (3..6).map(row_max_id).collect();
        assert!(first_row.iter().all(|&expr_id| expr_id == first_row[0]));
        assert!(second_row.iter().all(|&expr_id| expr_id == second_row[0]));
        assert_ne!(first_row[0], second_row[0]);
    }

    #[test]
    fn reduction_ranges_over_enclosing_variables_unfold_per_element() {
        let prefix = unfold_source(
            "dim N; array A[N]; array out[N]; out[i] = sum(k in 0..i + 1, A[k]);",
            &[("N", 3)],
        )
        .unwrap();
        let prefix_reads: Vec<_> = prefix.outputs[0]
            .1
            .iter()
            .map(|&(_, root_id)| input_indices(&prefix.arena, root_id))
            .collect();
        assert_eq!(prefix_reads, [vec![0], vec![0, 1], vec![0, 1, 2]]);

        let window = unfold_source(
            "dim M; dim N; dim K; array A[N]; array out[M]; out[i] = sum(k in 0..K, A[i + k]);",
            &[("M", 2), ("N", 4), ("K", 3)],
        )
        .unwrap();
        let window_reads: Vec<_> = window.outputs[0]
            .1
            .iter()
            .map(|&(_, root_id)| input_indices(&window.arena, root_id))
            .collect();
        assert_eq!(window_reads, [vec![0, 1, 2], vec![1, 2, 3]]);
    }

    #[test]
    fn duplicate_output_equation_is_rejected() {
        let parsed =
            crate::parse_spec("dim N; array a[N]; array out[N]; out[i] = a[i]; out[i] = a[i] + 1;")
                .unwrap();
        let dims = HashMap::from([("N".to_string(), 4)]);
        assert!(matches!(
            crate::instantiate(&parsed, &dims),
            Err(crate::InstantiateErrorKind::DuplicateOutput(ref name)) if name == "out"
        ));
    }

    #[test]
    fn sparse_footprint_and_sampling_agree() {
        let dims = HashMap::from([("N".to_string(), 4)]);
        let cases = [
            (
                "dim N; array x[N]; array out[N]; \
                 out[i] = let(t, where(i == 0, unwritten, x[i]), t);",
                vec![1, 2, 3],
                vec![1],
            ),
            (
                "dim N; array x[N]; array out[N]; \
                 out[i] = let(i, x[0], where(i == 0, x[1], i));",
                vec![0, 1, 2, 3],
                vec![0],
            ),
        ];

        for (spec_text, expected_full, expected_sample) in cases {
            let (env, specs) =
                crate::instantiate(&crate::parse_spec(spec_text).unwrap(), &dims).unwrap();
            let unfolded_indices = |sample| {
                unfold(&specs, &env, sample).unwrap().outputs[0]
                    .1
                    .iter()
                    .map(|&(flat_index, _)| flat_index)
                    .collect::<Vec<_>>()
            };
            assert_eq!(footprint(&specs, &env).unwrap()[0].1, expected_full);
            assert_eq!(unfolded_indices(0), expected_full);
            assert_eq!(unfolded_indices(1), expected_sample);
        }
    }

    #[test]
    fn repeated_reads_share_parameter_and_input_element_atoms() {
        let output = unfold_source(
            "dim N; param scale; array words[N]; array out[N]; \
             out[i] = scale * (and(shr(words[0], 3), 1) + words[0]);",
            &[("N", 2)],
        )
        .unwrap();
        let [(_, first_root), (_, second_root)] = output.outputs[0].1.as_slice() else {
            panic!("expected two output elements");
        };
        let (ExprNode::Mul(first_scale, sum_id), ExprNode::Mul(second_scale, _)) = (
            output.arena.node(*first_root),
            output.arena.node(*second_root),
        ) else {
            panic!("expected outer product with scale");
        };
        assert_eq!(first_scale, second_scale);

        let ExprNode::Add(extracted_bit, word_zero) = *output.arena.node(*sum_id) else {
            panic!("expected sum of extracted bit and input word");
        };
        let ExprNode::BitAnd(shifted, _) = *output.arena.node(extracted_bit) else {
            panic!("expected low-bit mask");
        };
        let ExprNode::LShr(shifted_word, _) = *output.arena.node(shifted) else {
            panic!("expected logical right shift");
        };
        assert_eq!(shifted_word, word_zero);
    }
}
