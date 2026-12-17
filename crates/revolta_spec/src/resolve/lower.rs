//! Terms to core expressions: the value of a whole-tensor term at one element, given an
//! index expression per axis. Checking has already ruled out every error but size.

use crate::core::{
    BinaryOp, Comparison, Condition, IndexExpr, IndexOp, IndexVar, ReduceOp, Reduction, Select,
    SpecExpr, UnaryOp,
};

use crate::limits::MAX_FORMULA_NODES;

use super::shape::Extent;
use super::term::{Domain, Item, SubscriptBase, Term, TermKind};

/// Fresh index variables, named so they cannot clash with a name in the source.
#[derive(Debug, Default)]
pub(crate) struct Fresh(usize);

impl Fresh {
    pub(crate) fn var(&mut self, hint: &str) -> IndexVar {
        self.0 += 1;
        IndexVar(format!("{hint}#{}", self.0))
    }
}

/// The formula of `term`'s element at `index`, one index expression per axis, or `None`
/// when it has more than `MAX_FORMULA_NODES` nodes. An integer term stays an integer, so
/// subscripts can read it.
pub(super) fn lower(fresh: &mut Fresh, term: &Term, index: &[IndexExpr]) -> Option<SpecExpr> {
    let mut lowering = Lowering {
        fresh,
        budget: MAX_FORMULA_NODES,
    };
    let lowered = match term.domain {
        Domain::Integer => SpecExpr::Integer(lowering.integer(term, index)),
        Domain::Value => lowering.value(term, index),
    };
    (lowering.budget > 0).then_some(lowered)
}

/// Terms share their parts, but each element's formula is a tree, so nested calls and
/// reshapes can multiply its size.
struct Lowering<'a> {
    fresh: &'a mut Fresh,
    /// The nodes left to build; at 0 the rest lower to placeholders.
    budget: usize,
}

impl Lowering<'_> {
    /// Takes a node, and the nodes of the index it is lowered at, from the budget, or
    /// reports that the budget is spent.
    fn spend(&mut self, index: &[IndexExpr]) -> bool {
        let mut cost = 1;
        for position in index {
            cost += index_size(position, self.budget.saturating_sub(cost));
        }
        self.budget = self.budget.saturating_sub(cost);
        self.budget > 0
    }

    /// The value of `term` at `index`, one index expression per axis. Once the budget
    /// is spent, every result is a placeholder, so no caller copies a large one.
    fn value(&mut self, term: &Term, index: &[IndexExpr]) -> SpecExpr {
        debug_assert_eq!(term.rank(), index.len());
        if !self.spend(index) {
            return SpecExpr::Int(0);
        }
        let value = self.lowered_value(term, index);
        match self.budget {
            0 => SpecExpr::Int(0),
            _ => value,
        }
    }

    fn lowered_value(&mut self, term: &Term, index: &[IndexExpr]) -> SpecExpr {
        if term.domain == Domain::Integer {
            return match term.kind.as_ref() {
                TermKind::Int(value) => SpecExpr::Int(*value),
                _ => SpecExpr::Integer(self.integer(term, index)),
            };
        }

        match term.kind.as_ref() {
            TermKind::Real(value) => SpecExpr::Real(*value),
            TermKind::Param(name) => SpecExpr::Param(name.clone()),
            TermKind::Unwritten => SpecExpr::Unwritten,
            TermKind::Tensor(tensor) => SpecExpr::Read {
                tensor: tensor.clone(),
                indices: index.to_vec(),
            },
            TermKind::Subscript { base, items } => {
                let base_index = self.base_index(items, index);
                match base {
                    SubscriptBase::Tensor(tensor) => SpecExpr::Read {
                        tensor: tensor.clone(),
                        indices: base_index,
                    },
                    SubscriptBase::Term(base) => self.value(base, &base_index),
                }
            }
            TermKind::Permute { base, axes } => {
                let base_index = permuted(axes, index);
                self.value(base, &base_index)
            }
            TermKind::Reshape(base) => {
                let base_index = reshaped(&term.shape, &base.shape, index);
                self.value(base, &base_index)
            }
            TermKind::Unary(op, operand) => SpecExpr::unary(*op, self.value(operand, index)),
            TermKind::Binary(op, left, right) => {
                let left = self.value(left, trailing(index, left.rank()));
                let right = self.value(right, trailing(index, right.rank()));
                SpecExpr::binary(*op, left, right)
            }
            TermKind::Where { op, operands } => {
                let [lhs, rhs, then, otherwise] = operands
                    .each_ref()
                    .map(|t| self.value(t, trailing(index, t.rank())));
                SpecExpr::Where(Box::new(Select {
                    condition: Condition { op: *op, lhs, rhs },
                    then,
                    otherwise,
                }))
            }
            TermKind::Generate {
                op,
                var,
                start,
                end,
                body,
            } => {
                let start = self.integer(start, &[]);
                let end = self.integer(end, &[]);
                let body = self.value(body, index);
                reduction(*op, var.clone(), start, end, body)
            }
            TermKind::ReduceAxes { op, axes, arg } => self.reduce_axes(*op, axes, arg, index),
            TermKind::MatMul(left, right) => self.matmul(left, right, index),
            TermKind::Softmax { arg, axis } => self.softmax(arg, *axis, index),
            TermKind::Gather {
                source,
                index: positions,
                axis,
            } => {
                let mut source_index = index.to_vec();
                source_index[*axis] = self.integer(positions, index);
                self.value(source, &source_index)
            }
            TermKind::Cat { parts, axis } => self.cat(parts, *axis, index),
            TermKind::Int(_)
            | TermKind::Var(_)
            | TermKind::Dim(_)
            | TermKind::Extent(_)
            | TermKind::IntBinary(..) => unreachable!("integer terms are lowered by `integer`"),
        }
    }

    /// The integer `term` is at `index`, a placeholder once the budget is spent.
    fn integer(&mut self, term: &Term, index: &[IndexExpr]) -> IndexExpr {
        debug_assert_eq!(term.domain, Domain::Integer);
        if !self.spend(index) {
            return IndexExpr::Int(0);
        }
        let integer = self.lowered_integer(term, index);
        match self.budget {
            0 => IndexExpr::Int(0),
            _ => integer,
        }
    }

    fn lowered_integer(&mut self, term: &Term, index: &[IndexExpr]) -> IndexExpr {
        match term.kind.as_ref() {
            TermKind::Int(value) => IndexExpr::Int(*value),
            TermKind::Var(var) => IndexExpr::Var(var.clone()),
            TermKind::Dim(dim) => IndexExpr::Dim(dim.clone()),
            TermKind::Extent(extent) => extent.expr().clone(),
            TermKind::Tensor(tensor) => IndexExpr::Read {
                tensor: tensor.clone(),
                indices: index.to_vec(),
            },
            TermKind::Subscript { base, items } => {
                let base_index = self.base_index(items, index);
                match base {
                    SubscriptBase::Tensor(tensor) => IndexExpr::Read {
                        tensor: tensor.clone(),
                        indices: base_index,
                    },
                    SubscriptBase::Term(base) => self.integer(base, &base_index),
                }
            }
            TermKind::Permute { base, axes } => {
                let base_index = permuted(axes, index);
                self.integer(base, &base_index)
            }
            TermKind::Reshape(base) => {
                let base_index = reshaped(&term.shape, &base.shape, index);
                self.integer(base, &base_index)
            }
            TermKind::IntBinary(op, left, right) => {
                let left = self.integer(left, trailing(index, left.rank()));
                let right = self.integer(right, trailing(index, right.rank()));
                IndexExpr::binary(*op, left, right)
            }
            _ => unreachable!("checking gives only these terms the integer domain"),
        }
    }

    /// The base's index for a subscripted element: each item takes the base's next axis,
    /// and the axes after the last item pass through.
    fn base_index(&mut self, items: &[Item], index: &[IndexExpr]) -> Vec<IndexExpr> {
        let mut base_index = Vec::new();
        let mut rest = index;

        for item in items {
            match item {
                Item::At(position) => base_index.push(self.integer(position, &[])),
                Item::Slice { start } => {
                    base_index.push(shifted(start, &rest[0]));
                    rest = &rest[1..];
                }
                Item::Gather(positions) => {
                    let (axes, after) = rest.split_at(positions.rank());
                    base_index.push(self.integer(positions, axes));
                    rest = after;
                }
            }
        }

        base_index.extend_from_slice(rest);
        base_index
    }

    fn reduce_axes(
        &mut self,
        op: ReduceOp,
        axes: &[usize],
        arg: &Term,
        index: &[IndexExpr],
    ) -> SpecExpr {
        let mut arg_index = Vec::with_capacity(arg.rank());
        let mut kept = index.iter();
        let mut reduced = Vec::new();

        for axis in 0..arg.rank() {
            match axes.contains(&axis) {
                true => {
                    let var = self.fresh.var("r");
                    arg_index.push(IndexExpr::Var(var.clone()));
                    reduced.push((var, arg.shape[axis].expr().clone()));
                }
                false => arg_index.push(kept.next().expect("one index per kept axis").clone()),
            }
        }

        let body = self.value(arg, &arg_index);
        reduced.into_iter().rev().fold(body, |body, (var, end)| {
            reduction(op, var, IndexExpr::Int(0), end, body)
        })
    }

    /// `[..., M, K] @ [..., K, N]`, either side possibly a vector.
    fn matmul(&mut self, left: &Term, right: &Term, index: &[IndexExpr]) -> SpecExpr {
        let k = self.fresh.var("k");
        let inner = IndexExpr::Var(k.clone());
        let extent = left.shape[left.rank() - 1].expr().clone();

        let (left_index, right_index) = match (left.rank(), right.rank()) {
            (1, 1) => (vec![inner.clone()], vec![inner]),
            (1, _) => {
                let mut right_index = index.to_vec();
                right_index.insert(right_index.len() - 1, inner.clone());
                (vec![inner], right_index)
            }
            (_, 1) => {
                let mut left_index = index.to_vec();
                left_index.push(inner.clone());
                (left_index, vec![inner])
            }
            _ => {
                let (batch, rows_cols) = index.split_at(index.len() - 2);
                let left_index = [batch, &[rows_cols[0].clone(), inner.clone()]].concat();
                let right_index = [batch, &[inner, rows_cols[1].clone()]].concat();
                (left_index, right_index)
            }
        };

        let product = SpecExpr::binary(
            BinaryOp::Mul,
            self.value(left, &left_index),
            self.value(right, &right_index),
        );
        reduction(ReduceOp::Sum, k, IndexExpr::Int(0), extent, product)
    }

    /// `exp(x - max) / sum(exp(x - max))` along `axis`.
    fn softmax(&mut self, arg: &Term, axis: usize, index: &[IndexExpr]) -> SpecExpr {
        let extent = arg.shape[axis].expr().clone();
        let along = |lowering: &mut Self, hint: &str| {
            let var = lowering.fresh.var(hint);
            let mut moved = index.to_vec();
            moved[axis] = IndexExpr::Var(var.clone());
            (var, lowering.value(arg, &moved))
        };

        let (max_var, max_body) = along(self, "m");
        let row_max = reduction(
            ReduceOp::Max,
            max_var,
            IndexExpr::Int(0),
            extent.clone(),
            max_body,
        );

        let copies = 2 * expr_size(&row_max, self.budget);
        self.budget = self.budget.saturating_sub(copies);
        let shifted_exp = |x: SpecExpr| {
            let difference = SpecExpr::binary(BinaryOp::Sub, x, row_max.clone());
            SpecExpr::unary(UnaryOp::Exp, difference)
        };

        let (sum_var, sum_body) = along(self, "s");
        let total = reduction(
            ReduceOp::Sum,
            sum_var,
            IndexExpr::Int(0),
            extent,
            shifted_exp(sum_body),
        );
        let numerator = shifted_exp(self.value(arg, index));
        SpecExpr::binary(BinaryOp::Div, numerator, total)
    }

    /// The parts laid end to end along `axis`; the `where`s on the position are decided
    /// while unfolding, so each element reads one part.
    fn cat(&mut self, parts: &[Term], axis: usize, index: &[IndexExpr]) -> SpecExpr {
        let position = &index[axis];
        let (last, leading) = parts.split_last().expect("cat has parts");

        let mut offset = IndexExpr::Int(0);
        let mut branches = Vec::new();
        for part in leading {
            let end = offset.clone() + part.shape[axis].expr().clone();
            let value = self.value(part, &moved_back(index, axis, &offset));
            branches.push((end.clone(), value));
            offset = end;
        }

        let last = self.value(last, &moved_back(index, axis, &offset));
        branches
            .into_iter()
            .rev()
            .fold(last, |otherwise, (end, then)| {
                let condition = Condition {
                    op: Comparison::Less,
                    lhs: SpecExpr::Integer(position.clone()),
                    rhs: SpecExpr::Integer(end),
                };
                SpecExpr::Where(Box::new(Select {
                    condition,
                    then,
                    otherwise,
                }))
            })
    }
}

fn reduction(
    op: ReduceOp,
    var: IndexVar,
    start: IndexExpr,
    end: IndexExpr,
    body: SpecExpr,
) -> SpecExpr {
    SpecExpr::Reduce(Box::new(Reduction {
        op,
        var,
        start,
        end,
        body,
    }))
}

/// The last `rank` index expressions: a broadcast operand's own axes.
fn trailing(index: &[IndexExpr], rank: usize) -> &[IndexExpr] {
    &index[index.len() - rank..]
}

fn shifted(start: &IndexExpr, position: &IndexExpr) -> IndexExpr {
    match start {
        IndexExpr::Int(0) => position.clone(),
        _ => start.clone() + position.clone(),
    }
}

fn moved_back(index: &[IndexExpr], axis: usize, offset: &IndexExpr) -> Vec<IndexExpr> {
    let mut moved = index.to_vec();
    moved[axis] = match offset {
        IndexExpr::Int(0) => index[axis].clone(),
        _ => index[axis].clone() - offset.clone(),
    };
    moved
}

/// The base's index for an element of `base.permute(axes)`.
fn permuted(axes: &[usize], index: &[IndexExpr]) -> Vec<IndexExpr> {
    let mut base_index = vec![IndexExpr::Int(0); index.len()];
    for (position, &axis) in axes.iter().enumerate() {
        base_index[axis] = index[position].clone();
    }
    base_index
}

/// The base's index for an element of a reshape: the element's row-major offset in the
/// new shape, taken apart over the base's shape.
fn reshaped(shape: &[Extent], base_shape: &[Extent], index: &[IndexExpr]) -> Vec<IndexExpr> {
    let flat =
        shape
            .iter()
            .zip(index)
            .fold(IndexExpr::Int(0), |flat, (extent, position)| match flat {
                IndexExpr::Int(0) => position.clone(),
                _ => flat * extent.expr().clone() + position.clone(),
            });

    let mut stride = IndexExpr::Int(1);
    let mut base_index = Vec::with_capacity(base_shape.len());
    for extent in base_shape.iter().rev() {
        let quotient = match &stride {
            IndexExpr::Int(1) => flat.clone(),
            _ => IndexExpr::binary(IndexOp::FloorDiv, flat.clone(), stride.clone()),
        };
        base_index.push(IndexExpr::binary(
            IndexOp::Mod,
            quotient,
            extent.expr().clone(),
        ));
        stride = stride * extent.expr().clone();
    }
    base_index.reverse();
    base_index
}

/// The nodes of `expr`, counted up to `limit`.
fn index_size(expr: &IndexExpr, limit: usize) -> usize {
    let children: Vec<&IndexExpr> = match expr {
        IndexExpr::Int(_) | IndexExpr::Var(_) | IndexExpr::Dim(_) => Vec::new(),
        IndexExpr::Read { indices, .. } => indices.iter().collect(),
        IndexExpr::Binary(_, left, right) => vec![left, right],
    };
    counted(children, limit, index_size)
}

/// The nodes of `expr` and of the integers it reads at, counted up to `limit`.
fn expr_size(expr: &SpecExpr, limit: usize) -> usize {
    let integers: Vec<&IndexExpr> = match expr {
        SpecExpr::Integer(index) => vec![index],
        SpecExpr::Read { indices, .. } => indices.iter().collect(),
        SpecExpr::Reduce(reduction) => vec![&reduction.start, &reduction.end],
        _ => Vec::new(),
    };
    let size = counted(integers, limit, index_size);
    size + counted(expr.children(), limit.saturating_sub(size), expr_size) - 1
}

fn counted<T>(children: Vec<&T>, limit: usize, size: fn(&T, usize) -> usize) -> usize {
    let mut total = 1;
    for child in children {
        if total >= limit {
            break;
        }
        total += size(child, limit - total);
    }
    total.min(limit.max(1))
}
