//! Terms to core expressions: the value of a whole-tensor term at one element, given an
//! index expression per axis. Checking has already ruled out every error but size.

use crate::core::{
    BinaryOp, Comparison, Condition, Fresh, IndexExpr, IndexOp, IndexVar, ReduceOp, Reduction,
    Select, SpecExpr, UnaryOp,
};

use crate::limits::MAX_FORMULA_NODES;

use super::shape::Extent;
use super::term::{Domain, Item, SubscriptBase, Term, TermKind};

/// The formula of `term`'s element at `index`, one index expression per axis, or `None`
/// when it has more than `MAX_FORMULA_NODES` nodes. An integer term stays an integer, so
/// subscripts can read it.
pub(super) fn lower(fresh: &mut Fresh, term: &Term, index: &[IndexExpr]) -> Option<SpecExpr> {
    let mut lowering = Lowering {
        fresh,
        budget: MAX_FORMULA_NODES,
    };
    let lowered = match term.domain {
        Domain::Integer => lowering.integer(term, index).map(SpecExpr::Integer),
        Domain::Value => lowering.value(term, index),
    };
    lowered.ok()
}

/// The formula grew past `MAX_FORMULA_NODES` nodes.
struct Exhausted;

/// Terms share their parts, but each element's formula is a tree, so nested calls and
/// reshapes can multiply its size. Every node built, and every copy of one, is taken
/// from the budget.
struct Lowering<'a> {
    fresh: &'a mut Fresh,
    budget: usize,
}

impl Lowering<'_> {
    /// Takes `size` nodes from the budget.
    fn spend(&mut self, size: usize) -> Result<(), Exhausted> {
        match self.budget.checked_sub(size) {
            Some(left) if left > 0 => {
                self.budget = left;
                Ok(())
            }
            _ => Err(Exhausted),
        }
    }

    /// A node lowered at `index`, which it copies.
    fn spend_node(&mut self, index: &[IndexExpr]) -> Result<(), Exhausted> {
        let limit = self.budget;
        let copied: usize = index
            .iter()
            .map(|position| index_size(position, limit))
            .sum();
        self.spend(1 + copied)
    }

    fn copy(&mut self, expr: &SpecExpr) -> Result<SpecExpr, Exhausted> {
        self.spend(expr_size(expr, self.budget))?;
        Ok(expr.clone())
    }

    fn copy_integer(&mut self, expr: &IndexExpr) -> Result<IndexExpr, Exhausted> {
        self.spend(index_size(expr, self.budget))?;
        Ok(expr.clone())
    }

    /// The value of `term` at `index`, one index expression per axis.
    fn value(&mut self, term: &Term, index: &[IndexExpr]) -> Result<SpecExpr, Exhausted> {
        debug_assert_eq!(term.rank(), index.len());
        self.spend_node(index)?;
        self.lowered_value(term, index)
    }

    fn lowered_value(&mut self, term: &Term, index: &[IndexExpr]) -> Result<SpecExpr, Exhausted> {
        if term.domain == Domain::Integer {
            return match term.kind.as_ref() {
                TermKind::Int(value) => Ok(SpecExpr::Int(*value)),
                _ => Ok(SpecExpr::Integer(self.integer(term, index)?)),
            };
        }

        Ok(match term.kind.as_ref() {
            TermKind::Real(value) => SpecExpr::Real(*value),
            TermKind::Param(name) => SpecExpr::Param(name.clone()),
            TermKind::Unwritten => SpecExpr::Unwritten,
            TermKind::Tensor(tensor) => SpecExpr::Read {
                tensor: tensor.clone(),
                indices: index.to_vec(),
            },
            TermKind::Subscript { base, items } => {
                let base_index = self.base_index(items, index)?;
                match base {
                    SubscriptBase::Tensor(tensor) => SpecExpr::Read {
                        tensor: tensor.clone(),
                        indices: base_index,
                    },
                    SubscriptBase::Term(base) => self.value(base, &base_index)?,
                }
            }
            TermKind::Permute { base, axes } => self.value(base, &permuted(axes, index))?,
            TermKind::Reshape(base) => {
                let base_index = reshaped(&term.shape, &base.shape, index);
                self.value(base, &base_index)?
            }
            TermKind::Unary(op, operand) => SpecExpr::unary(*op, self.value(operand, index)?),
            TermKind::Binary(op, left, right) => {
                let left = self.value(left, trailing(index, left.rank()))?;
                let right = self.value(right, trailing(index, right.rank()))?;
                SpecExpr::binary(*op, left, right)
            }
            TermKind::Where { op, operands } => {
                let [lhs, rhs, then, otherwise] = operands.as_ref();
                let mut operand = |t: &Term| self.value(t, trailing(index, t.rank()));
                let condition = Condition {
                    op: *op,
                    lhs: operand(lhs)?,
                    rhs: operand(rhs)?,
                };
                let (then, otherwise) = (operand(then)?, operand(otherwise)?);
                SpecExpr::Where(Box::new(Select {
                    condition,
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
                let start = self.integer(start, &[])?;
                let end = self.integer(end, &[])?;
                let body = self.value(body, index)?;
                reduction(*op, var.clone(), start, end, body)
            }
            TermKind::ReduceAxes { op, axes, arg } => self.reduce_axes(*op, axes, arg, index)?,
            TermKind::MatMul(left, right) => self.matmul(left, right, index)?,
            TermKind::Softmax { arg, axis } => self.softmax(arg, *axis, index)?,
            TermKind::Gather {
                source,
                index: positions,
                axis,
            } => {
                let mut source_index = index.to_vec();
                source_index[*axis] = self.integer(positions, index)?;
                self.value(source, &source_index)?
            }
            TermKind::Cat { parts, axis } => self.cat(parts, *axis, index)?,
            TermKind::Int(_)
            | TermKind::Var(_)
            | TermKind::Dim(_)
            | TermKind::Extent(_)
            | TermKind::IntBinary(..) => unreachable!("integer terms are lowered by `integer`"),
        })
    }

    /// The integer `term` is at `index`.
    fn integer(&mut self, term: &Term, index: &[IndexExpr]) -> Result<IndexExpr, Exhausted> {
        debug_assert_eq!(term.domain, Domain::Integer);
        self.spend_node(index)?;

        Ok(match term.kind.as_ref() {
            TermKind::Int(value) => IndexExpr::Int(*value),
            TermKind::Var(var) => IndexExpr::Var(var.clone()),
            TermKind::Dim(dim) => IndexExpr::Dim(dim.clone()),
            TermKind::Extent(extent) => extent.expr().clone(),
            TermKind::Tensor(tensor) => IndexExpr::Read {
                tensor: tensor.clone(),
                indices: index.to_vec(),
            },
            TermKind::Subscript { base, items } => {
                let base_index = self.base_index(items, index)?;
                match base {
                    SubscriptBase::Tensor(tensor) => IndexExpr::Read {
                        tensor: tensor.clone(),
                        indices: base_index,
                    },
                    SubscriptBase::Term(base) => self.integer(base, &base_index)?,
                }
            }
            TermKind::Permute { base, axes } => self.integer(base, &permuted(axes, index))?,
            TermKind::Reshape(base) => {
                let base_index = reshaped(&term.shape, &base.shape, index);
                self.integer(base, &base_index)?
            }
            TermKind::IntBinary(op, left, right) => {
                let left = self.integer(left, trailing(index, left.rank()))?;
                let right = self.integer(right, trailing(index, right.rank()))?;
                IndexExpr::binary(*op, left, right)
            }
            TermKind::Real(_)
            | TermKind::Param(_)
            | TermKind::Unwritten
            | TermKind::Unary(..)
            | TermKind::Binary(..)
            | TermKind::Where { .. }
            | TermKind::Generate { .. }
            | TermKind::ReduceAxes { .. }
            | TermKind::MatMul(..)
            | TermKind::Softmax { .. }
            | TermKind::Gather { .. }
            | TermKind::Cat { .. } => {
                unreachable!("checking gives these terms the value domain")
            }
        })
    }

    /// The base's index for a subscripted element: each item takes the base's next axis,
    /// and the axes after the last item pass through.
    fn base_index(
        &mut self,
        items: &[Item],
        index: &[IndexExpr],
    ) -> Result<Vec<IndexExpr>, Exhausted> {
        let mut base_index = Vec::new();
        let mut rest = index;

        for item in items {
            match item {
                Item::At(position) => base_index.push(self.integer(position, &[])?),
                Item::Slice { start } => {
                    base_index.push(shifted(start, &rest[0]));
                    rest = &rest[1..];
                }
                Item::Gather(positions) => {
                    let (axes, after) = rest.split_at(positions.rank());
                    base_index.push(self.integer(positions, axes)?);
                    rest = after;
                }
            }
        }

        base_index.extend_from_slice(rest);
        Ok(base_index)
    }

    fn reduce_axes(
        &mut self,
        op: ReduceOp,
        axes: &[usize],
        arg: &Term,
        index: &[IndexExpr],
    ) -> Result<SpecExpr, Exhausted> {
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

        let body = self.value(arg, &arg_index)?;
        Ok(reduced.into_iter().rev().fold(body, |body, (var, end)| {
            reduction(op, var, IndexExpr::Int(0), end, body)
        }))
    }

    /// `[..., M, K] @ [..., K, N]`, either side possibly a vector.
    fn matmul(
        &mut self,
        left: &Term,
        right: &Term,
        index: &[IndexExpr],
    ) -> Result<SpecExpr, Exhausted> {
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
            self.value(left, &left_index)?,
            self.value(right, &right_index)?,
        );
        Ok(reduction(
            ReduceOp::Sum,
            k,
            IndexExpr::Int(0),
            extent,
            product,
        ))
    }

    /// `exp(x - max) / sum(exp(x - max))` along `axis`. The row's max appears twice, as
    /// two copies of one formula.
    fn softmax(
        &mut self,
        arg: &Term,
        axis: usize,
        index: &[IndexExpr],
    ) -> Result<SpecExpr, Exhausted> {
        let extent = arg.shape[axis].expr().clone();
        let along = |lowering: &mut Self, hint: &str| {
            let var = lowering.fresh.var(hint);
            let mut moved = index.to_vec();
            moved[axis] = IndexExpr::Var(var.clone());
            Ok((var, lowering.value(arg, &moved)?))
        };

        let (max_var, max_body) = along(self, "m")?;
        let row_max = reduction(
            ReduceOp::Max,
            max_var,
            IndexExpr::Int(0),
            extent.clone(),
            max_body,
        );
        let shifted_exp = |x: SpecExpr, row_max: SpecExpr| {
            let difference = SpecExpr::binary(BinaryOp::Sub, x, row_max);
            SpecExpr::unary(UnaryOp::Exp, difference)
        };

        let (sum_var, sum_body) = along(self, "s")?;
        let total = reduction(
            ReduceOp::Sum,
            sum_var,
            IndexExpr::Int(0),
            extent,
            shifted_exp(sum_body, self.copy(&row_max)?),
        );
        let numerator = shifted_exp(self.value(arg, index)?, row_max);
        Ok(SpecExpr::binary(BinaryOp::Div, numerator, total))
    }

    /// The parts laid end to end along `axis`; the `where`s on the position are decided
    /// while unfolding, so each element reads one part.
    fn cat(
        &mut self,
        parts: &[Term],
        axis: usize,
        index: &[IndexExpr],
    ) -> Result<SpecExpr, Exhausted> {
        let (last, leading) = parts.split_last().expect("cat has parts");

        let mut offset = IndexExpr::Int(0);
        let mut branches = Vec::new();
        for part in leading {
            let end = offset.clone() + part.shape[axis].expr().clone();
            let value = self.value(part, &moved_back(index, axis, &offset))?;
            let position = self.copy_integer(&index[axis])?;
            branches.push((position, end.clone(), value));
            offset = end;
        }

        let last = self.value(last, &moved_back(index, axis, &offset))?;
        Ok(branches
            .into_iter()
            .rev()
            .fold(last, |otherwise, (position, end, then)| {
                let condition = Condition {
                    op: Comparison::Less,
                    lhs: SpecExpr::Integer(position),
                    rhs: SpecExpr::Integer(end),
                };
                SpecExpr::Where(Box::new(Select {
                    condition,
                    then,
                    otherwise,
                }))
            }))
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

/// A node of a formula: a value, or an integer it reads at.
enum Node<'a> {
    Value(&'a SpecExpr),
    Integer(&'a IndexExpr),
}

/// The nodes of a formula, counted up to `limit`, so that measuring a large copy costs no
/// more than the budget it would exceed.
fn size(root: Node, limit: usize) -> usize {
    let mut pending = vec![root];
    let mut size = 0;
    while size < limit
        && let Some(node) = pending.pop()
    {
        size += 1;
        match node {
            Node::Value(expr) => {
                pending.extend(expr.integers().into_iter().map(Node::Integer));
                pending.extend(expr.children().into_iter().map(Node::Value));
            }
            Node::Integer(expr) => pending.extend(expr.children().into_iter().map(Node::Integer)),
        }
    }
    size
}

fn expr_size(expr: &SpecExpr, limit: usize) -> usize {
    size(Node::Value(expr), limit)
}

fn index_size(expr: &IndexExpr, limit: usize) -> usize {
    size(Node::Integer(expr), limit)
}
