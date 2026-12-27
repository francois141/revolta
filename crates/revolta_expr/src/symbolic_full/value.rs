//! Each operation's value, computed as it is built by lowering it over placeholders.

use super::node::{ExprArena, ExprId, ExprNode, Type};
use crate::lower::Lowering;
use crate::lowering::lower_operation;
use crate::symbolic_simplified as simplified;

impl ExprArena {
    /// Push the operation `node` of type `ty` and record its value.
    pub(super) fn operation(&mut self, ty: Type, node: ExprNode) -> ExprId {
        let value = self.evaluate(ty, &node);
        self.push_operation(node, ty, value)
    }

    /// What lowering makes of `node` when that is a constant, an operand or an input element.
    /// Each operand stands in as its constant value, or else as an opaque symbol: lowering's
    /// folds yield those three from no other property of their operands.
    fn evaluate(&mut self, ty: Type, node: &ExprNode) -> Option<ExprId> {
        let Self {
            nodes,
            strings,
            values,
            types: _,
            scratch,
        } = self;
        let value_of = |id: ExprId| values[id];

        let mut children = [ExprId(0); 3];
        let mut child_count = 0;
        node.for_each_child(|child| {
            children[child_count] = value_of(child);
            child_count += 1;
        });
        let children = &children[..child_count];

        // Pure arithmetic over non-constant operands cannot fold to a constant or an operand.
        if matches!(
            node,
            ExprNode::Add(..) | ExprNode::Sub(..) | ExprNode::Mul(..) | ExprNode::Fma(..)
        ) && children
            .iter()
            .all(|&child_value| !nodes[child_value].is_constant())
        {
            return None;
        }

        scratch.clear();
        let mut placeholders = [(ExprId(0), simplified::ExprId(0)); 3];
        let mut placeholder_count = 0;
        for &value in children {
            if placeholders[..placeholder_count]
                .iter()
                .all(|&(seen, _)| seen != value)
            {
                placeholders[placeholder_count] = (value, placeholder(scratch, &nodes[value]));
                placeholder_count += 1;
            }
        }
        let placeholders = &placeholders[..placeholder_count];

        let placeholder_of = |child: ExprId| {
            let value = value_of(child);
            placeholders
                .iter()
                .find(|&&(seen, _)| seen == value)
                .map(|&(_, placeholder)| placeholder)
                .expect("every child has a placeholder")
        };
        let result = lower_operation(scratch, node, ty, placeholder_of, strings, Lowering::Folded)?;

        if let Some(&(operand, _)) = placeholders.iter().find(|&&(_, p)| p == result) {
            return Some(operand);
        }
        let value = match self.scratch.node(result) {
            simplified::ExprNode::IntConst(v) => ExprNode::IntConst(*v),
            simplified::ExprNode::RealConst(v) => ExprNode::RealConst(v.clone()),
            simplified::ExprNode::BoolConst(v) => ExprNode::BoolConst(*v),
            simplified::ExprNode::InputElement { index, .. } => {
                let ExprNode::SymbolicRead { array, .. } = node else {
                    unreachable!("only a symbolic read lowers to an input element")
                };
                ExprNode::InputElement {
                    array: *array,
                    index: *index,
                }
            }
            _ => return None,
        };
        Some(self.atom(value))
    }
}

/// The scratch node an operand with value node `value` stands in as. An integer-valued operation
/// keeps its kind, since rounding one is the identity.
fn placeholder(scratch: &mut simplified::ExprArena, value: &ExprNode) -> simplified::ExprId {
    let opaque = |scratch: &mut simplified::ExprArena| {
        let index = scratch.node_count() as u64;
        scratch.push(simplified::ExprNode::Symbol(simplified::SymbolId(index)))
    };
    match value {
        ExprNode::IntConst(v) => scratch.push(simplified::ExprNode::IntConst(*v)),
        ExprNode::RealConst(real) => scratch.push(simplified::ExprNode::RealConst(real.clone())),
        ExprNode::BoolConst(v) => scratch.push(simplified::ExprNode::BoolConst(*v)),
        ExprNode::RoundEven(_) | ExprNode::Trunc(_) | ExprNode::Floor(_) | ExprNode::ToFloat(_) => {
            let symbol = opaque(scratch);
            scratch.push(simplified::ExprNode::ToFloat(symbol))
        }
        _ => opaque(scratch),
    }
}
