//! Each operation's value, computed as it is built by lowering it over placeholders.

use super::node::{ExprArena, ExprId, ExprNode, Type};
use crate::lower::Lowering;
use crate::lowering::lower_operation;
use crate::symbolic_simplified::{self as simplified, DomainFact};

impl ExprArena {
    /// Push the operation `node` of type `ty` and record its value and domain fact.
    pub(super) fn operation(&mut self, ty: Type, node: ExprNode) -> ExprId {
        let (value, fact) = self.evaluate(ty, &node);
        self.push_operation(node, ty, value, fact)
    }

    /// What lowering makes of `node` when that is a constant, an operand, or an input element,
    /// together with `node`'s finiteness and positivity fact from [`simplified::ExprArena`].
    fn evaluate(&mut self, ty: Type, node: &ExprNode) -> (Option<ExprId>, DomainFact) {
        let Self {
            nodes,
            strings,
            values,
            domain_facts,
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
            let fact = match node {
                ExprNode::Add(..) | ExprNode::Mul(..) => {
                    domain_facts[children[0]].add_or_mul(domain_facts[children[1]])
                }
                ExprNode::Sub(..) => {
                    domain_facts[children[0]].sub_or_min(domain_facts[children[1]])
                }
                ExprNode::Fma(..) => domain_facts[children[0]]
                    .add_or_mul(domain_facts[children[1]])
                    .add_or_mul(domain_facts[children[2]]),
                _ => unreachable!(),
            };
            return (None, fact);
        }

        scratch.clear();
        let mut placeholders = [(ExprId(0), simplified::ExprId(0)); 3];
        let mut placeholder_count = 0;
        for &value in children {
            if placeholders[..placeholder_count]
                .iter()
                .all(|&(seen, _)| seen != value)
            {
                let stand_in = placeholder(scratch, &nodes[value], domain_facts[value]);
                placeholders[placeholder_count] = (value, stand_in);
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
        let Some(result) =
            lower_operation(scratch, node, ty, placeholder_of, strings, Lowering::Folded)
        else {
            return (None, DomainFact::Unknown);
        };

        if let Some(&(operand, _)) = placeholders.iter().find(|&&(_, p)| p == result) {
            return (Some(operand), domain_facts[operand]);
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
            _ => return (None, self.scratch.domain_fact(result)),
        };
        let atom_id = self.atom(value);
        (Some(atom_id), self.domain_facts[atom_id])
    }
}

/// Stand-in node for `value` in `scratch` that preserves constants, integer rounding status, and
/// `fact` (`Exp(Symbol)` when positive, `Symbol` when finite, `Log(Symbol)` when unknown).
fn placeholder(
    scratch: &mut simplified::ExprArena,
    value: &ExprNode,
    fact: DomainFact,
) -> simplified::ExprId {
    match value {
        ExprNode::IntConst(v) => scratch.push(simplified::ExprNode::IntConst(*v)),
        ExprNode::RealConst(real) => scratch.push(simplified::ExprNode::RealConst(real.clone())),
        ExprNode::BoolConst(v) => scratch.push(simplified::ExprNode::BoolConst(*v)),
        ExprNode::Undefined => scratch.undefined(),
        ExprNode::RoundEven(_) | ExprNode::Trunc(_) | ExprNode::Floor(_) | ExprNode::ToFloat(_) => {
            let inner = stand_in_for_fact(scratch, fact);
            scratch.push(simplified::ExprNode::ToFloat(inner))
        }
        _ => stand_in_for_fact(scratch, fact),
    }
}

fn stand_in_for_fact(scratch: &mut simplified::ExprArena, fact: DomainFact) -> simplified::ExprId {
    let index = scratch.node_count() as u64;
    let symbol = scratch.push(simplified::ExprNode::Symbol(simplified::SymbolId(index)));
    match fact {
        DomainFact::Positive => scratch.push(simplified::ExprNode::Exp(symbol)),
        DomainFact::Finite => symbol,
        DomainFact::Unknown => scratch.push(simplified::ExprNode::Log(symbol)),
    }
}
