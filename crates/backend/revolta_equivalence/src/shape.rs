//! Which checked elements state the same equivalence: their reference and optimized
//! expressions coincide once every symbolic atom is renamed in order of first use.
//!
//! The decision procedure treats every atom as a free variable, so its verdict on one such
//! element is its verdict on all of them, and each group is solved once.

use std::collections::HashMap;
use std::mem::{Discriminant, discriminant};
use std::num::NonZeroUsize;

use id_collections::IdVec;
use revolta_expr::{ExprArena, ExprId, ExprNode, Real, SymbolRef};

/// One step of a pair's preorder walk; `Shared(n)` is the `n`-th node already walked.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Token<'a> {
    Node(Discriminant<ExprNode>),
    Int(i64),
    Real(&'a Real),
    Bool(bool),
    Array(&'a str),
    Variable(usize),
    Shared(NonZeroUsize),
}

#[derive(Default)]
struct ShapeScratch<'a> {
    numbers: IdVec<ExprId, Option<NonZeroUsize>>,
    visited: Vec<ExprId>,
    stack: Vec<ExprId>,
    variables: HashMap<SymbolRef<'a>, usize>,
    tokens: Vec<Token<'a>>,
}

/// Fill `scratch.tokens` for `(reference, optimized)`: equal for two pairs exactly when they are
/// the same DAGs up to a renaming of their atoms.
fn shape<'a>(
    reference: (&'a ExprArena, ExprId),
    optimized: (&'a ExprArena, ExprId),
    scratch: &mut ShapeScratch<'a>,
) {
    scratch.tokens.clear();
    scratch.variables.clear();
    let mut walked = 0;

    // Atoms share a renaming across the pair, while node IDs are local to each arena.
    for (arena, root) in [reference, optimized] {
        scratch.stack.push(root);

        while let Some(id) = scratch.stack.pop() {
            if let Some(number) = scratch.numbers[id] {
                scratch.tokens.push(Token::Shared(number));
                continue;
            }
            walked += 1;
            scratch.numbers[id] = NonZeroUsize::new(walked);
            scratch.visited.push(id);

            let node = arena.node(id);
            scratch.tokens.push(Token::Node(discriminant(node)));

            if let Some(symbol) = node.symbol_ref(arena) {
                let next = scratch.variables.len();
                let variable = *scratch.variables.entry(symbol).or_insert(next);
                scratch.tokens.push(Token::Variable(variable));
            }
            match node {
                ExprNode::IntConst(value) => scratch.tokens.push(Token::Int(*value)),
                ExprNode::RealConst(value) => scratch.tokens.push(Token::Real(value)),
                ExprNode::BoolConst(value) => scratch.tokens.push(Token::Bool(*value)),
                ExprNode::SymbolicRead { array, .. } => {
                    scratch.tokens.push(Token::Array(arena.string(*array)));
                }
                _ => {}
            }

            let start = scratch.stack.len();
            node.for_each_child(|child| scratch.stack.push(child));
            scratch.stack[start..].reverse();
        }

        for id in scratch.visited.drain(..) {
            scratch.numbers[id] = None;
        }
    }
}

/// For each element, the position of the first element stating the same equivalence
/// (its own position when it is the first).
pub(crate) fn representatives(
    reference: &ExprArena,
    optimized: &ExprArena,
    elements: impl IntoIterator<Item = (ExprId, ExprId)>,
) -> Vec<usize> {
    let mut first: HashMap<Vec<Token<'_>>, usize> = HashMap::new();
    let max_nodes = reference.node_count().max(optimized.node_count());
    let mut scratch = ShapeScratch {
        numbers: IdVec::from_vec(vec![None; max_nodes]),
        ..ShapeScratch::default()
    };

    elements
        .into_iter()
        .enumerate()
        .map(|(position, (ref_root, opt_root))| {
            shape((reference, ref_root), (optimized, opt_root), &mut scratch);
            if let Some(&representative) = first.get(scratch.tokens.as_slice()) {
                return representative;
            }
            first.insert(scratch.tokens.clone(), position);
            position
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_equal_up_to_renaming_their_atoms_share_a_representative() {
        let mut arena = ExprArena::new();
        let element = |arena: &mut ExprArena, array: &str, index| {
            let array = arena.intern_string(array);
            arena.input_element(array, index)
        };
        let pair = |arena: &mut ExprArena, i, j| {
            let (a, b) = (element(arena, "a", i), element(arena, "b", j));
            let product = arena.mul(a, b);
            let sum = arena.add(product, a);
            let one = arena.int(1);
            let shifted = arena.add(b, one);
            (sum, arena.mul(a, shifted))
        };

        let first = pair(&mut arena, 0, 0);
        let renamed = pair(&mut arena, 1, 1);
        let aliased = pair(&mut arena, 2, 2);
        let a3 = element(&mut arena, "a", 3);
        let collapsed = {
            let square = arena.mul(a3, a3);
            let sum = arena.add(square, a3);
            (sum, aliased.1)
        };

        let elements = [first, renamed, collapsed, aliased];
        assert_eq!(representatives(&arena, &arena, elements), [0, 0, 2, 0]);
    }
}
