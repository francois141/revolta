//! Lower reachable full-IR output expressions into constant-folded simplified expressions.

use std::collections::HashMap;
use std::fmt;

use id_collections::{Count, IdVec};

use crate::lowering::lower_typed_operation;
use crate::outputs::{FullOutputs, SymbolicOutputs};
use crate::symbolic_full as full;
use crate::symbolic_simplified as simplified;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LowerError {
    /// Opaque bitwise operations require 32-bit word operands so each operator has one width.
    BitwiseWidth {
        operation: &'static str,
        ty: full::Type,
    },
}

impl fmt::Display for LowerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LowerError::BitwiseWidth { operation, ty } => write!(
                formatter,
                "the bitwise operation {operation} has type {ty:?}, but only 32-bit words are \
                 supported"
            ),
        }
    }
}

impl std::error::Error for LowerError {}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Lowering {
    /// Fold f32-rounded base-2 `exp` and `log` idioms into natural `exp` and `log`.
    #[default]
    Folded,
    /// Rewrite `exp2` and `log2` using exact `log(2)` without folding rounded constants.
    Exact,
}

pub(crate) fn lower(
    full_outputs: &FullOutputs,
    mode: Lowering,
) -> Result<SymbolicOutputs, LowerError> {
    let full_arena = &full_outputs.arena;
    let is_reachable = reachable_nodes(full_outputs);
    let mut simplified_arena = simplified::ExprArena::new();
    let mut string_map = HashMap::new();
    let mut simplified_ids = IdVec::from_count_with(is_reachable.count(), |_| None);

    for full_id in is_reachable.count() {
        if !is_reachable[full_id] {
            continue;
        }

        let simplified_id = match (full_arena.value(full_id), full_arena.ty(full_id)) {
            (folded_id, _) if folded_id != full_id => {
                simplified_ids[folded_id].expect("folded values precede their nodes")
            }
            (_, None) => lower_atom(&mut simplified_arena, full_arena, full_id, &mut string_map),
            (_, Some(operation_type)) => lower_typed_operation(
                &mut simplified_arena,
                full_arena,
                full_id,
                operation_type,
                |child_id| simplified_ids[child_id].expect("children precede their parents"),
                mode,
            )?,
        };
        simplified_ids[full_id] = Some(simplified_id);
    }

    let remap_array_elements = |elements: &[(u64, full::ExprId)]| {
        elements
            .iter()
            .map(|&(element_index, full_root)| {
                let simplified_root =
                    simplified_ids[full_root].expect("every output root is reachable");
                (element_index, simplified_root)
            })
            .collect()
    };
    let simplified_outputs = full_outputs
        .outputs
        .iter()
        .map(|(array_name, elements)| (array_name.clone(), remap_array_elements(elements)))
        .collect();

    Ok(SymbolicOutputs {
        arena: simplified_arena,
        outputs: simplified_outputs,
    })
}

fn reachable_nodes(full_outputs: &FullOutputs) -> IdVec<full::ExprId, bool> {
    let node_count =
        u32::try_from(full_outputs.arena.node_count()).expect("an arena's ids are u32");
    let mut is_reachable = IdVec::from_count_with(Count::from_value(node_count), |_| false);
    for &(_, output_root) in full_outputs
        .outputs
        .iter()
        .flat_map(|(_, elements)| elements)
    {
        is_reachable[output_root] = true;
    }

    // Children and folded values precede their parents, so one reverse pass marks every live node.
    for full_id in is_reachable.count().into_iter().rev() {
        if !is_reachable[full_id] {
            continue;
        }
        let folded_id = full_outputs.arena.value(full_id);
        if folded_id != full_id {
            is_reachable[folded_id] = true;
        } else {
            full_outputs
                .arena
                .node(full_id)
                .for_each_child(|child_id| is_reachable[child_id] = true);
        }
    }
    is_reachable
}

fn lower_atom(
    simplified_arena: &mut simplified::ExprArena,
    full_arena: &full::ExprArena,
    full_id: full::ExprId,
    string_map: &mut HashMap<full::StringId, simplified::StringId>,
) -> simplified::ExprId {
    let mut intern_in_simplified =
        |arena: &mut simplified::ExprArena, full_string_id: full::StringId| {
            *string_map
                .entry(full_string_id)
                .or_insert_with(|| arena.intern_string(full_arena.string(full_string_id)))
        };

    match full_arena.node(full_id) {
        full::ExprNode::IntConst(int_value) => simplified_arena.int(*int_value),
        full::ExprNode::RealConst(real_value) => simplified_arena.real(real_value.clone()),
        full::ExprNode::BoolConst(bool_value) => simplified_arena.bool_val(*bool_value),
        full::ExprNode::Symbol(symbol_id) => {
            simplified_arena.push(simplified::ExprNode::Symbol(*symbol_id))
        }
        full::ExprNode::ParamSymbol(param_name_id) => {
            let simplified_name_id = intern_in_simplified(simplified_arena, *param_name_id);
            simplified_arena.push(simplified::ExprNode::ParamSymbol(simplified_name_id))
        }
        full::ExprNode::InputElement {
            array: array_name_id,
            index: element_index,
        } => {
            let simplified_array_id = intern_in_simplified(simplified_arena, *array_name_id);
            simplified_arena.input_element(simplified_array_id, *element_index)
        }
        full::ExprNode::Discarded => simplified_arena.discarded(),
        full::ExprNode::Undefined => simplified_arena.undefined(),
        other => unreachable!("untyped full-IR node must be an atom, got {other:?}"),
    }
}
