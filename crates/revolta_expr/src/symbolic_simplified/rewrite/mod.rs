//! Rewrite compiler activation idioms and polynomial approximations into canonical expression
//! nodes before equivalence checking. Never applied to Lean proof obligations.

mod erf;
mod exp;
mod gelu;
mod log;
mod patterns;
mod piecewise;
mod tanh;

use std::borrow::Cow;
use std::collections::HashMap;

use id_collections::{Count, IdVec};

use crate::{ExprArena, ExprId};

/// Rewrite matching activation subtrees and return the updated arena, or `None` without cloning
/// `source_arena` when no pattern matches.
pub fn rewrite_activations(source_arena: &ExprArena, roots: &mut [ExprId]) -> Option<ExprArena> {
    let mut rewrite_map = RewriteMap::from_reachable(source_arena, roots.iter().copied());
    let mut working_arena = Cow::Borrowed(source_arena);

    for node_id in rewrite_map.states.count() {
        if rewrite_map.states[node_id] == NodeState::Unreached {
            continue;
        }

        let rebuilt_id = rewrite_map.rebuild_children(&mut working_arena, node_id);
        let replacement_id = REWRITE_RULES
            .iter()
            .find_map(|rule| rule(&mut working_arena, rebuilt_id))
            .unwrap_or(rebuilt_id);

        if replacement_id != node_id {
            rewrite_map.record(node_id, replacement_id);
        }
    }

    let Cow::Owned(rewritten_arena) = working_arena else {
        return None;
    };

    for root in roots {
        *root = rewrite_map.resolve(*root);
    }
    Some(rewritten_arena)
}

type RewriteRule = fn(&mut Cow<'_, ExprArena>, ExprId) -> Option<ExprId>;

const REWRITE_RULES: &[RewriteRule] = &[
    gelu::torch_gelu,
    piecewise::hardtanh,
    piecewise::leaky_relu,
    piecewise::softshrink,
    piecewise::elu,
    exp::denormal_exp,
    log::denormal_log,
    exp::accurate_exp,
    tanh::libdevice_tanh,
    tanh::ocml_tanh,
    exp::ocml_expm1,
    erf::libdevice_erf,
    erf::ocml_erf,
    erf::abramowitz_stegun_erf,
    log::libdevice_log,
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum NodeState {
    Unreached,
    Reached,
    Replaced,
}

struct RewriteMap {
    states: IdVec<ExprId, NodeState>,
    replacements: HashMap<ExprId, ExprId>,
}

impl RewriteMap {
    fn from_reachable(arena: &ExprArena, roots: impl IntoIterator<Item = ExprId>) -> Self {
        let node_count = u32::try_from(arena.node_count()).expect("arena node count fits in u32");
        let mut states =
            IdVec::from_count_with(Count::from_value(node_count), |_| NodeState::Unreached);

        for root in roots {
            states[root] = NodeState::Reached;
        }

        // Arena children precede their parents, so one reverse sweep marks every reachable node.
        for node_id in states.count().into_iter().rev() {
            if states[node_id] == NodeState::Reached {
                arena
                    .node(node_id)
                    .for_each_child(|child_id| states[child_id] = NodeState::Reached);
            }
        }

        Self {
            states,
            replacements: HashMap::new(),
        }
    }

    fn rebuild_children(&self, arena: &mut Cow<'_, ExprArena>, node_id: ExprId) -> ExprId {
        if self.replacements.is_empty() {
            return node_id;
        }
        let mut child_changed = false;
        arena.node(node_id).for_each_child(|child_id| {
            child_changed |= self.states[child_id] == NodeState::Replaced;
        });

        if child_changed {
            arena
                .to_mut()
                .push_unfolded_with_children(node_id, |child_id| self.resolve(child_id))
        } else {
            node_id
        }
    }

    fn resolve(&self, node_id: ExprId) -> ExprId {
        match self.states[node_id] {
            NodeState::Replaced => self.replacements[&node_id],
            NodeState::Unreached | NodeState::Reached => node_id,
        }
    }

    fn record(&mut self, original_id: ExprId, replacement_id: ExprId) {
        self.states[original_id] = NodeState::Replaced;
        self.replacements.insert(original_id, replacement_id);
    }
}
