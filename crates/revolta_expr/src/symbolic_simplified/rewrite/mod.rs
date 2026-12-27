//! Rewrite compiler activation idioms and polynomial approximations into canonical expression
//! nodes before equivalence checking. Never applied to Lean proof obligations.

mod accurate_exp;
mod denormal_exp;
mod denormal_log;
mod elu;
mod erf;
mod gelu;
mod hardtanh;
mod leaky_relu;
mod libdevice_log;
mod libdevice_tanh;
mod node;
mod ocml_expm1;
mod ocml_tanh;
mod patterns;
mod softshrink;

use std::borrow::Cow;
use std::collections::HashMap;

use id_collections::{Count, IdVec};

use crate::{ExprArena, ExprId};

/// Rewrites in place and returns `None` without cloning `arena` when no pattern matches.
pub fn rewrite_activations(arena: &ExprArena, roots: &mut [ExprId]) -> Option<ExprArena> {
    let mut rewrites = RewriteMap::from_reachable(arena, roots.iter().copied());
    let mut arena = Cow::Borrowed(arena);

    for id in rewrites.states.count() {
        if rewrites.states[id] == NodeState::Unreached {
            continue;
        }

        let updated = rewrites.rebuild_children(&mut arena, id);
        let target = match_rewrite(&mut arena, updated).unwrap_or(updated);

        if target != id {
            rewrites.record(id, target);
        }
    }

    let Cow::Owned(arena) = arena else {
        return None;
    };

    for root in roots {
        *root = rewrites.resolve(*root);
    }
    Some(arena)
}

fn match_rewrite(arena: &mut Cow<'_, ExprArena>, id: ExprId) -> Option<ExprId> {
    if let Some(x) = gelu::torch_gelu(arena, id) {
        return Some(arena.to_mut().gelu(x));
    }
    if let Some(found) = hardtanh::hardtanh(arena, id) {
        return Some(found.build(arena.to_mut()));
    }
    if let Some(found) = leaky_relu::leaky_relu(arena, id) {
        return Some(found.build(arena.to_mut()));
    }
    if let Some(found) = softshrink::softshrink(arena, id) {
        return Some(found.build(arena.to_mut()));
    }
    if let Some(found) = elu::elu(arena, id) {
        return Some(found.build(arena.to_mut()));
    }
    if let Some(found) = denormal_exp::denormal_exp(arena, id) {
        return Some(found.build(arena.to_mut()));
    }
    if let Some(found) = denormal_log::denormal_log(arena, id) {
        return Some(found.build(arena.to_mut()));
    }
    if let Some(found) = accurate_exp::accurate_exp(arena, id) {
        return Some(found.build(arena.to_mut()));
    }
    if let Some(found) =
        libdevice_tanh::libdevice_tanh(arena, id).or_else(|| ocml_tanh::ocml_tanh(arena, id))
    {
        return Some(found.build(arena.to_mut()));
    }
    if let Some(found) = ocml_expm1::ocml_expm1(arena, id) {
        return Some(found.build(arena.to_mut()));
    }
    if let Some(found) = erf::libdevice_erf(arena, id)
        .or_else(|| erf::ocml_erf(arena, id))
        .or_else(|| erf::abramowitz_stegun_erf(arena, id))
    {
        return Some(found.build(arena.to_mut()));
    }
    if let Some(found) = libdevice_log::libdevice_log(arena, id) {
        return Some(found.build(arena.to_mut()));
    }
    None
}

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
        let count = u32::try_from(arena.node_count()).expect("an arena's ids are u32");
        let mut states = IdVec::from_count_with(Count::from_value(count), |_| NodeState::Unreached);

        for root in roots {
            states[root] = NodeState::Reached;
        }

        // Arena children precede their parents, so one reverse sweep marks every reachable node.
        for id in states.count().into_iter().rev() {
            if states[id] == NodeState::Reached {
                arena
                    .node(id)
                    .for_each_child(|child| states[child] = NodeState::Reached);
            }
        }

        Self {
            states,
            replacements: HashMap::new(),
        }
    }

    fn rebuild_children(&self, arena: &mut Cow<'_, ExprArena>, id: ExprId) -> ExprId {
        if self.replacements.is_empty() {
            return id;
        }
        let mut changed = false;
        arena
            .node(id)
            .for_each_child(|c| changed |= self.states[c] == NodeState::Replaced);

        if changed {
            arena
                .to_mut()
                .push_unfolded_with_children(id, |child| self.resolve(child))
        } else {
            id
        }
    }

    fn resolve(&self, id: ExprId) -> ExprId {
        match self.states[id] {
            NodeState::Replaced => self.replacements[&id],
            NodeState::Unreached | NodeState::Reached => id,
        }
    }

    fn record(&mut self, id: ExprId, target: ExprId) {
        self.states[id] = NodeState::Replaced;
        self.replacements.insert(id, target);
    }
}
