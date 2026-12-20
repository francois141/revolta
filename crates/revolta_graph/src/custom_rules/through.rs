use std::collections::BTreeMap;

use super::scope::{InScope, by_actor};
use super::{Builtin, Check, CustomCheck, Label, Placement, check::Outcome, labels::key};
use crate::{
    CheckId, EventGraph, EventId, Footprint, Space, ThreadIdx, happens_before::HappensBefore,
};

// =================================================================
// Labels
// =================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ViaLabel {
    pub(super) inner: Label,
}

impl From<ViaLabel> for Label {
    fn from(via: ViaLabel) -> Label {
        via.inner
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    pub space: Space,
    pub locations: Footprint,
}

impl Region {
    pub fn bytes(space: Space, addr: u64, width: u32) -> Region {
        Region {
            space,
            locations: Footprint::Bytes { addr, width },
        }
    }

    fn overlaps(self, (space, footprint): (Space, Footprint)) -> bool {
        self.space == space && self.locations.overlaps(&footprint)
    }
}

/// Only ordered endpoint pairs require a path through the `via` labels in sequence.
#[derive(Debug, Clone)]
pub struct Through {
    pub via: Vec<Placement>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThroughKeys {
    pub first: Label,
    pub via: Vec<ViaLabel>,
    pub second: Label,
}

impl ThroughKeys {
    pub(crate) fn of(check: CheckId, steps: usize) -> ThroughKeys {
        ThroughKeys {
            first: key(check, 0),
            second: key(check, 1),
            via: (0..steps)
                .map(|step| ViaLabel {
                    inner: key(check, 2 + step),
                })
                .collect(),
        }
    }
}

impl Check for Through {
    type Keys = ThroughKeys;

    fn register(self, check: CheckId) -> (Builtin, ThroughKeys) {
        let keys = ThroughKeys::of(check, self.via.len());
        (Builtin::Through { via: self.via }, keys)
    }
}

// =================================================================
// Verification
// =================================================================

struct Step {
    label: ViaLabel,
    placement: Placement,
    by_thread: BTreeMap<ThreadIdx, Vec<EventId>>,
}

impl Step {
    fn of(graph: &EventGraph, check: &CustomCheck, label: ViaLabel, placement: Placement) -> Step {
        let mut by_thread: BTreeMap<ThreadIdx, Vec<EventId>> = BTreeMap::new();

        for &e in check.events(label) {
            if let Some(t) = graph.thread_of(e) {
                by_thread.entry(t).or_default().push(e);
            }
        }

        Step {
            label,
            placement,
            by_thread,
        }
    }

    fn allows(&self, graph: &EventGraph, thread: ThreadIdx, a: EventId, b: EventId) -> bool {
        let first_thread = graph.acting_thread(a);
        let second_thread = graph.acting_thread(b);

        match self.placement {
            Placement::Anywhere => true,
            Placement::OnFirst => first_thread == Some(thread),
            Placement::OnSecond => second_thread == Some(thread),
            Placement::OnEither => first_thread == Some(thread) || second_thread == Some(thread),
        }
    }
}

pub(super) fn check(
    order: &HappensBefore<'_>,
    check: &CustomCheck,
    keys: &ThroughKeys,
    via: &[Placement],
) -> Outcome {
    let graph = order.graph();
    let firsts = InScope::new(graph, check.scope, check.events(keys.first));

    let labels = keys.via.iter().zip(via);
    let steps: Vec<Step> = labels
        .map(|(&label, &placement)| Step::of(graph, check, label, placement))
        .collect();

    let mut outcome = Outcome::default();
    for &b in check.events(keys.second) {
        let view = order.view(b);
        let earlier = firsts.with(graph, b).into_iter().filter(|&a| a < b);

        for events in by_actor(graph, earlier).into_values() {
            let Some(&a) = events.iter().rev().find(|&&a| view.precedes(a)) else {
                continue;
            };

            outcome.record(runs(order, check, &steps, a, b), a, Some(b));
        }
    }

    outcome
}

fn runs(
    order: &HappensBefore<'_>,
    check: &CustomCheck,
    steps: &[Step],
    a: EventId,
    b: EventId,
) -> bool {
    let graph = order.graph();
    let target = graph.footprint(b);
    let mut frontier = vec![a];

    for step in steps {
        let threads = step.by_thread.iter();
        let allowed = threads.filter(|(t, _)| step.allows(graph, **t, a, b));

        let in_scope = |e| match check.region(step.label, e) {
            None => true,
            Some(region) => target.is_some_and(|t| region.overlaps(t)),
        };

        // The earliest matching event on a thread can reach every successor of a later match.
        let next: Vec<EventId> = allowed
            .filter_map(|(_, events)| {
                let follows = |e: EventId| frontier.iter().any(|&x| order.precedes(x, e));
                let mut candidates = events.iter().copied();
                candidates.find(|&e| in_scope(e) && follows(e))
            })
            .collect();

        if next.is_empty() {
            return false;
        }

        frontier = next;
    }

    frontier.iter().any(|&x| order.precedes(x, b))
}
