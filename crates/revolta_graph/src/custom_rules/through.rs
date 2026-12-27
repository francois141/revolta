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

            let footprint = graph.footprint(b);
            let covered = graph
                .path_targets(&b)
                .iter()
                .all(|&target| runs(order, check, &steps, a, target, footprint));

            outcome.record(covered, a, Some(b));
        }
    }

    outcome
}

fn runs(
    order: &HappensBefore<'_>,
    check: &CustomCheck,
    steps: &[Step],
    source: EventId,
    target: EventId,
    target_footprint: Option<(Space, Footprint)>,
) -> bool {
    let graph = order.graph();

    let source_thread = graph.acting_thread(source);
    let target_thread = graph
        .acting_thread(target)
        .filter(|thread| Some(*thread) != source_thread);

    let mut frontier = vec![source];

    for (step_index, step) in steps.iter().enumerate() {
        // Shared data is commonly fenced by the producer before a barrier
        // or by the consumer after the barrier.
        let endpoint_threads = source_thread
            .into_iter()
            .chain(target_thread)
            .filter_map(|thread| step.by_thread.get_key_value(&thread));

        let other_threads = step.by_thread.iter().filter(|(thread, _)| {
            Some(**thread) != source_thread && Some(**thread) != target_thread
        });

        let threads = endpoint_threads.chain(other_threads);
        let allowed_threads =
            threads.filter(|(thread, _)| step.allows(graph, **thread, source, target));

        let in_scope = |event| match check.region(step.label, event) {
            None => true,
            Some(region) => target_footprint.is_some_and(|footprint| region.overlaps(footprint)),
        };

        let mut matches = allowed_threads.filter_map(|(_, events)| {
            let is_reachable =
                |event: EventId| frontier.iter().any(|&prior| order.precedes(prior, event));

            // Binary search works because once an event is reachable, all later events
            // on that thread are too. Region overlap can vary, so we scan for it linearly.
            let first_reachable = events.partition_point(|&event| !is_reachable(event));
            events[first_reachable..]
                .iter()
                .copied()
                .find(|&event| in_scope(event))
        });

        // At the last step, the first candidate that precedes the target completes the path.
        if step_index + 1 == steps.len() {
            return matches.any(|event| order.precedes(event, target));
        }

        let next_frontier: Vec<_> = matches.collect();
        if next_frontier.is_empty() {
            return false;
        }

        frontier = next_frontier;
    }

    frontier.iter().any(|&event| order.precedes(event, target))
}
