use std::collections::BTreeMap;

use crate::{CustomCheck, EventGraph, EventId, Placement, ThreadIdx, ThroughKeys, ViaLabel};

use crate::custom_rules::Outcome;
use crate::custom_rules::scope::{InScope, by_actor};
use crate::happens_before::HappensBefore;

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
        let (first, second) = (graph.acting_thread(a), graph.acting_thread(b));
        match self.placement {
            Placement::Anywhere => true,
            Placement::OnFirst => first == Some(thread),
            Placement::OnSecond => second == Some(thread),
            Placement::OnEither => first == Some(thread) || second == Some(thread),
        }
    }
}

pub(crate) fn check(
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
