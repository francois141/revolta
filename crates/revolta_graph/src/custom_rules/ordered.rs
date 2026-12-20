use super::scope::{InScope, by_actor};
use super::{Builtin, Check, CustomCheck, Label, check::Outcome, labels::key};
use crate::{CheckId, happens_before::HappensBefore};

// =================================================================
// Labels
// =================================================================

/// Every pair of distinct members in scope must be ordered in one direction or the other.
#[derive(Debug, Clone, Copy)]
pub struct Ordered;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrderedKeys {
    pub member: Label,
}

impl OrderedKeys {
    pub(crate) fn of(check: CheckId) -> OrderedKeys {
        OrderedKeys {
            member: key(check, 0),
        }
    }
}

impl Check for Ordered {
    type Keys = OrderedKeys;

    fn register(self, check: CheckId) -> (Builtin, OrderedKeys) {
        (Builtin::Ordered, OrderedKeys::of(check))
    }
}

// =================================================================
// Verification
// =================================================================

pub(super) fn check(order: &HappensBefore<'_>, check: &CustomCheck, keys: OrderedKeys) -> Outcome {
    let graph = order.graph();

    let member_events = check.events(keys.member);
    let scoped_members = InScope::new(graph, check.scope, member_events);

    let mut outcome = Outcome::default();

    for &second_event in member_events {
        let second_event_view = order.view(second_event);
        let earlier_in_trace = scoped_members
            .with(graph, second_event)
            .into_iter()
            .filter(|&candidate_event| candidate_event < second_event);

        for actor_events in by_actor(graph, earlier_in_trace).into_values() {
            let latest_event_for_actor = *actor_events.last().expect("an actor has events");

            outcome.record(
                second_event_view.precedes(latest_event_for_actor),
                latest_event_for_actor,
                Some(second_event),
            );
        }
    }

    outcome
}
