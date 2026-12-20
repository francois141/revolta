use super::scope::{InScope, by_actor};
use super::{Builtin, Check, CustomCheck, Label, check::Outcome, labels::key};
use crate::{CheckId, happens_before::HappensBefore};

// =================================================================
// Labels
// =================================================================

/// Each `first` must precede every other event labeled `second` in scope.
#[derive(Debug, Clone, Copy)]
pub struct Before;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BeforeKeys {
    pub first: Label,
    pub second: Label,
}

impl BeforeKeys {
    pub(crate) fn of(check: CheckId) -> BeforeKeys {
        BeforeKeys {
            first: key(check, 0),
            second: key(check, 1),
        }
    }
}

impl Check for Before {
    type Keys = BeforeKeys;

    fn register(self, check: CheckId) -> (Builtin, BeforeKeys) {
        (Builtin::Before, BeforeKeys::of(check))
    }
}

// =================================================================
// Verification
// =================================================================

pub(super) fn check(order: &HappensBefore<'_>, check: &CustomCheck, keys: BeforeKeys) -> Outcome {
    let graph = order.graph();

    let first_events = InScope::new(graph, check.scope, check.events(keys.first));
    let mut outcome = Outcome::default();

    for &second_event in check.events(keys.second) {
        let second_event_view = order.view(second_event);

        for events in by_actor(graph, first_events.with(graph, second_event)).into_values() {
            let first_event = *events.last().expect("an actor has events");

            outcome.record(
                second_event_view.precedes(first_event),
                first_event,
                Some(second_event),
            );
        }
    }

    outcome
}
