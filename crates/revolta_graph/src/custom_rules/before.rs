use crate::custom_rules::Outcome;
use crate::custom_rules::labels::key;
use crate::custom_rules::scope::{InScope, by_actor};
use crate::happens_before::HappensBefore;
use crate::{Builtin, Check, CheckId, CustomCheck, Label};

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

pub(crate) fn check(order: &HappensBefore<'_>, check: &CustomCheck, keys: BeforeKeys) -> Outcome {
    let graph = order.graph();
    let firsts = InScope::new(graph, check.scope, check.events(keys.first));
    let mut outcome = Outcome::default();

    for &b in check.events(keys.second) {
        let view = order.view(b);

        for events in by_actor(graph, firsts.with(graph, b)).into_values() {
            let latest = *events.last().expect("an actor has events");
            outcome.record(view.precedes(latest), latest, Some(b));
        }
    }

    outcome
}
