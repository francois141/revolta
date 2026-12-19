use crate::custom_rules::Outcome;
use crate::custom_rules::labels::key;
use crate::custom_rules::scope::by_actor;
use crate::happens_before::HappensBefore;
use crate::{Builtin, Check, CheckId, CustomCheck, Label, Terminal};

// =================================================================
// Labels
// =================================================================

/// Whether a [`Between`] lifetime must end on a completed trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    Optional,
    Required,
}

/// A lifetime has at most one start and one end. The start must precede every
/// effect and the end, and every effect must precede the end if present.
#[derive(Debug, Clone, Copy)]
pub struct Between {
    pub end: End,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BetweenKeys {
    pub start: Label,
    pub effect: Label,
    pub end: Label,
}

impl BetweenKeys {
    pub(crate) fn of(check: CheckId) -> BetweenKeys {
        BetweenKeys {
            start: key(check, 0),
            effect: key(check, 1),
            end: key(check, 2),
        }
    }
}

impl Check for Between {
    type Keys = BetweenKeys;

    fn register(self, check: CheckId) -> (Builtin, BetweenKeys) {
        (Builtin::Between { end: self.end }, BetweenKeys::of(check))
    }
}

// =================================================================
// Verification
// =================================================================

pub(crate) fn check(
    order: &HappensBefore<'_>,
    check: &CustomCheck,
    keys: BetweenKeys,
    end: End,
) -> Outcome {
    let graph = order.graph();
    let (starts, ends) = (check.events(keys.start), check.events(keys.end));
    let effects = by_actor(graph, check.events(keys.effect).iter().copied());
    let mut outcome = Outcome::default();

    for repeated in [starts, ends] {
        for &again in repeated.iter().skip(1) {
            outcome.record(false, repeated[0], Some(again));
        }
    }

    let Some(&s) = starts.first() else {
        for events in effects.values() {
            outcome.record(false, events[0], None);
        }
        return outcome;
    };

    for events in effects.values() {
        outcome.record(order.precedes(s, events[0]), s, Some(events[0]));
    }

    match ends.first() {
        Some(&d) => {
            let view = order.view(d);
            outcome.record(view.precedes(s), s, Some(d));

            for events in effects.values() {
                let latest = *events.last().expect("an actor has events");
                outcome.record(view.precedes(latest), latest, Some(d));
            }
        }
        None if end == End::Required && *graph.terminal() == Terminal::Completed => {
            outcome.record(false, s, None);
        }
        None => {}
    }

    outcome
}
