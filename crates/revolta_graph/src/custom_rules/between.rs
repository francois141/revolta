use crate::{BetweenKeys, CustomCheck, End, Terminal};

use crate::custom_rules::Outcome;
use crate::custom_rules::scope::by_actor;
use crate::happens_before::HappensBefore;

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
