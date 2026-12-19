use crate::{BeforeKeys, CustomCheck};

use crate::custom_rules::Outcome;
use crate::custom_rules::scope::{InScope, by_actor};
use crate::happens_before::HappensBefore;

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
