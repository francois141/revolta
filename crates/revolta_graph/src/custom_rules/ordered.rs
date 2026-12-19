use crate::{CustomCheck, OrderedKeys};

use crate::custom_rules::Outcome;
use crate::custom_rules::scope::{InScope, by_actor};
use crate::happens_before::HappensBefore;

pub(crate) fn check(order: &HappensBefore<'_>, check: &CustomCheck, keys: OrderedKeys) -> Outcome {
    let graph = order.graph();
    let members = check.events(keys.member);
    let related = InScope::new(graph, check.scope, members);
    let mut outcome = Outcome::default();
    for &b in members {
        let view = order.view(b);
        let earlier = related.with(graph, b).into_iter().filter(|&a| a < b);
        for events in by_actor(graph, earlier).into_values() {
            let latest = *events.last().expect("an actor has events");
            outcome.record(view.precedes(latest), latest, Some(b));
        }
    }
    outcome
}
