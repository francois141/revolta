use std::collections::BTreeMap;

use super::scope::{Actor, by_actor};
use super::{Builtin, Check, CustomCheck, Label, check::Outcome, labels::key};
use crate::{CheckId, EventId, Terminal, happens_before::HappensBefore};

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

type EffectsByActor = BTreeMap<Actor, Vec<EventId>>;

pub(super) fn check(
    order: &HappensBefore<'_>,
    check: &CustomCheck,
    keys: BetweenKeys,
    end_policy: End,
) -> Outcome {
    let graph = order.graph();
    let effects = by_actor(graph, check.events(keys.effect).iter().copied());
    let mut outcome = Outcome::default();

    let start = check_unique_boundary(check.events(keys.start), &mut outcome);
    let end = check_unique_boundary(check.events(keys.end), &mut outcome);

    let Some(start_event) = start else {
        report_effects_without_start(&effects, &mut outcome);
        return outcome;
    };

    check_start_precedes_effects(order, start_event, &effects, &mut outcome);

    match end {
        Some(end_event) => check_end_order(order, start_event, &effects, end_event, &mut outcome),
        None => check_required_end(end_policy, graph.terminal(), start_event, &mut outcome),
    }

    outcome
}

fn check_unique_boundary(events: &[EventId], outcome: &mut Outcome) -> Option<EventId> {
    let (&first, duplicates) = events.split_first()?;
    for &duplicate in duplicates {
        outcome.record(false, first, Some(duplicate));
    }

    Some(first)
}

fn report_effects_without_start(effects: &EffectsByActor, outcome: &mut Outcome) {
    for actor_effects in effects.values() {
        outcome.record(false, actor_effects[0], None);
    }
}

fn check_start_precedes_effects(
    order: &HappensBefore<'_>,
    start_event: EventId,
    effects: &EffectsByActor,
    outcome: &mut Outcome,
) {
    for actor_effects in effects.values() {
        let first_effect = actor_effects[0];
        let ordered = order.precedes(start_event, first_effect);
        outcome.record(ordered, start_event, Some(first_effect));
    }
}

fn check_end_order(
    order: &HappensBefore<'_>,
    start_event: EventId,
    effects: &EffectsByActor,
    end_event: EventId,
    outcome: &mut Outcome,
) {
    let end_event_view = order.view(end_event);
    let last_effects = effects
        .values()
        .map(|actor_effects| *actor_effects.last().expect("an actor has events"));

    for event in std::iter::once(start_event).chain(last_effects) {
        outcome.record(end_event_view.precedes(event), event, Some(end_event));
    }
}

fn check_required_end(
    end_policy: End,
    terminal: &Terminal,
    start_event: EventId,
    outcome: &mut Outcome,
) {
    if end_policy == End::Required && *terminal == Terminal::Completed {
        outcome.record(false, start_event, None);
    }
}
