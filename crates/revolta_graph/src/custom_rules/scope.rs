use std::collections::{BTreeMap, HashMap};

use crate::{AsyncOpId, EventGraph, EventId, ExecContext, Footprint, Row, Scope, Space, ThreadIdx};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum Actor {
    Thread(ThreadIdx),
    Op(AsyncOpId),
}

fn actor(graph: &EventGraph, e: EventId) -> Option<Actor> {
    match graph.event(e).ctx {
        ExecContext::Thread(t) => Some(Actor::Thread(t)),
        ExecContext::Async(op) => Some(Actor::Op(op)),
        ExecContext::Generation(_) => None,
    }
}

// Checking the first or last effect per actor suffices because thread events follow
// program order and an async operation's effects share predecessors and successors.
pub(super) fn by_actor(
    graph: &EventGraph,
    events: impl IntoIterator<Item = EventId>,
) -> BTreeMap<Actor, Vec<EventId>> {
    let mut grouped: BTreeMap<Actor, Vec<EventId>> = BTreeMap::new();

    for e in events {
        if let Some(actor) = actor(graph, e) {
            grouped.entry(actor).or_default().push(e);
        }
    }

    for events in grouped.values_mut() {
        events.sort_unstable();
    }

    grouped
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Granule {
    Bytes(Space, u64),
    Cells(Space, Row, u32),
}

fn granules(space: Space, footprint: Footprint) -> Vec<Granule> {
    match footprint {
        Footprint::Bytes { addr, width } => {
            let last = addr + u64::from(width).max(1) - 1;
            (addr / 64..=last / 64)
                .map(|g| Granule::Bytes(space, g))
                .collect()
        }
        Footprint::Rectangle(rect) => {
            let cols = rect.column_range();
            let groups = cols.start / 64..cols.end.div_ceil(64);

            rect.row_range()
                .flat_map(|row| {
                    groups
                        .clone()
                        .map(move |g| Granule::Cells(space, Row(row), g))
                })
                .collect()
        }
    }
}

pub(super) enum InScope<'c> {
    Resource(&'c [EventId]),
    Address(HashMap<Granule, Vec<EventId>>),
}

impl<'c> InScope<'c> {
    pub(super) fn new(graph: &EventGraph, scope: Scope, events: &'c [EventId]) -> InScope<'c> {
        if scope != Scope::Address {
            return InScope::Resource(events);
        }

        let mut index: HashMap<Granule, Vec<EventId>> = HashMap::new();
        for &a in events {
            let Some((space, footprint)) = graph.footprint(a) else {
                continue;
            };

            for g in granules(space, footprint) {
                index.entry(g).or_default().push(a);
            }
        }

        InScope::Address(index)
    }

    pub(super) fn with(&self, graph: &EventGraph, b: EventId) -> Vec<EventId> {
        let mut related = match self {
            InScope::Resource(events) => events.to_vec(),
            InScope::Address(index) => {
                let Some((space, footprint)) = graph.footprint(b) else {
                    return Vec::new();
                };

                let mut found: Vec<EventId> = granules(space, footprint)
                    .iter()
                    .filter_map(|g| index.get(g))
                    .flatten()
                    .copied()
                    .filter(|&a| graph.overlaps(a, b))
                    .collect();

                found.sort_unstable();
                found.dedup();
                found
            }
        };

        related.retain(|&a| a != b);
        related
    }
}
