use std::fmt;

use crate::{ContributionKind, EventGraph, EventId, EventKind, GenerationId, SyncObjectId};

use crate::happens_before::{HappensBefore, Refused};
use crate::result::{PropertyResult, Unresolved, Witness};
use crate::synchronization_check::counter::{CounterUpdates, sequences};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unseparated {
    StartsEarly {
        object: SyncObjectId,
        previous: GenerationId,
        next: GenerationId,
        operation: EventId,
    },
    WaitsLate {
        object: SyncObjectId,
        previous: GenerationId,
        next: GenerationId,
        wait: EventId,
    },
}

impl fmt::Display for Unseparated {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Unseparated::StartsEarly {
                object,
                previous,
                next,
                ..
            } => write!(
                f,
                "an operation of generation {} of sync object {} may start before generation {} \
                 completes",
                next.0, object.0, previous.0
            ),
            Unseparated::WaitsLate {
                object,
                previous,
                next,
                ..
            } => write!(
                f,
                "a wait on generation {} of sync object {} may start after generation {} completes",
                previous.0, object.0, next.0
            ),
        }
    }
}

impl Witness for Unseparated {
    fn events(&self) -> impl Iterator<Item = EventId> {
        std::iter::once(match *self {
            Self::StartsEarly { operation, .. } => operation,
            Self::WaitsLate { wait, .. } => wait,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeparationEvidence {
    pub pairs: usize,
    pub operations: usize,
}

pub type SeparationResult = PropertyResult<SeparationEvidence, Unseparated>;

pub fn separate(candidate: &HappensBefore<'_>) -> (SeparationResult, Refused) {
    let graph = candidate.graph();
    let counters = CounterUpdates::of(graph);

    let mut evidence = SeparationEvidence {
        pairs: 0,
        operations: 0,
    };
    let mut violations = Vec::new();
    let mut refused = Refused::default();

    for (object, generations) in sequences(graph) {
        for pair in generations.windows(2) {
            let (previous, next) = (pair[0], pair[1]);
            let releases = &graph.generation(previous).releases;
            let entries = entries(graph, previous);
            let before = violations.len();

            for v in operations(graph, next, &counters) {
                let completed = candidate.predecessor(v).is_some_and(|p| {
                    releases.iter().any(|&r| candidate.reaches(r, p))
                        || (!entries.is_empty() && entries.iter().all(|&e| candidate.reaches(e, p)))
                });

                if completed {
                    evidence.operations += 1;
                } else {
                    violations.push(Unseparated::StartsEarly {
                        object,
                        previous,
                        next,
                        operation: v,
                    });
                }
            }

            let updates = counters.events(graph, next);
            if !updates.is_empty() {
                // A parity wait for k that starts after k + 1 completes can bind to k + 2.
                for w in waits(graph, previous) {
                    if updates.iter().any(|&u| candidate.precedes(w, u)) {
                        evidence.operations += 1;
                    } else {
                        violations.push(Unseparated::WaitsLate {
                            object,
                            previous,
                            next,
                            wait: w,
                        });
                    }
                }
            }

            if violations.len() == before {
                evidence.pairs += 1;
            } else {
                refused.0.insert(object);
            }
        }
    }

    let result = PropertyResult::from_findings(evidence, violations, Vec::<Unresolved>::new());
    (result, refused)
}

fn entries(graph: &EventGraph, g: GenerationId) -> Vec<EventId> {
    let generation = graph.generation(g);
    let init = graph.object(generation.object).init;
    let pre_init = generation.kind == crate::GenerationKind::PreInit;

    let contributions = generation
        .contributions
        .iter()
        .filter(|c| c.kind != ContributionKind::FenceRelease)
        .map(|c| c.event);

    init.filter(|_| pre_init)
        .into_iter()
        .chain(contributions)
        .collect()
}

fn operations(graph: &EventGraph, g: GenerationId, counters: &CounterUpdates) -> Vec<EventId> {
    let generation = graph.generation(g);
    let mut ops: Vec<EventId> = generation
        .contributions
        .iter()
        .filter_map(|c| match c.kind {
            ContributionKind::AsyncCompletion { op } => {
                counters.moves(g, c).then(|| graph.async_op(op).issue)
            }
            ContributionKind::Exited | ContributionKind::FenceRelease => None,
            ContributionKind::Blocking
            | ContributionKind::Arrival { .. }
            | ContributionKind::CounterUpdate => Some(c.event),
        })
        .collect();

    ops.extend(waits(graph, g));
    ops.sort_unstable();
    ops.dedup();

    ops
}

fn waits(graph: &EventGraph, g: GenerationId) -> Vec<EventId> {
    let generation = graph.generation(g);
    let start = |r: EventId| {
        let order = graph.program_order(graph.thread_of(r)?);
        let at = order.binary_search(&r).ok()?;
        let p = order[at.checked_sub(1)?];

        match graph.event(p).kind {
            EventKind::WaitStart { object } if object == generation.object => Some(p),
            _ => None,
        }
    };

    generation
        .releases
        .iter()
        .filter_map(|&r| start(r))
        .collect()
}
