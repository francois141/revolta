use std::collections::{BTreeMap, HashMap};

use crate::happens_before::HappensBefore;
use crate::{
    Agreement, EventGraph, EventId, Pairing, Path, Pattern, Placement, Step, ThreadIdx, Value,
};

struct Declared<'g> {
    scope: &'g Pairing,
    firsts: HashMap<EventId, Option<Value>>,
    seconds: HashMap<EventId, Option<Value>>,
    through: Option<Candidates<'g>>,
}

pub struct InOrderPairs<'g> {
    graph: &'g EventGraph,
    declarations: Vec<Declared<'g>>,
}

impl<'g> InOrderPairs<'g> {
    pub fn of(graph: &'g EventGraph) -> Self {
        let members = |pattern: &Pattern, scope: &Pairing| {
            graph
                .events()
                .iter()
                .filter(|(e, _)| graph.matches(*e, pattern))
                .map(|(e, _)| {
                    let value = match scope {
                        Pairing::SameValue(key) => graph.property(e, key),
                        Pairing::Overlap => None,
                    };
                    (e, value)
                })
                .collect()
        };

        let declarations = graph
            .in_order()
            .iter()
            .map(|d| Declared {
                scope: &d.scope,
                firsts: members(&d.first, &d.scope),
                seconds: members(&d.second, &d.scope),
                through: d.through.as_ref().map(|path| Candidates::of(graph, path)),
            })
            .collect();

        InOrderPairs {
            graph,
            declarations,
        }
    }

    pub fn ordered(&self, order: &HappensBefore<'_>, x: EventId, b: EventId) -> bool {
        let graph = self.graph;

        self.declarations.iter().any(|d| {
            let (Some(vx), Some(vb)) = (d.firsts.get(&x), d.seconds.get(&b)) else {
                return false;
            };

            let in_scope = match d.scope {
                Pairing::SameValue(_) => vx.is_some() && vx == vb,
                Pairing::Overlap => graph.overlaps(x, b),
            };

            let through = d.through.as_ref();
            in_scope
                && through.is_none_or(|path| {
                    graph.issue_points(&x).iter().all(|&issue| {
                        graph
                            .path_targets(&b)
                            .iter()
                            .all(|&target| path.runs(order, graph, issue, target, b))
                    })
                })
        })
    }
}

struct Candidates<'p> {
    steps: Vec<(&'p Step, BTreeMap<ThreadIdx, Vec<EventId>>)>,
}

impl<'p> Candidates<'p> {
    fn of(graph: &EventGraph, path: &'p Path) -> Candidates<'p> {
        let steps = path
            .0
            .iter()
            .map(|step| {
                let mut by_thread: BTreeMap<ThreadIdx, Vec<EventId>> = BTreeMap::new();

                for e in graph.events().iter().map(|(e, _)| e) {
                    if let Some(t) = graph.thread_of(e)
                        && graph.matches(e, &step.pattern)
                    {
                        by_thread.entry(t).or_default().push(e);
                    }
                }

                (step, by_thread)
            })
            .collect();

        Candidates { steps }
    }

    fn runs(
        &self,
        order: &HappensBefore<'_>,
        graph: &EventGraph,
        a: EventId,
        b: EventId,
        effect: EventId,
    ) -> bool {
        let mut frontier = vec![a];

        for (step, by_thread) in &self.steps {
            let (first, second) = (graph.acting_thread(a), graph.acting_thread(b));
            let placed = |t: ThreadIdx| match step.placement {
                Placement::Anywhere => true,
                Placement::OnFirst => first == Some(t),
                Placement::OnSecond => second == Some(t),
                Placement::OnEither => first == Some(t) || second == Some(t),
            };

            let agreeing = |e: EventId| match &step.agreement {
                Agreement::Free => true,
                Agreement::WithFirst(key) => {
                    graph.property(e, key).is_some()
                        && graph.property(e, key) == graph.property(a, key)
                }
                Agreement::WithSecond(key) => {
                    graph.property(e, key).is_some()
                        && graph.property(e, key) == graph.property(effect, key)
                }
            };

            let threads = by_thread.iter().filter(|(t, _)| placed(**t));
            let next: Vec<EventId> = threads
                .filter_map(|(_, events)| {
                    events
                        .iter()
                        .copied()
                        .find(|&e| agreeing(e) && frontier.iter().any(|&x| order.precedes(x, e)))
                })
                .collect();

            if next.is_empty() {
                return false;
            }

            frontier = next;
        }

        frontier.iter().any(|&x| order.precedes(x, b))
    }
}
