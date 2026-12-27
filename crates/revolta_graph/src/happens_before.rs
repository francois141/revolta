use std::collections::{HashMap, HashSet};

use crate::{
    ArrivalOrdering, AsyncOpId, ContributionKind, EventGraph, EventId, EventKind, ExecContext,
    GenerationId, GenerationKind, MemberOrdering, SyncObjectId, ThreadIdx,
};
use id_collections::IdVec;
use revolta_common::vector_clock::{Position, VectorClock};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Relation {
    Execution,
    Memory,
}

#[derive(Debug, Clone, Default)]
pub struct Refused(pub HashSet<SyncObjectId>);

#[derive(Debug, Clone)]
struct Stamp {
    full: VectorClock<ThreadIdx>,
    // An async completion carries observations of earlier async effects without making
    // the issuer's own accesses visible (PTX ISA 9.7.9.25.2).
    observed: VectorClock<ThreadIdx>,
}

impl Stamp {
    fn zero(threads: usize) -> Stamp {
        Stamp {
            full: VectorClock::zero(threads),
            observed: VectorClock::zero(threads),
        }
    }

    fn join(&mut self, other: &Stamp) {
        self.full.join(&other.full);
        self.observed.join(&other.observed);
    }

    fn components(&self, thread: ThreadIdx) -> (Position, Position) {
        (self.full.position(thread), self.observed.position(thread))
    }
}

#[derive(Debug)]
pub struct HappensBefore<'g> {
    graph: &'g EventGraph,
    points: Vec<Option<(ThreadIdx, Position)>>,
    // Only a release can give a thread new predecessors on other threads.
    releases: IdVec<ThreadIdx, Vec<(Position, Stamp)>>,
    generations: HashMap<GenerationId, Stamp>,
    observers: HashMap<AsyncOpId, Vec<EventId>>,
    refused: Refused,
    relation: Relation,
}

pub fn joins(kind: GenerationKind, contribution: ContributionKind) -> bool {
    match contribution {
        ContributionKind::Blocking => !matches!(
            kind,
            GenerationKind::Collective {
                ordering: MemberOrdering::ExecutionOnly,
                ..
            }
        ),
        ContributionKind::Arrival { ordering, .. } => match ordering {
            ArrivalOrdering::Release => true,
            ArrivalOrdering::Relaxed => false,
        },
        ContributionKind::AsyncCompletion { .. } | ContributionKind::FenceRelease => true,
        ContributionKind::Exited | ContributionKind::CounterUpdate => false,
    }
}

impl<'g> HappensBefore<'g> {
    pub fn extract(
        graph: &'g EventGraph,
        refused: Refused,
        relation: Relation,
    ) -> HappensBefore<'g> {
        let threads = graph.threads() as usize;
        let mut hb = HappensBefore {
            graph,
            points: vec![None; graph.events().len()],
            releases: IdVec::from_vec((0..threads).map(|_| Vec::new()).collect()),
            generations: HashMap::new(),
            observers: HashMap::new(),
            refused,
            relation,
        };

        let mut positions = VectorClock::zero(threads);
        let mut current = IdVec::from_vec((0..threads).map(|_| Stamp::zero(threads)).collect());

        for (e, event) in graph.events().iter() {
            match event.ctx {
                ExecContext::Thread(t) => {
                    let position = positions.tick(t);
                    hb.points[e.0 as usize] = Some((t, position));

                    if let EventKind::Resume(g) = event.kind
                        && let Some(stamp) = hb.generations.get(&g)
                    {
                        current[t].join(stamp);
                        current[t].full.advance_to(t, position);
                        hb.releases[t].push((position, current[t].clone()));
                    }
                }
                ExecContext::Generation(g) if hb.admitted(g) => {
                    let stamp = hb.completion_stamp(g);
                    hb.generations.insert(g, stamp);
                }
                ExecContext::Generation(_) | ExecContext::Async(_) => {}
            }
        }

        for (g, generation) in graph.generations().iter() {
            if !hb.generations.contains_key(&g) {
                continue;
            }

            for c in &generation.contributions {
                if let ContributionKind::AsyncCompletion { op } = c.kind {
                    let observers = hb.observers.entry(op).or_default();
                    observers.extend(generation.releases.iter().copied());
                }
            }
        }

        hb
    }

    pub fn graph(&self) -> &'g EventGraph {
        self.graph
    }

    pub fn refused(&self) -> &Refused {
        &self.refused
    }

    fn admitted(&self, g: GenerationId) -> bool {
        !self.refused.0.contains(&self.graph.generation(g).object)
    }

    fn completion_stamp(&self, g: GenerationId) -> Stamp {
        let graph = self.graph;
        let generation = graph.generation(g);
        let mut stamp = Stamp::zero(graph.threads() as usize);

        if generation.kind == GenerationKind::PreInit
            && let Some(init) = graph.object(generation.object).init
        {
            stamp.join(&self.stamp_of(init));
        }

        for c in &generation.contributions {
            let points = graph.issue_points(&c.event);
            match self.relation {
                Relation::Memory if matches!(c.kind, ContributionKind::AsyncCompletion { .. }) => {
                    let observed = self.common_observations(points);
                    stamp.observed.join(&observed);
                }
                Relation::Memory if !joins(generation.kind, c.kind) => {}
                Relation::Memory | Relation::Execution => {
                    for &point in points {
                        stamp.join(&self.stamp_of(point));
                    }
                }
            }
        }

        stamp
    }

    fn common_observations(&self, issues: &[EventId]) -> VectorClock<ThreadIdx> {
        let mut clocks = issues.iter().map(|&issue| {
            let Stamp { full, mut observed } = self.stamp_of(issue);
            observed.join(&full);
            observed
        });

        let mut common = clocks.next().expect("an async operation has an issuer");
        for clock in clocks {
            common.meet(&clock);
        }

        common
    }

    fn stamp_of(&self, event: EventId) -> Stamp {
        let threads = self.graph.threads() as usize;
        let Some((t, position)) = self.point(event) else {
            return Stamp::zero(threads);
        };

        let mut stamp = match self.last_release(t, position) {
            Some((_, release)) => release.clone(),
            None => Stamp::zero(threads),
        };

        stamp.full.advance_to(t, position);
        stamp
    }

    fn last_release(&self, t: ThreadIdx, at: Position) -> Option<&(Position, Stamp)> {
        let releases = &self.releases[t];
        let i = releases.partition_point(|(p, _)| *p <= at);
        i.checked_sub(1).map(|i| &releases[i])
    }

    pub fn point(&self, event: EventId) -> Option<(ThreadIdx, Position)> {
        self.points[event.0 as usize]
    }

    fn stamp_at(&self, event: EventId) -> Stamp {
        match self.graph.event(event).ctx {
            ExecContext::Generation(g) => match self.generations.get(&g) {
                Some(stamp) => stamp.clone(),
                None => Stamp::zero(self.graph.threads() as usize),
            },
            ExecContext::Thread(_) => self.stamp_of(event),
            ExecContext::Async(_) => unreachable!("async operations use their issue points"),
        }
    }

    fn components(&self, b: EventId, thread: ThreadIdx) -> (Position, Position) {
        match self.graph.event(b).ctx {
            ExecContext::Generation(g) => self
                .generations
                .get(&g)
                .map(|stamp| stamp.components(thread))
                .unwrap_or_default(),
            ExecContext::Async(_) => unreachable!("async operations use their issue points"),
            ExecContext::Thread(_) => {
                let (t, position) = self.point(b).expect("a thread event");
                let (full, observed) = self
                    .last_release(t, position)
                    .map(|(_, stamp)| stamp.components(thread))
                    .unwrap_or_default();

                (if t == thread { position } else { full }, observed)
            }
        }
    }

    pub fn precedes(&self, a: EventId, b: EventId) -> bool {
        let points = self.graph.issue_points(&b);
        let ordered = |&point| self.precedes_at(a, b, |t| self.components(point, t));

        // Execution waits for every issuer. Memory visibility must hold at each
        // issue point, possibly via different observations of the same completion.
        match self.relation {
            Relation::Execution => points.iter().any(ordered),
            Relation::Memory => points.iter().all(ordered),
        }
    }

    fn precedes_at(
        &self,
        a: EventId,
        b: EventId,
        components: impl Fn(ThreadIdx) -> (Position, Position),
    ) -> bool {
        if a == b {
            return false;
        }

        let graph = self.graph;
        let position = |r: EventId| self.points[r.0 as usize].expect("a thread event");
        let ordered = |r: EventId| {
            let (t, p) = position(r);
            components(t).0 >= p
        };

        match graph.event(a).ctx {
            ExecContext::Thread(_) => ordered(a),
            ExecContext::Async(op) => {
                if graph.event(b).ctx == ExecContext::Async(op) {
                    return graph.event(b).kind == EventKind::AsyncComplete(op);
                }

                let observers = self.observers.get(&op).map_or(&[][..], Vec::as_slice);
                observers.iter().any(|&r| {
                    let (t, p) = position(r);
                    let (full, observed) = components(t);
                    r == b || full >= p || observed >= p
                })
            }
            ExecContext::Generation(g) => {
                self.generations.contains_key(&g)
                    && graph
                        .generation(g)
                        .releases
                        .iter()
                        .any(|&r| r == b || ordered(r))
            }
        }
    }

    pub fn view(&self, b: EventId) -> View<'_, 'g> {
        let stamp = match self.graph.issue_points(&b) {
            [point] => Some(self.stamp_at(*point)),
            _ => None,
        };

        View {
            hb: self,
            event: b,
            stamp,
        }
    }

    pub fn reaches(&self, a: EventId, b: EventId) -> bool {
        a == b || self.precedes(a, b)
    }

    pub fn predecessor(&self, event: EventId) -> Option<EventId> {
        let (t, position) = self.point(event)?;
        let index = position.0.checked_sub(2)?;
        Some(self.graph.program_order(t)[index as usize])
    }
}

#[derive(Debug)]
pub struct View<'h, 'g> {
    hb: &'h HappensBefore<'g>,
    event: EventId,
    stamp: Option<Stamp>,
}

impl View<'_, '_> {
    pub fn precedes(&self, a: EventId) -> bool {
        match &self.stamp {
            Some(stamp) => self.hb.precedes_at(a, self.event, |t| stamp.components(t)),
            None => self.hb.precedes(a, self.event),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GraphBuilder, ProgramPoint, Provenance, Terminal};

    #[test]
    fn collective_execution_order_does_not_imply_memory_visibility() {
        let provenance = Provenance {
            kernel: "tile".into(),
            block_dim: (2, 1, 1),
            grid_dim: (1, 1, 1),
            thread_description: None,
            targets: Vec::new(),
            instructions: Vec::new(),
        };

        let mut builder = GraphBuilder::new(provenance, 2);
        let pc = ProgramPoint(0);
        let members = [ThreadIdx(0), ThreadIdx(1)];
        let markers = members.map(|t| builder.custom_event(t, pc, "marker", "before issue"));
        let op = builder.collective_async_issue(members, pc, "tile", "tile");
        let done = builder.async_complete(op);

        for member in members {
            builder.exit(member, pc);
        }

        let graph = builder.finish(Terminal::Completed);
        let execution = HappensBefore::extract(&graph, Refused::default(), Relation::Execution);
        let memory = HappensBefore::extract(&graph, Refused::default(), Relation::Memory);

        for prior in markers {
            assert!(execution.precedes(prior, done));
            assert!(!memory.precedes(prior, done));
            assert!(!memory.view(done).precedes(prior));
        }
    }
}
