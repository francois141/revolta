//! The counted synchronization objects, which reuse one counter across generations, and the
//! contributions that move it. How far each moves it is the producer's declaration (a `PREFIX`
//! check's deltas), not the graph's.

use std::collections::{BTreeMap, HashSet};

use crate::{
    Contribution, ContributionKind, EventGraph, EventId, GenerationCounter, GenerationId,
    GenerationKind, SyncObjectId,
};

pub struct CounterUpdates {
    labeled: HashSet<(GenerationId, EventId)>,
}

impl CounterUpdates {
    pub fn of(graph: &EventGraph) -> Self {
        let labeled = graph
            .counter_updates()
            .filter(|update| !update.delta.is_zero())
            .map(|update| (update.generation, update.event))
            .collect();
        Self { labeled }
    }

    pub fn events(&self, graph: &EventGraph, g: GenerationId) -> Vec<EventId> {
        graph
            .generation(g)
            .contributions
            .iter()
            .filter(|c| self.moves(g, c))
            .map(|c| c.event)
            .collect()
    }

    pub fn moves(&self, g: GenerationId, contribution: &Contribution) -> bool {
        let labeled = || self.labeled.contains(&(g, contribution.event));
        match contribution.kind {
            ContributionKind::Blocking | ContributionKind::Exited => true,
            ContributionKind::Arrival { count, .. } => count != 0 || labeled(),
            ContributionKind::CounterUpdate | ContributionKind::AsyncCompletion { .. } => labeled(),
            ContributionKind::FenceRelease => false,
        }
    }
}

pub fn sequences(graph: &EventGraph) -> BTreeMap<SyncObjectId, Vec<GenerationId>> {
    let mut by_object = BTreeMap::<SyncObjectId, Vec<GenerationId>>::new();
    for (g, generation) in graph.generations().iter() {
        match graph.object(generation.object).counter {
            GenerationCounter::None => continue,
            GenerationCounter::Reusable => by_object.entry(generation.object).or_default().push(g),
        }
    }

    for generations in by_object.values_mut() {
        generations.sort_by_key(|&g| {
            let generation = graph.generation(g);
            let pre_init = generation.kind == GenerationKind::PreInit;
            (!pre_init, generation.index)
        });
    }
    by_object
}
