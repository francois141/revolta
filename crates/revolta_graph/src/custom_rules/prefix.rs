use std::collections::BTreeMap;
use std::fmt;

use revolta_common::flow::{Network, Node};

use crate::happens_before::HappensBefore;
use crate::result::{PropertyResult, Unresolved, Witness};
use crate::{Builtin, Check, CheckId, EventId, GenerationId, Scope, Terminal};

// =================================================================
// Labels
// =================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UpdateLabel(CheckId);

impl UpdateLabel {
    pub fn check(self) -> CheckId {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Delta {
    pub arrivals: i64,
    pub bytes: i64,
}

impl Delta {
    pub fn bytes(bytes: i64) -> Self {
        Self { arrivals: 0, bytes }
    }

    pub fn is_zero(self) -> bool {
        self.arrivals == 0 && self.bytes == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Update {
    pub event: EventId,
    pub generation: GenerationId,
    pub delta: Delta,
}

/// No proper prefix allowed by execution order may bring both the arrival and byte
/// counters to zero.
#[derive(Debug, Clone, Copy)]
pub struct Prefix {
    pub arrivals: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixKeys {
    pub update: UpdateLabel,
}

impl Check for Prefix {
    type Keys = PrefixKeys;

    fn register(self, check: CheckId) -> (Builtin, PrefixKeys) {
        let arrivals = self.arrivals;
        let update = UpdateLabel(check);
        (Builtin::Prefix { arrivals }, PrefixKeys { update })
    }
}

// =================================================================
// Verification
// =================================================================

const UPDATE_CAP: usize = 4096;
const INFINITE: u128 = u128::MAX;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrefixViolation {
    Unbalanced {
        generation: GenerationId,
        remaining: i128,
    },
    Premature {
        generation: GenerationId,
        applied: Vec<EventId>,
        pending: Option<EventId>,
        potential: i128,
    },
}

impl fmt::Display for PrefixViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PrefixViolation::Unbalanced {
                generation,
                remaining,
            } => write!(
                f,
                "generation {} completed with potential {remaining} left",
                generation.0
            ),
            PrefixViolation::Premature {
                generation,
                applied,
                pending,
                potential,
            } => {
                let updates = applied.len();
                write!(
                    f,
                    "generation {} can complete early: {updates} update(s) bring its potential \
                     to {potential}",
                    generation.0
                )?;

                match pending {
                    Some(pending) => write!(f, " before e{}", pending.0),
                    None => Ok(()),
                }
            }
        }
    }
}

impl Witness for PrefixViolation {
    fn events(&self) -> impl Iterator<Item = EventId> {
        let (applied, pending) = match self {
            Self::Unbalanced { .. } => ([].as_slice(), None),
            Self::Premature {
                applied, pending, ..
            } => (applied.as_slice(), *pending),
        };

        applied.iter().copied().chain(pending)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixEvidence {
    pub generations: usize,
    pub cuts: usize,
}

pub type PrefixResult = PropertyResult<PrefixEvidence, PrefixViolation>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Weighted {
    event: EventId,
    weight: i128,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Counter {
    initial: i128,
    updates: Vec<Weighted>,
}

impl Counter {
    fn of(arrivals: u64, updates: &[Update]) -> Counter {
        let bytes = |sign: i64| -> i128 {
            let moved = updates.iter().map(|u| i128::from(u.delta.bytes * sign));
            moved.filter(|&b| b > 0).sum()
        };

        // Every prefix has |bytes| < λ, so λ × arrivals + bytes is zero exactly when
        // both counters are zero.
        let lambda = 1 + bytes(1).max(bytes(-1));
        let weight = |u: &Update| lambda * i128::from(u.delta.arrivals) + i128::from(u.delta.bytes);

        let mut updates: Vec<Weighted> = updates
            .iter()
            .map(|u| Weighted {
                event: u.event,
                weight: weight(u),
            })
            .filter(|u| u.weight != 0)
            .collect();
        updates.sort_by_key(|u| u.event);

        Counter {
            initial: lambda * i128::from(arrivals),
            updates,
        }
    }

    fn total(&self) -> i128 {
        self.initial + self.updates.iter().map(|u| u.weight).sum::<i128>()
    }
}

pub fn check_prefixes(order: &HappensBefore<'_>) -> PrefixResult {
    let graph = order.graph();
    let mut evidence = PrefixEvidence {
        generations: 0,
        cuts: 0,
    };

    let mut violations = Vec::new();
    let mut unresolved = Vec::new();
    let aborted = matches!(graph.terminal(), Terminal::Aborted { .. });

    for (_, check) in graph.checks().iter() {
        let (Builtin::Prefix { arrivals }, Scope::Generation(object)) =
            (&check.builtin, check.scope)
        else {
            continue;
        };

        if order.refused().0.contains(&object) {
            continue;
        }

        let mut by_generation: BTreeMap<GenerationId, Vec<Update>> = BTreeMap::new();
        for update in check.updates() {
            by_generation
                .entry(update.generation)
                .or_default()
                .push(*update);
        }

        for (g, updates) in by_generation {
            let counter = Counter::of(*arrivals, &updates);
            if counter.updates.is_empty() {
                continue;
            }

            evidence.generations += 1;
            let completed = graph.generation(g).completion.is_some();

            if completed && counter.total() != 0 {
                violations.push(PrefixViolation::Unbalanced {
                    generation: g,
                    remaining: counter.total(),
                });
                continue;
            }

            if !completed && aborted {
                continue;
            }

            match premature(order, g, &counter, completed, &mut evidence) {
                Ok(Some(violation)) => violations.push(violation),
                Ok(None) => {}
                Err(reason) => unresolved.push(reason),
            }
        }
    }

    PropertyResult::from_findings(evidence, violations, unresolved)
}

fn premature(
    order: &HappensBefore<'_>,
    g: GenerationId,
    counter: &Counter,
    completed: bool,
    evidence: &mut PrefixEvidence,
) -> Result<Option<PrefixViolation>, Unresolved> {
    let updates = &counter.updates;
    let negative: i128 = updates.iter().map(|u| u.weight.min(0)).sum();

    // Applying all available negative weights bounds the potential from below.
    let reachable = |m: Option<usize>| {
        let kept = m.map_or(0, |i| updates[i].weight.min(0));
        counter.initial + negative - kept <= 0
    };

    // Every proper prefix omits a maximal update. An open generation must also
    // stay positive after all recorded updates.
    let hard: Vec<Option<usize>> = if completed {
        let maximal = |&i: &usize| {
            let above = |j: usize| order.precedes(updates[i].event, updates[j].event);
            !(0..updates.len()).any(above)
        };

        (0..updates.len())
            .filter(|&i| reachable(Some(i)))
            .filter(maximal)
            .map(Some)
            .collect()
    } else {
        [None].into_iter().filter(|&m| reachable(m)).collect()
    };

    if hard.is_empty() {
        return Ok(None);
    }

    if updates.len() > UPDATE_CAP {
        let events = updates.iter().map(|u| u.event).collect();
        let reason = format!("{} updates exceed the prefix check's cap", updates.len());
        return Err(Unresolved { events, reason });
    }

    let below = (0..updates.len())
        .map(|v| {
            let under = |&u: &usize| order.precedes(updates[u].event, updates[v].event);
            (0..updates.len()).filter(under).collect()
        })
        .collect();

    let weighted = WeightedOrder {
        weights: updates.iter().map(|u| u.weight).collect(),
        below,
    };

    for m in hard {
        evidence.cuts += 1;
        let ideal = weighted.minimum_ideal(m);
        let potential = counter.initial + ideal.weight;

        if potential <= 0 {
            return Ok(Some(PrefixViolation::Premature {
                generation: g,
                applied: ideal.members.iter().map(|&i| updates[i].event).collect(),
                pending: m.map(|i| updates[i].event),
                potential,
            }));
        }
    }

    Ok(None)
}

/// Picard's minimum cut reduction (1976), adapted from SentryWard's `MinimumWeightIdealSolver`.
#[derive(Debug, Clone)]
struct WeightedOrder {
    weights: Vec<i128>,
    below: Vec<Vec<usize>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Ideal {
    members: Vec<usize>,
    weight: i128,
}

impl WeightedOrder {
    // Infinite edges force the source side to include every predecessor of each member.
    // The cut cost is then the members' total weight plus a constant.
    fn minimum_ideal(&self, excluded: Option<usize>) -> Ideal {
        let n = self.weights.len();
        let (source, sink) = (Node(n), Node(n + 1));
        let mut network = Network::new(n + 2);

        for (v, &w) in self.weights.iter().enumerate() {
            if w < 0 {
                network.add(source, Node(v), w.unsigned_abs());
            } else if w > 0 {
                network.add(Node(v), sink, w.unsigned_abs());
            }

            for &u in &self.below[v] {
                network.add(Node(v), Node(u), INFINITE);
            }
        }

        if let Some(x) = excluded {
            network.add(Node(x), sink, INFINITE);
        }

        let cut = network.min_cut(source, sink);
        let members: Vec<usize> = (0..n).filter(|&v| cut.on_source_side(Node(v))).collect();
        let weight = members.iter().map(|&v| self.weights[v]).sum();

        Ideal { members, weight }
    }
}

#[cfg(test)]
mod tests {
    use super::WeightedOrder;

    #[test]
    fn two_members_can_share_the_cost_of_a_predecessor() {
        let order = WeightedOrder {
            weights: vec![5, -4, -3],
            below: vec![vec![], vec![0], vec![0]],
        };

        let ideal = order.minimum_ideal(None);
        assert_eq!(ideal.members, [0, 1, 2]);
        assert_eq!(ideal.weight, -2);

        let excluded = order.minimum_ideal(Some(2));
        assert!(excluded.members.is_empty());
        assert_eq!(excluded.weight, 0);
    }

    #[test]
    fn exclusion_holds_even_for_the_most_negative_weight() {
        let order = WeightedOrder {
            weights: vec![i128::MIN],
            below: vec![vec![]],
        };

        assert_eq!(order.minimum_ideal(None).weight, i128::MIN);
        assert!(order.minimum_ideal(Some(0)).members.is_empty());
    }
}
