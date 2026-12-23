use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use super::declared::InOrderPairs;
use crate::happens_before::{HappensBefore, View};
use crate::{
    AccessMode, AtomicUpdate, Column, CommutingGroupId, EventGraph, EventId, EventKind,
    ExecContext, Footprint, Grid, MemAccess, OrderingKind, PropertyResult, Row, Space, Unresolved,
    Witness,
};

const RACE_CAP: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ConflictKind {
    WriteRead,
    WriteWrite,
    ReadWrite,
}

impl ConflictKind {
    pub fn of(earlier: AccessMode, later: AccessMode) -> Option<ConflictKind> {
        match (earlier, later) {
            (AccessMode::Write, AccessMode::Read) => Some(ConflictKind::WriteRead),
            (AccessMode::Write, AccessMode::Write) => Some(ConflictKind::WriteWrite),
            (AccessMode::Read, AccessMode::Write) => Some(ConflictKind::ReadWrite),
            (AccessMode::Read, AccessMode::Read) => None,
        }
    }
}

/// The single-CTA assumption gives every shared address a single owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ByteLocation {
    pub space: Space,
    pub addr: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CellLocation {
    pub grid: &'static Grid,
    pub row: Row,
    pub col: Column,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Location {
    Byte(ByteLocation),
    Cell(CellLocation),
}

impl Location {
    pub fn space(self) -> Space {
        match self {
            Location::Byte(b) => b.space,
            Location::Cell(cell) => Space::Grid(cell.grid),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Race {
    pub kind: ConflictKind,
    pub location: Location,
    pub earlier: EventId,
    pub later: EventId,
}

impl fmt::Display for Race {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self.kind {
            ConflictKind::WriteRead => "write-read",
            ConflictKind::WriteWrite => "write-write",
            ConflictKind::ReadWrite => "read-write",
        };

        match self.location {
            Location::Byte(ByteLocation { space, addr }) => {
                write!(f, "{kind} race on {} byte {addr:#x}", space.name())
            }
            Location::Cell(CellLocation { grid, row, col }) => write!(
                f,
                "{kind} race on {} memory {} {}, column {}",
                grid.name, grid.row_name, row.0, col.0
            ),
        }
    }
}

impl Witness for Race {
    fn events(&self) -> impl Iterator<Item = EventId> {
        [self.earlier, self.later].into_iter()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RaceEvidence {
    pub effects: usize,
    pub locations: usize,
}

pub type RaceResult = PropertyResult<RaceEvidence, Race>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Read,
    Exclusive,
    Commuting(CommutingGroupId),
    Atomic,
}

#[derive(Debug, Default, Clone)]
struct Frontier {
    writes: Vec<EventId>,
    group: Option<Class>,
    // Commuting writes can be unordered, so each must follow the group's predecessors.
    before: Vec<EventId>,
    reads: Vec<EventId>,
}

pub fn check_conflicts(order: &HappensBefore<'_>) -> RaceResult {
    let graph = order.graph();
    let mut frontiers: HashMap<Location, Frontier> = HashMap::new();
    let mut racy: HashSet<Location> = HashSet::new();
    let in_order = InOrderPairs::of(graph);
    let mut effects = 0;

    for (b, event) in graph.events().iter() {
        let EventKind::Access(a) = event.kind else {
            continue;
        };

        let access = graph.access(a);
        let (class, locations) = (class(access), locations(access));
        effects += 1;
        let view = order.view(b);
        let mut last_pair = None;

        for location in locations {
            let frontier = frontiers.entry(location).or_default();
            for x in needed(frontier, class) {
                if same_op(graph, x, b) {
                    continue;
                }

                // Adjacent cells of an MMA tile often share the same event pair.
                let ordered = match last_pair {
                    Some((previous, result)) if previous == x => result,
                    _ => view.precedes(x) || in_order.ordered(order, x, b),
                };
                last_pair = Some((x, ordered));
                if ordered {
                    continue;
                }

                racy.insert(location);
                break;
            }

            update(frontier, class, b, &view);
        }
    }

    let evidence = RaceEvidence {
        effects,
        locations: frontiers.len(),
    };

    let races = match racy.is_empty() {
        true => Vec::new(),
        false => every_race(order, &in_order, &racy),
    };

    PropertyResult::from_findings(evidence, races, order_dependent(order))
}

fn class(access: &MemAccess) -> Class {
    match (access.mode, access.ordering) {
        (AccessMode::Read, _) => Class::Read,
        (AccessMode::Write, OrderingKind::Ordinary) => Class::Exclusive,
        (AccessMode::Write, OrderingKind::Commuting(group)) => Class::Commuting(group),
        (AccessMode::Write, OrderingKind::Atomic(_)) => Class::Atomic,
    }
}

fn needed(frontier: &Frontier, class: Class) -> impl Iterator<Item = EventId> + '_ {
    let writes = match class {
        Class::Commuting(_) | Class::Atomic if frontier.group == Some(class) => &frontier.before,
        Class::Read | Class::Exclusive | Class::Commuting(_) | Class::Atomic => &frontier.writes,
    };

    let reads: &[EventId] = if class == Class::Read {
        &[]
    } else {
        &frontier.reads
    };

    writes.iter().chain(reads).copied()
}

fn update(frontier: &mut Frontier, class: Class, b: EventId, view: &View<'_, '_>) {
    match class {
        Class::Read => {
            frontier.reads.retain(|&r| !view.precedes(r));
            frontier.reads.push(b);
        }
        Class::Exclusive => {
            *frontier = Frontier {
                writes: vec![b],
                ..Frontier::default()
            };
        }
        Class::Commuting(_) | Class::Atomic if frontier.group == Some(class) => {
            frontier.writes.push(b)
        }
        Class::Commuting(_) | Class::Atomic => {
            let mut before = std::mem::take(&mut frontier.writes);
            before.append(&mut frontier.reads);

            *frontier = Frontier {
                writes: vec![b],
                group: Some(class),
                before,
                reads: Vec::new(),
            };
        }
    }
}

fn every_race(
    order: &HappensBefore<'_>,
    in_order: &InOrderPairs<'_>,
    racy: &HashSet<Location>,
) -> Vec<Race> {
    let graph = order.graph();
    let mut at: BTreeMap<Location, Vec<(EventId, AccessMode, OrderingKind)>> = BTreeMap::new();

    for (b, event) in graph.events().iter() {
        let EventKind::Access(a) = event.kind else {
            continue;
        };

        let access = graph.access(a);
        for location in locations(access) {
            if racy.contains(&location) {
                let effect = (b, access.mode, access.ordering);
                at.entry(location).or_default().push(effect);
            }
        }
    }

    let mut reported = HashSet::new();
    let mut races = Vec::new();

    for (location, effects) in at {
        for (j, &(b, later_mode, later)) in effects.iter().enumerate() {
            let view = order.view(b);

            for &(x, earlier_mode, earlier) in &effects[..j] {
                let Some(kind) = ConflictKind::of(earlier_mode, later_mode) else {
                    continue;
                };

                if commute(earlier, later)
                    || view.precedes(x)
                    || same_op(graph, x, b)
                    || in_order.ordered(order, x, b)
                {
                    continue;
                }

                if reported.insert((x, b)) {
                    races.push(Race {
                        kind,
                        location,
                        earlier: x,
                        later: b,
                    });
                    if races.len() == RACE_CAP {
                        return races;
                    }
                }
            }
        }
    }

    races
}

fn commute(a: OrderingKind, b: OrderingKind) -> bool {
    match (a, b) {
        (OrderingKind::Commuting(x), OrderingKind::Commuting(y)) => x == y,
        (OrderingKind::Atomic(_), OrderingKind::Atomic(_)) => true,
        _ => false,
    }
}

/// The locations whose atomics give a different result in another order the program allows:
/// the graph records one order, so nothing is known of the others.
fn order_dependent(order: &HappensBefore<'_>) -> Vec<Unresolved> {
    let graph = order.graph();
    let mut at: BTreeMap<Location, Vec<(EventId, AtomicUpdate)>> = BTreeMap::new();

    for (event, kind) in graph.events().iter().map(|(id, event)| (id, event.kind)) {
        if let EventKind::Access(a) = kind
            && let OrderingKind::Atomic(update) = graph.access(a).ordering
        {
            for location in locations(graph.access(a)) {
                at.entry(location).or_default().push((event, update));
            }
        }
    }

    let mut reported = HashSet::new();
    at.values()
        .filter_map(|atomics| unordered_pair(order, atomics))
        .filter(|&pair| reported.insert(pair))
        .take(RACE_CAP)
        .map(|(x, b)| {
            let reason = "the result of two atomics depends on their order, which no \
                          synchronization fixes: only the recorded order was checked";
            Unresolved::between(x, b, reason)
        })
        .collect()
}

fn unordered_pair(
    order: &HappensBefore<'_>,
    atomics: &[(EventId, AtomicUpdate)],
) -> Option<(EventId, EventId)> {
    let (_, first) = *atomics.first()?;
    let all_commute =
        first != AtomicUpdate::OrderSensitive && atomics.iter().all(|&(_, update)| update == first);
    if all_commute {
        return None;
    }

    atomics.iter().enumerate().find_map(|(j, &(b, later))| {
        let view = order.view(b);
        let unordered = |&&(x, earlier): &&(EventId, AtomicUpdate)| {
            let commute = earlier == later && later != AtomicUpdate::OrderSensitive;
            !commute && !view.precedes(x)
        };

        atomics[..j].iter().find(unordered).map(|&(x, _)| (x, b))
    })
}

// One async operation models a single instruction whose effects cannot race each other.
fn same_op(graph: &EventGraph, x: EventId, b: EventId) -> bool {
    match (graph.event(x).ctx, graph.event(b).ctx) {
        (ExecContext::Async(p), ExecContext::Async(q)) => p == q,
        _ => false,
    }
}

pub fn locations(access: &MemAccess) -> Vec<Location> {
    match access.footprint {
        Footprint::Bytes { addr, width } => (addr..addr + u64::from(width))
            .map(|addr| {
                Location::Byte(ByteLocation {
                    space: access.space,
                    addr,
                })
            })
            .collect(),
        Footprint::Rectangle(rect) => {
            let grid = access.space.grid();
            rect.row_range()
                .flat_map(|row| {
                    rect.column_range().map(move |col| {
                        Location::Cell(CellLocation {
                            grid,
                            row: Row(row),
                            col: Column(col),
                        })
                    })
                })
                .collect()
        }
    }
}
