use std::collections::BTreeMap;

use crate::ids::{CheckId, EventId, GenerationId, SyncObjectId};
use crate::model::{Footprint, Space};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Label {
    check: CheckId,
    role: Role,
}

impl Label {
    pub fn check(self) -> CheckId {
        self.check
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ViaLabel(Label);

impl From<ViaLabel> for Label {
    fn from(via: ViaLabel) -> Label {
        via.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UpdateLabel(CheckId);

impl UpdateLabel {
    pub fn check(self) -> CheckId {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Role(u8);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    pub space: Space,
    pub locations: Footprint,
}

impl Region {
    pub fn bytes(space: Space, addr: u64, width: u32) -> Region {
        Region {
            space,
            locations: Footprint::Bytes { addr, width },
        }
    }

    pub(crate) fn overlaps(self, (space, footprint): (Space, Footprint)) -> bool {
        self.space == space && self.locations.overlaps(&footprint)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// Endpoint footprints overlap. A region on a `Through` step must overlap the second endpoint.
    Address,
    Resource(EventId),
    Barrier(SyncObjectId),
    Generation(SyncObjectId),
    Block,
}

impl Scope {
    pub fn is_resource(self) -> bool {
        !matches!(self, Scope::Address | Scope::Generation(_))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    Anywhere,
    OnFirst,
    OnSecond,
    OnEither,
}

/// Whether a [`Between`] lifetime must end on a completed trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    Optional,
    Required,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Builtin {
    Ordered,
    Before,
    Between { end: End },
    Through { via: Vec<Placement> },
    Prefix { arrivals: u64 },
}

impl Builtin {
    pub fn name(&self) -> &'static str {
        match self {
            Builtin::Ordered => "ORDERED",
            Builtin::Before => "BEFORE",
            Builtin::Between { .. } => "BETWEEN",
            Builtin::Through { .. } => "THROUGH",
            Builtin::Prefix { .. } => "PREFIX",
        }
    }

    fn roles(&self) -> usize {
        match self {
            Builtin::Ordered => 1,
            Builtin::Before => 2,
            Builtin::Between { .. } => 3,
            Builtin::Through { via } => 2 + via.len(),
            Builtin::Prefix { .. } => 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomCheck {
    pub name: String,
    pub builtin: Builtin,
    pub scope: Scope,
    labeled: Vec<Vec<EventId>>,
    regions: BTreeMap<(Label, EventId), Region>,
    updates: Vec<Update>,
}

impl CustomCheck {
    pub(crate) fn new(name: String, builtin: Builtin, scope: Scope) -> CustomCheck {
        let scoped = match (&builtin, scope) {
            (Builtin::Prefix { .. }, scope) => matches!(scope, Scope::Generation(_)),
            (Builtin::Between { .. }, scope) => scope.is_resource(),
            (_, scope) => !matches!(scope, Scope::Generation(_)),
        };
        assert!(scoped, "{} has no meaning over {scope:?}", builtin.name());
        let labeled = vec![Vec::new(); builtin.roles()];
        CustomCheck {
            name,
            builtin,
            scope,
            labeled,
            regions: BTreeMap::new(),
            updates: Vec::new(),
        }
    }

    /// The events labeled `label`, in trace order.
    pub fn events(&self, label: impl Into<Label>) -> &[EventId] {
        let label = label.into();
        &self.labeled[usize::from(label.role.0)]
    }

    pub fn regions(&self) -> impl Iterator<Item = (ViaLabel, EventId, Region)> {
        self.regions
            .iter()
            .map(|(&(label, event), &region)| (ViaLabel(label), event, region))
    }

    pub fn region(&self, label: ViaLabel, event: EventId) -> Option<Region> {
        self.regions.get(&(label.0, event)).copied()
    }

    /// The updates labeled with the check's [`UpdateLabel`], in labeling order.
    pub fn updates(&self) -> &[Update] {
        &self.updates
    }

    pub(crate) fn label(&mut self, event: EventId, label: Label, region: Option<Region>) {
        let events = &mut self.labeled[usize::from(label.role.0)];
        let Err(at) = events.binary_search(&event) else {
            let existing = self.regions.get(&(label, event)).copied();
            assert_eq!(existing, region, "conflicting label regions");
            return;
        };

        events.insert(at, event);
        if let Some(region) = region {
            self.regions.insert((label, event), region);
        }
    }

    pub(crate) fn update(&mut self, update: Update) {
        self.updates.push(update);
    }
}

pub trait Check {
    type Keys;

    #[doc(hidden)]
    fn register(self, check: CheckId) -> (Builtin, Self::Keys);
}

/// Every pair of distinct members in scope must be ordered in one direction or the other.
#[derive(Debug, Clone, Copy)]
pub struct Ordered;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrderedKeys {
    pub member: Label,
}

/// Each `first` must precede every other event labeled `second` in scope.
#[derive(Debug, Clone, Copy)]
pub struct Before;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BeforeKeys {
    pub first: Label,
    pub second: Label,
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

/// Only ordered endpoint pairs require a path through the `via` labels in sequence.
#[derive(Debug, Clone)]
pub struct Through {
    pub via: Vec<Placement>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThroughKeys {
    pub first: Label,
    pub via: Vec<ViaLabel>,
    pub second: Label,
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

fn key(check: CheckId, role: usize) -> Label {
    let role = Role(u8::try_from(role).expect("a check has few roles"));
    Label { check, role }
}

impl OrderedKeys {
    pub(crate) fn of(check: CheckId) -> OrderedKeys {
        OrderedKeys {
            member: key(check, 0),
        }
    }
}

impl BeforeKeys {
    pub(crate) fn of(check: CheckId) -> BeforeKeys {
        BeforeKeys {
            first: key(check, 0),
            second: key(check, 1),
        }
    }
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

impl ThroughKeys {
    pub(crate) fn of(check: CheckId, steps: usize) -> ThroughKeys {
        ThroughKeys {
            first: key(check, 0),
            second: key(check, 1),
            via: (0..steps)
                .map(|step| ViaLabel(key(check, 2 + step)))
                .collect(),
        }
    }
}

impl Check for Ordered {
    type Keys = OrderedKeys;

    fn register(self, check: CheckId) -> (Builtin, OrderedKeys) {
        (Builtin::Ordered, OrderedKeys::of(check))
    }
}

impl Check for Before {
    type Keys = BeforeKeys;

    fn register(self, check: CheckId) -> (Builtin, BeforeKeys) {
        (Builtin::Before, BeforeKeys::of(check))
    }
}

impl Check for Between {
    type Keys = BetweenKeys;

    fn register(self, check: CheckId) -> (Builtin, BetweenKeys) {
        (Builtin::Between { end: self.end }, BetweenKeys::of(check))
    }
}

impl Check for Through {
    type Keys = ThroughKeys;

    fn register(self, check: CheckId) -> (Builtin, ThroughKeys) {
        let keys = ThroughKeys::of(check, self.via.len());
        (Builtin::Through { via: self.via }, keys)
    }
}

impl Check for Prefix {
    type Keys = PrefixKeys;

    fn register(self, check: CheckId) -> (Builtin, PrefixKeys) {
        let arrivals = self.arrivals;
        let update = UpdateLabel(check);
        (Builtin::Prefix { arrivals }, PrefixKeys { update })
    }
}
