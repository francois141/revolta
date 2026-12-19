use std::collections::BTreeMap;

use crate::custom_rules::between::End;
use crate::custom_rules::prefix::Update;
use crate::custom_rules::through::{Region, ViaLabel};
use crate::ids::{CheckId, EventId, SyncObjectId};

// =================================================================
// Shared labels and scope
// =================================================================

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Role(u8);

pub(super) fn key(check: CheckId, role: usize) -> Label {
    let role = Role(u8::try_from(role).expect("a check has few roles"));
    Label { check, role }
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

// =================================================================
// Custom checks
// =================================================================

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

    /// The updates labeled with the check's [`UpdateLabel`](crate::UpdateLabel), in labeling order.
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
