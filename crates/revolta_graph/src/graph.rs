use std::borrow::Cow;
use std::collections::BTreeMap;

use id_collections::IdVec;

use crate::ids::*;
use crate::model::*;
use crate::{Annotations, CustomCheck, InOrder, Update};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventGraph {
    pub(crate) provenance: Provenance,
    pub(crate) events: IdVec<EventId, Event>,
    pub(crate) custom_descriptions: BTreeMap<EventId, Cow<'static, str>>,
    pub(crate) accesses: IdVec<AccessId, MemAccess>,
    pub(crate) commuting_groups: IdVec<CommutingGroupId, CommutingGroup>,
    pub(crate) values: IdVec<ValueId, StoredValue>,
    pub(crate) objects: IdVec<SyncObjectId, SyncObject>,
    pub(crate) generations: IdVec<GenerationId, Generation>,
    pub(crate) async_ops: IdVec<AsyncOpId, AsyncOp>,
    pub(crate) program_order: IdVec<ThreadIdx, Vec<EventId>>,
    pub(crate) terminal: Terminal,
    pub(crate) annotations: BTreeMap<EventId, Annotations>,
    pub(crate) in_order: Vec<InOrder>,
    pub(crate) checks: IdVec<CheckId, CustomCheck>,
}

impl EventGraph {
    pub fn provenance(&self) -> &Provenance {
        &self.provenance
    }

    pub fn terminal(&self) -> &Terminal {
        &self.terminal
    }

    pub fn threads(&self) -> u32 {
        self.program_order.len() as u32
    }

    pub fn events(&self) -> &IdVec<EventId, Event> {
        &self.events
    }

    pub fn event(&self, id: EventId) -> &Event {
        &self.events[id]
    }

    pub fn accesses(&self) -> &IdVec<AccessId, MemAccess> {
        &self.accesses
    }

    pub fn access(&self, id: AccessId) -> &MemAccess {
        &self.accesses[id]
    }

    pub fn values(&self) -> &IdVec<ValueId, StoredValue> {
        &self.values
    }

    pub fn value(&self, id: ValueId) -> StoredValue {
        self.values[id]
    }

    pub fn objects(&self) -> &IdVec<SyncObjectId, SyncObject> {
        &self.objects
    }

    pub fn object(&self, id: SyncObjectId) -> &SyncObject {
        &self.objects[id]
    }

    pub fn generations(&self) -> &IdVec<GenerationId, Generation> {
        &self.generations
    }

    pub fn generation(&self, id: GenerationId) -> &Generation {
        &self.generations[id]
    }

    pub fn async_ops(&self) -> &IdVec<AsyncOpId, AsyncOp> {
        &self.async_ops
    }

    pub fn async_op(&self, id: AsyncOpId) -> &AsyncOp {
        &self.async_ops[id]
    }

    pub fn checks(&self) -> &IdVec<CheckId, CustomCheck> {
        &self.checks
    }

    pub fn check(&self, id: CheckId) -> &CustomCheck {
        &self.checks[id]
    }

    pub fn counter_updates(&self) -> impl Iterator<Item = &Update> {
        self.checks.values().flat_map(CustomCheck::updates)
    }

    pub fn program_order(&self, thread: ThreadIdx) -> &[EventId] {
        &self.program_order[thread]
    }

    pub fn thread_of(&self, event: EventId) -> Option<ThreadIdx> {
        match self.events[event].ctx {
            ExecContext::Thread(t) => Some(t),
            ExecContext::Async(_) | ExecContext::Generation(_) => None,
        }
    }

    pub fn issuer(&self, op: AsyncOpId) -> Option<ThreadIdx> {
        let [issue] = &*self.async_ops[op].issues else {
            return None;
        };

        self.thread_of(*issue)
    }

    pub(crate) fn issue_points<'a>(&'a self, event: &'a EventId) -> &'a [EventId] {
        match self.event(*event).ctx {
            ExecContext::Async(op) => &self.async_ops[op].issues,
            ExecContext::Thread(_) | ExecContext::Generation(_) => std::slice::from_ref(event),
        }
    }

    pub(crate) fn path_targets<'a>(&'a self, event: &'a EventId) -> &'a [EventId] {
        match self.issue_points(event) {
            [_] => std::slice::from_ref(event),
            issues => issues,
        }
    }

    /// Async effects act for their attributed lane, which may differ from the issuer.
    pub fn acting_thread(&self, event: EventId) -> Option<ThreadIdx> {
        let ev = &self.events[event];
        match ev.ctx {
            ExecContext::Thread(t) => Some(t),
            ExecContext::Async(op) => match ev.kind {
                EventKind::Access(a) => match self.accesses[a].attributed {
                    Attribution::Thread(thread) => Some(thread),
                    Attribution::AllIssuers => None,
                },
                _ => self.issuer(op),
            },
            ExecContext::Generation(_) => None,
        }
    }
}
