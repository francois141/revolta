use std::borrow::Cow;
use std::collections::HashMap;

use id_collections::IdVec;

use crate::graph::EventGraph;
use crate::ids::{
    AccessId, AsyncOpId, CheckId, CommutingGroupId, EventId, GenerationId, ProgramPoint,
    SyncObjectId, ThreadIdx, ValueId,
};
use crate::labels::{
    Check, CustomCheck, Delta, Label, Region, Scope, Update, UpdateLabel, ViaLabel,
};
use crate::model::{
    AbortCause, AccessMode, ArrivalOrdering, AsyncOp, BarrierArrivals, CommutingGroup,
    Contribution, ContributionKind, Event, EventKind, ExecContext, Footprint, Generation,
    GenerationCounter, GenerationEvidence, GenerationKind, MemAccess, OrderingKind, Provenance,
    Space, StoredValue, SyncObject, SyncObjectKind, Terminal,
};
use crate::properties::{InOrder, Key, Value, is_builtin_kind};
use crate::rectangle::Grid;

/// Append-only construction of an [`EventGraph`] in trace order. It records what the producer
/// reports and keeps the graph's indexes consistent, including the generations of named
/// barriers and group waits; when anything happens is the producer's decision.
#[derive(Debug)]
pub struct GraphBuilder {
    graph: EventGraph,
    grids: HashMap<&'static str, &'static Grid>,
    /// The objects whose generations the builder numbers, with the index the next one takes.
    numbered: HashMap<SyncObjectKind, (SyncObjectId, u32)>,
    /// The generation each named barrier's arrivals form until it fires.
    forming_barriers: HashMap<u8, GenerationId>,
}

/// What an ordinary memory effect does at its footprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    Read,
    Write(StoredValue),
    CommutingWrite(CommutingGroupId),
}

/// An ordinary memory effect as the producer performs it: a [`MemAccess`] whose written value
/// the builder stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrdinaryAccess {
    pub space: Space,
    pub footprint: Footprint,
    pub effect: Effect,
}

/// A thread's wait for its own asynchronous operations, past the `keep_pending` most recent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupWait {
    pub family: &'static str,
    pub counter: GenerationCounter,
    pub keep_pending: u32,
}

/// Whether a thread arriving at a named barrier waits there until the generation completes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarrierWait {
    /// `bar.sync`, `s_barrier`: the thread blocks and resumes when the barrier fires.
    Blocking,
    /// `bar.arrive`: a release of the thread's prior effects; the thread continues.
    NonBlocking,
}

impl GraphBuilder {
    pub fn new(provenance: Provenance, threads: u32) -> Self {
        GraphBuilder {
            graph: EventGraph {
                provenance,
                events: IdVec::new(),
                custom_descriptions: Default::default(),
                accesses: IdVec::new(),
                commuting_groups: IdVec::new(),
                values: IdVec::new(),
                objects: IdVec::new(),
                generations: IdVec::new(),
                async_ops: IdVec::new(),
                program_order: IdVec::from_vec((0..threads).map(|_| Vec::new()).collect()),
                terminal: Terminal::Aborted {
                    thread: None,
                    pc: None,
                    cause: AbortCause::Error,
                    reason: "graph under construction".to_string(),
                },
                annotations: Default::default(),
                in_order: Vec::new(),
                checks: IdVec::new(),
            },
            grids: HashMap::new(),
            numbered: HashMap::new(),
            forming_barriers: HashMap::new(),
        }
    }

    /// Give `event` the property `key = value`. Panics on an intrinsic key, which the graph
    /// derives itself.
    pub fn annotate(&mut self, event: EventId, key: Key, value: Value) {
        self.graph
            .annotations
            .entry(event)
            .or_default()
            .add(key, value);
    }

    pub fn annotate_generation(&mut self, generation: GenerationId, key: Key, value: Value) {
        self.graph.generations[generation]
            .annotations
            .add(key, value);
    }

    /// Declare pairs the producer's hardware performs in order.
    pub fn declare(&mut self, in_order: InOrder) {
        self.graph.in_order.push(in_order);
    }

    pub fn commuting_group(
        &mut self,
        ordering: &'static str,
        dump_name: &'static str,
    ) -> CommutingGroupId {
        assert!(
            !ordering.is_empty() && ordering != "ordinary",
            "a commuting group needs a distinct ordering name from ordinary writes"
        );
        assert!(!dump_name.is_empty(), "empty commuting group name");
        self.graph.commuting_groups.push(CommutingGroup {
            ordering,
            dump_name,
        })
    }

    /// Register the builtin `check` over `scope`; returns the keys bound to its roles. The
    /// graph checks enforce it on the events later labeled with them.
    pub fn add_check<C: Check>(
        &mut self,
        name: impl Into<String>,
        check: C,
        scope: Scope,
    ) -> C::Keys {
        let id = CheckId(self.graph.checks.len() as u32);
        let (builtin, keys) = check.register(id);
        let registered = CustomCheck::new(name.into(), builtin, scope);
        assert_eq!(self.graph.checks.push(registered), id);
        keys
    }

    /// Bind `event` to `label`, a key of a registered check.
    pub fn label(&mut self, event: EventId, label: impl Into<Label>) {
        let label = label.into();
        self.graph.checks[label.check()].label(event, label, None);
    }

    /// Restrict a `Through` step to targets overlapping `region`.
    pub fn label_region(&mut self, event: EventId, via: ViaLabel, region: Region) {
        self.register_footprint(region.space, region.locations);
        let label = Label::from(via);
        let check = &mut self.graph.checks[label.check()];
        assert_eq!(
            check.scope,
            Scope::Address,
            "a region requires address scope"
        );
        check.label(event, label, Some(region));
    }

    /// Bind `event` to a `PREFIX` check's key: it moves `generation`'s counter by `delta`.
    pub fn label_update(
        &mut self,
        event: EventId,
        label: UpdateLabel,
        generation: GenerationId,
        delta: Delta,
    ) {
        let check = &mut self.graph.checks[label.check()];
        let object = self.graph.generations[generation].object;
        assert_eq!(
            check.scope,
            Scope::Generation(object),
            "counter update outside its scope"
        );

        check.update(Update {
            event,
            generation,
            delta,
        });
    }

    /// Events recorded so far: the position the next event will take.
    pub fn position(&self) -> EventId {
        EventId(self.graph.events.len() as u32)
    }

    pub fn graph_so_far(&self) -> &EventGraph {
        &self.graph
    }

    fn push(&mut self, ctx: ExecContext, kind: EventKind, pc: Option<ProgramPoint>) -> EventId {
        let id = self.graph.events.push(Event { ctx, kind, pc });
        if let ExecContext::Thread(t) = ctx {
            self.graph.program_order[t].push(id);
        }
        id
    }

    pub fn value(&mut self, value: StoredValue) -> ValueId {
        self.graph.values.push(value)
    }

    fn register_footprint(&mut self, space: Space, footprint: Footprint) {
        let (grid, rect) = match (space, footprint) {
            (Space::Global | Space::Shared, Footprint::Bytes { .. }) => return,
            (Space::Grid(grid), Footprint::Rectangle(rect)) => (grid, rect),
            (Space::Grid(_), Footprint::Bytes { .. }) => panic!("a grid requires a rectangle"),
            (Space::Global | Space::Shared, Footprint::Rectangle(_)) => {
                panic!("a rectangle requires a grid")
            }
        };
        assert!(rect.fits(grid), "rectangle outside its grid");

        let reserved = ["", Space::Global.name(), Space::Shared.name()];
        assert!(!reserved.contains(&grid.name), "invalid grid name");
        let registered = self.grids.entry(grid.name).or_insert(grid);
        assert_eq!(*registered, grid, "conflicting grid definitions");
    }

    fn push_access(&mut self, access: MemAccess) -> AccessId {
        if let OrderingKind::Commuting(group) = access.ordering {
            assert_eq!(access.mode, AccessMode::Write, "only writes can commute");
            assert!(
                self.graph.commuting_groups.get(group).is_some(),
                "unknown commuting group"
            );
        }

        self.register_footprint(access.space, access.footprint);
        self.graph.accesses.push(access)
    }

    /// A synchronous memory effect of `thread` (its own access, `access.attributed == thread`).
    pub fn thread_access(
        &mut self,
        thread: ThreadIdx,
        pc: ProgramPoint,
        access: MemAccess,
    ) -> EventId {
        let id = self.push_access(access);
        self.push(ExecContext::Thread(thread), EventKind::Access(id), Some(pc))
    }

    /// `thread`'s own ordinary access at `pc`.
    pub fn ordinary_thread_access(
        &mut self,
        thread: ThreadIdx,
        pc: ProgramPoint,
        access: OrdinaryAccess,
    ) -> EventId {
        let access = self.mem_access(thread, access);
        self.thread_access(thread, pc, access)
    }

    /// One ordinary memory effect of `op`, attributed to `attributed`.
    pub fn ordinary_async_effect(
        &mut self,
        op: AsyncOpId,
        attributed: ThreadIdx,
        access: OrdinaryAccess,
    ) -> EventId {
        let access = self.mem_access(attributed, access);
        self.async_effect(op, access)
    }

    /// The [`MemAccess`] of `access`, storing the value it writes.
    fn mem_access(&mut self, attributed: ThreadIdx, access: OrdinaryAccess) -> MemAccess {
        let (mode, ordering, value) = match access.effect {
            Effect::Read => (AccessMode::Read, OrderingKind::Ordinary, None),
            Effect::Write(stored) => (
                AccessMode::Write,
                OrderingKind::Ordinary,
                Some(self.value(stored)),
            ),
            Effect::CommutingWrite(group) => (
                AccessMode::Write,
                OrderingKind::Commuting(group),
                Some(self.value(StoredValue::Opaque)),
            ),
        };
        MemAccess {
            space: access.space,
            mode,
            ordering,
            footprint: access.footprint,
            attributed,
            value,
        }
    }

    /// `issuer` issues an asynchronous operation at `pc`.
    pub fn async_issue(
        &mut self,
        issuer: ThreadIdx,
        pc: ProgramPoint,
        kind: &'static str,
        dump_name: &'static str,
    ) -> AsyncOpId {
        assert!(!kind.is_empty(), "empty async operation kind");

        let op = AsyncOpId(self.graph.async_ops.len() as u32);
        let issue = self.push(
            ExecContext::Thread(issuer),
            EventKind::AsyncIssue(op),
            Some(pc),
        );
        self.graph.async_ops.push(AsyncOp {
            kind,
            dump_name,
            issuer,
            pc,
            issue,
            effects: Vec::new(),
            completion: None,
            tracking: Vec::new(),
        })
    }

    /// One memory effect of `op`.
    pub fn async_effect(&mut self, op: AsyncOpId, access: MemAccess) -> EventId {
        let id = self.push_access(access);
        let pc = self.graph.async_ops[op].pc;
        self.graph.async_ops[op].effects.push(id);
        self.push(ExecContext::Async(op), EventKind::Access(id), Some(pc))
    }

    /// `op` completes now, unless it already did; returns its `AsyncComplete` event.
    pub fn async_complete(&mut self, op: AsyncOpId) -> EventId {
        if let Some(done) = self.graph.async_ops[op].completion {
            return done;
        }
        let pc = self.graph.async_ops[op].pc;
        let done = self.push(
            ExecContext::Async(op),
            EventKind::AsyncComplete(op),
            Some(pc),
        );
        self.graph.async_ops[op].completion = Some(done);
        done
    }

    /// `generation` waits for `op`'s completion (completing `op` now if it has not yet).
    pub fn track(&mut self, op: AsyncOpId, generation: GenerationId) -> EventId {
        let done = self.async_complete(op);
        self.graph.async_ops[op].tracking.push(generation);
        self.graph.generations[generation]
            .contributions
            .push(Contribution {
                event: done,
                kind: ContributionKind::AsyncCompletion { op },
            });
        done
    }

    /// `thread`'s wait at `pc` completed `ops`: the next generation of its wait object tracks
    /// them, completes and releases `thread`. A wait that completed nothing records nothing.
    pub fn group_wait(
        &mut self,
        thread: ThreadIdx,
        pc: ProgramPoint,
        wait: GroupWait,
        ops: &[AsyncOpId],
    ) -> Option<GenerationId> {
        if ops.is_empty() {
            return None;
        }
        let GroupWait {
            family,
            counter,
            keep_pending,
        } = wait;
        let object = SyncObjectKind::AsyncGroupWait { thread, family };
        let kind = GenerationKind::AsyncGroupWait { keep_pending };
        let generation = self.next_generation(object, counter, kind);
        for &op in ops {
            self.track(op, generation);
        }
        self.complete_generation(generation, GenerationEvidence::default());
        self.resume(thread, pc, generation);
        Some(generation)
    }

    pub fn sync_object(
        &mut self,
        kind: SyncObjectKind,
        counter: GenerationCounter,
    ) -> SyncObjectId {
        self.graph.objects.push(SyncObject {
            kind,
            counter,
            init: None,
            inval: None,
        })
    }

    pub fn object_init(
        &mut self,
        thread: ThreadIdx,
        pc: ProgramPoint,
        object: SyncObjectId,
    ) -> EventId {
        let id = self.push(
            ExecContext::Thread(thread),
            EventKind::ObjectInit(object),
            Some(pc),
        );
        self.graph.objects[object].init = Some(id);
        id
    }

    pub fn object_inval(
        &mut self,
        thread: ThreadIdx,
        pc: ProgramPoint,
        object: SyncObjectId,
    ) -> EventId {
        let id = self.push(
            ExecContext::Thread(thread),
            EventKind::ObjectInval(object),
            Some(pc),
        );
        self.graph.objects[object].inval = Some(id);
        id
    }

    pub fn open_generation(
        &mut self,
        object: SyncObjectId,
        index: u32,
        kind: GenerationKind,
    ) -> GenerationId {
        self.graph.generations.push(Generation {
            object,
            index,
            kind,
            contributions: Vec::new(),
            releases: Vec::new(),
            completion: None,
            evidence: GenerationEvidence::default(),
            annotations: Default::default(),
        })
    }

    /// `thread` contributes to `generation` at `pc`.
    pub fn contribute(
        &mut self,
        thread: ThreadIdx,
        pc: ProgramPoint,
        generation: GenerationId,
        kind: ContributionKind,
    ) -> EventId {
        let id = self.push(
            ExecContext::Thread(thread),
            EventKind::Contribute(generation),
            Some(pc),
        );
        self.graph.generations[generation]
            .contributions
            .push(Contribution { event: id, kind });
        id
    }

    /// The thread fence after `event`, a thread event, releases through a later relaxed
    /// arrival at `generation` what precedes it.
    pub fn contribute_fence_release(&mut self, generation: GenerationId, event: EventId) {
        self.graph.generations[generation]
            .contributions
            .push(Contribution {
                event,
                kind: ContributionKind::FenceRelease,
            });
    }

    /// An exited thread (its `Exit` event `exit`) counts as arrived at `generation`.
    pub fn contribute_exited(&mut self, generation: GenerationId, exit: EventId) {
        self.graph.generations[generation]
            .contributions
            .push(Contribution {
                event: exit,
                kind: ContributionKind::Exited,
            });
    }

    /// Every thread among `threads` that has exited counts as arrived at `generation`.
    pub fn contribute_exited_threads(
        &mut self,
        generation: GenerationId,
        threads: impl IntoIterator<Item = ThreadIdx>,
    ) {
        for thread in threads {
            if let Some(exit) = self.exit_event(thread) {
                self.contribute_exited(generation, exit);
            }
        }
    }

    fn check_counter(&self, object: SyncObjectId, counter: GenerationCounter) {
        assert_eq!(
            self.graph.object(object).counter,
            counter,
            "inconsistent counter declaration for a synchronization object"
        );
    }

    fn next_generation(
        &mut self,
        object: SyncObjectKind,
        counter: GenerationCounter,
        kind: GenerationKind,
    ) -> GenerationId {
        let (id, index) = match self.numbered.get(&object) {
            Some(&(id, index)) => {
                self.check_counter(id, counter);
                (id, index)
            }
            None => (self.sync_object(object.clone(), counter), 0),
        };
        self.numbered.insert(object, (id, index + 1));
        self.open_generation(id, index, kind)
    }

    /// `thread`, an NKI instruction, releases everything before it at `pc` to the instructions
    /// ordered after it: its `Dependency` generation, complete once it contributes.
    pub fn signal(&mut self, thread: ThreadIdx, pc: ProgramPoint) -> GenerationId {
        let object = self.sync_object(
            SyncObjectKind::Dependency { producer: thread },
            GenerationCounter::None,
        );
        let generation = self.open_generation(object, 0, GenerationKind::Dependency);
        let release = ContributionKind::Arrival {
            count: 1,
            ordering: ArrivalOrdering::Release,
        };
        self.contribute(thread, pc, generation, release);
        self.complete_generation(generation, GenerationEvidence::default());
        generation
    }

    /// `thread` arrives at named barrier `id` at `pc`, joining the generation its arrivals form.
    /// The arrival that opens a generation gives the `arrivals` it fires on.
    pub fn barrier_arrive(
        &mut self,
        thread: ThreadIdx,
        pc: ProgramPoint,
        id: u8,
        counter: GenerationCounter,
        arrivals: BarrierArrivals,
        wait: BarrierWait,
    ) -> EventId {
        let generation = match self.forming_barrier(id) {
            Some(generation) => {
                self.check_counter(self.graph.generation(generation).object, counter);
                generation
            }
            None => {
                let object = SyncObjectKind::NamedBarrier { id };
                let kind = GenerationKind::Barrier { arrivals };
                let generation = self.next_generation(object, counter, kind);
                self.forming_barriers.insert(id, generation);
                generation
            }
        };
        let kind = match wait {
            BarrierWait::Blocking => ContributionKind::Blocking,
            BarrierWait::NonBlocking => ContributionKind::Arrival {
                count: 1,
                ordering: ArrivalOrdering::Release,
            },
        };
        self.contribute(thread, pc, generation, kind)
    }

    /// The generation named barrier `id`'s arrivals form, if one arrived since it last fired.
    pub fn forming_barrier(&self, id: u8) -> Option<GenerationId> {
        self.forming_barriers.get(&id).copied()
    }

    /// When named barrier `id` fires, `AllThreads` counts every exited thread as arrived
    /// (the Sync' rule), the generation completes, and its blocked threads resume in thread
    /// order. Panics unless a thread arrived at `id` since it last fired.
    pub fn barrier_fire(&mut self, id: u8) -> GenerationId {
        let generation = self.forming_barriers.remove(&id);
        let generation = generation.expect("a firing barrier was arrived at");

        let kind = self.graph.generations[generation].kind;
        if kind
            == (GenerationKind::Barrier {
                arrivals: BarrierArrivals::AllThreads,
            })
        {
            let threads = (0..self.graph.program_order.len() as u32).map(ThreadIdx);
            self.contribute_exited_threads(generation, threads);
        }

        let blocked = self.blocked_arrivals(generation);
        self.complete_generation(generation, GenerationEvidence::default());
        for (thread, pc) in blocked {
            self.resume(thread, pc, generation);
        }
        generation
    }

    /// Each thread blocking in `generation`, in thread order, with the pc it arrived at.
    fn blocked_arrivals(&self, generation: GenerationId) -> Vec<(ThreadIdx, ProgramPoint)> {
        let mut blocked: Vec<_> = self.graph.generations[generation]
            .contributions
            .iter()
            .filter(|c| c.kind == ContributionKind::Blocking)
            .map(|c| {
                let event = &self.graph.events[c.event];
                let ExecContext::Thread(thread) = event.ctx else {
                    unreachable!("a blocking contribution is its thread's event");
                };
                (
                    thread,
                    event.pc.expect("a contribution has its arrival's pc"),
                )
            })
            .collect();
        blocked.sort_by_key(|&(thread, _)| thread);
        blocked
    }

    pub fn wait_start(
        &mut self,
        thread: ThreadIdx,
        pc: ProgramPoint,
        object: SyncObjectId,
    ) -> EventId {
        self.push(
            ExecContext::Thread(thread),
            EventKind::WaitStart { object },
            Some(pc),
        )
    }

    pub fn complete_generation(
        &mut self,
        generation: GenerationId,
        evidence: GenerationEvidence,
    ) -> EventId {
        let id = self.push(
            ExecContext::Generation(generation),
            EventKind::GenerationComplete(generation),
            None,
        );
        let g = &mut self.graph.generations[generation];
        g.completion = Some(id);
        g.evidence = evidence;
        id
    }

    /// `thread`, waiting at `pc`, is released by the completed `generation`.
    pub fn resume(
        &mut self,
        thread: ThreadIdx,
        pc: ProgramPoint,
        generation: GenerationId,
    ) -> EventId {
        let id = self.push(
            ExecContext::Thread(thread),
            EventKind::Resume(generation),
            Some(pc),
        );
        self.graph.generations[generation].releases.push(id);
        id
    }

    pub fn custom_event(
        &mut self,
        thread: ThreadIdx,
        pc: ProgramPoint,
        kind: &'static str,
        description: impl Into<Cow<'static, str>>,
    ) -> EventId {
        assert!(
            !kind.is_empty() && !is_builtin_kind(kind),
            "invalid custom event kind {kind:?}"
        );

        let id = self.push(
            ExecContext::Thread(thread),
            EventKind::Custom(kind),
            Some(pc),
        );
        self.graph
            .custom_descriptions
            .insert(id, description.into());
        id
    }

    pub fn exit(&mut self, thread: ThreadIdx, pc: ProgramPoint) -> EventId {
        self.push(ExecContext::Thread(thread), EventKind::Exit, Some(pc))
    }

    /// The `Exit` event of `thread`, if it exited.
    pub fn exit_event(&self, thread: ThreadIdx) -> Option<EventId> {
        let last = *self.graph.program_order[thread].last()?;
        (self.graph.events[last].kind == EventKind::Exit).then_some(last)
    }

    pub fn access(&self, id: AccessId) -> &MemAccess {
        &self.graph.accesses[id]
    }

    pub fn finish(mut self, terminal: Terminal) -> EventGraph {
        self.graph.terminal = terminal;
        self.graph
    }
}
