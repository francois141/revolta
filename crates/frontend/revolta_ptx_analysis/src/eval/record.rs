//! Recording the candidate execution into its event graph (`revolta_graph`). The interpreter
//! calls these at the points where it performs an effect or a synchronization; nothing here
//! feeds back into execution, and no property of the trace is checked.

use std::collections::HashMap;

use revolta_graph::{
    AccessMode, Annotations, ArrivalOrdering, AsyncOpId, AtomicUpdate,
    BarrierArrivals as GraphArrivals, BarrierWait, BlockedOn, BlockedThread, CollectiveSide,
    Column, ContributionKind, Delta, Effect, EventId, Footprint, GenerationCounter,
    GenerationEvidence, GenerationId, GenerationKind, GroupWait, MemberOrdering, OrdinaryAccess,
    ProgramPoint, Rectangle, Row, Space, StoredValue, SyncObjectId, SyncObjectKind, ThreadIdx,
    Value as Property,
};

use crate::annotations::{
    ARRIVED, BULK_WAIT_SCOPE, COMPLETED_PHASES, EXPECTED_ARRIVALS, MBARRIER_ADDR, MBARRIER_ARRIVAL,
    OPERAND_ROLE, PARITY, PENDING_TX, PROXY, TCGEN05_ACCUMULATOR, TCGEN05_OPERAND,
    TCGEN05_PIPELINE, TMEM_COL, TMEM_COLS, WARP, WARP_MASK,
};
use crate::eval::async_op::AsyncOpKind;
use crate::eval::fence::FenceKind;
use crate::eval::interp::{BarrierArrivals, Interpreter, Status};
use crate::eval::rules::implies_proxy_fence;
use crate::eval::tensor_memory::TENSOR_MEMORY;
use crate::eval::value::{MbarrierId, Value};
use crate::eval::wgmma::{WARPGROUP_SIZE, is_wgmma};
use crate::eval::{ThreadId, WARP_SIZE};
use crate::ir::{BulkWaitScope, InstrId, LoweredInstr, MemSpace};

pub const MBARRIER: SyncObjectKind = SyncObjectKind::PhasedBarrier {
    name: "mbarrier",
    phase_name: "phase",
};

pub const CLUSTER_BARRIER: SyncObjectKind = SyncObjectKind::PhasedBarrier {
    name: "cluster-barrier",
    phase_name: "cluster-barrier-phase",
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct IssuedOp {
    pub(super) id: AsyncOpId,
    pub(super) kind: AsyncOpKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Proxy {
    Generic,
    Async,
    TensorMap,
}

impl Proxy {
    fn property(self) -> Property {
        Property::text(match self {
            Self::Generic => "generic",
            Self::Async => "async",
            Self::TensorMap => "tensormap",
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OperandRole {
    Plain,
    Source,
    Destination,
    MmaA,
    MmaB,
    Accumulator,
    MmaScaleA,
    MmaScaleB,
    TmemData,
    TensorMap,
}

impl OperandRole {
    fn property(self) -> Property {
        Property::text(match self {
            Self::Plain => "plain",
            Self::Source => "source",
            Self::Destination => "destination",
            Self::MmaA => "mma_a",
            Self::MmaB => "mma_b",
            Self::Accumulator => "accumulator",
            Self::MmaScaleA => "mma_scale_a",
            Self::MmaScaleB => "mma_scale_b",
            Self::TmemData => "tmem_data",
            Self::TensorMap => "tensor_map",
        })
    }
}

/// Who performs a memory access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::eval) enum AccessOrigin {
    /// The thread's own synchronous access.
    Thread,
    /// An effect of asynchronous operation `op` on its `role` operand, through `proxy`.
    Async {
        op: IssuedOp,
        proxy: Proxy,
        role: OperandRole,
    },
    /// The deferred application of an effect recorded at issue (a landing `cp.async`).
    Applied,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum GroupFamily {
    CpAsync,
    Bulk,
}

impl GroupFamily {
    fn name(self) -> &'static str {
        match self {
            Self::CpAsync => "cp.async",
            Self::Bulk => "cp.async.bulk",
        }
    }
}

/// Which `tcgen05.wait` completes an async Tensor Memory op.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(in crate::eval) enum Tcgen05Wait {
    Ld,
    St,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum MbarrierArrival {
    Release { count: u64, expect_tx: u64 },
    AsyncTracked { count: u64 },
}

/// An mbarrier object's graph identity: one lifetime, the phase before its phase 0, and its
/// phases by index.
#[derive(Debug)]
struct MbarrierRecord {
    object: SyncObjectId,
    pre_init: GenerationId,
    phases: Vec<GenerationId>,
}

/// One warp's collective object and its next instance number.
#[derive(Debug, Clone, Copy)]
struct CollectiveObject {
    object: SyncObjectId,
    next: u32,
}

/// A collective instance whose entry generation is forming.
#[derive(Debug, Clone, Copy)]
struct FormingCollective {
    entry: GenerationId,
    index: u32,
    object: SyncObjectId,
    ordering: MemberOrdering,
}

/// Producer-side graph bookkeeping: the forming generation of every synchronization object the
/// builder does not track and the async ops awaiting a completion association. Execution never
/// reads it.
#[derive(Debug, Default)]
pub(in crate::eval) struct Recording {
    warps: HashMap<u32, CollectiveObject>,
    forming_warp_ops: HashMap<(u32, InstrId, u32), FormingCollective>,
    mbarriers: HashMap<MbarrierId, MbarrierRecord>,
    issued_mmas: HashMap<ThreadId, Vec<AsyncOpId>>,
    /// The accumulator effects of the `tcgen05.mma` being recorded.
    accumulator_effects: Vec<(EventId, AccessMode, Rectangle)>,
    /// Each accumulator chain, by its issuing thread and the rectangles its MMAs write.
    accumulator_chains: HashMap<(ThreadId, Vec<Rectangle>), i64>,
    tcgen05_pending: HashMap<(u32, Tcgen05Wait), Vec<AsyncOpId>>,
    cluster: Option<ClusterRecord>,
    /// Each thread's latest release fence since its last cluster arrival: the event before it.
    cluster_fences: HashMap<ThreadId, EventId>,
}

/// The cluster barrier's graph identity: its object and its phases by index, the last forming.
#[derive(Debug)]
struct ClusterRecord {
    object: SyncObjectId,
    phases: Vec<GenerationId>,
}

impl Recording {
    /// `t`'s thread fence after event `before` releases what precedes it.
    pub(in crate::eval) fn note_cluster_fence(&mut self, t: ThreadId, before: EventId) {
        self.cluster_fences.insert(t, before);
    }
}

pub(in crate::eval) fn tix(t: ThreadId) -> ThreadIdx {
    ThreadIdx(t.0)
}

pub(in crate::eval) fn point(pc: InstrId) -> ProgramPoint {
    ProgramPoint(pc.0)
}

/// The graph space of a recorded access; local memory is thread-private and not recorded.
fn graph_space(space: MemSpace) -> Option<Space> {
    match space {
        MemSpace::Global => Some(Space::Global),
        MemSpace::Shared => Some(Space::Shared),
        MemSpace::Local | MemSpace::Param | MemSpace::Const => None,
    }
}

fn stored(value: Value) -> StoredValue {
    match value {
        Value::Scalar(e) => StoredValue::Scalar(e),
        Value::Pair(lo, hi) => StoredValue::Pair(lo, hi),
        Value::Quad(b0, b1, b2, b3) => StoredValue::Quad([b0, b1, b2, b3]),
        Value::Mbarrier(_) => StoredValue::Opaque,
    }
}

fn graph_arrivals(arrivals: BarrierArrivals) -> GraphArrivals {
    match arrivals {
        BarrierArrivals::FullCta => GraphArrivals::AllThreads,
        BarrierArrivals::Count(n) => GraphArrivals::Count(n),
    }
}

impl Interpreter<'_> {
    /// Record a byte-addressed memory effect (`value` for writes).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::eval) fn record_mem_access(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        space: MemSpace,
        addr: u64,
        width: u64,
        value: Option<Value>,
        origin: AccessOrigin,
    ) {
        let effect = match value {
            Some(value) => Effect::Write(stored(value)),
            None => Effect::Read,
        };
        self.record_access(t, pc, space, addr, width, effect, origin);
    }

    /// Record `t`'s atomic read-modify-write as one event, labeled as a read and as a write.
    pub(in crate::eval) fn record_atomic(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        space: MemSpace,
        addr: u64,
        width: u64,
        update: AtomicUpdate,
    ) {
        let effect = Effect::Atomic(update);
        let origin = AccessOrigin::Thread;
        if let Some(event) = self.record_access(t, pc, space, addr, width, effect, origin)
            && let Some(space) = graph_space(space)
        {
            let read = (space, Proxy::Generic, AccessMode::Read);
            self.rules.byte_access(&mut self.graph, event, read, false);
        }
    }

    /// Record `t`'s operation on mbarrier `id`, the 8-byte object at shared address `addr`.
    pub(in crate::eval) fn record_mbarrier_access(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        id: MbarrierId,
        addr: u64,
    ) {
        let effect = Effect::CommutingWrite(self.rules.mbarrier_writes);
        let event = self.record_access(
            t,
            pc,
            MemSpace::Shared,
            addr,
            8,
            effect,
            AccessOrigin::Thread,
        );
        if let Some(event) = event {
            self.rules.mbarrier_use(&mut self.graph, id, event);
        }
    }

    /// Record `t`'s `mbarrier.inval` of `id`, after its write of the object's bytes.
    pub(in crate::eval) fn record_mbarrier_inval(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        id: MbarrierId,
    ) {
        let object = self.rec.mbarriers[&id].object;
        let event = self.graph.object_inval(tix(t), point(pc), object);
        self.rules.mbarrier_inval(&mut self.graph, id, event);
    }

    /// Record `t`'s fence of `kind`.
    pub(in crate::eval) fn record_fence(&mut self, t: ThreadId, pc: InstrId, kind: FenceKind) {
        let event = kind.record(&mut self.graph, tix(t), point(pc));
        self.rules.fence(&mut self.graph, event, kind);
    }

    /// Record `t`'s write of an object Revolta keeps outside the byte memory (a tensor map)
    /// over its bytes `[addr, addr + width)`.
    pub(in crate::eval) fn record_opaque_write(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        space: MemSpace,
        addr: u64,
        width: u64,
    ) {
        let effect = Effect::Write(StoredValue::Opaque);
        self.record_access(t, pc, space, addr, width, effect, AccessOrigin::Thread);
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::eval) fn record_access(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        space: MemSpace,
        addr: u64,
        width: u64,
        effect: Effect,
        origin: AccessOrigin,
    ) -> Option<EventId> {
        let space = graph_space(space)?;
        let mode = match effect {
            Effect::Read => AccessMode::Read,
            Effect::Write(_) | Effect::CommutingWrite(_) | Effect::Atomic(_) => AccessMode::Write,
        };
        let footprint = Footprint::Bytes {
            addr,
            width: width as u32,
        };
        let access = OrdinaryAccess {
            space,
            footprint,
            effect,
        };

        let (event, proxy, role, fenced) = match origin {
            AccessOrigin::Thread => {
                let event = self.graph.ordinary_thread_access(tix(t), point(pc), access);
                (event, Proxy::Generic, OperandRole::Plain, false)
            }
            AccessOrigin::Async { op, proxy, role } => {
                let event = self.graph.ordinary_async_effect(op.id, tix(t), access);
                let fenced = implies_proxy_fence(op.kind);
                (event, proxy, role, fenced)
            }
            AccessOrigin::Applied => return None,
        };

        self.annotate_access(event, proxy, role);
        let access = (space, proxy, mode);
        self.rules
            .byte_access(&mut self.graph, event, access, fenced);
        Some(event)
    }

    fn annotate_access(&mut self, event: EventId, proxy: Proxy, role: OperandRole) {
        self.graph.annotate(event, PROXY, proxy.property());
        self.graph.annotate(event, OPERAND_ROLE, role.property());
    }

    /// Record one Tensor Memory effect of `op`: lanes `[lane, lane + lanes)` x columns
    /// `[col, col + cols)`, attributed to `t`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::eval) fn record_tmem_effect(
        &mut self,
        op: IssuedOp,
        t: ThreadId,
        (mode, role): (AccessMode, OperandRole),
        lane: u32,
        lanes: u32,
        col: u32,
        cols: u32,
    ) {
        let effect = match mode {
            AccessMode::Read => Effect::Read,
            AccessMode::Write => Effect::Write(StoredValue::Opaque),
        };
        let rectangle = Rectangle {
            row: Row(lane),
            rows: lanes,
            col: Column(col),
            cols,
        };

        let access = OrdinaryAccess {
            space: Space::Grid(&TENSOR_MEMORY),
            footprint: Footprint::Rectangle(rectangle),
            effect,
        };
        let event = self.graph.ordinary_async_effect(op.id, tix(t), access);
        self.annotate_access(event, Proxy::Async, role);

        let columns = (col as u16, cols as u16);
        self.rules.tmem_access(&mut self.graph, event, columns);
        match (op.kind, role) {
            (AsyncOpKind::Tcgen05Ld | AsyncOpKind::Tcgen05St, _) => {
                let warp = i64::from(t.0 / WARP_SIZE);
                self.graph
                    .annotate(event, TCGEN05_PIPELINE, Property::Int(warp));
            }
            (AsyncOpKind::Tcgen05Mma, OperandRole::Accumulator) => {
                self.rec.accumulator_effects.push((event, mode, rectangle));
            }
            (AsyncOpKind::Tcgen05Mma, _) => {
                let marked = Property::text("tmem");
                self.graph.annotate(event, TCGEN05_OPERAND, marked);
            }
            _ => {}
        }
    }

    /// Record `op`'s effect on the cells `(lane_base + lane, col_base + col)` of `cells`, merging
    /// runs of consecutive columns of one lane into one rectangle.
    pub(in crate::eval) fn record_tmem_cells(
        &mut self,
        op: IssuedOp,
        t: ThreadId,
        effect: (AccessMode, OperandRole),
        lane_base: u32,
        col_base: u32,
        cells: impl Iterator<Item = (u32, u32)>,
    ) {
        let mut run: Option<(u32, u32, u32)> = None;
        for (lane, col) in cells {
            let (lane, col) = (lane_base + lane, col_base + col);
            run = match run {
                Some((l, c, n)) if l == lane && c + n == col => Some((l, c, n + 1)),
                Some((l, c, n)) => {
                    self.record_tmem_effect(op, t, effect, l, 1, c, n);
                    Some((lane, col, 1))
                }
                None => Some((lane, col, 1)),
            };
        }
        if let Some((l, c, n)) = run {
            self.record_tmem_effect(op, t, effect, l, 1, c, n);
        }
    }

    /// Record `op`'s effect over lanes `lanes` (ascending) x columns `[col, col + cols)`, as
    /// one rectangle per run of consecutive lanes.
    pub(in crate::eval) fn record_tmem_lanes(
        &mut self,
        op: IssuedOp,
        t: ThreadId,
        effect: (AccessMode, OperandRole),
        lanes: &[u32],
        (col, cols): (u32, u32),
    ) {
        let mut i = 0;
        while i < lanes.len() {
            let start = lanes[i];
            let mut end = i + 1;
            while end < lanes.len() && lanes[end] == lanes[end - 1] + 1 {
                end += 1;
            }
            self.record_tmem_effect(op, t, effect, start, (end - i) as u32, col, cols);
            i = end;
        }
    }

    /// `t` allocates Tensor Memory columns `[col, col + cols)` under the CTA's permit.
    pub(in crate::eval) fn record_tmem_alloc(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        col: u16,
        cols: u16,
    ) {
        let event = self
            .graph
            .custom_event(tix(t), point(pc), "tmem_alloc", "tmem-alloc");
        self.annotate_columns(event, col, cols);
        self.rules.tmem_alloc(&mut self.graph, event, (col, cols));
    }

    /// `t` frees Tensor Memory columns `[col, col + cols)`.
    pub(in crate::eval) fn record_tmem_dealloc(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        col: u16,
        cols: u16,
    ) {
        let event = self
            .graph
            .custom_event(tix(t), point(pc), "tmem_dealloc", "tmem-dealloc");
        self.annotate_columns(event, col, cols);
        self.rules.tmem_dealloc(&mut self.graph, event, (col, cols));
    }

    fn annotate_columns(&mut self, event: EventId, col: u16, cols: u16) {
        self.graph
            .annotate(event, TMEM_COL, Property::Int(col.into()));
        self.graph
            .annotate(event, TMEM_COLS, Property::Int(cols.into()));
    }

    /// `t`'s warp gives up the CTA's allocation permit.
    pub(in crate::eval) fn record_tmem_relinquish(&mut self, t: ThreadId, pc: InstrId) {
        let event =
            self.graph
                .custom_event(tix(t), point(pc), "tmem_relinquish", "tmem-relinquish");
        self.rules.tmem_relinquish(&mut self.graph, event);
    }

    // =====================================================================
    // Named barriers
    // =====================================================================

    /// `t` arrives at named barrier `id`, waiting there for `bar.sync`.
    pub(in crate::eval) fn record_barrier_arrival(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        id: u32,
        arrivals: BarrierArrivals,
        wait: BarrierWait,
    ) {
        let arrivals = graph_arrivals(arrivals);
        self.graph.barrier_arrive(
            tix(t),
            point(pc),
            id as u8,
            GenerationCounter::Reusable,
            arrivals,
            wait,
        );
    }

    /// Named barrier `id` fires, releasing the threads blocked in it; a full-CTA barrier also
    /// counts every exited thread.
    pub(in crate::eval) fn record_barrier_fire(&mut self, id: u32) {
        self.graph.barrier_fire(id as u8);
    }

    // =====================================================================
    // Warp collectives
    // =====================================================================

    /// `t` arrives at the warp op at `pc` over `mask`.
    pub(in crate::eval) fn record_warp_op_arrival(&mut self, t: ThreadId, pc: InstrId, mask: u32) {
        let warp = t.0 / WARP_SIZE;
        let key = (warp, pc, mask);
        let forming = match self.rec.forming_warp_ops.get(&key) {
            Some(&f) => f,
            None => {
                let collective = self
                    .rec
                    .warps
                    .entry(warp)
                    .or_insert_with(|| CollectiveObject {
                        object: self
                            .graph
                            .sync_object(SyncObjectKind::Collective, GenerationCounter::None),
                        next: 0,
                    });
                let index = collective.next;
                collective.next += 1;
                let object = collective.object;
                let ordering = match self.program.instruction(pc) {
                    Some(LoweredInstr::BarWarpSync { .. }) => MemberOrdering::Synchronizing,
                    _ => MemberOrdering::ExecutionOnly,
                };
                let entry = self.graph.open_generation(
                    object,
                    index,
                    GenerationKind::Collective {
                        pc: point(pc),
                        side: CollectiveSide::Entry,
                        ordering,
                    },
                );
                self.annotate_warp(entry, warp, mask);
                let f = FormingCollective {
                    entry,
                    index,
                    object,
                    ordering,
                };
                self.rec.forming_warp_ops.insert(key, f);
                f
            }
        };
        self.graph
            .contribute(tix(t), point(pc), forming.entry, ContributionKind::Blocking);
    }

    fn annotate_warp(&mut self, generation: GenerationId, warp: u32, mask: u32) {
        self.graph
            .annotate_generation(generation, WARP, Property::Int(warp.into()));
        self.graph
            .annotate_generation(generation, WARP_MASK, Property::Int(mask.into()));
    }

    /// A collective fires: its entry completes (exited `lanes` counted), its live `members`
    /// resume into the op, and its exit generation opens for the op's completions.
    fn record_collective_entry(
        &mut self,
        forming: FormingCollective,
        pc: InstrId,
        members: &[ThreadId],
        lanes: impl Iterator<Item = u32>,
    ) -> GenerationId {
        self.graph
            .contribute_exited_threads(forming.entry, lanes.map(ThreadIdx));
        self.graph
            .complete_generation(forming.entry, GenerationEvidence::default());
        for &m in members {
            self.graph.resume(tix(m), point(pc), forming.entry);
        }
        self.graph.open_generation(
            forming.object,
            forming.index,
            GenerationKind::Collective {
                pc: point(pc),
                side: CollectiveSide::Exit,
                ordering: forming.ordering,
            },
        )
    }

    /// The warp op at `pc` over `mask` fires for its live `members`; returns its exit
    /// generation.
    pub(in crate::eval) fn record_warp_op_entry(
        &mut self,
        pc: InstrId,
        mask: u32,
        members: &[ThreadId],
    ) -> GenerationId {
        let warp = members[0].0 / WARP_SIZE;
        let forming = self
            .rec
            .forming_warp_ops
            .remove(&(warp, pc, mask))
            .expect("a firing warp op was arrived at");
        let (base, n_threads) = (warp * WARP_SIZE, self.n_threads);
        // Lanes past the CTA's last thread are no graph threads: they never ran, so never
        // exited either.
        let lanes = (0..WARP_SIZE)
            .filter(move |lane| mask & (1 << lane) != 0)
            .map(move |lane| base + lane)
            .filter(move |&tid| tid < n_threads);
        let exit = self.record_collective_entry(forming, pc, members, lanes);
        self.annotate_warp(exit, warp, mask);
        exit
    }

    /// The op's live `members` leave through its `exit` generation.
    pub(in crate::eval) fn record_collective_exit(
        &mut self,
        exit: GenerationId,
        pc: InstrId,
        members: &[ThreadId],
    ) {
        for &m in members {
            self.graph
                .contribute(tix(m), point(pc), exit, ContributionKind::Blocking);
        }
        self.graph
            .complete_generation(exit, GenerationEvidence::default());
        for &m in members {
            self.graph.resume(tix(m), point(pc), exit);
        }
    }

    // =====================================================================
    // mbarriers
    // =====================================================================

    /// `mbarrier.init` created object `id` at `addr`: a new lifetime, its pre-init phase
    /// complete and phase 0 forming.
    pub(in crate::eval) fn record_mbarrier_init(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        id: MbarrierId,
        addr: u64,
        expected_arrivals: u64,
    ) {
        let object = self
            .graph
            .sync_object(MBARRIER, GenerationCounter::Reusable);
        let init = self.graph.object_init(tix(t), point(pc), object);

        self.graph
            .annotate(init, MBARRIER_ADDR, Property::Int(addr as i64));
        self.graph.annotate(
            init,
            EXPECTED_ARRIVALS,
            Property::Int(expected_arrivals as i64),
        );
        self.rules
            .mbarrier_init(&mut self.graph, id, object, init, expected_arrivals);

        let pre_init = self
            .graph
            .open_generation(object, 0, GenerationKind::PreInit);
        self.graph
            .annotate_generation(pre_init, PARITY, Property::Int(1));
        self.graph
            .complete_generation(pre_init, GenerationEvidence::default());

        let phase0 = self.open_mbarrier_phase(object, 0);
        self.rec.mbarriers.insert(
            id,
            MbarrierRecord {
                object,
                pre_init,
                phases: vec![phase0],
            },
        );
    }

    fn open_mbarrier_phase(&mut self, object: SyncObjectId, index: u32) -> GenerationId {
        let phase = self
            .graph
            .open_generation(object, index, GenerationKind::Phase);
        self.graph
            .annotate_generation(phase, PARITY, Property::Int(i64::from(index % 2)));
        phase
    }

    /// The forming phase of mbarrier `id`.
    pub(in crate::eval) fn forming_phase(&self, id: MbarrierId) -> GenerationId {
        *self.rec.mbarriers[&id]
            .phases
            .last()
            .expect("an mbarrier always has a forming phase")
    }

    /// After an arrival or transaction update on `id`, close every phase the table completed
    /// since `phases_before` and open the next one.
    pub(in crate::eval) fn record_mbarrier_progress(&mut self, id: MbarrierId, phases_before: u64) {
        let now = self.mbarriers.completed_phases(id);
        for _ in phases_before..now {
            let record = &self.rec.mbarriers[&id];
            let (object, forming) = (record.object, *record.phases.last().unwrap());
            let index = record.phases.len() as u32;
            let pending_tx = self.mbarriers.pending_tx(id);
            self.graph
                .annotate_generation(forming, PENDING_TX, Property::Int(pending_tx));
            self.graph
                .complete_generation(forming, GenerationEvidence::default());

            let next = self.open_mbarrier_phase(object, index);
            self.rec.mbarriers.get_mut(&id).unwrap().phases.push(next);
        }
    }

    pub(in crate::eval) fn record_mbarrier_arrival(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        id: MbarrierId,
        arrival: MbarrierArrival,
    ) {
        let (count, expect_tx, ordering) = match arrival {
            MbarrierArrival::Release { count, expect_tx } => {
                (count, expect_tx, ArrivalOrdering::Release)
            }
            MbarrierArrival::AsyncTracked { count } => (count, 0, ArrivalOrdering::Relaxed),
        };

        let kind = ContributionKind::Arrival { count, ordering };
        let delta = Delta {
            arrivals: -(count as i64),
            bytes: expect_tx as i64,
        };
        let event = self.record_mbarrier_update(t, pc, id, kind, delta);

        if let MbarrierArrival::AsyncTracked { .. } = arrival {
            self.graph
                .annotate(event, MBARRIER_ARRIVAL, Property::text("async-tracked"));
        }
    }

    fn record_mbarrier_update(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        id: MbarrierId,
        kind: ContributionKind,
        delta: Delta,
    ) -> EventId {
        let phase = self.forming_phase(id);
        let event = self.graph.contribute(tix(t), point(pc), phase, kind);
        self.rules
            .mbarrier_update(&mut self.graph, id, event, phase, delta);
        event
    }

    pub(in crate::eval) fn record_mbarrier_bytes(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        id: MbarrierId,
        bytes: i64,
    ) {
        self.record_mbarrier_update(
            t,
            pc,
            id,
            ContributionKind::CounterUpdate,
            Delta::bytes(bytes),
        );
    }

    /// `t` starts waiting on `id` for parity `phase_parity`.
    pub(in crate::eval) fn record_mbarrier_wait(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        id: MbarrierId,
        phase_parity: bool,
    ) {
        let object = self.rec.mbarriers[&id].object;
        let wait = self.graph.wait_start(tix(t), point(pc), object);
        self.graph
            .annotate(wait, PARITY, Property::Int(phase_parity.into()));
    }

    /// `t`'s wait on `id` returns, bound to the latest completed phase (the pre-init phase
    /// before phase 0 completes); ops that phase tracks are thereby observed.
    pub(in crate::eval) fn record_mbarrier_wake(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        id: MbarrierId,
    ) {
        let record = &self.rec.mbarriers[&id];
        let phase = match self.mbarriers.completed_phases(id) {
            0 => record.pre_init,
            completed => record.phases[completed as usize - 1],
        };
        self.graph.resume(tix(t), point(pc), phase);
    }

    // =====================================================================
    // Cluster barrier
    // =====================================================================

    /// The cluster barrier's forming phase, creating the object on first use.
    fn forming_cluster_phase(&mut self) -> GenerationId {
        if self.rec.cluster.is_none() {
            let object = self
                .graph
                .sync_object(CLUSTER_BARRIER, GenerationCounter::Reusable);
            let phase0 = self.graph.open_generation(object, 0, GenerationKind::Phase);

            self.rec.cluster = Some(ClusterRecord {
                object,
                phases: vec![phase0],
            });
        }
        let record = self.rec.cluster.as_ref().expect("created above");
        *record.phases.last().expect("a forming phase")
    }

    /// `t` arrives at the cluster barrier, releasing what `ordering` says; a relaxed arrival
    /// also releases what precedes `t`'s latest release fence since its last arrival.
    pub(in crate::eval) fn record_cluster_arrival(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        ordering: ArrivalOrdering,
    ) {
        let phase = self.forming_cluster_phase();
        let fence = self.rec.cluster_fences.remove(&t);
        if let (ArrivalOrdering::Relaxed, Some(before)) = (ordering, fence) {
            self.graph.contribute_fence_release(phase, before);
        }
        let arrival = ContributionKind::Arrival { count: 1, ordering };
        self.graph.contribute(tix(t), point(pc), phase, arrival);
    }

    /// The forming phase completes, `exited` (exited threads that did not arrive) counted as
    /// arrived, and the next one opens.
    pub(in crate::eval) fn record_cluster_phase_complete(&mut self, exited: &[ThreadId]) {
        let phase = self.forming_cluster_phase();
        self.graph
            .contribute_exited_threads(phase, exited.iter().map(|&t| tix(t)));
        self.graph
            .complete_generation(phase, GenerationEvidence::default());
        let record = self.rec.cluster.as_mut().expect("a forming phase exists");
        let index = record.phases.len() as u32;
        let next = self
            .graph
            .open_generation(record.object, index, GenerationKind::Phase);
        record.phases.push(next);
    }

    /// `t`'s `barrier.cluster.wait` returns, released by completed `phase`.
    pub(in crate::eval) fn record_cluster_wake(&mut self, t: ThreadId, pc: InstrId, phase: u64) {
        let record = self
            .rec
            .cluster
            .as_ref()
            .expect("a waited phase was arrived at");
        let generation = record.phases[phase as usize];
        self.graph.resume(tix(t), point(pc), generation);
    }

    /// The blocked-thread record of `t` for a stuck terminal state.
    pub(in crate::eval) fn blocked_record(&self, t: ThreadId) -> BlockedThread {
        let state = &self.threads[t];
        let on = match state.status {
            Status::AtBarrier { id, .. } => BlockedOn::Barrier {
                generation: self
                    .graph
                    .forming_barrier(id as u8)
                    .expect("a blocked thread's barrier is forming"),
            },
            Status::AtWarpOp { mask } => {
                let warp = t.0 / WARP_SIZE;
                let forming = self.rec.forming_warp_ops[&(warp, state.pc, mask)];
                let width = if is_wgmma(self.program.instruction(state.pc)) {
                    WARPGROUP_SIZE
                } else {
                    WARP_SIZE
                };
                let base = t.0 / width * width;
                let missing = (0..width)
                    .filter(|lane| mask & (1 << (lane % WARP_SIZE)) != 0)
                    .map(|lane| ThreadId(base + lane))
                    .filter(|&m| {
                        (m.0 as usize) < self.threads.len()
                            && !matches!(self.threads[m].status, Status::Exited)
                            && !(self.threads[m].status == state.status
                                && self.threads[m].pc == state.pc)
                    })
                    .map(tix)
                    .collect();
                BlockedOn::Collective {
                    generation: forming.entry,
                    missing,
                }
            }
            Status::AtClusterBarrier { phase } => BlockedOn::Barrier {
                generation: self
                    .rec
                    .cluster
                    .as_ref()
                    .expect("an arrived cluster barrier")
                    .phases[phase as usize],
            },
            Status::AtMbarrier { id, phase_parity } => {
                let (completed_phases, arrived, expected, pending_tx) =
                    self.mbarriers.forming_state(id);
                let mut state = Annotations::default();
                state.add(PARITY, Property::Int(phase_parity.into()));
                state.add(COMPLETED_PHASES, Property::Int(completed_phases as i64));
                state.add(ARRIVED, Property::Int(arrived as i64));
                state.add(EXPECTED_ARRIVALS, Property::Int(expected as i64));
                state.add(PENDING_TX, Property::Int(pending_tx));

                BlockedOn::Wait {
                    object: self.rec.mbarriers[&id].object,
                    state,
                }
            }
            Status::Ready | Status::Exited => unreachable!("only blocked threads are recorded"),
        };
        BlockedThread {
            thread: tix(t),
            pc: point(state.pc),
            on,
        }
    }

    // =====================================================================
    // Asynchronous operations
    // =====================================================================

    pub(in crate::eval) fn record_async_issue(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        kind: AsyncOpKind,
    ) -> IssuedOp {
        let id = self
            .graph
            .async_issue(tix(t), point(pc), kind.name(), kind.dump_name());
        IssuedOp { id, kind }
    }

    /// `op`'s completion counts `bytes` on mbarrier `id`'s forming phase.
    pub(in crate::eval) fn record_tracked_by_mbarrier(
        &mut self,
        op: AsyncOpId,
        id: MbarrierId,
        bytes: u64,
    ) {
        let phase = self.forming_phase(id);
        let completion = self.graph.track(op, phase);
        let delta = Delta::bytes(-(bytes as i64));
        self.rules
            .mbarrier_update(&mut self.graph, id, completion, phase, delta);
    }

    /// A new `tcgen05.mma` (or `.cp`) of `t`: every later commit of `t` tracks it, even once
    /// some thread observed it complete (PTX ISA 9.7.16.12.1: a commit tracks "all the prior
    /// asynchronous tcgen05 operations ... initiated by the executing thread").
    pub(in crate::eval) fn record_mma_issued(&mut self, t: ThreadId, op: AsyncOpId) {
        self.rec.issued_mmas.entry(t).or_default().push(op);
        let effects = std::mem::take(&mut self.rec.accumulator_effects);
        let mut written: Vec<Rectangle> = effects
            .iter()
            .filter(|(_, mode, _)| *mode == AccessMode::Write)
            .map(|(_, _, rectangle)| *rectangle)
            .collect();
        if written.is_empty() {
            return;
        }
        written.sort_unstable();
        let next = self.rec.accumulator_chains.len() as i64;
        let chain = *self
            .rec
            .accumulator_chains
            .entry((t, written))
            .or_insert(next);
        for (event, _, _) in effects {
            self.graph
                .annotate(event, TCGEN05_ACCUMULATOR, Property::Int(chain));
        }
    }

    /// `tcgen05.commit` by `t` on `id`: the phase forming now tracks every MMA `t` issued.
    pub(in crate::eval) fn record_mma_commit(&mut self, t: ThreadId, id: MbarrierId) {
        let phase = self.forming_phase(id);
        let ops = self.rec.issued_mmas.get(&t).cloned().unwrap_or_default();
        for op in ops {
            self.graph.track(op, phase);
        }
    }

    /// A `tcgen05.ld`/`.st` of `warp` awaits that warp's matching `tcgen05.wait`.
    pub(in crate::eval) fn record_tcgen05_pending(
        &mut self,
        warp: u32,
        wait: Tcgen05Wait,
        op: AsyncOpId,
    ) {
        self.rec
            .tcgen05_pending
            .entry((warp, wait))
            .or_default()
            .push(op);
    }

    /// `warp`'s `tcgen05.wait` completes its pending ops of that kind into `exit`.
    pub(in crate::eval) fn record_tcgen05_wait(
        &mut self,
        warp: u32,
        wait: Tcgen05Wait,
        exit: GenerationId,
    ) {
        let ops = self
            .rec
            .tcgen05_pending
            .remove(&(warp, wait))
            .unwrap_or_default();
        for op in ops {
            self.graph.track(op, exit);
        }
    }

    pub(super) fn record_group_commit(&mut self, t: ThreadId, pc: InstrId, family: GroupFamily) {
        let description = match family {
            GroupFamily::CpAsync => "commit-group cp.async",
            GroupFamily::Bulk => "commit-group bulk",
        };
        self.graph
            .custom_event(tix(t), point(pc), "commit", description);
    }

    /// `t`'s `cp.async.wait_group` keeping `keep_pending` groups completed `ops`.
    pub(in crate::eval) fn record_group_wait(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        keep_pending: u32,
        ops: &[AsyncOpId],
    ) {
        let wait = GroupWait {
            family: GroupFamily::CpAsync.name(),
            counter: GenerationCounter::None,
            keep_pending,
        };
        self.graph.group_wait(tix(t), point(pc), wait, ops);
    }

    /// `t`'s `cp.async.bulk.wait_group{.read}` keeping `keep_pending` groups completed `ops`.
    pub(in crate::eval) fn record_bulk_group_wait(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        keep_pending: u32,
        scope: BulkWaitScope,
        ops: &[AsyncOpId],
    ) {
        let wait = GroupWait {
            family: GroupFamily::Bulk.name(),
            counter: GenerationCounter::None,
            keep_pending,
        };
        let Some(generation) = self.graph.group_wait(tix(t), point(pc), wait, ops) else {
            return;
        };
        let scope = match scope {
            BulkWaitScope::SourceReads => "reads",
            BulkWaitScope::Complete => "complete",
        };
        self.graph
            .annotate_generation(generation, BULK_WAIT_SCOPE, Property::text(scope));
    }

    pub(in crate::eval) fn record_exit(&mut self, t: ThreadId, pc: InstrId) -> EventId {
        self.graph.exit(tix(t), point(pc))
    }
}
