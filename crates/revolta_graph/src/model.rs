use std::fmt;

use revolta_common::rectangle::{Grid, Rectangle};
use revolta_expr::symbolic_full::ExprId;

use crate::Annotations;
use crate::ids::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecContext {
    Thread(ThreadIdx),
    Async(AsyncOpId),
    Generation(GenerationId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Event {
    pub ctx: ExecContext,
    pub kind: EventKind,
    pub pc: Option<ProgramPoint>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    Access(AccessId),
    Contribute(GenerationId),
    WaitStart { object: SyncObjectId },
    Resume(GenerationId),
    GenerationComplete(GenerationId),
    AsyncIssue(AsyncOpId),
    AsyncComplete(AsyncOpId),
    ObjectInit(SyncObjectId),
    ObjectInval(SyncObjectId),
    Custom(&'static str),
    Exit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Space {
    Global,
    Shared,
    Grid(&'static Grid),
}

impl Space {
    pub fn name(self) -> &'static str {
        match self {
            Space::Global => "global",
            Space::Shared => "shared",
            Space::Grid(grid) => grid.name,
        }
    }

    pub(crate) fn grid(self) -> &'static Grid {
        match self {
            Space::Grid(grid) => grid,
            Space::Global | Space::Shared => panic!("a rectangle requires a grid"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccessMode {
    Read,
    Write,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OrderingKind {
    Ordinary,
    Commuting(CommutingGroupId),
    /// A read-modify-write that is atomic with every other one of its location.
    Atomic(AtomicUpdate),
}

/// What the order of two atomics on one location decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomicUpdate {
    /// Nothing between updates of the same name: their results are unused and their operation
    /// is commutative and associative.
    Commutative(&'static str),
    /// The value it returns or leaves behind.
    OrderSensitive,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CommutingGroup {
    pub ordering: &'static str,
    pub dump_name: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Footprint {
    Bytes { addr: u64, width: u32 },
    Rectangle(Rectangle),
}

impl Footprint {
    pub fn overlaps(&self, other: &Footprint) -> bool {
        fn intersect(a: u64, n: u32, b: u64, m: u32) -> bool {
            let (a, b) = (u128::from(a), u128::from(b));
            n > 0 && m > 0 && a < b + u128::from(m) && b < a + u128::from(n)
        }

        match (*self, *other) {
            (Footprint::Bytes { addr: a, width: aw }, Footprint::Bytes { addr: b, width: bw }) => {
                intersect(a, aw, b, bw)
            }
            (Footprint::Rectangle(a), Footprint::Rectangle(b)) => {
                intersect(a.row.0.into(), a.rows, b.row.0.into(), b.rows)
                    && intersect(a.col.0.into(), a.cols, b.col.0.into(), b.cols)
            }
            (Footprint::Bytes { .. }, Footprint::Rectangle(_))
            | (Footprint::Rectangle(_), Footprint::Bytes { .. }) => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoredValue {
    Scalar(ExprId),
    Pair(ExprId, ExprId),
    Quad([ExprId; 4]),
    Opaque,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemAccess {
    pub space: Space,
    pub mode: AccessMode,
    pub ordering: OrderingKind,
    pub footprint: Footprint,
    pub attributed: ThreadIdx,
    pub value: Option<ValueId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SyncObjectKind {
    NamedBarrier {
        id: u8,
    },
    PhasedBarrier {
        name: &'static str,
        phase_name: &'static str,
    },
    Collective,
    AsyncGroupWait {
        thread: ThreadIdx,
        family: &'static str,
    },
    Dependency {
        producer: ThreadIdx,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerationCounter {
    None,
    Reusable,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyncObject {
    pub kind: SyncObjectKind,
    pub counter: GenerationCounter,
    pub init: Option<EventId>,
    pub inval: Option<EventId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BarrierArrivals {
    AllThreads,
    Count(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CollectiveSide {
    Entry,
    Exit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemberOrdering {
    Synchronizing,
    ExecutionOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerationKind {
    Barrier {
        arrivals: BarrierArrivals,
    },
    Phase,
    PreInit,
    Collective {
        pc: ProgramPoint,
        side: CollectiveSide,
        ordering: MemberOrdering,
    },
    AsyncGroupWait {
        keep_pending: u32,
    },
    Dependency,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContributionKind {
    Blocking,
    Arrival {
        count: u64,
        ordering: ArrivalOrdering,
    },
    Exited,
    AsyncCompletion {
        op: AsyncOpId,
    },
    CounterUpdate,
    FenceRelease,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArrivalOrdering {
    Release,
    Relaxed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Contribution {
    pub event: EventId,
    pub kind: ContributionKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GenerationEvidence {
    pub surplus_arrivals: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Generation {
    pub object: SyncObjectId,
    pub index: u32,
    pub kind: GenerationKind,
    pub contributions: Vec<Contribution>,
    pub releases: Vec<EventId>,
    pub completion: Option<EventId>,
    pub evidence: GenerationEvidence,
    pub annotations: Annotations,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsyncOp {
    pub kind: &'static str,
    pub(crate) dump_name: &'static str,
    pub issuer: ThreadIdx,
    pub pc: ProgramPoint,
    pub issue: EventId,
    pub effects: Vec<AccessId>,
    pub completion: Option<EventId>,
    pub tracking: Vec<GenerationId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Terminal {
    Completed,
    Stuck {
        blocked: Vec<BlockedThread>,
    },
    Aborted {
        thread: Option<ThreadIdx>,
        pc: Option<ProgramPoint>,
        cause: AbortCause,
        reason: String,
    },
}

impl fmt::Display for Terminal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Terminal::Completed => write!(f, "completed"),
            Terminal::Stuck { blocked } => {
                write!(f, "stuck ({} blocked thread(s))", blocked.len())
            }
            Terminal::Aborted { reason, .. } => write!(f, "aborted: {reason}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbortCause {
    Unsupported,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockedThread {
    pub thread: ThreadIdx,
    pub pc: ProgramPoint,
    pub on: BlockedOn,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockedOn {
    Barrier {
        generation: GenerationId,
    },
    Collective {
        generation: GenerationId,
        missing: Vec<ThreadIdx>,
    },
    Wait {
        object: SyncObjectId,
        state: Annotations,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Provenance {
    pub kernel: String,
    pub block_dim: (u32, u32, u32),
    pub grid_dim: (u32, u32, u32),
    pub thread_description: Option<&'static str>,
    pub targets: Vec<String>,
    pub instructions: Vec<InstructionInfo>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstructionInfo {
    pub kind: &'static str,
    pub span: Option<(usize, usize)>,
}
