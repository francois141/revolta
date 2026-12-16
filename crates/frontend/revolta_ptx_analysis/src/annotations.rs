use revolta_graph::Key;

pub const PROXY: Key = Key::of("proxy");
pub const OPERAND_ROLE: Key = Key::of("operand_role");
pub const FENCE: Key = Key::of("fence");
pub const FENCE_SPACE: Key = Key::of("fence_space");
pub const BULK_WAIT_SCOPE: Key = Key::of("bulk_wait_scope");

pub const WARP: Key = Key::of("warp");
pub const WARP_MASK: Key = Key::of("warp_mask");
pub const TMEM_COL: Key = Key::of("tmem_col");
pub const TMEM_COLS: Key = Key::of("tmem_cols");

pub const MBARRIER_ADDR: Key = Key::of("mbarrier_addr");
pub const MBARRIER_ARRIVAL: Key = Key::of("mbarrier_arrival");
pub const PARITY: Key = Key::of("parity");
pub const COMPLETED_PHASES: Key = Key::of("completed_phases");
pub const ARRIVED: Key = Key::of("arrived");
pub const EXPECTED_ARRIVALS: Key = Key::of("expected_arrivals");
pub const PENDING_TX: Key = Key::of("pending_tx");

/// The warp of a `tcgen05.ld` or `tcgen05.st` effect, whose pairs PTX ISA 9.7.18.6.2 pipelines.
pub const TCGEN05_PIPELINE: Key = Key::of("tcgen05_pipeline");

/// The accumulator chain of a `tcgen05.mma` accumulator effect: its issuing thread and `D`.
pub const TCGEN05_ACCUMULATOR: Key = Key::of("tcgen05_accumulator");

/// Marks a `tcgen05.mma`'s Tensor Memory operand reads (`[a-tmem]`, `scale_A`, `scale_B`).
pub const TCGEN05_OPERAND: Key = Key::of("tcgen05_operand");
