#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AsyncOpKind {
    CpAsync,
    BulkCopy,
    BulkStoreRead,
    BulkStoreWrite,
    TensorCopy,
    /// A bulk wait with `.read` completes the shared reads but leaves the global writes pending.
    TensorStoreRead,
    TensorStoreWrite,
    ClcResponse,
    Wgmma,
    Tcgen05Mma,
    Tcgen05Cp,
    Tcgen05Ld,
    Tcgen05St,
}

impl AsyncOpKind {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::CpAsync => "cp.async",
            Self::BulkCopy => "cp.async.bulk",
            Self::BulkStoreRead => "cp.async.bulk (store, shared reads)",
            Self::BulkStoreWrite => "cp.async.bulk (store, global writes)",
            Self::TensorCopy => "cp.async.bulk.tensor",
            Self::TensorStoreRead => "cp.async.bulk.tensor (store, shared reads)",
            Self::TensorStoreWrite => "cp.async.bulk.tensor (store, global writes)",
            Self::ClcResponse => "clusterlaunchcontrol.try_cancel",
            Self::Wgmma => "wgmma.mma_async",
            Self::Tcgen05Mma => "tcgen05.mma",
            Self::Tcgen05Cp => "tcgen05.cp",
            Self::Tcgen05Ld => "tcgen05.ld",
            Self::Tcgen05St => "tcgen05.st",
        }
    }

    pub(super) fn dump_name(self) -> &'static str {
        match self {
            Self::CpAsync => "cp-async",
            Self::BulkCopy => "bulk-copy",
            Self::BulkStoreRead => "bulk-store-read",
            Self::BulkStoreWrite => "bulk-store-write",
            Self::TensorCopy => "tensor-copy",
            Self::TensorStoreRead => "tensor-store-read",
            Self::TensorStoreWrite => "tensor-store-write",
            Self::ClcResponse => "clc-response",
            Self::Wgmma => "wgmma",
            Self::Tcgen05Mma => "tcgen05-mma",
            Self::Tcgen05Cp => "tcgen05-cp",
            Self::Tcgen05Ld => "tcgen05-ld",
            Self::Tcgen05St => "tcgen05-st",
        }
    }
}
