use std::borrow::Cow;

use revolta_graph::{EventId, GraphBuilder, ProgramPoint, Space, ThreadIdx, Value};

use crate::annotations::{FENCE, FENCE_SPACE};
use crate::ir::tcgen05::Tcgen05FenceDirection;

pub(super) const BEFORE_THREAD_SYNC: &str = "tcgen05.before_thread_sync";

#[derive(Debug, Clone, Copy)]
pub(super) enum FenceKind {
    ProxyAsync { space: Option<Space> },
    Tcgen05(Tcgen05FenceDirection),
    TensormapRelease,
    TensormapAcquire { addr: u64 },
}

impl FenceKind {
    fn name(self) -> &'static str {
        match self {
            Self::ProxyAsync { .. } => "proxy.async",
            Self::Tcgen05(Tcgen05FenceDirection::BeforeThreadSync) => BEFORE_THREAD_SYNC,
            Self::Tcgen05(Tcgen05FenceDirection::AfterThreadSync) => "tcgen05.after_thread_sync",
            Self::TensormapRelease => "tensormap.release",
            Self::TensormapAcquire { .. } => "tensormap.acquire",
        }
    }

    fn description(self) -> Cow<'static, str> {
        match self {
            Self::ProxyAsync { space: None } => "fence proxy.async".into(),
            Self::ProxyAsync { space: Some(space) } => {
                format!("fence proxy.async {}", space.name()).into()
            }
            Self::Tcgen05(Tcgen05FenceDirection::BeforeThreadSync) => {
                "fence tcgen05::before_thread_sync".into()
            }
            Self::Tcgen05(Tcgen05FenceDirection::AfterThreadSync) => {
                "fence tcgen05::after_thread_sync".into()
            }
            Self::TensormapRelease => "fence proxy.tensormap release".into(),
            Self::TensormapAcquire { addr } => {
                format!("fence proxy.tensormap acquire {addr:#x}").into()
            }
        }
    }

    pub(super) fn record(
        self,
        graph: &mut GraphBuilder,
        thread: ThreadIdx,
        pc: ProgramPoint,
    ) -> EventId {
        let event = graph.custom_event(thread, pc, "fence", self.description());

        graph.annotate(event, FENCE, Value::text(self.name()));
        if let Self::ProxyAsync { space } = self {
            graph.annotate(
                event,
                FENCE_SPACE,
                Value::text(space.map_or("all", Space::name)),
            );
        }
        event
    }
}
