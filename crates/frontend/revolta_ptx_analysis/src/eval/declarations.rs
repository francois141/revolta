//! The orders PTX hardware performs with no synchronization the graph records, declared over
//! the events' properties (`revolta_graph::InOrder`).

use revolta_graph::{GraphBuilder, InOrder, Key, Pairing, Path, Pattern, Placement, Step, Value};

use crate::annotations::{FENCE, TCGEN05_ACCUMULATOR, TCGEN05_OPERAND, TCGEN05_PIPELINE};
use crate::eval::async_op::AsyncOpKind;
use crate::eval::fence::BEFORE_THREAD_SYNC;
use crate::eval::tensor_memory::TENSOR_MEMORY;

pub(in crate::eval) fn declare_orders(graph: &mut GraphBuilder) {
    for in_order in tcgen05_pipelines() {
        graph.declare(in_order);
    }
}

fn text(t: &'static str) -> Value {
    Value::text(t)
}

fn kind(name: &'static str) -> Pattern {
    Pattern::new().with(Key::KIND, text(name))
}

/// PTX ISA 9.7.18.6.2 and 9.7.16.6.3: the `tcgen05` operations performed in issue order with
/// no wait between them. Any other pair is ordered only once the earlier one's completion is
/// observed; `tcgen05.fence::after_thread_sync` is not required.
fn tcgen05_pipelines() -> impl Iterator<Item = InOrder> {
    let before_thread_sync = || {
        let fence = kind("fence").with(FENCE, text(BEFORE_THREAD_SYNC));
        Some(Path(vec![Step::new(fence, Placement::OnFirst)]))
    };
    let tensor = || kind("access").with(Key::SPACE, text(TENSOR_MEMORY.name));
    let loads_stores = kind("access").having(TCGEN05_PIPELINE);
    let accumulator = kind("access").having(TCGEN05_ACCUMULATOR);
    let copy = || tensor().with(Key::ASYNC, text(AsyncOpKind::Tcgen05Cp.name()));
    let operand = || kind("access").having(TCGEN05_OPERAND);
    let in_order = |name: &str, first, second, scope, through| InOrder {
        name: name.to_string(),
        first,
        second,
        scope,
        through,
    };
    [
        in_order(
            "a warp's tcgen05.ld and tcgen05.st, implicitly pipelined",
            loads_stores.clone(),
            loads_stores,
            Pairing::SameValue(TCGEN05_PIPELINE),
            None,
        ),
        in_order(
            "a thread's tcgen05.mma chain on one accumulator",
            accumulator.clone(),
            accumulator,
            Pairing::SameValue(TCGEN05_ACCUMULATOR),
            None,
        ),
        in_order(
            "a thread's tcgen05.cp, then its tcgen05.mma reading the copy",
            copy(),
            operand(),
            Pairing::SameValue(Key::ISSUER),
            None,
        ),
        in_order(
            "a tcgen05.cp, its thread's fence::before_thread_sync, then a tcgen05.mma reading it",
            copy(),
            operand(),
            Pairing::Overlap,
            before_thread_sync(),
        ),
        in_order(
            "a thread's tcgen05 operations with its fence::before_thread_sync between them",
            tensor().having(Key::ASYNC),
            tensor().having(Key::ASYNC),
            Pairing::SameValue(Key::ISSUER),
            before_thread_sync(),
        ),
    ]
    .into_iter()
}
