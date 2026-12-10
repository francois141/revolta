//! What gfx950 hardware orders beyond the synchronization the graph records, declared over the
//! events' properties (`revolta_graph::InOrder`). The ISA adds no custom check.

use revolta_graph::{GraphBuilder, InOrder, Key, Pairing, Pattern, Value};

pub(super) const VM_COUNTER: Key = Key::of("amd_vm_counter");
pub(super) const DS: &str = "ds";

pub(super) fn declare_orders(graph: &mut GraphBuilder) {
    let ds = Pattern::new()
        .with(Key::KIND, Value::text("access"))
        .with(Key::ASYNC, Value::text(DS));
    graph.declare(InOrder {
        name: "a wave's DS instructions, which the LDS performs in issue order".to_string(),
        first: ds.clone(),
        second: ds,
        scope: Pairing::SameValue(Key::ISSUER),
        through: None,
    });

    let vm = Pattern::new().with(VM_COUNTER, Value::text("vmcnt"));
    graph.declare(InOrder {
        name: "a wave's vector memory instructions return in issue order (CDNA4 section 4.4)"
            .to_string(),
        first: vm.clone(),
        second: vm,
        scope: Pairing::SameValue(Key::ISSUER),
        through: None,
    });
}
