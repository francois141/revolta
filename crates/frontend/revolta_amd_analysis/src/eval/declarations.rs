//! What gfx950 hardware orders beyond the synchronization the graph records, declared over the
//! events' properties (`revolta_graph::InOrder`). The ISA adds no custom check.

use revolta_graph::{GraphBuilder, InOrder, Key, Pairing, Pattern, Value};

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
}
