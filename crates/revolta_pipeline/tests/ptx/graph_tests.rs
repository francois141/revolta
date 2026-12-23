//! The analysis stage's graph artifact on real test kernels: what the candidate execution
//! records, built and inspected without any property checker, and the symbolic outputs
//! consumed without graph verification.

#[path = "../../../revolta_graph/tests/support/validate.rs"]
mod validate;

use std::collections::HashSet;

use crate::common;

use revolta_equivalence::{EquivCheckOptions, EquivOutcome, check_output_equivalence};
use revolta_graph::{
    AccessMode, ArrivalOrdering, AsyncOpId, BlockedOn, CollectiveSide, Column, ContributionKind,
    Delta, EventGraph, EventId, EventKind, ExecContext, Footprint, GenerationCounter,
    GenerationKind, Key, Rectangle, Region, Row, Scope, Space, SyncObjectKind, Terminal, ThreadIdx,
    Value,
};
use revolta_ptx_analysis::annotations::{
    ARRIVED, BULK_WAIT_SCOPE, COMPLETED_PHASES, EXPECTED_ARRIVALS, FENCE, FENCE_SPACE,
    MBARRIER_ADDR, MBARRIER_ARRIVAL, OPERAND_ROLE, PARITY, PENDING_TX, PROXY, TMEM_COL, TMEM_COLS,
    WARP, WARP_MASK,
};
use revolta_ptx_analysis::{
    AnalysisResult, CLUSTER_BARRIER, MBARRIER, OutputsUnavailable, PtxAnalysisConfig, TENSOR_MEMORY,
};

use common::*;
use validate::validate_graph;

fn run(module: &Ptx, config: PtxAnalysisConfig) -> AnalysisResult {
    let result = analyze_only(module, None, config).expect("the execution starts");
    assert_eq!(
        validate_graph(&result.graph),
        Ok(()),
        "{}",
        result.graph.dump()
    );
    result
}

fn kinds(graph: &EventGraph, thread: u32) -> Vec<EventKind> {
    graph
        .program_order(ThreadIdx(thread))
        .iter()
        .map(|&e| graph.event(e).kind)
        .collect()
}

#[test]
fn a_barrier_exchange_records_one_full_cta_generation() {
    let r = run(
        &ptx!(parse "success/shared_exchange_with_barrier"),
        in_out_config(2, 2),
    );
    let g = &r.graph;
    let barriers: Vec<_> = g
        .generations()
        .values()
        .filter(|generation| matches!(generation.kind, GenerationKind::Barrier { .. }))
        .collect();
    assert_eq!(barriers.len(), 1);
    assert_eq!(
        g.object(barriers[0].object).counter,
        GenerationCounter::Reusable
    );
    assert_eq!(barriers[0].contributions.len(), 2);
    assert!(
        barriers[0]
            .contributions
            .iter()
            .all(|c| c.kind == ContributionKind::Blocking)
    );
    assert_eq!(barriers[0].releases.len(), 2);
    for t in 0..2 {
        assert!(matches!(
            kinds(g, t).as_slice(),
            [
                EventKind::Access(_),
                EventKind::Access(_),
                EventKind::Contribute(_),
                EventKind::Resume(_),
                EventKind::Access(_),
                EventKind::Access(_),
                EventKind::Exit
            ]
        ));
    }
    assert_eq!(g.terminal(), &Terminal::Completed);
}

#[test]
fn cluster_barrier_phases_reuse_one_counter() {
    let r = run(
        &ptx!(parse "success/cluster_barrier_two_phases"),
        in_out_config(2, 2),
    );
    let graph = &r.graph;
    let phases: Vec<_> = graph
        .generations()
        .values()
        .filter(|g| g.kind == GenerationKind::Phase && g.completion.is_some())
        .collect();
    assert_eq!(phases.len(), 2);
    assert_eq!(phases[0].object, phases[1].object);

    let barrier = graph.object(phases[0].object);
    assert_eq!(barrier.kind, CLUSTER_BARRIER);
    assert_eq!(barrier.counter, GenerationCounter::Reusable);
    assert!(graph.dump().contains(" cluster-barrier-phase complete="));
}

#[test]
fn cluster_and_memory_barriers_keep_separate_phases() {
    let r = run(
        &ptx!(parse "success/cluster_barrier_publishes_mbarrier_init"),
        in_out_config(2, 2),
    );
    let graph = &r.graph;
    let phases = |kind| {
        let (id, barrier) = graph
            .objects()
            .iter()
            .find(|(_, o)| o.kind == kind)
            .unwrap();
        assert_eq!(barrier.counter, GenerationCounter::Reusable);
        graph
            .generations()
            .values()
            .filter(|g| g.object == id && g.completion.is_some())
            .map(|g| (g.kind, g.index))
            .collect::<Vec<_>>()
    };

    assert_eq!(phases(CLUSTER_BARRIER), [(GenerationKind::Phase, 0)]);
    assert_eq!(
        phases(MBARRIER),
        [(GenerationKind::PreInit, 0), (GenerationKind::Phase, 0)]
    );

    let dump = graph.dump();
    assert!(dump.contains(" mbarrier init="));
    assert!(dump.contains(" cluster-barrier init="));
    assert!(dump.contains(" pre-init complete="));
    assert!(dump.contains(" arrive count=1 relaxed"));
    assert!(!dump.contains(" mbarrier_arrival="));
}

#[test]
fn analyzing_twice_dumps_identical_graphs() {
    let module = ptx!(parse "success/cp_async_bulk_every_reader_waiting_is_accepted");
    let a = run(&module, bulk_copy_config()).graph.dump();
    let b = run(&module, bulk_copy_config()).graph.dump();
    assert_eq!(a, b);
}

#[test]
fn symbolic_outputs_are_consumed_without_graph_verification() {
    let module = ptx!(parse "success/shared_exchange_with_barrier");
    let a = run(&module, in_out_config(2, 2));
    let b = run(&module, in_out_config(2, 2));
    let report = check_output_equivalence(
        &a.symbolic_outputs()
            .unwrap()
            .lower(revolta_expr::Lowering::Folded)
            .unwrap(),
        &b.symbolic_outputs()
            .unwrap()
            .lower(revolta_expr::Lowering::Folded)
            .unwrap(),
        &["out".to_string()],
        &EquivCheckOptions::default(),
    )
    .unwrap();
    assert!(matches!(report.outcome, EquivOutcome::Equivalent));
}

#[test]
fn a_stuck_execution_records_every_blocked_thread() {
    let r = run(
        &ptx!(parse "execution_error/mbarrier_wait_never_satisfied_deadlocks"),
        PtxAnalysisConfig::new((2, 1, 1)),
    );
    let Terminal::Stuck { blocked } = r.graph.terminal() else {
        panic!("expected a stuck terminal: {:?}", r.graph.terminal());
    };
    assert_eq!(blocked.len(), 2);
    for b in blocked {
        let BlockedOn::Wait { object, state } = &b.on else {
            panic!("blocked on {:?}", b.on);
        };
        let wait = *r.graph.program_order(b.thread).last().unwrap();
        assert_eq!(
            r.graph.event(wait).kind,
            EventKind::WaitStart { object: *object }
        );
        assert_eq!(r.graph.property(wait, &PARITY), Some(Value::Int(0)));

        assert_eq!(state.get(PARITY), Some(Value::Int(0)));
        assert_eq!(state.get(COMPLETED_PHASES), Some(Value::Int(0)));
        assert_eq!(state.get(ARRIVED), Some(Value::Int(1)));
        assert_eq!(state.get(EXPECTED_ARRIVALS), Some(Value::Int(2)));
        assert_eq!(state.get(PENDING_TX), Some(Value::Int(0)));
    }
    assert!(
        r.graph
            .dump()
            .contains("parity=0 completed_phases=0 arrived=1 expected_arrivals=2 pending_tx=0")
    );
    assert!(matches!(
        r.symbolic_outputs(),
        Err(OutputsUnavailable::Stuck { .. })
    ));
}

#[test]
fn an_aborted_execution_keeps_its_partial_graph() {
    let r = run(
        &ptx!(parse "execution_error/out_of_bounds_shared_access"),
        PtxAnalysisConfig::new((1, 1, 1)),
    );
    let Terminal::Aborted { thread, reason, .. } = r.graph.terminal() else {
        panic!("expected an aborted terminal");
    };
    assert_eq!(*thread, Some(ThreadIdx(0)));
    assert!(reason.contains("out-of-bounds"), "{reason}");
    assert!(matches!(
        r.symbolic_outputs(),
        Err(OutputsUnavailable::Aborted(_))
    ));
}

fn assert_effect_proxy(graph: &EventGraph, op: AsyncOpId, expected: &'static str) {
    assert!(!PROXY.is_intrinsic());
    assert_eq!(graph.property(graph.async_op(op).issue, &PROXY), None);

    let effects: Vec<_> = graph
        .events()
        .iter()
        .filter(|(_, event)| {
            event.ctx == ExecContext::Async(op) && matches!(event.kind, EventKind::Access(_))
        })
        .collect();
    assert!(!effects.is_empty());
    for (id, _) in effects {
        assert_eq!(graph.property(id, &PROXY), Some(Value::text(expected)));
    }
}

#[test]
fn a_bulk_copy_is_an_async_op_tracked_by_its_mbarrier_phase() {
    let r = run(
        &ptx!(parse "success/cp_async_bulk_every_reader_waiting_is_accepted"),
        bulk_copy_config(),
    );
    let g = &r.graph;
    let (op_id, op) = g
        .async_ops()
        .iter()
        .find(|(_, a)| a.kind == "cp.async.bulk")
        .expect("one bulk copy");
    assert_effect_proxy(g, op_id, "async");
    assert_eq!(
        g.property(op.issue, &Key::ASYNC),
        Some(Value::text("cp.async.bulk"))
    );
    assert!(g.dump().contains(" bulk-copy issuer=t0 "));
    assert_eq!(op.issuer, ThreadIdx(0));
    assert_eq!(op.effects.len(), 8);
    let writes: Vec<_> = op
        .effects
        .iter()
        .map(|&a| g.access(a))
        .filter(|a| a.mode == AccessMode::Write)
        .collect();
    assert_eq!(writes.len(), 4);
    assert!(writes.iter().all(|a| a.space == Space::Shared));
    assert!(
        !g.program_order(ThreadIdx(0))
            .iter()
            .any(|&e| { g.event(e).ctx == ExecContext::Async(op_id) })
    );
    let &[phase_id] = op.tracking.as_slice() else {
        panic!("tracked by one phase: {:?}", op.tracking);
    };
    let phase = g.generation(phase_id);
    assert_eq!(phase.kind, GenerationKind::Phase);
    let barrier = g.object(phase.object);
    assert_eq!(barrier.kind, MBARRIER);
    assert_eq!(barrier.counter, GenerationCounter::Reusable);
    let init = barrier.init.unwrap();
    assert_eq!(g.property(init, &EXPECTED_ARRIVALS), Some(Value::Int(1)));
    assert_eq!(g.property(init, &MBARRIER_ADDR), Some(Value::Int(16)));
    assert_eq!(phase.annotations.get(PENDING_TX), Some(Value::Int(0)));

    let parities: Vec<_> = g
        .generations()
        .values()
        .filter(|generation| generation.object == phase.object)
        .map(|generation| generation.annotations.get(PARITY))
        .collect();
    assert_eq!(parities, [1, 0, 1].map(|p| Some(Value::Int(p))));
    let completion = op.completion.expect("the bulk copy completed");
    assert!(phase.contributions.iter().any(|c| {
        c.event == completion && c.kind == ContributionKind::AsyncCompletion { op: op_id }
    }));
    let deltas: Vec<_> = g
        .counter_updates()
        .filter(|u| u.generation == phase_id && u.event == completion)
        .map(|u| u.delta)
        .collect();
    assert_eq!(deltas, [Delta::bytes(-16)]);
    assert_eq!(phase.releases.len(), 64);
}

#[test]
fn an_arrival_and_explicit_completion_label_the_same_phase() {
    let r = run(
        &ptx!(parse "success/mbarrier_expect_tx_blocks_until_complete_tx"),
        in_out_config(1, 1),
    );
    let g = &r.graph;
    let updates: Vec<_> = g.counter_updates().collect();
    let [arrival, completion] = updates[..] else {
        panic!("expected two counter updates, got {updates:?}");
    };

    assert_eq!(arrival.generation, completion.generation);
    assert_eq!(
        arrival.delta,
        Delta {
            arrivals: -1,
            bytes: 16
        }
    );
    assert_eq!(completion.delta, Delta::bytes(-16));
    let phase = g.generation(arrival.generation);
    assert!(
        phase
            .contributions
            .iter()
            .any(|c| { c.event == completion.event && c.kind == ContributionKind::CounterUpdate })
    );

    let dump = g.dump();
    assert!(dump.contains(" phase complete="));
    assert!(dump.contains("write mbarrier shared by t0 "));
    for update in updates {
        assert!(dump.contains(&format!(
            "update g{} e{} arrivals={} bytes={}\n",
            update.generation.0, update.event.0, update.delta.arrivals, update.delta.bytes
        )));
    }
}

fn assert_async_arrival(graph: &EventGraph, instruction: &'static str) {
    let mut arrivals = graph
        .generations()
        .values()
        .flat_map(|g| &g.contributions)
        .filter(|c| graph.property(c.event, &MBARRIER_ARRIVAL).is_some());
    let arrival = arrivals.next().expect(instruction);
    assert!(arrivals.next().is_none());

    assert_eq!(
        arrival.kind,
        ContributionKind::Arrival {
            count: 1,
            ordering: ArrivalOrdering::Relaxed,
        }
    );
    assert_eq!(
        graph.property(arrival.event, &Key::INSTRUCTION),
        Some(Value::text(instruction))
    );
    assert_eq!(
        graph.property(arrival.event, &MBARRIER_ARRIVAL),
        Some(Value::text("async-tracked"))
    );
}

#[test]
fn cp_async_arrival_is_relaxed_and_marked_by_ptx() {
    let r = run(
        &ptx!(parse "success/copy_refill_ordered_through_an_async_tracked_release"),
        in_out_config(64, 64),
    );
    assert_async_arrival(&r.graph, "CpAsyncMbarrierArrive");
    assert!(
        r.graph
            .dump()
            .contains(r#" mbarrier_arrival="async-tracked""#)
    );
}

fn assert_group_commit(
    graph: &EventGraph,
    issuer: ThreadIdx,
    instruction: &'static str,
    description: &str,
) {
    let &commit = graph
        .program_order(issuer)
        .iter()
        .find(|&&id| graph.event(id).kind == EventKind::Custom("commit"))
        .expect(instruction);

    assert_eq!(
        graph.property(commit, &Key::KIND),
        Some(Value::text("commit"))
    );
    assert_eq!(
        graph.property(commit, &Key::INSTRUCTION),
        Some(Value::text(instruction))
    );
    assert!(graph.dump().contains(description));
}

#[test]
fn a_tma_store_read_wait_leaves_its_global_writes_pending() {
    let result = run(
        &ptx!(parse "success/tma_im2col_walk_wraps_into_the_next_image"),
        im2col_config([4, 4, 4, 2], [1; 4], [-1, -1], [-1, -1], 16),
    );
    let graph = &result.graph;
    let op = |kind| {
        graph
            .async_ops()
            .values()
            .find(|op| op.kind == kind)
            .unwrap()
    };
    let reads = op("cp.async.bulk.tensor (store, shared reads)");
    let writes = op("cp.async.bulk.tensor (store, global writes)");

    assert_group_commit(
        graph,
        reads.issuer,
        "CpAsyncBulkCommitGroup",
        "commit-group bulk",
    );
    assert_eq!(reads.pc, writes.pc);
    assert_ne!(reads.issue, writes.issue);
    assert!(reads.completion.is_some());
    assert_eq!(writes.completion, None);
    let wait = graph.generation(reads.tracking[0]);
    assert_eq!(
        wait.annotations.get(BULK_WAIT_SCOPE),
        Some(Value::text("reads"))
    );
    assert!(graph.dump().contains(r#" bulk_wait_scope="reads""#));
}

#[test]
fn a_full_bulk_wait_tracks_both_parts_of_the_store() {
    let source = ptx!("success/tma_im2col_walk_wraps_into_the_next_image")
        .replace("wait_group.read", "wait_group");
    let result = run(
        &parse(&source),
        im2col_config([4, 4, 4, 2], [1; 4], [-1, -1], [-1, -1], 16),
    );
    let graph = &result.graph;
    let (id, wait) = graph
        .generations()
        .iter()
        .find(|(_, g)| matches!(g.kind, GenerationKind::AsyncGroupWait { keep_pending: 0 }))
        .unwrap();
    assert_eq!(graph.object(wait.object).counter, GenerationCounter::None);
    assert_eq!(
        wait.annotations.get(BULK_WAIT_SCOPE),
        Some(Value::text("complete"))
    );
    assert!(matches!(
        graph.object(wait.object).kind,
        SyncObjectKind::AsyncGroupWait {
            family: "cp.async.bulk",
            ..
        }
    ));

    let stores: Vec<_> = graph
        .async_ops()
        .values()
        .filter(|op| op.kind.starts_with("cp.async.bulk.tensor (store,"))
        .collect();
    assert_eq!(stores.len(), 2);
    for op in stores {
        assert!(op.completion.is_some());
        assert_eq!(op.tracking, [id]);
    }
}

#[test]
fn a_non_tensor_bulk_store_read_wait_leaves_only_global_writes_pending() {
    let source = ptx!("success/cp_async_bulk_store")
        .replace("wait_group 0", "wait_group.read 0")
        .replace("ld.global.f32 %f9, [%rd2];", "");
    let result = run(&parse(&source), in_out_config(1, 8));
    let graph = &result.graph;
    assert_eq!(graph.async_ops().len(), 4);

    for op in graph.async_ops().values() {
        match op.kind {
            "cp.async.bulk (store, shared reads)" => {
                assert!(op.completion.is_some());
                let wait = graph.generation(op.tracking[0]);
                assert_eq!(
                    wait.annotations.get(BULK_WAIT_SCOPE),
                    Some(Value::text("reads"))
                );
            }
            "cp.async.bulk (store, global writes)" => {
                assert_eq!(op.completion, None);
                assert!(op.tracking.is_empty());
            }
            other => panic!("unexpected operation {other}"),
        }
    }
}

fn operand_roles(graph: &EventGraph) -> HashSet<(Option<&'static str>, AccessMode, Value)> {
    assert_eq!(graph.terminal(), &Terminal::Completed);
    assert!(!OPERAND_ROLE.is_intrinsic());
    let mut roles = HashSet::new();

    for (id, event) in graph.events().iter() {
        let role = graph.property(id, &OPERAND_ROLE);
        if let EventKind::Access(_) = event.kind {
            let access = side(graph, id);
            roles.insert((access.op, access.mode, role.expect("PTX operand role")));
        } else {
            assert_eq!(role, None);
        }
    }
    roles
}

#[test]
fn cp_async_labels_only_the_memory_effects_with_operand_roles() {
    let result = run(
        &ptx!(parse "success/cp_async_post_wait_cross_thread_read_with_sync_succeeds"),
        in_out_config(2, 1),
    );
    let copy = Some("cp.async");
    assert_eq!(
        operand_roles(&result.graph),
        HashSet::from([
            (copy, AccessMode::Read, Value::text("source")),
            (copy, AccessMode::Write, Value::text("destination")),
            (None, AccessMode::Read, Value::text("plain")),
            (None, AccessMode::Write, Value::text("plain")),
        ])
    );
}

#[test]
fn block_scaled_mma_distinguishes_inputs_scales_and_accumulator() {
    let mut config = out_only_config(4, 4);
    config.block_dim = (128, 1, 1);
    let result = run(
        &ptx!(parse "success/tcgen05_mma_kind_mxf8f6f4_block_scale_numeric_correctness"),
        config,
    );

    let mma = Some("tcgen05.mma");
    assert_eq!(
        operand_roles(&result.graph),
        HashSet::from([
            (mma, AccessMode::Read, Value::text("mma_a")),
            (mma, AccessMode::Read, Value::text("mma_b")),
            (mma, AccessMode::Read, Value::text("mma_scale_a")),
            (mma, AccessMode::Read, Value::text("mma_scale_b")),
            (mma, AccessMode::Write, Value::text("accumulator")),
            (
                Some("tcgen05.ld"),
                AccessMode::Read,
                Value::text("tmem_data")
            ),
            (
                Some("tcgen05.st"),
                AccessMode::Write,
                Value::text("tmem_data")
            ),
            (None, AccessMode::Read, Value::text("plain")),
            (None, AccessMode::Write, Value::text("plain")),
        ])
    );
}

#[test]
fn cp_async_completes_into_its_issuers_wait_group() {
    let r = run(
        &ptx!(parse "success/cp_async_post_wait_cross_thread_read_with_sync_succeeds"),
        in_out_config(2, 1),
    );
    let g = &r.graph;
    let (op_id, op) = g.async_ops().iter().next().expect("one cp.async");
    assert_eq!(op.kind, "cp.async");
    assert_effect_proxy(g, op_id, "generic");
    assert_group_commit(g, op.issuer, "CpAsyncCommitGroup", "commit-group cp.async");
    let [wait] = op.tracking.as_slice() else {
        panic!("tracked by one wait: {:?}", op.tracking);
    };
    let wait = g.generation(*wait);
    assert_eq!(wait.annotations.get(BULK_WAIT_SCOPE), None);
    assert!(matches!(
        g.object(wait.object).kind,
        SyncObjectKind::AsyncGroupWait {
            family: "cp.async",
            ..
        }
    ));
    assert!(matches!(
        wait.kind,
        GenerationKind::AsyncGroupWait { keep_pending: 0 }
    ));
    let releases: Vec<_> = wait.releases.iter().map(|&e| g.thread_of(e)).collect();
    assert_eq!(releases, vec![Some(op.issuer)]);
}

#[test]
fn tensor_map_fences_identify_the_map_acquired_by_the_reader() {
    let result = run(
        &ptx!(parse "success/tensormap_replace_after_tma_completes_is_accepted"),
        tma_config(32),
    );
    let graph = &result.graph;
    let release = fence(graph, "tensormap.release");
    let acquire = fence(graph, "tensormap.acquire");
    let (read, _) = graph
        .events()
        .iter()
        .find(|&(id, _)| graph.property(id, &PROXY) == Some(Value::text("tensormap")))
        .expect("tensor map read");
    let Some((Space::Global, Footprint::Bytes { addr, width: 128 })) = graph.footprint(read) else {
        panic!("expected a tensor map read");
    };
    assert_eq!(
        graph.property(read, &OPERAND_ROLE),
        Some(Value::text("tensor_map"))
    );

    assert_eq!(graph.footprint(release), None);
    assert_eq!(graph.footprint(acquire), None);
    assert_eq!(graph.property(release, &Key::ADDRESS), None);
    assert_eq!(graph.property(acquire, &Key::ADDRESS), None);

    let check = graph
        .checks()
        .values()
        .find(|c| c.name == "tensor-map fence")
        .unwrap();
    let regions: Vec<_> = check
        .regions()
        .map(|(_, event, region)| (event, region))
        .collect();
    assert_eq!(
        regions,
        [(acquire, Region::bytes(Space::Global, addr, 128))]
    );

    let dump = graph.dump();
    assert!(
        dump.lines()
            .any(|line| line.contains("read ordinary global by t")
                && line.ends_with(r#" proxy="tensormap" operand_role="tensor_map""#))
    );
    assert!(dump.contains("fence proxy.tensormap release fence=\"tensormap.release\"\n"));
    assert!(dump.contains(&format!(
        "fence proxy.tensormap acquire {addr:#x} fence=\"tensormap.acquire\"\n"
    )));
}

fn fence(graph: &EventGraph, name: &'static str) -> EventId {
    let id = graph
        .events()
        .iter()
        .find(|&(id, _)| graph.property(id, &FENCE) == Some(Value::text(name)))
        .expect(name)
        .0;
    assert_eq!(graph.event(id).kind, EventKind::Custom("fence"));
    assert_eq!(graph.property(id, &Key::KIND), Some(Value::text("fence")));
    id
}

#[test]
fn proxy_and_tcgen05_fences_retain_their_scope_and_direction() {
    let result = run(
        &ptx!(parse "success/tcgen05_mma_bar_sync_after_completion_orders_the_read"),
        PtxAnalysisConfig::new((64, 1, 1)),
    );
    let graph = &result.graph;
    let proxy = fence(graph, "proxy.async");
    let after = fence(graph, "tcgen05.after_thread_sync");

    assert_eq!(
        graph.property(proxy, &FENCE_SPACE),
        Some(Value::text("shared"))
    );
    assert_eq!(graph.property(after, &FENCE_SPACE), None);
    let dump = graph.dump();
    assert!(dump.contains(r#"fence proxy.async shared fence="proxy.async" fence_space="shared""#));
    assert!(dump.contains(r#"fence tcgen05::after_thread_sync fence="tcgen05.after_thread_sync""#));
    assert!(dump.contains(r#"proxy="async" operand_role="accumulator" tcgen05_accumulator="#));
}

#[test]
fn tcgen05_allocation_events_preserve_their_columns_and_issuer() {
    let result = run(
        &ptx!(parse "success/tcgen05_relinquish_ordered_by_bar_sync_is_accepted"),
        PtxAnalysisConfig::new((64, 1, 1)),
    );
    let graph = &result.graph;
    let lifetime = graph
        .checks()
        .values()
        .find(|c| c.name == "TMEM lifetime")
        .unwrap();
    let Scope::Resource(allocation) = lifetime.scope else {
        panic!("expected a resource lifetime");
    };
    assert_eq!(
        graph.event(allocation).kind,
        EventKind::Custom("tmem_alloc")
    );
    let dump = graph.dump();

    for (name, issuer, description) in [
        ("tmem_alloc", 0, "tmem-alloc tmem_col=0 tmem_cols=32"),
        ("tmem_dealloc", 0, "tmem-dealloc tmem_col=0 tmem_cols=32"),
        ("tmem_relinquish", 32, "tmem-relinquish"),
    ] {
        let mut events = graph
            .events()
            .iter()
            .filter(|(_, event)| event.kind == EventKind::Custom(name));
        let (id, event) = events.next().expect(name);
        assert!(events.next().is_none(), "{name}");

        assert_eq!(event.ctx, ExecContext::Thread(ThreadIdx(issuer)));
        assert_eq!(graph.footprint(id), None);
        if name != "tmem_relinquish" {
            assert_eq!(graph.property(id, &TMEM_COL), Some(Value::Int(0)));
            assert_eq!(graph.property(id, &TMEM_COLS), Some(Value::Int(32)));
        }
        let pc = event.pc.unwrap().0;
        assert!(dump.contains(&format!("e{} t{issuer} pc{pc} {description}\n", id.0)));
    }
}

#[test]
fn tcgen05_mma_is_tracked_by_its_commit_phase() {
    let r = run(
        &ptx!(parse "success/tcgen05_mma_bar_sync_after_completion_orders_the_read"),
        PtxAnalysisConfig::new((64, 1, 1)),
    );
    let g = &r.graph;
    let (mma_id, mma) = g
        .async_ops()
        .iter()
        .find(|(_, a)| a.kind == "tcgen05.mma")
        .expect("one MMA");
    assert_effect_proxy(g, mma_id, "async");
    let d_write = mma
        .effects
        .iter()
        .map(|&a| g.access(a))
        .find(|a| a.space == Space::Grid(&TENSOR_MEMORY) && a.mode == AccessMode::Write)
        .expect("D is written");
    assert_eq!(
        d_write.footprint,
        Footprint::Rectangle(Rectangle {
            row: Row(0),
            rows: 128,
            col: Column(0),
            cols: 8,
        })
    );
    assert!(g.dump().contains("tensor by t0 lanes[0,+128) cols[0,+8)"));

    let [phase] = mma.tracking.as_slice() else {
        panic!("tracked by one commit: {:?}", mma.tracking);
    };
    let phase = g.generation(*phase);
    assert_eq!(phase.kind, GenerationKind::Phase);
    assert_eq!(g.object(phase.object).kind, MBARRIER);
    assert_async_arrival(g, "Tcgen05Commit");

    let ld = g
        .async_ops()
        .values()
        .find(|a| a.kind == "tcgen05.ld")
        .expect("one tcgen05.ld");
    let [wait] = ld.tracking.as_slice() else {
        panic!("tracked by one wait: {:?}", ld.tracking);
    };
    assert!(matches!(
        g.generation(*wait).kind,
        GenerationKind::Collective {
            side: CollectiveSide::Exit,
            ..
        }
    ));
}

#[test]
fn exited_lanes_count_as_arrived_at_warp_collectives() {
    let r = run(
        &ptx!(parse "success/tail_exit_warp_shfl_reduction"),
        in_out_config(32, 16),
    );
    let g = &r.graph;
    let entries: Vec<_> = g
        .generations()
        .values()
        .filter(|generation| {
            matches!(
                generation.kind,
                GenerationKind::Collective {
                    side: CollectiveSide::Entry,
                    ..
                }
            )
        })
        .collect();
    assert_eq!(entries.len(), 4);
    for entry in entries {
        assert_eq!(g.object(entry.object).counter, GenerationCounter::None);
        assert_eq!(entry.annotations.get(WARP), Some(Value::Int(0)));
        assert_eq!(
            entry.annotations.get(WARP_MASK),
            Some(Value::Int(u32::MAX.into()))
        );
        let exited = entry
            .contributions
            .iter()
            .filter(|c| c.kind == ContributionKind::Exited)
            .count();
        assert_eq!(exited, 16);
        assert_eq!(entry.releases.len(), 16);
    }
}

#[test]
fn an_exited_thread_counts_as_arrived_at_a_full_cta_barrier() {
    let r = run(
        &ptx!(parse "success/exited_thread_releases_barrier"),
        PtxAnalysisConfig::new((2, 2, 2)),
    );
    assert_eq!(r.graph.threads(), 8);

    let barrier = r
        .graph
        .generations()
        .values()
        .find(|generation| matches!(generation.kind, GenerationKind::Barrier { .. }))
        .expect("one barrier generation");
    let kinds: Vec<ContributionKind> = barrier.contributions.iter().map(|c| c.kind).collect();
    assert!(kinds.contains(&ContributionKind::Exited));
    assert!(kinds.contains(&ContributionKind::Blocking));
}

#[test]
fn racy_accesses_are_recorded_without_a_verdict() {
    let r = run(
        &ptx!(parse "check_failure/shared_write_write_race"),
        PtxAnalysisConfig::new((2, 1, 1)),
    );
    let g = &r.graph;
    assert_eq!(g.terminal(), &Terminal::Completed);
    let writers: Vec<_> = g
        .accesses()
        .values()
        .filter(|a| a.space == Space::Shared && a.mode == AccessMode::Write)
        .map(|a| (a.attributed, a.footprint))
        .collect();
    assert_eq!(writers.len(), 2);
    assert_ne!(writers[0].0, writers[1].0);
    assert!(writers[0].1.overlaps(&writers[1].1));
}
