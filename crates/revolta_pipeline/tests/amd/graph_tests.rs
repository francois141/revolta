//! AMD kernels' event graphs through the graph branch. Each wave is a graph thread; each DS
//! instruction is an async operation that branches off its wave at issue and joins it at the
//! `s_waitcnt lgkmcnt` that completes it; each `s_barrier` gathers the waves into a generation
//! and scatters them from it. Race-free kernels must conclude `Verified`, and racy ones must fail
//! the memory-conflict check with the expected pair of waves.

use crate::common;

use revolta_amd_analysis::ArrayKind::{Input, Output};
use revolta_amd_analysis::OutputType::{F32, U32};
use revolta_amd_analysis::{ArrayDef, ArrayKind, Element};
use revolta_graph::AccessMode::{Read, Write};
use revolta_graph::ConflictKind;
use revolta_graph::GraphConclusion;
use revolta_graph::{EventKind, GenerationCounter, Key, Space, SyncObjectKind, Value};

use common::Side;
use common::amd::{AmdChecked, amd_fixture, check_amd};

/// Two waves over 128-word `input` and `output` arrays, the kernel's two pointer arguments.
fn run_lds_sync(kernel: &str) -> AmdChecked {
    let arrays = [("input", 0x10000, Input), ("output", 0x20000, Output(F32))].map(
        |(name, base, kind): (&str, u64, ArrayKind)| ArrayDef {
            name: name.into(),
            base,
            len: 128,
            kind,
            element: Element::Word,
        },
    );
    let kernarg: Vec<u8> = arrays.iter().flat_map(|a| a.base.to_le_bytes()).collect();
    check_amd(
        "success/lds_sync.s",
        amd_fixture!("success/lds_sync"),
        kernel,
        128,
        &kernarg,
        &arrays,
    )
}

/// A wave's DS access.
fn ds(wave: u32, mode: revolta_graph::AccessMode) -> Side {
    Side::effect(wave, mode, "ds")
}

#[test]
fn the_workgroup_barrier_reuses_a_counter_and_wave_waits_do_not() {
    let run = run_lds_sync("two_rounds");
    let graph = &run.analysis.graph;
    let barrier = graph
        .objects()
        .values()
        .find(|object| matches!(object.kind, SyncObjectKind::NamedBarrier { .. }))
        .expect("a workgroup barrier");
    assert_eq!(barrier.counter, GenerationCounter::Reusable);

    let waits: Vec<_> = graph
        .objects()
        .values()
        .filter(|object| matches!(object.kind, SyncObjectKind::AsyncGroupWait { .. }))
        .collect();
    assert!(!waits.is_empty());
    assert!(
        waits
            .iter()
            .all(|object| object.counter == GenerationCounter::None)
    );
}

#[test]
fn the_dump_identifies_lds_accesses_by_wave() {
    let run = run_lds_sync("exchange");
    assert_eq!(run.report.conclusion(), GraphConclusion::Verified);
    assert_eq!(run.analysis.graph.threads(), 2);

    let dump = run.analysis.graph.dump();
    assert!(dump.contains("threads are waves of 64\n"));
    assert!(dump.contains("write ordinary shared by t0 "));
    assert!(dump.contains("read ordinary shared by t1 "));
    assert!(dump.contains(r#"wait-groups t0 family="s_waitcnt""#));
    assert!(!dump.contains("bulk_wait_scope="));
    assert!(!dump.contains("pending_tx="));
    assert!(!dump.contains(" proxy="));
    assert!(!dump.contains(" operand_role="));
}

// Test that LDS exchanges verify when waits complete the accesses before each barrier.
#[test]
fn lds_accesses_ordered_by_waits_and_barriers_are_verified() {
    for kernel in ["exchange", "two_rounds"] {
        let run = run_lds_sync(kernel);
        assert_eq!(
            run.report.conclusion(),
            GraphConclusion::Verified,
            "{kernel}"
        );
        assert!(run.analysis.symbolic_outputs.is_some(), "{kernel}");
    }
}

// Test that a read of another wave's word races its write when no barrier orders them, when the
// barrier comes before the s_waitcnt that completes the write, and when a wave overwrites a word
// before the barrier that would keep the other wave's read ahead of it.
#[test]
fn lds_accesses_no_wait_and_barrier_order_race() {
    for (kernel, earlier, later) in [
        ("no_barrier", ds(0, Write), ds(1, Read)),
        ("barrier_without_wait", ds(1, Write), ds(0, Read)),
        ("overwrite_without_barrier", ds(0, Write), ds(1, Read)),
    ] {
        let run = run_lds_sync(kernel);
        let graph = &run.analysis.graph;
        let pairs = run.report.conflicts.violations();
        assert!(
            pairs.iter().any(|c| c.kind == ConflictKind::WriteRead
                && c.location.space() == Space::Shared
                && common::side(graph, c.earlier) == earlier
                && common::side(graph, c.later) == later),
            "{kernel}: expected an LDS write of {earlier:?} racing a read of {later:?}, got \
             {:?}",
            run.report.conflicts
        );
        assert!(
            pairs
                .iter()
                .all(|c| common::side(graph, c.earlier).thread
                    != common::side(graph, c.later).thread),
            "{kernel}: a wave's DS instructions run in issue order, got {pairs:?}"
        );
        assert_eq!(
            run.report.conclusion(),
            GraphConclusion::Rejected,
            "{kernel}"
        );
    }
}

// Test that a barrier alone leaves an LDS read racing another wave's overwrite, while a
// wait before that barrier orders the read and makes the same exchange verify.
#[test]
fn lds_reads_must_complete_before_the_reuse_barrier() {
    let waited = run_lds_sync("read_wait_before_reuse_barrier");
    assert_eq!(waited.report.conclusion(), GraphConclusion::Verified);

    let run = run_lds_sync("read_pending_across_reuse_barrier");
    assert!(run.analysis.symbolic_outputs.is_some());
    assert_eq!(run.report.conclusion(), GraphConclusion::Rejected);
    let graph = &run.analysis.graph;
    assert!(
        run.report.conflicts.violations().iter().any(|conflict| {
            conflict.kind == ConflictKind::ReadWrite
                && conflict.location.space() == Space::Shared
                && common::side(graph, conflict.earlier) == ds(0, Read)
                && common::side(graph, conflict.later) == ds(1, Write)
        }),
        "expected wave 0's pending LDS read to race wave 1's overwrite: {:?}",
        run.report.conflicts
    );
}

// Test that LDS atomics on one word do not race each other, while another wave's plain read of
// the word without a barrier does race them.
#[test]
fn lds_atomics_race_only_plain_accesses() {
    let out = |len| common::amd::array_of("out", 0x10000, len, Output(U32));
    common::amd::check_run("success/lds_atomics", &[out(64)]);

    let run = check_amd(
        "success/lds_atomics",
        amd_fixture!("success/lds_atomics"),
        "lds_atomics",
        128,
        &0x10000u64.to_le_bytes(),
        &[out(128)],
    );
    let pairs = run.report.conflicts.violations();
    assert_eq!(run.report.conclusion(), GraphConclusion::Rejected);
    assert!(!pairs.is_empty());

    let graph = &run.analysis.graph;
    for conflict in pairs {
        let sides = [conflict.earlier, conflict.later].map(|e| common::side(graph, e));
        assert_ne!(sides[0].thread, sides[1].thread);
        assert!(sides.contains(&ds(0, Read)) || sides.contains(&ds(1, Read)));
    }
}

// Test that a completed kernel with an LDS race cannot supply snapshot outputs. The helper
// must reject its graph before reading or blessing an expected-output file.
#[test]
#[should_panic(expected = "the graph check did not verify the kernel: Rejected")]
fn snapshots_reject_completed_kernels_with_lds_races() {
    let arrays = [
        common::amd::array_of("input", 0x10000, 128, Input),
        common::amd::array_of("output", 0x20000, 128, Output(F32)),
    ];
    let kernarg: Vec<u8> = arrays.iter().flat_map(|a| a.base.to_le_bytes()).collect();
    common::amd::check_run_kernel(
        "success/lds_sync",
        "read_pending_across_reuse_barrier",
        128,
        &kernarg,
        &arrays,
    );
}

// Test that only the active lanes' LDS accesses enter the graph. `exec_ops` writes a word from
// every lane, from each odd lane and from lane 5 alone, and reads one from every lane twice and
// from each odd lane. The graph must hold exactly those accesses and verify.
#[test]
fn only_active_lanes_access_lds() {
    let arrays = [
        ("input", 0x10000, 64, Input),
        ("out", 0x20000, 64 * 32, Output(U32)),
        ("floats", 0x30000, 64, Output(F32)),
    ]
    .map(
        |(name, base, len, kind): (&str, u64, u64, ArrayKind)| ArrayDef {
            name: name.into(),
            base,
            len,
            kind,
            element: Element::Word,
        },
    );
    let kernarg: Vec<u8> = arrays.iter().flat_map(|a| a.base.to_le_bytes()).collect();
    let source = amd_fixture!("success/exec_ops");
    let run = check_amd(
        "success/exec_ops.s",
        source,
        "exec_ops",
        64,
        &kernarg,
        &arrays,
    );
    assert_eq!(run.report.conclusion(), GraphConclusion::Verified);

    // Count the LDS words written and read across the wave's DS instructions.
    let graph = &run.analysis.graph;
    let (mut writes, mut reads) = (0, 0);
    for (event, ev) in graph.events().iter() {
        if let EventKind::Access(access) = ev.kind
            && graph.access(access).space == Space::Shared
        {
            assert_eq!(graph.property(event, &Key::ASYNC), Some(Value::text("ds")));
            match common::side(graph, event).mode {
                Write => writes += 1,
                Read => reads += 1,
            }
        }
    }
    assert_eq!((writes, reads), (64 + 32 + 1, 64 + 64 + 32));
}

#[test]
#[ignore = "issue #35: AMD global stores are missing from the event graph"]
fn two_waves_writing_the_same_global_outputs_race() {
    let arrays = [
        common::amd::array_of("a", 0x10000, 128, Input),
        common::amd::array_of("out", 0x20000, 64, Output(F32)),
    ];
    let kernarg: Vec<u8> = arrays.iter().flat_map(|a| a.base.to_le_bytes()).collect();

    let run = |workitems| {
        check_amd(
            "check_failure/ww_race.s",
            amd_fixture!("check_failure/ww_race"),
            "ww_race",
            workitems,
            &kernarg,
            &arrays,
        )
    };

    assert_eq!(run(64).report.conclusion(), GraphConclusion::Verified);

    let two_waves = run(128);
    let graph = &two_waves.analysis.graph;
    let conflicts = &two_waves.report.conflicts;
    assert_eq!(
        two_waves.report.conclusion(),
        GraphConclusion::Rejected,
        "{conflicts:?}"
    );
    assert!(
        conflicts.violations().iter().any(|race| {
            race.kind == ConflictKind::WriteWrite
                && race.location.space() == Space::Global
                && common::side(graph, race.earlier).thread
                    != common::side(graph, race.later).thread
        }),
        "expected a global write-write race between waves, got {conflicts:?}"
    );
}
