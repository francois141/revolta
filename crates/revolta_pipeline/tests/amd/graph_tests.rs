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
use revolta_graph::{
    ConflictKind, EventKind, Footprint, GenerationCounter, GraphConclusion, Key, Space,
    SyncObjectKind, Value,
};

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

pub(super) fn run_global_memory(
    kernel: &str,
    workitems: u32,
    element: Element,
    input_len: u64,
    output_len: u64,
) -> AmdChecked {
    let arrays = [
        ArrayDef {
            name: "a".into(),
            base: 0x10000,
            len: input_len,
            kind: Input,
            element,
        },
        ArrayDef {
            name: "out".into(),
            base: 0x20000,
            len: output_len,
            kind: Output(F32),
            element,
        },
    ];
    let kernarg: Vec<u8> = arrays
        .iter()
        .flat_map(|array| array.base.to_le_bytes())
        .collect();
    check_amd(
        "check_failure/global_memory.s",
        amd_fixture!("check_failure/global_memory"),
        kernel,
        workitems,
        &kernarg,
        &arrays,
    )
}

#[test]
fn global_memory_cross_wave_stores_race_for_global_buffer_and_half_words() {
    for (kernel, element, input_len) in [
        ("same_log", Element::Word, 128),
        ("buffer_ww_race", Element::Word, 128),
        ("short_ww_race", Element::Bf16, 128),
        ("buffer_short_ww_race", Element::Bf16, 128),
    ] {
        let run = run_global_memory(kernel, 128, element, input_len, 64);
        assert_eq!(
            run.analysis.terminal,
            revolta_amd_analysis::Terminal::Completed,
            "{kernel}"
        );
        let conflicts = run.report.conflicts.violations();
        assert!(
            conflicts.iter().any(|race| {
                race.kind == ConflictKind::WriteWrite
                    && race.location.space() == Space::Global
                    && common::side(&run.analysis.graph, race.earlier).thread == 0
                    && common::side(&run.analysis.graph, race.later).thread == 1
            }),
            "{kernel}: {conflicts:?}"
        );
        assert_eq!(
            run.report.conclusion(),
            GraphConclusion::Rejected,
            "{kernel}"
        );
    }
}

#[test]
fn global_memory_disjoint_words_and_adjacent_halves_verify() {
    for (kernel, element) in [
        ("disjoint", Element::Word),
        ("disjoint_halves", Element::Bf16),
    ] {
        let run = run_global_memory(kernel, 128, element, 128, 128);
        assert_eq!(
            run.report.conclusion(),
            GraphConclusion::Verified,
            "{kernel}"
        );
        let accesses: Vec<_> = run
            .analysis
            .graph
            .accesses()
            .values()
            .filter(|access| access.space == Space::Global)
            .collect();
        assert_eq!(
            accesses.iter().filter(|access| access.mode == Read).count(),
            128
        );
        assert_eq!(
            accesses
                .iter()
                .filter(|access| access.mode == Write)
                .count(),
            128
        );
        let expected_width = match element {
            Element::Word => 4,
            Element::Bf16 => 2,
        };
        assert!(accesses.iter().all(|access| matches!(access.footprint, Footprint::Bytes { width, .. } if width == expected_width)));
        assert_eq!(run.verified_outputs().outputs[0].1.len(), 128);
    }
}

#[test]
fn global_memory_barrier_needs_the_wait_that_completes_its_accesses() {
    for kernel in [
        "barrier_without_vm_wait",
        "scalar_without_vm_wait",
        "lds_source_without_vm_wait",
    ] {
        let run = run_global_memory(kernel, 128, Element::Word, 128, 128);
        assert_eq!(
            run.analysis.terminal,
            revolta_amd_analysis::Terminal::Completed,
            "{kernel}"
        );
        assert!(
            run.report.conflicts.violations().iter().any(|race| {
                race.kind == ConflictKind::WriteRead && race.location.space() == Space::Global
            }),
            "{kernel}: {:?}",
            run.report.conflicts
        );
        assert_eq!(
            run.report.conclusion(),
            GraphConclusion::Rejected,
            "{kernel}"
        );
    }
    for kernel in [
        "wait_and_barrier",
        "scalar_wait_and_barrier",
        "lds_source_wait_and_barrier",
    ] {
        let run = run_global_memory(kernel, 128, Element::Word, 128, 128);
        assert_eq!(
            run.report.conclusion(),
            GraphConclusion::Verified,
            "{kernel}: {:?}",
            run.report.conflicts
        );
    }
}

#[test]
fn global_memory_sources_include_scalar_and_buffer_to_lds_reads() {
    for (kernel, kind, expected) in [
        ("scalar_wait_and_barrier", "scalar memory", 2),
        ("lds_source_wait_and_barrier", "buffer_load (to LDS)", 128),
    ] {
        let run = run_global_memory(kernel, 128, Element::Word, 128, 128);
        let graph = &run.analysis.graph;
        let reads = graph
            .events()
            .iter()
            .filter(|(event, item)| {
                let EventKind::Access(access) = item.kind else {
                    return false;
                };
                let access = graph.access(access);
                access.space == Space::Global
                    && access.mode == Read
                    && common::side(graph, *event).op == Some(kind)
            })
            .count();
        assert_eq!(reads, expected, "{kernel}");
    }
}

#[test]
fn global_memory_outside_buffer_and_inactive_lanes_have_no_effect() {
    let outside = run_global_memory("outside_buffer", 64, Element::Word, 64, 64);
    assert_eq!(outside.report.conclusion(), GraphConclusion::Verified);
    assert!(
        outside
            .analysis
            .graph
            .accesses()
            .values()
            .all(|access| access.space != Space::Global)
    );
    let inactive = run_global_memory("inactive_lanes", 64, Element::Word, 64, 1);
    assert_eq!(inactive.report.conclusion(), GraphConclusion::Verified);
    assert_eq!(
        inactive
            .analysis
            .graph
            .accesses()
            .values()
            .filter(|access| access.space == Space::Global)
            .count(),
        2
    );
    assert_eq!(inactive.verified_outputs().outputs[0].1.len(), 1);
}

#[test]
fn global_memory_same_wave_vmem_returns_in_issue_order() {
    for kernel in ["same_wave_reuse", "same_wave_buffer_lds"] {
        let run = run_global_memory(kernel, 64, Element::Word, 64, 64);
        assert_eq!(
            run.report.conclusion(),
            GraphConclusion::Verified,
            "{kernel}: {:?}",
            run.report.conflicts
        );
        assert_eq!(run.verified_outputs().outputs[0].1.len(), 64);
    }
    let scalar = run_global_memory("scalar_without_vm_wait", 64, Element::Word, 64, 64);
    assert_eq!(scalar.report.conclusion(), GraphConclusion::Rejected);
    assert!(
        scalar
            .report
            .conflicts
            .violations()
            .iter()
            .any(|race| race.kind == ConflictKind::WriteRead
                && race.location.space() == Space::Global)
    );
}

#[test]
fn global_memory_duplicate_stores_compare_the_selected_half_only() {
    let run = run_global_memory("same_high_half", 64, Element::Bf16, 128, 2);
    assert_eq!(
        run.report.conclusion(),
        GraphConclusion::Verified,
        "{:?}",
        run.analysis.terminal
    );
    assert_eq!(run.verified_outputs().outputs[0].1.len(), 1);
}

#[test]
fn global_memory_duplicate_stores_prove_separately_built_and_deep_expressions() {
    for kernel in ["same_log", "deep_commuted"] {
        let run = run_global_memory(kernel, 64, Element::Word, 64, 1);
        assert_eq!(
            run.analysis.terminal,
            revolta_amd_analysis::Terminal::Completed
        );
        assert_eq!(
            run.report.conclusion(),
            GraphConclusion::Verified,
            "{kernel}: {:?}",
            run.analysis.terminal
        );
        assert_eq!(run.verified_outputs().outputs[0].1.len(), 1);
    }
}

#[test]
fn global_memory_duplicate_pairs_and_selected_halves_prove_their_actual_components() {
    use revolta_expr::symbolic_full::{ExprArena, Type, Width};

    let run = run_global_memory("same_pair_and_selected_halves", 64, Element::Bf16, 128, 4);
    assert_eq!(
        run.report.conclusion(),
        GraphConclusion::Verified,
        "{:?}",
        run.analysis.terminal
    );
    let graph = &run.analysis.graph;
    for (addr, width) in [(0x20000, 4), (0x20004, 2), (0x20006, 2)] {
        assert!(graph.accesses().values().any(|access| {
            access.space == Space::Global
                && access.mode == Write
                && access.footprint == Footprint::Bytes { addr, width }
        }));
    }
    let mut arena = ExprArena::new();
    let input = arena.intern_string("a");
    let low = arena.input_element(input, 0);
    let high = arena.input_element(input, 1);
    let low = arena.log2(Type::Float(Width(32)), low);
    let high = arena.log2(Type::Float(Width(32)), high);
    let expected = revolta_expr::FullOutputs {
        arena,
        outputs: vec![("out".into(), vec![(0, low), (1, high), (2, high), (3, low)])],
    }
    .lower()
    .unwrap();
    let actual = run.verified_outputs();
    assert_eq!(actual.outputs[0].1.len(), 4);
    for index in 0..4 {
        assert!(
            revolta_equivalence::equiv::check_equivalent(
                &actual.arena,
                actual.element("out", index).unwrap(),
                &expected.arena,
                expected.element("out", index).unwrap(),
            )
            .unwrap(),
            "output {index}"
        );
    }
}
