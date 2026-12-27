//! Kernels that break a custom check the PTX frontend registers (`eval/rules.rs`): the stage
//! must fail, naming the check and the pair of events that breaks it.

use crate::common;

use revolta_graph::{AccessMode, EventId, EventKind, Key, RuleViolation, Scope, Space, Value};
use revolta_ptx_analysis::PtxAnalysisConfig;
use revolta_ptx_analysis::annotations::TMEM_COLS;

use common::*;

/// The violations of `module`'s execution of the rule named `rule`; panics if none.
fn violations(
    module: &Ptx,
    config: PtxAnalysisConfig,
    rule: &str,
) -> (Checked, Vec<RuleViolation>) {
    let checked = check(module, None, config);
    let found: Vec<RuleViolation> = checked
        .report
        .rules
        .violations()
        .iter()
        .filter(|v| v.name == rule)
        .cloned()
        .collect();
    assert!(
        !found.is_empty(),
        "expected `{rule}` to fail, got: {:?}",
        checked.report.rules
    );
    (checked, found)
}

fn thread(checked: &Checked, e: EventId) -> u32 {
    checked
        .analysis
        .graph
        .acting_thread(e)
        .expect("a rule's event acts for a thread")
        .0
}

#[test]
fn test_proxy_fence_on_third_thread_requires_both_synchronizations() {
    let source = ptx!("success/proxy_fence_on_third_thread");
    for barrier in ["bar.sync 0;", "bar.sync 1;"] {
        let kernel = parse(&source.replace(barrier, ""));
        let (checked, vs) = violations(&kernel, in_out_config(3, 4), "proxy fence");
        let [violation] = &vs[..] else {
            panic!("expected one violation without {barrier}, got {vs:?}");
        };

        let graph = &checked.analysis.graph;
        let read = violation.second.expect("the bulk copy's source read");
        assert_eq!(
            side(graph, violation.first),
            Side::plain(0, AccessMode::Write)
        );
        assert_eq!(
            side(graph, read),
            Side::effect(2, AccessMode::Read, "cp.async.bulk")
        );
    }
}

/// Thread 0 copies the tensor map to global memory with `tensormap.cp_fenceproxy`, whose
/// release is there, but its TMA reads the map with no acquire; or it writes the map's fields
/// and acquires it with no release; or it acquires another map than the one the copy reads.
#[test]
fn test_tma_tensor_map_read_without_release_then_acquire() {
    for (name, src) in [
        ptx_case!("check_failure/tma_without_tensormap_acquire_fence"),
        ptx_case!("check_failure/tma_without_tensormap_release_fence"),
        ptx_case!("check_failure/tma_acquires_another_tensor_map"),
    ] {
        let (checked, vs) = violations(&parse(&src), tma_config(32), "tensor-map fence");
        let g = &checked.analysis.graph;
        let [v] = &vs[..] else {
            panic!("{name}: expected one violation, got {vs:?}");
        };
        let tensor_map = v.second.expect("the pair's tensor-map read");
        assert_eq!(
            side(g, v.first),
            Side::plain(0, AccessMode::Write),
            "{name}"
        );
        assert_eq!(
            side(g, tensor_map),
            Side::effect(0, AccessMode::Read, "cp.async.bulk.tensor"),
            "{name}"
        );
        let EventKind::Access(a) = g.event(v.first).kind else {
            unreachable!("the side is an access");
        };
        assert_eq!(g.access(a).space, Space::Global, "{name}");
    }
}

/// Warp 1's `relinquish_alloc_permit` is unordered with warp 0's `tcgen05.alloc`: the schedule
/// that relinquishes first allocates illegally.
#[test]
fn test_tcgen05_relinquish_unordered_with_other_warps_alloc() {
    let (checked, vs) = violations(
        &ptx!(parse "check_failure/tcgen05_relinquish_unordered_with_other_warps_alloc"),
        PtxAnalysisConfig::new((64, 1, 1)),
        "TMEM allocation permit",
    );
    let pairs: Vec<(u32, u32)> = vs
        .iter()
        .map(|v| {
            (
                thread(&checked, v.first),
                thread(&checked, v.second.unwrap()),
            )
        })
        .collect();
    assert_eq!(pairs, [(0, 32)], "warp 0's allocation, warp 1's relinquish");
}

/// Warp 0's 64-column and warp 1's 32-column allocations are unordered: the schedule that runs
/// warp 1's first grows the column count.
#[test]
fn test_tcgen05_alloc_sizes_unordered() {
    let (checked, vs) = violations(
        &ptx!(parse "check_failure/tcgen05_alloc_sizes_unordered"),
        PtxAnalysisConfig::new((64, 1, 1)),
        "TMEM allocation order",
    );
    let pairs: Vec<(u32, u32)> = vs
        .iter()
        .map(|v| {
            (
                thread(&checked, v.first),
                thread(&checked, v.second.unwrap()),
            )
        })
        .collect();
    assert_eq!(pairs, [(0, 32)], "warp 0's allocation, then warp 1's");
}

/// `tcgen05.dealloc` with an un-waited `tcgen05.ld`/`.st` still outstanding on the range: the
/// use is not ordered before the deallocation.
#[test]
fn test_tcgen05_dealloc_with_an_unwaited_ld_or_st_is_rejected() {
    for (expected, (name, src)) in [
        (
            Side::effect(0, AccessMode::Read, "tcgen05.ld"),
            ptx_case!("check_failure/tcgen05_dealloc_with_an_unwaited_ld_or_st_is_rejected_ld"),
        ),
        (
            Side::effect(0, AccessMode::Write, "tcgen05.st"),
            ptx_case!("check_failure/tcgen05_dealloc_with_an_unwaited_ld_or_st_is_rejected_st"),
        ),
    ] {
        let (checked, vs) = violations(
            &parse(&src),
            PtxAnalysisConfig::new((32, 1, 1)),
            "TMEM lifetime",
        );
        let g = &checked.analysis.graph;
        assert!(
            vs.iter().any(|v| {
                let use_ = side(g, v.first);
                use_.op == expected.op && use_.mode == expected.mode
            }),
            "{name}: expected a freed {expected:?}, got: {vs:?}"
        );
    }
}

/// A `tcgen05.wait::ld` after a `bar.sync`, or a `tcgen05.wait::st` after an `mbarrier.arrive`,
/// orders its warp's Tensor Memory accesses, but neither kernel frees its 32 columns.
#[test]
fn test_tcgen05_allocation_never_freed_is_rejected() {
    for (name, src) in [
        ptx_case!("check_failure/tcgen05_wait_ld_after_bar_sync_is_rejected"),
        ptx_case!("check_failure/tcgen05_wait_st_after_mbarrier_arrive_is_rejected"),
    ] {
        let (checked, vs) = violations(
            &parse(&src),
            PtxAnalysisConfig::new((32, 1, 1)),
            "TMEM lifetime",
        );
        let [v] = &vs[..] else {
            panic!("{name}: expected one violation, got {vs:?}");
        };
        assert_eq!(v.second, None, "{name}");
        assert_eq!(thread(&checked, v.first), 0, "{name}");

        let graph = &checked.analysis.graph;
        assert_eq!(
            graph.event(v.first).kind,
            EventKind::Custom("tmem_alloc"),
            "{name}"
        );
        assert_eq!(graph.check(v.check).scope, Scope::Resource(v.first));
        assert_eq!(graph.property(v.first, &TMEM_COLS), Some(Value::Int(32)));
    }
}

#[test]
fn wgmma_requires_a_proxy_fence_path_to_every_consumer() {
    let fence = "fence.proxy.async.shared::cta;";
    let skip_last = format!(
        "MULTIPLY:
         setp.ne.u32 %ready, %tid, 127;
         @%ready {fence}"
    );
    let source = ptx!("success/wgmma_mbarrier")
        .replace(fence, "")
        .replace("MULTIPLY:", &skip_last);

    let config = PtxAnalysisConfig::new((128, 1, 1));
    let (checked, vs) = violations(&parse(&source), config, "proxy fence");

    assert!(checked.report.conflicts.violations().is_empty());
    let graph = &checked.analysis.graph;
    let read = vs[0].second.expect("WGMMA shared read");
    assert_eq!(side(graph, vs[0].first), Side::plain(0, AccessMode::Write));
    assert_eq!(
        graph.property(read, &Key::ASYNC),
        Some(Value::text("wgmma.mma_async"))
    );
}
