#[path = "support/validate.rs"]
mod validate;

use revolta_expr::symbolic_full::{ExprArena, ExprId};
use revolta_graph::{
    AbortCause, AccessMode, ArrivalOrdering, Attribution, BarrierArrivals, BarrierWait, Column,
    ConflictKind, ContributionKind, Effect, EventId, EventKind, ExecContext, Footprint,
    GenerationCounter, GenerationEvidence, GenerationKind, GraphBuilder, GraphConclusion, Grid,
    GroupWait, InstructionInfo, Key, MemAccess, OrderingKind, OrdinaryAccess, ProgramPoint,
    Property, PropertyResult, Provenance, Rectangle, Row, Space, StoredValue, SyncObjectKind,
    Terminal, ThreadIdx, Unresolved, Value, ValueId, Verdict, Witness, check_graph,
};
use validate::{GraphDefect, validate_graph};

fn builder(threads: u32) -> GraphBuilder {
    let provenance = Provenance {
        kernel: "k".to_string(),
        block_dim: (threads, 1, 1),
        grid_dim: (1, 1, 1),
        thread_description: None,
        targets: vec!["Sm100a".to_string()],
        instructions: vec![InstructionInfo {
            kind: "test",
            span: None,
        }],
    };

    GraphBuilder::new(provenance, threads)
}

fn expr() -> ExprId {
    ExprArena::new().int(7)
}

fn shared(thread: u32, mode: AccessMode, addr: u64, b: &mut GraphBuilder) -> MemAccess {
    let value = (mode == AccessMode::Write).then(|| b.value(StoredValue::Scalar(expr())));

    MemAccess {
        space: Space::Shared,
        mode,
        ordering: OrderingKind::Ordinary,
        footprint: Footprint::Bytes { addr, width: 4 },
        attributed: Attribution::Thread(ThreadIdx(thread)),
        value,
    }
}

const PC: ProgramPoint = ProgramPoint(0);
const PHASED_BARRIER: SyncObjectKind = SyncObjectKind::PhasedBarrier {
    name: "gate",
    phase_name: "round",
};

fn barrier_exchange() -> revolta_graph::EventGraph {
    let mut b = builder(2);
    let bar = b.sync_object(
        SyncObjectKind::NamedBarrier { id: 0 },
        GenerationCounter::Reusable,
    );

    let g = b.open_generation(
        bar,
        0,
        GenerationKind::Barrier {
            arrivals: BarrierArrivals::AllThreads,
        },
    );

    for t in 0..2 {
        let w = shared(t, AccessMode::Write, 4 * u64::from(t), &mut b);
        b.thread_access(ThreadIdx(t), PC, w);
        b.contribute(ThreadIdx(t), PC, g, ContributionKind::Blocking);
    }

    b.complete_generation(g, GenerationEvidence::default());
    for t in 0..2 {
        b.resume(ThreadIdx(t), PC, g);
    }

    for t in 0..2 {
        let r = shared(t, AccessMode::Read, 4 * u64::from(1 - t), &mut b);
        b.thread_access(ThreadIdx(t), PC, r);
        b.exit(ThreadIdx(t), PC);
    }

    b.finish(Terminal::Completed)
}

#[test]
fn passing_checks_require_a_completed_trace_for_verification() {
    let mut report = check_graph(&barrier_exchange());
    assert_eq!(report.conclusion(), GraphConclusion::Verified);
    assert_eq!(report.conclusion().verdict(), Verdict::Pass);

    report.terminal = Terminal::Stuck { blocked: vec![] };
    assert!(report.deadlock().is_none());
    assert_eq!(report.conclusion(), GraphConclusion::Unknown);
    assert_eq!(report.conclusion().verdict(), Verdict::Unknown);
}

#[test]
fn an_unresolved_check_prevents_verification_of_a_completed_trace() {
    let mut report = check_graph(&barrier_exchange());
    let issue = Unresolved::global("prefix check exceeded its limit");
    report.prefixes = PropertyResult::Unknown(vec![issue.clone()]);

    assert_eq!(report.conclusion(), GraphConclusion::Unknown);
    assert_eq!(report.prefixes.unresolved(), [issue]);
}

#[test]
fn unresolved_witnesses_describe_events_in_the_order_given() {
    let (first, second) = (EventId(7), EventId(2));
    let global = Unresolved::global("incomplete trace");
    let single = Unresolved::at(first, "missing update");
    let pair = Unresolved::between(first, second, "unknown order");

    assert!(global.events().next().is_none());
    assert!(single.events().eq([first]));
    assert!(pair.events().eq([first, second]));

    assert_eq!(global.to_string(), "incomplete trace");
    assert_eq!(single.to_string(), "event 7: missing update");
    assert_eq!(pair.to_string(), "events 7, 2: unknown order");
}

#[test]
fn a_failed_check_takes_precedence_over_an_incomplete_trace_and_unresolved_checks() {
    let mut b = builder(2);
    for t in 0..2 {
        let write = shared(t, AccessMode::Write, 0, &mut b);
        b.thread_access(ThreadIdx(t), PC, write);
    }

    let graph = b.finish(Terminal::Aborted {
        thread: None,
        pc: None,
        cause: AbortCause::Unsupported,
        reason: "unsupported instruction".into(),
    });

    let mut report = check_graph(&graph);
    report.prefixes = PropertyResult::Unknown(vec![Unresolved::global("incomplete prefix")]);

    assert_eq!(report.verdict(Property::Conflicts), Verdict::Fail);
    assert_eq!(report.conclusion(), GraphConclusion::Rejected);
    assert_eq!(report.conclusion().verdict(), Verdict::Fail);
}

#[test]
#[should_panic(expected = "only writes can commute")]
fn a_read_cannot_join_a_commuting_group() {
    let mut b = builder(1);
    let group = b.commuting_group("merge", "merge");
    let mut read = shared(0, AccessMode::Read, 0, &mut b);
    read.ordering = OrderingKind::Commuting(group);

    b.thread_access(ThreadIdx(0), PC, read);
}

#[test]
fn a_well_formed_graph_validates_and_indexes_program_order() {
    let graph = barrier_exchange();
    assert_eq!(validate_graph(&graph), Ok(()));

    let order: Vec<EventKind> = graph
        .program_order(ThreadIdx(0))
        .iter()
        .map(|&e| graph.event(e).kind)
        .collect();

    assert!(matches!(
        order.as_slice(),
        [
            EventKind::Access(_),
            EventKind::Contribute(_),
            EventKind::Resume(_),
            EventKind::Access(_),
            EventKind::Exit
        ]
    ));

    let g = &graph.generations().values().next().unwrap();
    assert_eq!(g.contributions.len(), 2);
    assert_eq!(g.releases.len(), 2);
}

#[test]
fn the_dump_is_deterministic_and_names_every_edge() {
    let a = barrier_exchange().dump();
    let b = barrier_exchange().dump();
    assert_eq!(a, b);

    assert!(a.starts_with("revolta-graph 5\n"));
    assert!(a.contains("generation g0 o0#0 barrier full-cta complete=e4"));
    assert!(a.contains("  contrib e1 blocking"));
    assert!(a.contains("  release e5 e6"));

    assert!(a.contains("e0 t0 pc0 write ordinary shared by t0 [0x0,+4) = n0\n"));
    assert!(a.ends_with("terminal completed\n"));
}

#[test]
fn the_dump_lists_only_each_events_annotations_in_insertion_order() {
    let mut b = builder(1);
    let access = shared(0, AccessMode::Read, 0, &mut b);
    let first = b.thread_access(ThreadIdx(0), PC, access);
    b.annotate(first, Key::of("port"), Value::Int(2));
    b.annotate(first, Key::of("label"), Value::text("a \"word\"\nb"));

    b.thread_access(ThreadIdx(0), PC, access);
    let marker = b.custom_event(ThreadIdx(0), PC, "marker", "begin");
    b.annotate(marker, Key::of("phase"), Value::text("2"));
    b.exit(ThreadIdx(0), PC);

    let graph = b.finish(Terminal::Completed);
    let dump = graph.dump();
    let events: Vec<_> = dump.lines().filter(|line| line.starts_with('e')).collect();

    assert_eq!(
        events,
        [
            r#"e0 t0 pc0 read ordinary shared by t0 [0x0,+4) port=2 label="a \"word\"\nb""#,
            "e1 t0 pc0 read ordinary shared by t0 [0x0,+4)",
            r#"e2 t0 pc0 begin phase="2""#,
            "e3 t0 pc0 exit",
        ]
    );
}

#[test]
#[should_panic(expected = "invalid custom event kind")]
fn custom_kinds_cannot_shadow_memory_accesses() {
    builder(1).custom_event(ThreadIdx(0), PC, "access", "marker");
}

#[test]
#[should_panic(expected = "invalid custom event kind")]
fn custom_kinds_cannot_be_empty() {
    builder(1).custom_event(ThreadIdx(0), PC, "", "marker");
}

#[test]
#[should_panic(expected = "empty async operation kind")]
fn async_kinds_cannot_be_empty() {
    builder(1).async_issue(ThreadIdx(0), PC, "", "dma-copy");
}

#[test]
#[should_panic(expected = "inconsistent counter declaration")]
fn arrivals_at_one_barrier_must_agree_on_counter_reuse() {
    let mut b = builder(2);
    let arrivals = BarrierArrivals::AllThreads;
    let wait = BarrierWait::Blocking;

    b.barrier_arrive(
        ThreadIdx(0),
        PC,
        0,
        GenerationCounter::Reusable,
        arrivals,
        wait,
    );
    b.barrier_arrive(ThreadIdx(1), PC, 0, GenerationCounter::None, arrivals, wait);
}

#[test]
#[should_panic(expected = "inconsistent counter declaration")]
fn counter_reuse_cannot_change_between_wait_generations() {
    let mut b = builder(1);
    let thread = ThreadIdx(0);

    for counter in [GenerationCounter::None, GenerationCounter::Reusable] {
        let op = b.async_issue(thread, PC, "dma", "dma");
        let wait = GroupWait {
            family: "dma",
            counter,
            keep_pending: 0,
        };

        b.group_wait(thread, PC, wait, &[op]);
    }
}

#[test]
fn wait_families_number_their_generations_independently() {
    let mut b = builder(1);
    let thread = ThreadIdx(0);
    let queue = Key::of("queue");

    let waits = ["input", "output", "input"].map(|family| {
        let op = b.async_issue(thread, PC, "dma", "dma");
        let wait = GroupWait {
            family,
            counter: GenerationCounter::None,
            keep_pending: 0,
        };

        b.group_wait(thread, PC, wait, &[op]).unwrap()
    });

    b.annotate_generation(waits[1], queue, Value::text("a \"word\""));
    b.exit(thread, PC);

    let graph = b.finish(Terminal::Completed);
    assert_eq!(validate_graph(&graph), Ok(()));

    let [first, other, next] = waits.map(|id| graph.generation(id));
    assert_eq!(first.object, next.object);
    assert_ne!(first.object, other.object);
    assert_eq!([first.index, other.index, next.index], [0, 0, 1]);

    assert_eq!(
        other.annotations.get(queue),
        Some(Value::text("a \"word\""))
    );

    assert_eq!(first.annotations.get(queue), None);
    assert_eq!(graph.property(other.releases[0], &queue), None);
    assert!(graph.dump().contains(r#" queue="a \"word\"""#));
}

#[test]
fn async_effects_stay_out_of_program_order() {
    let mut b = builder(1);
    let waits = b.sync_object(
        SyncObjectKind::AsyncGroupWait {
            thread: ThreadIdx(0),
            family: "dma",
        },
        GenerationCounter::None,
    );

    let op = b.async_issue(ThreadIdx(0), PC, "dma.copy", "dma-copy");
    let w = shared(0, AccessMode::Write, 0, &mut b);
    let effect = b.async_effect(op, w);

    let g = b.open_generation(waits, 0, GenerationKind::AsyncGroupWait { keep_pending: 0 });
    b.track(op, g);
    b.complete_generation(g, GenerationEvidence::default());
    let resume = b.resume(ThreadIdx(0), PC, g);
    b.exit(ThreadIdx(0), PC);

    let graph = b.finish(Terminal::Completed);
    assert_eq!(validate_graph(&graph), Ok(()));
    let a = graph.async_op(op);
    assert_eq!(a.issues.len(), 1);
    assert_eq!(graph.issuer(op), Some(ThreadIdx(0)));
    assert_eq!(a.tracking, vec![g]);

    assert!(graph.program_order(ThreadIdx(0)).iter().all(|&e| {
        !matches!(
            graph.event(e).kind,
            EventKind::Access(_) | EventKind::AsyncComplete(_)
        )
    }));

    assert_eq!(graph.event(effect).ctx, ExecContext::Async(op));
    assert_eq!(graph.acting_thread(effect), Some(ThreadIdx(0)));

    for event in [a.issues[0], effect, a.completion.unwrap()] {
        assert_eq!(
            graph.property(event, &Key::ASYNC),
            Some(Value::text("dma.copy"))
        );
    }

    assert_eq!(graph.property(resume, &Key::ASYNC), None);
    assert!(graph.dump().contains("op a0 dma-copy issuer=t0"));
}

const WAIT: GroupWait = GroupWait {
    family: "dma",
    counter: GenerationCounter::None,
    keep_pending: 0,
};

fn word(addr: u64, effect: Effect) -> OrdinaryAccess {
    OrdinaryAccess {
        space: Space::Shared,
        footprint: Footprint::Bytes { addr, width: 4 },
        effect,
    }
}

#[test]
fn collective_issuers_can_observe_the_same_completion_at_different_waits() {
    let mut b = builder(2);
    let members = [ThreadIdx(0), ThreadIdx(1)];
    let copy = b.async_issue(members[0], PC, "copy", "copy");
    let write = word(0, Effect::Write(StoredValue::Opaque));
    b.ordinary_async_effect(copy, members[0], write);

    for t in members {
        b.group_wait(t, PC, WAIT, &[copy]);
    }

    let op = b.collective_async_issue(members, PC, "tile", "tile");
    b.ordinary_collective_effect(op, word(0, Effect::Read));

    for t in members {
        b.group_wait(t, PC, WAIT, &[op]);
        b.exit(t, PC);
    }

    let graph = b.finish(Terminal::Completed);
    assert_eq!(validate_graph(&graph), Ok(()));
    assert_eq!(check_graph(&graph).conclusion(), GraphConclusion::Verified);
}

#[test]
fn collective_completion_does_not_publish_one_issuers_private_history() {
    let mut b = builder(2);
    let producer = ThreadIdx(0);
    let consumer = ThreadIdx(1);
    let write = Effect::Write(StoredValue::Opaque);
    let plain = b.ordinary_thread_access(producer, PC, word(0, write));

    let copy = b.async_issue(producer, PC, "copy", "copy");
    let copied = b.ordinary_async_effect(copy, producer, word(4, write));
    b.group_wait(producer, PC, WAIT, &[copy]);

    let op = b.collective_async_issue([producer, consumer], PC, "tile", "tile");
    let effect = b.ordinary_collective_effect(op, word(8, write));
    b.group_wait(consumer, PC, WAIT, &[op]);

    for addr in [0, 4, 8] {
        b.ordinary_thread_access(consumer, PC, word(addr, Effect::Read));
    }

    b.exit(producer, PC);
    b.exit(consumer, PC);
    let graph = b.finish(Terminal::Completed);
    assert_eq!(validate_graph(&graph), Ok(()));
    assert_eq!(graph.acting_thread(effect), None);
    assert_eq!(graph.property(effect, &Key::ISSUER), None);

    let report = check_graph(&graph);
    let races = report.conflicts.violations();
    assert!(races.iter().all(|r| r.kind == ConflictKind::WriteRead));
    assert!(races.iter().any(|r| r.earlier == plain));
    assert!(races.iter().any(|r| r.earlier == copied));
    assert!(!races.iter().any(|r| r.earlier == effect));
}

fn defects(graph: &revolta_graph::EventGraph) -> Vec<String> {
    validate_graph(graph)
        .err()
        .unwrap_or_default()
        .into_iter()
        .map(|d| d.message)
        .collect()
}

#[test]
fn a_release_without_completion_is_a_defect() {
    let mut b = builder(1);
    let bar = b.sync_object(
        SyncObjectKind::NamedBarrier { id: 0 },
        GenerationCounter::Reusable,
    );

    let g = b.open_generation(
        bar,
        0,
        GenerationKind::Barrier {
            arrivals: BarrierArrivals::Count(32),
        },
    );
    b.resume(ThreadIdx(0), PC, g);

    let found = defects(&b.finish(Terminal::Aborted {
        thread: None,
        pc: None,
        cause: AbortCause::Error,
        reason: "test".to_string(),
    }));

    assert!(
        found.iter().any(|m| m.contains("never completed")),
        "{found:?}"
    );
}

#[test]
fn pre_init_requires_an_object_init() {
    let mut b = builder(1);
    let barrier = b.sync_object(PHASED_BARRIER, GenerationCounter::Reusable);
    let pre_init = b.open_generation(barrier, 0, GenerationKind::PreInit);
    b.complete_generation(pre_init, GenerationEvidence::default());
    b.exit(ThreadIdx(0), PC);

    let graph = b.finish(Terminal::Completed);

    assert_eq!(
        defects(&graph),
        [format!(
            "pre-init generation {} has no object init",
            pre_init.0
        )]
    );
}

#[test]
fn a_contributed_pre_init_phase_is_a_defect() {
    let mut b = builder(1);
    let barrier = b.sync_object(PHASED_BARRIER, GenerationCounter::Reusable);
    b.object_init(ThreadIdx(0), PC, barrier);
    let pre_init = b.open_generation(barrier, 0, GenerationKind::PreInit);

    b.contribute(
        ThreadIdx(0),
        PC,
        pre_init,
        ContributionKind::Arrival {
            count: 1,
            ordering: ArrivalOrdering::Release,
        },
    );

    b.complete_generation(pre_init, GenerationEvidence::default());
    b.open_generation(barrier, 0, GenerationKind::Phase);

    let found = defects(&b.finish(Terminal::Aborted {
        thread: None,
        pc: None,
        cause: AbortCause::Error,
        reason: "test".to_string(),
    }));

    assert_eq!(
        found,
        vec![format!(
            "pre-init generation {} is not an uncontributed, completed index 0",
            pre_init.0
        )]
    );
}

#[test]
fn a_contribution_after_completion_is_a_defect() {
    let mut b = builder(1);
    let bar = b.sync_object(
        SyncObjectKind::NamedBarrier { id: 0 },
        GenerationCounter::Reusable,
    );

    let g = b.open_generation(
        bar,
        0,
        GenerationKind::Barrier {
            arrivals: BarrierArrivals::AllThreads,
        },
    );

    b.complete_generation(g, GenerationEvidence::default());
    b.contribute(ThreadIdx(0), PC, g, ContributionKind::Blocking);

    let found = defects(&b.finish(Terminal::Aborted {
        thread: None,
        pc: None,
        cause: AbortCause::Error,
        reason: "test".to_string(),
    }));

    assert!(
        found.iter().any(|m| m.contains("after its completion")),
        "{found:?}"
    );
}

#[test]
fn an_event_after_exit_is_a_defect() {
    let mut b = builder(1);
    b.exit(ThreadIdx(0), PC);
    let r = shared(0, AccessMode::Read, 0, &mut b);
    b.thread_access(ThreadIdx(0), PC, r);

    let found = defects(&b.finish(Terminal::Completed));
    assert!(
        found.iter().any(|m| m.contains("after its exit")),
        "{found:?}"
    );
}

#[test]
fn terminal_states_must_agree_with_the_threads() {
    let mut b = builder(2);
    b.exit(ThreadIdx(0), PC);

    let found = defects(&b.finish(Terminal::Completed));
    assert!(
        found.iter().any(|m| m.contains("never exited")),
        "{found:?}"
    );

    let mut b = builder(1);
    b.exit(ThreadIdx(0), PC);

    let found = defects(&b.finish(Terminal::Stuck {
        blocked: vec![revolta_graph::BlockedThread {
            thread: ThreadIdx(0),
            pc: PC,
            on: revolta_graph::BlockedOn::Barrier {
                generation: revolta_graph::GenerationId(0),
            },
        }],
    }));

    assert!(
        found.iter().any(|m| m.contains("listed as blocked")),
        "{found:?}"
    );
}

#[test]
fn a_write_must_reference_an_existing_value() {
    let mut b = builder(1);
    let mut write = shared(0, AccessMode::Write, 0, &mut b);
    write.value = Some(ValueId(u32::MAX));
    let event = b.thread_access(ThreadIdx(0), PC, write);
    b.exit(ThreadIdx(0), PC);

    assert_eq!(
        validate_graph(&b.finish(Terminal::Completed)),
        Err(vec![GraphDefect {
            event: Some(event),
            message: "unknown stored value".to_string(),
        }])
    );
}

#[test]
fn malformed_effects_are_defects() {
    let mut b = builder(1);
    let mut w = shared(0, AccessMode::Write, 0, &mut b);
    w.value = None;
    b.thread_access(ThreadIdx(0), PC, w);

    let mut r = shared(0, AccessMode::Read, 0, &mut b);
    r.footprint = Footprint::Bytes { addr: 0, width: 0 };
    b.thread_access(ThreadIdx(0), PC, r);

    let mut other = shared(0, AccessMode::Read, 0, &mut b);
    other.attributed = Attribution::Thread(ThreadIdx(1));
    b.thread_access(ThreadIdx(0), PC, other);
    b.exit(ThreadIdx(0), PC);

    let found = defects(&b.finish(Terminal::Completed));
    assert!(
        found.iter().any(|m| m.contains("without a stored value")),
        "{found:?}"
    );

    assert!(
        found.iter().any(|m| m.contains("malformed footprint")),
        "{found:?}"
    );

    assert!(
        found
            .iter()
            .any(|m| m.contains("attributed to another thread")),
        "{found:?}"
    );
}

#[test]
fn footprints_overlap_only_on_shared_locations() {
    let bytes = |addr, width| Footprint::Bytes { addr, width };
    assert!(bytes(0x10, 4).overlaps(&bytes(0x12, 4)));
    assert!(!bytes(0x10, 4).overlaps(&bytes(0x14, 4)));
    assert!(bytes(u64::MAX - 3, 4).overlaps(&bytes(u64::MAX, 1)));

    let rect = |row, rows, col, cols| {
        Footprint::Rectangle(Rectangle {
            row: Row(row),
            rows,
            col: Column(col),
            cols,
        })
    };

    assert!(rect(0, 500, 0, 8).overlaps(&rect(499, 1, 7, 1)));
    assert!(!rect(0, 500, 0, 8).overlaps(&rect(500, 1, 0, 8)));
    assert!(!rect(0, 500, 0, 8).overlaps(&rect(0, 500, 8, 8)));
    assert!(!bytes(0, 4).overlaps(&rect(0, 1, 0, 1)));
}

static TILE: Grid = Grid {
    name: "tile",
    row_name: "row",
    rows: 300,
    cols: 700,
};

#[test]
fn rectangles_must_fit_both_grid_dimensions_without_wrapping() {
    let edge = Rectangle {
        row: Row(298),
        rows: 2,
        col: Column(697),
        cols: 3,
    };

    assert!(edge.fits(&TILE));
    assert!(!Rectangle { rows: 0, ..edge }.fits(&TILE));
    assert!(!Rectangle { cols: 0, ..edge }.fits(&TILE));
    assert!(!Rectangle { rows: 3, ..edge }.fits(&TILE));
    assert!(!Rectangle { cols: 4, ..edge }.fits(&TILE));

    assert!(
        !Rectangle {
            rows: u32::MAX,
            ..edge
        }
        .fits(&TILE)
    );

    assert!(
        !Rectangle {
            cols: u32::MAX,
            ..edge
        }
        .fits(&TILE)
    );
}

#[test]
#[should_panic(expected = "conflicting grid definitions")]
fn one_space_name_cannot_denote_two_grids() {
    static OTHER: Grid = Grid { cols: 701, ..TILE };

    let mut b = builder(1);
    let mut read = shared(0, AccessMode::Read, 0, &mut b);
    read.footprint = Footprint::Rectangle(Rectangle {
        row: Row(0),
        rows: 1,
        col: Column(0),
        cols: 1,
    });

    for grid in [&TILE, &OTHER] {
        read.space = Space::Grid(grid);
        b.thread_access(ThreadIdx(0), PC, read);
    }
}
