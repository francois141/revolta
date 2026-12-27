use revolta_graph::{
    ArrivalOrdering, BarrierArrivals, Before, CellLocation, Column, ConflictKind, ContributionKind,
    Delta, Effect, EventGraph, EventKind, Footprint, GenerationCounter, GenerationEvidence,
    GenerationKind, GraphBuilder, GraphConclusion, Grid, InstructionInfo, Key, Location,
    OrdinaryAccess, Placement, Prefix, ProgramPoint, Provenance, Rectangle, Region, Row,
    RuleViolation, Scope, Space, StoredValue, SyncObjectKind, Terminal, ThreadIdx, Through,
    Unseparated, Value, check_graph,
};

const PC: ProgramPoint = ProgramPoint(0);
const PHASED_BARRIER: SyncObjectKind = SyncObjectKind::PhasedBarrier {
    name: "barrier",
    phase_name: "phase",
};

fn word(effect: Effect) -> OrdinaryAccess {
    OrdinaryAccess {
        space: Space::Shared,
        footprint: Footprint::Bytes { addr: 0, width: 4 },
        effect,
    }
}

fn two_threads() -> GraphBuilder {
    let provenance = Provenance {
        kernel: "k".to_string(),
        block_dim: (2, 1, 1),
        grid_dim: (1, 1, 1),
        thread_description: None,
        targets: Vec::new(),
        instructions: vec![InstructionInfo {
            kind: "test",
            span: None,
        }],
    };

    GraphBuilder::new(provenance, 2)
}

#[test]
fn writes_in_one_group_commute_without_ordering_the_threads() {
    let mut b = two_threads();
    let group = b.commuting_group("merge", "merge(bits)");
    let write = word(Effect::CommutingWrite(group));

    let first = b.ordinary_thread_access(ThreadIdx(0), PC, write);
    b.ordinary_thread_access(ThreadIdx(1), PC, write);
    b.exit(ThreadIdx(0), PC);
    b.exit(ThreadIdx(1), PC);

    let graph = b.finish(Terminal::Completed);
    assert_eq!(check_graph(&graph).conclusion(), GraphConclusion::Verified);
    assert_eq!(
        graph.property(first, &Key::ORDERING),
        Some(Value::text("merge"))
    );
    assert!(graph.dump().contains("write merge(bits) shared by t0 "));
}

#[test]
fn separate_groups_with_identical_names_still_conflict() {
    let mut b = two_threads();
    let first = b.commuting_group("merge", "merge");
    let second = b.commuting_group("merge", "merge");
    let write = word(Effect::CommutingWrite(first));
    let other = word(Effect::CommutingWrite(second));

    let a = b.ordinary_thread_access(ThreadIdx(0), PC, write);
    b.ordinary_thread_access(ThreadIdx(1), PC, write);
    let c = b.ordinary_thread_access(ThreadIdx(1), PC, other);
    b.exit(ThreadIdx(0), PC);
    b.exit(ThreadIdx(1), PC);

    let report = check_graph(&b.finish(Terminal::Completed));
    let [race] = report.conflicts.violations() else {
        panic!("expected one cross-group race, got {:?}", report.conflicts);
    };

    assert_eq!(race.kind, ConflictKind::WriteWrite);
    assert_eq!((race.earlier, race.later), (a, c));
}

#[test]
fn commuting_writes_conflict_with_reads_and_ordinary_writes() {
    let mut b = two_threads();
    let group = b.commuting_group("merge", "merge");
    let update = word(Effect::CommutingWrite(group));
    let write = word(Effect::Write(StoredValue::Opaque));

    let read = b.ordinary_thread_access(ThreadIdx(0), PC, word(Effect::Read));
    b.ordinary_thread_access(ThreadIdx(0), PC, update);
    let second = b.ordinary_thread_access(ThreadIdx(1), PC, update);
    let later_read = b.ordinary_thread_access(ThreadIdx(0), PC, word(Effect::Read));
    let store = b.ordinary_thread_access(ThreadIdx(0), PC, write);

    b.exit(ThreadIdx(0), PC);
    b.exit(ThreadIdx(1), PC);

    let report = check_graph(&b.finish(Terminal::Completed));
    let races: Vec<_> = report
        .conflicts
        .violations()
        .iter()
        .map(|r| (r.kind, r.earlier, r.later))
        .collect();

    assert_eq!(
        races,
        [
            (ConflictKind::ReadWrite, read, second),
            (ConflictKind::WriteRead, second, later_read),
            (ConflictKind::WriteWrite, second, store),
        ]
    );
}

#[test]
fn separation_depends_on_counter_reuse_for_the_same_kind_of_object() {
    for counter in [GenerationCounter::None, GenerationCounter::Reusable] {
        let mut b = two_threads();
        let object = b.sync_object(SyncObjectKind::NamedBarrier { id: 0 }, counter);
        let kind = GenerationKind::Barrier {
            arrivals: BarrierArrivals::Count(1),
        };

        let arrival = ContributionKind::Arrival {
            count: 1,
            ordering: ArrivalOrdering::Release,
        };

        let previous = b.open_generation(object, 0, kind);
        b.contribute(ThreadIdx(0), PC, previous, arrival);
        b.complete_generation(previous, GenerationEvidence::default());

        let next = b.open_generation(object, 1, kind);
        let operation = b.contribute(ThreadIdx(1), PC, next, arrival);
        b.complete_generation(next, GenerationEvidence::default());
        b.exit(ThreadIdx(0), PC);
        b.exit(ThreadIdx(1), PC);

        let report = check_graph(&b.finish(Terminal::Completed));

        match counter {
            GenerationCounter::None => assert_eq!(report.conclusion(), GraphConclusion::Verified),
            GenerationCounter::Reusable => assert_eq!(
                report.separation.violations(),
                [Unseparated::StartsEarly {
                    object,
                    previous,
                    next,
                    operation
                }]
            ),
        }
    }
}

#[test]
fn tracking_a_completion_again_does_not_repeat_its_counter_delta() {
    let mut b = two_threads();
    let object = b.sync_object(PHASED_BARRIER, GenerationCounter::Reusable);
    b.object_init(ThreadIdx(0), PC, object);
    let prefix = b.add_check("counter", Prefix { arrivals: 1 }, Scope::Generation(object));
    let first = b.open_generation(object, 0, GenerationKind::Phase);

    let arrival = ContributionKind::Arrival {
        count: 1,
        ordering: ArrivalOrdering::Release,
    };

    let start = b.contribute(ThreadIdx(0), PC, first, arrival);
    let announced = Delta {
        arrivals: -1,
        bytes: 16,
    };

    b.label_update(start, prefix.update, first, announced);

    let op = b.async_issue(ThreadIdx(0), PC, "copy", "copy");
    let done = b.track(op, first);
    b.label_update(done, prefix.update, first, Delta::bytes(-16));
    b.complete_generation(first, GenerationEvidence::default());
    b.wait_start(ThreadIdx(1), PC, object);
    b.resume(ThreadIdx(1), PC, first);

    let next = b.open_generation(object, 1, GenerationKind::Phase);
    assert_eq!(b.track(op, next), done);
    b.label_update(done, prefix.update, next, Delta::bytes(0));
    b.exit(ThreadIdx(0), PC);
    b.exit(ThreadIdx(1), PC);

    let graph = b.finish(Terminal::Completed);
    assert_eq!(check_graph(&graph).conclusion(), GraphConclusion::Verified);
}

#[test]
#[should_panic(expected = "counter update outside its scope")]
fn a_counter_label_cannot_update_another_object() {
    let mut b = two_threads();
    let first = b.sync_object(PHASED_BARRIER, GenerationCounter::Reusable);
    let other = b.sync_object(PHASED_BARRIER, GenerationCounter::Reusable);
    let prefix = b.add_check("counter", Prefix { arrivals: 1 }, Scope::Generation(first));

    let phase = b.open_generation(other, 0, GenerationKind::Phase);
    let event = b.contribute(ThreadIdx(0), PC, phase, ContributionKind::CounterUpdate);
    b.label_update(event, prefix.update, phase, Delta::bytes(1));
}

#[test]
fn races_and_address_checks_require_a_shared_cell_in_the_same_grid() {
    static INPUT: Grid = Grid {
        name: "input",
        row_name: "row",
        rows: 512,
        cols: 100_000,
    };

    static OUTPUT: Grid = Grid {
        name: "output",
        ..INPUT
    };

    let mut b = two_threads();
    let keys = b.add_check("cell order", Before, Scope::Address);

    let write = OrdinaryAccess {
        space: Space::Grid(&INPUT),
        footprint: Footprint::Rectangle(Rectangle {
            row: Row(255),
            rows: 2,
            col: Column(65_535),
            cols: 2,
        }),
        effect: Effect::Write(StoredValue::Opaque),
    };

    let first = b.ordinary_thread_access(ThreadIdx(0), PC, write);
    b.label(first, keys.first);

    let mut read = |grid, row, col| {
        let rect = Rectangle {
            row,
            rows: 1,
            col,
            cols: 1,
        };

        let access = OrdinaryAccess {
            space: Space::Grid(grid),
            footprint: Footprint::Rectangle(rect),
            effect: Effect::Read,
        };

        let event = b.ordinary_thread_access(ThreadIdx(1), PC, access);
        b.label(event, keys.second);
        event
    };

    read(&OUTPUT, Row(256), Column(65_536));
    read(&INPUT, Row(257), Column(65_536));
    read(&INPUT, Row(256), Column(65_537));
    let second = read(&INPUT, Row(256), Column(65_536));

    b.exit(ThreadIdx(0), PC);
    b.exit(ThreadIdx(1), PC);
    let graph = b.finish(Terminal::Completed);

    assert_eq!(
        graph.property(first, &Key::SPACE),
        Some(Value::text("input"))
    );
    assert_eq!(graph.property(first, &Key::ADDRESS), None);

    assert!(
        graph
            .dump()
            .contains("input by t0 rows[255,+2) cols[65535,+2)")
    );

    let report = check_graph(&graph);
    let [race] = report.conflicts.violations() else {
        panic!("expected one race, got {:?}", report.conflicts);
    };

    let cell = CellLocation {
        grid: &INPUT,
        row: Row(256),
        col: Column(65_536),
    };

    assert_eq!(race.location, Location::Cell(cell));
    assert_eq!(race.location.space(), Space::Grid(&INPUT));
    assert_eq!(race.kind, ConflictKind::WriteRead);
    assert_eq!((race.earlier, race.later), (first, second));

    let expected = RuleViolation {
        check: keys.first.check(),
        name: "cell order".into(),
        first,
        second: Some(second),
    };

    assert_eq!(report.rules.violations(), [expected]);
}

#[test]
fn custom_events_match_by_label_without_memory_effects() {
    let mut b = two_threads();
    let keys = b.add_check("marker order", Before, Scope::Block);

    let first = b.custom_event(ThreadIdx(0), PC, "marker", "first");
    let unlabeled = b.custom_event(ThreadIdx(0), PC, "marker", "unlabeled");
    let second = b.custom_event(ThreadIdx(1), PC, "marker", "second");

    let phase = Key::of("phase");
    b.annotate(first, phase, Value::Int(0));
    b.annotate(second, phase, Value::Int(1));

    b.label(first, keys.first);
    b.label(second, keys.second);
    let exit = b.exit(ThreadIdx(0), PC);
    b.exit(ThreadIdx(1), PC);
    let graph = b.finish(Terminal::Completed);

    assert_eq!(graph.program_order(ThreadIdx(0)), &[first, unlabeled, exit]);
    assert_eq!(graph.event(second).kind, EventKind::Custom("marker"));
    assert_eq!(
        graph.property(first, &Key::KIND),
        Some(Value::text("marker"))
    );

    assert_eq!(graph.property(first, &phase), Some(Value::Int(0)));
    assert_eq!(graph.property(second, &phase), Some(Value::Int(1)));
    assert!(graph.accesses().is_empty());
    assert_eq!(graph.footprint(first), None);
    assert!(!graph.overlaps(first, second));

    let expected = RuleViolation {
        check: keys.first.check(),
        name: "marker order".into(),
        first,
        second: Some(second),
    };

    assert_eq!(check_graph(&graph).rules.violations(), [expected]);
}

enum Fence {
    Unlabeled,
    Unrestricted,
    Limited(Region),
}

fn write_then_async_read(fences: impl IntoIterator<Item = Fence>) -> (EventGraph, RuleViolation) {
    let mut b = two_threads();
    let anywhere = Through {
        via: vec![Placement::Anywhere],
    };
    let keys = b.add_check("proxy fence", anywhere, Scope::Address);

    let write = word(Effect::Write(StoredValue::Opaque));
    let write = b.ordinary_thread_access(ThreadIdx(0), PC, write);
    b.label(write, keys.first);

    for fence in fences {
        let marker = b.custom_event(ThreadIdx(0), PC, "fence", "fence");
        match fence {
            Fence::Unlabeled => {}
            Fence::Unrestricted => b.label(marker, keys.via[0]),
            Fence::Limited(region) => b.label_region(marker, keys.via[0], region),
        }
    }

    let bar = b.sync_object(
        SyncObjectKind::NamedBarrier { id: 0 },
        GenerationCounter::Reusable,
    );
    let arrivals = BarrierArrivals::AllThreads;
    let g = b.open_generation(bar, 0, GenerationKind::Barrier { arrivals });

    for t in 0..2 {
        b.contribute(ThreadIdx(t), PC, g, ContributionKind::Blocking);
    }

    b.complete_generation(g, GenerationEvidence::default());
    for t in 0..2 {
        b.resume(ThreadIdx(t), PC, g);
    }

    let copy = b.async_issue(ThreadIdx(1), PC, "copy", "copy");
    let read = b.ordinary_async_effect(copy, ThreadIdx(1), word(Effect::Read));
    b.label(read, keys.second);
    for t in 0..2 {
        b.exit(ThreadIdx(t), PC);
    }

    let unfenced = RuleViolation {
        check: keys.first.check(),
        name: "proxy fence".to_string(),
        first: write,
        second: Some(read),
    };

    (b.finish(Terminal::Completed), unfenced)
}

#[test]
fn each_collective_issuer_can_have_its_own_fence_path() {
    for fenced in 1..=2 {
        let mut b = two_threads();
        let members = [ThreadIdx(0), ThreadIdx(1)];
        let rule = Through {
            via: vec![Placement::OnSecond],
        };
        let keys = b.add_check("proxy fence", rule, Scope::Address);

        let write = word(Effect::Write(StoredValue::Opaque));
        let first = b.ordinary_thread_access(members[0], PC, write);
        b.label(first, keys.first);

        let published = b.signal(members[0], PC);
        b.resume(members[1], PC, published);

        for &t in &members[..fenced] {
            let marker = b.custom_event(t, PC, "fence", "fence");
            b.label_region(marker, keys.via[0], Region::bytes(Space::Shared, 0, 4));
        }

        let op = b.collective_async_issue(members, PC, "tile", "tile");
        let read = b.ordinary_collective_effect(op, word(Effect::Read));
        b.label(read, keys.second);
        b.async_complete(op);

        for t in members {
            b.exit(t, PC);
        }

        let report = check_graph(&b.finish(Terminal::Completed));
        assert!(report.conflicts.violations().is_empty());

        if fenced == members.len() {
            assert_eq!(report.conclusion(), GraphConclusion::Verified);
        } else {
            let expected = RuleViolation {
                check: keys.first.check(),
                name: "proxy fence".into(),
                first,
                second: Some(read),
            };

            assert_eq!(report.rules.violations(), [expected]);
        }
    }
}

#[test]
fn a_through_check_needs_a_labeled_fence_covering_the_read() {
    let at = |space, addr| Fence::Limited(Region::bytes(space, addr, 4));

    for missing in [Fence::Unlabeled, at(Space::Shared, 4), at(Space::Global, 0)] {
        let (graph, unfenced) = write_then_async_read([missing]);
        let report = check_graph(&graph);

        assert_eq!(report.conflicts.violations(), [], "the barrier orders them");
        assert_eq!(report.rules.violations(), [unfenced]);
    }

    for covering in [
        Fence::Unrestricted,
        at(Space::Shared, 0),
        at(Space::Shared, 3),
    ] {
        let (graph, _) = write_then_async_read([covering]);
        assert_eq!(check_graph(&graph).conclusion(), GraphConclusion::Verified);
    }
}

#[test]
fn through_skips_an_unrelated_fence_before_the_matching_one() {
    let fences = [4, 0].map(|addr| Fence::Limited(Region::bytes(Space::Shared, addr, 4)));
    let (graph, _) = write_then_async_read(fences);
    assert_eq!(check_graph(&graph).conclusion(), GraphConclusion::Verified);
}

#[test]
fn the_same_event_can_cover_different_regions_in_two_through_checks() {
    let mut b = two_threads();
    let through = Through {
        via: vec![Placement::OnSecond],
    };
    let covered = b.add_check("covered", through.clone(), Scope::Address);
    let missed = b.add_check("missed", through, Scope::Address);

    let write = word(Effect::Write(StoredValue::Opaque));
    let first = b.ordinary_thread_access(ThreadIdx(0), PC, write);
    let marker = b.custom_event(ThreadIdx(0), PC, "marker", "marker");
    let second = b.ordinary_thread_access(ThreadIdx(0), PC, word(Effect::Read));

    for (keys, addr) in [(&covered, 0), (&missed, 4)] {
        b.label(first, keys.first);
        b.label_region(marker, keys.via[0], Region::bytes(Space::Shared, addr, 4));
        b.label(second, keys.second);
    }

    b.exit(ThreadIdx(0), PC);
    b.exit(ThreadIdx(1), PC);
    let graph = b.finish(Terminal::Completed);

    let violation = RuleViolation {
        check: missed.first.check(),
        name: "missed".into(),
        first,
        second: Some(second),
    };

    assert_eq!(check_graph(&graph).rules.violations(), [violation]);
}

#[test]
fn regions_are_specific_to_each_via_step() {
    let mut b = two_threads();
    let through = Through {
        via: vec![Placement::OnFirst, Placement::OnSecond],
    };
    let keys = b.add_check("marker order", through, Scope::Address);

    let marker = b.custom_event(ThreadIdx(0), PC, "marker", "marker");

    let left = Region::bytes(Space::Global, 0, 4);
    let right = Region::bytes(Space::Global, 4, 4);
    b.label_region(marker, keys.via[0], left);
    b.label_region(marker, keys.via[1], right);
    b.label_region(marker, keys.via[1], right);

    let check = b.graph_so_far().check(keys.first.check());
    assert_eq!(check.events(keys.via[1]), &[marker]);
    assert_eq!(check.region(keys.via[0], marker), Some(left));
    assert_eq!(check.region(keys.via[1], marker), Some(right));
}

#[test]
#[should_panic(expected = "conflicting label regions")]
fn relabeling_cannot_silently_broaden_a_region() {
    let mut b = two_threads();
    let through = Through {
        via: vec![Placement::Anywhere],
    };
    let keys = b.add_check("marker order", through, Scope::Address);

    let marker = b.custom_event(ThreadIdx(0), PC, "marker", "marker");
    b.label_region(marker, keys.via[0], Region::bytes(Space::Global, 0, 4));
    b.label(marker, keys.via[0]);
}
