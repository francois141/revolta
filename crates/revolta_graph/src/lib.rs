//! Frontends record one candidate execution in an [`EventGraph`]. The pipeline calls
//! [`check_graph`] to verify it using only the graph and the `revolta_expr` values it stores.
//!
//! # Contract
//!
//! * **Events** are numbered densely in the order the analysis executed them: an [`EventId`] is
//!   the event's position in the candidate trace. Producers must record every edge from a
//!   smaller to a larger position. Trace order alone never establishes happens-before.
//! * **Threads** are CTA threads, or AMD waves whose lanes issue together
//!   ([`Provenance::unit`]).
//! * **Execution contexts** ([`ExecContext`]): a `Thread` event is part of that thread's program
//!   order of issuance; an `Async` event (an asynchronous operation's memory effect or
//!   completion) is in no thread's program order; a `Generation` event is a synchronization
//!   generation's completion.
//! * **Typed edges**: program order (per-thread event sequence), contribution
//!   (`Contribute`/`Exit`/`AsyncComplete` event -> generation, typed by
//!   [`ContributionKind`]), release (generation -> `Resume`), spawn (`AsyncIssue` -> the op's
//!   effects) and completion (effects -> `AsyncComplete` -> tracking generations). The graph
//!   asserts no happens-before relation: which edge kinds order which effects, and under which
//!   validated prerequisites, is each checker's declared contract.
//! * **Tentative associations**: generation membership of arrivals and waits, the generation an
//!   async completion is tracked by, and read-from (the last write before a read in trace order)
//!   are what the candidate execution produced, not facts proved for all schedules.
//! * **Memory effects** ([`MemAccess`]) carry space, mode, ordering kind, proxy, a canonical
//!   footprint (byte ranges, or Tensor Memory lane x column rectangles) and, for writes, the
//!   stored value as expressions of the analysis's arena. Thread-private local memory is not
//!   recorded.
//! * **Terminal state** ([`Terminal`]) says whether the candidate execution completed, got
//!   stuck (with each blocked thread's wait condition) or was aborted by the analysis.
//! * **Custom checks** ([`GraphBuilder::add_check`], [`GraphBuilder::label`]): the producer
//!   registers its ISA's ordering, visibility and lifetime rules as builtin checks ([`Ordered`],
//!   [`Before`], [`Between`], [`Through`], [`Prefix`]) and labels its events with the keys it
//!   gets back. The checks have no per-ISA knowledge beyond these labels.
//! * **Properties and declared orders** ([`Key`], [`InOrder`]): every event has intrinsic
//!   key/value properties, and the producer may annotate more; over them it declares the pairs
//!   its hardware performs in order.
//! * **Provenance** ([`Provenance`]) records the launch, target and source map the producer
//!   executed under.

mod builder;
mod custom_rules;
mod dump;
mod graph;
mod happens_before;
mod ids;
mod labels;
mod model;
mod properties;
mod race_check;
mod report;
mod result;
mod stage_log;
mod synchronization_check;

use custom_rules::prefix::check_prefixes;
use custom_rules::{RuleEvidence, RuleResult, before, between, log_check, ordered, through};
use happens_before::{HappensBefore, Refused, Relation};
use race_check::conflict::check_conflicts;
use stage_log::log_stage;
use synchronization_check::separation::separate;

pub use builder::{BarrierWait, Effect, GraphBuilder, GroupWait, OrdinaryAccess};
pub use custom_rules::RuleViolation;
pub use custom_rules::prefix::PrefixViolation;
pub use graph::EventGraph;
pub use ids::{
    AccessId, AsyncOpId, CheckId, EventId, GenerationId, ProgramPoint, SyncObjectId, ThreadIx,
    ValueId,
};
pub use labels::{
    Before, BeforeKeys, Between, BetweenKeys, Builtin, Check, CustomCheck, Delta, End, Label,
    Ordered, OrderedKeys, Placement, Prefix, PrefixKeys, Scope, Through, ThroughKeys, Update,
    UpdateLabel,
};
pub use model::*;
pub use properties::{
    Agreement, Condition, InOrder, Key, Pairing, Path, Pattern, Step, TENSOR_MAP_BYTES, TMEM_LANES,
    Value,
};
pub use race_check::conflict::{ByteLocation, ConflictKind, Location};
pub use report::{Deadlock, Finding, GraphConclusion, GraphReport, PropertySummary};
pub use result::{Property, PropertyResult, Unresolved, Verdict};
pub use synchronization_check::separation::Unseparated;

/// Run every stage in [`Property::ALL`] order, even on a partial graph.
/// Separation and barrier prefixes use execution order. Races and other rules use memory order.
/// Objects that fail separation contribute no edges to either order in later stages.
pub fn check_graph(graph: &EventGraph) -> GraphReport {
    log_stage(Property::Separation);
    let candidate = HappensBefore::extract(graph, Refused::default(), Relation::Execution);
    let (separation, refused) = separate(&candidate);

    log_stage(Property::Prefixes);
    let execution = if refused.0.is_empty() {
        candidate
    } else {
        HappensBefore::extract(graph, refused.clone(), Relation::Execution)
    };

    let prefixes = check_prefixes(&execution);
    drop(execution);

    log_stage(Property::Conflicts);
    let memory = HappensBefore::extract(graph, refused, Relation::Memory);
    let conflicts = check_conflicts(&memory);

    log_stage(Property::Rules);
    let rules = check_custom(&memory);

    GraphReport {
        terminal: graph.terminal().clone(),
        separation,
        prefixes,
        conflicts,
        rules,
    }
}

/// Every registered check but `PREFIX`, over the memory order `order`.
fn check_custom(order: &HappensBefore<'_>) -> RuleResult {
    let graph = order.graph();
    let mut evidence = RuleEvidence {
        checks: 0,
        pairs: 0,
    };
    let mut violations = Vec::new();

    for (id, check) in graph.checks().iter() {
        log_check(id, check);

        let outcome = match &check.builtin {
            Builtin::Ordered => ordered::check(order, check, OrderedKeys::of(id)),
            Builtin::Before => before::check(order, check, BeforeKeys::of(id)),
            Builtin::Between { end } => between::check(order, check, BetweenKeys::of(id), *end),
            Builtin::Through { via } => {
                through::check(order, check, &ThroughKeys::of(id, via.len()), via)
            }
            Builtin::Prefix { .. } => continue,
        };

        evidence.checks += 1;
        evidence.pairs += outcome.shown;
        let broken = outcome.broken.into_iter();
        violations.extend(broken.map(|(first, second)| RuleViolation {
            check: id,
            name: check.name.clone(),
            first,
            second,
        }));
    }
    PropertyResult::from_findings(evidence, violations, Vec::new())
}
