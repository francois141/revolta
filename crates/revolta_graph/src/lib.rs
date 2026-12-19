mod builder;
mod custom_rules;
mod dump;
mod graph;
mod happens_before;
mod ids;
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
pub use custom_rules::before::{Before, BeforeKeys};
pub use custom_rules::between::{Between, BetweenKeys, End};
pub use custom_rules::labels::{Builtin, Check, CustomCheck, Label, Placement, Scope};
pub use custom_rules::ordered::{Ordered, OrderedKeys};
pub use custom_rules::prefix::{Delta, Prefix, PrefixKeys, PrefixViolation, Update, UpdateLabel};
pub use custom_rules::through::{Region, Through, ThroughKeys, ViaLabel};
pub use graph::EventGraph;
pub use ids::{
    AccessId, AsyncOpId, CheckId, CommutingGroupId, EventId, GenerationId, ProgramPoint,
    SyncObjectId, ThreadIdx, ValueId,
};
pub use model::*;
pub use properties::{
    Agreement, Annotations, Condition, InOrder, Key, Pairing, Path, Pattern, Step, Value,
};
pub use race_check::conflict::{ByteLocation, CellLocation, ConflictKind, Location};
pub use report::{Deadlock, Finding, GraphConclusion, GraphReport, PropertySummary};
pub use result::{Property, PropertyResult, Unresolved, Verdict};
pub use revolta_common::rectangle::{Column, Grid, Rectangle, Row};
pub use synchronization_check::separation::Unseparated;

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
