use std::fmt;

use revolta_common::logging::info;

use super::{
    BeforeKeys, BetweenKeys, Builtin, CustomCheck, OrderedKeys, ThroughKeys, before, between,
    ordered, through,
};
use crate::happens_before::HappensBefore;
use crate::{CheckId, EventId, PropertyResult, Witness};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuleViolation {
    pub check: CheckId,
    pub name: String,
    pub first: EventId,
    /// `None` means a lifetime is missing its start or a required end.
    pub second: Option<EventId>,
}

impl fmt::Display for RuleViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "check `{}` broken", self.name)
    }
}

impl Witness for RuleViolation {
    fn events(&self) -> impl Iterator<Item = EventId> {
        std::iter::once(self.first).chain(self.second)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuleEvidence {
    pub checks: usize,
    pub pairs: usize,
}

pub type RuleResult = PropertyResult<RuleEvidence, RuleViolation>;

#[derive(Debug, Default)]
pub(super) struct Outcome {
    shown: usize,
    broken: Vec<(EventId, Option<EventId>)>,
}

impl Outcome {
    pub(super) fn record(&mut self, holds: bool, first: EventId, second: Option<EventId>) {
        if holds {
            self.shown += 1;
        } else {
            self.broken.push((first, second));
        }
    }
}

fn log_check(id: CheckId, check: &CustomCheck) {
    info!(
        "[graph] check {}: {} ({})",
        id.0,
        check.name,
        check.builtin.name()
    );
}

pub(crate) fn check_custom(order: &HappensBefore<'_>) -> RuleResult {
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
