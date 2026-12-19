pub(crate) mod before;
pub(crate) mod between;
pub(crate) mod labels;
pub(crate) mod ordered;
pub(crate) mod prefix;
mod scope;
pub(crate) mod through;

use std::fmt;

use revolta_common::logging::info;

use crate::{CheckId, CustomCheck, EventId, PropertyResult, Witness};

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
pub(crate) struct Outcome {
    pub(crate) shown: usize,
    pub(crate) broken: Vec<(EventId, Option<EventId>)>,
}

impl Outcome {
    pub(crate) fn record(&mut self, holds: bool, first: EventId, second: Option<EventId>) {
        if holds {
            self.shown += 1;
        } else {
            self.broken.push((first, second));
        }
    }
}

pub(super) fn log_check(id: CheckId, check: &CustomCheck) {
    info!(
        "[graph] check {}: {} ({})",
        id.0,
        check.name,
        check.builtin.name()
    );
}
