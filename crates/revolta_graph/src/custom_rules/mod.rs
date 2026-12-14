//! The custom checks: the builtins a producer registers with [`crate::GraphBuilder::add_check`]
//! and binds to its events with [`crate::GraphBuilder::label`], one algorithm per module. A
//! check reads its labeled events and an extracted order, never an instruction.
//!
//! | Builtin                 | Module      | Order     | Stage                       |
//! |-------------------------|-------------|-----------|-----------------------------|
//! | `ORDERED(k)`            | [`ordered`] | memory    | [`crate::Property::Rules`]    |
//! | `BEFORE(k1, k2)`        | [`before`]  | memory    | [`crate::Property::Rules`]    |
//! | `BETWEEN(ks, ke, kd)`   | [`between`] | memory    | [`crate::Property::Rules`]    |
//! | `THROUGH(k1, kvia, k2)` | [`through`] | memory    | [`crate::Property::Rules`]    |
//! | `PREFIX(Δr, Δt)`        | [`prefix`]  | execution | [`crate::Property::Prefixes`] |
//!
//! `PREFIX` runs with the barrier checks, on the execution order, by minimum cut ([`flow`]);
//! the other four run on the memory order once the generations are separated.

pub(crate) mod before;
pub(crate) mod between;
pub(crate) mod flow;
pub(crate) mod ordered;
pub(crate) mod prefix;
mod scope;
pub(crate) mod through;

use std::fmt;

use revolta_common::logging::info;

use crate::{CheckId, CustomCheck, EventId, PropertyResult};

/// A registered check that does not hold: `first` and `second` are the events its builtin
/// requires ordered (or, for `THROUGH`, connected through its via keys). `second` is `None`
/// when the event `first` needs is missing: a lifetime's start, or its required end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuleViolation {
    pub check: CheckId,
    pub name: String,
    pub first: EventId,
    pub second: Option<EventId>,
}

impl fmt::Display for RuleViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "check `{}` broken", self.name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuleEvidence {
    pub checks: usize,
    /// Obligations shown: one per event pair, or per pair of an event and a thread or async op.
    pub pairs: usize,
}

pub type RuleResult = PropertyResult<RuleEvidence, RuleViolation>;

/// What one check found: the obligations it showed and the pairs that break it.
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
