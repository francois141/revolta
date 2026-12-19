use std::fmt;

use crate::custom_rules::RuleResult;
use crate::custom_rules::prefix::PrefixResult;
use crate::race_check::conflict::{Race, RaceResult};
use crate::synchronization_check::separation::SeparationResult;
use crate::{
    BlockedThread, EventId, PrefixViolation, Property, RuleViolation, Terminal, Unresolved,
    Unseparated, Verdict,
};

// =================================================================
// Report types
// =================================================================

#[derive(Debug, Clone)]
pub struct GraphReport {
    pub terminal: Terminal,
    pub separation: SeparationResult,
    pub prefixes: PrefixResult,
    pub conflicts: RaceResult,
    pub rules: RuleResult,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Deadlock {
    pub blocked: Vec<BlockedThread>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphConclusion {
    /// The trace completed and every stage passed.
    Verified,
    /// A failure or deadlock takes precedence over unresolved checks.
    Rejected,
    /// An aborted trace is inconclusive even when every stage passed.
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    pub text: String,
    pub events: Vec<EventId>,
}

// =================================================================
// Display formatting
// =================================================================

impl fmt::Display for Finding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

impl fmt::Display for Deadlock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the trace deadlocked with {} blocked thread(s)",
            self.blocked.len()
        )
    }
}

// =================================================================
// Findings
// =================================================================

impl Finding {
    fn new(text: String, mut events: Vec<EventId>) -> Self {
        let mut seen = std::collections::HashSet::new();
        events.retain(|e| seen.insert(*e));

        Self { text, events }
    }
}

impl From<&Unseparated> for Finding {
    fn from(violation: &Unseparated) -> Self {
        let event = match *violation {
            Unseparated::StartsEarly { operation, .. } => operation,
            Unseparated::WaitsLate { wait, .. } => wait,
        };

        Self::new(violation.to_string(), vec![event])
    }
}

impl From<&PrefixViolation> for Finding {
    fn from(violation: &PrefixViolation) -> Self {
        let events = match violation {
            PrefixViolation::Unbalanced { .. } => Vec::new(),
            PrefixViolation::Premature {
                applied, pending, ..
            } => applied.iter().copied().chain(*pending).collect(),
        };

        Self::new(violation.to_string(), events)
    }
}

impl From<&Race> for Finding {
    fn from(race: &Race) -> Self {
        Self::new(race.to_string(), vec![race.earlier, race.later])
    }
}

impl From<&RuleViolation> for Finding {
    fn from(violation: &RuleViolation) -> Self {
        let events = std::iter::once(violation.first)
            .chain(violation.second)
            .collect();

        Self::new(violation.to_string(), events)
    }
}

impl From<&Unresolved> for Finding {
    fn from(unresolved: &Unresolved) -> Self {
        let text = match unresolved.events.as_slice() {
            [] => unresolved.reason.clone(),
            [e] => format!("event {}: {}", e.0, unresolved.reason),
            events => {
                let events: Vec<String> = events.iter().map(|e| e.0.to_string()).collect();
                format!("events {}: {}", events.join(", "), unresolved.reason)
            }
        };

        Self::new(text, unresolved.events.clone())
    }
}

// =================================================================
// Graph verdicts and conclusions
// =================================================================

impl GraphConclusion {
    pub fn verdict(self) -> Verdict {
        match self {
            Self::Verified => Verdict::Pass,
            Self::Rejected => Verdict::Fail,
            Self::Unknown => Verdict::Unknown,
        }
    }
}

impl GraphReport {
    pub fn verdict(&self, property: Property) -> Verdict {
        match property {
            Property::Separation => self.separation.verdict(),
            Property::Prefixes => self.prefixes.verdict(),
            Property::Conflicts => self.conflicts.verdict(),
            Property::Rules => self.rules.verdict(),
        }
    }

    pub fn deadlock(&self) -> Option<Deadlock> {
        match &self.terminal {
            Terminal::Stuck { blocked } if !blocked.is_empty() => Some(Deadlock {
                blocked: blocked.clone(),
            }),
            _ => None,
        }
    }

    pub fn conclusion(&self) -> GraphConclusion {
        let mut conclusion = match &self.terminal {
            Terminal::Completed => GraphConclusion::Verified,
            Terminal::Stuck { blocked } if !blocked.is_empty() => return GraphConclusion::Rejected,
            Terminal::Stuck { .. } | Terminal::Aborted { .. } => GraphConclusion::Unknown,
        };

        for property in Property::ALL {
            match self.verdict(property) {
                Verdict::Pass => {}
                Verdict::Fail => return GraphConclusion::Rejected,
                Verdict::Unknown => conclusion = GraphConclusion::Unknown,
            }
        }

        conclusion
    }
}
