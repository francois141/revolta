use std::fmt;

use crate::custom_rules::RuleResult;
use crate::custom_rules::prefix::PrefixResult;
use crate::race_check::conflict::{Race, RaceResult};
use crate::synchronization_check::separation::SeparationResult;
use crate::{
    BlockedThread, EventId, PrefixViolation, Property, PropertyResult, RuleViolation, Terminal,
    Unresolved, Unseparated, Verdict,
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
pub struct PropertySummary {
    pub property: Property,
    pub verdict: Verdict,
    pub findings: Vec<Finding>,
    pub evidence: Option<String>,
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

impl fmt::Display for PropertySummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.property.name();

        match (self.verdict, self.findings.as_slice()) {
            (Verdict::Pass, _) => write!(f, "{name} passed"),
            (Verdict::Fail, []) => write!(f, "{name} failed"),
            (Verdict::Fail, [first, ..]) => write!(f, "{name} failed: {first}"),
            (Verdict::Unknown, []) => write!(f, "{name}: unknown"),
            (Verdict::Unknown, [only]) => write!(f, "{name}: {only}"),
            (Verdict::Unknown, [first, rest @ ..]) => {
                write!(f, "{name}: {first} (and {} more)", rest.len())
            }
        }
    }
}

// =================================================================
// Violation witnesses
// =================================================================

trait Witness: fmt::Display {
    fn events(&self) -> Vec<EventId>;
}

impl Witness for Unseparated {
    fn events(&self) -> Vec<EventId> {
        match *self {
            Unseparated::StartsEarly { operation, .. } => vec![operation],
            Unseparated::WaitsLate { wait, .. } => vec![wait],
        }
    }
}

impl Witness for PrefixViolation {
    fn events(&self) -> Vec<EventId> {
        match self {
            PrefixViolation::Unbalanced { .. } => Vec::new(),
            PrefixViolation::Premature {
                applied, pending, ..
            } => applied.iter().copied().chain(*pending).collect(),
        }
    }
}

impl Witness for Race {
    fn events(&self) -> Vec<EventId> {
        vec![self.earlier, self.later]
    }
}

impl Witness for RuleViolation {
    fn events(&self) -> Vec<EventId> {
        std::iter::once(self.first).chain(self.second).collect()
    }
}

// =================================================================
// Findings and property summaries
// =================================================================

fn finding(text: String, mut events: Vec<EventId>) -> Finding {
    let mut seen = std::collections::HashSet::new();
    events.retain(|e| seen.insert(*e));
    Finding { text, events }
}

fn summarize<E: fmt::Debug, V: Witness>(
    property: Property,
    result: &PropertyResult<E, V>,
) -> PropertySummary {
    let (evidence, findings) = match result {
        PropertyResult::Pass(e) => (Some(format!("{e:?}")), Vec::new()),
        PropertyResult::Fail(v) => (
            None,
            v.iter()
                .map(|v| finding(v.to_string(), v.events()))
                .collect(),
        ),
        PropertyResult::Unknown(u) => (
            None,
            u.iter()
                .map(|u| finding(render_unresolved(u), u.events.clone()))
                .collect(),
        ),
    };
    PropertySummary {
        property,
        verdict: result.verdict(),
        findings,
        evidence,
    }
}

fn render_unresolved(u: &Unresolved) -> String {
    match u.events.as_slice() {
        [] => u.reason.clone(),
        [e] => format!("event {}: {}", e.0, u.reason),
        events => {
            let events: Vec<String> = events.iter().map(|e| e.0.to_string()).collect();
            format!("events {}: {}", events.join(", "), u.reason)
        }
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
    pub fn summary(&self, property: Property) -> PropertySummary {
        match property {
            Property::Separation => summarize(property, &self.separation),
            Property::Prefixes => summarize(property, &self.prefixes),
            Property::Conflicts => summarize(property, &self.conflicts),
            Property::Rules => summarize(property, &self.rules),
        }
    }

    pub fn summaries(&self) -> Vec<PropertySummary> {
        Property::ALL.iter().map(|&p| self.summary(p)).collect()
    }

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
