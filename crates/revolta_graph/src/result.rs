use crate::EventId;

// =================================================================
// Verdicts
// =================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Verdict {
    Pass,
    Fail,
    Unknown,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        match self {
            Verdict::Pass => "PASS",
            Verdict::Fail => "FAIL",
            Verdict::Unknown => "UNKNOWN",
        }
    }
}

// =================================================================
// Unresolved findings
// =================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unresolved {
    pub events: Vec<EventId>,
    pub reason: String,
}

impl Unresolved {
    pub fn at(event: EventId, reason: impl Into<String>) -> Self {
        Unresolved {
            events: vec![event],
            reason: reason.into(),
        }
    }

    pub fn between(earlier: EventId, later: EventId, reason: impl Into<String>) -> Self {
        Unresolved {
            events: vec![earlier, later],
            reason: reason.into(),
        }
    }

    pub fn global(reason: impl Into<String>) -> Self {
        Unresolved {
            events: Vec::new(),
            reason: reason.into(),
        }
    }
}

// =================================================================
// Property results
// =================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PropertyResult<E, V> {
    Pass(E),
    Fail(Vec<V>),
    Unknown(Vec<Unresolved>),
}

impl<E, V> PropertyResult<E, V> {
    pub fn verdict(&self) -> Verdict {
        match self {
            PropertyResult::Pass(_) => Verdict::Pass,
            PropertyResult::Fail(_) => Verdict::Fail,
            PropertyResult::Unknown(_) => Verdict::Unknown,
        }
    }

    pub fn violations(&self) -> &[V] {
        match self {
            PropertyResult::Fail(v) => v,
            _ => &[],
        }
    }

    pub fn unresolved(&self) -> &[Unresolved] {
        match self {
            PropertyResult::Unknown(u) => u,
            _ => &[],
        }
    }

    pub fn from_findings(evidence: E, violations: Vec<V>, unresolved: Vec<Unresolved>) -> Self {
        if !violations.is_empty() {
            PropertyResult::Fail(violations)
        } else if !unresolved.is_empty() {
            PropertyResult::Unknown(unresolved)
        } else {
            PropertyResult::Pass(evidence)
        }
    }
}

// =================================================================
// Properties and algorithms
// =================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Property {
    Separation,
    Prefixes,
    Conflicts,
    Rules,
}

impl Property {
    pub const ALL: [Property; 4] = [
        Property::Separation,
        Property::Prefixes,
        Property::Conflicts,
        Property::Rules,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Property::Separation => "generation separation",
            Property::Prefixes => "barrier prefixes",
            Property::Conflicts => "data races",
            Property::Rules => "custom checks",
        }
    }

    pub fn algorithm(self) -> &'static str {
        match self {
            Property::Separation => "Weft STARTSEARLY/WAITSLATE",
            Property::Prefixes => "minimum cut",
            Property::Conflicts => "happens-before closure",
            Property::Rules => "happens-before closure",
        }
    }
}
