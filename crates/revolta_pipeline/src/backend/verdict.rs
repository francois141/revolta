//! Symbolic equivalence verdicts.

use std::fmt;

use revolta_equivalence::{EquivCheckReport, EquivOutcome};

/// An output element, identified by array name and flat index.
pub type Element = (String, u64);

pub type EquivalenceVerdict = Result<Equivalent, NotProved>;

/// Counts of proved elements (`checked` is smaller than `total` when sampling).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Equivalent {
    pub checked: u64,
    pub total: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotProved {
    Refuted {
        elements: Vec<Element>,
    },
    Unproven {
        elements: Vec<Element>,
    },
    Failed {
        reason: String,
    },
    IndexSetMismatch {
        array: String,
        unwritten: Vec<u64>,
        unexpected: Vec<u64>,
    },
}

impl Equivalent {
    pub(crate) fn from_verified_report(report: &EquivCheckReport) -> Self {
        debug_assert!(matches!(report.outcome, EquivOutcome::Equivalent));
        Equivalent {
            checked: report.elements_checked,
            total: report.elements_total,
        }
    }
}

impl fmt::Display for Equivalent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Equivalent { checked, total } = self;

        if checked == total {
            write!(f, "all {total} compared elements proved equivalent")
        } else {
            write!(
                f,
                "{checked} of {total} elements compared (sampled), each proved equivalent"
            )
        }
    }
}

impl fmt::Display for NotProved {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refuted { elements } => write!(
                f,
                "{} element(s) refuted by a numeric counterexample{}",
                elements.len(),
                format_first_element(elements.first().map(|(a, i)| (a.as_str(), *i)))
            ),
            Self::Unproven { elements } => write!(
                f,
                "{} element(s) not proved equivalent and not refuted{}",
                elements.len(),
                format_first_element(elements.first().map(|(a, i)| (a.as_str(), *i)))
            ),
            Self::Failed { reason } => write!(f, "not decided: {reason}"),
            Self::IndexSetMismatch {
                array,
                unwritten,
                unexpected,
            } => write!(
                f,
                "{array} does not have the same set of indices ({} never written{}, \
                 {} written outside it{})",
                unwritten.len(),
                format_first_element(unwritten.first().map(|&i| (array.as_str(), i))),
                unexpected.len(),
                format_first_element(unexpected.first().map(|&i| (array.as_str(), i)))
            ),
        }
    }
}

fn format_first_element(element: Option<(&str, u64)>) -> String {
    element.map_or(String::new(), |(array, index)| {
        format!(", first {array}[{index}]")
    })
}
