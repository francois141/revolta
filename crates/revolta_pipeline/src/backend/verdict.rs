//! What a backend established of a kernel's outputs against a spec.

use std::fmt;

use revolta_equivalence::EquivCheckReport;

/// An output element: its array and index.
pub type Element = (String, u64);

/// What the equivalence branch established.
pub type EquivalenceVerdict = Result<Equivalent, NotProved>;

/// `checked` of the `total` written elements compared (a sampled check compares a prefix of
/// each array), each proved equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Equivalent {
    pub checked: u64,
    pub total: u64,
}

/// Why outputs are not proved equal.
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

impl From<&EquivCheckReport> for Equivalent {
    fn from(report: &EquivCheckReport) -> Self {
        Equivalent {
            checked: report.elements_checked,
            total: report.elements_total,
        }
    }
}

impl fmt::Display for Equivalent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Equivalent { checked, total } = self;

        match checked == total {
            true => write!(f, "all {total} compared elements proved equivalent"),
            false => write!(
                f,
                "{checked} of {total} elements compared (sampled), each proved equivalent"
            ),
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
                first(elements)
            ),
            Self::Unproven { elements } => write!(
                f,
                "{} element(s) not proved equivalent and not refuted{}",
                elements.len(),
                first(elements)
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
                first_index(array, unwritten),
                unexpected.len(),
                first_index(array, unexpected)
            ),
        }
    }
}

fn first(elements: &[Element]) -> String {
    elements.first().map_or(String::new(), |(array, index)| {
        format!(", first {array}[{index}]")
    })
}

fn first_index(array: &str, indices: &[u64]) -> String {
    indices
        .first()
        .map_or(String::new(), |index| format!(", first {array}[{index}]"))
}
