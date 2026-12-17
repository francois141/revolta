//! Shared text formatting for verification reports.

mod graph;
mod outputs;
mod solution;

pub use graph::{ListedChecks, format_graph};
pub use outputs::{DEFAULT_OUTPUTS_SHOWN, format_outputs};
pub use solution::format_canonical_report;
