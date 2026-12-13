//! The text every wrapper shows of a result, in the kernel's own terms. A wrapper only decides
//! where the text goes.

mod graph;
mod outputs;
mod solution;

pub use graph::{GraphRendering, ListedChecks};
pub use outputs::{DEFAULT_OUTPUTS_SHOWN, OutputsRendering};
pub use solution::CanonicalReport;
