//! Equivalence checking of symbolic-execution outputs: the canonicalizer
//! (`canon`, wrapped by `equiv`), the f64 oracle (`numeric`), per-element
//! output checking (`check`), solved once per group of elements equal up to a renaming of
//! their atoms (`shape`), and the `.vcdump` format (`vc_dump`).

pub mod check;
pub mod equiv;
pub mod vc_dump;

mod canon;
mod numeric;
mod shape;

pub use canon::{CanonError, CoeffError};
pub use check::{
    Element, EquivCheckError, EquivCheckOptions, EquivCheckReport, EquivCoverage, EquivOutcome,
    Inequivalence, check_output_equivalence, check_presampled_output_equivalence,
    format_first_element,
};
pub use equiv::EquivSession;
pub use vc_dump::VcDump;
