//! Expression output: a run's outputs as `.vexpr` text.

use std::path::Path;

use revolta_expr::SymbolicOutputs;

pub(crate) fn write_exprs(path: &Path, exprs: &SymbolicOutputs) -> std::io::Result<()> {
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    revolta_expr::text::write_text(&mut out, exprs)?;
    std::io::Write::flush(&mut out)
}
