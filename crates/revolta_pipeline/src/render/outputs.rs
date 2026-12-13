//! A run's written outputs, array by array.

use std::fmt;

use revolta_expr::SymbolicOutputs;

/// How many elements of each output array a wrapper shows unless told otherwise.
pub const DEFAULT_OUTPUTS_SHOWN: u64 = 8;

/// A run's outputs: each array's element count and its first `limit` elements, or why the run
/// has none.
pub struct OutputsRendering<'a> {
    outputs: Result<&'a SymbolicOutputs, &'a str>,
    limit: u64,
}

impl<'a> OutputsRendering<'a> {
    /// `outputs`, the first `limit` elements of each array.
    pub fn new(outputs: &'a Result<SymbolicOutputs, String>, limit: u64) -> Self {
        OutputsRendering {
            outputs: outputs.as_ref().map_err(String::as_str),
            limit,
        }
    }
}

impl fmt::Display for OutputsRendering<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let written = match self.outputs {
            Ok(written) if written.outputs.is_empty() => return write!(f, "  no outputs written"),
            Ok(written) => written,
            Err(why) => return write!(f, "  no outputs: {why}"),
        };

        let arrays = written.outputs.iter().enumerate();
        for (position, (name, elements)) in arrays {
            if position > 0 {
                writeln!(f)?;
            }
            write!(
                f,
                "  output '{name}': {} element(s) written",
                elements.len()
            )?;

            for &(index, expr) in elements.iter().take(self.limit as usize) {
                let expr = written.arena.display_expr(expr);
                write!(f, "\n    {name}[{index}] = {expr}")?;
            }

            let unshown = (elements.len() as u64).saturating_sub(self.limit);
            if unshown > 0 {
                write!(f, "\n    ... ({unshown} more)")?;
            }
        }
        Ok(())
    }
}
