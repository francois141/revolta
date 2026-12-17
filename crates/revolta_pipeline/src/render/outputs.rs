//! Format symbolic output arrays produced by a kernel run.

use std::fmt::{self, Write};

use revolta_expr::SymbolicOutputs;

use crate::result::AnalyzedKernel;

pub const DEFAULT_OUTPUTS_SHOWN: u64 = 8;

impl AnalyzedKernel {
    pub fn format_outputs(&self, max_elements_per_array: u64) -> String {
        let mut out = String::new();
        write_outputs(&mut out, &self.outputs, max_elements_per_array)
            .expect("infallible String formatting");
        out
    }
}

fn write_outputs(
    out: &mut impl Write,
    outputs: &Result<SymbolicOutputs, String>,
    limit: u64,
) -> fmt::Result {
    let symbolic_outputs = match outputs {
        Ok(symbolic) if symbolic.outputs.is_empty() => return write!(out, "  no outputs written"),
        Ok(symbolic) => symbolic,
        Err(reason) => return write!(out, "  no outputs: {reason}"),
    };

    for (array_idx, (array_name, elements)) in symbolic_outputs.outputs.iter().enumerate() {
        if array_idx > 0 {
            writeln!(out)?;
        }
        write!(
            out,
            "  output '{array_name}': {} element(s) written",
            elements.len()
        )?;

        for &(index, expr) in elements.iter().take(limit as usize) {
            let expr_text = symbolic_outputs.arena.display_expr(expr);
            write!(out, "\n    {array_name}[{index}] = {expr_text}")?;
        }

        let hidden_count = (elements.len() as u64).saturating_sub(limit);
        if hidden_count > 0 {
            write!(out, "\n    ... ({hidden_count} more)")?;
        }
    }
    Ok(())
}
