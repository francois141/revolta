//! Spec dimension values.

use std::collections::HashMap;
use std::process::ExitCode;

use crate::config::parse_u64_value;

/// Parse "NAME=VALUE" (hex with a 0x prefix, via `parse_u64_value`).
fn parse_dim(s: &str) -> Result<(String, u64), String> {
    let (name, value) = s
        .split_once('=')
        .ok_or_else(|| format!("invalid --dim (expected NAME=VALUE): {}", s))?;
    Ok((name.to_string(), parse_u64_value(value)?))
}

/// The `--dim` values, by dim name.
pub(crate) fn dim_values(dims: &[String]) -> Result<HashMap<String, u64>, ExitCode> {
    dims.iter()
        .map(|d| {
            parse_dim(d).map_err(|e| {
                eprintln!("error: {}", e);
                ExitCode::FAILURE
            })
        })
        .collect()
}
