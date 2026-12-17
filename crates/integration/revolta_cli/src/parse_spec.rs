//! Parse `--spec` and `--dim NAME=VALUE` CLI flags into a `SpecInput`.

use std::collections::HashMap;

use revolta_pipeline::{SpecInput, SpecSource};

pub(crate) fn parse_spec_input(
    spec: Option<&str>,
    raw_dims: &[String],
) -> Result<SpecInput, String> {
    let dims: HashMap<String, u64> = raw_dims
        .iter()
        .map(|s| parse_dim(s))
        .collect::<Result<_, _>>()?;
    let source = match spec {
        Some(argument) => SpecSource::SpecTextOrFilePath(argument.to_string()),
        None => SpecSource::FromLaunchFile,
    };
    Ok(SpecInput { source, dims })
}

fn parse_dim(raw_dim: &str) -> Result<(String, u64), String> {
    let (name, raw_value) = raw_dim
        .split_once('=')
        .ok_or_else(|| format!("invalid --dim (expected NAME=VALUE): {raw_dim}"))?;

    let value = if let Some(hex) = raw_value
        .strip_prefix("0x")
        .or_else(|| raw_value.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).map_err(|err| err.to_string())?
    } else {
        raw_value.parse::<u64>().map_err(|err| err.to_string())?
    };

    Ok((name.to_string(), value))
}
