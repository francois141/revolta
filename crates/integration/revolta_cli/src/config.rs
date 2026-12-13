//! The launch file shared by `verify-race` and `verify-kernel`.

use std::path::PathBuf;

use clap::Args;
use revolta_pipeline::LaunchSource;

/// Launch configuration shared by `verify-race` and `verify-kernel` (flattened into each, so
/// they cannot drift apart).
#[derive(Args)]
pub(crate) struct LaunchArgs {
    /// JSON launch file: the kernel to run, the spec to check it against and the ISA's launch
    /// (block, grid, arrays and params for PTX and AMD, the call's shapes for NKI; see
    /// `revolta_common::launch` and each analysis crate's `launch` docs). An NKI kernel
    /// stating its shapes in `assert`s needs none.
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,
}

pub(crate) fn parse_u64_value(s: &str) -> Result<u64, String> {
    if let Some(hex) = s.strip_prefix("0x") {
        u64::from_str_radix(hex, 16).map_err(|e| e.to_string())
    } else {
        s.parse()
            .map_err(|e: std::num::ParseIntError| e.to_string())
    }
}

pub(crate) fn launch_source(launch: &LaunchArgs) -> LaunchSource {
    match &launch.config {
        Some(path) => LaunchSource::File(path.clone()),
        None => LaunchSource::None,
    }
}
