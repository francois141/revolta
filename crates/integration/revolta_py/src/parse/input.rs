//! Parse kernel, launch, and spec inputs.

use std::collections::HashMap;
use std::path::PathBuf;

use log::LevelFilter;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use revolta_pipeline::{KernelInput, LaunchSource, SpecInput, SpecSource};

use crate::error::revolta_error;

/// Kernel launch configuration: either a JSON file path or a Python dict.
#[derive(FromPyObject)]
pub(crate) enum LaunchArg {
    Path(PathBuf),
    Dict(Py<PyDict>),
}

pub(crate) fn set_log_level(log_level: &str) -> PyResult<()> {
    let filter = log_level.parse::<LevelFilter>().map_err(revolta_error)?;
    log::set_max_level(filter);
    Ok(())
}

pub(crate) fn parse_kernel_input(
    py: Python<'_>,
    path: PathBuf,
    kernel: Option<String>,
    config: Option<LaunchArg>,
) -> PyResult<KernelInput> {
    let launch = match config {
        None => LaunchSource::None,
        Some(LaunchArg::Path(launch_path)) => LaunchSource::File(launch_path),
        Some(LaunchArg::Dict(dict)) => {
            let json = py.import("json")?.call_method1("dumps", (dict.bind(py),))?;
            LaunchSource::Json(json.extract()?)
        }
    };

    Ok(KernelInput {
        path,
        kernel,
        launch,
    })
}

pub(crate) fn parse_spec_input(spec: String, dims: Option<HashMap<String, u64>>) -> SpecInput {
    SpecInput {
        source: SpecSource::PathOrText(spec),
        dims: dims.unwrap_or_default(),
    }
}
