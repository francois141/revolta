//! The launch a Python call gives: a `dict` of a launch file's keys, or a launch file's path.

use std::path::PathBuf;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use revolta_pipeline::LaunchSource;

use crate::error::RevoltaError;

/// `config` as a launch: a `dict` of a launch file's keys (as JSON), or the path of a launch
/// file; `None` is the empty launch an NKI kernel stating its shapes in `assert`s needs.
pub(crate) fn launch_source(
    py: Python<'_>,
    config: Option<&Bound<'_, PyAny>>,
) -> PyResult<LaunchSource> {
    let Some(config) = config else {
        return Ok(LaunchSource::None);
    };

    if let Ok(dict) = config.cast::<PyDict>() {
        let json = py.import("json")?.call_method1("dumps", (dict,))?;
        return Ok(LaunchSource::Json(json.extract()?));
    }

    let path: PathBuf = py
        .import("os")?
        .call_method1("fspath", (config,))
        .and_then(|path| path.extract())
        .map_err(|_| {
            RevoltaError::new_err(
                "config is a dict of a launch file's keys, or a launch file's path",
            )
        })?;

    Ok(LaunchSource::File(path))
}
