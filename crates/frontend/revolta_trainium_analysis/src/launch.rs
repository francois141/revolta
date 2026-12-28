//! `TrainiumAnalysisConfig`: the call `@nki.jit` specializes a kernel to and the ordering policy its
//! event graph is recorded under, read from the NKI keys of a JSON launch file (`revolta verify-race
//! --config FILE`) after `revolta_common::launch::LaunchFile` took the keys every ISA shares.
//!
//! ```json
//! {
//!   "kernel": "attn_fwd",
//!   "shapes": {"q": [128, 128], "k": [128, 128], "v": [128, 128]},
//!   "dtypes": {"q": "bfloat16"},
//!   "constants": {"pool_size": 2, "shape2D": [3, 4], "causal": true, "scale": 0.125},
//!   "contents": {"idx": [0, 2, 1]},
//!   "tile_sizes": {"pmax": 64},
//!   "nc_version": 3,
//!   "write_after_write": "ordered",
//!   "cores": 2,
//!   "trace": {"file": "/repo/src/pkg/kernel.py", "search_path": ["/repo/src"],
//!             "host_stubs": ["torch"]}
//! }
//! ```
//!
//! `trace` runs `file` under CPython (`frontend::trace`) instead of parsing the source, so
//! give it only trusted code. Relative paths in `trace` are written against the kernel file's
//! directory, and without `file` the kernel file itself is traced. `write_after_write` is `OrderingPolicy`'s choice, `unordered`
//! by default. `cores` launches a traced kernel on that many cores, 1 by default.
//!
//! Every key is optional: without `shapes`, the kernel's own `assert param.shape == (...)`
//! statements give its parameters' shapes, so a self-describing kernel needs no launch at all.

use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::eval::{OrderingPolicy, WriteAfterWrite};
use crate::frontend::ast::{Kernel, Scalar};
use crate::frontend::error::ParseError;
use crate::frontend::parse::{
    Constant, KernelCall, NcVersion, TileSizes, asserted_shapes, parse_kernel_for_call,
};
use crate::frontend::trace::{TraceError, Tracer};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainiumAnalysisConfig {
    /// Each tensor parameter's shape; none takes the kernel's asserted shapes.
    pub shapes: Vec<(String, Vec<u64>)>,
    /// `nki.language` dtype names of the parameters the kernel compares or sizes a dtype of.
    pub dtypes: Vec<(String, String)>,
    /// The parameters that are not tensors.
    pub constants: Vec<(String, Argument)>,
    /// Tensor parameters whose elements the call fixes, row-major.
    pub contents: Vec<(String, Vec<i64>)>,
    pub tile_sizes: TileSizes,
    pub nc_version: NcVersion,
    pub policy: OrderingPolicy,
    /// The cores a traced kernel runs on.
    pub cores: NonZeroU32,
    /// How to trace the kernel under CPython; none parses its source.
    pub trace: Option<TraceSource>,
}

/// The file `Tracer::trace` runs, with the roots its imports resolve under and the host-only
/// modules it replaces by stubs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceSource {
    pub file: PathBuf,
    pub search_path: Vec<PathBuf>,
    pub host_stubs: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTraceSource {
    file: Option<PathBuf>,
    #[serde(default)]
    search_path: Vec<PathBuf>,
    #[serde(default)]
    host_stubs: Vec<String>,
}

impl RawTraceSource {
    fn resolve(self, kernel_file: &Path) -> TraceSource {
        let directory = kernel_file.parent().unwrap_or(Path::new(""));
        let file = match self.file {
            Some(file) => directory.join(file),
            None => kernel_file.to_path_buf(),
        };

        TraceSource {
            file,
            search_path: self
                .search_path
                .iter()
                .map(|path| directory.join(path))
                .collect(),
            host_stubs: self.host_stubs,
        }
    }
}

/// Why a config's kernel could not be read.
#[derive(Debug)]
pub enum LoadError {
    Parse(ParseError),
    Trace(TraceError),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(error) => write!(f, "{error}"),
            Self::Trace(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for LoadError {}

/// A kernel argument that is not a tensor, as a launch file writes it.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum Argument {
    Bool(bool),
    Int(i64),
    #[serde(deserialize_with = "number")]
    Float(Scalar),
    Ints(Vec<i64>),
}

fn number<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Scalar, D::Error> {
    let value = f64::deserialize(deserializer)?;
    Scalar::new(value).ok_or_else(|| serde::de::Error::custom("a float argument must be a number"))
}

impl Argument {
    fn constant(&self) -> Constant<'_> {
        match self {
            Argument::Bool(value) => Constant::Bool(*value),
            Argument::Int(value) => Constant::Int(*value),
            Argument::Float(value) => Constant::Float(*value),
            Argument::Ints(values) => Constant::Ints(values),
        }
    }
}

impl Default for TrainiumAnalysisConfig {
    fn default() -> Self {
        Self {
            shapes: Vec::new(),
            dtypes: Vec::new(),
            constants: Vec::new(),
            contents: Vec::new(),
            tile_sizes: TileSizes::HARDWARE,
            nc_version: NcVersion::default(),
            policy: OrderingPolicy::BASELINE,
            cores: NonZeroU32::MIN,
            trace: None,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum RawWriteAfterWrite {
    Unordered,
    Ordered,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawLaunch {
    #[serde(default)]
    shapes: BTreeMap<String, Vec<u64>>,
    #[serde(default)]
    dtypes: BTreeMap<String, String>,
    #[serde(default)]
    constants: BTreeMap<String, Argument>,
    #[serde(default)]
    contents: BTreeMap<String, Vec<i64>>,
    #[serde(default)]
    tile_sizes: BTreeMap<String, u64>,
    nc_version: Option<u32>,
    write_after_write: Option<RawWriteAfterWrite>,
    cores: Option<NonZeroU32>,
    trace: Option<RawTraceSource>,
}

impl TrainiumAnalysisConfig {
    /// The config of a launch file's NKI keys (see the module docs for the format), its graph
    /// recorded under `OrderingPolicy::BASELINE` but for the choice the file makes.
    pub fn from_launch(launch: &Map<String, Value>, kernel_file: &Path) -> Result<Self, String> {
        let raw: RawLaunch =
            serde_json::from_value(Value::Object(launch.clone())).map_err(|e| e.to_string())?;

        let mut tile_sizes = TileSizes::HARDWARE;
        for (member, value) in raw.tile_sizes {
            let size = match member.as_str() {
                "pmax" => &mut tile_sizes.pmax,
                "gemm_stationary_fmax" => &mut tile_sizes.gemm_stationary_fmax,
                "gemm_moving_fmax" => &mut tile_sizes.gemm_moving_fmax,
                "sbuf_fmax_bytes" => &mut tile_sizes.sbuf_fmax_bytes,
                _ => return Err(format!("unknown tile size `{member}`")),
            };
            *size = value;
        }

        let nc_version = match raw.nc_version {
            None => NcVersion::default(),
            Some(2) => NcVersion::Gen2,
            Some(3) => NcVersion::Gen3,
            Some(4) => NcVersion::Gen4,
            Some(other) => return Err(format!("`nc_version` is 2, 3 or 4, not {other}")),
        };

        let write_after_write = match raw.write_after_write {
            None => OrderingPolicy::BASELINE.write_after_write,
            Some(RawWriteAfterWrite::Unordered) => WriteAfterWrite::Unordered,
            Some(RawWriteAfterWrite::Ordered) => WriteAfterWrite::Ordered,
        };

        let cores = raw.cores.unwrap_or(NonZeroU32::MIN);
        if cores > NonZeroU32::MIN && raw.trace.is_none() {
            return Err("`cores` needs `trace`: only a traced kernel runs on several".into());
        }

        Ok(Self {
            shapes: raw.shapes.into_iter().collect(),
            dtypes: raw.dtypes.into_iter().collect(),
            constants: raw.constants.into_iter().collect(),
            contents: raw.contents.into_iter().collect(),
            tile_sizes,
            nc_version,
            policy: OrderingPolicy {
                write_after_write,
                ..OrderingPolicy::BASELINE
            },
            cores,
            trace: raw.trace.map(|trace| trace.resolve(kernel_file)),
        })
    }

    /// Kernel `name` for this config's call: traced from `trace`'s file if there is one, else
    /// parsed from `source`.
    pub fn load(&self, source: &str, name: &str) -> Result<Kernel, LoadError> {
        let Some(trace) = &self.trace else {
            return self.parse(source, name).map_err(LoadError::Parse);
        };
        let stubs: Vec<&str> = trace.host_stubs.iter().map(String::as_str).collect();
        let tracer = Tracer::from_env().stubbing(&stubs);

        self.with_call(&self.shapes, |call| {
            tracer.trace_cores(&trace.file, &trace.search_path, name, call, self.cores)
        })
        .map_err(LoadError::Trace)
    }

    /// Kernel `name` of `source`, parsed for this config's call.
    pub fn parse(&self, source: &str, name: &str) -> Result<Kernel, ParseError> {
        let asserted;
        let shapes = if self.shapes.is_empty() {
            asserted = asserted_shapes(source, name)?;
            &asserted
        } else {
            &self.shapes
        };

        self.with_call(shapes, |call| {
            parse_kernel_for_call(source, &[], name, call)
        })
    }

    /// `read` of the call this config describes, its parameters of the given `shapes`.
    fn with_call<T>(
        &self,
        shapes: &[(String, Vec<u64>)],
        read: impl FnOnce(&KernelCall) -> T,
    ) -> T {
        let shapes: Vec<(&str, &[u64])> = shapes
            .iter()
            .map(|(param, extents)| (param.as_str(), extents.as_slice()))
            .collect();
        let dtypes: Vec<(&str, &str)> = self
            .dtypes
            .iter()
            .map(|(param, dtype)| (param.as_str(), dtype.as_str()))
            .collect();
        let constants: Vec<(&str, Constant)> = self
            .constants
            .iter()
            .map(|(param, argument)| (param.as_str(), argument.constant()))
            .collect();
        let contents: Vec<(&str, &[i64])> = self
            .contents
            .iter()
            .map(|(param, elements)| (param.as_str(), elements.as_slice()))
            .collect();

        read(&KernelCall {
            shapes: &shapes,
            dtypes: &dtypes,
            constants: &constants,
            contents: &contents,
            tile_sizes: self.tile_sizes,
            nc_version: self.nc_version,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_documented_example() {
        let launch: Value = serde_json::from_str(
            r#"{"shapes": {"q": [128, 128]}, "dtypes": {"q": "bfloat16"},
                "constants": {"pool_size": 2, "shape2D": [3, 4], "causal": true, "scale": 0.125},
                "contents": {"idx": [0, 2, 1]}, "tile_sizes": {"pmax": 64}, "nc_version": 4}"#,
        )
        .unwrap();
        let Value::Object(launch) = launch else {
            unreachable!()
        };

        let config = TrainiumAnalysisConfig::from_launch(&launch, Path::new("kernel.py")).unwrap();

        assert_eq!(config.shapes, [("q".to_string(), vec![128, 128])]);
        assert_eq!(
            config.constants,
            [
                ("causal".to_string(), Argument::Bool(true)),
                ("pool_size".to_string(), Argument::Int(2)),
                (
                    "scale".to_string(),
                    Argument::Float(Scalar::new(0.125).unwrap())
                ),
                ("shape2D".to_string(), Argument::Ints(vec![3, 4])),
            ]
        );
        assert_eq!(config.tile_sizes.pmax, 64);
        assert_eq!(config.nc_version, NcVersion::Gen4);

        let error = |text: &str| {
            let Value::Object(launch) = serde_json::from_str(text).unwrap() else {
                unreachable!()
            };
            TrainiumAnalysisConfig::from_launch(&launch, Path::new("kernel.py")).unwrap_err()
        };

        assert!(error(r#"{"block": 1}"#).contains("unknown field `block`"));
        assert!(error(r#"{"tile_sizes": {"fmax": 1}}"#).contains("unknown tile size `fmax`"));
        assert!(error(r#"{"nc_version": 5}"#).contains("`nc_version` is 2, 3 or 4, not 5"));
    }

    #[test]
    fn resolves_trace_paths_against_the_kernel_file() {
        let launch = |text: &str| {
            let Value::Object(launch) = serde_json::from_str(text).unwrap() else {
                unreachable!()
            };
            let config = TrainiumAnalysisConfig::from_launch(&launch, Path::new("cases/k.py"));
            config.unwrap().trace.unwrap()
        };

        assert_eq!(launch(r#"{"trace": {}}"#).file, Path::new("cases/k.py"));
        let trace = launch(r#"{"trace": {"file": "w.py", "search_path": ["src", "/abs"]}}"#);
        assert_eq!(trace.file, Path::new("cases/w.py"));
        assert_eq!(
            trace.search_path,
            [Path::new("cases/src"), Path::new("/abs")]
        );
    }
}
