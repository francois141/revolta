//! `TrainiumAnalysisConfig`: the call `@nki.jit` specializes a kernel to and the ordering policy its
//! event graph is recorded under, read from the NKI keys of a JSON launch file (`revolta verify-race
//! --config FILE`) after `revolta_common::launch::LaunchFile` took the keys every ISA shares.
//!
//! ```json
//! {
//!   "kernel": "attn_fwd",
//!   "shapes": {"q": [128, 128], "k": [128, 128], "v": [128, 128]},
//!   "dtypes": {"q": "bfloat16"},
//!   "constants": {"pool_size": 2, "shape2D": [3, 4], "causal": true},
//!   "contents": {"idx": [0, 2, 1]},
//!   "tile_sizes": {"pmax": 64},
//!   "nc_version": 3
//! }
//! ```
//!
//! Every key is optional: without `shapes`, the kernel's own `assert param.shape == (...)`
//! statements give its parameters' shapes, so a self-describing kernel needs no launch at all.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::eval::OrderingPolicy;
use crate::frontend::ast::{Kernel, Partitions};
use crate::frontend::trace::{TraceError, Tracer};

/// The values a kernel reads from `nl.tile_size`. `Default` is the hardware's limits, as
/// NKI defines them; smaller ones run a tiled kernel's loops on small inputs, the kernel
/// tiled exactly as at full size but with smaller tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct TileSizes {
    /// `nl.tile_size.pmax`: a tile's partitions.
    pub pmax: u64,
    /// `nl.tile_size.gemm_stationary_fmax`: a matmul's stationary free size.
    pub gemm_stationary_fmax: u64,
    /// `nl.tile_size.gemm_moving_fmax`: a matmul's moving free size.
    pub gemm_moving_fmax: u64,
    /// `nl.tile_size.sbuf_fmax_bytes`: a tile's largest SBUF free size in bytes, which
    /// bounds where `address=` may place an SBUF tile.
    pub sbuf_fmax_bytes: u64,
}

impl Default for TileSizes {
    fn default() -> Self {
        Self::HARDWARE
    }
}

impl TileSizes {
    /// The hardware's limits, as NKI defines them.
    pub const HARDWARE: Self = Self {
        pmax: Partitions::MAX as u64,
        gemm_stationary_fmax: 128,
        gemm_moving_fmax: 512,
        // A tile's largest SBUF free size in bytes, a whole partition: Trn2's 24 MiB
        // over 128 partitions. The docs state no value; v10 reads it to bound its allocator.
        sbuf_fmax_bytes: 192 * 1024,
    };
}

/// What `@nki.jit` specializes a kernel to: each tensor parameter's shape, the dtypes
/// of any the kernel compares or sizes a dtype of, its other parameters' values, and
/// the `nl.tile_size` it reads.
#[derive(Debug, Clone, Copy)]
pub struct KernelCall<'a> {
    pub shapes: &'a [(&'a str, &'a [u64])],
    /// `nki.language` dtype names, e.g. `("q", "bfloat16")`.
    pub dtypes: &'a [(&'a str, &'a str)],
    /// The parameters that are not tensors, e.g. `("pool_size", Constant::Int(2))`;
    /// one the call gives no value or shape takes its default.
    pub constants: &'a [(&'a str, Constant<'a>)],
    /// Tensor parameters whose elements the call gives, row-major, e.g. an index
    /// tensor's offsets, which must be concrete to address another tensor.
    pub contents: &'a [(&'a str, &'a [u64])],
    pub tile_sizes: TileSizes,
    /// What `nisa.get_nc_version()` returns.
    pub nc_version: NcVersion,
}

/// A NeuronCore generation, as `nisa.nc_version` names it: gen3 is Trn2's, gen4 Trn3's.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum NcVersion {
    Gen2,
    /// Trn2's, whose memory sizes `TileSizes::HARDWARE` and the PSUM bound are.
    #[default]
    Gen3,
    Gen4,
}

impl NcVersion {
    /// The `n` of `nc_version.gen<n>`.
    pub fn generation(self) -> u32 {
        match self {
            Self::Gen2 => 2,
            Self::Gen3 => 3,
            Self::Gen4 => 4,
        }
    }
}

/// A kernel argument that is not a tensor, a Python value the kernel computes with.
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(untagged)]
pub enum Constant<'a> {
    Int(i64),
    /// A tuple of integers, e.g. `(3, 4)`.
    Ints(&'a [i64]),
    Bool(bool),
}

impl<'a> KernelCall<'a> {
    /// A call with `shapes`, no dtypes and the hardware's tile sizes.
    pub fn new(shapes: &'a [(&'a str, &'a [u64])]) -> Self {
        Self {
            shapes,
            dtypes: &[],
            constants: &[],
            contents: &[],
            tile_sizes: TileSizes::default(),
            nc_version: NcVersion::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainiumAnalysisConfig {
    /// Each tensor parameter's shape; none takes the kernel's asserted shapes.
    pub shapes: Vec<(String, Vec<u64>)>,
    /// `nki.language` dtype names of the parameters the kernel compares or sizes a dtype of.
    pub dtypes: Vec<(String, String)>,
    /// The parameters that are not tensors.
    pub constants: Vec<(String, Argument)>,
    /// Tensor parameters whose elements the call fixes, row-major.
    pub contents: Vec<(String, Vec<u64>)>,
    pub tile_sizes: TileSizes,
    pub nc_version: NcVersion,
    pub policy: OrderingPolicy,
}

/// A kernel argument that is not a tensor, as a launch file writes it.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum Argument {
    Bool(bool),
    Int(i64),
    Ints(Vec<i64>),
}

impl Argument {
    fn constant(&self) -> Constant<'_> {
        match self {
            Argument::Bool(value) => Constant::Bool(*value),
            Argument::Int(value) => Constant::Int(*value),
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
        }
    }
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
    contents: BTreeMap<String, Vec<u64>>,
    #[serde(default)]
    tile_sizes: BTreeMap<String, u64>,
    nc_version: Option<u32>,
}

impl TrainiumAnalysisConfig {
    /// The config of a launch file's NKI keys (see the module docs for the format), its graph
    /// recorded under `OrderingPolicy::BASELINE`.
    pub fn from_launch(launch: &Map<String, Value>) -> Result<Self, String> {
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

        Ok(Self {
            shapes: raw.shapes.into_iter().collect(),
            dtypes: raw.dtypes.into_iter().collect(),
            constants: raw.constants.into_iter().collect(),
            contents: raw.contents.into_iter().collect(),
            tile_sizes,
            nc_version,
            policy: OrderingPolicy::BASELINE,
        })
    }

    /// Trace a trusted Python source file, defaulting to its only `@nki.jit` function.
    pub fn trace(
        &self,
        file: &Path,
        source: &str,
        name: Option<&str>,
    ) -> Result<Kernel, TraceError> {
        let shapes: Vec<(&str, &[u64])> = self
            .shapes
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
        let contents: Vec<(&str, &[u64])> = self
            .contents
            .iter()
            .map(|(param, elements)| (param.as_str(), elements.as_slice()))
            .collect();

        let call = KernelCall {
            shapes: &shapes,
            dtypes: &dtypes,
            constants: &constants,
            contents: &contents,
            tile_sizes: self.tile_sizes,
            nc_version: self.nc_version,
        };

        Tracer::from_env().trace_source(file, source, name, &call)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_documented_example() {
        let launch: Value = serde_json::from_str(
            r#"{"shapes": {"q": [128, 128]}, "dtypes": {"q": "bfloat16"},
                "constants": {"pool_size": 2, "shape2D": [3, 4], "causal": true},
                "contents": {"idx": [0, 2, 1]}, "tile_sizes": {"pmax": 64}, "nc_version": 4}"#,
        )
        .unwrap();
        let Value::Object(launch) = launch else {
            unreachable!()
        };

        let config = TrainiumAnalysisConfig::from_launch(&launch).unwrap();

        assert_eq!(config.shapes, [("q".to_string(), vec![128, 128])]);
        assert_eq!(
            config.constants,
            [
                ("causal".to_string(), Argument::Bool(true)),
                ("pool_size".to_string(), Argument::Int(2)),
                ("shape2D".to_string(), Argument::Ints(vec![3, 4])),
            ]
        );
        assert_eq!(config.tile_sizes.pmax, 64);
        assert_eq!(config.nc_version, NcVersion::Gen4);

        let error = |text: &str| {
            let Value::Object(launch) = serde_json::from_str(text).unwrap() else {
                unreachable!()
            };
            TrainiumAnalysisConfig::from_launch(&launch).unwrap_err()
        };

        assert!(error(r#"{"block": 1}"#).contains("unknown field `block`"));
        assert!(error(r#"{"tile_sizes": {"fmax": 1}}"#).contains("unknown tile size `fmax`"));
        assert!(error(r#"{"nc_version": 5}"#).contains("`nc_version` is 2, 3 or 4, not 5"));
    }
}
