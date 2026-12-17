//! Load kernel, launch configuration, and specification inputs.

use std::collections::HashMap;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use revolta_common::launch::LaunchFile;

use crate::error::PipelineError;

#[derive(Debug, Clone)]
pub struct KernelInput {
    /// Kernel file path (e.g., `.ptx` for NVIDIA, `.s` for AMD, or `.py` for Trainium).
    pub kernel_path: PathBuf,

    /// Kernel name to run. If omitted, uses the launch file's `kernel` field or the default.
    pub kernel_name: Option<String>,

    pub launch_source: LaunchSource,
}

#[derive(Debug, Clone, Default)]
pub enum LaunchSource {
    /// No launch configuration. Valid for NKI kernels that assert their tensor shapes.
    #[default]
    None,

    /// Path to a JSON launch file. Relative `spec` paths resolve from its directory.
    JsonFile(PathBuf),

    /// Inline JSON launch text. Relative `spec` paths resolve from the working directory.
    InlineJson(String),
}

#[derive(Debug, Clone)]
pub struct SpecInput {
    pub source: SpecSource,

    /// Dimension values for the spec; these override any dims defined in the launch file.
    pub dims: HashMap<String, u64>,
}

/// Where to load the specification from. Giving a spec both here and in the launch file fails.
#[derive(Debug, Clone)]
pub enum SpecSource {
    /// Inline spec text, or a path to a `.spec` file if it does not parse as inline text.
    SpecTextOrFilePath(String),

    /// Load the spec path and dims declared in the JSON launch file.
    FromLaunchFile,
}

// Resolved spec source and merged dimension values ready to load and parse.
pub(crate) enum ResolvedSpec {
    File {
        spec_text: String,
        spec_path: PathBuf,
        dims: HashMap<String, u64>,
    },
    TextOrPath {
        spec_arg: String,
        dims: HashMap<String, u64>,
    },
}

impl LaunchSource {
    pub(crate) fn load(&self) -> Result<LaunchFile, PipelineError> {
        let parse_launch = |launch_json: &str, launch_path: Option<&Path>| {
            LaunchFile::from_json(launch_json).map_err(|message| PipelineError::InvalidLaunch {
                file: launch_path.map(Path::to_path_buf),
                message,
            })
        };

        match self {
            LaunchSource::None => Ok(LaunchFile::default()),
            LaunchSource::InlineJson(launch_json) => parse_launch(launch_json, None),
            LaunchSource::JsonFile(launch_path) => {
                let mut launch = parse_launch(&read_file(launch_path)?, Some(launch_path))?;

                // Resolve relative spec paths against the launch file's own directory.
                if let (Some(spec_entry), Some(launch_dir)) =
                    (&mut launch.spec, launch_path.parent())
                {
                    spec_entry.path = launch_dir.join(&spec_entry.path);
                }

                Ok(launch)
            }
        }
    }
}

impl SpecInput {
    pub(crate) fn resolve(&self, launch: &LaunchFile) -> Result<ResolvedSpec, PipelineError> {
        match (&self.source, &launch.spec) {
            (SpecSource::FromLaunchFile, None) => Err(PipelineError::NoSpec),
            (SpecSource::FromLaunchFile, Some(launch_spec)) => {
                // Explicit dims on SpecInput override any dims declared in the launch file.
                let mut dims: HashMap<String, u64> = launch_spec.dims.clone().into_iter().collect();
                dims.extend(self.dims.clone());

                Ok(ResolvedSpec::File {
                    spec_text: read_file(&launch_spec.path)?,
                    spec_path: launch_spec.path.clone(),
                    dims,
                })
            }
            (_, Some(launch_spec)) => Err(PipelineError::ConflictingSpecs {
                launch_spec_path: launch_spec.path.clone(),
            }),
            (SpecSource::SpecTextOrFilePath(spec_arg), None) => Ok(ResolvedSpec::TextOrPath {
                spec_arg: spec_arg.clone(),
                dims: self.dims.clone(),
            }),
        }
    }
}

pub(crate) fn read_file_if_exists(path: &str) -> Result<Option<String>, PipelineError> {
    match std::fs::read_to_string(path) {
        Ok(contents) => Ok(Some(contents)),
        Err(err) if matches!(err.kind(), ErrorKind::NotFound | ErrorKind::InvalidFilename) => {
            Ok(None)
        }
        Err(error) => Err(PipelineError::ReadFile {
            path: PathBuf::from(path),
            error,
        }),
    }
}

pub(crate) fn read_file(path: &Path) -> Result<String, PipelineError> {
    std::fs::read_to_string(path).map_err(|error| PipelineError::ReadFile {
        path: path.to_path_buf(),
        error,
    })
}
