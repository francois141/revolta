//! Load kernel, launch configuration, and specification inputs.

use std::collections::HashMap;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use revolta_common::launch::LaunchFile;

use crate::error::PipelineError;
use crate::frontend::Isa;
use crate::spec::{Spec, SpecBuildError};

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

pub(crate) struct LoadedKernel {
    pub(crate) isa: Isa,
    pub(crate) source: String,
    pub(crate) kernel_name: Option<String>,
}

impl KernelInput {
    pub(crate) fn load(&self, launch: &LaunchFile) -> Result<LoadedKernel, PipelineError> {
        let isa = Isa::of_path(&self.kernel_path)
            .ok_or_else(|| PipelineError::NotAKernelFile(self.kernel_path.clone()))?;
        let source = read_file(&self.kernel_path)?;
        let kernel_name = self.kernel_name.clone().or_else(|| launch.kernel.clone());

        Ok(LoadedKernel {
            isa,
            source,
            kernel_name,
        })
    }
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
    pub(crate) fn load(&self, launch: &LaunchFile) -> Result<Spec, PipelineError> {
        match (&self.source, &launch.spec) {
            (SpecSource::FromLaunchFile, None) => Err(PipelineError::NoSpec),
            (SpecSource::FromLaunchFile, Some(launch_spec)) => {
                let mut dims: HashMap<String, u64> = launch_spec.dims.clone().into_iter().collect();
                dims.extend(self.dims.clone());

                let indices = launch_spec.indices.clone().into_iter().collect();
                let spec_text = read_file(&launch_spec.path)?;
                parse_spec_file(&spec_text, launch_spec.path.clone(), &dims, &indices)
            }
            (SpecSource::SpecTextOrFilePath(_), Some(launch_spec)) => {
                Err(PipelineError::ConflictingSpecs {
                    launch_spec_path: launch_spec.path.clone(),
                })
            }
            (SpecSource::SpecTextOrFilePath(spec_arg), None) => {
                // Parse inline text first so formula arguments do not hit the filesystem.
                match Spec::parse(spec_arg, &self.dims, &HashMap::new()) {
                    Ok(spec) => Ok(spec),
                    Err(SpecBuildError::Invalid(invalid)) => {
                        Err(PipelineError::InvalidSpec(invalid))
                    }
                    Err(SpecBuildError::Parse(err)) => {
                        if let Some(file_text) = read_file_if_exists(spec_arg)? {
                            return parse_spec_file(
                                &file_text,
                                PathBuf::from(spec_arg),
                                &self.dims,
                                &HashMap::new(),
                            );
                        }

                        let note = format!(
                            "'{spec_arg}' is not an existing file, so it was parsed as spec text"
                        );
                        Err(PipelineError::from_parse_error(
                            "spec parse error",
                            Some(err.error.to_string()),
                            None,
                            spec_arg,
                            err.span,
                            Some(note),
                        ))
                    }
                }
            }
        }
    }
}

fn parse_spec_file(
    spec_text: &str,
    spec_path: PathBuf,
    dims: &HashMap<String, u64>,
    indices: &HashMap<String, Vec<i64>>,
) -> Result<Spec, PipelineError> {
    Spec::parse(spec_text, dims, indices).map_err(|err| match err {
        SpecBuildError::Parse(err) => PipelineError::from_parse_error(
            "spec parse error",
            Some(err.error.to_string()),
            Some(spec_path),
            spec_text,
            err.span,
            None,
        ),
        SpecBuildError::Invalid(invalid) => PipelineError::InvalidSpec(invalid),
    })
}

fn read_file_if_exists(path: &str) -> Result<Option<String>, PipelineError> {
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

fn read_file(path: &Path) -> Result<String, PipelineError> {
    std::fs::read_to_string(path).map_err(|error| PipelineError::ReadFile {
        path: path.to_path_buf(),
        error,
    })
}
