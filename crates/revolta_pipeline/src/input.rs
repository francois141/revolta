//! Stage 1, the inputs: a kernel file, its launch file and the spec to check it against, each
//! loaded from where the caller says it is.

use std::collections::HashMap;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use revolta_common::launch::LaunchFile;

use crate::error::PipelineError;
use crate::spec::Spec;

/// A kernel to verify: the file holding it, which kernel of the file, and its launch.
#[derive(Debug, Clone)]
pub struct KernelInput {
    /// `.ptx`, `.s` (AMD gfx950) or `.py` (Trainium NKI): the extension names the ISA.
    pub path: PathBuf,

    /// Else the launch file's `kernel`, else the file's default kernel.
    pub kernel: Option<String>,

    pub launch: LaunchSource,
}

/// Where a kernel's launch file comes from (`revolta_common::launch`).
#[derive(Debug, Clone, Default)]
pub enum LaunchSource {
    /// No launch file: an NKI kernel stating its shapes in `assert`s needs none.
    #[default]
    None,

    /// A launch file on disk; its `spec` is relative to its directory.
    File(PathBuf),

    /// A launch file's JSON text; its `spec` is relative to the working directory.
    Json(String),
}

/// The spec `verify_kernel` checks a kernel's outputs against.
#[derive(Debug, Clone)]
pub struct SpecInput {
    pub source: SpecSource,

    /// Values of the spec's dims, over the launch file's.
    pub dims: HashMap<String, u64>,
}

/// Where a spec's text comes from. A launch file naming a spec as well is an error.
#[derive(Debug, Clone)]
pub enum SpecSource {
    Text(String),

    /// A `.spec` path, or spec text when no such file exists.
    PathOrText(String),

    /// The launch file's `spec`, at its dims.
    Launch,
}

impl LaunchSource {
    pub(crate) fn load(&self) -> Result<LaunchFile, PipelineError> {
        let parsed = |text: &str, file: Option<&Path>| {
            LaunchFile::from_json(text).map_err(|message| PipelineError::Launch {
                file: file.map(Path::to_path_buf),
                message,
            })
        };

        match self {
            LaunchSource::None => Ok(LaunchFile::default()),
            LaunchSource::Json(text) => parsed(text, None),
            LaunchSource::File(path) => {
                let mut launch = parsed(&read(path)?, Some(path))?;

                if let (Some(spec), Some(dir)) = (&mut launch.spec, path.parent()) {
                    spec.path = dir.join(&spec.path);
                }

                Ok(launch)
            }
        }
    }
}

impl SpecInput {
    pub(crate) fn load(&self, launch: &LaunchFile) -> Result<Spec, PipelineError> {
        let mut dims = HashMap::new();

        let (text, path, note) = match (&self.source, &launch.spec) {
            (SpecSource::Launch, None) => return Err(PipelineError::NoSpec),
            (SpecSource::Launch, Some(file)) => {
                dims.extend(file.dims.clone());
                (read(&file.path)?, Some(file.path.clone()), None)
            }
            (_, Some(file)) => {
                let launch = file.path.clone();
                return Err(PipelineError::TwoSpecs { launch });
            }
            (SpecSource::Text(text), None) => (text.clone(), None, None),
            (SpecSource::PathOrText(argument), None) => path_or_text(argument)?,
        };

        dims.extend(self.dims.clone());

        let parsed = revolta_spec::parse_spec(&text).map_err(|e| {
            let message = Some(e.error.to_string());
            PipelineError::parse("spec parse error", message, path, &text, e.span, note)
        })?;

        Spec::new(&parsed, &dims).map_err(PipelineError::Spec)
    }
}

/// The text of the `.spec` file `argument` names, else `argument` itself when no such file
/// exists, with a note for its parse errors.
fn path_or_text(
    argument: &str,
) -> Result<(String, Option<PathBuf>, Option<String>), PipelineError> {
    match std::fs::read_to_string(argument) {
        Ok(text) => Ok((text, Some(PathBuf::from(argument)), None)),
        Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::InvalidFilename) => {
            let note =
                format!("'{argument}' is not an existing file, so it was parsed as spec text");
            Ok((argument.to_string(), None, Some(note)))
        }
        Err(error) => Err(PipelineError::Read {
            path: PathBuf::from(argument),
            error,
        }),
    }
}

pub(crate) fn read(path: &Path) -> Result<String, PipelineError> {
    std::fs::read_to_string(path).map_err(|error| PipelineError::Read {
        path: path.to_path_buf(),
        error,
    })
}
