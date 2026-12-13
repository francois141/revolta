//! Stage 2, the kernel executed: each instruction set's interpreter runs a kernel's source
//! under its own analysis config into a `KernelExecution`, its outputs and its unchecked event
//! graph. `verify` checks that graph and lowers the outputs.

use std::fmt;
use std::path::Path;
use std::time::Duration;

use revolta_common::span::Span;
use revolta_expr::FullOutputs;
use revolta_graph::EventGraph;
use serde_json::{Map, Value};

mod amd;
mod nki;
mod ptx;

/// An instruction set Revolta interprets, named by its kernel files' extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    Ptx,
    Amd,
    Trainium,
}

/// One kernel's execution by its ISA's interpreter, before any check.
pub(crate) struct KernelExecution {
    /// The outputs as the interpreter built them, or why the run has none.
    pub(crate) outputs: Result<FullOutputs, String>,

    /// Partial when the run aborted.
    pub(crate) graph: EventGraph,

    pub(crate) parse: Duration,
    pub(crate) execute: Duration,
}

/// Why a frontend could not run a kernel at all.
#[derive(Debug)]
pub enum FrontendError {
    Parse {
        title: String,
        message: Option<String>,
        span: Option<Span>,
    },
    NoDefaultKernel {
        found: Vec<String>,
    },
    Launch(String),
    Analysis(String),
}

impl Isa {
    pub const ALL: [Isa; 3] = [Isa::Ptx, Isa::Amd, Isa::Trainium];

    /// The ISA whose kernel files carry `path`'s extension.
    pub fn of_path(path: &Path) -> Option<Isa> {
        let extension = path.extension()?.to_str()?;

        Isa::ALL
            .into_iter()
            .find(|isa| isa.extension() == extension)
    }

    pub fn extension(self) -> &'static str {
        match self {
            Isa::Ptx => "ptx",
            Isa::Amd => "s",
            Isa::Trainium => "py",
        }
    }

    /// Run `kernel` of `source`, or the source's default kernel, checking nothing. `launch` is
    /// a launch file's keys after the shared ones (`LaunchFile::config`): the ISA's analysis
    /// config reads them, rejecting every key its ISA lacks.
    pub(crate) fn execute(
        self,
        source: &str,
        kernel: Option<&str>,
        launch: &Map<String, Value>,
    ) -> Result<KernelExecution, FrontendError> {
        match self {
            Isa::Ptx => ptx::execute(source, kernel, launch),
            Isa::Amd => amd::execute(source, kernel, launch),
            Isa::Trainium => nki::execute(source, kernel, launch),
        }
    }
}

/// `kernel`, else the one kernel of those `defined` lists, the kernels a source defines.
fn kernel_name(
    kernel: Option<&str>,
    defined: impl FnOnce() -> Vec<String>,
) -> Result<String, FrontendError> {
    if let Some(kernel) = kernel {
        return Ok(kernel.to_string());
    }

    match <[String; 1]>::try_from(defined()) {
        Ok([kernel]) => Ok(kernel),
        Err(found) => Err(FrontendError::NoDefaultKernel { found }),
    }
}

impl fmt::Display for Isa {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Isa::Ptx => "NVIDIA PTX",
            Isa::Amd => "AMD gfx950",
            Isa::Trainium => "AWS Trainium NKI",
        })
    }
}

impl fmt::Display for FrontendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse {
                title,
                message: Some(message),
                ..
            } => write!(f, "{title}: {message}"),
            Self::Parse { title, .. } => write!(f, "{title}"),
            Self::NoDefaultKernel { found } if found.is_empty() => {
                write!(f, "the source defines no kernel to default to; name one")
            }
            Self::NoDefaultKernel { found } => write!(
                f,
                "the source defines {} kernels ({}); name one",
                found.len(),
                found.join(", ")
            ),
            Self::Launch(message) => write!(f, "unsupported launch: {message}"),
            Self::Analysis(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for FrontendError {}
