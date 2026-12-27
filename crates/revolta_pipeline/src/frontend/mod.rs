//! Run the ISA frontend to produce symbolic outputs and an event graph.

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    Ptx,
    Amd,
    Trainium,
}

#[derive(Debug)]
pub enum FrontendError {
    NoDefaultKernel { found: Vec<String> },
    Launch(String),
    Analysis(String),
}

pub(crate) enum FrontendFailure {
    Parse {
        title: String,
        message: Option<String>,
        span: Option<Span>,
    },
    Frontend(FrontendError),
}

pub(crate) struct KernelExecution {
    pub(crate) outputs: Result<FullOutputs, String>,

    // Only a prefix if execution aborted.
    pub(crate) graph: EventGraph,

    pub(crate) parse: Duration,
    pub(crate) execute: Duration,
}

impl Isa {
    pub(crate) fn of_path(path: &Path) -> Option<Isa> {
        match path.extension()?.to_str()? {
            "ptx" => Some(Isa::Ptx),
            "s" => Some(Isa::Amd),
            "py" => Some(Isa::Trainium),
            _ => None,
        }
    }

    pub(crate) fn execute(
        self,
        source: &str,
        kernel_file: &Path,
        kernel: Option<&str>,
        launch: &Map<String, Value>,
    ) -> Result<KernelExecution, FrontendFailure> {
        match self {
            Isa::Ptx => ptx::execute(source, kernel, launch),
            Isa::Amd => amd::execute(source, kernel, launch),
            Isa::Trainium => nki::execute(source, kernel_file, kernel, launch),
        }
    }
}

impl From<FrontendError> for FrontendFailure {
    fn from(error: FrontendError) -> Self {
        Self::Frontend(error)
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

pub(super) fn select_kernel_name(
    kernel: Option<&str>,
    defined: impl FnOnce() -> Vec<String>,
) -> Result<String, FrontendError> {
    if let Some(kernel) = kernel {
        return Ok(kernel.to_string());
    }

    let mut found = defined();
    if found.len() == 1 {
        Ok(found.remove(0))
    } else {
        Err(FrontendError::NoDefaultKernel { found })
    }
}
