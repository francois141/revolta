//! Why an entry point did not verify a kernel, from an unreadable file to an unproved output.

use std::fmt;
use std::path::{Path, PathBuf};

use revolta_common::report::position;
use revolta_common::span::Span;

use crate::backend::NotProved;
use crate::frontend::FrontendError;
use crate::render::ListedChecks;
use crate::spec::InvalidSpec;
use crate::verify::AnalyzedKernel;

#[derive(Debug)]
pub enum PipelineError {
    Read {
        path: PathBuf,
        error: std::io::Error,
    },
    NotAKernelFile(PathBuf),
    Launch {
        file: Option<PathBuf>,
        message: String,
    },
    NoSpec,
    TwoSpecs {
        launch: PathBuf,
    },
    Parse(Box<Located>),
    Spec(InvalidSpec),
    Frontend(FrontendError),

    /// The graph checks did not pass on a completed trace: a race, a deadlock, or a check
    /// that could not decide.
    GraphCheck(Box<AnalyzedKernel>),

    /// The graph checks passed, but the outputs were not proved equal to the spec.
    Equivalence {
        kernel: Box<AnalyzedKernel>,
        verdict: NotProved,
    },
}

/// A parse error, located in the text it parsed when its parser gave a span.
#[derive(Debug)]
pub struct Located {
    pub title: String,
    pub message: Option<String>,

    /// The parsed file; `None` for text given inline.
    pub path: Option<PathBuf>,

    pub position: Option<SourcePosition>,
    pub note: Option<String>,
}

#[derive(Debug)]
pub struct SourcePosition {
    pub line: usize,
    pub column: usize,
    pub line_text: String,
}

impl PipelineError {
    /// The kernel the error is about, when it ran far enough to have one.
    pub fn kernel(&self) -> Option<&AnalyzedKernel> {
        match self {
            Self::GraphCheck(kernel) | Self::Equivalence { kernel, .. } => Some(kernel),
            _ => None,
        }
    }

    /// A parse error of `text`, the content of `path` unless given inline, at `span`.
    pub(crate) fn parse(
        title: impl Into<String>,
        message: Option<String>,
        path: Option<PathBuf>,
        text: &str,
        span: Option<Span>,
        note: Option<String>,
    ) -> Self {
        let position = span.map(|span| {
            let at = position(text, span.start);

            SourcePosition {
                line: at.line,
                column: at.column,
                line_text: at.line_text.to_string(),
            }
        });

        Self::Parse(Box::new(Located {
            title: title.into(),
            message,
            path,
            position,
            note,
        }))
    }

    /// A frontend's error on the kernel file at `path`, a parse error located in its `source`.
    pub(crate) fn frontend(path: &Path, source: &str, error: FrontendError) -> Self {
        match error {
            FrontendError::Parse {
                title,
                message,
                span,
            } => Self::parse(title, message, Some(path.into()), source, span, None),
            other => Self::Frontend(other),
        }
    }
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read { path, error } => write!(f, "read {}: {error}", path.display()),
            Self::NotAKernelFile(path) => write!(
                f,
                "{} is not a kernel file Revolta reads (.ptx, .s or .py)",
                path.display()
            ),
            Self::Launch {
                file: Some(path),
                message,
            } => write!(f, "{}: {message}", path.display()),
            Self::Launch {
                file: None,
                message,
            } => write!(f, "launch: {message}"),
            Self::NoSpec => write!(
                f,
                "a spec is needed: give one, or the launch file's \"spec\""
            ),
            Self::TwoSpecs { launch } => write!(
                f,
                "two specs: the one given and the launch file's \"spec\" ({}); give one",
                launch.display()
            ),
            Self::Parse(located) => write!(f, "{located}"),
            Self::Spec(e) => write!(f, "{e}"),
            Self::Frontend(e) => write!(f, "{e}"),
            Self::GraphCheck(kernel) => write!(f, "{}", kernel.graph(ListedChecks::Failing)),
            Self::Equivalence { verdict, .. } => {
                write!(f, "the outputs are not proved equal to the spec: {verdict}")
            }
        }
    }
}

impl std::error::Error for PipelineError {}

impl fmt::Display for Located {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.title)?;
        if let Some(message) = &self.message {
            write!(f, ": {message}")?;
        }

        if let Some(at) = &self.position {
            let (line, column) = (at.line, at.column);
            let caret = " ".repeat(column.saturating_sub(1));

            match &self.path {
                Some(path) => write!(f, "\n  --> {}:{line}:{column}", path.display())?,
                None => write!(f, "\n  --> line {line}, column {column}")?,
            }
            write!(f, "\n  | {}\n  | {caret}^", at.line_text)?;
        }

        match &self.note {
            Some(note) => write!(f, "\nnote: {note}"),
            None => Ok(()),
        }
    }
}
