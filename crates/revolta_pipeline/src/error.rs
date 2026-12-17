//! Pipeline error types and source-location formatting.

use std::fmt;
use std::path::{Path, PathBuf};

use revolta_common::report::position;
use revolta_common::span::Span;

use crate::backend::NotProved;
use crate::frontend::FrontendError;
use crate::render::{ListedChecks, format_graph};
use crate::result::AnalyzedKernel;
use crate::spec::InvalidSpec;

#[derive(Debug)]
pub enum PipelineError {
    ReadFile {
        path: PathBuf,
        error: std::io::Error,
    },
    NotAKernelFile(PathBuf),
    InvalidLaunch {
        file: Option<PathBuf>,
        message: String,
    },
    NoSpec,
    ConflictingSpecs {
        launch_spec_path: PathBuf,
    },
    Parse(Box<LocatedParseError>),
    InvalidSpec(InvalidSpec),
    Frontend(FrontendError),

    /// Event-graph checks failed (race, deadlock, or undecided rule).
    GraphCheckFailed(Box<AnalyzedKernel>),

    /// Graph checks passed, but outputs were not proved equal to the spec.
    EquivalenceFailed {
        kernel: Box<AnalyzedKernel>,
        verdict: NotProved,
    },
}

/// Parse error with its optional file path and line/column position.
#[derive(Debug)]
pub struct LocatedParseError {
    pub title: String,
    pub message: Option<String>,

    /// File that was parsed, or `None` when parsed from inline text.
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
    /// Returns the analyzed kernel if execution reached graph checking.
    pub fn kernel(&self) -> Option<&AnalyzedKernel> {
        match self {
            Self::GraphCheckFailed(kernel) | Self::EquivalenceFailed { kernel, .. } => Some(kernel),
            _ => None,
        }
    }

    pub(crate) fn from_parse_error(
        title: impl Into<String>,
        message: Option<String>,
        path: Option<PathBuf>,
        source_text: &str,
        span: Option<Span>,
        note: Option<String>,
    ) -> Self {
        let position = span.map(|span| {
            let source_pos = position(source_text, span.start);

            SourcePosition {
                line: source_pos.line,
                column: source_pos.column,
                line_text: source_pos.line_text.to_string(),
            }
        });

        Self::Parse(Box::new(LocatedParseError {
            title: title.into(),
            message,
            path,
            position,
            note,
        }))
    }

    pub(crate) fn from_frontend_error(path: &Path, source: &str, error: FrontendError) -> Self {
        match error {
            FrontendError::Parse {
                title,
                message,
                span,
            } => Self::from_parse_error(title, message, Some(path.into()), source, span, None),
            other => Self::Frontend(other),
        }
    }
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReadFile { path, error } => write!(f, "read {}: {error}", path.display()),
            Self::NotAKernelFile(path) => write!(
                f,
                "{} is not a kernel file Revolta reads (.ptx, .s or .py)",
                path.display()
            ),
            Self::InvalidLaunch {
                file: Some(path),
                message,
            } => write!(f, "{}: {message}", path.display()),
            Self::InvalidLaunch {
                file: None,
                message,
            } => write!(f, "launch: {message}"),
            Self::NoSpec => write!(
                f,
                "a spec is needed: give one, or the launch file's \"spec\""
            ),
            Self::ConflictingSpecs { launch_spec_path } => write!(
                f,
                "two specs: the one given and the launch file's \"spec\" ({}); give one",
                launch_spec_path.display()
            ),
            Self::Parse(located) => write!(f, "{located}"),
            Self::InvalidSpec(e) => write!(f, "{e}"),
            Self::Frontend(e) => write!(f, "{e}"),
            Self::GraphCheckFailed(kernel) => {
                write!(f, "{}", format_graph(kernel, ListedChecks::Failing))
            }
            Self::EquivalenceFailed { verdict, .. } => {
                write!(f, "the outputs are not proved equal to the spec: {verdict}")
            }
        }
    }
}

impl std::error::Error for PipelineError {}

impl fmt::Display for LocatedParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.title)?;
        if let Some(message) = &self.message {
            write!(f, ": {message}")?;
        }

        if let Some(pos) = &self.position {
            let (line, column) = (pos.line, pos.column);
            let caret_padding = " ".repeat(column.saturating_sub(1));

            match &self.path {
                Some(path) => write!(f, "\n  --> {}:{line}:{column}", path.display())?,
                None => write!(f, "\n  --> line {line}, column {column}")?,
            }
            write!(f, "\n  | {}\n  | {caret_padding}^", pos.line_text)?;
        }

        match &self.note {
            Some(note) => write!(f, "\nnote: {note}"),
            None => Ok(()),
        }
    }
}
