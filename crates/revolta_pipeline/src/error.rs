//! Pipeline error types and source-location formatting.

use std::fmt;
use std::path::{Path, PathBuf};

use revolta_common::report::position;
use revolta_common::span::Span;
use revolta_graph::GraphConclusion;
use revolta_lean::{LeanError, LeanModule, LeanProof};
use revolta_spec::SpecError;

use crate::backend::{
    CanonicalCheckError, CanonicalSolveError, LeanSolveError, format_first_element,
};
use crate::frontend::{FrontendError, FrontendFailure};
use crate::result::AnalyzedKernel;
use crate::spec::{IndexCheckError, InvalidSpec};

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
    GraphCheckFailed(Box<AnalyzedKernel>),
    EquivalenceFailed {
        kernel: Box<AnalyzedKernel>,
        cause: EquivalenceFailure,
    },
    KernelsDiffer {
        kernel: Box<AnalyzedKernel>,
        cause: EquivalenceFailure,
    },
    Reference(Box<PipelineError>),
}

#[derive(Debug)]
pub enum EquivalenceFailure {
    OutputsUnavailable(String),
    Spec(SpecError),
    IndexSetMismatch {
        array: String,
        unwritten: Vec<u64>,
        unexpected: Vec<u64>,
    },
    Canonical(CanonicalCheckError),
    LeanExtract(LeanError),
    LeanProve(revolta_lean::Error),
    LeanUnproved {
        module: LeanModule,
        proof: Box<LeanProof>,
    },
}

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
    pub fn kernel(&self) -> Option<&AnalyzedKernel> {
        match self {
            Self::GraphCheckFailed(kernel)
            | Self::EquivalenceFailed { kernel, .. }
            | Self::KernelsDiffer { kernel, .. } => Some(kernel),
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

    pub(crate) fn from_frontend(path: &Path, source: &str, failure: FrontendFailure) -> Self {
        match failure {
            FrontendFailure::Parse {
                title,
                message,
                span,
            } => Self::from_parse_error(title, message, Some(path.into()), source, span, None),
            FrontendFailure::Frontend(error) => Self::Frontend(error),
        }
    }
}

impl From<IndexCheckError> for EquivalenceFailure {
    fn from(error: IndexCheckError) -> Self {
        match error {
            IndexCheckError::Spec(err) => Self::Spec(err),
            IndexCheckError::Mismatch {
                array,
                unwritten,
                unexpected,
            } => Self::IndexSetMismatch {
                array,
                unwritten,
                unexpected,
            },
        }
    }
}

impl From<CanonicalSolveError> for EquivalenceFailure {
    fn from(error: CanonicalSolveError) -> Self {
        match error {
            CanonicalSolveError::Spec(err) => Self::Spec(err),
            CanonicalSolveError::Check(err) => Self::Canonical(err),
        }
    }
}

impl From<LeanSolveError> for EquivalenceFailure {
    fn from(error: LeanSolveError) -> Self {
        match error {
            LeanSolveError::Spec(err) => Self::Spec(err),
            LeanSolveError::Extract(err) => Self::LeanExtract(err),
            LeanSolveError::Prove(err) => Self::LeanProve(err),
            LeanSolveError::Unproved { module, proof } => Self::LeanUnproved { module, proof },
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
            Self::InvalidSpec(err) => write!(f, "{err}"),
            Self::Frontend(err) => write!(f, "{err}"),
            Self::GraphCheckFailed(kernel) => f.write_str(match kernel.graph_report.conclusion() {
                GraphConclusion::Rejected => "the graph checks rejected the kernel",
                _ => "the graph checks could not verify the kernel",
            }),
            Self::EquivalenceFailed { cause, .. } => write!(f, "{cause}"),
            Self::KernelsDiffer { cause, .. } => write!(
                f,
                "the outputs are not proved equal to the reference kernel's: {cause}"
            ),
            Self::Reference(error) => write!(f, "reference kernel: {error}"),
        }
    }
}

impl std::error::Error for PipelineError {}

impl fmt::Display for EquivalenceFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutputsUnavailable(reason) => write!(f, "kernel: {reason}"),
            Self::Spec(err) => write!(f, "building spec: {err}"),
            Self::IndexSetMismatch {
                array,
                unwritten,
                unexpected,
            } => write!(
                f,
                "{array} does not have the same set of indices ({} never written{}, \
                 {} written outside it{})",
                unwritten.len(),
                format_first_element(unwritten.first().map(|&i| (array.as_str(), i))),
                unexpected.len(),
                format_first_element(unexpected.first().map(|&i| (array.as_str(), i)))
            ),
            Self::Canonical(err) => write!(f, "{err}"),
            Self::LeanExtract(err) => write!(f, "no Lean statements: {err}"),
            Self::LeanProve(err) => write!(f, "Lean prover: {err}"),
            Self::LeanUnproved { module, proof } => {
                write!(f, "{} Lean statement(s); {proof}", module.statements)
            }
        }
    }
}

impl std::error::Error for EquivalenceFailure {}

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
        } else if let Some(path) = &self.path {
            write!(f, "\n  --> {}", path.display())?;
        }

        match &self.note {
            Some(note) => write!(f, "\nnote: {note}"),
            None => Ok(()),
        }
    }
}
