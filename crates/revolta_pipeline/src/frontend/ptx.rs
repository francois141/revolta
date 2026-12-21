//! Execute NVIDIA PTX kernels symbolically and record their event graph.

use revolta_common::logging::info;
use revolta_common::timing::timed;
use revolta_ptx_analysis::frontend::ascii::AsAscii;
use revolta_ptx_analysis::frontend::parse::Parser;
use revolta_ptx_analysis::{PtxAnalysisConfig, analyze};
use serde_json::{Map, Value};

use super::{FrontendError, FrontendFailure, KernelExecution};

/// The default kernel is the module's first entry.
pub(super) fn execute(
    source: &str,
    kernel: Option<&str>,
    launch: &Map<String, Value>,
) -> Result<KernelExecution, FrontendFailure> {
    let config = PtxAnalysisConfig::from_launch(launch).map_err(FrontendError::Launch)?;

    let ascii_source =
        source
            .as_bytes()
            .as_ascii_slice()
            .ok_or_else(|| FrontendFailure::Parse {
                title: "PTX source contains a non-ASCII character".into(),
                message: None,
                span: None,
            })?;

    let (module, parse) = timed(|| Parser::new(ascii_source).parse_module());
    let module = module.map_err(|e| FrontendFailure::Parse {
        title: e.error.title().into(),
        message: e.error.message(),
        span: e.span,
    })?;

    info!(
        "[analysis] kernel '{}': computing the candidate execution and extracting its event graph",
        kernel.unwrap_or("(first entry)")
    );

    let (analysis, execute) = timed(|| analyze(&module, kernel, config));
    let parts = analysis
        .map_err(|e| FrontendError::Analysis(e.to_string()))?
        .into_parts();

    Ok(KernelExecution {
        outputs: parts.outputs.map_err(|why| why.to_string()),
        graph: parts.graph,
        parse,
        execute,
    })
}
