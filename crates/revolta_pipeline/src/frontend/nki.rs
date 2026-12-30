//! Lower and evaluate AWS Trainium `@nki.jit` kernels and record their event graph.

use std::path::Path;

use revolta_common::logging::info;
use revolta_common::timing::timed;
use revolta_trainium_analysis::frontend::trace::TraceError;
use revolta_trainium_analysis::{
    Execution, TrainiumAnalysisConfig, evaluate, lower_kernel, record_graph,
};
use serde_json::{Map, Value};

use super::{FrontendError, FrontendFailure, KernelExecution};

/// The default kernel is the source's only `@nki.jit` function.
pub(super) fn execute(
    path: &Path,
    source: &str,
    kernel: Option<&str>,
    launch: &Map<String, Value>,
) -> Result<KernelExecution, FrontendFailure> {
    let config = TrainiumAnalysisConfig::from_launch(launch).map_err(FrontendError::Launch)?;
    let (traced, trace_time) = timed(|| config.trace(path, source, kernel));
    let traced = traced.map_err(|error| match error {
        TraceError::NoDefaultKernel { found } => FrontendError::NoDefaultKernel { found },
        error => FrontendError::Analysis(format!("NKI tracing failed: {error}")),
    })?;

    info!(
        "[analysis] NKI kernel '{}': lowering, evaluating, and extracting its event graph",
        traced.name
    );

    let (executed, execute) = timed(|| -> Result<_, FrontendError> {
        let lowered_kernel = lower_kernel(&traced)
            .map_err(|e| FrontendError::Analysis(format!("lowering failed: {e}")))?;

        let outputs = evaluate(&lowered_kernel);
        let graph = record_graph(&lowered_kernel, config.policy, &Execution::of(&outputs));

        Ok((outputs, graph))
    });
    let (outputs, graph) = executed?;

    Ok(KernelExecution {
        outputs: outputs.map_err(|e| e.to_string()),
        graph,
        parse: trace_time,
        execute,
    })
}
