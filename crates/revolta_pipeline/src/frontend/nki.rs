//! Lower and evaluate AWS Trainium `@nki.jit` kernels and record their event graph.

use revolta_common::logging::info;
use revolta_common::timing::timed;
use revolta_trainium_analysis::frontend::parse::jit_functions;
use revolta_trainium_analysis::{
    Execution, TrainiumAnalysisConfig, evaluate_resolving, lower_kernel, record_graph,
};
use std::path::Path;

use serde_json::{Map, Value};

use super::{FrontendError, FrontendFailure, KernelExecution, select_kernel_name};

/// The default kernel is the source's only `@nki.jit` function.
pub(super) fn execute(
    source: &str,
    kernel_file: &Path,
    kernel: Option<&str>,
    launch: &Map<String, Value>,
) -> Result<KernelExecution, FrontendFailure> {
    let config =
        TrainiumAnalysisConfig::from_launch(launch, kernel_file).map_err(FrontendError::Launch)?;
    let selected_kernel = select_kernel_name(kernel, || jit_functions(source))?;

    let (parsed_kernel, parse) = timed(|| config.load(source, &selected_kernel));
    let parsed_kernel = parsed_kernel.map_err(|err| FrontendFailure::Parse {
        title: "NKI parse error".into(),
        message: Some(err.to_string()),
        span: None,
    })?;

    info!(
        "[analysis] NKI kernel '{selected_kernel}': lowering, evaluating, and extracting its \
         event graph"
    );

    let (executed, execute) = timed(|| -> Result<_, FrontendError> {
        let lowered_kernel = lower_kernel(&parsed_kernel)
            .map_err(|e| FrontendError::Analysis(format!("lowering failed: {e}")))?;

        let (outputs, resolved) = evaluate_resolving(&lowered_kernel);
        let execution = Execution::resolving(&outputs, resolved);
        let graph = record_graph(&lowered_kernel, config.policy, &execution);

        Ok((outputs, graph))
    });
    let (outputs, graph) = executed?;

    Ok(KernelExecution {
        outputs: outputs.map_err(|e| e.to_string()),
        graph,
        parse,
        execute,
    })
}
