//! Execute workgroup 0 of an AMD gfx950 kernel and record its event graph.

use revolta_amd_analysis::frontend::parse::parse_kernel;
use revolta_amd_analysis::{AmdAnalysisConfig, Terminal, analyze};
use revolta_common::logging::info;
use revolta_common::timing::timed;
use serde_json::{Map, Value};

use super::{FrontendError, KernelExecution, select_kernel_name};

/// The default kernel is the source's only `.amdhsa_kernel` descriptor.
pub(super) fn execute(
    source: &str,
    kernel: Option<&str>,
    launch: &Map<String, Value>,
) -> Result<KernelExecution, FrontendError> {
    let config = AmdAnalysisConfig::from_launch(launch).map_err(FrontendError::Launch)?;
    let selected_kernel = select_kernel_name(kernel, || parse_kernel_descriptors(source))?;

    let (parsed_kernel, parse) = timed(|| parse_kernel(source, &selected_kernel));
    let parsed_kernel = parsed_kernel.map_err(|message| FrontendError::Parse {
        title: "AMD assembly parse error".into(),
        message: Some(message),
        span: None,
    })?;

    let (wg_x, wg_y, wg_z) = config.launch.workgroup_size;

    info!(
        "[analysis] AMD kernel '{selected_kernel}': running workgroup 0 ({wg_x}x{wg_y}x{wg_z} \
         work-items) and extracting its event graph"
    );

    let (analysis, execute) = timed(|| {
        analyze(
            &parsed_kernel,
            &config.launch,
            &config.kernarg,
            &config.arrays,
        )
    });
    let analysis = analysis.map_err(|e| FrontendError::Analysis(e.to_string()))?;

    let outputs = analysis
        .symbolic_outputs
        .ok_or_else(|| match &analysis.terminal {
            Terminal::Aborted { wave, pc, error } => {
                let opcode = parsed_kernel
                    .instructions
                    .get(pc.0 as usize)
                    .map_or("?", |instruction| instruction.opcode.as_str());

                format!(
                    "wave {} aborted at instruction {} ({opcode}): {error}",
                    wave.0, pc.0
                )
            }
            Terminal::Completed => "the run completed without outputs".into(),
        });

    Ok(KernelExecution {
        outputs,
        graph: analysis.graph,
        parse,
        execute,
    })
}

// Kernel names declared by `.amdhsa_kernel` directives.
fn parse_kernel_descriptors(source: &str) -> Vec<String> {
    source
        .lines()
        .filter_map(|line| {
            let (directive, name) = line.trim().split_once(char::is_whitespace)?;
            (directive == ".amdhsa_kernel").then(|| name.trim().to_string())
        })
        .collect()
}
