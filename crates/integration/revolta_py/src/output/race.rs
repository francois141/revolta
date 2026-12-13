//! Python result class for race verification.

use pyo3::prelude::*;
use revolta_expr::{ExprId, SymbolicOutputs};
use revolta_pipeline::{AnalyzedKernel, DEFAULT_OUTPUTS_SHOWN, ListedChecks, OutputsRendering};
use serde_json::json;

/// Event-graph check verdict, report, and symbolic outputs for an analyzed kernel.
#[pyclass(name = "RaceVerification", subclass)]
pub(crate) struct RaceVerificationPy {
    #[pyo3(get)]
    pub(crate) isa: String,
    #[pyo3(get)]
    pub(crate) race_verdict: String,
    #[pyo3(get)]
    pub(crate) report: String,
    written: Result<SymbolicOutputs, String>,
}

#[pymethods]
impl RaceVerificationPy {
    /// Symbolic expressions written to each output array, omitting unwritten elements.
    #[getter]
    fn outputs(&self) -> Vec<(String, Vec<(u64, String)>)> {
        self.map_outputs(|w, i, expr| (i, w.arena.display_expr(expr)))
    }

    /// Indices of the elements written in each output array, without rendering expressions.
    #[getter]
    fn output_indices(&self) -> Vec<(String, Vec<u64>)> {
        self.map_outputs(|_, index, _| index)
    }

    fn __str__(&self) -> String {
        serde_json::to_string_pretty(&json!({
            "isa": self.isa,
            "race_verdict": self.race_verdict,
        }))
        .expect("infallible summary JSON serialization")
    }
}

impl RaceVerificationPy {
    pub(crate) fn from_analyzed(kernel: AnalyzedKernel) -> Self {
        let isa = kernel.isa.to_string();
        let race_verdict = kernel.run.report.verdict_overall().name().to_string();
        let outputs = OutputsRendering::new(&kernel.run.outputs, DEFAULT_OUTPUTS_SHOWN);
        let graph = kernel.graph(ListedChecks::Every);
        let report = format!("{isa} kernel\n{outputs}\n{graph}");

        Self {
            isa,
            race_verdict,
            report,
            written: kernel.run.outputs,
        }
    }

    fn map_outputs<T>(
        &self,
        f: impl Fn(&SymbolicOutputs, u64, ExprId) -> T,
    ) -> Vec<(String, Vec<T>)> {
        let Ok(written) = &self.written else {
            return Vec::new();
        };

        written
            .outputs
            .iter()
            .map(|(name, elements)| {
                let mapped = elements.iter().map(|&(i, e)| f(written, i, e)).collect();
                (name.clone(), mapped)
            })
            .collect()
    }
}
