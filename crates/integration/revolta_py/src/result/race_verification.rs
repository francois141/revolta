//! Python result class for race verification.

use pyo3::prelude::*;
use revolta_expr::{ExprId, SymbolicOutputs};
use revolta_pipeline::{AnalyzedKernel, DEFAULT_OUTPUTS_SHOWN, ListedChecks};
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
    symbolic_outputs: Result<SymbolicOutputs, String>,
}

#[pymethods]
impl RaceVerificationPy {
    /// Symbolic expressions written to each output array, omitting unwritten elements.
    #[getter]
    fn outputs(&self) -> Vec<(String, Vec<(u64, String)>)> {
        self.map_outputs(|outputs, index, expr| (index, outputs.arena.display_expr(expr)))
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
        let race_verdict = kernel
            .graph_report
            .conclusion()
            .verdict()
            .name()
            .to_string();
        let rendered_outputs = kernel.format_outputs(DEFAULT_OUTPUTS_SHOWN);
        let rendered_graph = kernel.format_graph(ListedChecks::Every);
        let report = format!("{isa} kernel\n{rendered_outputs}\n{rendered_graph}");

        Self {
            isa,
            race_verdict,
            report,
            symbolic_outputs: kernel.outputs,
        }
    }

    fn map_outputs<T>(
        &self,
        map_element: impl Fn(&SymbolicOutputs, u64, ExprId) -> T,
    ) -> Vec<(String, Vec<T>)> {
        let Ok(symbolic_outputs) = &self.symbolic_outputs else {
            return Vec::new();
        };

        symbolic_outputs
            .outputs
            .iter()
            .map(|(array_name, elements)| {
                let mapped = elements
                    .iter()
                    .map(|&(index, expr)| map_element(symbolic_outputs, index, expr))
                    .collect();
                (array_name.clone(), mapped)
            })
            .collect()
    }
}
