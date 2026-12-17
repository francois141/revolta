//! Python result class for kernel equivalence verification.

use std::time::Duration;

use pyo3::prelude::*;
use revolta_pipeline::{
    AnalyzedKernel, CanonicalSolution, KernelVerification, LeanSolution, format_canonical_report,
};
use serde::Serialize;

use super::lean_proof::LeanProofPy;
use super::race_verification::RaceVerificationPy;

/// Combined race and spec-equivalence result returned by `verify_kernel`.
#[pyclass(name = "KernelVerification", extends = RaceVerificationPy)]
pub(crate) struct KernelVerificationPy {
    #[pyo3(get)]
    pub(crate) backend: String,
    #[pyo3(get)]
    pub(crate) spec_verdict: String,
    #[pyo3(get)]
    pub(crate) lean: Option<String>,
    #[pyo3(get)]
    pub(crate) statements: Option<usize>,
    #[pyo3(get)]
    pub(crate) proof: Option<Py<LeanProofPy>>,
    summary: String,
}

#[pymethods]
impl KernelVerificationPy {
    fn __str__(&self) -> &str {
        &self.summary
    }
}

impl KernelVerificationPy {
    pub(crate) fn from_canonical(
        py: Python<'_>,
        verification: KernelVerification<CanonicalSolution>,
    ) -> PyResult<Py<Self>> {
        let report = &verification.solution.equiv_report;
        let spec_verdict = if report.elements_checked == report.elements_total {
            "EQUIVALENT"
        } else {
            "SAMPLED_EQUIVALENT"
        };

        SolverResult {
            backend: "canonical",
            spec_verdict,
            solver_report: format_canonical_report(&verification),
            lean_module: None,
            statement_count: None,
            proof: None,
        }
        .into_kernel_verification(py, verification.kernel)
    }

    pub(crate) fn from_lean(
        py: Python<'_>,
        verification: KernelVerification<LeanSolution>,
        total_elapsed: Duration,
    ) -> PyResult<Py<Self>> {
        let solution = verification.solution;
        let solver_report = solution.to_string();
        let spec_verdict = match &solution.proof {
            Some(proof) if proof.check.proved => "PROVED",
            Some(_) => "UNPROVEN",
            None => "NOT_CHECKED",
        };

        SolverResult {
            backend: "lean",
            spec_verdict,
            solver_report,
            lean_module: Some(solution.challenge.lean_source),
            statement_count: Some(solution.challenge.statement_count),
            proof: solution
                .proof
                .map(|proof| LeanProofPy::from_proof(*proof, total_elapsed)),
        }
        .into_kernel_verification(py, verification.kernel)
    }
}

// Solver-specific fields collected before wrapping with the base RaceVerification.
struct SolverResult {
    backend: &'static str,
    spec_verdict: &'static str,
    solver_report: String,
    lean_module: Option<String>,
    statement_count: Option<usize>,
    proof: Option<LeanProofPy>,
}

impl SolverResult {
    fn into_kernel_verification(
        self,
        py: Python<'_>,
        kernel: AnalyzedKernel,
    ) -> PyResult<Py<KernelVerificationPy>> {
        let mut race_result = RaceVerificationPy::from_analyzed(kernel);
        race_result.report = format!("{}\n{}", race_result.report, self.solver_report);

        let summary = VerificationSummary::to_json_string(&race_result, &self);
        let proof = self.proof.map(|proof| Py::new(py, proof)).transpose()?;

        let kernel_result = KernelVerificationPy {
            backend: self.backend.to_string(),
            spec_verdict: self.spec_verdict.to_string(),
            lean: self.lean_module,
            statements: self.statement_count,
            proof,
            summary,
        };
        Py::new(py, (kernel_result, race_result))
    }
}

// Pretty-printed JSON summary returned by str(KernelVerification).
#[derive(Serialize)]
struct VerificationSummary {
    isa: String,
    backend: String,
    race_verdict: String,
    spec_verdict: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    statements: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    proved: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    proved_statements: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    proof: Option<String>,
}

impl VerificationSummary {
    fn to_json_string(race_result: &RaceVerificationPy, solver_result: &SolverResult) -> String {
        let proof = solver_result.proof.as_ref();
        let summary = Self {
            isa: race_result.isa.clone(),
            backend: solver_result.backend.to_string(),
            race_verdict: race_result.race_verdict.clone(),
            spec_verdict: solver_result.spec_verdict.to_string(),
            statements: solver_result.statement_count,
            proved: proof.map(|proof| proof.proved),
            proved_statements: proof.map(|proof| proof.proved_statements),
            proof: proof.map(|proof| proof.proof.display().to_string()),
        };
        serde_json::to_string_pretty(&summary).expect("infallible summary JSON serialization")
    }
}
