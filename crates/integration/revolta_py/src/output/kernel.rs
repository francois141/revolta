//! Python result class for kernel equivalence verification.

use std::time::Duration;

use pyo3::prelude::*;
use revolta_pipeline::{AnalyzedKernel, CanonicalSolution, KernelVerification, LeanSolution};
use serde::Serialize;

use super::lean::LeanProofPy;
use super::race::RaceVerificationPy;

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
        verified: KernelVerification<CanonicalSolution>,
    ) -> PyResult<Py<Self>> {
        let counts = &verified.solution.report;
        let spec_verdict = if counts.elements_checked == counts.elements_total {
            "EQUIVALENT"
        } else {
            "SAMPLED_EQUIVALENT"
        };

        BackendOutput {
            backend: "canonical",
            spec_verdict,
            footer: verified.report().to_string(),
            lean: None,
            statements: None,
            proof: None,
        }
        .into_py(py, verified.kernel)
    }

    pub(crate) fn from_lean(
        py: Python<'_>,
        verified: KernelVerification<LeanSolution>,
        elapsed: Duration,
    ) -> PyResult<Py<Self>> {
        let solution = verified.solution;
        let footer = solution.to_string();
        let spec_verdict = match &solution.proof {
            Some(proof) if proof.check.proved => "PROVED",
            Some(_) => "UNPROVEN",
            None => "NOT_CHECKED",
        };

        BackendOutput {
            backend: "lean",
            spec_verdict,
            footer,
            lean: Some(solution.challenge.module),
            statements: Some(solution.challenge.statements),
            proof: solution.proof.map(|p| LeanProofPy::from_proof(*p, elapsed)),
        }
        .into_py(py, verified.kernel)
    }
}

// Solver-specific fields collected before wrapping with the base RaceVerification.
struct BackendOutput {
    backend: &'static str,
    spec_verdict: &'static str,
    footer: String,
    lean: Option<String>,
    statements: Option<usize>,
    proof: Option<LeanProofPy>,
}

impl BackendOutput {
    fn into_py(self, py: Python<'_>, kernel: AnalyzedKernel) -> PyResult<Py<KernelVerificationPy>> {
        let mut base = RaceVerificationPy::from_analyzed(kernel);
        base.report = format!("{}\n{}", base.report, self.footer);

        let summary = VerificationSummary::render(&base, &self);
        let proof = self.proof.map(|p| Py::new(py, p)).transpose()?;

        let result = KernelVerificationPy {
            backend: self.backend.to_string(),
            spec_verdict: self.spec_verdict.to_string(),
            lean: self.lean,
            statements: self.statements,
            proof,
            summary,
        };
        Py::new(py, (result, base))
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
    fn render(base: &RaceVerificationPy, output: &BackendOutput) -> String {
        let proof = output.proof.as_ref();
        let summary = Self {
            isa: base.isa.clone(),
            backend: output.backend.to_string(),
            race_verdict: base.race_verdict.clone(),
            spec_verdict: output.spec_verdict.to_string(),
            statements: output.statements,
            proved: proof.map(|p| p.proved),
            proved_statements: proof.map(|p| p.proved_statements),
            proof: proof.map(|p| p.proof.display().to_string()),
        };
        serde_json::to_string_pretty(&summary).expect("infallible summary JSON serialization")
    }
}
