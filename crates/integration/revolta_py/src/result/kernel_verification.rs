//! Python result class for kernel equivalence verification.

use std::time::Duration;

use pyo3::prelude::*;
use revolta_pipeline::{
    AnalyzedKernel, CanonicalCoverage, CanonicalSolution, DEFAULT_OUTPUTS_SHOWN,
    KernelVerification, LeanModule, LeanSolution,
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
        let report = verification.format_report(DEFAULT_OUTPUTS_SHOWN);
        let spec_verdict = match verification.solution.equiv_report.coverage() {
            CanonicalCoverage::Full { .. } => "EQUIVALENT",
            CanonicalCoverage::Sampled { .. } => "SAMPLED_EQUIVALENT",
        };
        build_result(
            py,
            verification.kernel,
            report,
            "canonical",
            spec_verdict,
            None,
            None,
        )
    }

    pub(crate) fn from_lean(
        py: Python<'_>,
        verification: KernelVerification<LeanSolution>,
        total_elapsed: Duration,
    ) -> PyResult<Py<Self>> {
        let report = verification.format_report(DEFAULT_OUTPUTS_SHOWN);
        let (spec_verdict, module, proof) = match verification.solution {
            LeanSolution::AwaitingProof { module } => ("NOT_CHECKED", module, None),
            LeanSolution::Proved { module, proof } => (
                "PROVED",
                module,
                Some(LeanProofPy::from_proof(*proof, total_elapsed)),
            ),
        };
        build_result(
            py,
            verification.kernel,
            report,
            "lean",
            spec_verdict,
            Some(module),
            proof,
        )
    }
}

fn build_result(
    py: Python<'_>,
    kernel: AnalyzedKernel,
    report: String,
    backend: &str,
    spec_verdict: &str,
    module: Option<LeanModule>,
    proof: Option<LeanProofPy>,
) -> PyResult<Py<KernelVerificationPy>> {
    let race = RaceVerificationPy::with_report(kernel, report);
    let statements = module.as_ref().map(|m| m.statements);
    let summary = serde_json::to_string_pretty(&VerificationSummary {
        isa: race.isa.clone(),
        backend: backend.to_string(),
        race_verdict: race.race_verdict.clone(),
        spec_verdict: spec_verdict.to_string(),
        statements,
        proved: proof.as_ref().map(|p| p.proved),
        proved_statements: proof.as_ref().map(|p| p.proved_statements),
        proof: proof.as_ref().map(|p| p.proof.display().to_string()),
    })
    .expect("infallible summary JSON serialization");

    let kernel_result = KernelVerificationPy {
        backend: backend.to_string(),
        spec_verdict: spec_verdict.to_string(),
        lean: module.map(|m| m.text),
        statements,
        proof: proof.map(|p| Py::new(py, p)).transpose()?,
        summary,
    };
    Py::new(py, (kernel_result, race))
}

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
