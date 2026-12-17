//! Parse, instantiate, unfold, and check array footprints for specs.

use std::collections::{BTreeSet, HashMap};
use std::fmt;

use revolta_common::span::Span;
use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;
use revolta_spec::{InstantiateErrorKind, OutputSpec, SpecEnv, SpecError};

/// Parsed specification instantiated at concrete dimensions.
#[derive(Debug)]
pub struct Spec {
    env: SpecEnv,
    outputs: Vec<OutputSpec>,
    arrays: Vec<String>,
}

#[derive(Debug)]
pub enum InvalidSpec {
    Instantiate(InstantiateErrorKind),
    NoOutputs,
}

pub(crate) enum SpecBuildError {
    Parse { message: String, span: Option<Span> },
    Invalid(InvalidSpec),
}

pub(crate) enum IndexCheckError {
    Footprint(String),
    Mismatch {
        array: String,
        unwritten: Vec<u64>,
        unexpected: Vec<u64>,
    },
}

impl Spec {
    pub(crate) fn parse(
        spec_text: &str,
        dims: &HashMap<String, u64>,
    ) -> Result<Self, SpecBuildError> {
        let parsed_spec =
            revolta_spec::parse_spec(spec_text).map_err(|err| SpecBuildError::Parse {
                message: err.error.to_string(),
                span: err.span,
            })?;

        let (env, outputs) = revolta_spec::instantiate(&parsed_spec, dims)
            .map_err(|err| SpecBuildError::Invalid(InvalidSpec::Instantiate(err)))?;

        // Collect each output array name once while keeping declaration order.
        let mut arrays = Vec::new();
        for output in &parsed_spec.outputs {
            if !arrays.contains(&output.array) {
                arrays.push(output.array.clone());
            }
        }

        if arrays.is_empty() {
            return Err(SpecBuildError::Invalid(InvalidSpec::NoOutputs));
        }

        Ok(Self {
            env,
            outputs,
            arrays,
        })
    }

    // Output array names in declaration order.
    pub(crate) fn arrays(&self) -> &[String] {
        &self.arrays
    }

    // Passing `sample = 0` unfolds every element in the spec.
    pub(crate) fn unfold(
        &self,
        sample: u64,
        lowering: Lowering,
    ) -> Result<SymbolicOutputs, SpecError> {
        let unfolded = revolta_spec::unfold(&self.outputs, &self.env, sample)?;
        Ok(unfolded.lower_as(lowering)?)
    }

    pub(crate) fn verify_output_indices(
        &self,
        kernel_outputs: &SymbolicOutputs,
    ) -> Result<(), IndexCheckError> {
        let footprint = revolta_spec::footprint(&self.outputs, &self.env)
            .map_err(|err| IndexCheckError::Footprint(format!("building spec: {err}")))?;

        // Compare expected spec indices against kernel-written indices for each output array.
        for array_name in &self.arrays {
            let expected_indices: BTreeSet<u64> = footprint
                .iter()
                .filter(|(array, _)| array == array_name)
                .flat_map(|(_, indices)| indices.iter().copied())
                .collect();

            let written_indices: BTreeSet<u64> = kernel_outputs
                .outputs
                .iter()
                .find(|(array, _)| array == array_name)
                .into_iter()
                .flat_map(|(_, elements)| elements.iter().map(|&(index, _)| index))
                .collect();

            let unwritten: Vec<u64> = expected_indices
                .difference(&written_indices)
                .copied()
                .collect();
            let unexpected: Vec<u64> = written_indices
                .difference(&expected_indices)
                .copied()
                .collect();
            if !unwritten.is_empty() || !unexpected.is_empty() {
                return Err(IndexCheckError::Mismatch {
                    array: array_name.clone(),
                    unwritten,
                    unexpected,
                });
            }
        }

        Ok(())
    }
}

impl fmt::Display for InvalidSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Instantiate(err) => write!(f, "{err}"),
            Self::NoOutputs => write!(f, "spec declares no output equations to check"),
        }
    }
}

impl std::error::Error for InvalidSpec {}
