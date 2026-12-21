//! Parse, instantiate, unfold, and check output footprints for specifications.

use std::collections::{BTreeSet, HashMap};
use std::fmt;

use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;
use revolta_spec::{InstantiateErrorKind, OutputSpec, ParseError, SpecEnv, SpecError};

#[derive(Debug)]
pub enum InvalidSpec {
    Instantiate(InstantiateErrorKind),
    NoOutputs,
}

// Parsed specification instantiated at concrete dimensions.
#[derive(Debug)]
pub(crate) struct Spec {
    env: SpecEnv,
    outputs: Vec<OutputSpec>,
    pub(crate) arrays: Vec<String>,
}

pub(crate) enum SpecBuildError {
    Parse(ParseError),
    Invalid(InvalidSpec),
}

pub(crate) enum IndexCheckError {
    Spec(SpecError),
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
        let parsed = revolta_spec::parse_spec(spec_text).map_err(SpecBuildError::Parse)?;
        let (env, outputs) = revolta_spec::instantiate(&parsed, dims)
            .map_err(|err| SpecBuildError::Invalid(InvalidSpec::Instantiate(err)))?;

        let arrays: Vec<String> = outputs.iter().map(|output| output.array.clone()).collect();
        if arrays.is_empty() {
            return Err(SpecBuildError::Invalid(InvalidSpec::NoOutputs));
        }

        Ok(Self {
            env,
            outputs,
            arrays,
        })
    }

    pub(crate) fn verify_output_indices(
        &self,
        kernel_outputs: &SymbolicOutputs,
    ) -> Result<(), IndexCheckError> {
        let footprint =
            revolta_spec::footprint(&self.outputs, &self.env).map_err(IndexCheckError::Spec)?;

        for array_name in &self.arrays {
            let expected: BTreeSet<u64> = footprint
                .iter()
                .find(|(array, _)| array == array_name)
                .into_iter()
                .flat_map(|(_, indices)| indices.iter().copied())
                .collect();

            let written: BTreeSet<u64> = kernel_outputs
                .outputs
                .iter()
                .find(|(array, _)| array == array_name)
                .into_iter()
                .flat_map(|(_, elements)| elements.iter().map(|&(index, _)| index))
                .collect();

            let unwritten: Vec<u64> = expected.difference(&written).copied().collect();
            let unexpected: Vec<u64> = written.difference(&expected).copied().collect();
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

    pub(crate) fn unfold(
        &self,
        sample: u64,
        lowering: Lowering,
    ) -> Result<SymbolicOutputs, SpecError> {
        Ok(revolta_spec::unfold(&self.outputs, &self.env, sample)?.lower_as(lowering)?)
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
