//! Parse, instantiate, unfold, and check output footprints for specifications.

use std::cmp::Ordering;
use std::collections::HashMap;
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
        indices: &HashMap<String, Vec<i64>>,
    ) -> Result<Self, SpecBuildError> {
        let parsed = revolta_spec::parse_spec(spec_text).map_err(SpecBuildError::Parse)?;
        let (env, outputs) = revolta_spec::instantiate_with_indices(&parsed, dims, indices)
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

        for (array, expected) in footprint {
            let written = kernel_outputs.array(&array).unwrap_or(&[]);
            let (mut unwritten, mut unexpected) = (Vec::new(), Vec::new());
            let (mut exp, mut act) = (expected.as_slice(), written);
            while let ([e, er @ ..], [(a, _), ar @ ..]) = (exp, act) {
                match e.cmp(a) {
                    Ordering::Equal => {
                        exp = er;
                        act = ar;
                    }
                    Ordering::Less => {
                        unwritten.push(*e);
                        exp = er;
                    }
                    Ordering::Greater => {
                        unexpected.push(*a);
                        act = ar;
                    }
                }
            }
            unwritten.extend_from_slice(exp);
            unexpected.extend(act.iter().map(|&(a, _)| a));
            if !unwritten.is_empty() || !unexpected.is_empty() {
                return Err(IndexCheckError::Mismatch {
                    array,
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
        Ok(revolta_spec::unfold(&self.outputs, &self.env, sample)?.lower(lowering)?)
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
