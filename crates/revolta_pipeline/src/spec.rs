//! Parse, instantiate, unfold, and check output footprints for specifications.

use std::cmp::Ordering;
use std::collections::HashMap;

use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;
use revolta_spec::{Instance, SpecError};

// Parsed specification instantiated at concrete dimensions.
#[derive(Debug)]
pub(crate) struct Spec {
    instance: Instance,
    pub(crate) arrays: Vec<String>,
}

pub(crate) enum SpecBuildError {
    Compile(SpecError),
    Instantiate(SpecError),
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
        let spec = revolta_spec::compile(spec_text).map_err(SpecBuildError::Compile)?;
        let instance = revolta_spec::instantiate(&spec, dims, &HashMap::new())
            .map_err(SpecBuildError::Instantiate)?;

        let arrays = instance.outputs.iter().map(|t| t.0.clone()).collect();
        Ok(Self { instance, arrays })
    }

    pub(crate) fn verify_output_indices(
        &self,
        kernel_outputs: &SymbolicOutputs,
    ) -> Result<(), IndexCheckError> {
        let footprint = revolta_spec::footprint(&self.instance).map_err(IndexCheckError::Spec)?;

        for (revolta_spec::TensorName(array), expected) in footprint {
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
        let sample = match sample {
            0 => revolta_spec::Sample::All,
            n => revolta_spec::Sample::First(n),
        };
        Ok(revolta_spec::unfold(&self.instance, sample)?.lower(lowering)?)
    }
}
