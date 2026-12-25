//! Parse kernel and backend CLI flags into `revolta_pipeline` types.

use std::path::PathBuf;

use revolta_pipeline::{
    CanonicalBackend, EquivCheckOptions, KernelInput, LaunchSource, LeanBackend,
};

use crate::cli::{CanonicalBackendArgs, KernelArgs, LeanBackendArgs, VerifyPairArgs};

pub(crate) fn parse_kernel_input(args: &KernelArgs) -> KernelInput {
    KernelInput {
        kernel_path: args.file.clone(),
        kernel_name: args.kernel_name.clone(),
        launch_source: parse_launch(args.config_path.as_ref()),
    }
}

pub(crate) fn parse_reference_input(args: &VerifyPairArgs) -> KernelInput {
    KernelInput {
        kernel_path: args
            .reference
            .clone()
            .unwrap_or_else(|| args.kernel_args.file.clone()),
        kernel_name: args.reference_kernel.clone(),
        launch_source: parse_launch(args.reference_config.as_ref()),
    }
}

fn parse_launch(config_path: Option<&PathBuf>) -> LaunchSource {
    config_path
        .cloned()
        .map_or(LaunchSource::None, LaunchSource::JsonFile)
}

pub(crate) fn parse_canonical_backend(opts: &CanonicalBackendArgs) -> CanonicalBackend {
    CanonicalBackend {
        options: EquivCheckOptions {
            sample: opts.sample,
            verify_numeric: opts.verify_numeric,
            rewrite: opts.rewrites,
            ..EquivCheckOptions::default()
        },
    }
}

pub(crate) fn parse_lean_backend(opts: &LeanBackendArgs) -> Result<LeanBackend, String> {
    LeanBackend::new(opts.tolerance.as_deref(), opts.input_bound.as_deref(), None)
}
