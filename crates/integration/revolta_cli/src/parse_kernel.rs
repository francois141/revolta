//! Parse kernel and backend CLI flags into `revolta_pipeline` types.

use revolta_pipeline::{CanonicalBackend, KernelInput, LaunchSource, LeanBackend};

use crate::cli::{CanonicalBackendArgs, KernelArgs, LeanBackendArgs};

pub(crate) fn parse_kernel_input(args: &KernelArgs) -> KernelInput {
    KernelInput {
        kernel_path: args.file.clone(),
        kernel_name: args.kernel_name.clone(),
        launch_source: args
            .config_path
            .clone()
            .map_or(LaunchSource::None, LaunchSource::JsonFile),
    }
}

pub(crate) fn parse_canonical_backend(opts: &CanonicalBackendArgs) -> CanonicalBackend {
    CanonicalBackend::default()
        .with_sample_limit((opts.sample > 0).then_some(opts.sample))
        .with_numeric_verification(opts.verify_numeric)
        .with_activation_rewrites(!opts.no_rewrites)
}

pub(crate) fn parse_lean_backend(opts: &LeanBackendArgs) -> Result<LeanBackend, String> {
    LeanBackend::new(opts.tolerance.as_deref(), opts.input_bound.as_deref(), None)
        .map_err(|err| err.to_string())
}
