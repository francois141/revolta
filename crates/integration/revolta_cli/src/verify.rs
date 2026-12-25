//! Subcommand orchestration calling `revolta_pipeline` verification entry points.

use std::io::{self, Write};
use std::process::ExitCode;

use revolta_pipeline::{
    CanonicalBackend, EquivCheckOptions, verify_against_kernel, verify_kernel_canonical,
    verify_kernel_lean, verify_race,
};

use crate::cli::{KernelArgs, VerifyKernelArgs, VerifyPairArgs};
use crate::error::{emit_error, report_output_error, report_pipeline_failure};
use crate::output::{
    report_canonical_verified, report_lean_verified, report_pair_verified, report_race_verified,
};
use crate::parse_kernel::{
    parse_canonical_backend, parse_kernel_input, parse_lean_backend, parse_reference_input,
};
use crate::parse_spec::parse_spec_input;

pub(crate) fn cmd_verify_race(args: KernelArgs, out: &mut dyn Write) -> io::Result<ExitCode> {
    let input = parse_kernel_input(&args);

    let output_result = match verify_race(&input) {
        Ok(kernel) => report_race_verified(out, &args, &kernel),
        Err(err) => return report_pipeline_failure(out, &args, err),
    };

    match output_result {
        Ok(()) => Ok(ExitCode::SUCCESS),
        Err(err) => report_output_error(out, err),
    }
}

pub(crate) fn cmd_verify_kernel(
    args: VerifyKernelArgs,
    out: &mut dyn Write,
) -> io::Result<ExitCode> {
    let spec = match parse_spec_input(args.spec.as_deref(), &args.dims) {
        Ok(spec) => spec,
        Err(err) => return emit_error(out, &err),
    };
    let input = parse_kernel_input(&args.kernel_args);

    let output_result = if args.use_lean {
        let backend = match parse_lean_backend(&args.lean_backend_args) {
            Ok(backend) => backend,
            Err(err) => return emit_error(out, &err),
        };
        match verify_kernel_lean(&input, &spec, &backend) {
            Ok(verified) => report_lean_verified(
                out,
                &args.kernel_args,
                args.lean_backend_args.output_path.as_deref(),
                &verified,
            ),
            Err(err) => return report_pipeline_failure(out, &args.kernel_args, err),
        }
    } else {
        let backend = parse_canonical_backend(&args.canonical_backend_args);
        match verify_kernel_canonical(&input, &spec, &backend) {
            Ok(verified) => report_canonical_verified(out, &args.kernel_args, &verified),
            Err(err) => return report_pipeline_failure(out, &args.kernel_args, err),
        }
    };

    match output_result {
        Ok(()) => Ok(ExitCode::SUCCESS),
        Err(err) => report_output_error(out, err),
    }
}

pub(crate) fn cmd_verify_pair(args: VerifyPairArgs, out: &mut dyn Write) -> io::Result<ExitCode> {
    let input = parse_kernel_input(&args.kernel_args);
    let reference = parse_reference_input(&args);
    let backend = CanonicalBackend {
        options: EquivCheckOptions {
            sample: args.sample_args.sample,
            ..EquivCheckOptions::default()
        },
    };

    let output_result = match verify_against_kernel(&input, &reference, &backend) {
        Ok(verified) => report_pair_verified(out, &args.kernel_args, &verified),
        Err(err) => return report_pipeline_failure(out, &args.kernel_args, err),
    };

    match output_result {
        Ok(()) => Ok(ExitCode::SUCCESS),
        Err(err) => report_output_error(out, err),
    }
}
