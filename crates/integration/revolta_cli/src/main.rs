//! CLI entry point for `revolta`.

mod cli;
mod error;
mod output;
mod parse_kernel;
mod parse_spec;
mod verify;

use std::io::Write as _;
use std::process::ExitCode;

use clap::Parser;
use revolta_common::logging::info;
use revolta_common::run_log::RunLog;

use cli::{Cli, Commands};
use verify::{cmd_verify_kernel, cmd_verify_pair, cmd_verify_race};

fn main() -> ExitCode {
    let cli = Cli::parse();

    let command_name = match &cli.command {
        Commands::VerifyRace(_) => "verify-race",
        Commands::VerifyKernel(_) => "verify-kernel",
        Commands::VerifyPair(_) => "verify-pair",
    };
    let log = RunLog::open(&cli.log_dir, command_name, cli.no_log_file);

    #[cfg(feature = "logging")]
    env_logger::Builder::new()
        .filter_level(cli.log_level)
        .format_timestamp(None)
        .format_target(false)
        .target(env_logger::Target::Pipe(log.tee(std::io::stderr())))
        .init();

    let mut out = log.tee(std::io::stdout());
    let run = match cli.command {
        Commands::VerifyRace(args) => cmd_verify_race(args, &mut *out),
        Commands::VerifyKernel(args) => cmd_verify_kernel(args, &mut *out),
        Commands::VerifyPair(args) => cmd_verify_pair(args, &mut *out),
    };

    let code = match run.and_then(|code| out.flush().map(|()| code)) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: failed to write output: {err}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(path) = log.path() {
        info!("log: {}", path.display());
    }
    code
}
