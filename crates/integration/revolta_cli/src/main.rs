//! Revolta CLI: the pipeline's two entry points, `verify-race <file>` (any ISA's kernel through
//! the graph checks) and `verify-kernel <file>` (those checks, then its outputs against a spec).

mod cli;
mod commands;
mod config;
mod output;
mod spec;

use std::process::ExitCode;

use clap::Parser;
use revolta_common::run_log;

use cli::{Cli, Commands};
use commands::{cmd_verify_kernel, cmd_verify_race};

fn main() -> ExitCode {
    let cli = Cli::parse();

    let command_name = match &cli.command {
        Commands::VerifyRace(_) => "verify-race",
        Commands::VerifyKernel(_) => "verify-kernel",
    };
    let mut log = run_log::RunLog::open(&cli.log_dir, command_name, cli.no_log_file);

    #[cfg(feature = "logging")]
    env_logger::Builder::new()
        .filter_level(cli.log_level.into())
        .format_timestamp(None)
        .format_target(false)
        .target(env_logger::Target::Pipe(log.tee(std::io::stderr())))
        .init();

    let code = match cli.command {
        Commands::VerifyRace(args) => cmd_verify_race(args, &mut log),
        Commands::VerifyKernel(args) => cmd_verify_kernel(args, &mut log),
    };

    if let Some(path) = log.path() {
        eprintln!("log: {}", path.display());
    }
    code
}
