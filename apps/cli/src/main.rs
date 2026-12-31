//! `tachyon`: the command-line interpreter.

use std::process::ExitCode;

fn main() -> ExitCode {
    tachyon_cli::run_cli(None)
}
