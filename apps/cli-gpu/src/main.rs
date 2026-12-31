//! `tachyon-gpu`: the Tachyon CLI with on-demand `tachyon:gpu` compute support.

use std::process::ExitCode;
use tachyon::engine::api::core::{Runtime, RuntimeError};

fn install_gpu(runtime: &Runtime) -> Result<(), RuntimeError> {
    let _ = tachyon_gpu::install_gpu_module(runtime)?;
    Ok(())
}

fn main() -> ExitCode {
    tachyon_cli::run_cli(Some(install_gpu))
}
