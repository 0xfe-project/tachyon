//! Prebuilt linkerless AOT runtime host template (tachyon-stub).
//!
//! tachyonc appends a Tachyon Image v1 + 16-byte EOF trailer directly to a
//! copy of this binary — zero clang/cc/ld invocation required.

use std::process::ExitCode;

fn main() -> ExitCode {
    match tachyon_abi::load_embedded_image().and_then(|img| tachyon_abi::run_image(&img)) {
        Ok(rc) => ExitCode::from(rc as u8),
        Err(e) => {
            eprintln!("tachyon-stub error: {e}");
            ExitCode::from(1)
        }
    }
}
