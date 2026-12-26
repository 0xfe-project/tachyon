//! Dual-mode (Interpreter + AOT + gc-stress) C-ABI conformance suite for
//! `//@tachyon-struct` and `"tachyon:unsafe"`.
//!
//! Fixtures live in `tests/unsafe/c_abi_fixtures.{h,c}` and cases in
//! `tests/unsafe/cases/*.ts`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

fn compile_c_abi_fixture_so() -> PathBuf {
    static SO_PATH: OnceLock<PathBuf> = OnceLock::new();
    SO_PATH
        .get_or_init(|| {
            let root = workspace_root();
            let src = root.join("tests/unsafe/c_abi_fixtures.c");
            let out_dir = std::env::temp_dir().join("tachyon_unsafe_abi_tests");
            std::fs::create_dir_all(&out_dir).expect("create temp test dir");
            let so = out_dir.join("libtachyon_c_abi_fixtures.so");
            let cc = if Path::new("/usr/bin/clang").exists() {
                "/usr/bin/clang"
            } else {
                "cc"
            };
            let status = Command::new(cc)
                .args([
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-shared",
                    "-fPIC",
                ])
                .arg(&src)
                .arg("-o")
                .arg(&so)
                .status()
                .expect("invoke C compiler for c_abi_fixtures.c");
            assert!(status.success(), "compiling c_abi_fixtures.c failed");
            so
        })
        .clone()
}

#[test]
fn c_abi_fixture_library_compiles_cleanly() {
    let so = compile_c_abi_fixture_so();
    assert!(so.exists(), "expected fixture shared library at {}", so.display());
}
