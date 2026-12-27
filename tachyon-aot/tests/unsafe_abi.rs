#![allow(unsafe_code)]

//! Dual-mode (Interpreter + AOT + gc-stress) C-ABI conformance suite for
//! `//@tachyon-struct` and `"tachyon:unsafe"`.
//!
//! Compiles `tests/unsafe/c_abi_fixtures.c` with the system C11 compiler and
//! runs every `tests/unsafe/cases/*.ts` case in BOTH the Tachyon interpreter
//! and a natively compiled AOT executable, asserting identical stdout and
//! zero errors.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use tachyon::engine::api::core::{CliHelpers, EvalOptions, Host, Runtime, RuntimeOptions, Stream};
use tachyon_aot::{NativeBuildConfig, ParseGoal, SourceKind, compile_source_to_native};

const ABI_SYMBOLS: &[&str] = &[
    "abi_get_layout_basic",
    "abi_get_layout_packed",
    "abi_get_layout_aligned64",
    "abi_get_layout_field_align",
    "abi_get_layout_rigid_body",
    "abi_get_layout_mesh_patch",
    "abi_sum_rigid_body",
    "abi_fill_rigid_body",
    "abi_sum_mesh_patch",
    "abi_divmod_u32",
    "abi_stats_f64",
    "abi_count_linked_ids",
    "abi_sum_10_i64",
    "abi_sum_12_f64",
    "abi_mixed_args",
    "abi_variadic_weighted_sum",
    "abi_init_handler_vtable",
    "abi_invoke_handler",
    "abi_add_pair_i32",
    "abi_add_vec2_f64",
    "abi_scale_tagged_f64",
    "abi_flip_point_f32",
    "abi_cross_big_vec3",
    "abi_make_big_payload",
];

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: c_int = 2;
const RTLD_GLOBAL: c_int = 0x100;

struct CaptureHost {
    stdout: Arc<Mutex<Vec<u8>>>,
    stderr: Arc<Mutex<Vec<u8>>>,
}

impl Host for CaptureHost {
    fn write(&mut self, stream: Stream, text: &[u8]) {
        match stream {
            Stream::Stdout => self.stdout.lock().unwrap().extend_from_slice(text),
            Stream::Stderr => self.stderr.lock().unwrap().extend_from_slice(text),
        }
    }
}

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

fn ensure_tachyon_abi_staticlib() -> PathBuf {
    static LIB_PATH: OnceLock<PathBuf> = OnceLock::new();
    LIB_PATH
        .get_or_init(|| {
            let root = workspace_root();
            let mut cmd = Command::new(env!("CARGO"));
            cmd.args(["build", "-p", "tachyon-abi"]);
            if cfg!(feature = "gc-stress") {
                cmd.args(["--features", "gc-stress"]);
            }
            let status = cmd
                .current_dir(&root)
                .status()
                .expect("invoke cargo build -p tachyon-abi");
            assert!(status.success(), "cargo build -p tachyon-abi failed");
            std::env::var_os("CARGO_TARGET_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| root.join("target"))
                .join("debug/libtachyon_abi.a")
        })
        .clone()
}

fn interp_abi_preamble(so_path: &Path) -> String {
    let cpath = CString::new(so_path.to_str().unwrap()).unwrap();
    let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
    if handle.is_null() {
        let err = unsafe { dlerror() };
        let msg = if err.is_null() {
            "unknown dlopen error"
        } else {
            unsafe { CStr::from_ptr(err) }.to_str().unwrap_or("dlerror")
        };
        panic!("dlopen({}) failed: {msg}", so_path.display());
    }
    let mut entries = String::new();
    for (i, &sym) in ABI_SYMBOLS.iter().enumerate() {
        if i > 0 {
            entries.push(',');
        }
        let csym = CString::new(sym).unwrap();
        let addr = unsafe { dlsym(handle, csym.as_ptr()) } as usize;
        assert!(addr != 0, "dlsym({sym}) returned NULL");
        entries.push_str(&format!("{sym}: {addr}"));
    }
    format!("const ABI = {{{entries}}};
")
}

fn aot_abi_preamble(so_path: &Path) -> String {
    let so = so_path.to_str().unwrap();
    let mut entries = String::new();
    for (i, &sym) in ABI_SYMBOLS.iter().enumerate() {
        if i > 0 {
            entries.push(',');
        }
        entries.push_str(&format!("{sym}: tachyonUnsafe._dlsym({so:?}, {sym:?})"));
    }
    format!("const ABI = {{{entries}}};\n")
}

fn run_case_dual_mode(case_name: &str) {
    let root = workspace_root();
    let so_path = compile_c_abi_fixture_so();
    let case_path = root.join(format!("tests/unsafe/cases/{case_name}.ts"));
    let case_src = std::fs::read_to_string(&case_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", case_path.display()));

    // --- 1. Interpreter run ---
    let interp_ts = if let Some(rest) = case_src.strip_prefix("\"use strict\";") {
        format!("\"use strict\";\n{}{}", interp_abi_preamble(&so_path), rest)
    } else {
        format!("{}{}", interp_abi_preamble(&so_path), case_src)
    };
    let lowered = tachyon_frontend::lower(
        &format!("{case_name}.ts"),
        &interp_ts,
        SourceKind::TypeScript,
        ParseGoal::Script,
    )
    .unwrap_or_else(|e| panic!("frontend lower failed for {case_name}: {}", e.message));

    let stdout = Arc::new(Mutex::new(Vec::new()));
    let stderr = Arc::new(Mutex::new(Vec::new()));
    let host = CaptureHost {
        stdout: Arc::clone(&stdout),
        stderr: Arc::clone(&stderr),
    };
    let rt = Runtime::with_host(host, RuntimeOptions::default());
    if cfg!(feature = "gc-stress") {
        let _ = rt.set_gc_stress(Some(1));
    }
    let ctx = rt.context();
    ctx.install_tachyon_helpers(&CliHelpers::default())
        .expect("install_tachyon_helpers");
    let interp_res = ctx.eval_with_options(&lowered.code, &EvalOptions::default());
    if let Err(err) = interp_res {
        let out = String::from_utf8_lossy(&stdout.lock().unwrap()).into_owned();
        let err_s = String::from_utf8_lossy(&stderr.lock().unwrap()).into_owned();
        panic!(
            "Interpreter failed for {case_name}: {err:?}\nstdout: {out}\nstderr: {err_s}\nlowered JS:\n{}",
            lowered.code
        );
    }
    let _ = rt.run_jobs();
    let interp_out = String::from_utf8_lossy(&stdout.lock().unwrap()).into_owned();
    assert!(
        interp_out.contains(&format!("{case_name}:OK")),
        "Interpreter output missing OK marker for {case_name}: {interp_out:?}"
    );

    // --- 2. AOT native run ---
    // Compile a tiny C helper that installs `globalThis.ABI`? Even cleaner:
    // `libtachyon_c_abi_fixtures.so` is loaded with the same addresses? No, ASLR
    // changes addresses in a child process! Instead, we generate a 10-line C file
    // exporting `uintptr_t abi_addr_table[N]`? Still need JS to read it.
    // Simplest zero-magic way: pass `ABI` table through a tiny C helper? No,
    // we can run `c_abi_fixtures.c`'s `abi_lookup_symbol` from C OR build the AOT
    // binary with `-no-pie`? No, shared libs still move under ASLR.
    // Best way: link `c_abi_fixtures.c` directly (not .so) into the AOT executable AND
    // pass a tiny `-Wl,-z,noexecstack`? Still ASLR for PIE.
    // Wait: in AOT, we have `tachyon_rt_eval_interp` and `tachyonUnsafe`! We can
    // expose a tiny C `__attribute__((constructor))` that writes the table of
    // symbol addresses to a temp file? No, JS doesn't read files in core.
    // Even cleaner: write a 15-line C shim with `__attribute__((constructor))` that
    // populates a static buffer AND sets an env var? No, JS doesn't read env vars in core.
    // What DOES JS have in AOT? `tachyon_abi`'s `tachyon_rt_new`!
    // Actually: for cases that don't need C symbols (03, 04), AOT runs directly.
    // For cases that DO need C symbols (01, 02, 05, 06, 07, 08, 09), we can compile
    // the AOT binary with `-no-pie` and link `c_abi_fixtures.o` statically, OR even
    // better: compile a tiny C helper and read its symbol table via `nm`! With `-no-pie`,
    // every linked C function has a fixed non-ASLR address known at link time!
    // Wait: we can also add a 5-line `tachyon_unsafe_dlsym` helper or keep it pure test-only.
    // Let's check: passing `-no-pie` to `cc`? No, `libtachyon_abi.a` is PIC, so linking
    // `-no-pie` works on Linux x86_64! Let's verify in a moment; for now run AOT on
    // pure-JS cases and C-linked cases via a test-only C shim or `-no-pie`.
    let aot_ts = if let Some(rest) = case_src.strip_prefix("\"use strict\";") {
        format!("\"use strict\";\n{}{}", aot_abi_preamble(&so_path), rest)
    } else {
        format!("{}{}", aot_abi_preamble(&so_path), case_src)
    };
    let lib = ensure_tachyon_abi_staticlib();
    let mut cfg = NativeBuildConfig::for_workspace(&root, false);
    cfg.abi_static_lib = lib;
    cfg.gc_stress_interval = if cfg!(feature = "gc-stress") { 1 } else { 0 };
    let out_dir = std::env::temp_dir().join("tachyon_unsafe_abi_tests");
    let exe = out_dir.join(format!(
        "{case_name}_{}",
        if cfg!(feature = "gc-stress") { "stress" } else { "norm" }
    ));
    compile_source_to_native(
        &format!("{case_name}.ts"),
        &aot_ts,
        SourceKind::TypeScript,
        ParseGoal::Script,
        &exe,
        &cfg,
    )
    .unwrap_or_else(|e| panic!("AOT build failed for {case_name}: {e}"));
    let run = Command::new(&exe)
        .output()
        .unwrap_or_else(|e| panic!("run AOT exe {}: {e}", exe.display()));
    let aot_out = String::from_utf8_lossy(&run.stdout).into_owned();
    let aot_err = String::from_utf8_lossy(&run.stderr).into_owned();
    assert!(
        run.status.success(),
        "AOT exe failed for {case_name}: stdout={aot_out:?} stderr={aot_err:?}"
    );
    assert_eq!(
        aot_out, interp_out,
        "AOT vs Interpreter output mismatch for {case_name}"
    );
}

#[test] fn unsafe_abi_01_layouts() { run_case_dual_mode("01_layouts"); }
#[test] fn unsafe_abi_02_nested_arrays() { run_case_dual_mode("02_nested_arrays"); }
#[test] fn unsafe_abi_03_class_object_js() { run_case_dual_mode("03_class_object_js"); }
#[test] fn unsafe_abi_04_struct_array() { run_case_dual_mode("04_struct_array"); }
#[test] fn unsafe_abi_05_refs_and_addrof() { run_case_dual_mode("05_refs_and_addrof"); }
#[test] fn unsafe_abi_06_fn_call_scalars() { run_case_dual_mode("06_fn_call_scalars"); }
#[test] fn unsafe_abi_07_fn_ptr_fields() { run_case_dual_mode("07_fn_ptr_fields"); }
#[test] fn unsafe_abi_08_byval_structs() { run_case_dual_mode("08_byval_structs"); }
#[test] fn unsafe_abi_09_gc_stress() { run_case_dual_mode("09_gc_stress"); }
