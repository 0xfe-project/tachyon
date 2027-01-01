//! Cross-architecture and cross-OS object-file verification for `NjvmBackend`.
//!
//! Verifies that real Tachyon AOT modules (covering loops, V128 auto-vectorized AXPY,
//! objects/ICs, closures, try/catch, and runtime FFI calls) lower and emit valid
//! relocatable object files for Linux x86-64, Linux ARM64, macOS Darwin ARM64,
//! macOS Darwin x86-64, and Windows x86-64, and validates headers, symbols,
//! symbol prefixes, and relocations via `llvm-readobj` when available.

use std::process::Command;

use codegen_core::{OptimizationLevel, TargetSpec};
use tachyon_aot::backend::compile_with_backend;
use tachyon_aot::lower::lower_source;
use tachyon_aot::njvm_backend::{NjvmBackend, NjvmBackendConfig};
use tachyon_frontend::{ParseGoal, SourceKind};

const SAMPLE_TS: &str = r#"
function axpy(dst: number[], src: number[], s: number): number {
    for (let k = 0; k < 8; k++) {
        dst[k] = dst[k] + s * src[k];
    }
    let acc = 0;
    for (let k = 0; k < 8; k++) acc += dst[k];
    return acc;
}

function makeAdder(k: number): (x: number) => number {
    return (x: number) => x + k;
}

const a: number[] = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5];
const b: number[] = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0];
const total = axpy(a, b, 2.0);
const add3 = makeAdder(3);
let caught = "";
try {
    throw new Error("boom");
} catch (e: any) {
    caught = String(e);
}
console.log(total, add3(total), caught);
"#;

fn emit_for_target(target: TargetSpec, opt_level: OptimizationLevel) -> Vec<u8> {
    let module = lower_source(
        "cross_sample.ts",
        SAMPLE_TS,
        SourceKind::TypeScript,
        ParseGoal::Script,
    )
    .expect("lower sample TS");
    let cfg = NjvmBackendConfig {
        emit_main: true,
        fallback_js_source: None,
        enable_gpu_runtime: false,
        precompiled_gpu_kernels: Vec::new(),
        gc_stress_interval: 0,
        target,
        opt_level,
    };
    let out = compile_with_backend(&module, &NjvmBackend::new(cfg))
        .unwrap_or_else(|e| panic!("NjvmBackend failed for {:?} ({:?}): {e}", target, opt_level));
    assert!(out.compiled_functions >= 3);
    assert!(out.object_bytes.len() > 256);
    out.object_bytes
}

fn inspect_with_llvm_readobj(tag: &str, bytes: &[u8]) -> Option<String> {
    let path = std::env::temp_dir().join(format!("tachyon-cross-{tag}-{}.o", std::process::id()));
    std::fs::write(&path, bytes).ok()?;
    let out = Command::new("llvm-readobj")
        .args(["--file-headers", "--sections", "--symbols", "--relocations"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    let out = out.ok()?;
    assert!(
        out.status.success(),
        "llvm-readobj failed on {tag}:
{}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn inspect_with_llvm_objdump(tag: &str, bytes: &[u8]) -> Option<String> {
    let path = std::env::temp_dir().join(format!("tachyon-dis-{tag}-{}.o", std::process::id()));
    std::fs::write(&path, bytes).ok()?;
    let out = Command::new("llvm-objdump")
        .args(["-d"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    let out = out.ok()?;
    assert!(
        out.status.success(),
        "llvm-objdump failed on {tag}:
{}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn cross_target_linux_x86_64_elf_o2() {
    let bytes = emit_for_target(TargetSpec::linux_x86_64_native(), OptimizationLevel::O2);
    assert_eq!(&bytes[..4], b"ELF", "expected ELF magic");
    assert_eq!(
        u16::from_le_bytes([bytes[18], bytes[19]]),
        62,
        "expected EM_X86_64"
    );
    if let Some(ro) = inspect_with_llvm_readobj("linux-x86_64", &bytes) {
        assert!(ro.contains("Name: main"), "missing main symbol");
        assert!(
            ro.contains("tachyon_rt_new"),
            "missing tachyon_rt_new extern symbol"
        );
    }
}

#[test]
fn cross_target_linux_arm64_elf_o2() {
    let bytes = emit_for_target(TargetSpec::linux_arm64_native(), OptimizationLevel::O2);
    assert_eq!(&bytes[..4], b"ELF", "expected ELF magic");
    assert_eq!(
        u16::from_le_bytes([bytes[18], bytes[19]]),
        183,
        "expected EM_AARCH64"
    );
    if let Some(ro) = inspect_with_llvm_readobj("linux-arm64", &bytes) {
        assert!(ro.contains("Name: main"), "missing main symbol");
        assert!(
            ro.contains("tachyon_rt_new"),
            "missing tachyon_rt_new extern symbol"
        );
        assert!(
            ro.contains("R_AARCH64_CALL26"),
            "missing AArch64 call relocs"
        );
    }
    if let Some(dis) = inspect_with_llvm_objdump("linux-arm64", &bytes) {
        assert!(
            dis.contains("fmul") && dis.contains("fadd") && dis.contains(".2d"),
            "expected ARM64 NEON 2d vectorized AXPY instructions"
        );
    }
}

#[test]
fn cross_target_darwin_arm64_macho_o2() {
    let bytes = emit_for_target(TargetSpec::darwin_arm64_aot(), OptimizationLevel::O2);
    assert_eq!(
        &bytes[..4],
        &0xFEED_FACFu32.to_le_bytes(),
        "expected Mach-O 64 magic"
    );
    if let Some(ro) = inspect_with_llvm_readobj("darwin-arm64", &bytes) {
        assert!(ro.contains("Mach-O arm64"), "expected Mach-O arm64 header");
        assert!(
            ro.contains("_main"),
            "missing Mach-O underscore-prefixed _main symbol"
        );
        assert!(
            ro.contains("_tachyon_rt_new"),
            "missing _tachyon_rt_new extern symbol"
        );
        assert!(
            ro.contains("ARM64_RELOC_BRANCH26"),
            "missing ARM64_RELOC_BRANCH26 relocs"
        );
    }
    if let Some(dis) = inspect_with_llvm_objdump("darwin-arm64", &bytes) {
        assert!(
            dis.contains("fmul") && dis.contains("fadd") && dis.contains(".2d"),
            "expected Darwin ARM64 NEON 2d vectorized AXPY instructions"
        );
        let touches_x18 = dis.lines().any(|line| {
            line.split(|c: char| !c.is_ascii_alphanumeric())
                .any(|tok| tok == "x18" || tok == "w18")
        });
        assert!(
            !touches_x18,
            "Darwin ARM64 must preserve platform register x18"
        );
    }
}

#[test]
fn cross_target_darwin_x86_64_macho_o2() {
    let bytes = emit_for_target(TargetSpec::darwin_x86_64_aot(), OptimizationLevel::O2);
    assert_eq!(
        &bytes[..4],
        &0xFEED_FACFu32.to_le_bytes(),
        "expected Mach-O 64 magic"
    );
    if let Some(ro) = inspect_with_llvm_readobj("darwin-x86_64", &bytes) {
        assert!(
            ro.contains("Mach-O 64-bit x86-64"),
            "expected Mach-O x86-64 header"
        );
        assert!(ro.contains("_main"), "missing Mach-O _main symbol");
        assert!(
            ro.contains("_tachyon_rt_new"),
            "missing _tachyon_rt_new extern symbol"
        );
    }
}

#[test]
fn cross_target_windows_x86_64_coff_o2() {
    let bytes = emit_for_target(TargetSpec::windows_x86_64_aot(), OptimizationLevel::O2);
    assert_eq!(
        &bytes[..2],
        &0x8664u16.to_le_bytes(),
        "expected PE/COFF AMD64 machine header"
    );
    if let Some(ro) = inspect_with_llvm_readobj("windows-x86_64", &bytes) {
        assert!(ro.contains("COFF-x86-64"), "expected COFF-x86-64 format");
        assert!(ro.contains("Name: main"), "missing Win64 main symbol");
        assert!(
            ro.contains("tachyon_rt_new"),
            "missing Win64 tachyon_rt_new extern symbol"
        );
        assert!(
            ro.contains("IMAGE_REL_AMD64_REL32"),
            "missing Win64 REL32 call relocs"
        );
    }
    if let Some(dis) = inspect_with_llvm_objdump("windows-x86_64", &bytes) {
        assert!(
            dis.contains("mulpd") && dis.contains("addpd"),
            "expected Win64 SSE2 vectorized AXPY instructions"
        );
        assert!(
            dis.contains("%xmm6") && dis.contains("%xmm15"),
            "expected Win64 XMM6..XMM15 callee-saved prologue/epilogue"
        );
    }
}
