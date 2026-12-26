//! Native Linux compilation and static linking driver for Tachyon AOT.
//!
//! Invokes `/usr/bin/clang` (or `/usr/bin/cc`) with mandatory `-std=c11 -ffp-contract=off`
//! and statically links generated C11 code against `libtachyon_abi.a`.

use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;

use tachyon_frontend::{ParseGoal, SourceKind};

use codegen_core::OptimizationLevel;

use crate::backend::compile_with_backend;
use crate::c_backend::{CBackend, CBackendConfig, CBackendOutput};
use crate::lower::lower_with_source;
use crate::njvm_backend::{NjvmBackend, NjvmBackendConfig, NjvmBackendOutput, host_target_spec};

/// Code generation backend selected for native compilation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum NativeBackendKind {
    /// Emit C11 source and compile via clang/cc (default).
    #[default]
    C,
    /// Emit relocatable ELF64/Mach-O/COFF object code directly via NJVM-IR v2 + aot-core.
    Njvm,
}

/// Build configuration for compiling JS/TS source into a Linux native executable.
#[derive(Clone, Debug)]
pub struct NativeBuildConfig {
    /// Path to C compiler (`/usr/bin/clang` or `/usr/bin/cc`).
    pub cc: PathBuf,
    /// Directory containing `tachyon_abi_v1.h`.
    pub abi_include_dir: PathBuf,
    /// Path to `libtachyon_abi.a`.
    pub abi_static_lib: PathBuf,
    /// C optimization level (e.g. `"-O2"`, `"-O3"`, `"-O0"`).
    pub opt_level: String,
    /// Compile-time GC stress interval (`TACHYON_GC_STRESS_INTERVAL`).
    pub gc_stress_interval: u32,
    /// Strip the symbols and debug sections from the linked executable.
    pub strip: bool,
    /// Optional path to keep the generated C file for inspection (or `.o` path for NJVM).
    pub keep_c_path: Option<PathBuf>,
    /// Backend used to lower AOT IR to native code (`C` or `Njvm`).
    pub backend: NativeBackendKind,
}

impl NativeBuildConfig {
    /// Builds default configuration pointing at a tachyon workspace root.
    #[must_use]
    pub fn for_workspace(workspace_root: &Path, release: bool) -> Self {
        let cc = if Path::new("/usr/bin/clang").exists() {
            PathBuf::from("/usr/bin/clang")
        } else {
            PathBuf::from("/usr/bin/cc")
        };
        let profile = if release { "release" } else { "debug" };
        Self {
            cc,
            abi_include_dir: workspace_root.join("tachyon-abi/include"),
            abi_static_lib: workspace_root.join(format!("target/{profile}/libtachyon_abi.a")),
            opt_level: if release {
                "-O3".to_owned()
            } else {
                "-O2".to_owned()
            },
            gc_stress_interval: 0,
            strip: release,
            keep_c_path: None,
            backend: NativeBackendKind::C,
        }
    }
}

/// Result of compiling and linking a native executable.
#[derive(Clone, Debug)]
pub struct NativeBuildArtifact {
    pub executable: PathBuf,
    pub c_source_path: PathBuf,
    pub cflags: Vec<String>,
    pub c_output: CBackendOutput,
    pub njvm_output: Option<NjvmBackendOutput>,
}

/// Error returned by the native build driver.
#[derive(Clone, Debug)]
pub struct NativeBuildError {
    pub message: String,
}

impl fmt::Display for NativeBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for NativeBuildError {}

/// Compiles JS/TS source through tsrs + Tachyon AOT IR + CBackend + clang/cc into a native executable.
pub fn compile_source_to_native(
    filename: &str,
    source: &str,
    source_kind: SourceKind,
    goal: ParseGoal,
    output_exe: &Path,
    config: &NativeBuildConfig,
) -> Result<NativeBuildArtifact, NativeBuildError> {
    let (fallback_js, module) =
        lower_with_source(filename, source, source_kind, goal).map_err(|e| NativeBuildError {
            message: format!("AOT IR lowering failed: {e}"),
        })?;

    if config.backend == NativeBackendKind::Njvm {
        return compile_module_with_njvm(
            &module,
            Some(fallback_js.into_owned()),
            output_exe,
            config,
        );
    }

    let c_cfg = CBackendConfig {
        emit_main: true,
        fallback_js_source: Some(fallback_js.into_owned()),
        gc_stress_interval: config.gc_stress_interval,
    };
    let c_output =
        compile_with_backend(&module, &CBackend::new(c_cfg)).map_err(|e| NativeBuildError {
            message: format!("CBackend emission failed: {e}"),
        })?;

    let c_source_path = config
        .keep_c_path
        .clone()
        .unwrap_or_else(|| output_exe.with_extension("c"));
    if let Some(parent) = c_source_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Some(parent) = output_exe.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(&c_source_path, &c_output.source).map_err(|e| NativeBuildError {
        message: format!("failed to write {}: {e}", c_source_path.display()),
    })?;

    if !config.abi_static_lib.exists() {
        return Err(NativeBuildError {
            message: format!(
                "static ABI library not found at {} (run cargo build -p tachyon-abi)",
                config.abi_static_lib.display()
            ),
        });
    }

    let mut cflags = c_output.required_cflags.clone();
    // Always enforce -ffp-contract=off regardless of caller overrides.
    if !cflags.iter().any(|f| f == "-ffp-contract=off") {
        cflags.push("-ffp-contract=off".to_owned());
    }
    cflags.push(config.opt_level.clone());
    cflags.push("-Wall".to_owned());
    cflags.push("-Wno-unused-function".to_owned());
    cflags.push("-Wno-unused-label".to_owned());
    cflags.push(format!("-I{}", config.abi_include_dir.display()));
    // Drop the parts of the static ABI library and the generated C the
    // program never reaches.
    cflags.push("-ffunction-sections".to_owned());
    cflags.push("-fdata-sections".to_owned());

    let mut linker_args = vec!["-Wl,--gc-sections".to_owned()];
    if config.strip {
        linker_args.push("-Wl,--strip-all".to_owned());
    }

    let mut cmd = Command::new(&config.cc);
    cmd.args(&cflags)
        .arg(&c_source_path)
        .arg(&config.abi_static_lib)
        .args(&linker_args)
        .args(["-lm", "-lpthread", "-ldl", "-o"])
        .arg(output_exe);

    let out = cmd.output().map_err(|e| NativeBuildError {
        message: format!("failed to invoke C compiler {}: {e}", config.cc.display()),
    })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(NativeBuildError {
            message: format!(
                "C compilation/linking failed (status {:?}):
{stderr}",
                out.status.code()
            ),
        });
    }

    Ok(NativeBuildArtifact {
        executable: output_exe.to_path_buf(),
        c_source_path,
        cflags,
        c_output,
        njvm_output: None,
    })
}

fn compile_module_with_njvm(
    module: &crate::module::AotModule,
    fallback_js_source: Option<String>,
    output_exe: &Path,
    config: &NativeBuildConfig,
) -> Result<NativeBuildArtifact, NativeBuildError> {
    let opt_level = match config.opt_level.as_str() {
        "-O0" => OptimizationLevel::O0,
        "-O1" => OptimizationLevel::O1,
        _ => OptimizationLevel::O2,
    };
    let njvm_cfg = NjvmBackendConfig {
        emit_main: true,
        fallback_js_source,
        gc_stress_interval: config.gc_stress_interval,
        target: host_target_spec(),
        opt_level,
    };
    let njvm_output =
        compile_with_backend(module, &NjvmBackend::new(njvm_cfg)).map_err(|e| NativeBuildError {
            message: format!("NjvmBackend emission failed: {e}"),
        })?;

    let obj_path = config
        .keep_c_path
        .clone()
        .unwrap_or_else(|| output_exe.with_extension("o"));
    if let Some(parent) = obj_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Some(parent) = output_exe.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(&obj_path, &njvm_output.object_bytes).map_err(|e| NativeBuildError {
        message: format!("failed to write {}: {e}", obj_path.display()),
    })?;

    if !config.abi_static_lib.exists() {
        return Err(NativeBuildError {
            message: format!(
                "static ABI library not found at {} (run cargo build -p tachyon-abi)",
                config.abi_static_lib.display()
            ),
        });
    }

    let mut linker_args = Vec::new();
    let mut sys_libs: Vec<&str> = Vec::new();
    #[cfg(target_os = "macos")]
    {
        linker_args.push("-Wl,-dead_strip".to_owned());
        if config.strip {
            linker_args.push("-Wl,-x".to_owned());
        }
        sys_libs.extend(["-lm", "-lpthread"]);
    }
    #[cfg(target_os = "windows")]
    {
        linker_args.push("-Wl,--gc-sections".to_owned());
        if config.strip {
            linker_args.push("-Wl,--strip-all".to_owned());
        }
        sys_libs.extend(["-lws2_32", "-luserenv", "-lbcrypt", "-lntdll"]);
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        linker_args.push("-Wl,--gc-sections".to_owned());
        if config.strip {
            linker_args.push("-Wl,--strip-all".to_owned());
        }
        sys_libs.extend(["-lm", "-lpthread", "-ldl"]);
    }

    let mut cmd = Command::new(&config.cc);
    cmd.arg(&obj_path)
        .arg(&config.abi_static_lib)
        .args(&linker_args)
        .args(&sys_libs)
        .arg("-o")
        .arg(output_exe);

    let out = cmd.output().map_err(|e| NativeBuildError {
        message: format!("failed to invoke linker {}: {e}", config.cc.display()),
    })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(NativeBuildError {
            message: format!(
                "NJVM object linking failed (status {:?}):\n{stderr}",
                out.status.code()
            ),
        });
    }

    let c_output = CBackendOutput {
        source: String::new(),
        required_cflags: Vec::new(),
        compiled_functions: njvm_output.compiled_functions,
        fallback_functions: njvm_output.fallback_functions,
        uses_hybrid_fallback: njvm_output.uses_hybrid_fallback,
    };

    Ok(NativeBuildArtifact {
        executable: output_exe.to_path_buf(),
        c_source_path: obj_path,
        cflags: Vec::new(),
        c_output,
        njvm_output: Some(njvm_output),
    })
}
