//! Native compilation and static linking driver for Tachyon AOT.
//!
//! Lowers JavaScript/TypeScript through tsrs + Tachyon AOT IR directly into a
//! relocatable native object file (`.o` / `.obj`) via `NjvmBackend` (NJVM-IR v2 +
//! `aot-core`) and statically links it against `libtachyon_abi.a`.

use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;

use codegen_core::OptimizationLevel;
use tachyon_frontend::{ParseGoal, SourceKind};

use crate::backend::compile_with_backend;
use crate::lower::lower_direct;
use crate::njvm_backend::{
    NjvmBackend, NjvmBackendConfig, NjvmBackendOutput, PrecompiledGpuKernel, host_target_spec,
};

/// Build configuration for compiling JS/TS source into a native executable.
#[derive(Clone, Debug)]
pub struct NativeBuildConfig {
    /// Path to system linker driver (`/usr/bin/clang` or `/usr/bin/cc`) used only for final linking.
    pub linker: PathBuf,
    /// Path to `libtachyon_abi.a` (used when falling back to system linker).
    pub abi_static_lib: PathBuf,
    /// Optional path to prebuilt `tachyon-stub` runtime host binary for zero-linker packing.
    pub stub_exe: Option<PathBuf>,
    /// Force system linker even when `stub_exe` is available.
    pub force_linker: bool,
    /// NJVM optimization level (`O0` / `O1` / `O2` / `O3`).
    pub opt_level: OptimizationLevel,
    /// Compile-time GC stress interval (`TACHYON_GC_STRESS_INTERVAL`).
    pub gc_stress_interval: u32,
    /// Strip symbols and debug sections from the linked executable.
    pub strip: bool,
    /// Optional path to keep the emitted object file (`.o` / `.obj`) for inspection.
    pub keep_obj_path: Option<PathBuf>,
    /// Extra linker arguments (e.g. shared libraries or rpath for FFI tests).
    pub extra_linker_args: Vec<String>,
}

impl NativeBuildConfig {
    /// Builds default configuration pointing at a tachyon workspace root.
    #[must_use]
    pub fn for_workspace(workspace_root: &Path, release: bool) -> Self {
        let linker = if Path::new("/usr/bin/clang").exists() {
            PathBuf::from("/usr/bin/clang")
        } else {
            PathBuf::from("/usr/bin/cc")
        };
        let profile = if release { "release" } else { "debug" };
        let stub_exe = if release {
            let compact = workspace_root.join("target/stub/tachyon-stub");
            if compact.exists() {
                compact
            } else {
                workspace_root.join("target/release/tachyon-stub")
            }
        } else {
            workspace_root.join("target/debug/tachyon-stub")
        };
        Self {
            linker,
            abi_static_lib: workspace_root.join(format!("target/{profile}/libtachyon_abi.a")),
            stub_exe: Some(stub_exe),
            force_linker: false,
            opt_level: if release {
                OptimizationLevel::O3
            } else {
                OptimizationLevel::O2
            },
            gc_stress_interval: 0,
            strip: release,
            keep_obj_path: None,
            extra_linker_args: Vec::new(),
        }
    }
}

/// Result of compiling and linking a native executable.
#[derive(Clone, Debug)]
pub struct NativeBuildArtifact {
    pub executable: PathBuf,
    pub object_path: PathBuf,
    pub njvm_output: NjvmBackendOutput,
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

/// Compiles JS/TS source through tsrs + Tachyon AOT IR + `NjvmBackend` into a native executable.
/// Compiles JS/TS source directly into a linkerless `Tachyon Image v1` byte buffer
/// suitable for appending to `tachyon-stub` or a custom host stub such as `xmas-stub`.
fn gpu_format_for_target(target: codegen_core::TargetSpec) -> tachyon_gpu::GpuTargetFormat {
    match target.os {
        codegen_core::TargetOs::Darwin | codegen_core::TargetOs::Ios => {
            tachyon_gpu::GpuTargetFormat::Metal
        }
        _ => tachyon_gpu::GpuTargetFormat::Spirv,
    }
}

fn compile_precompiled_gpu_kernels(
    filename: &str,
    source: &str,
    metadata: &tachyon_frontend::TachyonMetadata,
    target: codegen_core::TargetSpec,
) -> Result<Vec<PrecompiledGpuKernel>, NativeBuildError> {
    if metadata.gpu_kernels.is_empty() {
        return Ok(Vec::new());
    }
    let format = gpu_format_for_target(target);
    let compiled = tachyon_gpu::compile_ts_gpu_module_for_format(filename, source, &[], format)
        .map_err(|e| NativeBuildError {
            message: format!("GPU kernel compilation failed: {e}"),
        })?;
    Ok(compiled
        .kernels
        .into_iter()
        .map(|k| PrecompiledGpuKernel {
            name: k.spec.name,
            format: k.format,
            workgroup_size: k.spec.workgroup_size,
            param_size: k.param_size,
            blob: k.blob,
            blob_len: k.blob_len,
        })
        .collect())
}

fn maybe_emit_fallback_js(
    filename: &str,
    source: &str,
    source_kind: SourceKind,
    goal: ParseGoal,
    metadata: &tachyon_frontend::TachyonMetadata,
    module: &crate::module::AotModule,
) -> Result<Option<String>, NativeBuildError> {
    let needs_fallback = module.functions.iter().any(|f| !f.is_compiled())
        || !metadata.struct_layouts.is_empty()
        || !metadata.gpu_kernels.is_empty()
        || !metadata.gpu_shared_vars.is_empty()
        || source.contains("tachyon:unsafe")
        || source.contains("tachyon:gpu");
    if !needs_fallback {
        return Ok(None);
    }
    let lowered = tachyon_frontend::lower(filename, source, source_kind, goal).map_err(|e| {
        NativeBuildError {
            message: format!("fallback JS emit failed: {e}"),
        }
    })?;
    Ok(Some(lowered.code))
}

pub fn compile_source_to_image(
    filename: &str,
    source: &str,
    source_kind: SourceKind,
    goal: ParseGoal,
    opt_level: OptimizationLevel,
    gc_stress_interval: u32,
) -> Result<(Vec<u8>, NjvmBackendOutput), NativeBuildError> {
    let (metadata, module) =
        lower_direct(filename, source, source_kind, goal).map_err(|e| NativeBuildError {
            message: format!("AOT IR lowering failed: {e}"),
        })?;

    let target = host_target_spec();
    let enable_gpu_runtime = !metadata.gpu_kernels.is_empty()
        || !metadata.gpu_shared_vars.is_empty()
        || source.contains("tachyon:gpu");
    let precompiled_gpu_kernels =
        compile_precompiled_gpu_kernels(filename, source, &metadata, target)?;
    let fallback_js_source =
        maybe_emit_fallback_js(filename, source, source_kind, goal, &metadata, &module)?;
    let njvm_cfg = NjvmBackendConfig {
        emit_main: true,
        fallback_js_source,
        enable_gpu_runtime,
        precompiled_gpu_kernels,
        gc_stress_interval,
        target,
        opt_level,
    };
    let njvm_output = compile_with_backend(&module, &NjvmBackend::new(njvm_cfg)).map_err(|e| {
        NativeBuildError {
            message: format!("NjvmBackend emission failed: {e}"),
        }
    })?;
    let image_bytes = njvm_output
        .image_bytes
        .clone()
        .ok_or_else(|| NativeBuildError {
            message: "NjvmBackend did not produce a Tachyon Image v1".to_owned(),
        })?;
    Ok((image_bytes, njvm_output))
}

pub fn compile_source_to_native(
    filename: &str,
    source: &str,
    source_kind: SourceKind,
    goal: ParseGoal,
    output_exe: &Path,
    config: &NativeBuildConfig,
) -> Result<NativeBuildArtifact, NativeBuildError> {
    let (metadata, module) =
        lower_direct(filename, source, source_kind, goal).map_err(|e| NativeBuildError {
            message: format!("AOT IR lowering failed: {e}"),
        })?;

    let target = host_target_spec();
    let enable_gpu_runtime = !metadata.gpu_kernels.is_empty()
        || !metadata.gpu_shared_vars.is_empty()
        || source.contains("tachyon:gpu");
    let precompiled_gpu_kernels =
        compile_precompiled_gpu_kernels(filename, source, &metadata, target)?;
    let fallback_js_source =
        maybe_emit_fallback_js(filename, source, source_kind, goal, &metadata, &module)?;
    let njvm_cfg = NjvmBackendConfig {
        emit_main: true,
        fallback_js_source,
        enable_gpu_runtime,
        precompiled_gpu_kernels,
        gc_stress_interval: config.gc_stress_interval,
        target,
        opt_level: config.opt_level,
    };
    let njvm_output = compile_with_backend(&module, &NjvmBackend::new(njvm_cfg)).map_err(|e| {
        NativeBuildError {
            message: format!("NjvmBackend emission failed: {e}"),
        }
    })?;

    let default_ext = if cfg!(target_os = "windows") {
        "obj"
    } else {
        "o"
    };
    let obj_path = config
        .keep_obj_path
        .clone()
        .unwrap_or_else(|| output_exe.with_extension(default_ext));
    if let Some(parent) = output_exe.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if config.keep_obj_path.is_some() {
        if let Some(parent) = obj_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(&obj_path, &njvm_output.object_bytes).map_err(|e| NativeBuildError {
            message: format!("failed to write {}: {e}", obj_path.display()),
        })?;
    }

    // Linkerless fast path: pack Tachyon Image directly onto prebuilt `tachyon-stub` (zero clang/ld!).
    if !config.force_linker
        && config.extra_linker_args.is_empty()
        && let Some(stub_path) = &config.stub_exe
        && stub_path.exists()
        && let Some(image_bytes) = &njvm_output.image_bytes
    {
        let stub_bytes = std::fs::read(stub_path).map_err(|e| NativeBuildError {
            message: format!("failed to read stub {}: {e}", stub_path.display()),
        })?;
        let packed = crate::image::pack_standalone_executable(&stub_bytes, image_bytes);
        std::fs::write(output_exe, packed).map_err(|e| NativeBuildError {
            message: format!("failed to write {}: {e}", output_exe.display()),
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(output_exe, std::fs::Permissions::from_mode(0o755));
        }
        return Ok(NativeBuildArtifact {
            executable: output_exe.to_path_buf(),
            object_path: obj_path,
            njvm_output,
        });
    }

    if config.keep_obj_path.is_none() {
        if let Some(parent) = obj_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(&obj_path, &njvm_output.object_bytes).map_err(|e| NativeBuildError {
            message: format!("failed to write {}: {e}", obj_path.display()),
        })?;
    }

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
        sys_libs.extend([
            "-lm",
            "-lpthread",
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
        ]);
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

    let mut cmd = Command::new(&config.linker);
    cmd.arg(&obj_path)
        .arg(&config.abi_static_lib)
        .args(&linker_args)
        .args(&config.extra_linker_args)
        .args(&sys_libs)
        .arg("-o")
        .arg(output_exe);

    let out = cmd.output().map_err(|e| NativeBuildError {
        message: format!("failed to invoke linker {}: {e}", config.linker.display()),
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

    Ok(NativeBuildArtifact {
        executable: output_exe.to_path_buf(),
        object_path: obj_path,
        njvm_output,
    })
}

fn compile_multi_module_gpu_kernels(
    graph: &crate::lower::ModuleGraph,
    meta: &crate::lower::MultiModuleMetadata,
    target: codegen_core::TargetSpec,
) -> Result<Vec<PrecompiledGpuKernel>, NativeBuildError> {
    let format = gpu_format_for_target(target);
    let mut out = Vec::new();
    for (mod_id, m) in &meta.module_metadata {
        if m.gpu_kernels.is_empty() {
            continue;
        }
        let input = &graph.modules[mod_id];
        let compiled = tachyon_gpu::compile_ts_gpu_module_for_format(
            &input.filename,
            &input.source,
            &meta.all_structs,
            format,
        )
        .map_err(|e| NativeBuildError {
            message: format!("GPU kernel compilation failed in module '{mod_id}': {e}"),
        })?;
        for k in compiled.kernels {
            out.push(PrecompiledGpuKernel {
                name: k.spec.name,
                format: k.format,
                workgroup_size: k.spec.workgroup_size,
                param_size: k.param_size,
                blob: k.blob,
                blob_len: k.blob_len,
            });
        }
    }
    Ok(out)
}

fn maybe_emit_multi_fallback_js(
    graph: &crate::lower::ModuleGraph,
    meta: &crate::lower::MultiModuleMetadata,
    module: &crate::module::AotModule,
) -> Result<Option<String>, NativeBuildError> {
    let needs_fallback = module.functions.iter().any(|f| !f.is_compiled())
        || !meta.all_structs.is_empty()
        || meta
            .module_metadata
            .iter()
            .any(|(_, m)| !m.gpu_kernels.is_empty() || !m.gpu_shared_vars.is_empty())
        || meta.init_order.iter().any(|id| {
            let src = &graph.modules[id].source;
            src.contains("tachyon:unsafe") || src.contains("tachyon:gpu")
        });
    if !needs_fallback {
        return Ok(None);
    }
    // Concatenate erased JS in topological order for hybrid/GPU/unsafe fallback.
    // Static internal imports are stripped; external/builtin imports are preserved once.
    let mut external_imports: Vec<String> = Vec::new();
    let mut seen_imports: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut bodies = String::new();
    for mod_id in &meta.init_order {
        let input = &graph.modules[mod_id];
        let lowered = tachyon_frontend::lower_with_structs(
            &input.filename,
            &input.source,
            input.kind,
            ParseGoal::Module,
            &meta.all_structs,
        )
        .map_err(|e| NativeBuildError {
            message: format!("fallback JS emit failed for module '{mod_id}': {e}"),
        })?;
        for line in lowered.code.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("import ") {
                let is_static_internal = graph.resolutions.iter().any(|((imp, spec), _)| {
                    imp == mod_id
                        && (trimmed.contains(&format!("\"{spec}\""))
                            || trimmed.contains(&format!("'{spec}'")))
                });
                if is_static_internal {
                    continue;
                }
                if seen_imports.insert(trimmed.to_owned()) {
                    external_imports.push(trimmed.to_owned());
                }
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("export default ") {
                bodies.push_str(rest);
                bodies.push('\n');
            } else if let Some(rest) = trimmed.strip_prefix("export ") {
                bodies.push_str(rest);
                bodies.push('\n');
            } else {
                bodies.push_str(line);
                bodies.push('\n');
            }
        }
    }
    let mut combined = external_imports.join("\n");
    if !combined.is_empty() {
        combined.push('\n');
    }
    combined.push_str(&bodies);
    Ok(Some(combined))
}

/// Compiles a multi-module TypeScript/JavaScript graph directly into a linkerless
/// `Tachyon Image v1` byte buffer with static cross-module Direct Call linking and
/// compile-time topological initialization ordering.
pub fn compile_modules_to_image(
    graph: &crate::lower::ModuleGraph,
    opt_level: OptimizationLevel,
    gc_stress_interval: u32,
) -> Result<(Vec<u8>, NjvmBackendOutput), NativeBuildError> {
    let (meta, module) =
        crate::lower::lower_modules_direct(graph).map_err(|e| NativeBuildError {
            message: format!("multi-module AOT IR lowering failed: {e}"),
        })?;

    let target = host_target_spec();
    let enable_gpu_runtime = meta
        .module_metadata
        .iter()
        .any(|(_, m)| !m.gpu_kernels.is_empty() || !m.gpu_shared_vars.is_empty())
        || meta
            .init_order
            .iter()
            .any(|id| graph.modules[id].source.contains("tachyon:gpu"));
    let precompiled_gpu_kernels = compile_multi_module_gpu_kernels(graph, &meta, target)?;
    let fallback_js_source = maybe_emit_multi_fallback_js(graph, &meta, &module)?;
    let njvm_cfg = NjvmBackendConfig {
        emit_main: true,
        fallback_js_source,
        enable_gpu_runtime,
        precompiled_gpu_kernels,
        gc_stress_interval,
        target,
        opt_level,
    };
    let njvm_output = compile_with_backend(&module, &NjvmBackend::new(njvm_cfg)).map_err(|e| {
        NativeBuildError {
            message: format!("NjvmBackend emission failed: {e}"),
        }
    })?;
    let image_bytes = njvm_output
        .image_bytes
        .clone()
        .ok_or_else(|| NativeBuildError {
            message: "NjvmBackend did not produce a Tachyon Image v1".to_owned(),
        })?;
    Ok((image_bytes, njvm_output))
}

/// Compiles a multi-module TypeScript/JavaScript graph into a standalone native executable.
pub fn compile_modules_to_native(
    graph: &crate::lower::ModuleGraph,
    output_exe: &Path,
    config: &NativeBuildConfig,
) -> Result<NativeBuildArtifact, NativeBuildError> {
    let (image_bytes, njvm_output) =
        compile_modules_to_image(graph, config.opt_level, config.gc_stress_interval)?;

    let default_ext = if cfg!(target_os = "windows") {
        "obj"
    } else {
        "o"
    };
    let obj_path = config
        .keep_obj_path
        .clone()
        .unwrap_or_else(|| output_exe.with_extension(default_ext));
    if let Some(parent) = output_exe.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if config.keep_obj_path.is_some() {
        if let Some(parent) = obj_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(&obj_path, &njvm_output.object_bytes).map_err(|e| NativeBuildError {
            message: format!("failed to write {}: {e}", obj_path.display()),
        })?;
    }

    if !config.force_linker
        && config.extra_linker_args.is_empty()
        && let Some(stub_path) = &config.stub_exe
        && stub_path.exists()
    {
        let stub_bytes = std::fs::read(stub_path).map_err(|e| NativeBuildError {
            message: format!("failed to read stub {}: {e}", stub_path.display()),
        })?;
        let packed = crate::image::pack_standalone_executable(&stub_bytes, &image_bytes);
        std::fs::write(output_exe, packed).map_err(|e| NativeBuildError {
            message: format!("failed to write {}: {e}", output_exe.display()),
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(output_exe, std::fs::Permissions::from_mode(0o755));
        }
        return Ok(NativeBuildArtifact {
            executable: output_exe.to_path_buf(),
            object_path: obj_path,
            njvm_output,
        });
    }

    Err(NativeBuildError {
        message: "tachyon-stub not found for multi-module native build".to_owned(),
    })
}
