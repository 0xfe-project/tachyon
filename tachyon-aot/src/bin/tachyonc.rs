use std::path::PathBuf;
use std::process::ExitCode;

use tachyon_aot::{NativeBuildConfig, ParseGoal, SourceKind, compile_source_to_native};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!(
            "Usage: tachyonc <input.js|ts> [-o <output>] [--release] [--gc-stress=N] [--explain] [--dump-ir] [--emit-obj <path>] [--emit-js <path>] [--emit-spirv <path>] [--emit-metal <path>] [--kernel <name>]"
        );
        return ExitCode::from(2);
    }

    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut release = false;
    let mut gc_stress_interval = 0u32;
    let mut emit_obj_path: Option<PathBuf> = None;
    let mut emit_js_path: Option<PathBuf> = None;
    let mut emit_spirv_path: Option<PathBuf> = None;
    let mut emit_metal_path: Option<PathBuf> = None;
    let mut kernel_name: Option<String> = None;
    let mut explain = false;
    let mut dump_ir = false;
    let mut force_linker = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" => {
                i += 1;
                output = args.get(i).map(PathBuf::from);
            }
            "--release" => release = true,
            "--explain" => explain = true,
            "--dump-ir" => dump_ir = true,
            "--linker" => force_linker = true,
            "--emit-obj" => {
                i += 1;
                emit_obj_path = args.get(i).map(PathBuf::from);
            }
            "--emit-js" => {
                i += 1;
                emit_js_path = args.get(i).map(PathBuf::from);
            }
            "--emit-spirv" => {
                i += 1;
                emit_spirv_path = args.get(i).map(PathBuf::from);
            }
            "--emit-metal" => {
                i += 1;
                emit_metal_path = args.get(i).map(PathBuf::from);
            }
            "--kernel" => {
                i += 1;
                kernel_name = args.get(i).cloned();
            }
            s if s.starts_with("--gc-stress=") => {
                gc_stress_interval = s["--gc-stress=".len()..].parse().unwrap_or(1);
            }
            s if !s.starts_with('-') && input.is_none() => {
                input = Some(PathBuf::from(s));
            }
            other => {
                eprintln!("unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let Some(input_path) = input else {
        eprintln!("missing input file");
        return ExitCode::from(2);
    };
    let source = match std::fs::read_to_string(&input_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to read {}: {e}", input_path.display());
            return ExitCode::from(1);
        }
    };

    let filename = input_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("input.js")
        .to_owned();
    let source_kind = SourceKind::from_filename(&filename);

    if let Some(js_path) = emit_js_path {
        let js = if matches!(source_kind, SourceKind::TypeScript | SourceKind::Tsx) {
            match tachyon_frontend::lower(&filename, &source, source_kind, ParseGoal::Script) {
                Ok(r) => r.code,
                Err(e) => {
                    eprintln!("frontend lower failed: {e}");
                    return ExitCode::from(1);
                }
            }
        } else {
            source.clone()
        };
        if let Err(e) = std::fs::write(&js_path, js) {
            eprintln!("failed to write {}: {e}", js_path.display());
            return ExitCode::from(1);
        }
        if output.is_none() {
            return ExitCode::SUCCESS;
        }
    }

    if emit_spirv_path.is_some() || emit_metal_path.is_some() {
        if let Some(ref spv_path) = emit_spirv_path {
            let compiled = match tachyon_gpu::compile_ts_gpu_module_for_format(
                &filename,
                &source,
                &[],
                tachyon_gpu::GpuTargetFormat::Spirv,
            ) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("SPIR-V compilation failed: {e}");
                    return ExitCode::from(1);
                }
            };
            let kernel = match &kernel_name {
                Some(name) => match compiled.kernels.iter().find(|k| k.spec.name == *name) {
                    Some(k) => k,
                    None => {
                        eprintln!("GPU kernel '{name}' not found");
                        return ExitCode::from(1);
                    }
                },
                None => &compiled.kernels[0],
            };
            if let Err(e) = std::fs::write(spv_path, &kernel.blob) {
                eprintln!("failed to write {}: {e}", spv_path.display());
                return ExitCode::from(1);
            }
        }
        if let Some(ref msl_path) = emit_metal_path {
            let compiled = match tachyon_gpu::compile_ts_gpu_module_for_format(
                &filename,
                &source,
                &[],
                tachyon_gpu::GpuTargetFormat::Metal,
            ) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("Metal MSL compilation failed: {e}");
                    return ExitCode::from(1);
                }
            };
            let kernel = match &kernel_name {
                Some(name) => match compiled.kernels.iter().find(|k| k.spec.name == *name) {
                    Some(k) => k,
                    None => {
                        eprintln!("GPU kernel '{name}' not found");
                        return ExitCode::from(1);
                    }
                },
                None => &compiled.kernels[0],
            };
            let msl_bytes = &kernel.blob[..kernel.blob_len as usize];
            if let Err(e) = std::fs::write(msl_path, msl_bytes) {
                eprintln!("failed to write {}: {e}", msl_path.display());
                return ExitCode::from(1);
            }
        }
        if output.is_none() && emit_obj_path.is_none() && !explain && !dump_ir {
            return ExitCode::SUCCESS;
        }
    }

    if explain || dump_ir {
        match tachyon_aot::lower_source(&filename, &source, source_kind, ParseGoal::Script) {
            Ok(module) => {
                if dump_ir
                    && let Ok(ir_txt) =
                        tachyon_aot::compile_with_backend(&module, &tachyon_aot::TextDumpBackend)
                {
                    eprintln!("{ir_txt}");
                }
                if explain {
                    let notes = tachyon_aot::opt::scan_link::explain_module(&module);
                    if notes.is_empty() {
                        eprintln!("Nothing to fix. The compiler found no slow code.");
                    } else {
                        for n in notes {
                            eprintln!("[{}] {}: {}", n.severity, n.func_name, n.reason);
                        }
                    }
                }
                if output.is_none() && emit_obj_path.is_none() {
                    return ExitCode::SUCCESS;
                }
            }
            Err(e) => {
                eprintln!("AOT IR lowering failed: {e}");
                return ExitCode::from(1);
            }
        }
    }

    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .to_path_buf();
    let mut cfg = NativeBuildConfig::for_workspace(&workspace_root, release);
    cfg.gc_stress_interval = gc_stress_interval;
    cfg.keep_obj_path = emit_obj_path;
    cfg.force_linker = force_linker;

    let out_exe = output.unwrap_or_else(|| input_path.with_extension("out"));
    match compile_source_to_native(
        &filename,
        &source,
        source_kind,
        ParseGoal::Script,
        &out_exe,
        &cfg,
    ) {
        Ok(art) => {
            eprintln!(
                "Compiled {} -> {} (compiled={}, fallback={}, hybrid={})",
                input_path.display(),
                art.executable.display(),
                art.njvm_output.compiled_functions,
                art.njvm_output.fallback_functions,
                art.njvm_output.uses_hybrid_fallback
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Compilation failed: {e}");
            ExitCode::from(1)
        }
    }
}
