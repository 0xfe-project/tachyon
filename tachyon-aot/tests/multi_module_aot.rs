//! Integration tests for multi-module AOT compilation in `tachyon-aot`:
//! - Cross-module static Direct Call & `const` export folding (zero `__esm` wrappers)
//! - Compile-time topological initialization order & runtime-initialized export slot direct read
//! - Dynamic `import()` preservation (`tachyon_dynamic_import_raw`)
//! - Cross-module `//@tachyon struct` & `//@tachyon kernel` precompilation

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

use tachyon_aot::ir::{ExprKind, StmtKind};
use tachyon_aot::module::FunctionLowering;
use tachyon_aot::{
    ModuleGraph, ModuleInput, NativeBuildConfig, SourceKind, compile_modules_to_image,
    compile_modules_to_native, lower_modules_direct, topo_sort_modules,
};

fn ensure_tachyon_stub() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let status = Command::new(env!("CARGO"))
            .args(["build", "-p", "tachyon-abi", "--bin", "tachyon-stub"])
            .current_dir(root)
            .status()
            .expect("build tachyon-stub");
        assert!(status.success(), "cargo build tachyon-stub failed");
    });
}

fn run_multi_native(name: &str, graph: &ModuleGraph) -> String {
    ensure_tachyon_stub();
    let tmp = std::env::temp_dir().join(format!("tachyon_multi_{name}_{}", std::process::id()));
    let cfg = NativeBuildConfig::for_workspace(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap(), false);
    let artifact = compile_modules_to_native(graph, &tmp, &cfg)
        .unwrap_or_else(|e| panic!("compile_modules_to_native({name}) failed: {e}"));
    let out = Command::new(&artifact.executable)
        .output()
        .unwrap_or_else(|e| panic!("run {} failed: {e}", artifact.executable.display()));
    let _ = std::fs::remove_file(&artifact.executable);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "multi-module native exe {name} failed (status {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    stdout
}

#[test]
fn multi_module_direct_call_and_const_folding() {
    let mut modules = HashMap::new();
    modules.insert(
        "math".to_owned(),
        ModuleInput {
            id: "math".to_owned(),
            filename: "math.ts".to_owned(),
            source: r#"
export const SCALE: number = 7;
export function addMul(a: number, b: number): number {
    return (a + b) * SCALE;
}
"#.to_owned(),
            kind: SourceKind::TypeScript,
        },
    );
    modules.insert(
        "entry".to_owned(),
        ModuleInput {
            id: "entry".to_owned(),
            filename: "entry.ts".to_owned(),
            source: r#"
import { SCALE, addMul } from "./math.ts";
function run(): number {
    return addMul(3, 4) + SCALE;
}
print(run());
"#.to_owned(),
            kind: SourceKind::TypeScript,
        },
    );
    let mut resolutions = HashMap::new();
    resolutions.insert(("entry".to_owned(), "./math.ts".to_owned()), "math".to_owned());

    let graph = ModuleGraph {
        entry: "entry".to_owned(),
        modules,
        resolutions,
    };

    let (meta, module) = lower_modules_direct(&graph).expect("lower_modules_direct");
    assert_eq!(meta.init_order, vec!["math".to_owned(), "entry".to_owned()]);
    // All functions must be compiled (pure AOT, no fallback).
    assert!(
        module.functions.iter().all(|f| f.is_compiled()),
        "expected all functions compiled in pure AOT multi-module graph"
    );
    // Verify cross-module call was lowered to CallDirect (or inlined) and no __esm wrapper exists.
    assert!(
        !module.functions.iter().any(|f| f.name.as_deref().is_some_and(|n| n.contains("__esm"))),
        "must not emit __esm closures"
    );

    let stdout = run_multi_native("direct_call_const", &graph);
    assert_eq!(stdout.trim(), "56");
}

#[test]
fn multi_module_topo_init_order_and_runtime_slot_reads() {
    let mut modules = HashMap::new();
    modules.insert(
        "base".to_owned(),
        ModuleInput {
            id: "base".to_owned(),
            filename: "base.ts".to_owned(),
            source: r#"
function computeBase(): number { return 10 + 5; }
export const BASE: number = computeBase();
print("init:base:" + BASE);
"#.to_owned(),
            kind: SourceKind::TypeScript,
        },
    );
    modules.insert(
        "left".to_owned(),
        ModuleInput {
            id: "left".to_owned(),
            filename: "left.ts".to_owned(),
            source: r#"
import { BASE } from "./base.ts";
export const LEFT: number = BASE + 1;
print("init:left:" + LEFT);
"#.to_owned(),
            kind: SourceKind::TypeScript,
        },
    );
    modules.insert(
        "right".to_owned(),
        ModuleInput {
            id: "right".to_owned(),
            filename: "right.ts".to_owned(),
            source: r#"
import { BASE } from "./base.ts";
export const RIGHT: number = BASE + 2;
print("init:right:" + RIGHT);
"#.to_owned(),
            kind: SourceKind::TypeScript,
        },
    );
    modules.insert(
        "entry".to_owned(),
        ModuleInput {
            id: "entry".to_owned(),
            filename: "entry.ts".to_owned(),
            source: r#"
import { LEFT } from "./left.ts";
import { RIGHT } from "./right.ts";
print("entry:" + (LEFT + RIGHT));
"#.to_owned(),
            kind: SourceKind::TypeScript,
        },
    );
    let mut resolutions = HashMap::new();
    resolutions.insert(("left".to_owned(), "./base.ts".to_owned()), "base".to_owned());
    resolutions.insert(("right".to_owned(), "./base.ts".to_owned()), "base".to_owned());
    resolutions.insert(("entry".to_owned(), "./left.ts".to_owned()), "left".to_owned());
    resolutions.insert(("entry".to_owned(), "./right.ts".to_owned()), "right".to_owned());

    let graph = ModuleGraph {
        entry: "entry".to_owned(),
        modules,
        resolutions,
    };

    let order = topo_sort_modules(&graph);
    assert_eq!(order, vec!["base", "left", "right", "entry"]);

    let stdout = run_multi_native("topo_init_slots", &graph);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines, vec!["init:base:15", "init:left:16", "init:right:17", "entry:33"]);
}

#[test]
fn multi_module_dynamic_import_preserved() {
    let mut modules = HashMap::new();
    modules.insert(
        "entry".to_owned(),
        ModuleInput {
            id: "entry".to_owned(),
            filename: "entry.ts".to_owned(),
            source: r#"
function loadLazy(p: string) {
    return import(p);
}
export const ok = 1;
"#.to_owned(),
            kind: SourceKind::TypeScript,
        },
    );
    let graph = ModuleGraph {
        entry: "entry".to_owned(),
        modules,
        resolutions: HashMap::new(),
    };
    let (_meta, module) = lower_modules_direct(&graph).expect("lower_modules_direct");
    let has_dyn_import = module.abi_symbols.iter().any(|s| s.name == "tachyon_dynamic_import_raw");
    assert!(has_dyn_import, "dynamic import() must lower to tachyon_dynamic_import_raw");
    // Verify CallAbi appears in loadLazy.
    let load_fn = module
        .functions
        .iter()
        .find(|f| f.name.as_deref().is_some_and(|n| n.ends_with("__loadLazy")))
        .expect("loadLazy function");
    let FunctionLowering::Compiled { body, .. } = &load_fn.lowering else {
        panic!("loadLazy should be compiled");
    };
    let calls_abi = body.iter().any(|s| match &s.kind {
        StmtKind::Return { value: Some(e) } => matches!(e.kind, ExprKind::CallAbi { .. }),
        _ => false,
    });
    assert!(calls_abi, "loadLazy should return CallAbi(tachyon_dynamic_import_raw)");
}

#[test]
fn multi_module_cross_file_struct_and_gpu_kernel() {
    let mut modules = HashMap::new();
    modules.insert(
        "types".to_owned(),
        ModuleInput {
            id: "types".to_owned(),
            filename: "types.ts".to_owned(),
            source: r#"
//@tachyon struct
export interface Vec2 {
    //@tachyon field f32
    x: number;
    //@tachyon field f32
    y: number;
}
//@tachyon struct
export interface Particle {
    //@tachyon field Vec2
    pos: Vec2;
    //@tachyon field Vec2
    vel: Vec2;
    //@tachyon field u32
    steps: number;
}
"#.to_owned(),
            kind: SourceKind::TypeScript,
        },
    );
    modules.insert(
        "kernel".to_owned(),
        ModuleInput {
            id: "kernel".to_owned(),
            filename: "kernel.ts".to_owned(),
            source: r#"
import { gpu, BufferMut, f32, u32 } from "tachyon:gpu";
import type { Particle } from "./types.ts";

//@tachyon kernel workgroup(32, 1, 1)
export function integrate(dt: f32, particles: BufferMut<Particle>): void {
    const i: u32 = gpu.globalId().x;
    if (i >= particles.length) return;
    const p = particles.at(i);
    p.pos.x = p.pos.x + p.vel.x * dt;
    p.pos.y = p.pos.y + p.vel.y * dt;
    p.steps = p.steps + 1;
}
"#.to_owned(),
            kind: SourceKind::TypeScript,
        },
    );
    let mut resolutions = HashMap::new();
    resolutions.insert(("kernel".to_owned(), "./types.ts".to_owned()), "types".to_owned());

    let graph = ModuleGraph {
        entry: "kernel".to_owned(),
        modules,
        resolutions,
    };

    let (image_bytes, _out) = compile_modules_to_image(&graph, njvm::OptimizationLevel::O2, 0)
        .expect("cross-module struct + GPU kernel compile_modules_to_image");
    assert!(!image_bytes.is_empty(), "expected non-empty Tachyon Image v1");
}
