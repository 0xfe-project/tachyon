#![allow(unsafe_code)]

//! Integration tests for host embedding hooks:
//! - `Runtime::register_builtin_module`, `Runtime::set_module_loader`, `PersistentHandle`
//! - `tachyon_aot::compile_source_to_image` with `ParseGoal::Module`
//! - `tachyon_abi::run_image_with_runtime` sharing host builtins, fallback interpreter, and dynamic `import()`

use std::sync::{Arc, Mutex};

use codegen_core::OptimizationLevel;
use tachyon::engine::api::core::{
    CliHelpers, FunctionOptions, Host, JsString, ModuleImportAttributes, ModuleLoader, ModuleScope,
    ModuleSource, Runtime, RuntimeOptions, Scope, Stream, Value,
};
use tachyon_aot::{ParseGoal, SourceKind, compile_source_to_image};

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

struct MapLoader;

impl ModuleLoader for MapLoader {
    fn load(
        &mut self,
        _scope: &mut ModuleScope<'_>,
        name: &str,
        _attributes: &ModuleImportAttributes,
    ) -> Result<ModuleSource, Value> {
        if name == "virtual:dyn" {
            return Ok(ModuleSource::source(
                b"export const answer = 42; export function mul(a, b) { return a * b; }".to_vec(),
            ));
        }
        Err(Value::Undefined)
    }
}

fn make_host_runtime() -> (Runtime, Arc<Mutex<Vec<u8>>>) {
    let stdout = Arc::new(Mutex::new(Vec::new()));
    let stderr = Arc::new(Mutex::new(Vec::new()));
    let rt = Runtime::with_host(
        CaptureHost {
            stdout: Arc::clone(&stdout),
            stderr,
        },
        RuntimeOptions::default(),
    );
    let ctx = rt.context();
    ctx.install_tachyon_helpers(&CliHelpers::default())
        .expect("install_tachyon_helpers");

    let greet_fn = ctx
        .new_function(
            FunctionOptions::new("greet"),
            |_scope: &mut Scope<'_>, name: String| {
                Ok(Value::String(
                    JsString::try_from_utf8(&format!("hello:{name}")).unwrap(),
                ))
            },
        )
        .expect("new_function greet");
    let greet_val = Value::Object(greet_fn.into_object());
    // Verify !Send RAII PersistentHandle keeps the value rooted across GC
    let persistent = rt.persistent(greet_val.clone()).expect("persistent handle");
    assert!(persistent.belongs_to(&rt));
    rt.run_gc().expect("run_gc");

    rt.register_builtin_module(
        "xmas:test",
        vec![
            ("greet".to_owned(), persistent.value().clone()),
            ("version".to_owned(), Value::Int(7)),
        ],
    )
    .expect("register_builtin_module");
    rt.set_module_loader(MapLoader).expect("set_module_loader");
    (rt, stdout)
}

#[test]
fn aot_image_shares_host_runtime_builtins_and_dynamic_import() {
    let src = r#"
import { greet, version } from "xmas:test";

async function run() {
    const m = await import("virtual:dyn");
    print(greet("aot") + "|" + version + "|" + m.mul(m.answer, 2));
}
run();
"#;

    let (image_bytes, _out) = compile_source_to_image(
        "entry.js",
        src,
        SourceKind::JavaScript,
        ParseGoal::Module,
        OptimizationLevel::O2,
        0,
    )
    .expect("compile_source_to_image");

    let (rt, stdout) = make_host_runtime();
    let (rc, _mapped) =
        tachyon_abi::run_image_with_runtime(&image_bytes, &rt).expect("run_image_with_runtime");
    rt.run_jobs().expect("run_jobs");
    assert_eq!(rc, 0);
    let out = String::from_utf8_lossy(&stdout.lock().unwrap()).into_owned();
    assert_eq!(out.trim(), "hello:aot|7|84");
}

#[test]
fn aot_image_hybrid_fallback_accesses_host_builtins_and_eval() {
    let src = r#"
import { greet, version } from "xmas:test";

function fastAdd(a, b) {
    return a + b;
}

function fallbackWithEval() {
    const x = eval("10 + 5");
    return greet("fallback") + "|" + version + "|" + fastAdd(x, 2);
}

print(fallbackWithEval());
"#;

    let (image_bytes, out_info) = compile_source_to_image(
        "fallback_entry.js",
        src,
        SourceKind::JavaScript,
        ParseGoal::Module,
        OptimizationLevel::O2,
        0,
    )
    .expect("compile_source_to_image");
    assert!(
        out_info.uses_hybrid_fallback,
        "expected eval() to trigger hybrid fallback"
    );

    let (rt, stdout) = make_host_runtime();
    let (rc, _mapped) =
        tachyon_abi::run_image_with_runtime(&image_bytes, &rt).expect("run_image_with_runtime");
    rt.run_jobs().expect("run_jobs");
    assert_eq!(rc, 0);
    let out = String::from_utf8_lossy(&stdout.lock().unwrap()).into_owned();
    assert_eq!(out.trim(), "hello:fallback|7|17");
}

#[test]
fn aot_image_typed_array_length_matches_interpreter() {
    let src = r#"
const a = new Int32Array([9, -2, 5, 1]);
const b = new Uint8Array(12);
const c = new Float64Array([1.5, 2.5, 3.5]);
print(a.length + "," + b.length + "," + c.length);
"#;

    let (image_bytes, _out) = compile_source_to_image(
        "typed_array_len.js",
        src,
        SourceKind::JavaScript,
        ParseGoal::Module,
        OptimizationLevel::O2,
        0,
    )
    .expect("compile_source_to_image");

    let (rt, stdout) = make_host_runtime();
    let (rc, _mapped) =
        tachyon_abi::run_image_with_runtime(&image_bytes, &rt).expect("run_image_with_runtime");
    rt.run_jobs().expect("run_jobs");
    assert_eq!(rc, 0);
    let out = String::from_utf8_lossy(&stdout.lock().unwrap()).into_owned();
    assert_eq!(out.trim(), "4,12,3");
}

#[test]
fn aot_image_hybrid_fallback_handles_trailing_export_module() {
    let src = r#"
var x = eval("20 + 22");
print("trailing_export=" + x);
export {};
"#;

    let (image_bytes, out_info) = compile_source_to_image(
        "bundled_entry.mjs",
        src,
        SourceKind::JavaScript,
        ParseGoal::Module,
        OptimizationLevel::O2,
        0,
    )
    .expect("compile_source_to_image");
    assert!(out_info.uses_hybrid_fallback);

    let (rt, stdout) = make_host_runtime();
    let (rc, _mapped) =
        tachyon_abi::run_image_with_runtime(&image_bytes, &rt).expect("run_image_with_runtime");
    rt.run_jobs().expect("run_jobs");
    assert_eq!(rc, 0);
    let out = String::from_utf8_lossy(&stdout.lock().unwrap()).into_owned();
    assert_eq!(out.trim(), "trailing_export=42");
}

#[test]
fn aot_image_hybrid_fallback_does_not_hijack_arrow_getters_with_same_name() {
    let src = r#"
var ns = {}; Object.defineProperty(ns, "greet", { get: () => greet, enumerable: true });
function greet(name) { return "hi " + name; }
var x = eval("1 + 1");
print(typeof ns.greet + "|" + ns.greet("aot") + "|" + x);
export {};
"#;

    let (image_bytes, out_info) = compile_source_to_image(
        "arrow_getter_entry.mjs",
        src,
        SourceKind::JavaScript,
        ParseGoal::Module,
        OptimizationLevel::O2,
        0,
    )
    .expect("compile_source_to_image");
    assert!(out_info.uses_hybrid_fallback);

    let (rt, stdout) = make_host_runtime();
    let (rc, _mapped) =
        tachyon_abi::run_image_with_runtime(&image_bytes, &rt).expect("run_image_with_runtime");
    rt.run_jobs().expect("run_jobs");
    assert_eq!(rc, 0);
    let out = String::from_utf8_lossy(&stdout.lock().unwrap()).into_owned();
    assert_eq!(out.trim(), "function|hi aot|2");
}
