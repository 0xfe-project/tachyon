use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use tachyon::engine::api::core::{CliHelpers, EvalOptions, Host, Runtime, RuntimeOptions, Stream};
use tachyon_aot::{
    NativeBuildConfig, NjvmBackend, NjvmBackendConfig, ParseGoal, SourceKind,
    compile_source_to_native, compile_with_backend, lower_source,
};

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

fn run_interpreter(source: &str, source_kind: SourceKind) -> (bool, String) {
    let js = if matches!(source_kind, SourceKind::TypeScript | SourceKind::Tsx) {
        tachyon_frontend::lower("diff.ts", source, source_kind, ParseGoal::Script)
            .expect("frontend lower")
            .code
    } else {
        source.to_owned()
    };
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
    let ok = match ctx.eval_with_options(&js, &EvalOptions::default()) {
        Ok(_) => {
            let _ = rt.run_jobs();
            true
        }
        Err(_) => false,
    };
    let out = String::from_utf8_lossy(&stdout.lock().unwrap()).into_owned();
    (ok, out)
}

fn run_native_aot(case_name: &str, source: &str, source_kind: SourceKind) -> (bool, String) {
    let root = workspace_root();
    let lib = ensure_tachyon_abi_staticlib();
    let mut cfg = NativeBuildConfig::for_workspace(&root, false);
    cfg.abi_static_lib = lib;
    cfg.gc_stress_interval = if cfg!(feature = "gc-stress") { 1 } else { 0 };
    let ext = if matches!(source_kind, SourceKind::TypeScript) {
        "ts"
    } else {
        "js"
    };
    let filename = format!("{case_name}.{ext}");
    let out_dir = std::env::temp_dir().join("tachyon_aot_njvm_diff_tests");
    let _ = std::fs::create_dir_all(&out_dir);
    let exe = out_dir.join(format!(
        "{case_name}_{}",
        if cfg!(feature = "gc-stress") {
            "stress"
        } else {
            "norm"
        }
    ));

    let artifact = compile_source_to_native(
        &filename,
        source,
        source_kind,
        ParseGoal::Script,
        &exe,
        &cfg,
    )
    .unwrap_or_else(|e| panic!("native build failed for {case_name}: {e}"));

    assert!(
        !artifact.njvm_output.object_bytes.is_empty(),
        "expected non-empty NjvmBackendOutput"
    );

    let run = Command::new(&artifact.executable)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", artifact.executable.display()));
    let _ = std::fs::remove_file(&artifact.executable);
    let _ = std::fs::remove_file(&artifact.object_path);
    let out = String::from_utf8_lossy(&run.stdout).into_owned();
    (run.status.success(), out)
}

fn assert_diff(case_name: &str, source: &str, source_kind: SourceKind) {
    let (interp_ok, interp_out) = run_interpreter(source, source_kind);
    let (aot_ok, aot_out) = run_native_aot(case_name, source, source_kind);
    assert_eq!(
        aot_ok, interp_ok,
        "[{case_name}] exit status mismatch: aot_ok={aot_ok} interp_ok={interp_ok}
aot_out={aot_out:?}
interp_out={interp_out:?}"
    );
    assert_eq!(
        aot_out, interp_out,
        "[{case_name}] stdout mismatch:
AOT:
{aot_out}
INTERP:
{interp_out}"
    );
}

#[test]
fn njvm_backend_emits_valid_object_bytes() {
    let src = r#"
        function sum(n: number): number {
            let s = 0;
            for (let i = 0; i < n; i++) s += i;
            return s;
        }
    "#;
    let module = lower_source("flags.ts", src, SourceKind::TypeScript, ParseGoal::Script).unwrap();
    let out =
        compile_with_backend(&module, &NjvmBackend::new(NjvmBackendConfig::default())).unwrap();
    assert!(
        out.object_bytes.len() > 64,
        "expected non-empty ELF/Mach-O/COFF object"
    );
    assert_eq!(out.compiled_functions, 2);
}

#[test]
fn diff_numeric_edge_cases_nan_negzero_inf_overflow() {
    let src = r#"
        function checkEdges(): void {
            const z = 0;
            const nz = -z;
            console.log("negzero", Object.is(nz, -0), 1 / nz === -Infinity, 1 / z === Infinity);
            const nan = 0 / 0;
            console.log("nan", Number.isNaN(nan), nan === nan, nan !== nan);
            const maxI32 = 2147483647;
            const minI32 = -2147483648;
            console.log("overflow", maxI32 + 1, minI32 - 1, -minI32, 100000 * 100000);
            console.log("rem", -7 % 3, 7 % -3, -7 % -3);
            console.log("bit", (-1) >>> 0, (1 << 31), (1 << 31) >> 1, ~0, 5 ^ 3);
            console.log("math", Math.floor(-1.2), Math.ceil(-1.2), Math.trunc(-1.9), Math.round(-0.5), Object.is(Math.round(-0.5), -0), Math.sqrt(9), Math.abs(-42));
        }
        checkEdges();
    "#;
    assert_diff("numeric_edges", src, SourceKind::TypeScript);
}

#[test]
fn diff_return_values_and_recursion() {
    let src = r#"
        function fib(n: number): number {
            return n < 2 ? n : fib(n - 1) + fib(n - 2);
        }
        function pick(flag: boolean): string {
            return flag ? "yes" : "no";
        }
        function nothing(): void {}
        console.log(fib(15), pick(true), pick(false), nothing(), null, undefined, true, false);
    "#;
    assert_diff("returns_recursion", src, SourceKind::TypeScript);
}

#[test]
fn diff_exceptions_try_catch_finally_and_cross_boundary() {
    let src = r#"
        function boom(x: number): number {
            if (x < 0) throw "neg:" + x;
            return x * 2;
        }
        let log = "";
        try {
            log += boom(3) + ",";
            log += boom(-5) + ",";
        } catch (e) {
            log += "caught(" + e + "),";
        } finally {
            log += "fin";
        }
        console.log(log);

        let outer = "";
        try {
            try {
                throw "inner";
            } finally {
                outer += "inner-fin,";
            }
        } catch (e) {
            outer += "outer-caught:" + e;
        }
        console.log(outer);
    "#;
    assert_diff("exceptions", src, SourceKind::TypeScript);
}

#[test]
fn diff_closures_upvalues_and_higher_order() {
    let src = r#"
        function makeCounter(start: number): () => number {
            let v = start;
            return () => {
                v = v + 1;
                return v;
            };
        }
        function makeAdder(k: number): (x: number) => number {
            return (x: number) => x + k;
        }
        const c1 = makeCounter(10);
        const c2 = makeCounter(100);
        const add7 = makeAdder(7);
        console.log(c1(), c1(), c2(), c1(), add7(35));

        const arr = [1, 2, 3, 4, 5];
        const mapped = arr.map((x: number) => x * 3);
        const filtered = mapped.filter((x: number) => x > 6);
        console.log(mapped.join(","), filtered.join(","));
    "#;
    assert_diff("closures", src, SourceKind::TypeScript);
}

#[test]
fn diff_objects_shape_guards_polymorphic_ic_and_gc_roots() {
    let src = r#"
        function makeNode(a: number, b: number) {
            return { a: a, b: b, tag: "n" + a };
        }
        function readSum(o: any): number {
            return o.a + o.b;
        }
        let total = 0;
        const kept: any[] = [];
        for (let i = 0; i < 40; i++) {
            const liveObj = makeNode(i, i * 2);
            const tmp1 = { x: i, y: i + 1, s: "tmp" + i };
            const tmp2 = { z: i * 3, a: i, b: i + 10 };
            liveObj.a = liveObj.a + 1;
            total += liveObj.a + liveObj.b + readSum(liveObj) + readSum(tmp2) + tmp1.x;
            if (i % 5 === 0) kept.push(liveObj);
        }
        console.log("obj", total, kept.length, kept[kept.length - 1].tag);
    "#;
    assert_diff("objects_ic_gc", src, SourceKind::TypeScript);
}

#[test]
fn diff_fast_loops_arrays_typed_arrays_and_control_flow() {
    let src = r#"
        const a: number[] = [];
        const b: number[] = [];
        for (let i = 0; i < 200; i++) {
            a.push(i * 0.5);
            b.push(i + 1);
        }
        let dot = 0;
        for (let i = 0; i < a.length; i++) {
            dot += a[i] * b[i];
        }
        const ta = new Int32Array(64);
        for (let i = 0; i < ta.length; i++) {
            ta[i] = i * 3;
        }
        let tsum = 0;
        for (let i = 0; i < ta.length; i++) {
            if (i % 2 === 0) continue;
            if (i > 50) break;
            tsum += ta[i];
        }
        let sw = 0;
        for (let k = 0; k < 5; k++) {
            switch (k) {
                case 0: sw += 10; break;
                case 1: sw += 20; break;
                case 2: sw += 30; break;
                default: sw += 1;
            }
        }
        console.log("loops", dot, tsum, sw);
    "#;
    assert_diff("fast_loops", src, SourceKind::TypeScript);
}

#[test]
fn diff_hybrid_fallback_and_gc_disabled_baseline() {
    let src = r#"
        class Box {
            v: number;
            constructor(v: number) { this.v = v; }
            get(): number { return this.v * 2; }
        }
        function compute(n: number): number {
            let s = 0;
            for (let i = 1; i <= n; i++) s += i;
            return s;
        }
        const b = new Box(21);
        console.log("hybrid", b.get(), compute(100));
    "#;
    assert_diff("hybrid_fallback", src, SourceKind::TypeScript);
}

#[test]
fn diff_method_chain() {
    assert_diff(
        "method_chain",
        r#"function source() { console.log(1); return [1,2,3]; }
console.log(source().filter(x=>x>1).map(x=>x*2).reduce((a,b)=>a+b,0));"#,
        SourceKind::JavaScript,
    );
}

#[test]
fn diff_method_order() {
    assert_diff(
        "method_order",
        r#"function source() { console.log(1); return { reduce: (cb, init) => cb(init, 4) }; }
function arg() { console.log(2); return 3; }
console.log(source().reduce((a,b)=>a+b,arg()));"#,
        SourceKind::JavaScript,
    );
}

#[test]
fn diff_method_err() {
    assert_diff(
        "method_err",
        r#"function source() { console.log(1); return [1,2]; }
source().map(x=>{console.log(x);throw 42;}).slice(0);"#,
        SourceKind::JavaScript,
    );
}

#[test]
fn diff_fast_lookup() {
    assert_diff(
        "fast_lookup",
        r#"function source() { console.log(1); let obj = {}; Object.defineProperty(obj, "reduce", {get: () => { console.log(2); return (f, a) => f(a, 5); }}); return obj; }
function init() { console.log(3); return 4; }
console.log(source().reduce((x,y)=>x+y, init()));"#,
        SourceKind::JavaScript,
    );
}

#[test]
fn diff_fast_catch() {
    assert_diff(
        "fast_catch",
        r#"try { [1,2].map(x=>{ throw x; }); } catch(e) { console.log(e); }
console.log([1,2].reduce((x,y)=>x+y,0));"#,
        SourceKind::JavaScript,
    );
}

#[test]
fn diff_fast_strings() {
    assert_diff(
        "fast_strings",
        r#"console.log(-2147483648 + "", "" + -0, 1.25 + "", 2147483648 + "", "😀".length, [1,2].length, ({length:42}).length);"#,
        SourceKind::JavaScript,
    );
}

#[test]
fn diff_fast_dense() {
    assert_diff(
        "fast_dense",
        r#"let a = [1,2,3]; let b = [2,3,4]; let k = 3;
for(let i=0;i<3;i++) a[i] = a[i] + k*b[i];
console.log(a[0],a[1],a[2]);"#,
        SourceKind::JavaScript,
    );
}

#[test]
fn diff_fast_cache() {
    assert_diff(
        "fast_cache",
        r#"function make(n) { return x => n+x; }
let f = make(8);
for (let i=0;i<20;i++) { let a = [f(i),make(i)(2)]; console.log(a[0],a[1]); }"#,
        SourceKind::JavaScript,
    );
}

#[test]
fn diff_tachyon_struct_and_unsafe_raw_memory() {
    let src = r#"
        //@tachyon-struct repr(C, align(64))
        interface Body {
            //@tachyon-field f64
            x: number;
            //@tachyon-field f64
            y: number;
            //@tachyon-field i32
            id: number;
            //@tachyon-field u8
            flag: number;
        }

        //@tachyon-struct repr(packed)
        interface PackedPair {
            //@tachyon-field u8
            tag: number;
            //@tachyon-field i32
            val: number;
        }

        const sz = tachyonUnsafe.sizeof<Body>();
        const al = tachyonUnsafe.alignof<Body>();
        const ox = tachyonUnsafe.offsetof<Body>("x");
        const oy = tachyonUnsafe.offsetof<Body>("y");
        const oid = tachyonUnsafe.offsetof<Body>("id");
        const oflag = tachyonUnsafe.offsetof<Body>("flag");
        const psz = tachyonUnsafe.sizeof<PackedPair>();
        const pvalOff = tachyonUnsafe.offsetof<PackedPair>("val");

        const ptr = tachyonUnsafe.alloc(sz * 2, al);
        tachyonUnsafe.writeField<Body>(ptr, "x", 1.5);
        tachyonUnsafe.writeField<Body>(ptr, "y", -2.25);
        tachyonUnsafe.writeField<Body>(ptr, "id", 42);
        tachyonUnsafe.writeField<Body>(ptr, "flag", 7);

        const ptr2 = tachyonUnsafe.add(ptr, sz);
        tachyonUnsafe.copy(ptr2, ptr, sz);
        tachyonUnsafe.writeField<Body>(ptr2, "id", 99);

        const view = tachyonUnsafe.cast<Body>(ptr2);
        const rx = tachyonUnsafe.readField<Body>(ptr2, "x");
        const ry = tachyonUnsafe.readField<Body>(ptr2, "y");
        const rid1 = tachyonUnsafe.readField<Body>(ptr, "id");
        const rid2 = tachyonUnsafe.readField<Body>(ptr2, "id");
        const rflag = tachyonUnsafe.readField<Body>(ptr2, "flag");

        const pp = tachyonUnsafe.alloc(psz, 1);
        tachyonUnsafe.writeField<PackedPair>(pp, "tag", 3);
        tachyonUnsafe.writeField<PackedPair>(pp, "val", 123456);
        const rpt = tachyonUnsafe.readField<PackedPair>(pp, "tag");
        const rpv = tachyonUnsafe.readField<PackedPair>(pp, "val");

        tachyonUnsafe.free(pp, psz, 1);
        tachyonUnsafe.free(ptr, sz * 2, al);

        console.log(
            "struct_unsafe",
            sz, al, ox, oy, oid, oflag,
            psz, pvalOff,
            view.layout.name, view.layout.size,
            rx, ry, rid1, rid2, rflag,
            rpt, rpv
        );
    "#;
    assert_diff("tachyon_struct_unsafe", src, SourceKind::TypeScript);
}

#[test]
fn diff_native_async_functions() {
    let src = r#"
        async function addAsync(a, b) {
            const x = await Promise.resolve(a);
            const y = await Promise.resolve(b);
            return x + y;
        }
        async function sumWithTry(n) {
            let acc = 0;
            for (let i = 1; i <= n; i++) {
                acc += await Promise.resolve(i);
            }
            try {
                await Promise.reject(100);
            } catch (e) {
                acc += e;
            } finally {
                acc += 5;
            }
            return acc;
        }
        const arrowAsync = async (x) => (await Promise.resolve(x)) * 3;
        async function main() {
            const a = await addAsync(20, 22);
            const b = await sumWithTry(10);
            const c = await arrowAsync(7);
            console.log("async", a, b, c);
        }
        main();
    "#;
    let module = lower_source("async.js", src, SourceKind::JavaScript, ParseGoal::Script).unwrap();
    assert!(
        module.functions.iter().all(|f| f.is_compiled()),
        "expected all async functions to compile natively without fallback"
    );
    assert_diff("native_async", src, SourceKind::JavaScript);
}

#[test]
fn diff_native_generators() {
    let src = r#"
        function* counter(start, end) {
            let sum = 0;
            for (let i = start; i < end; i++) {
                const step = yield i;
                sum += step ? step : i;
            }
            return sum;
        }
        function* withCleanup() {
            let log = "";
            try {
                yield 1;
                yield 2;
            } catch (e) {
                log += "caught:" + e + ";";
                yield 99;
            } finally {
                console.log("finally:" + log);
            }
            return "done";
        }
        const g = counter(1, 4);
        const r1 = g.next();
        const r2 = g.next(10);
        const r3 = g.next(20);
        const r4 = g.next(30);
        console.log("gen", r1.value, r1.done, r2.value, r2.done, r3.value, r3.done, r4.value, r4.done);

        const g1 = withCleanup();
        console.log("g1", g1.next().value, g1.throw("boom").value, g1.next().value);

        const g2 = withCleanup();
        const a = g2.next();
        const b = g2.return("early");
        console.log("g2", a.value, b.value, b.done);
    "#;
    let module = lower_source("gen.js", src, SourceKind::JavaScript, ParseGoal::Script).unwrap();
    assert!(
        module.functions.iter().all(|f| f.is_compiled()),
        "expected all generator functions to compile natively without fallback"
    );
    assert_diff("native_gen", src, SourceKind::JavaScript);
}

#[test]
fn diff_native_async_generators() {
    let src = r#"
        async function* agen(n) {
            for (let i = 1; i <= n; i++) {
                const v = await Promise.resolve(i * 10);
                yield v;
            }
            return 999;
        }
        async function run() {
            const g = agen(3);
            const out = [];
            while (true) {
                const r = await g.next();
                out.push(r.value + ":" + r.done);
                if (r.done) break;
            }
            console.log("agen", out.join(","));
        }
        run();
    "#;
    let module = lower_source("agen.js", src, SourceKind::JavaScript, ParseGoal::Script).unwrap();
    assert!(
        module.functions.iter().all(|f| f.is_compiled()),
        "expected all async generator functions to compile natively without fallback"
    );
    assert_diff("native_agen", src, SourceKind::JavaScript);
}

#[test]
fn diff_logical_short_circuit() {
    let src = r#"
        let log = [];
        function p(tag, val) {
            log.push(tag);
            return val;
        }
        function checkValue() {
            log = [];
            const r1 = p("L1", false) && p("R1", true);
            const r2 = p("L2", true) && p("R2", 42);
            const r3 = p("L3", "hi") || p("R3", "no");
            const r4 = p("L4", 0) || p("R4", "fb");
            const r5 = p("a", false) && p("b", true) && p("c", true) && p("d", true);
            const r6 = p("x", 1) && p("y", 2) && p("z", 3);
            const r7 = false && p("dead1", 1);
            const r8 = true || p("dead2", 2);
            return [r1, r2, r3, r4, r5, r6, r7, r8].join(",") + "|" + log.join(",");
        }
        function checkControlFlow() {
            log = [];
            if (p("a", false) && p("b", true)) { log.push("T1"); }
            if (p("c", true) && p("d", false) && p("e", true)) { log.push("T2"); }
            if (p("f", true) || p("g", false)) { log.push("T3"); }
            if (p("h", false) || p("i", true) || p("j", true)) { log.push("T4"); }
            const t = (p("k", false) && p("l", true)) ? p("m", 1) : p("n", 2);
            let sum = 0;
            let arr = [1, 2, 3];
            for (let i = 0; i < 5; i++) {
                if (i < arr.length && arr[i] > 1) sum += arr[i];
            }
            let o = null;
            if (o && o.x > 0) sum += 100;
            return t + ":" + sum + "|" + log.join(",");
        }
        console.log(checkValue());
        console.log(checkControlFlow());
    "#;
    let module = lower_source(
        "logical_sc.js",
        src,
        SourceKind::JavaScript,
        ParseGoal::Script,
    )
    .unwrap();
    assert!(
        module.functions.iter().all(|f| f.is_compiled()),
        "expected logical short-circuit functions to compile natively without fallback"
    );
    assert_diff("logical_short_circuit", src, SourceKind::JavaScript);

    // Expression-position assignment inside short-circuit must preserve exact JS semantics.
    let assign_src = r#"
        let x = 0;
        const r1 = false && (x = 1);
        const r2 = true && (x = 2);
        const r3 = true || (x = 3);
        const r4 = false || (x = 4);
        console.log(r1, r2, r3, r4, x);
    "#;
    assert_diff("logical_assign_expr", assign_src, SourceKind::JavaScript);
}

#[test]
fn diff_json_fastpath_and_fallbacks() {
    let src = r#"
        const obj = {
            id: 42,
            neg: -123456,
            pi: 3.14159,
            ok: true,
            no: false,
            nil: null,
            undef: undefined,
            fn: () => 1,
            name: "hello \"world\"\n\t\\path",
            uni: "caf\u00e9 \u4e2d\u6587",
            arr: [1, -0, "x", undefined, true, null, { nested: [10, 20] }],
            empty: {},
            emptyArr: [],
        };
        const s = JSON.stringify(obj);
        const p = JSON.parse(s);
        console.log(s);
        console.log(JSON.stringify(p) === s, p.id, p.neg, p.pi, p.name, p.uni, p.arr.length, p.arr[6].nested[1]);

        // Primitives & top-level non-serializable
        console.log(JSON.stringify(null), JSON.stringify(true), JSON.stringify(0), JSON.stringify(-0), JSON.stringify(undefined));
        console.log(JSON.parse("null"), JSON.parse("true"), JSON.parse("false"), JSON.parse("-0") === 0, Object.is(JSON.parse("-0"), -0));

        // toJSON fallback
        const custom = { a: 1, toJSON() { return { b: 2 }; } };
        console.log(JSON.stringify(custom));

        // Circular error
        try {
            const c = {};
            c.self = c;
            JSON.stringify(c);
        } catch (e) {
            console.log("circ:", e.name);
        }

        // Syntax error
        try {
            JSON.parse("{bad}");
        } catch (e) {
            console.log("syn:", e.name);
        }

        // Overridden JSON.stringify / JSON.parse must still be respected
        const origS = JSON.stringify;
        JSON.stringify = (v) => "custom:" + origS(v);
        console.log(JSON.stringify({ k: 1 }));
        JSON.stringify = origS;
    "#;
    assert_diff("json_fastpath_and_fallbacks", src, SourceKind::JavaScript);
}

#[test]
fn diff_multi_stmt_inline_and_fixed_point_sra() {
    assert_diff(
        "multi_stmt_inline_and_sra",
        r#"
function clampAdd(a, b, hi) {
    let s = a + b;
    if (s > hi) {
        return hi;
    }
    let adj = s * 2;
    return adj - 1;
}

function makePair(x, y) {
    let inner = { v: x + y };
    let outer = { a: inner, b: y - x };
    return outer.a.v + outer.b;
}

function swapAndTuple(n) {
    let p = { x: 1, y: 2 };
    let acc = 0;
    for (let i = 0; i < n; i++) {
        p = { x: p.y + 1, y: p.x + i };
        let tup = [p.x, p.y, i];
        tup[0] = tup[0] + tup[2];
        acc += tup[0] + tup[1] + tup.length;
    }
    return acc + p.x + p.y;
}

function closureInline(k) {
    let f = (x) => {
        let t = x + k;
        if (t > 20) return t - 5;
        return t * 3;
    };
    return f(4) + f(18);
}

let s1 = 0;
for (let i = 0; i < 10; i++) {
    s1 += clampAdd(i, i + 3, 12) + makePair(i, i * 2);
}
console.log(s1, swapAndTuple(12), closureInline(7));
"#,
        SourceKind::JavaScript,
    );
}

#[test]
fn diff_bump_alloc_fields_copy_and_init() {
    assert_diff(
        "bump_alloc_fields_copy_and_init",
        r#"
function buildChain(n) {
    let head = null;
    for (let i = 0; i < n; i++) {
        head = { v: i, flag: true, zero: -0, nil: null, undef: undefined, next: head };
    }
    let sum = 0;
    let cur = head;
    let count = 0;
    while (cur !== null) {
        sum += cur.v;
        if (count === 0) {
            console.log(cur.flag, Object.is(cur.zero, -0), cur.nil, cur.undef);
        }
        cur = cur.next;
        count++;
    }
    return sum + count;
}

function copyAndMutate(n) {
    let out = [];
    for (let i = 0; i < n; i++) {
        let base = { a: i, b: i * 2, c: i + 3 };
        let cloned = { a: base.a, b: base.b, c: base.c, tag: 42 };
        let pair = [cloned.a, cloned.b, cloned.c, cloned.tag];
        out.push(pair);
    }
    let acc = 0;
    for (let i = 0; i < out.length; i++) {
        let p = out[i];
        acc += p[0] + p[1] + p[2] + p[3];
    }
    return acc;
}

function copyFallback(src) {
    return { a: src.a, b: src.b, extra: 7 };
}

let getterHits = 0;
let tricky = {
    get a() { getterHits++; return 10; },
    get b() { getterHits++; return 20; }
};
let r1 = copyFallback({ a: 1, b: 2 });
let r2 = copyFallback(tricky);
console.log(buildChain(1500), copyAndMutate(800), r1.a, r1.b, r1.extra, r2.a, r2.b, getterHits);
"#,
        SourceKind::JavaScript,
    );
}

#[test]
fn diff_int_arith_licm_rle_bce_const_globals() {
    assert_diff(
        "int_arith_licm_rle_bce_const_globals",
        r#"
const LIMIT = 200;
const SCALE = 3;

function compute(arr, base) {
    let sum = 0;
    let factor = (base | 0) + 5;
    for (let i = 0; i < arr.length; i++) {
        let inv = factor * SCALE + LIMIT;
        if (i >= 0) {
            if (i < arr.length) {
                sum += arr[i] + inv;
            }
        }
    }
    return sum;
}

function rleTest(p) {
    let a = p.x;
    let b = p.y;
    let c = p.x + p.y + a + b;
    p.x = 100;
    let d = p.x;
    return c + d;
}

let a = [];
for (let i = 0; i < 64; i++) a.push((i * 7) & 255);
let obj = { x: 11, y: 22 };
console.log(compute(a, 10), rleTest(obj));
"#,
        SourceKind::JavaScript,
    );
}

#[test]
fn diff_bce_if_merge_and_mutable_global_this() {
    assert_diff(
        "bce_if_merge_and_mutable_global_this",
        r#"
function check(flag: number): number {
  let i = 0;
  if (flag === 1) { i = -1; }
  if (i >= 0) { return 100; }
  return -100;
}
var X = 10;
function getX() { return X; }
globalThis.X = 99;
console.log(check(1), check(0), getX(), X);
"#,
        SourceKind::TypeScript,
    );
}
