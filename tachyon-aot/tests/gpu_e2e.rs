//! Comprehensive End-to-End GPU Compute Test Suite for Tachyon.
//!
//! Tests:
//! - Real Vulkan GPU execution (via njvm-vk-run) in BOTH Interpreter and Linkerless AOT modes
//! - SPIR-V 1.5 validation via spirv-val --target-env vulkan1.2 (when installed)
//! - Metal MSL 3.x codegen checks
//! - Diverse workloads: SAXPY, shared-memory reduction, 2D tiled GEMM,
//!   //@tachyon struct + tachyon:unsafe StructArray particles, atomics histogram,
//!   recursion + indirect function-pointer dispatch, Math + control flow, multi-kernel pipeline
//! - Static GPU subset validation error cases
//! - tachyonc --emit-spirv / --emit-metal / --kernel CLI flags

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use tachyon::engine::api::core::{CliHelpers, EvalOptions, Host, Runtime, RuntimeOptions, Stream};
use tachyon_aot::{NativeBuildConfig, ParseGoal, SourceKind, compile_source_to_native};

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

fn ensure_tachyon_stub() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        let root = workspace_root();
        let mut cmd = Command::new(env!("CARGO"));
        cmd.args(["build", "-p", "tachyon-abi", "--bin", "tachyon-stub"]);
        if cfg!(feature = "gc-stress") {
            cmd.args(["--features", "gc-stress"]);
        }
        let status = cmd.current_dir(&root).status().expect("build tachyon-stub");
        assert!(
            status.success(),
            "cargo build -p tachyon-abi --bin tachyon-stub failed"
        );
    });
}

fn has_gpu_runner() -> bool {
    tachyon_gpu::locate_or_build_vk_runner().is_ok()
}

fn validate_spirv_if_available(name: &str, spv: &[u8]) {
    let spirv_val = if Path::new("/usr/sbin/spirv-val").exists() {
        Some("/usr/sbin/spirv-val")
    } else if Path::new("/usr/bin/spirv-val").exists() {
        Some("/usr/bin/spirv-val")
    } else {
        None
    };
    if let Some(bin) = spirv_val {
        let tmp =
            std::env::temp_dir().join(format!("tachyon_gpu_val_{name}_{}.spv", std::process::id()));
        std::fs::write(&tmp, spv).expect("write spv for spirv-val");
        let out = Command::new(bin)
            .args(["--target-env", "vulkan1.2"])
            .arg(&tmp)
            .output()
            .expect("run spirv-val");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "spirv-val failed for {name}:
stdout: {}
stderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}

fn run_gpu_case_dual_mode(case_name: &str, ts_source: &str, expect_metal: bool) {
    // 1. Direct GPU compilation + SPIR-V validation + Metal MSL check
    let compiled = tachyon_gpu::compile_ts_gpu_module(&format!("/{case_name}.ts"), ts_source)
        .unwrap_or_else(|e| panic!("GPU compile failed for {case_name}: {e}"));
    assert!(
        !compiled.kernels.is_empty(),
        "{case_name} produced zero GPU kernels"
    );
    for k in &compiled.kernels {
        assert!(k.spirv.len() >= 20, "SPIR-V too short for {}", k.spec.name);
        assert_eq!(
            &k.spirv[0..4],
            &0x0723_0203u32.to_le_bytes(),
            "invalid SPIR-V magic for {}",
            k.spec.name
        );
        validate_spirv_if_available(&format!("{case_name}_{}", k.spec.name), &k.spirv);
        if expect_metal {
            let msl = k.metal.as_deref().unwrap_or_else(|| {
                panic!(
                    "Metal MSL failed for {case_name}::{}: {:?}",
                    k.spec.name, k.metal_error
                )
            });
            assert!(
                msl.contains("kernel void"),
                "Metal MSL missing 'kernel void' for {case_name}::{}",
                k.spec.name
            );
        }
    }

    if !has_gpu_runner() {
        eprintln!("skipping live GPU execution for {case_name}: no Vulkan runner found");
        return;
    }

    // 2. Interpreter execution
    let lowered = tachyon_frontend::lower(
        &format!("/{case_name}.ts"),
        ts_source,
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
    let _gpu = tachyon_gpu::install_gpu_module(&rt).expect("install_gpu_module");
    if let Err(err) = ctx.eval_with_options(&lowered.code, &EvalOptions::default()) {
        let out = String::from_utf8_lossy(&stdout.lock().unwrap()).into_owned();
        let err_s = String::from_utf8_lossy(&stderr.lock().unwrap()).into_owned();
        panic!(
            "Interpreter failed for {case_name}: {err:?}
stdout: {out}
stderr: {err_s}
lowered JS:
{}",
            lowered.code
        );
    }
    let _ = rt.run_jobs();
    let interp_out = String::from_utf8_lossy(&stdout.lock().unwrap()).into_owned();
    assert!(
        interp_out.contains(&format!("{case_name}:OK")),
        "Interpreter output missing {case_name}:OK marker: {interp_out:?}"
    );

    // 3. Linkerless AOT execution (precompiled SPIR-V + Metal embedded in .rodata)
    ensure_tachyon_stub();
    let out_dir = std::env::temp_dir().join("tachyon_gpu_e2e_bins");
    std::fs::create_dir_all(&out_dir).expect("create temp dir");
    let bin_path = out_dir.join(format!("{case_name}_{}.out", std::process::id()));
    let mut cfg = NativeBuildConfig::for_workspace(&workspace_root(), false);
    cfg.gc_stress_interval = if cfg!(feature = "gc-stress") { 1 } else { 0 };
    compile_source_to_native(
        &format!("/{case_name}.ts"),
        ts_source,
        SourceKind::TypeScript,
        ParseGoal::Script,
        &bin_path,
        &cfg,
    )
    .unwrap_or_else(|e| panic!("AOT compile failed for {case_name}: {e}"));

    let aot_out = Command::new(&bin_path)
        .output()
        .unwrap_or_else(|e| panic!("run AOT binary for {case_name}: {e}"));
    let _ = std::fs::remove_file(&bin_path);
    assert!(
        aot_out.status.success(),
        "AOT binary failed for {case_name}:
stdout: {}
stderr: {}",
        String::from_utf8_lossy(&aot_out.stdout),
        String::from_utf8_lossy(&aot_out.stderr),
    );
    let aot_stdout = String::from_utf8_lossy(&aot_out.stdout).into_owned();
    assert_eq!(
        interp_out, aot_stdout,
        "Interpreter vs AOT stdout mismatch for {case_name}"
    );
}

#[test]
fn gpu_01_saxpy() {
    run_gpu_case_dual_mode(
        "gpu_01_saxpy",
        r#"
import { gpu, Buffer, BufferMut, f32, u32 } from "tachyon:gpu";

//@tachyon kernel workgroup(64, 1, 1)
function saxpy(a: f32, x: Buffer<f32>, y: Buffer<f32>, out: BufferMut<f32>): void {
  const i: u32 = gpu.globalId().x;
  if (i >= out.length) return;
  out.set(i, a * (x.get(i) ?? 0.0) + (y.get(i) ?? 0.0));
}

const n = 512;
const x = new Float32Array(n);
const y = new Float32Array(n);
const out = new Float32Array(n);
for (let i = 0; i < n; i++) {
  x[i] = i * 0.5;
  y[i] = 100.0 - i * 0.25;
}
saxpy.dispatch(8, 3.0, x, y, out);
for (let i = 0; i < n; i++) {
  const exp = 3.0 * (i * 0.5) + (100.0 - i * 0.25);
  if (Math.abs(out[i] - exp) > 1e-3) {
    throw new Error("mismatch at " + i + ": got " + out[i] + " exp " + exp);
  }
}
// Second dispatch with different scalar
saxpy.dispatch(8, -1.5, x, y, out);
for (let i = 0; i < n; i++) {
  const exp = -1.5 * (i * 0.5) + (100.0 - i * 0.25);
  if (Math.abs(out[i] - exp) > 1e-3) {
    throw new Error("mismatch2 at " + i + ": got " + out[i] + " exp " + exp);
  }
}
print("gpu_01_saxpy:OK out0=" + out[0] + " out511=" + out[511]);
"#,
        true,
    );
}

#[test]
fn gpu_02_shared_reduce_sum() {
    run_gpu_case_dual_mode(
        "gpu_02_shared_reduce_sum",
        r#"
import { gpu, sync, Buffer, BufferMut, f32, u32 } from "tachyon:gpu";

//@tachyon shared
const sdata = gpu.shared<f32>(64);

//@tachyon kernel workgroup(64, 1, 1)
function reduceSum(input: Buffer<f32>, partials: BufferMut<f32>): void {
  const lid: u32 = gpu.localId().x;
  const gid: u32 = gpu.globalId().x;
  const wg: u32 = gpu.workgroupId().x;
  sdata[lid] = input.get(gid) ?? 0.0;
  sync.workgroup();
  let stride: u32 = 32;
  while (stride > 0) {
    if (lid < stride) {
      sdata[lid] = sdata[lid] + sdata[lid + stride];
    }
    sync.workgroup();
    stride = stride >> 1;
  }
  if (lid === 0) {
    partials.set(wg, sdata[0]);
  }
}

const groups = 4;
const n = groups * 64;
const input = new Float32Array(n);
const partials = new Float32Array(groups);
for (let i = 0; i < n; i++) input[i] = i + 1;

reduceSum.dispatch(groups, input, partials);
let total = 0;
for (let g = 0; g < groups; g++) total += partials[g];
const expected = (n * (n + 1)) / 2;
if (Math.abs(total - expected) > 1e-2) {
  throw new Error("reduce mismatch: got " + total + " exp " + expected);
}
print("gpu_02_shared_reduce_sum:OK total=" + total + " g0=" + partials[0] + " g3=" + partials[3]);
"#,
        true,
    );
}

#[test]
fn gpu_03_tiled_gemm_2d() {
    run_gpu_case_dual_mode(
        "gpu_03_tiled_gemm_2d",
        r#"
import { gpu, sync, Buffer, BufferMut, f32, u32 } from "tachyon:gpu";

const TILE: u32 = 8;

//@tachyon shared
const tileA = gpu.shared<f32>(64);

//@tachyon shared
const tileB = gpu.shared<f32>(64);

//@tachyon kernel workgroup(8, 8, 1)
function gemm(n: u32, a: Buffer<f32>, b: Buffer<f32>, c: BufferMut<f32>): void {
  const row: u32 = gpu.globalId().y;
  const col: u32 = gpu.globalId().x;
  const lr: u32 = gpu.localId().y;
  const lc: u32 = gpu.localId().x;
  let acc: f32 = 0.0;
  const numTiles: u32 = n / TILE;
  for (let t: u32 = 0; t < numTiles; t = t + 1) {
    const aCol: u32 = t * TILE + lc;
    const bRow: u32 = t * TILE + lr;
    tileA[lr * TILE + lc] = a.get(row * n + aCol) ?? 0.0;
    tileB[lr * TILE + lc] = b.get(bRow * n + col) ?? 0.0;
    sync.workgroup();
    for (let k: u32 = 0; k < TILE; k = k + 1) {
      acc = acc + tileA[lr * TILE + k] * tileB[k * TILE + lc];
    }
    sync.workgroup();
  }
  if (row < n && col < n) {
    c.set(row * n + col, acc);
  }
}

const N = 16;
const a = new Float32Array(N * N);
const b = new Float32Array(N * N);
const c = new Float32Array(N * N);
for (let r = 0; r < N; r++) {
  for (let col = 0; col < N; col++) {
    a[r * N + col] = ((r * 3 + col) % 7) - 3;
    b[r * N + col] = ((r + col * 5) % 5) - 2;
  }
}
gemm.dispatch([N / 8, N / 8, 1], N, a, b, c);
for (let r = 0; r < N; r++) {
  for (let col = 0; col < N; col++) {
    let ref = 0;
    for (let k = 0; k < N; k++) ref += a[r * N + k] * b[k * N + col];
    if (Math.abs(c[r * N + col] - ref) > 1e-3) {
      throw new Error("gemm mismatch at (" + r + "," + col + "): got " + c[r * N + col] + " ref " + ref);
    }
  }
}
print("gpu_03_tiled_gemm_2d:OK c0=" + c[0] + " cLast=" + c[N * N - 1]);
"#,
        true,
    );
}

#[test]
fn gpu_04_struct_particles() {
    run_gpu_case_dual_mode(
        "gpu_04_struct_particles",
        r#"
import * as unsafe from "tachyon:unsafe";
import { gpu, BufferMut, f32, u32 } from "tachyon:gpu";

//@tachyon struct
interface Vec2 {
  //@tachyon field f32
  x: number;
  //@tachyon field f32
  y: number;
}

//@tachyon struct
interface Particle {
  //@tachyon field Vec2
  pos: Vec2;
  //@tachyon field Vec2
  vel: Vec2;
  //@tachyon field u32
  steps: number;
}

//@tachyon kernel workgroup(32, 1, 1)
function integrate(dt: f32, particles: BufferMut<Particle>): void {
  const i: u32 = gpu.globalId().x;
  if (i >= particles.length) return;
  const p = particles.at(i);
  p.pos.x = p.pos.x + p.vel.x * dt;
  p.pos.y = p.pos.y + p.vel.y * dt;
  p.steps = p.steps + 1;
}

const count = 64;
const arr = unsafe.allocArray<Particle>(count);
for (let i = 0; i < count; i++) {
  arr[i].pos.x = i;
  arr[i].pos.y = i * 2;
  arr[i].vel.x = 1.5;
  arr[i].vel.y = -0.5;
  arr[i].steps = 10;
}
integrate.dispatch(2, 0.25, arr);
for (let i = 0; i < count; i++) {
  const ex = i + 1.5 * 0.25;
  const ey = i * 2 - 0.5 * 0.25;
  if (Math.abs(arr[i].pos.x - ex) > 1e-4 || Math.abs(arr[i].pos.y - ey) > 1e-4 || arr[i].steps !== 11) {
    throw new Error("particle mismatch at " + i);
  }
}
print("gpu_04_struct_particles:OK p0=" + arr[0].pos.x + "," + arr[0].pos.y + "," + arr[0].steps);
"#,
        true,
    );
}

#[test]
fn gpu_05_atomics_histogram() {
    run_gpu_case_dual_mode(
        "gpu_05_atomics_histogram",
        r#"
import { gpu, atomic, Buffer, BufferMut, u32 } from "tachyon:gpu";

//@tachyon kernel workgroup(64, 1, 1)
function histogram(data: Buffer<u32>, bins: BufferMut<u32>): void {
  const i: u32 = gpu.globalId().x;
  if (i >= data.length) return;
  const v: u32 = data.get(i) ?? 0;
  const bin: u32 = v & 7;
  atomic.add(bins, bin, 1);
}

const n = 1024;
const data = new Uint32Array(n);
const bins = new Uint32Array(8);
const ref = [0, 0, 0, 0, 0, 0, 0, 0];
for (let i = 0; i < n; i++) {
  const v = (i * 37 + 13) >>> 0;
  data[i] = v;
  ref[v & 7]++;
}
histogram.dispatch(16, data, bins);
for (let b = 0; b < 8; b++) {
  if (bins[b] !== ref[b]) {
    throw new Error("bin " + b + " mismatch: got " + bins[b] + " exp " + ref[b]);
  }
}
print("gpu_05_atomics_histogram:OK bins=" + bins[0] + "," + bins[7]);
"#,
        true,
    );
}

#[test]
fn gpu_06_recursion_and_fnptr() {
    run_gpu_case_dual_mode(
        "gpu_06_recursion_and_fnptr",
        r#"
import { gpu, Buffer, BufferMut, u32 } from "tachyon:gpu";

function fib(n: u32): u32 {
  if (n <= 1) return n;
  return fib(n - 1) + fib(n - 2);
}

function doublePlusOne(x: u32): u32 {
  return x * 2 + 1;
}

function squareVal(x: u32): u32 {
  return x * x;
}

//@tachyon kernel workgroup(32, 1, 1)
function evalRecursiveAndIndirect(
  mode: u32,
  input: Buffer<u32>,
  outFib: BufferMut<u32>,
  outFn: BufferMut<u32>
): void {
  const i: u32 = gpu.globalId().x;
  if (i >= input.length) return;
  const v: u32 = input.get(i) ?? 0;
  outFib.set(i, fib(v));
  const op = mode === 0 ? doublePlusOne : squareVal;
  outFn.set(i, op(v));
}

const n = 16;
const input = new Uint32Array(n);
const outFib = new Uint32Array(n);
const outFn = new Uint32Array(n);
for (let i = 0; i < n; i++) input[i] = i;

function cpuFib(k: number): number {
  if (k <= 1) return k;
  return cpuFib(k - 1) + cpuFib(k - 2);
}

evalRecursiveAndIndirect.dispatch(1, 0, input, outFib, outFn);
for (let i = 0; i < n; i++) {
  if (outFib[i] !== cpuFib(i)) throw new Error("fib mismatch at " + i + ": " + outFib[i]);
  if (outFn[i] !== i * 2 + 1) throw new Error("fn0 mismatch at " + i + ": " + outFn[i]);
}
evalRecursiveAndIndirect.dispatch(1, 1, input, outFib, outFn);
for (let i = 0; i < n; i++) {
  if (outFn[i] !== i * i) throw new Error("fn1 mismatch at " + i + ": " + outFn[i]);
}
print("gpu_06_recursion_and_fnptr:OK fib15=" + outFib[15] + " sq15=" + outFn[15]);
"#,
        false,
    );
}

#[test]
fn gpu_07_math_and_control_flow() {
    run_gpu_case_dual_mode(
        "gpu_07_math_and_control_flow",
        r#"
import { gpu, Buffer, BufferMut, f32, i32, u32 } from "tachyon:gpu";

//@tachyon kernel workgroup(32, 1, 1)
function mathAndLoops(src: Buffer<f32>, dst: BufferMut<f32>, counts: BufferMut<i32>): void {
  const i: u32 = gpu.globalId().x;
  if (i >= src.length) return;
  const v: f32 = src.get(i) ?? 0.0;
  const clamped: f32 = Math.min(Math.max(Math.abs(v), 1.0), 100.0);
  const root: f32 = Math.floor(Math.sqrt(clamped) * 10.0) / 10.0;
  dst.set(i, root);

  // Collatz-like bounded loop with continue/break
  let cur: i32 = (i as i32) + 1;
  let steps: i32 = 0;
  while (cur > 1) {
    steps = steps + 1;
    if (steps >= 50) break;
    if ((cur & 1) === 0) {
      cur = cur >> 1;
      continue;
    }
    cur = Math.imul(cur, 3) + 1;
  }
  counts.set(i, steps);
}

const n = 32;
const src = new Float32Array(n);
const dst = new Float32Array(n);
const counts = new Int32Array(n);
for (let i = 0; i < n; i++) src[i] = (i - 16) * 4.0;

mathAndLoops.dispatch(1, src, dst, counts);
for (let i = 0; i < n; i++) {
  const clamped = Math.min(Math.max(Math.abs(src[i]), 1.0), 100.0);
  const expRoot = Math.floor(Math.sqrt(clamped) * 10.0) / 10.0;
  if (Math.abs(dst[i] - expRoot) > 1e-4) {
    throw new Error("math mismatch at " + i + ": got " + dst[i] + " exp " + expRoot);
  }
  let cur = i + 1;
  let steps = 0;
  while (cur > 1) {
    steps++;
    if (steps >= 50) break;
    if ((cur & 1) === 0) { cur = cur >> 1; continue; }
    cur = Math.imul(cur, 3) + 1;
  }
  if (counts[i] !== steps) {
    throw new Error("collatz mismatch at " + i + ": got " + counts[i] + " exp " + steps);
  }
}
print("gpu_07_math_and_control_flow:OK dst0=" + dst[0] + " c26=" + counts[26]);
"#,
        true,
    );
}

#[test]
fn gpu_08_multi_kernel_pipeline() {
    run_gpu_case_dual_mode(
        "gpu_08_multi_kernel_pipeline",
        r#"
import { gpu, Buffer, BufferMut, f32, u32 } from "tachyon:gpu";

const SCALE: f32 = 2.0;
const BIAS: f32 = 5.0;

//@tachyon kernel workgroup(64, 1, 1)
function stageScale(inp: Buffer<f32>, mid: BufferMut<f32>): void {
  const i: u32 = gpu.globalId().x;
  if (i >= mid.length) return;
  mid.set(i, (inp.get(i) ?? 0.0) * SCALE + BIAS);
}

//@tachyon kernel workgroup(64, 1, 1)
function stageSquare(mid: Buffer<f32>, out: BufferMut<f32>): void {
  const i: u32 = gpu.globalId().x;
  if (i >= out.length) return;
  const v: f32 = mid.get(i) ?? 0.0;
  out.set(i, v * v);
}

const n = 128;
const inp = new Float32Array(n);
const mid = new Float32Array(n);
const out = new Float32Array(n);
for (let i = 0; i < n; i++) inp[i] = i - 20;

stageScale.dispatch(2, inp, mid);
stageSquare.dispatch(2, mid, out);
for (let i = 0; i < n; i++) {
  const m = (i - 20) * 2.0 + 5.0;
  const exp = m * m;
  if (Math.abs(out[i] - exp) > 1e-3) {
    throw new Error("pipeline mismatch at " + i + ": got " + out[i] + " exp " + exp);
  }
}
print("gpu_08_multi_kernel_pipeline:OK out0=" + out[0] + " out127=" + out[127]);
"#,
        true,
    );
}

#[test]
fn gpu_static_validation_rejects_invalid_kernels() {
    let bad_cases: &[(&str, &str)] = &[
        (
            "non_void_return",
            r#"
import { Buffer, f32 } from "tachyon:gpu";
//@tachyon kernel workgroup(64, 1, 1)
function bad(x: Buffer<f32>): f32 { return 1.0; }
"#,
        ),
        (
            "packed_struct_in_buffer",
            r#"
import { Buffer, u32 } from "tachyon:gpu";
//@tachyon struct repr(packed)
interface Packed { //@tachyon field u32
  a: number; }
//@tachyon kernel workgroup(64, 1, 1)
function bad(x: Buffer<Packed>): void {}
"#,
        ),
        (
            "js_object_literal_in_kernel",
            r#"
import { BufferMut, f32 } from "tachyon:gpu";
//@tachyon kernel workgroup(64, 1, 1)
function bad(out: BufferMut<f32>): void {
  const o = { a: 1 };
}
"#,
        ),
        (
            "try_catch_in_kernel",
            r#"
import { BufferMut, f32 } from "tachyon:gpu";
//@tachyon kernel workgroup(64, 1, 1)
function bad(out: BufferMut<f32>): void {
  try { out.set(0, 1.0); } catch (e) {}
}
"#,
        ),
        (
            "zero_workgroup_dim",
            r#"
import { BufferMut, f32 } from "tachyon:gpu";
//@tachyon kernel workgroup(0, 1, 1)
function bad(out: BufferMut<f32>): void {}
"#,
        ),
        (
            "write_to_readonly_buffer",
            r#"
import { Buffer, f32 } from "tachyon:gpu";
//@tachyon kernel workgroup(64, 1, 1)
function bad(x: Buffer<f32>): void {
  x.set(0, 1.0);
}
"#,
        ),
        (
            "string_literal_in_kernel",
            r#"
import { BufferMut, f32 } from "tachyon:gpu";
//@tachyon kernel workgroup(64, 1, 1)
function bad(out: BufferMut<f32>): void {
  const s = "hello";
}
"#,
        ),
    ];

    for (name, src) in bad_cases {
        let res = tachyon_gpu::compile_ts_gpu_module(&format!("/{name}.ts"), src);
        assert!(
            res.is_err(),
            "expected static GPU validation error for '{name}', but compilation succeeded"
        );
    }
}

#[test]
fn gpu_cli_emit_spirv_and_metal() {
    let root = workspace_root();
    let tmp_dir = std::env::temp_dir().join(format!("tachyon_gpu_cli_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let ts_path = tmp_dir.join("multi.ts");
    let spv_path = tmp_dir.join("k2.spv");
    let msl_path = tmp_dir.join("k2.metal");
    std::fs::write(
        &ts_path,
        r#"
import { gpu, Buffer, BufferMut, f32, u32 } from "tachyon:gpu";
//@tachyon kernel workgroup(32, 1, 1)
function k1(x: Buffer<f32>, y: BufferMut<f32>): void {
  const i: u32 = gpu.globalId().x;
  if (i < y.length) y.set(i, (x.get(i) ?? 0.0) + 1.0);
}
//@tachyon kernel workgroup(64, 1, 1)
function k2(x: Buffer<f32>, y: BufferMut<f32>): void {
  const i: u32 = gpu.globalId().x;
  if (i < y.length) y.set(i, (x.get(i) ?? 0.0) * 2.0);
}
"#,
    )
    .unwrap();

    let tachyonc = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("target"))
        .join("debug/tachyonc");
    if !tachyonc.exists() {
        let st = Command::new(env!("CARGO"))
            .args(["build", "-p", "tachyon-aot", "--bin", "tachyonc"])
            .current_dir(&root)
            .status()
            .expect("build tachyonc");
        assert!(st.success());
    }
    let out = Command::new(&tachyonc)
        .arg(&ts_path)
        .args(["--kernel", "k2", "--emit-spirv"])
        .arg(&spv_path)
        .arg("--emit-metal")
        .arg(&msl_path)
        .output()
        .expect("run tachyonc --emit-spirv --emit-metal");
    assert!(
        out.status.success(),
        "tachyonc emit failed:
{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let spv = std::fs::read(&spv_path).expect("read k2.spv");
    let msl = std::fs::read_to_string(&msl_path).expect("read k2.metal");
    validate_spirv_if_available("cli_k2", &spv);
    assert!(msl.contains("kernel void"));
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
