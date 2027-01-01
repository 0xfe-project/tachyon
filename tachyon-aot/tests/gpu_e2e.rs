//! Comprehensive End-to-End GPU Compute Test Suite for Tachyon.
//!
//! Tests:
//! - Real in-process GPU execution via `njvm-gpu-rt` (Vulkan 1.2+ / lavapipe or Metal 3)
//!   in Interpreter, Linkerless AOT, and Static-Linked Native AOT modes
//! - Explicit `GpuBuffer` (device residency, `upload`/`download`/`free`) interoperable
//!   with `TypedArray`, `ArrayBuffer`, and `tachyon:unsafe` `StructArray`
//! - Single-platform `.rodata.__njvm_gpu_<sym>` embedding (SPIR-V 1.5 on Linux/Windows,
//!   MSL 3.x on macOS) and pure-CPU dead-stripping (zero GPU symbol residue)
//! - SPIR-V 1.5 validation via spirv-val --target-env vulkan1.2 (when installed)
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

fn ensure_tachyon_abi_staticlib() -> PathBuf {
    static LIB: OnceLock<PathBuf> = OnceLock::new();
    LIB.get_or_init(|| {
        let root = workspace_root();
        let mut cmd = Command::new(env!("CARGO"));
        cmd.args(["build", "-p", "tachyon-abi"]);
        if cfg!(feature = "gc-stress") {
            cmd.args(["--features", "gc-stress"]);
        }
        let status = cmd
            .current_dir(&root)
            .status()
            .expect("build tachyon-abi staticlib");
        assert!(status.success(), "cargo build -p tachyon-abi failed");
        std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join("target"))
            .join("debug/libtachyon_abi.a")
    })
    .clone()
}

fn has_gpu_runtime() -> bool {
    let avail = tachyon_gpu::gpu_available();
    if !avail && std::env::var("TACHYON_REQUIRE_GPU_RT").is_ok_and(|v| v == "1") {
        panic!("TACHYON_REQUIRE_GPU_RT=1 is set, but njvm_gpu_available() returned false");
    }
    avail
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
    // 1. Single-platform GPU compilation checks: SPIR-V 1.5 (+ spirv-val) and Metal MSL 3.x
    let compiled_spv = tachyon_gpu::compile_ts_gpu_module_for_format(
        &format!("/{case_name}.ts"),
        ts_source,
        &[],
        tachyon_gpu::GpuTargetFormat::Spirv,
    )
    .unwrap_or_else(|e| panic!("SPIR-V compile failed for {case_name}: {e}"));
    assert!(
        !compiled_spv.kernels.is_empty(),
        "{case_name} produced zero GPU kernels"
    );
    for k in &compiled_spv.kernels {
        assert!(k.blob.len() >= 20, "SPIR-V too short for {}", k.spec.name);
        assert_eq!(
            &k.blob[0..4],
            &0x0723_0203u32.to_le_bytes(),
            "invalid SPIR-V magic for {}",
            k.spec.name
        );
        validate_spirv_if_available(&format!("{case_name}_{}", k.spec.name), &k.blob);
    }
    if expect_metal {
        let compiled_msl = tachyon_gpu::compile_ts_gpu_module_for_format(
            &format!("/{case_name}.ts"),
            ts_source,
            &[],
            tachyon_gpu::GpuTargetFormat::Metal,
        )
        .unwrap_or_else(|e| panic!("Metal MSL compile failed for {case_name}: {e}"));
        for k in &compiled_msl.kernels {
            let msl = std::str::from_utf8(&k.blob[..k.blob_len as usize])
                .expect("Metal MSL must be valid UTF-8");
            assert!(
                msl.contains("kernel void"),
                "Metal MSL missing 'kernel void' for {case_name}::{}",
                k.spec.name
            );
        }
    }

    if !has_gpu_runtime() {
        eprintln!("skipping live GPU execution for {case_name}: no GPU device available");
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

#[test]
fn gpu_09_gpubuffer_device_residency_and_interop() {
    run_gpu_case_dual_mode(
        "gpu_09_gpubuffer_device_residency_and_interop",
        r#"
import * as unsafe from "tachyon:unsafe";
import { gpu, GpuBuffer, Buffer, BufferMut, f32, u32 } from "tachyon:gpu";

//@tachyon struct
interface Point {
  //@tachyon field f32
  x: number;
  //@tachyon field f32
  y: number;
}

//@tachyon kernel workgroup(64, 1, 1)
function scaleBias(scale: f32, bias: f32, inp: Buffer<f32>, out: BufferMut<f32>): void {
  const i: u32 = gpu.globalId().x;
  if (i >= out.length) return;
  out.set(i, (inp.get(i) ?? 0.0) * scale + bias);
}

//@tachyon kernel workgroup(64, 1, 1)
function addScaled(a: f32, lhs: Buffer<f32>, rhs: Buffer<f32>, out: BufferMut<f32>): void {
  const i: u32 = gpu.globalId().x;
  if (i >= out.length) return;
  out.set(i, a * (lhs.get(i) ?? 0.0) + (rhs.get(i) ?? 0.0));
}

//@tachyon kernel workgroup(32, 1, 1)
function shiftPoints(dx: f32, dy: f32, pts: BufferMut<Point>): void {
  const i: u32 = gpu.globalId().x;
  if (i >= pts.length) return;
  const p = pts.at(i);
  p.x = p.x + dx;
  p.y = p.y + dy;
}

// Verify legacy toSpirv()/toMetal() methods are completely removed
if (typeof (scaleBias as any).toSpirv !== "undefined" || typeof (scaleBias as any).toMetal !== "undefined") {
  throw new Error("toSpirv/toMetal must be removed");
}

const n = 256;
const hostIn = new Float32Array(n);
const hostRhs = new Float32Array(n);
for (let i = 0; i < n; i++) {
  hostIn[i] = i - 64;
  hostRhs[i] = (i & 15) * 0.5;
}

// 1. Device-resident GpuBuffer pipeline: dMid stays strictly on GPU across dispatches
const dIn = GpuBuffer.from(hostIn);
const dMid = GpuBuffer.alloc(n * 4);
const dOut = new GpuBuffer(n * 4);
if (!(dIn instanceof GpuBuffer) || !(dMid instanceof GpuBuffer) || !(dOut instanceof GpuBuffer)) {
  throw new Error("GpuBuffer instanceof check failed");
}
if (dIn.byteLength !== n * 4 || dIn.deviceAddr === 0) {
  throw new Error("GpuBuffer metadata invalid");
}

scaleBias.dispatch(4, 2.0, 5.0, dIn, dMid);
// Mix device-resident GpuBuffer (dMid, dOut) with host TypedArray (hostRhs)
addScaled.dispatch(4, 3.0, dMid, hostRhs, dOut);

const got = new Float32Array(n);
dOut.download(got);

for (let i = 0; i < n; i++) {
  const exp = 3.0 * ((i - 64) * 2.0 + 5.0) + hostRhs[i];
  if (got[i] !== exp) {
    throw new Error("gpubuffer mismatch at " + i + ": got " + got[i] + " exp " + exp);
  }
}

// Re-upload updated host data into existing GpuBuffer and re-dispatch (pipeline cache hit)
for (let i = 0; i < n; i++) {
  hostIn[i] = i * 0.25;
}
dIn.upload(hostIn);
scaleBias.dispatch(4, 4.0, -1.0, dIn, dOut);
dOut.download(got);
for (let i = 0; i < n; i++) {
  const exp = (i * 0.25) * 4.0 - 1.0;
  if (got[i] !== exp) {
    throw new Error("reupload mismatch at " + i + ": got " + got[i] + " exp " + exp);
  }
}

// 2. StructArray <-> GpuBuffer interoperability
const count = 64;
const pts = unsafe.allocArray<Point>(count);
for (let i = 0; i < count; i++) {
  pts[i].x = i * 2;
  pts[i].y = i * -1.5;
}
const dPts = GpuBuffer.from(pts);
shiftPoints.dispatch(2, 1.25, -0.5, dPts);
dPts.download(pts);
for (let i = 0; i < count; i++) {
  const ex = i * 2 + 1.25;
  const ey = i * -1.5 - 0.5;
  if (pts[i].x !== ex || pts[i].y !== ey) {
    throw new Error("struct GpuBuffer mismatch at " + i);
  }
}

dIn.free();
dMid.free();
dOut.free();
dPts.free();
if (!dIn.freed || dIn.byteLength !== 0) {
  throw new Error("GpuBuffer.free did not mark buffer freed");
}

print("gpu_09_gpubuffer_device_residency_and_interop:OK got0=" + got[0] + " pt0=" + pts[0].x + "," + pts[0].y);
"#,
        true,
    );
}

#[test]
fn gpu_10_static_linked_native_aot_and_pure_cpu_dead_stripping() {
    let root = workspace_root();
    let lib_a = ensure_tachyon_abi_staticlib();
    let out_dir = std::env::temp_dir().join(format!("tachyon_gpu_static_{}", std::process::id()));
    std::fs::create_dir_all(&out_dir).expect("create temp dir");

    // 1. Pure-CPU AOT binary linked against libtachyon_abi.a must have zero GPU symbols
    //    and zero .rodata.__njvm_gpu_* sections.
    let cpu_src = r#"
function fib(n: number): number {
  let a = 0;
  let b = 1;
  for (let i = 0; i < n; i++) {
    const t = a + b;
    a = b;
    b = t;
  }
  return a;
}
print("cpu_fib=" + fib(20));
"#;
    let cpu_bin = out_dir.join("pure_cpu_app");
    let cpu_obj = out_dir.join("pure_cpu_app.o");
    let mut cpu_cfg = NativeBuildConfig::for_workspace(&root, false);
    cpu_cfg.abi_static_lib = lib_a.clone();
    cpu_cfg.force_linker = true;
    cpu_cfg.keep_obj_path = Some(cpu_obj.clone());
    compile_source_to_native(
        "pure_cpu.ts",
        cpu_src,
        SourceKind::TypeScript,
        ParseGoal::Script,
        &cpu_bin,
        &cpu_cfg,
    )
    .expect("compile pure CPU AOT binary");

    let cpu_run = Command::new(&cpu_bin)
        .output()
        .expect("run pure CPU binary");
    assert!(cpu_run.status.success(), "pure CPU binary failed");
    assert_eq!(
        String::from_utf8_lossy(&cpu_run.stdout).trim(),
        "cpu_fib=6765"
    );

    let obj_bytes = std::fs::read(&cpu_obj).expect("read pure CPU .o");
    let obj_str = String::from_utf8_lossy(&obj_bytes);
    assert!(
        !obj_str.contains("__njvm_gpu_"),
        "pure CPU .o must not contain __njvm_gpu_ sections or symbols"
    );
    assert!(
        !obj_str.contains("tachyon_gpu_"),
        "pure CPU .o must not reference tachyon_gpu_ symbols"
    );

    // Check linked executable symbols with nm -C (Linux/macOS):
    // Demangling separates actual GPU symbols from generic std/core monomorphizations
    // whose Rust v0 mangled suffix merely records an arbitrary crate disambiguator.
    if let Ok(nm_out) = Command::new("nm").args(["-C"]).arg(&cpu_bin).output()
        && nm_out.status.success()
    {
        let nm_txt = String::from_utf8_lossy(&nm_out.stdout);
        let gpu_syms: Vec<&str> = nm_txt
            .lines()
            .filter(|l| {
                l.contains("njvm_gpu_")
                    || l.contains("tachyon_gpu_")
                    || l.contains("njvm_gpu_rt::")
                    || l.contains("tachyon_gpu::")
                    || l.contains("__njvm_gpu_")
            })
            .collect();
        assert!(
            gpu_syms.is_empty(),
            "pure CPU binary linked with --gc-sections has GPU symbol residue: {gpu_syms:?}"
        );
    }

    // 2. Single-file CPU+GPU AOT binary linked against libtachyon_abi.a (embedded single-platform
    //    .rodata.__njvm_gpu_<sym> + in-process njvm-gpu-rt).
    let gpu_src = r#"
import { gpu, GpuBuffer, Buffer, BufferMut, f32, u32 } from "tachyon:gpu";

//@tachyon kernel workgroup(64, 1, 1)
function saxpy(a: f32, x: Buffer<f32>, y: Buffer<f32>, out: BufferMut<f32>): void {
  const i: u32 = gpu.globalId().x;
  if (i >= out.length) return;
  out.set(i, a * (x.get(i) ?? 0.0) + (y.get(i) ?? 0.0));
}

const n = 256;
const x = new Float32Array(n);
const y = new Float32Array(n);
for (let i = 0; i < n; i++) {
  x[i] = i;
  y[i] = i * 2;
}
const dx = GpuBuffer.from(x);
const dy = GpuBuffer.from(y);
const dout = GpuBuffer.alloc(n * 4);
saxpy.dispatch(4, 3.0, dx, dy, dout);
const out = new Float32Array(n);
dout.download(out);
for (let i = 0; i < n; i++) {
  const exp = 3.0 * i + i * 2;
  if (out[i] !== exp) {
    throw new Error("mismatch at " + i + ": got " + out[i] + " exp " + exp);
  }
}
dx.free();
dy.free();
dout.free();
print("gpu_static_aot:OK out255=" + out[255]);
"#;
    let gpu_bin = out_dir.join("gpu_static_app");
    let gpu_obj = out_dir.join("gpu_static_app.o");
    let mut gpu_cfg = NativeBuildConfig::for_workspace(&root, false);
    gpu_cfg.abi_static_lib = lib_a;
    gpu_cfg.force_linker = true;
    gpu_cfg.keep_obj_path = Some(gpu_obj.clone());
    compile_source_to_native(
        "gpu_static.ts",
        gpu_src,
        SourceKind::TypeScript,
        ParseGoal::Script,
        &gpu_bin,
        &gpu_cfg,
    )
    .expect("compile GPU static AOT binary");

    // Verify single-platform .rodata.__njvm_gpu_saxpy section in object file
    let gpu_obj_bytes = std::fs::read(&gpu_obj).expect("read GPU .o");
    let gpu_obj_txt = String::from_utf8_lossy(&gpu_obj_bytes);
    assert!(
        gpu_obj_txt.contains(".rodata.__njvm_gpu_saxpy"),
        "GPU .o missing .rodata.__njvm_gpu_saxpy section"
    );
    #[cfg(not(target_os = "macos"))]
    assert!(
        !gpu_obj_txt.contains("#include <metal_stdlib>"),
        "Linux/Windows GPU .o must embed SPIR-V only, not Metal MSL"
    );
    #[cfg(target_os = "macos")]
    assert!(
        gpu_obj_txt.contains("#include <metal_stdlib>"),
        "macOS GPU .o must embed Metal MSL"
    );

    if has_gpu_runtime() {
        let gpu_run = Command::new(&gpu_bin)
            .output()
            .expect("run GPU static AOT binary");
        assert!(
            gpu_run.status.success(),
            "GPU static AOT binary failed:
stdout: {}
stderr: {}",
            String::from_utf8_lossy(&gpu_run.stdout),
            String::from_utf8_lossy(&gpu_run.stderr),
        );
        assert_eq!(
            String::from_utf8_lossy(&gpu_run.stdout).trim(),
            "gpu_static_aot:OK out255=1275"
        );
    }

    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn gpu_11_cross_target_single_platform_rodata_embedding() {
    use codegen_core::{OptimizationLevel, TargetSpec};
    use tachyon_aot::backend::compile_with_backend;
    use tachyon_aot::lower::lower_direct;
    use tachyon_aot::njvm_backend::{NjvmBackend, NjvmBackendConfig, PrecompiledGpuKernel};

    let src = r#"
import { gpu, Buffer, BufferMut, f32, u32 } from "tachyon:gpu";

//@tachyon kernel workgroup(64, 1, 1)
function add1(x: Buffer<f32>, out: BufferMut<f32>): void {
  const i: u32 = gpu.globalId().x;
  if (i >= out.length) return;
  out.set(i, (x.get(i) ?? 0.0) + 1.0);
}
"#;
    let (_meta, module) = lower_direct(
        "cross_gpu.ts",
        src,
        SourceKind::TypeScript,
        ParseGoal::Script,
    )
    .expect("lower_direct");

    // 1. Linux x86_64 -> SPIR-V only
    let spv_mod = tachyon_gpu::compile_ts_gpu_module_for_format(
        "cross_gpu.ts",
        src,
        &[],
        tachyon_gpu::GpuTargetFormat::Spirv,
    )
    .expect("compile SPIR-V");
    let spv_k = &spv_mod.kernels[0];
    let linux_out = compile_with_backend(
        &module,
        &NjvmBackend::new(NjvmBackendConfig {
            emit_main: true,
            fallback_js_source: Some(String::new()),
            enable_gpu_runtime: true,
            precompiled_gpu_kernels: vec![PrecompiledGpuKernel {
                name: spv_k.spec.name.clone(),
                format: spv_k.format,
                workgroup_size: spv_k.spec.workgroup_size,
                param_size: spv_k.param_size,
                blob: spv_k.blob.clone(),
                blob_len: spv_k.blob_len,
            }],
            gc_stress_interval: 0,
            target: TargetSpec::linux_x86_64_native(),
            opt_level: OptimizationLevel::O1,
        }),
    )
    .expect("emit Linux GPU object");
    assert_eq!(&linux_out.object_bytes[..4], b"ELF");
    let linux_txt = String::from_utf8_lossy(&linux_out.object_bytes);
    assert!(linux_txt.contains(".rodata.__njvm_gpu_add1"));
    assert!(!linux_txt.contains("#include <metal_stdlib>"));

    // 2. macOS ARM64 -> MSL only
    let msl_mod = tachyon_gpu::compile_ts_gpu_module_for_format(
        "cross_gpu.ts",
        src,
        &[],
        tachyon_gpu::GpuTargetFormat::Metal,
    )
    .expect("compile MSL");
    let msl_k = &msl_mod.kernels[0];
    let mac_out = compile_with_backend(
        &module,
        &NjvmBackend::new(NjvmBackendConfig {
            emit_main: true,
            fallback_js_source: Some(String::new()),
            enable_gpu_runtime: true,
            precompiled_gpu_kernels: vec![PrecompiledGpuKernel {
                name: msl_k.spec.name.clone(),
                format: msl_k.format,
                workgroup_size: msl_k.spec.workgroup_size,
                param_size: msl_k.param_size,
                blob: msl_k.blob.clone(),
                blob_len: msl_k.blob_len,
            }],
            gc_stress_interval: 0,
            target: TargetSpec::darwin_arm64_aot(),
            opt_level: OptimizationLevel::O1,
        }),
    )
    .expect("emit macOS GPU object");
    let mac_txt = String::from_utf8_lossy(&mac_out.object_bytes);
    assert!(mac_txt.contains("#include <metal_stdlib>"));
    assert!(mac_txt.contains("kernel void add1"));
    assert!(
        !mac_out
            .object_bytes
            .windows(4)
            .any(|w| w == 0x0723_0203u32.to_le_bytes()),
        "macOS GPU object must not embed SPIR-V magic"
    );
}
