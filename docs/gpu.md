# Tachyon GPU Compute (`tachyon:gpu`)

Tachyon supports authoring single-file CPU+GPU compute programs directly in TypeScript and compiling GPU kernels through NJVM's `TargetLayout::gpu64()` pipeline to **Vulkan 1.2+ SPIR-V 1.5** (`PhysicalStorageBuffer64`, Linux/Windows) and **Apple Metal MSL 3.x** (macOS/iOS).

Both the `tachyon-gpu` interpreter CLI (`apps/cli-gpu`, via on-demand JIT compilation) and standalone native AOT executables produced by `tachyonc` (with a single target-native shader blob embedded per kernel in `.rodata.__njvm_gpu_<sym>`) dispatch kernels in-process through `njvm-gpu-rt` with identical host semantics.

## Directives

### `//@tachyon kernel [workgroup(x, y, z)]`

Attaches to a top-level TypeScript `function` declaration with a `void` return type:

```ts
import { gpu, Buffer, BufferMut, f32, u32 } from "tachyon:gpu";

//@tachyon kernel workgroup(64, 1, 1)
function saxpy(a: f32, x: Buffer<f32>, y: Buffer<f32>, out: BufferMut<f32>): void {
  const i: u32 = gpu.globalId().x;
  if (i >= out.length) return;
  out.set(i, a * (x.get(i) ?? 0.0) + (y.get(i) ?? 0.0));
}
```

- `workgroup(x, y, z)` defaults to `(64, 1, 1)` if omitted; all three dimensions must be positive integers.
- Allowed parameter types: GPU scalars (`i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`, `u64`, `f32`, `f64`, `bool`), read-only `Buffer<T>`, and read-write `BufferMut<T>`, where `T` is a GPU scalar or a GPU-compatible `//@tachyon struct`.
- At the kernel ABI boundary, each `Buffer<T>` / `BufferMut<T>` parameter expands into `(ptr: u64, len: u32)`.

### `//@tachyon shared [align(N)]`

Declares workgroup-shared memory at module scope:

```ts
//@tachyon shared
const sdata = gpu.shared<f32>(64);
```

- `N` must be a positive integer constant.
- Optional `align(N)` sets explicit alignment in bytes (must be a power of two).

## Device API (`tachyon:gpu`)

- **Thread & Grid Builtins**: `gpu.globalId()`, `gpu.localId()`, `gpu.workgroupId()`, `gpu.workgroupSize()`, `gpu.numWorkgroups()` (each with `.x`, `.y`, `.z` `u32` components), plus 1D shortcuts (`gpu.globalIdX()`, `gpu.localIdX()`, etc.).
- **Buffers**:
  - `buf.length`: element count (`u32`).
  - `buf.get(i) ?? fallback`: bounds-checked read.
  - `buf.set(i, val)` / `buf[i] = val`: bounds-checked write (`BufferMut<T>` only).
  - `buf.at(i)` / `buf[i]`: element reference for `//@tachyon struct` buffers (supports nested struct fields and fixed arrays).
- **Barriers**: `sync.workgroup()`, `sync.workgroupMemory()`, `sync.subgroup()`, `sync.deviceMemory()`.
- **Atomics**: `atomic.load`, `atomic.store`, `atomic.add`, `atomic.sub`, `atomic.and`, `atomic.or`, `atomic.xor`, `atomic.xchg`, `atomic.cmpxchg` on 32-bit or 64-bit integer `BufferMut` or `shared` arrays.
- **Math**: `Math.sqrt`, `Math.abs`, `Math.ceil`, `Math.floor`, `Math.trunc`, `Math.round`, `Math.fround`, `Math.imul`, `Math.min`, `Math.max`.
- **Helpers, Recursion & Indirect Calls**: Top-level pure TypeScript helper functions (including recursion and function-pointer selection via ternary expressions) are lowered automatically through NJVM's Shady restructurer.

## Static Validation Rules

`tachyon-frontend` validates GPU kernels at module load and AOT compile time, rejecting:

- Non-`void` kernel return types or non-positive workgroup dimensions.
- `repr(packed)` structs or structs containing function-pointer fields in GPU buffers or shared memory.
- JavaScript managed/GC constructs inside kernels: object/array/string/template/regex literals, `new`, `try`/`catch`/`throw`, `async`/`await`, `yield`, `with`, `eval`, `class`, and nested closures.
- Writes to read-only `Buffer<T>` parameters.
- Non-uniform barriers (enforced by `njvm-gpu-lower::verify_gpu_module`).

## Host Dispatch & `GpuBuffer`

Each `//@tachyon kernel` function exposes:

- `kernel.dispatch(grid, ...args)`: dispatches in-process via `njvm-gpu-rt` (Vulkan 1.2+ on Linux/Windows, native Metal 3 on macOS). `grid` is either a 1D workgroup count (`number`) or `[gx, gy, gz]`. Buffer arguments accept:
  - Explicit device-resident `GpuBuffer` (zero per-dispatch H2D/D2H transfers for multi-kernel pipelines and benchmarks).
  - Host `TypedArray`, `ArrayBuffer`, or `tachyon:unsafe` `StructArray` (automatic H2D before dispatch, and automatic D2H for `BufferMut<T>` parameters).

Explicit device memory is managed through `GpuBuffer` (exported from `tachyon:gpu` and `tachyonGpu.GpuBuffer`):

- `new GpuBuffer(byteLength | TypedArray | ArrayBuffer | StructArray)`, `GpuBuffer.alloc(byteLength)`, `GpuBuffer.from(src)`.
- `buf.upload(src, dstOffset = 0)` (alias `write`), `buf.download(dst?, srcOffset = 0)` (alias `read`), `buf.free()` (alias `destroy`).
- `buf.byteLength`, `buf.length`, `buf.deviceAddr`, `buf.freed`.
- `gpu.available()` returns a boolean indicating whether `njvm-gpu-rt` detected a usable GPU device; `gpu.info()` returns `{ available, backend }`.

## CLI & Cargo Features

- Compile a standalone native executable with single-platform precompiled kernels embedded in `.rodata.__njvm_gpu_<sym>`:
  ```sh
  tachyonc kernel.ts -o app
  ```
  Pure-CPU programs linked with `tachyonc --linker` emit zero GPU registration calls and strip all `njvm-gpu-rt` symbols.
- Emit standalone shader artifacts with `tachyonc`:
  ```sh
  tachyonc kernel.ts --emit-spirv out.spv --emit-metal out.metal [--kernel name]
  ```
- `tachyon-gpu` separates its features into `runtime` (thin in-process `njvm-gpu-rt` dispatch runtime with zero NJVM/`tsrs` compiler dependencies, used by `tachyon-abi` and `tachyon-stub`) and `jit` (full TS -> NJVM-IR -> single-platform SPIR-V/MSL compiler, used by `tachyon-cli-gpu` and `tachyon-aot`).
