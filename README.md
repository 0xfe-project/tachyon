<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-banner-dark.svg">
    <img alt="Tachyon — a JavaScript engine in Rust with a native AOT compiler and GPU compute" src="docs/assets/hero-banner-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#native-gpu-compute">GPU Compute</a> ·
  <a href="#c-abi--unsafe">C ABI &amp; Unsafe</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#documentation">Docs</a>
</p>

**Full JavaScript &amp; TypeScript engine in Rust. Linkerless 3.7 MB native AOT binaries. Native GPU compute.**

Tachyon is a pure-Rust JavaScript/TypeScript engine and native AOT compiler powered by **NJVM**. It runs full dynamic JavaScript with a shared heap and garbage collector across interpreted and natively compiled code, compiles directly to standalone executables without `clang` or `ld`, and adds opt-in **`//@tachyon kernel` GPU compute** (SPIR-V 1.5 / Metal MSL 3.x) and **`//@tachyon struct` C-ABI interop**.

> Looking for a full Node.js/WinterTC-compatible runtime, package manager, dev server (`--watch`/`--hmr`), and multi-module bundler built on Tachyon? See **[Xmas.JS](https://github.com/0xfe-project/Xmas.JS)**.

---

## Why Tachyon

- **Full JS/TS, not a subset.** Dynamic objects, closures, prototypes, generators, `async`/`await`, `eval`, and standard built-ins work out of the box. Unsupported functions fall back to the interpreter on the same heap.
- **Linkerless native AOT (`tachyonc`).** Compiles single or multi-module JS/TS directly to PIC machine code via NJVM and packs a **~3.7 MB** standalone executable (`Tachyon Image v1` + `tachyon-stub`) with zero external toolchain dependencies.
- **Faster than V8 (Node.js) on 18/22 benchmarks (up to 17.5×).** Single-pass `tsrs` frontend, multi-statement inlining, fixed-point aggregate SRA, inline bump-pointer allocation (`FieldsCopy` / `FieldsInit`), range-based integer arithmetic, LICM/RLE/BCE, zero-copy `SlicedOneByte` strings, and non-moving generational sticky-mark GC.
- **Native GPU Compute (`tachyon:gpu` + `//@tachyon kernel`).** Write compute kernels directly in TypeScript and compile them to **SPIR-V 1.5** (Vulkan/wgpu) or **Metal MSL 3.x** with zero external shader compilers. See [GPU Compute Guide](docs/gpu.md).
- **Zero-`libffi` C ABI (`//@tachyon struct` + `tachyon:unsafe`).** Real LP64 `repr(C)` struct layouts, raw pointers (`Ptr<T>`), GC-managed `Ref<T>`, and a built-in `global_asm!` SysV trampoline identical in interpreter and AOT modes. See [Unsafe &amp; C-ABI Spec](docs/unsafe.md).

---

## Benchmarks

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-node-bun-dark.svg">
    <img alt="Tachyon AOT vs Node.js V8 vs Bun Same-Source TypeScript Benchmarks" src="docs/assets/bench-node-bun-light.svg" width="100%">
  </picture>
</p>

<details>
<summary>Full 22-program same-source TypeScript table (median of 3 runs, Linux x86_64, 22/22 byte-identical stdout)</summary>

| Benchmark | Category | Tachyon AOT (ms) | Node.js V8 (ms) | Bun (ms) | vs V8 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `shape-objfield` | Object shapes &amp; IC | **2.6** | 45.5 | 4.5 | **17.50×** |
| `intloop` | Integer loop &amp; arithmetic | **125.9** | 504.0 | 588.1 | **4.00×** |
| `closures` | Closures &amp; upvalues | **73.8** | 289.6 | 131.4 | **3.92×** |
| `generators` | Native generators | **19.7** | 68.0 | 28.8 | **3.45×** |
| `tree_gc` | Binary tree alloc &amp; GC | **18.5** | 59.2 | 11.0 | **3.20×** |
| `fib` | Recursive calls | **149.5** | 308.2 | 200.6 | **2.06×** |
| `mapfilter` | Higher-order array ops | **121.2** | 242.1 | 190.1 | **2.00×** |
| `floatloop` | Floating-point loop | **235.9** | 422.6 | 247.8 | **1.79×** |
| `str_slice_regex` | Zero-copy slice &amp; regex | **30.8** | 49.6 | 7.9 | **1.61×** |
| `matmul` | 800×800 2D matrix mul | **280.2** | 377.8 | 450.3 | **1.35×** |
| `arrayops` | Dense array mutation | **458.9** | 612.5 | 741.0 | **1.33×** |
| `json_stringify` | JSON serialization | **143.1** | 186.4 | 108.4 | **1.30×** |
| `inline_sra` | Multi-stmt inline &amp; SRA | **47.0** | 59.1 | 22.5 | **1.26×** |
| `sieve` | Prime sieve | **476.5** | 596.9 | 326.4 | **1.25×** |
| `json_parse` | JSON parsing | **152.1** | 189.0 | 54.6 | **1.24×** |
| `async_await` | Native async/await | **68.4** | 81.2 | 32.4 | **1.19×** |
| `nbody` | N-body physics | **229.6** | 253.1 | 214.7 | **1.10×** |
| `quicksort` | In-place sort | **208.1** | 225.6 | 164.0 | **1.08×** |
| `obj_alloc_copy` | Bump alloc &amp; `FieldsCopy` | 55.8 | **55.1** | 17.7 | 0.99× |
| `branch_logic` | Branch-heavy logic | 497.3 | **463.6** | 546.1 | 0.93× |
| `strconcat` | Rope string concat | 473.3 | **325.1** | 538.9 | 0.69× |
| `alloc` | Heavy object allocation | 510.1 | **336.9** | 435.1 | 0.66× |

</details>

See [docs/benchmarks.md](docs/benchmarks.md) for methodology, optimization progression, and opt-in `//@tachyon struct` / `//@tachyon kernel` details.

---

## Native GPU Compute

Annotate TypeScript compute functions with `//@tachyon kernel` and dispatch them through `tachyon:gpu`. NJVM lowers kernels straight to **SPIR-V 1.5** or **Metal MSL 3.x** (no `glslang`, `shaderc`, or `naga`):

```ts
import * as gpu from "tachyon:gpu";

//@tachyon kernel
function saxpy(a: f32, x: Float32Array, y: Float32Array, n: u32): void {
  const i = gpu.globalIdX();
  if (i < n) y[i] = a * x[i] + y[i];
}

const x = new Float32Array([1, 2, 3, 4]);
const y = new Float32Array([10, 20, 30, 40]);
gpu.dispatch(saxpy, { grid: [1, 1, 1], block: [64, 1, 1] }, 2.0, x, y, 4);
```

---

## C ABI &amp; Unsafe

Declare native C structs directly in TypeScript with `//@tachyon struct` and call C libraries without `libffi`:

```ts
import * as unsafe from "tachyon:unsafe";

//@tachyon struct repr(C)
class Point {
  //@tachyon field f64
  x = 0;
  //@tachyon field f64
  y = 0;
}

const p = new Point();
p.x = 3.0; p.y = 4.0;
const ptr = unsafe.addrOf(p); // stable non-moving GC address
```

---

## Quick Start

```sh
# Build interpreter, linkerless stub, and native AOT compiler
cargo build --release --bin tachyon
cargo build --release -p tachyon-abi --bin tachyon-stub -p tachyon-aot --bin tachyonc

# Run TypeScript or JavaScript directly
./target/release/tachyon app.ts

# Compile to a standalone native executable (no clang/ld needed)
./target/release/tachyonc --release app.ts -o ./app
./app

# Inspect emitted GPU shaders
./target/release/tachyonc --emit-spirv kernel.ts -o kernel.spv
./target/release/tachyonc --emit-metal kernel.ts -o kernel.metal
```

---

## Documentation

- [Benchmarks &amp; Methodology](docs/benchmarks.md) — 22-program suite, optimization breakdown, and reproducibility.
- [Native GPU Compute (`tachyon:gpu`)](docs/gpu.md) — `//@tachyon kernel`, `//@tachyon shared`, SPIR-V 1.5 &amp; Metal MSL 3.x.
- [C ABI &amp; Unsafe (`tachyon:unsafe`)](docs/unsafe.md) — `//@tachyon struct`, `Ptr<T>`, `Ref<T>`, and SysV trampoline spec.
- [Architecture &amp; Embedding](docs/architecture.md) — Heap model, single-pass frontend, Rust/C/WASM embedding.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
