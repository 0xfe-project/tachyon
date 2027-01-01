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

**Full JavaScript &amp; TypeScript. Linkerless 3.7 MB native AOT binaries. Native GPU compute.**

Tachyon is a pure-Rust JavaScript/TypeScript engine and native AOT compiler powered by **NJVM**. It runs full dynamic JavaScript with a shared heap and garbage collector across interpreted and natively compiled code, compiles directly to standalone executables without `clang` or `ld`, and adds opt-in **`//@tachyon kernel` GPU compute** (SPIR-V 1.5 / Metal MSL 3.x) and **`//@tachyon struct` C-ABI interop**.

---

## Why Tachyon

- **Full JS/TS, not a subset.** Dynamic objects, closures, prototypes, generators, `async`/`await`, `eval`, and standard built-ins work out of the box. Unsupported functions seamlessly fall back to the interpreter on the same heap.
- **Linkerless native AOT (`tachyonc`).** Compiles JS/TS directly to PIC machine code via NJVM and packs a **~3.7 MB** standalone executable (`Tachyon Image v1` + `tachyon-stub`) with zero external toolchain dependencies.
- **Faster than V8 (Node.js) on 19/22 benchmarks.** Multi-statement inlining, fixed-point aggregate SRA, inline bump-pointer allocation (`FieldsCopy` / `FieldsInit`), range-based integer arithmetic, LICM/RLE/BCE, zero-copy `SlicedOneByte` strings, and non-moving generational sticky-mark GC.
- **Native GPU Compute (`tachyon:gpu` + `//@tachyon kernel`).** Write compute kernels directly in TypeScript and compile them to **SPIR-V 1.5** (Vulkan/wgpu) or **Metal MSL 3.x** with zero external shader compilers. See [GPU Compute Guide](docs/gpu.md).
- **Zero-`libffi` C ABI (`//@tachyon struct` + `tachyon:unsafe`).** Real LP64 `repr(C)` struct layouts, raw pointers (`Ptr<T>`), GC-managed `Ref<T>`, and a built-in `global_asm!` SysV trampoline identical in interpreter and AOT modes. See [Unsafe &amp; C-ABI Spec](docs/unsafe.md).

---

## Benchmarks

Same-source TypeScript benchmarks (median of 3 runs, Linux x86_64, `node benches/tachyon/run_bench.mjs`). All 22 outputs match across Tachyon AOT, Node.js (V8), and Bun.

| Benchmark | Category | Tachyon AOT (ms) | Node.js V8 (ms) | Bun (ms) | vs V8 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `shape-objfield` | Object shapes &amp; IC | **2.8** | 45.0 | 3.7 | **16.07×** |
| `intloop` | Integer loop &amp; arithmetic | **126.6** | 492.5 | 579.7 | **3.89×** |
| `closures` | Closures &amp; upvalues | **77.5** | 297.9 | 132.0 | **3.84×** |
| `generators` | Native generators | **19.1** | 70.0 | 27.8 | **3.66×** |
| `tree_gc` | Binary tree alloc &amp; GC | **17.8** | 60.7 | 11.3 | **3.41×** |
| `mapfilter` | Higher-order array ops | **126.1** | 256.8 | 207.7 | **2.04×** |
| `fib` | Recursive calls | **148.3** | 301.7 | 198.8 | **2.03×** |
| `floatloop` | Floating-point loop | **241.8** | 431.5 | 255.7 | **1.78×** |
| `str_slice_regex` | Zero-copy slice &amp; regex | **31.3** | 50.4 | 8.8 | **1.61×** |
| `arrayops` | Dense array mutation | **470.6** | 638.9 | 772.8 | **1.36×** |
| `matmul` | 800×800 2D matrix mul | **286.1** | 383.5 | 464.4 | **1.34×** |
| `json_stringify` | JSON serialization | **149.8** | 190.5 | 115.4 | **1.27×** |
| `json_parse` | JSON parsing | **152.3** | 190.2 | 54.4 | **1.25×** |
| `sieve` | Prime sieve | **503.1** | 627.7 | 356.3 | **1.25×** |
| `alloc` | Object allocation | **294.6** | 353.7 | 455.8 | **1.20×** |
| `async_await` | Native async/await | **69.6** | 81.5 | 36.4 | **1.17×** |
| `quicksort` | In-place sort | **208.0** | 231.8 | 167.3 | **1.11×** |
| `nbody` | N-body physics | **228.8** | 252.5 | 214.4 | **1.10×** |
| `obj_alloc_copy` | Bump alloc &amp; `FieldsCopy` | **55.4** | 58.3 | 18.1 | **1.05×** |
| `branch_logic` | Branch-heavy logic | 503.2 | **471.5** | 553.9 | 0.94× |
| `strconcat` | Rope string concat | 475.3 | **325.9** | 551.7 | 0.69× |
| `inline_sra` | Multi-stmt inline &amp; SRA | 126.4 | **61.2** | 23.6 | 0.48× |

See [docs/benchmarks.md](docs/benchmarks.md) for methodology and opt-in `//@tachyon struct` / `//@tachyon kernel` numbers.

---

## Native GPU Compute

Annotate a TypeScript function with `//@tachyon kernel` to compile it directly to **SPIR-V 1.5** or **Metal MSL 3.x** and dispatch it through `"tachyon:gpu"`:

```ts
import * as gpu from "tachyon:gpu";

//@tachyon kernel
function saxpy(a: Float32Array, b: Float32Array, out: Float32Array, alpha: number, n: number): void {
  const i = gpu.globalIdX();
  if (i < n) out[i] = alpha * a[i] + b[i];
}
```

The `tachyon-gpu` `runtime` feature has zero compiler (`njvm-*` / `tsrs`) dependencies, keeping AOT stubs minimal. Full details: [docs/gpu.md](docs/gpu.md).

---

## C ABI &amp; Unsafe

Annotate a `class` or `interface` with `//@tachyon struct` for native LP64 `repr(C)` layout and use `"tachyon:unsafe"` for zero-overhead C interop:

```ts
import * as u from "tachyon:unsafe";

//@tachyon struct
interface Vec3 { x: f64; y: f64; z: f64; }

const v = u.alloc<Vec3>();
v.x = 1.0; v.y = 2.0; v.z = 3.0;
```

Full details: [docs/unsafe.md](docs/unsafe.md).

---

## Quick Start

```bash
# Build interpreter, AOT compiler, and linkerless stub
cargo build --release --bin tachyon -p tachyon-aot --bin tachyonc -p tachyon-abi --bin tachyon-stub

# Run directly in the interpreter
./target/release/tachyon script.ts

# Compile to a standalone native executable (no clang/ld required)
./target/release/tachyonc script.ts --release -o ./app
./app
```

---

## Documentation

| Topic | Document |
| :--- | :--- |
| Installation &amp; build profiles | [docs/install.md](docs/install.md) |
| Architecture &amp; hybrid execution | [docs/architecture.md](docs/architecture.md) |
| AOT compiler &amp; NJVM backend | [docs/compiler.md](docs/compiler.md) |
| Heap, shapes &amp; non-moving GC | [docs/heap.md](docs/heap.md) |
| GPU compute (`//@tachyon kernel`) | [docs/gpu.md](docs/gpu.md) |
| C-ABI structs &amp; `tachyon:unsafe` | [docs/unsafe.md](docs/unsafe.md) |
| Embedding in Rust, C &amp; Wasm | [docs/embedding.md](docs/embedding.md) · [docs/api.md](docs/api.md) |
| Benchmarks &amp; Test262 status | [docs/benchmarks.md](docs/benchmarks.md) · [docs/test262.md](docs/test262.md) |

## License

MIT / Apache-2.0.
