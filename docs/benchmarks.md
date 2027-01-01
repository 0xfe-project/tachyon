# Benchmark native programs

## Reproduce the run

Install Node.js (with native TypeScript stripping) and Bun on `PATH`. Build the release AOT compiler and linkerless stub at the repository root:

```sh
cargo build --release --locked -p tachyon-abi --bin tachyon-stub -p tachyon-aot --bin tachyonc
node benches/tachyon/run_bench.mjs
```

The runner compiles **22 TypeScript files** before timing. It runs each native executable, Node.js (V8), and Bun three times in fresh processes. The median wall time in milliseconds includes process startup and excludes native AOT compilation. The runner verifies byte-identical stdout across all engines and exits non-zero on any mismatch. Raw JSON output is written to `/tmp/tachyon_bench_run/results.json`.

## Same-source 22-program suite (Tachyon AOT vs Node.js V8 vs Bun)

Measured on Linux x86_64, `tachyonc --release` (NJVM backend, linkerless `Tachyon Image v1`, GC enabled). All 22 programs produce identical stdout across all three engines.

| Benchmark | Category | Tachyon AOT (ms) | Node.js V8 (ms) | Bun (ms) | Tachyon vs V8 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `shape-objfield` | Object shapes & IC | **2.6** | 45.5 | 4.5 | **17.50×** |
| `intloop` | Integer loop & arithmetic | **125.9** | 504.0 | 588.1 | **4.00×** |
| `closures` | Closures & upvalues | **73.8** | 289.6 | 131.4 | **3.92×** |
| `generators` | Native generators | **19.7** | 68.0 | 28.8 | **3.45×** |
| `tree_gc` | Binary tree alloc & GC | **18.5** | 59.2 | 11.0 | **3.20×** |
| `fib` | Recursive calls | **149.5** | 308.2 | 200.6 | **2.06×** |
| `mapfilter` | Higher-order array ops | **121.2** | 242.1 | 190.1 | **2.00×** |
| `floatloop` | Floating-point loop | **235.9** | 422.6 | 247.8 | **1.79×** |
| `str_slice_regex` | Zero-copy slice & regex | **30.8** | 49.6 | 7.9 | **1.61×** |
| `matmul` | 800×800 2D matrix mul | **280.2** | 377.8 | 450.3 | **1.35×** |
| `arrayops` | Dense array mutation | **458.9** | 612.5 | 741.0 | **1.33×** |
| `json_stringify` | JSON serialization | **143.1** | 186.4 | 108.4 | **1.30×** |
| `inline_sra` | Multi-stmt inline & SRA | **47.0** | 59.1 | 22.5 | **1.26×** |
| `sieve` | Prime sieve | **476.5** | 596.9 | 326.4 | **1.25×** |
| `json_parse` | JSON parsing | **152.1** | 189.0 | 54.6 | **1.24×** |
| `async_await` | Native async/await | **68.4** | 81.2 | 32.4 | **1.19×** |
| `nbody` | N-body physics | **229.6** | 253.1 | 214.7 | **1.10×** |
| `quicksort` | In-place sort | **208.1** | 225.6 | 164.0 | **1.08×** |
| `obj_alloc_copy` | Bump alloc & `FieldsCopy` | 55.8 | **55.1** | 17.7 | 0.99× |
| `branch_logic` | Branch-heavy logic | 497.3 | **463.6** | 546.1 | 0.93× |
| `strconcat` | Rope string concat | 473.3 | **325.1** | 538.9 | 0.69× |
| `alloc` | Heavy object allocation | 510.1 | **336.9** | 435.1 | 0.66× |

> **Scope note on GC:** Sticky-mark minor GC operates on interpreter-managed heap mutations (protected by write barriers across `ic::set_hit`, `shape.rs`, `interp.rs`, and `heap/mod.rs`). During AOT frames where inline direct heap writes execute without per-write barriers, minor GC is gated off and full mark-sweep runs safely at safepoints.

## Optimization progression (vs pre-optimization baseline `31152685`)

- **Opt 1 (Multi-statement inlining + fixed-point aggregate SRA)**: `inline_sra` dropped from **126.4 ms** (pre-fix, un-inlined) to **47.0 ms** (**2.69×** faster, now **1.26×** faster than Node.js V8's 59.1 ms). `closures` improved to **73.8 ms** (**3.92×** vs V8).
- **Opt 2 (AOT inline bump-pointer allocation + `FieldsCopy` / `FieldsInit`)**: `obj_alloc_copy` runs at **55.8 ms** (on par with V8's 55.1 ms) and `tree_gc` runs at **18.5 ms** (**3.20×** vs V8).
- **Opt 3 (`int_arith` interval analysis + LICM / RLE / BCE + `const_globals`)**: `intloop` improved to **125.9 ms** (**4.00×** vs V8) and `fib` improved from **150.7 ms** (baseline `31152685`) to **149.5 ms** (**2.06×** vs V8).
- **Opt 4 (Zero-copy `SlicedOneByte` strings + sticky-mark minor GC)**: `str_slice_regex` runs at **30.8 ms** (**1.61×** vs V8).
- **Opt 5 (`tachyon-regexp` optional NJVM JIT feature)**: Linear ASCII patterns compile to native machine code via NJVM with per-`CompiledRegExp` `OnceLock` caching (zero ABA risk), enabled via `--features regexp-jit` while preserving `#![no_std]` default builds.

## Opt-in `//@tachyon struct` & `//@tachyon kernel` extensions

The 22 benchmarks above are strictly **same-source** standard TypeScript programs so comparisons against Node.js (V8) and Bun remain apples-to-apples.

- **`//@tachyon struct` + `tachyon:unsafe`**: Provides zero-overhead LP64 `repr(C)` flat memory layouts and raw pointer access without JS object headers or hidden-shape guards. Verified end-to-end by `cargo test -p tachyon-aot --test unsafe_abi -- --test-threads=1` (9/9 passing).
- **`//@tachyon kernel` + `tachyon:gpu`**: Compiles TypeScript compute kernels directly to single-platform SPIR-V 1.5 (Vulkan 1.2+) or native Metal MSL 3.x and dispatches in-process via `njvm-gpu-rt` with explicit `GpuBuffer` support. Verified end-to-end by `cargo test -p tachyon-aot --test gpu_e2e` (13/13 passing). See [docs/gpu.md](https://github.com/0xfe-project/tachyon/blob/main/docs/gpu.md) and [docs/unsafe.md](https://github.com/0xfe-project/tachyon/blob/main/docs/unsafe.md) for usage.

## Compare revisions

Use separate checkouts, the same compiler flags, and an idle host. Keep both sets of executables. Alternate which revision runs first. Record the runtime versions, CPU, median, and individual samples. Compare stdout before interpreting a speed difference. Record fallback counts separately: a hybrid program measures both execution paths.
