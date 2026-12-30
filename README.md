<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-banner-dark.svg">
    <img alt="Tachyon — a JavaScript engine in Rust with a native AOT compiler" src="docs/assets/hero-banner-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#why-tachyon">Why Tachyon</a> ·
  <a href="#embed-anywhere">Embed</a> ·
  <a href="#documentation">Docs</a>
</p>

Write JavaScript. Embed it in Rust, C or WebAssembly. Or compile it to a native executable.

Tachyon is a JavaScript engine in Rust. It has two ways to run a program, and both share one heap, one object model and one garbage collector: the `tachyon` interpreter evaluates JavaScript directly, and the `tachyonc` native compiler lowers supported functions directly to native machine code via NJVM and packs them linkerlessly into a standalone executable (`Tachyon Image v1` + `tachyon-stub`, with `--linker` available for external C static libraries). A Rust host, a C host and a WebAssembly build can embed the same engine. TypeScript files are accepted too: their type annotations are erased before compilation.

---

## Why Tachyon?

- **The AOT compiler compiles JavaScript — not a TypeScript subset.** There is no static type checker in the pipeline, no language restriction and no `tsconfig.json`. Any JavaScript program is a native compile target: dynamic objects, closures, prototypes, exceptions and the standard built-in objects all compile. When a function is outside what the backend can lower, that function falls back to the interpreter at run time through the same dispatch path, the program keeps running, and the compiler report counts each compiled and fallback function. A TypeScript-only AOT tool has to define a language subset before it can compile; Tachyon starts from JavaScript.
- **Faster and orders of magnitude smaller.** On the 18-program suite (compute, arrays, closures, object shapes, strings, allocation, generators, `async`/`await`, JSON parse/stringify, and short-circuit branching) a natively compiled Tachyon program is a **3.7 MB** standalone executable (packed linkerlessly via NJVM + `tachyon-stub`, retaining the full interpreter for `eval`/`new Function` and hybrid fallback). By geometric mean Tachyon native is **0.59× Node 26.14** (1.7× faster, winning 15/18) and **0.89× Bun 1.5.0** (1.1× faster, winning 11/18), while Node 26.14 ships a 153 MB binary and Bun 1.5.0 ships a 159 MB binary. [Benchmarks ↓](#benchmarks)
- **One engine, four hosts.** The interpreter is a standalone executable with no C compiler at run time; the native compiler emits PIC machine code via NJVM and packs standalone executables linkerlessly with `tachyon-stub` (or any custom host stub via `tachyon-abi::image_loader`, such as Xmas.JS's `xmas-stub`); the Rust API and C API (`tachyon-ffi`) embed the engine in Rust or C applications; and a WebAssembly build runs the same interpreter in a browser.
- **Opt-in C-ABI structs & zero-dependency `"tachyon:unsafe"`.** Annotate a TypeScript `class` or `interface` with `//@tachyon struct` for real LP64 `repr(C)` byte layouts (nested structs, fixed multi-dimensional arrays `T[N][M]`, function-pointer fields), and call native C functions or manipulate raw memory via `"tachyon:unsafe"` (`Ptr<T>`, `Ref<T>`, `allocArray`, `cast`, `bind`, `call`) with a built-in `global_asm!` SysV trampoline — identical behavior in interpreter and AOT modes, with zero `libffi` dependency. See [Unsafe & C-ABI spec](docs/unsafe.md).
- **Native and interpreted code are one program.** Objects, functions, exceptions and roots are shared. A native function calls an interpreted one, an interpreted function calls a native one, and pointers never leave the shared heap. Native code keeps values visible to the collector at allocation and call sites, so collection runs during native execution.
- **Small, predictable footprint.** Values are eight bytes, objects use hidden shapes with inline-cache guards on native property reads, and the collector is non-moving mark-and-sweep over typed arenas with a heap cap in MiB.

---

## Benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-node-bun-dark.svg">
  <img alt="Tachyon vs Node 26.14 vs Bun 1.5.0 on 18 programs" src="docs/assets/bench-node-bun-light.svg" width="100%">
</picture>

Setup: 12th Gen Intel Core i5-12600KF, Linux x86-64, Tachyon `6cde9ed7` + JSON fast paths (`tachyonc --release`, NJVM backend, linkerless `Tachyon Image v1`, GC on), Node 26.14.0 and Bun 1.5.0. Each engine runs a fresh process, median of 3 runs, compilation excluded. All three engines produce byte-identical output on every program. Times in milliseconds:

| Program | Tachyon native | Node 26.14 | Bun 1.5.0 | Tachyon ÷ Node | Tachyon ÷ Bun |
| --- | ---: | ---: | ---: | ---: | ---: |
| fib | 185.5 | 297.0 | 199.5 | **0.62** | **0.93** |
| intloop | 135.8 | 503.8 | 580.3 | **0.27** | **0.23** |
| floatloop | 237.4 | 428.1 | 252.5 | **0.55** | **0.94** |
| sieve | 474.1 | 583.9 | 303.8 | **0.81** | 1.56 |
| matmul | 265.1 | 359.8 | 406.2 | **0.74** | **0.65** |
| nbody | 271.4 | 252.8 | 214.1 | 1.07 | 1.27 |
| quicksort | 233.7 | 226.6 | 163.5 | 1.03 | 1.43 |
| arrayops | 453.5 | 604.1 | 726.7 | **0.75** | **0.62** |
| closures | 73.3 | 285.4 | 132.3 | **0.26** | **0.55** |
| shape-objfield | 2.4 | 45.1 | 5.0 | **0.05** | **0.48** |
| strconcat | 293.5 | 314.1 | 533.1 | **0.93** | **0.55** |
| alloc | 290.8 | 318.6 | 448.8 | **0.91** | **0.65** |
| mapfilter | 161.8 | 223.1 | 159.3 | **0.73** | 1.02 |
| generators | 18.5 | 65.6 | 28.1 | **0.28** | **0.66** |
| async_await | 75.9 | 78.4 | 31.5 | **0.97** | 2.41 |
| json_parse | 164.1 | 188.5 | 54.7 | **0.87** | 3.00 |
| json_stringify | 142.6 | 179.9 | 110.5 | **0.79** | 1.29 |
| branch_logic | 514.4 | 456.2 | 546.4 | 1.13 | **0.94** |
| **Geometric mean** | | | | **0.59** | **0.89** |

Bold is Tachyon-faster. Tachyon is faster than Node 26.14 on **15 of 18** programs (**0.59×** geometric mean, 1.69× faster) and faster than Bun 1.5.0 on **11 of 18** programs (**0.89×** geometric mean, 1.12× faster). Both JIT runtimes warm up before they reach these numbers and ship binaries over 40× larger:

| Runtime | On-disk size | Startup to first result |
| --- | ---: | --- |
| Tachyon native program | 3.7 MB stripped (linkerless `tachyon-stub` + native code, includes interpreter) | immediate, no warm-up phase |
| Tachyon interpreter `tachyon` | 5.5 MB | no JIT, no warm-up phase |
| Node 26.14 | 153 MB | JIT warm-up during the run |
| Bun 1.5.0 | 159 MB | JIT warm-up during the run |

### What makes native AOT fast

- **Function and loop versioning.** `tachyonc` specializes numeric functions with unboxed, GC-free fast entries and versions typed loops with hoisted bounds checks (`min(bound, len)`) and safe deopt restarts into the generic path when dynamic types diverge.
- **Whole-program Scan → Link analysis.** A fixed-point interprocedural pass propagates closure identities, container element types, and object field types, enabling closure devirtualization (`IsClosureOf` guards + unboxed calls/inlining), inline-cache shape guards on property access, and stack-buffered string building (`StackStringBuilder`).
- **Native stackless coroutines (`async`, `function*`, `async function*`).** Coroutines lower via ANF into NJVM state machines with direct `slots_ptr` frame memory access and cross-suspend liveness pruning (only variables live across a `yield`/`await` spill to the heap frame). Protector-guarded generator devirtualization scalar-replaces non-escaping `{ value, done }` results (cutting `generators` from 180.7 ms to **19.5 ms**, 3.8× faster than Node and 1.5× faster than Bun); fast `await` uses direct `Job::AwaitResume` microtasks, pristine `Promise.resolve` bypassing, and recycled slot buffers (cutting `async_await` from 365.7 ms to **81.8 ms**).
- **Linkerless native packaging (`Tachyon Image v1`).** NJVM emits PIC machine code appended to a prebuilt `tachyon-stub` executable with load-time W^X veneer resolution—no `clang` or `ld` invocation is needed for standard builds, while `--linker` remains available for linking external C static libraries.

The release profile follows the smallest-binary cookbook: `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`, `panic = "abort"`, dependencies at `-Oz` and the engine crates at `-O3`. `[profile.size]` (opt-level `-Oz` for `std` too, built with nightly `-Z build-std=std,panic_abort`) is available when an even smaller artifact matters.

Read the table alongside the footprint: a 3.7 MB standalone Tachyon native binary beats both Node 26.14 (153 MB) and Bun 1.5.0 (159 MB) on geometric mean while keeping immediate startup and full `eval`/`new Function` support via the embedded interpreter. The interpreter's times on the same scripts: fib 3,792 ms, intloop 2,304 ms, floatloop 7,146 ms, sieve 1,884 ms, matmul 12,149 ms, nbody 8,142 ms, quicksort 1,054 ms, arrayops 3,126 ms, closures 3,935 ms, shape-objfield 3.9 ms, strconcat 1,593 ms, alloc 5,324 ms, mapfilter 1,937 ms, generators 160.3 ms, async_await 159.3 ms.

### Interpreter and conformance

- The `tachyon` interpreter needs no C compiler and no native build. On Test262 it passes **81,441 of 83,562** variants (**97.462%**) from the frozen receipt in [docs/test262.md](docs/test262.md). That archive records an earlier run; [docs/test262.md](docs/test262.md) explains the pinned inputs and how to reproduce a run.
- AOT through `tachyonc` is measured separately: on a 1,068-file sample of the pinned suite (every 50th file, features filtered by `compat/test262-tachyon.conf`), 600 of 687 runnable files pass after the latest lowering fixes, with zero C compile failures. The remaining failures are runtime and hybrid-fallback items. Run the full suite through the conformance runner for authoritative totals.

[Benchmark guide](docs/benchmarks.md) · [Benchmark reproduction](benches/tachyon/run_bench.mjs) · [Test262 receipts](docs/test262.md)

---

## Quick Start

On Linux x86-64, install Git, rustup and a C11 toolchain. The workspace pins Rust 1.100.0.

~~~sh
git clone https://github.com/0xfe-project/tachyon
cd tachyon
rustup toolchain install 1.100.0 --profile minimal
cargo build --locked --release -p tachyon-cli -p tachyon-aot -p tachyon-abi
~~~

### Run JavaScript with the interpreter

~~~sh
target/release/tachyon --print-result -e '[6, 7].reduce((a, b) => a * b)'
# 42

target/release/tachyon -e 'print("hello")'
target/release/tachyon --module examples/module-42.mjs
~~~

The interpreter needs no C compiler at run time. Use `--gc-stats` and `--memory-report` to inspect a run, and `--disassemble` to read register code. See [Command line](apps/web/docs/cli.md).

### Compile JavaScript or TypeScript to a native executable

`hello.js` (or `hello.ts` — annotations are erased):

~~~js
function fib(n) {
  return n < 2 ? n : fib(n - 1) + fib(n - 2);
}

console.log("fib(30) =", fib(30));
~~~

~~~sh
target/release/tachyonc hello.js --release -o hello
./hello
# fib(30) = 832040

target/release/tachyonc hello.js --release --explain -o hello            # print AOT slow-path diagnostics
target/release/tachyonc hello.js --release --emit-obj /tmp/hello.o -o hello # keep the emitted object file
target/release/tachyonc hello.js --release --emit-js /tmp/hello.js -o hello # inspect the source after TypeScript erasure
target/release/tachyonc hello.js --release --linker -o hello             # use system linker when linking external C libraries
~~~

`tachyonc` prints a report such as `compiled=1, fallback=0, hybrid=false`: the functions lowered directly to native machine code, the functions that fall back to the interpreter at run time, and whether the program uses both paths. See [Compile a native program](docs/compiler.md).

---

## Embed anywhere

Tachyon runs as a standalone executable and inside an application through the same engine.

**Rust.** The `tachyon` crate exposes `Runtime`, `Context` and `Value`. Host helpers are explicit: a script reaches only the services the host installs.

~~~rust
use tachyon::engine::api::core::{Runtime, Value};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let runtime = Runtime::new();
    let context = runtime.new_context()?;
    assert_eq!(context.eval("6 * 7")?, Value::Int(42));
    Ok(())
}
~~~

Host runtimes can also register built-in ES modules (`Runtime::register_builtin_module`), install a custom `ModuleLoader`, hold `!Send` RAII external GC roots (`Runtime::persistent` / `PersistentHandle`), and execute linkerless `Tachyon Image v1` binaries inside a pre-initialized host runtime via `tachyon_abi::run_image_with_runtime` and `load_and_run_image_with_runtime` (with full `ParseGoal::Module` static `import` and dynamic `await import(...)` AOT lowering).

`cargo run --locked --example embed` runs function calls, exceptions and console output. See [Embed Tachyon](docs/embedding.md) and the [Rust API](docs/api.md).

**C.** Include [tachyon.h](tachyon-ffi/include/tachyon.h) and link `libtachyon_ffi.a`. Handles are explicit, so the host controls object lifetime:

~~~sh
cargo build --release --locked -p tachyon-ffi
cc -std=c11 -o /tmp/embed tachyon-ffi/csrc/smoke.c target/release/libtachyon_ffi.a -lpthread -ldl -lm
/tmp/embed
~~~

The generated compiler interface in `tachyon-abi` is internal and is not a replacement for `tachyon-ffi`.

**WebAssembly.** The browser build keeps an isolated session across calls. [Build the site](apps/web/docs/webassembly.md) describes the `wasm32-unknown-unknown` build; the [website](https://tachyon.0xfe.tech/) computes a Mandelbrot set with it.

---

## Documentation

| Guide | What it covers |
| --- | --- |
| **[Build from source](docs/install.md)** | Prerequisites, the three release targets and optional libraries |
| **[Command line](apps/web/docs/cli.md)** | Running scripts and modules, diagnostics, heap limits |
| **[Native compiler](docs/compiler.md)** | `tachyonc`, linkerless NJVM `Tachyon Image v1`, the compiler report, hybrid fallback |
| **[Unsafe & C-ABI](docs/unsafe.md)** | `//@tachyon struct`, `"tachyon:unsafe"`, raw pointers, fixed arrays, zero-`libffi` C calls |
| **[GPU Compute](docs/gpu.md)** | `//@tachyon kernel`, `//@tachyon shared`, `"tachyon:gpu"`, SPIR-V 1.5 & Metal MSL 3.x |
| **[Embed Tachyon](docs/embedding.md)** | Rust host, C host, host services and callbacks |
| **[Rust API](docs/api.md)** | `Runtime`, `Context`, `Value`, calls and exceptions |
| **[Values and calls](apps/web/docs/values.md)** | Values that cross between Rust and JavaScript |
| **[Architecture](docs/architecture.md)** | Interpreter, native compilation, host boundaries |
| **[Heap](docs/heap.md)** | Values, shapes, arenas, the collector and its root rule |
| **[WebAssembly](apps/web/docs/webassembly.md)** | Building and testing the browser build |
| **[Benchmarks](docs/benchmarks.md)** | Reproducing the native benchmark run |
| **[Test262 receipts](docs/test262.md)** | The pinned suite and archived results |
| **[Deviations](docs/deviations.md)** | Known differences and limits |

## Find the implementation

| Area | Entry point |
| --- | --- |
| Script and module execution | [apps/cli](apps/cli/) |
| Source analysis and native generation | [tachyon-frontend](tachyon-frontend/), [tachyon-aot](tachyon-aot/) |
| Managed values, objects and collection | [tachyon-core](core/) |
| Host services and callbacks | [src/engine/api](src/engine/api/), [tachyon-ffi](tachyon-ffi/) |
| Browser interpreter and interactive demo | [apps/web](apps/web/) |

## Verify a change

~~~sh
cargo test --locked --workspace --no-fail-fast
./scripts/web/test-doc-examples.sh
python3 scripts/checks/check-docs-current.py
~~~

The workspace includes differential fixtures and parser-depth tests. Known failures on this branch include diagnostic differences and stack exhaustion on deeply nested input. Do not rely on catching every stack overflow. The [Test262 archive](docs/test262.md) records earlier runs, not current compatibility. Use the [benchmark guide](docs/benchmarks.md) to compare native output with Node and Bun.

## License

Tachyon is distributed under the [MIT license](LICENSE). See [NOTICE](NOTICE) and [third-party licenses](LICENSES/) for original authors and attribution.
