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

Tachyon is a JavaScript engine in Rust. It has two ways to run a program, and both share one heap, one object model and one garbage collector: the `tachyon` interpreter evaluates JavaScript directly, and the `tachyonc` native compiler lowers supported functions directly to native object code via NJVM and links them into a native binary. A Rust host, a C host and a WebAssembly build can embed the same engine. TypeScript files are accepted too: their type annotations are erased before compilation.

---

## Why Tachyon?

- **The AOT compiler compiles JavaScript — not a TypeScript subset.** There is no static type checker in the pipeline, no language restriction and no `tsconfig.json`. Any JavaScript program is a native compile target: dynamic objects, closures, prototypes, exceptions and the standard built-in objects all compile. When a function is outside what the backend can lower, that function falls back to the interpreter at run time through the same dispatch path, the program keeps running, and the compiler report counts each compiled and fallback function. A TypeScript-only AOT tool has to define a language subset before it can compile; Tachyon starts from JavaScript.
- **Faster than Tachyon is bigger. Smaller than Tachyon is not faster.** On the 13-program suite a natively compiled Tachyon program is a **2.0 MB** executable (4.4 MB when the program has a function the AOT backend falls back to the interpreter for). Node 26.14 is a 153 MB runtime and Bun 1.4.5 is a 107 MB runtime; both are faster than Tachyon on some programs. The `tachyon` interpreter is 4.1 MB and is slower than the compiled Tachyon program on every benchmark. [Benchmarks ↓](#benchmarks)
- **One engine, four hosts.** The interpreter is a standalone executable with no C compiler at run time; the native compiler emits native object code directly (no C compiler required) and links one static library; the Rust API and the C API (`tachyon-ffi`) embed the interpreter in a Rust or C application; and a WebAssembly build runs the same interpreter in a browser (the home page computes a Mandelbrot set with it).
- **Native and interpreted code are one program.** Objects, functions, exceptions and roots are shared. A native function calls an interpreted one, an interpreted function calls a native one, and pointers never leave the shared heap. Native code keeps values visible to the collector at allocation and call sites, so collection runs during native execution.
- **Small, predictable footprint.** Values are eight bytes, objects use hidden shapes with inline-cache guards on native property reads, and the collector is non-moving mark-and-sweep over typed arenas with a heap cap in MiB.

---

## Benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-node-bun-dark.svg">
  <img alt="Tachyon vs Node 26.14 vs Bun 1.4.5 on 13 programs" src="docs/assets/bench-node-bun-light.svg" width="100%">
</picture>

Setup: Intel Core i5-12600KF, Linux x86-64, Tachyon `2889b4fb` (`tachyonc --release`, Clang, `-O3`, `-ffp-contract=off`, GC on), Node 26.14.0 and Bun 1.4.5. Each engine runs a fresh process, one warm-up run then the median of 3, compilation excluded. All three engines produce byte-identical output on every program. Times in milliseconds:

| Program | Tachyon native | Node 26.14 | Bun 1.4.5 | Tachyon ÷ Node | Tachyon ÷ Bun |
| --- | ---: | ---: | ---: | ---: | ---: |
| fib | 138.8 | 305.5 | 198.5 | **0.45** | **0.70** |
| intloop | 268.6 | 501.0 | 1,000.1 | **0.54** | **0.27** |
| floatloop | 269.8 | 432.0 | 265.8 | **0.62** | 1.02 |
| sieve | 441.7 | 616.5 | 418.7 | **0.72** | 1.05 |
| matmul | 761.5 | 391.8 | 430.8 | 1.94 | 1.77 |
| nbody | 1,084.8 | 253.4 | 217.2 | 4.28 | 5.00 |
| quicksort | 301.5 | 230.2 | 179.1 | 1.31 | 1.68 |
| arrayops | 463.0 | 575.3 | 722.6 | **0.80** | **0.64** |
| closures | 649.1 | 303.5 | 138.4 | 2.14 | 4.69 |
| shape-objfield | 2.6 | 52.1 | 6.1 | **0.05** | **0.43** |
| strconcat | 1,191.4 | 336.6 | 472.6 | 3.54 | 2.52 |
| alloc | 1,328.6 | 330.2 | 472.9 | 4.02 | 2.81 |
| mapfilter | 471.5 | 228.8 | 185.6 | 2.06 | 2.54 |
| **Geometric mean** | | | | **1.09** | **1.39** |

Bold is Tachyon-faster. Tachyon is faster than Node on 6 of 13 programs and faster than Bun on 4 of 13. By geometric mean Tachyon's time is 1.09× Node's and 1.39× Bun's. Both JIT runtimes warm up before they reach these numbers and ship an engine two orders of magnitude larger:

| Runtime | On-disk size | Startup to first result |
| --- | ---: | --- |
| Tachyon native program | 2.0 MB stripped (4.4 MB with a fallback function) | immediate, no warm-up phase |
| Tachyon interpreter `tachyon` | 4.1 MB | no JIT, no warm-up phase |
| Bun 1.4.5 | 107 MB | JIT warm-up during the run |
| Node 26.14 | 153 MB | JIT warm-up during the run |

The release profile follows the smallest-binary cookbook: `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`, `panic = "abort"`, dependencies at `-Oz` and the engine crates at `-O3`; `tachyonc` links with `--gc-sections` and strips the executable. `[profile.size]` (opt-level `-Oz` for `std` too, built with nightly `-Z build-std=std,panic_abort`) is available when an even smaller artifact matters.

Read the table as a size claim: the runtimes faster than Tachyon on this suite are bigger than Tachyon (Node 153 MB, Bun 107 MB, against a 2 MB native program), and the smaller Tachyon engine (the 4.1 MB `tachyon` interpreter) is slower than the 2 MB native program on all 13. The interpreter's times on the same scripts: fib 3,792 ms, intloop 2,304 ms, floatloop 7,146 ms, sieve 1,884 ms, matmul 12,149 ms, nbody 8,142 ms, quicksort 1,054 ms, arrayops 3,126 ms, closures 3,935 ms, shape-objfield 3.9 ms, strconcat 1,593 ms, alloc 5,324 ms, mapfilter 1,937 ms.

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

target/release/tachyonc hello.js --release --emit-obj /tmp/hello.o -o hello # keep the emitted object file
target/release/tachyonc hello.js --release --emit-js /tmp/hello.js -o hello # inspect the source after TypeScript erasure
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
| **[Native compiler](docs/compiler.md)** | `tachyonc`, direct NJVM native object emission, the compiler report, hybrid fallback |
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
