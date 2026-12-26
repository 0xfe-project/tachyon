# Compile a native program

## Direct native codegen (NJVM)

Build tachyon-aot and tachyon-abi in release mode first. The compiler lowers supported functions directly to relocatable native object code (`.o` / `.obj`) via `NjvmBackend` (NJVM-IR v2 + `aot-core`) without invoking a C compiler, then links the object file against the static ABI library. Pass `--release` to link against the release static library and enable full `-O3` optimization and symbol stripping.

~~~sh
target/release/tachyonc benches/tachyon/fib.ts --release --emit-js /tmp/fib.js --emit-obj /tmp/fib.o -o /tmp/fib
/tmp/fib
~~~

Inspect the emitted JavaScript to see the input after TypeScript type erasure. Type annotations are not runtime type checks. Inspect the emitted object file (`llvm-objdump -d /tmp/fib.o`) to see generated machine code, inline-cache guards, SIMD loops, and calls to the internal ABI.

## Read the compiler report

The compiled and fallback counts describe functions, not call frequency. Hybrid output retains interpreter execution for unsupported functions. A parse or lowering error can still stop compilation.

For collection testing, compile with --gc-stress=1. This changes execution cost. Do not compare that build to normal release timings.
