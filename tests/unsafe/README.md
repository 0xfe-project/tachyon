# Tachyon `"tachyon:unsafe"` & `//@tachyon-struct` C-ABI Test Suite

This directory contains C11 ground-truth fixtures and TypeScript/JavaScript conformance cases verifying:
- Exact LP64 C-ABI struct layouts (`repr(C)`, `repr(packed)`, `repr(align(N))`, field `align(N)`),
- Nested structs (`struct in struct`) and multi-dimensional fixed arrays (`T[N]`, `T[N][M]`, `Struct[N][M]`),
- `class //@tachyon-struct` instantiation (`new`) and full `Object.*` / JS interop,
- `StructArray<T>` indexing, iteration, and bounds checking,
- `unsafe.ref(&T)`, `unsafe.addrOf(obj, field?)`, and `TypedArray` pointer unwrapping,
- Dynamic `unsafe.call` / `unsafe.bind` (register spills >6 ints / >8 floats, mixed args, variadic),
- Function pointer fields in structs (vtable dispatch),
- By-value struct passing and returning (8B integer, 16B SSE, 16B mixed, >16B `sret`),
- Interpreter vs AOT native parity under normal and `--features gc-stress` runs.

## Files
- `c_abi_fixtures.h` / `c_abi_fixtures.c`: C11 fixture library compiled with `-std=c11 -O2 -Wall -Wextra -Werror`.
- `cases/*.ts`: Self-checking TypeScript test programs.
- Harness: `tachyon-aot/tests/unsafe_abi.rs`.
