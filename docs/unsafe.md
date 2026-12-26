# `//@tachyon-struct` and `"tachyon:unsafe"` Specification

This document is the normative specification for Tachyon's C-ABI struct layout annotations (`//@tachyon-struct`, `//@tachyon-field`) and low-level memory / FFI built-in module (`"tachyon:unsafe"`).

It is written as a single source of truth for:
- TypeScript / JavaScript developers using Tachyon's low-level interop and zero-copy data layouts;
- Compiler and runtime maintainers implementing or auditing `tachyon-frontend`, `tachyon-core`, `tachyon-abi`, and `tachyon-aot`;
- Automated agents and conformance test suites verifying interpreter/AOT parity.

---

## 1. Design Goals & Core Invariants

1. **Interpreter / AOT Parity**: Every valid program using `//@tachyon-struct` and `"tachyon:unsafe"` MUST produce identical observable behavior in both the bytecode interpreter and the AOT native backend.
2. **Exact C ABI Layout**: Struct layouts match the target platform's C ABI (LP64 on 64-bit Unix: `sizeof`, `_Alignof`, and `offsetof` are bit-for-bit identical to Clang/GCC).
3. **Non-Moving Precise GC Safety**:
   - `//@tachyon-struct` fields MUST be pure Plain-Old-Data (POD) non-managed types. Managed JavaScript values (`JsVal`, `string`, ordinary objects, non-struct classes, closures) are forbidden inside struct memory so the precise GC never has to scan raw-pointer-casted bytes.
   - Tachyon's heap uses a non-moving mark-sweep collector. GC-managed struct instances (`new MyStruct()`), struct arrays (`allocArray<T>(n)`), and single-value references (`unsafe.ref(...)`) have stable memory addresses for as long as they remain reachable.
4. **Opt-in Isolation**: Ordinary TypeScript `interface` and `class` declarations remain standard JavaScript objects governed by Tachyon's uniform object model and Shape/Hidden-Class system. Only declarations explicitly annotated with `//@tachyon-struct` receive fixed C-ABI layouts.
5. **Standard TypeScript Compatibility**: All directives live in leading line comments (`//@tachyon-struct`, `//@tachyon-field`), and all `"tachyon:unsafe"` APIs have standard TypeScript type definitions compatible with `tsc`.
6. **Zero External FFI Dependencies**: Dynamic C function-pointer invocation is implemented natively inside `tachyon-core` without `libffi` and without introducing a `libc` dependency into `small-embed` / `embed` builds.

---

## 2. Directive Syntax & Type Grammar

### 2.1 `//@tachyon-struct`

Attached as a leading line comment directly above a top-level TypeScript `class` or `interface` declaration (whitespace between `//` and `@` is accepted: `//@tachyon-struct` or `// @tachyon-struct`):

```ebnf
struct_directive := "//" ws? "@tachyon-struct" (ws repr_clause)?
repr_clause      := "repr(" repr_item ("," ws? repr_item)* ")"
repr_item        := "C"
                  | "packed"
                  | "align(" power_of_two ")"
```

- **Default representation**: Omitting `repr(...)` is equivalent to `repr(C)`.
- **`class` vs `interface`**:
  - `interface`: Pure compile-time layout descriptor. Emits no runtime constructor. Used with `sizeof<T>()`, `alignof<T>()`, `offsetof<T>()`, `layout<T>()`, `alloc<T>()`, `allocArray<T>(n)`, `cast<T>(ptr)`, `castArray<T>(ptr, n)`, and `readField<T>` / `writeField<T>`.
  - `class`: Defines both a compile-time layout descriptor AND a runtime constructor (`new MyStruct()`). Automatically registers its layout in the runtime struct registry under its class name and exposes static layout metadata. Methods defined on the class live on `MyStruct.prototype`; only declared fields participate in the C-ABI byte layout.

### 2.2 `//@tachyon-field`

Attached as a leading line comment directly above a property signature (`interface`) or property declaration (`class`):

```ebnf
field_directive  := "//" ws? "@tachyon-field" ws field_type (ws? ","? ws align_clause)?
align_clause     := "align(" power_of_two ")"

field_type       := base_type array_dim*
array_dim        := "[" positive_integer "]"

base_type        := scalar_type
                  | ptr_type
                  | fn_ptr_type
                  | ident                          (* previously declared //@tachyon-struct name *)

scalar_type      := "i8" | "u8" | "i16" | "u16" | "i32" | "u32"
                  | "i64" | "u64" | "f32" | "f64" | "bool"

ptr_type         := "ptr" | "uintptr" | "Pointer"
                  | "*" ("const" ws)? type_ref
                  | "&" ("const" ws)? type_ref
                  | "Ptr<" type_ref ">"

fn_ptr_type      := "fnptr"
                  | "fn(" sig_param_list? ")" ws? "->" ws? sig_ret_type
                  | sig_ret_type "(" sig_param_list? ")"
```

Examples:

```ts
import * as unsafe from "tachyon:unsafe";

//@tachyon-struct
interface Vec3 {
  //@tachyon-field f64
  x: number;
  //@tachyon-field f64
  y: number;
  //@tachyon-field f64
  z: number;
}

//@tachyon-struct repr(C, align(64))
class RigidBody {
  pos: Vec3;                                   // inferred: nested struct Vec3
  //@tachyon-field f64[3][3]
  inertia: number[][];                         // 3x3 row-major f64 matrix (72 bytes)
  //@tachyon-field i32[4] align(16)
  tags: number[];                              // 4-element i32 array aligned to 16 bytes
  //@tachyon-field i32
  id: number = 0;
  next: unsafe.Ptr<RigidBody> = unsafe.NULL;   // inferred: ptr (8 bytes)
  //@tachyon-field fn(*RigidBody, f64) -> void
  step: (self: RigidBody, dt: number) => void; // 8-byte typed C function pointer
}
```

### 2.3 Default Type Inference (When `//@tachyon-field` Is Omitted)

If a field inside a `//@tachyon-struct` has no `//@tachyon-field` comment, the frontend infers its C-ABI type from its TypeScript type annotation:

| TypeScript Annotation | Inferred C-ABI Type | Size / Align (LP64) |
| --- | --- | --- |
| `number` | `f64` | 8 / 8 |
| `boolean` | `bool` | 1 / 1 |
| `bigint` | `i64` | 8 / 8 |
| `unsafe.Ptr<T>` / `Ptr<T>` | `ptr` | 8 / 8 |
| `unsafe.FnPtr<F>` / `FnPtr<F>` | `fnptr` | 8 / 8 |
| Scalar alias (`i8`, `u32`, `f32`, `ptr`, ...) | matching scalar/ptr | per table in §3.1 |
| Declared `//@tachyon-struct` name `S` | `Struct(S)` (inline value) | `sizeof(S)` / `alignof(S)` |
| Function type `(a: T1, ...) => R` | `fn(infer(T1), ...) -> infer(R)` | 8 / 8 |
| `string`, `object`, `any`, `unknown`, union, ordinary `class`, unannotated `T[]` | **Compile-time error** | disallowed |

Notes:
- Dynamic arrays (`number[]`) without `//@tachyon-field T[N]` are rejected because their length is not a compile-time constant.
- Self-referential value embedding (`struct A { a: A }` or mutual cycle `A -> B -> A`) is a compile-time error; pointer indirection (`next: unsafe.Ptr<A>`) is valid.

---

## 3. C ABI Memory Layout Rules

### 3.1 Primitive Types (LP64 / 64-bit Targets)

| Type | Size (bytes) | Natural Alignment (bytes) | JS Read Conversion | JS Write Conversion |
| --- | --- | --- | --- | --- |
| `i8` | 1 | 1 | `int32` (`-128..127`) | `ToInt32(v) as i8` |
| `u8` | 1 | 1 | `int32` (`0..255`) | `ToUint32(v) as u8` |
| `i16` | 2 | 2 | `int32` (`-32768..32767`) | `ToInt32(v) as i16` |
| `u16` | 2 | 2 | `int32` (`0..65535`) | `ToUint32(v) as u16` |
| `i32` | 4 | 4 | `int32` | `ToInt32(v)` |
| `u32` | 4 | 4 | `number` (`0..4294967295`) | `ToUint32(v)` |
| `i64` | 8 | 8 | `number` (or `bigint` via `readBigI64`) | `ToNumber(v) as i64` (accepts `bigint`) |
| `u64` | 8 | 8 | `number` (or `bigint` via `readBigU64`) | `ToNumber(v) as u64` (accepts `bigint`) |
| `f32` | 4 | 4 | `number` (promoted to `f64`) | `ToNumber(v) as f32` (IEEE-754 round-to-nearest-even) |
| `f64` | 8 | 8 | `number` (exact IEEE-754) | `ToNumber(v)` |
| `bool` | 1 | 1 | `boolean` (`byte != 0`) | `ToBoolean(v) ? 1 : 0` |
| `ptr` | 8 | 8 | `number` (53-bit exact unsigned integer `uintptr`) | pointer coercion (see §6.3) |
| `fnptr` / `fn(...)` | 8 | 8 | `fnptr`: `number`; typed `fn(...)`: callable wrapper | raw `number` / `null` (`0`) / `FnPtr` |

Pointer representation: On 64-bit Linux/macOS user space, virtual addresses occupy at most 48–52 bits and fit losslessly inside IEEE-754 `f64` exact integer range `0 ..= 2^53 - 1`.

### 3.2 Composite Layout Equations

Given `align_up(x, a) = (x + a - 1) & ~(a - 1)` for power-of-two `a`:

1. **Fixed array `T[N]`** (`N >= 1`):
   - `align(T[N]) = align(T)`
   - `size(T[N]) = size(T) * N`
   - Multi-dimensional `T[N][M]` parses right-associatively as `FixedArray(FixedArray(T, M), N)`, giving row-major C layout:
     `offset(a[i][j]) = base + (i * M + j) * size(T)`.
2. **Nested struct `S`**:
   - `align(S)` and `size(S)` are the already-computed layout of `S` (including `S`'s own tail padding).
3. **Struct body**:
   - Initialize `offset = 0`, `max_align = 1`.
   - For each field `f` in declaration order:
     - `eff_align = 1` if `repr(packed)`, else `max(natural_align(f.ty), f.explicit_align.unwrap_or(1))`.
     - `f.offset = align_up(offset, eff_align)`.
     - `max_align = max(max_align, eff_align)`.
     - `offset = f.offset + size(f.ty)`.
   - Final struct alignment:
     - `struct_align = max(1, explicit_struct_align)` if `repr(packed)`,
     - `struct_align = max(max_align, explicit_struct_align.unwrap_or(1))` otherwise.
   - Final struct size:
     - `struct_size = align_up(offset, struct_align)` (with tail padding).
   - Empty structs (0 fields): `size = 0`, `align = explicit_struct_align.unwrap_or(1)` (note: matches GCC/Clang empty C struct extension; for strict C11 portability, structs passed across C boundaries SHOULD have at least one field).

---

## 4. Runtime Object Model & JavaScript / `Object.*` Interoperability

Tachyon introduces three exotic object kinds in `tachyon-core`:
- `ObjectKind::Struct` — fixed-layout struct instance (GC-managed or unowned view)
- `ObjectKind::StructArray` — contiguous C-ABI array of structs, scalars, or sub-arrays
- `ObjectKind::Ref` — single-slot GC-managed C-ABI value box (`&T`)

### 4.1 Instantiation (`new`) and Ownership

- **Managed struct (`class`)**: `const b = new RigidBody()` allocates a zero-initialized, `align`-aligned C-ABI backing buffer owned by the GC-managed `ObjectKind::Struct` object, then runs field initializers and any `constructor(...)` body. When `b` becomes unreachable, the GC finalizes and frees the backing buffer.
- **Unowned view (`cast<T>(ptr)`)**: `const v = unsafe.cast<RigidBody>(ptr)` creates an `ObjectKind::Struct` pointing directly at `ptr` with `owned = false`. The GC never frees `ptr`; lifetime is managed by the caller (`unsafe.free` or external C code).
- **Nested field view**: Reading a nested struct field (`b.pos`) or fixed-array field (`b.inertia`, `b.tags`) returns a zero-copy view pointing at `base + field.offset` with `owned = false` while keeping a GC reference to the owning root object so the parent buffer cannot be collected while the view is alive.
- **AOT scalar folding**: When the AOT compiler statically knows the struct layout of `b`, chains such as `b.pos.x`, `b.inertia[i][j]`, `arr[i].id` lower directly to raw pointer offset loads/stores without allocating intermediate view objects.

### 4.2 `ObjectKind::Struct` — Complete `Object.*` & JS Semantics

A `Struct` instance behaves as a **sealed, non-extensible, fixed-prototype exotic object** whose own data properties correspond 1-to-1 to the struct's declared fields in declaration order.

| Operation | Behavior |
| --- | --- |
| `s.field` (`[[Get]]`) | Reads from `base + field.offset` using the field's C-ABI type conversion (§3.1). For nested struct / fixed array fields, returns a zero-copy view. For typed `fn(...)` fields, returns a callable function bound to the stored function pointer and signature. Unknown properties delegate to the prototype chain (e.g. class methods, `Object.prototype`). |
| `s.field = v` (`[[Set]]`) | Converts `v` per §3.1 and writes to `base + field.offset`. If the struct is frozen, returns `false` (throws `TypeError` in strict mode). Writing to a nested struct field copies `sizeof(Sub)` bytes if `v` is a matching `Struct`, or assigns matching own properties if `v` is a plain object (throwing `TypeError` on unknown keys or type mismatch). |
| `s.unknown = v` | Non-extensible: returns `false` in sloppy mode, throws `TypeError` in strict mode. Never adds dynamic slots. |
| `delete s.field` | Non-configurable: returns `false` in sloppy mode, throws `TypeError` in strict mode. |
| `delete s.unknown` | Returns `true` (standard ECMAScript behavior for absent properties). |
| `"field" in s` / `Object.hasOwn(s, "field")` | `true` for declared fields; `false` otherwise (with `in` also checking prototype). |
| `Object.keys(s)` / `Object.getOwnPropertyNames(s)` | Array of declared field names in declaration order. |
| `Object.values(s)` / `Object.entries(s)` | Current field values / `[name, value]` pairs in declaration order. |
| `for (const k in s)` | Enumerates declared fields in declaration order (then enumerable prototype properties). |
| `{ ...s }` / `Object.assign({}, s)` | Shallow-copies all declared fields into a plain JS object. |
| `Object.assign(s, src)` | Writes each enumerable own property of `src` into `s`. If `src` contains a key not declared on `s`, throws `TypeError` (non-extensible invariant). |
| `JSON.stringify(s)` | Serializes all declared fields in declaration order as a JSON object. |
| `Object.getOwnPropertyDescriptor(s, "field")` | `{ value: <current>, writable: !frozen, enumerable: true, configurable: false }`. Returns `undefined` for unknown keys. |
| `Object.defineProperty(s, k, desc)` | For a declared field: allows updating `value` (if not frozen) and transitioning `writable: false` (via `freeze`); rejects `get`/`set` accessors, `configurable: true`, or `enumerable: false` with `TypeError`. For unknown keys: throws `TypeError`. |
| `Object.isExtensible(s)` | Always `false`. |
| `Object.isSealed(s)` | Always `true`. |
| `Object.freeze(s)` / `Object.isFrozen(s)` | Sets the struct instance's read-only flag; subsequent writes throw `TypeError` (strict) / return `false` (sloppy). `isFrozen` reflects this flag. |
| `Object.setPrototypeOf(s, p)` | Immutable prototype: throws `TypeError` unless `p === Object.getPrototypeOf(s)`. |
| `typeof s` / `s instanceof MyClass` | `"object"` / `true` (for `class` structs; `interface` views have `Object.prototype`). |

### 4.3 `ObjectKind::StructArray` — Contiguous Arrays & Multi-Dimensional Indexing

Created by:
- `unsafe.allocArray<T>(length)` (GC-owned contiguous buffer of `length * sizeof(T)` bytes, aligned to `alignof(T)`, zero-initialized);
- `unsafe.castArray<T>(ptr, length)` (unowned view over `ptr`);
- Reading a fixed-array field (`s.tags`, `s.inertia`, `s.inertia[i]`) on a `Struct`.

Semantics:
- `arr.length`: read-only non-configurable integer element count.
- `arr.byteLength`: read-only integer `length * elemSize`.
- `arr.ptr`: read-only 53-bit `uintptr` address of element 0.
- `arr[i]` (`0 <= i < length`, canonical integer index):
  - If element type is a scalar or `ptr`: reads/writes directly at `base + i * elemSize`.
  - If element type is a `Struct` or nested `FixedArray`: returns a zero-copy `Struct` / `StructArray` view at `base + i * elemSize` (holding a GC root reference to the owning buffer).
  - Out-of-bounds read (`i < 0 || i >= length`): returns `undefined`.
  - Out-of-bounds write (`i < 0 || i >= length`): throws `RangeError` (preventing silent memory-bug masking while keeping OOB reads returning `undefined`).
- Iteration: implements `[Symbol.iterator]`, supporting `for (const item of arr)`, `[...arr]`, and `Array.from(arr)`.
- `arr.at(index)`: supports negative indices (like `Array.prototype.at`).
- Non-extensible and fixed-prototype (same invariants as `Struct`).

### 4.4 `ObjectKind::Ref` — Single-Value Managed Box (`&T`)

Created by `unsafe.ref(type, init?)`:
- Allocates a single GC-managed, naturally aligned slot for scalar/ptr/struct type `type`.
- `r.value`: reads/writes the stored value using the type's C-ABI conversion.
- `r.ptr`: read-only 53-bit `uintptr` address of the slot.
- `r.type`: read-only string name of the slot type (e.g. `"u32"`, `"f64"`).
- Passing `r` to a `ptr` / `&T` / `*T` / `Ptr<T>` parameter in `unsafe.call` automatically passes `r.ptr`, while keeping `r` rooted across the call.

---

## 5. The `"tachyon:unsafe"` Built-in Module API

Importable via standard ES module syntax:

```ts
import * as unsafe from "tachyon:unsafe";
import { alloc, free, allocArray, cast, ref, addrOf, sig, call, bind, sizeof, alignof, offsetof } from "tachyon:unsafe";
```

(The legacy global `tachyonUnsafe` aliases the same runtime object during migration.)

### 5.1 TypeScript Type Surface

```ts
declare module "tachyon:unsafe" {
  export type Pointer = number;
  export const NULL: Pointer; // 0

  /** Typed raw pointer (zero runtime overhead; represented as a 53-bit integer). */
  export type Ptr<T = void> = number & { readonly __tachyon_ptr?: T };

  /** Typed C function pointer (zero runtime overhead; represented as a 53-bit integer). */
  export type FnPtr<F extends (...args: any[]) => any = (...args: any[]) => any> =
    number & { readonly __tachyon_fnptr?: F };

  /** GC-managed single-value C-ABI box for &T / output parameters. */
  export interface Ref<T = number> {
    value: T;
    readonly ptr: Ptr<T>;
    readonly type: string;
  }

  /** Contiguous C-ABI array accessible from JS via indexing and from C via .ptr. */
  export interface StructArray<T> extends Iterable<T> {
    readonly length: number;
    readonly byteLength: number;
    readonly ptr: Ptr<T>;
    [index: number]: T;
    at(index: number): T | undefined;
  }

  /** Runtime layout descriptor for a //@tachyon-struct. */
  export interface StructLayout {
    readonly name: string;
    readonly size: number;
    readonly align: number;
    readonly packed: boolean;
    readonly fields: ReadonlyArray<{
      readonly name: string;
      readonly type: string;
      readonly offset: number;
      readonly size: number;
      readonly align: number;
    }>;
  }

  /** Compiled dynamic C-ABI function signature. */
  export interface FnSig {
    readonly repr: string;
  }

  export type SigDescriptor =
    | string
    | FnSig
    | {
        ret: string | StructLayout | (new (...args: any[]) => any);
        args: ReadonlyArray<string | StructLayout | PtrDescriptor | (new (...args: any[]) => any)>;
        variadic?: ReadonlyArray<string | StructLayout | PtrDescriptor | (new (...args: any[]) => any)>;
      };

  export interface PtrDescriptor {
    readonly kind: "ptr";
    readonly target: StructLayout;
  }

  // --- Compile-time layout intrinsics (lowered by tachyon-frontend) ---
  export function sizeof<T>(): number;
  export function alignof<T>(): number;
  export function offsetof<T>(field: keyof T & string): number;
  export function layout<T>(): StructLayout;
  export function registerStruct(layout: StructLayout): void;

  // --- Raw memory management (caller owns lifetime) ---
  export function alloc(size: number, align?: number): Pointer;
  export function alloc<T>(count?: number): Ptr<T>;
  export function free(ptr: Pointer, size: number, align?: number): void;
  export function add(ptr: Pointer, offsetBytes: number): Pointer;
  export function copy(dst: Pointer, src: Pointer, byteLength: number): void;
  export function zero(dst: Pointer, byteLength: number): void;
  export function castPtr<T>(ptr: Pointer): Ptr<T>;

  // --- Typed scalar raw reads/writes (unaligned-safe) ---
  export function readI8(ptr: Pointer, offset?: number): number;
  export function readU8(ptr: Pointer, offset?: number): number;
  export function readI16(ptr: Pointer, offset?: number): number;
  export function readU16(ptr: Pointer, offset?: number): number;
  export function readI32(ptr: Pointer, offset?: number): number;
  export function readU32(ptr: Pointer, offset?: number): number;
  export function readI64(ptr: Pointer, offset?: number): number;
  export function readU64(ptr: Pointer, offset?: number): number;
  export function readF32(ptr: Pointer, offset?: number): number;
  export function readF64(ptr: Pointer, offset?: number): number;
  export function readBool(ptr: Pointer, offset?: number): boolean;
  export function readPtr(ptr: Pointer, offset?: number): Pointer;

  export function writeI8(ptr: Pointer, offset: number, val: number): void;
  export function writeU8(ptr: Pointer, offset: number, val: number): void;
  export function writeI16(ptr: Pointer, offset: number, val: number): void;
  export function writeU16(ptr: Pointer, offset: number, val: number): void;
  export function writeI32(ptr: Pointer, offset: number, val: number): void;
  export function writeU32(ptr: Pointer, offset: number, val: number): void;
  export function writeI64(ptr: Pointer, offset: number, val: number): void;
  export function writeU64(ptr: Pointer, offset: number, val: number): void;
  export function writeF32(ptr: Pointer, offset: number, val: number): void;
  export function writeF64(ptr: Pointer, offset: number, val: number): void;
  export function writeBool(ptr: Pointer, offset: number, val: boolean): void;
  export function writePtr(ptr: Pointer, offset: number, val: Pointer): void;

  // --- Struct field intrinsics (direct offset load/store) ---
  export function readField<T>(ptr: Pointer, field: keyof T & string): any;
  export function writeField<T>(ptr: Pointer, field: keyof T & string, value: any): void;

  // --- Managed allocations, views, and address-of ---
  export function allocArray<T>(length: number): StructArray<T>;
  export function cast<T>(ptr: Pointer): T;
  export function castArray<T>(ptr: Pointer, length: number): StructArray<T>;
  export function ref<T = number>(type: string | StructLayout, init?: T): Ref<T>;
  export function addrOf(target: object, field?: string): Pointer;
  export function keepAlive(target: object): void;
  export function ptrOf(target: StructLayout | (new (...args: any[]) => any)): PtrDescriptor;

  // --- Dynamic FFI & function pointers ---
  export function sig(desc: SigDescriptor): FnSig;
  export function call(fnPtr: Pointer, sig: SigDescriptor, ...args: any[]): any;
  export function call(fnPtr: Pointer, ...args: any[]): number;
  export function bind<F extends (...args: any[]) => any = (...args: any[]) => any>(
    fnPtr: Pointer,
    sig: SigDescriptor
  ): F;
  export function fnPtrOf(fn: Function): Pointer;
}
```

### 5.2 `addrOf` Behavior

`unsafe.addrOf(target, field?)`:
- `target` is `ObjectKind::Struct`:
  - Without `field`: returns the struct's base pointer.
  - With `field`: returns `base + layout.field(field).offset`; throws `RangeError` if `field` does not exist.
- `target` is `ObjectKind::StructArray`, `ObjectKind::Ref`, `TypedArray`, or `ArrayBuffer`:
  - Without `field`: returns the underlying data buffer's starting address.
  - With `field`: throws `TypeError`.
- Any other value (plain JS object, string, primitive): throws `TypeError`.

---

## 6. Dynamic Function Signatures & C ABI Calling Convention

### 6.1 Signature String DSL Grammar

The signature string DSL reuses `repr(...)` and `align(N)` from `//@tachyon-struct` / `//@tachyon-field`:

```ebnf
fn_sig           := ret_type "(" param_list? ")"
                  | "fn(" param_list? ")" ws? "->" ws? ret_type

ret_type         := "void" | sig_type
param_list       := param ("," ws? param)* ("," ws? "...")?
                  | "..."
param            := sig_type

sig_type         := scalar_type
                  | ptr_sig_type
                  | "fnptr"
                  | anon_struct
                  | named_struct
                  | sig_type "[" positive_integer "]"

ptr_sig_type     := "ptr" | "uintptr"
                  | "*" ("const" ws)? sig_type
                  | "&" ("const" ws)? sig_type
                  | "Ptr<" sig_type ">"

anon_struct      := repr_clause? "{" anon_field ("," ws? anon_field)* ","? "}"
anon_field       := sig_type (ws align_clause)?
named_struct     := ident     (* looked up in runtime struct registry or compile-time scope *)
```

Examples:

```ts
// Standard scalar + pointer + out-parameter
unsafe.sig("i32(ptr, &u32, f64)")
unsafe.sig("fn(*Body, Ptr<u32>) -> i32")

// Variadic C function (fixed args before '...', actual variadic types inferred or supplied via object form)
unsafe.sig({ ret: "i32", args: ["ptr"], variadic: ["i32", "f64"] })

// By-value anonymous struct reusing repr(...) and align(N)
unsafe.sig("{f64, f64}({f64, f64}, {f64, f64})")
unsafe.sig("i32(repr(packed){u8, i32}, {u8, i32 align(8)})")

// By-value named struct (class auto-registers; interface uses registerStruct or layout object)
unsafe.sig("Vec2(Vec2, Vec2)")
unsafe.sig({ ret: Vec2, args: [Vec2, Vec2] })
```

### 6.2 Shortcut Call Form (Omitted Signature)

When the second argument to `unsafe.call(fnPtr, ...args)` is neither a `string` nor an `FnSig` nor a signature descriptor object:
- All arguments are passed as 64-bit integer/pointer values in integer registers (with automatic pointer unwrapping for `Struct`/`StructArray`/`Ref`/`TypedArray`/`ArrayBuffer`), and the return value is read from the integer return register as a 53-bit integer `number`.

### 6.3 Argument Coercion & Pointer Unwrapping

For any parameter typed `ptr`, `uintptr`, `*T`, `&T`, or `Ptr<T>`:
1. `null` or `undefined` or `0` → C `NULL` (`0`).
2. `number` → validated non-negative finite integer cast to `uintptr`.
3. `ObjectKind::Ref` → `ref.ptr` (rooted for duration of call).
4. `ObjectKind::Struct` → `struct.base_ptr` (rooted for duration of call). If the signature specifies a bound `StructLayout` (via `ptrOf(Body)` or compile-time `*Body`), the runtime verifies `struct.layout == expected_layout` and throws `TypeError` on mismatch.
5. `ObjectKind::StructArray` → `array.base_ptr` (rooted for duration of call).
6. `TypedArray` / `ArrayBuffer` → underlying data pointer (rooted for duration of call).
7. Any other value → throws `TypeError`.

### 6.4 Function Pointer Fields Inside Structs

- `//@tachyon-field fn(args) -> ret`:
  - Occupies 8 bytes (alignment 8) in the struct layout.
  - Reading `s.cb` returns a callable JS function bound to the current 8-byte function pointer value and the field's compiled `FnSig`.
  - Calling `s.cb(...args)`:
    - If the stored pointer is `0` (`NULL`), throws `RangeError("unsafe: null function pointer call")`.
    - In AOT when `s` has a statically known struct layout, `s.cb(...args)` lowers directly to a C function-pointer cast call without allocating a wrapper closure.
  - Writing `s.cb = ptrOrNull`: stores the 8-byte address (accepts `number`, `null` → `0`, or a function created by `unsafe.bind` / read from another struct field via `fnPtrOf`).
- `//@tachyon-field fnptr`:
  - Occupies 8 bytes (alignment 8). Reading/writing behaves as a raw `ptr` `number`; invoke via `unsafe.call(s.raw_cb, sig, ...args)`.

### 6.5 Platform ABI Trampoline Specification

#### System V AMD64 (x86-64 Linux / macOS)

1. **Scalar & pointer arguments**:
   - Integer/pointer classes (`i8..i64`, `u8..u64`, `bool`, `ptr`, `fnptr`) consume GPRs in order: `rdi, rsi, rdx, rcx, r8, r9`.
   - Floating-point classes (`f32`, `f64`) consume XMM registers in order: `xmm0..xmm7`.
   - Overflow arguments are pushed onto the 16-byte-aligned stack in right-to-left order as 8-byte slots.
   - `al` is set to the count of XMM registers used (0..8), as required by SysV AMD64 variadic functions.
2. **By-value struct arguments & returns (SysV AMD64 §3.2.3)**:
   - Structs with `size > 16` or containing unaligned fields (`repr(packed)` misalignment): classified as `MEMORY`.
     - As argument: copied onto the stack (8-byte aligned).
     - As return value: caller allocates a temporary buffer and passes its address as a hidden first pointer argument in `rdi` (`sret`), shifting explicit integer args to `rsi..r9`.
   - Structs with `size <= 16` and naturally aligned fields: split into up to two 8-byte *eightbytes*. Each eightbyte is classified by merging its constituent fields:
     - Any integer/pointer field → `INTEGER` (dominates `SSE`);
     - Only `f32`/`f64` fields → `SSE`.
     - Passing: if sufficient GPRs and XMMs remain for all eightbytes of the struct, pass in those registers; otherwise pass the entire struct in `MEMORY` on the stack.
     - Returning: eightbyte 0 in `rax` (`INTEGER`) or `xmm0` (`SSE`); eightbyte 1 in `rdx` (`INTEGER`) or `xmm1` (`SSE`).
3. **Scalar returns**:
   - `void` → `undefined`.
   - `i8..i64`, `u8..u64`, `bool`, `ptr` → read from `rax` and sign/zero-extend per return type.
   - `f32` / `f64` → read from `xmm0`.
4. **AOT lowering**:
   - When `sig` is a compile-time constant (literal string, static `//@tachyon-field fn(...)`, or constant `unsafe.sig`), the C backend emits a direct C `typedef` (including C `struct` definitions for by-value structs) and casts `fnPtr` directly to the exact C function pointer type so Clang/GCC generates native ABI code directly.
   - Dynamic `sig` values invoke the shared `tachyon_unsafe_call_dynamic` ABI trampoline, guaranteeing identical behavior between interpreter and AOT.

#### AAPCS64 (aarch64)

- Uses `x0..x7` for integer/pointer args, `v0..v7` for float/double args, `x8` for indirect struct return (`sret`), and HFA (Homogeneous Floating-point Aggregate, up to 4 `f32`/`f64` members) classification.

---

## 7. Error & Diagnostics Contract

### 7.1 Compile-Time Diagnostics (`tachyon-frontend`)

| Condition | Behavior |
| --- | --- |
| Managed field type (`string`, `object`, `any`, ordinary `class`) in `//@tachyon-struct` | Compile-time syntax/semantic error |
| Unsized array (`number[]`) without `//@tachyon-field T[N]` | Compile-time error |
| Zero or non-integer array dimension (`i32[0]`) | Compile-time error |
| Value-embedding cycle (`A -> B -> A`) | Compile-time error |
| Invalid `repr(...)` or non-power-of-two `align(N)` | Compile-time error |
| Unknown struct name in `sizeof<T>`, `alignof<T>`, `offsetof<T>`, `layout<T>`, `cast<T>`, `allocArray<T>`, `readField<T>`, `writeField<T>` | Compile-time error |
| Unknown field name in `offsetof<T>("bad")` / `readField<T>` / `writeField<T>` | Compile-time error |

### 7.2 Runtime Exceptions (`tachyon-core` & `tachyon-abi`)

| Condition | Exception |
| --- | --- |
| Null pointer dereference in `read*`, `write*`, `copy`, `zero`, `cast`, or `call(0, ...)` | `RangeError` |
| `alloc` / `free` with `size == 0`, non-power-of-two `align`, or layout overflow | `RangeError` |
| Negative, `NaN`, or `Infinity` pointer/size/length | `RangeError` |
| `StructArray` out-of-bounds write | `RangeError` |
| Malformed dynamic signature string or unknown struct name in signature | `RangeError` |
| `addrOf(struct, "unknownField")` | `RangeError` |
| Writing unknown property on `Struct` / `StructArray` in strict mode | `TypeError` |
| `delete s.field` in strict mode | `TypeError` |
| `Object.defineProperty` adding property, accessor, or `configurable: true` on `Struct` | `TypeError` |
| Writing to a frozen `Struct` in strict mode | `TypeError` |
| `Object.setPrototypeOf` with a different prototype on `Struct` / `StructArray` | `TypeError` |
| Passing wrong struct layout to a typed `*Body` / `ptrOf(Body)` FFI parameter | `TypeError` |
| Passing non-pointer-like value to `ptr` / `&T` / `*T` parameter | `TypeError` |

---

## 8. Dedicated C-ABI Conformance Test Suite (`tests/unsafe/`)

To guarantee totalness and real-world C ABI compliance, `tests/unsafe/` houses a dedicated C-interop test suite separate from general JS tests.

### 8.1 Directory Structure

```text
tests/unsafe/
├── c_abi_fixtures.c          # Pure C11 fixtures compiled by the system C compiler (clang/cc)
├── c_abi_fixtures.h          # Shared C struct & function declarations
├── unsafe_abi.rs             # Rust integration test harness (builds C shared lib, runs
│                             # every TS case in Interpreter + AOT + gc-stress modes)
└── cases/
    ├── 01_layouts.ts         # sizeof/alignof/offsetof vs C _Alignof/offsetof (repr(C), packed, align(64), field align)
    ├── 02_nested_arrays.ts   # struct-in-struct, i32[N], i32[N][M], Struct[N], Struct[N][M]
    ├── 03_class_object_js.ts # class new, Object.keys/values/entries/assign/freeze/defineProperty/JSON.stringify/spread/for-in
    ├── 04_struct_array.ts    # allocArray<T>, castArray<T>, arr[i], arr[i].x, for..of, Array.from, OOB semantics
    ├── 05_refs_and_addrof.ts # unsafe.ref(&u32/&f64), unsafe.addrOf(s, "field"), TypedArray interop, C out-params
    ├── 06_fn_call_scalars.ts # dynamic sig, >6 int args, >8 float args, mixed int+float spills, variadic calls
    ├── 07_fn_ptr_fields.ts   # vtable structs with fn(...) -> ... and fnptr fields, C callbacks
    ├── 08_byval_structs.ts   # by-value struct pass & return (8B int, 16B SSE, 16B mixed, >16B sret, anon {f64,i32})
    └── 09_gc_stress.ts       # heavy allocations + GC cycles while Struct/StructArray/Ref pointers cross C FFI
```

### 8.2 Verification Matrix

Every case in `tests/unsafe/cases/` is executed and diff-checked across:
1. **Interpreter mode** (`tachyon`),
2. **AOT native mode** (`tachyonc` + `libtachyon_abi.a`),
3. **GC stress mode** (`--features gc-stress`),
with C-side ground-truth assertions verifying that every byte offset, alignment, array element, out-parameter mutation, and struct return value matches the C11 compiler's ABI exactly.
