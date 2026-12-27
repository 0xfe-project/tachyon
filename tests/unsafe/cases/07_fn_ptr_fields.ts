import * as unsafe from "tachyon:unsafe";

//@tachyon-struct
class HandlerVTable {
  //@tachyon-field ptr
  ctx: number = 0;
  //@tachyon-field fn(ptr, i32, f64) -> i32
  compute: (ctx: number, x: number, factor: number) => number;
  //@tachyon-field fnptr
  raw_fn: number = 0;
}

const bias = unsafe.ref("i32", 5);
const vt = new HandlerVTable();
unsafe.call(ABI.abi_init_handler_vtable, "void(*HandlerVTable, &i32)", vt, bias);

// Direct call through typed function-pointer struct field
const res1 = vt.compute(vt.ctx, 10, 2.0);
if (res1 !== 30) throw new Error("vt.compute mismatch: " + res1);

// Verify C calling the same vtable produces the same result
const res2 = unsafe.call(ABI.abi_invoke_handler, "i32(*HandlerVTable, i32, f64)", vt, 10, 2.0);
if (res2 !== 30) throw new Error("abi_invoke_handler mismatch: " + res2);

// Call untyped fnptr field via shortcut call (all integer args)
const res3 = unsafe.call(vt.raw_fn, 3, 4, 5);
if (res3 !== 345) throw new Error("raw_fn shortcut mismatch: " + res3);

// Null function pointer call throws RangeError
vt.compute = null as any;
let threwNull = false;
try { vt.compute(0, 1, 1.0); } catch (e) { threwNull = e instanceof RangeError; }
if (!threwNull) throw new Error("expected RangeError on null fnptr call");

print("07_fn_ptr_fields:OK:" + res1 + ":" + res3);
