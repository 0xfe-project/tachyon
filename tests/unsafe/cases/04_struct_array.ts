"use strict";
import * as unsafe from "tachyon:unsafe";

//@tachyon-struct
interface Item {
  //@tachyon-field i32
  id: number;
  val: number;
}

const arr = unsafe.allocArray<Item>(4);
if (arr.length !== 4) throw new Error("length mismatch");
if (arr.byteLength !== 4 * unsafe.sizeof<Item>()) throw new Error("byteLength mismatch");

for (let i = 0; i < arr.length; i++) {
  arr[i].id = i + 1;
  arr[i].val = (i + 1) * 1.5;
}

// Iteration via for..of & Array.from & at()
let total = 0;
for (const it of arr) {
  total += it.id + it.val;
}
if (total !== 25) throw new Error("for..of total mismatch: " + total);
if (arr.at(-1)!.id !== 4) throw new Error("at(-1) mismatch");
if (arr[10] !== undefined) throw new Error("OOB read must be undefined");

// OOB write throws RangeError
let threwOob = false;
try { (arr as any)[4] = { id: 0, val: 0 }; } catch (e) { threwOob = e instanceof RangeError; }
if (!threwOob) throw new Error("expected RangeError on OOB write");

// castArray over the same raw memory
const view = unsafe.castArray<Item>(arr.ptr, arr.length);
view[2].id = 300;
if (arr[2].id !== 300) throw new Error("castArray alias mismatch");

print("04_struct_array:OK:" + total);
