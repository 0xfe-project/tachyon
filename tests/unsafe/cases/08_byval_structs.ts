import * as unsafe from "tachyon:unsafe";

//@tachyon-struct
class PairI32 {
  //@tachyon-field i32
  a: number = 0;
  //@tachyon-field i32
  b: number = 0;
}

//@tachyon-struct
class Vec2F64 {
  x: number = 0;
  y: number = 0;
}

//@tachyon-struct
class TaggedF64 {
  //@tachyon-field i64
  tag: number = 0;
  value: number = 0;
}

//@tachyon-struct
class PointF32Flag {
  //@tachyon-field f32
  x: number = 0;
  //@tachyon-field f32
  y: number = 0;
  //@tachyon-field i32
  flag: number = 0;
}

//@tachyon-struct
class BigVec3 {
  x: number = 0;
  y: number = 0;
  z: number = 0;
}

//@tachyon-struct
class BigPayload {
  //@tachyon-field i64
  id: number = 0;
  //@tachyon-field f64[4]
  m: number[];
}

// 1. 8B INTEGER struct by value
const p1 = new PairI32(); p1.a = 10; p1.b = -3;
const p2 = new PairI32(); p2.a = 5;  p2.b = 12;
const pSum = unsafe.call(ABI.abi_add_pair_i32, "PairI32(PairI32, PairI32)", p1, p2);
if (pSum.a !== 15 || pSum.b !== 9) throw new Error("PairI32 mismatch: " + pSum.a + "," + pSum.b);

// 2. 16B SSE+SSE struct by value
const v1 = new Vec2F64(); v1.x = 1.25; v1.y = 2.5;
const v2 = new Vec2F64(); v2.x = 3.75; v2.y = -0.5;
const vSum = unsafe.call(ABI.abi_add_vec2_f64, "Vec2F64(Vec2F64, Vec2F64)", v1, v2);
if (vSum.x !== 5.0 || vSum.y !== 2.0) throw new Error("Vec2F64 mismatch");

// 3. 16B INTEGER+SSE mixed struct by value
const t = new TaggedF64(); t.tag = 100; t.value = 3.5;
const tOut = unsafe.call(ABI.abi_scale_tagged_f64, "TaggedF64(TaggedF64, f64, i64)", t, 4.0, 23);
if (tOut.tag !== 123 || tOut.value !== 14.0) throw new Error("TaggedF64 mismatch");

// 4. 12B SSE(f32,f32) + INTEGER(i32) struct by value
const pf = new PointF32Flag(); pf.x = 1.5; pf.y = 2.5; pf.flag = 7;
const pfOut = unsafe.call(ABI.abi_flip_point_f32, "PointF32Flag(PointF32Flag)", pf);
if (pfOut.x !== 2.5 || pfOut.y !== 1.5 || pfOut.flag !== -7) throw new Error("PointF32Flag mismatch");

// 5. 24B (>16B) MEMORY + hidden sret return
const a = new BigVec3(); a.x = 1; a.y = 0; a.z = 0;
const b = new BigVec3(); b.x = 0; b.y = 1; b.z = 0;
const cross = unsafe.call(ABI.abi_cross_big_vec3, "BigVec3(BigVec3, BigVec3)", a, b);
if (cross.x !== 0 || cross.y !== 0 || cross.z !== 1) throw new Error("BigVec3 cross mismatch");

// 6. 40B (>16B) BigPayload with hidden sret + scalar + >16B struct arg + f64 arg
const bv = new BigVec3(); bv.x = 2; bv.y = 3; bv.z = 4;
const payload = unsafe.call(ABI.abi_make_big_payload, "BigPayload(i64, BigVec3, f64)", 99, bv, 5.5);
if (payload.id !== 99 || payload.m[0] !== 2 || payload.m[1] !== 3 || payload.m[2] !== 4 || payload.m[3] !== 5.5) {
  throw new Error("BigPayload mismatch");
}

// 7. Anonymous struct DSL {f64, f64}
const anonOut = unsafe.call(
  ABI.abi_add_vec2_f64,
  "{f64, f64}({f64, f64}, {f64, f64})",
  { _0: 10.5, _1: 20.5 },
  { _0: 0.5, _1: 1.5 }
);
if (anonOut._0 !== 11.0 || anonOut._1 !== 22.0) throw new Error("anon struct mismatch");

print("08_byval_structs:OK");
