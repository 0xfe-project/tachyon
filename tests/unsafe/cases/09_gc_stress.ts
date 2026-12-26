import * as unsafe from "tachyon:unsafe";

//@tachyon-struct
class Vec2 {
  x: number = 0;
  y: number = 0;
}

let acc = 0;
for (let i = 0; i < 64; i++) {
  const arr = unsafe.allocArray<Vec2>(4);
  for (let j = 0; j < 4; j++) {
    arr[j].x = i + j;
    arr[j].y = i - j;
  }
  const q = unsafe.ref("u32", 0);
  const r = unsafe.ref("u32", 0);
  unsafe.call(ABI.abi_divmod_u32, "i32(u32, u32, &u32, &u32)", i * 17 + 5, 5, q, r);
  const v = unsafe.call(ABI.abi_add_vec2_f64, "Vec2(Vec2, Vec2)", arr[0], arr[3]);
  acc += v.x + v.y + q.value + r.value;
}
print("09_gc_stress:OK:" + acc);
