import * as unsafe from "tachyon:unsafe";

//@tachyon-struct
class Vec3 {
  x: number = 0;
  y: number = 0;
  z: number = 0;
}

//@tachyon-struct
class RigidBody {
  pos: Vec3;
  //@tachyon-field f64[3][3]
  inertia: number[][];
  //@tachyon-field i32[4]
  tags: number[];
  //@tachyon-field i32
  id: number = 0;
  next: unsafe.Ptr<RigidBody> = unsafe.NULL;
}

// 1. unsafe.ref for &u32 output parameters
const q = unsafe.ref("u32", 0);
const r = unsafe.ref("u32", 0);
const rc = unsafe.call(ABI.abi_divmod_u32, "i32(u32, u32, &u32, &u32)", 100, 7, q, r);
if (rc !== 0 || q.value !== 14 || r.value !== 2) {
  throw new Error("divmod mismatch: rc=" + rc + " q=" + q.value + " r=" + r.value);
}

// 2. TypedArray + &f64 Refs
const data = new Float64Array([1.5, 4.25, -2.0, 9.75]);
const outSum = unsafe.ref("f64", 0);
const outMax = unsafe.ref("f64", 0);
unsafe.call(ABI.abi_stats_f64, "void(ptr, u32, &f64, &f64)", data, data.length, outSum, outMax);
if (outSum.value !== 13.5 || outMax.value !== 9.75) {
  throw new Error("stats mismatch: sum=" + outSum.value + " max=" + outMax.value);
}

// 3. Linked list of managed class structs via addrOf + Ptr<RigidBody>
const n1 = new RigidBody();
const n2 = new RigidBody();
const n3 = new RigidBody();
n1.id = 10;
n2.id = 20;
n3.id = 30;
n1.next = unsafe.addrOf(n2);
n2.next = unsafe.addrOf(n3);
n3.next = unsafe.NULL;

const linkedSum = unsafe.call(ABI.abi_count_linked_ids, "i32(*RigidBody)", n1);
if (linkedSum !== 60) {
  throw new Error("linkedSum mismatch: " + linkedSum);
}

// 4. addrOf(struct, "field") matches offsetof
const idAddr = unsafe.addrOf(n2, "id");
if (idAddr !== unsafe.addrOf(n2) + unsafe.offsetof<RigidBody>("id")) {
  throw new Error("addrOf field mismatch");
}
if (unsafe.readI32(idAddr, 0) !== 20) {
  throw new Error("readI32(addrOf field) mismatch");
}

unsafe.keepAlive(n1);
unsafe.keepAlive(n2);
unsafe.keepAlive(n3);
print("05_refs_and_addrof:OK:" + linkedSum);
