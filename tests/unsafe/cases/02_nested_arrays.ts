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

//@tachyon-struct
class MeshPatch {
  //@tachyon-field Vec3[2][3]
  verts: Vec3[][];
  //@tachyon-field u32
  count: number = 0;
}

const b = new RigidBody();
unsafe.call(ABI.abi_fill_rigid_body, "void(*RigidBody, i32, f64)", b, 7, 2.5);

if (b.pos.x !== 2.5 || b.pos.y !== 5.0 || b.pos.z !== 7.5) {
  throw new Error("pos mismatch");
}
if (b.inertia[0][0] !== 2.5 || b.inertia[2][2] !== 22.5) {
  throw new Error("inertia mismatch: " + b.inertia[0][0] + "," + b.inertia[2][2]);
}
if (b.tags[0] !== 70 || b.tags[3] !== 73 || b.id !== 7) {
  throw new Error("tags/id mismatch");
}

// Mutate from JS, verify C sees exact updates
b.pos.z = 10.0;
b.inertia[1][2] = 100.0;
b.tags[2] = 999;
const cSum = unsafe.call(ABI.abi_sum_rigid_body, "f64(*RigidBody)", b);
let jsSum = b.pos.x + b.pos.y + b.pos.z + b.id;
for (let i = 0; i < 3; i++) {
  for (let j = 0; j < 3; j++) jsSum += b.inertia[i][j];
}
for (let i = 0; i < 4; i++) jsSum += b.tags[i];
if (cSum !== jsSum) {
  throw new Error("RigidBody sum mismatch: c=" + cSum + " js=" + jsSum);
}

// Multi-dimensional struct array: Vec3[2][3]
const mp = new MeshPatch();
mp.count = 6;
let expectedMp = 6;
for (let i = 0; i < 2; i++) {
  for (let j = 0; j < 3; j++) {
    mp.verts[i][j].x = i * 10 + j + 1;
    mp.verts[i][j].y = (i * 10 + j + 1) * 2;
    mp.verts[i][j].z = (i * 10 + j + 1) * 3;
    expectedMp += mp.verts[i][j].x + mp.verts[i][j].y + mp.verts[i][j].z;
  }
}
const cMpSum = unsafe.call(ABI.abi_sum_mesh_patch, "f64(*MeshPatch)", mp);
if (cMpSum !== expectedMp) {
  throw new Error("MeshPatch sum mismatch: c=" + cMpSum + " js=" + expectedMp);
}

print("02_nested_arrays:OK:" + cSum + ":" + cMpSum);
