import * as unsafe from "tachyon:unsafe";

//@tachyon-struct
interface LayoutInfo {
  //@tachyon-field u64
  size: number;
  //@tachyon-field u64
  align: number;
  //@tachyon-field u64
  off0: number;
  //@tachyon-field u64
  off1: number;
  //@tachyon-field u64
  off2: number;
  //@tachyon-field u64
  off3: number;
  //@tachyon-field u64
  off4: number;
}

//@tachyon-struct
interface LayoutBasic {
  //@tachyon-field i8
  a: number;
  //@tachyon-field i32
  b: number;
  //@tachyon-field u16
  c: number;
  //@tachyon-field f64
  d: number;
  //@tachyon-field bool
  e: boolean;
}

//@tachyon-struct repr(packed)
interface LayoutPacked {
  //@tachyon-field u8
  tag: number;
  //@tachyon-field i32
  val: number;
  //@tachyon-field u16
  flags: number;
  //@tachyon-field f64
  weight: number;
}

//@tachyon-struct repr(C, align(64))
interface LayoutAligned64 {
  x: number;
  y: number;
  //@tachyon-field i32
  id: number;
}

//@tachyon-struct
interface LayoutFieldAlign {
  //@tachyon-field u8
  tag: number;
  //@tachyon-field i32 align(16)
  aligned_i32: number;
  //@tachyon-field u8
  tail: number;
}

//@tachyon-struct
interface Vec3 {
  x: number;
  y: number;
  z: number;
}

//@tachyon-struct
interface RigidBody {
  pos: Vec3;
  //@tachyon-field f64[3][3]
  inertia: number[][];
  //@tachyon-field i32[4]
  tags: number[];
  //@tachyon-field i32
  id: number;
  next: unsafe.Ptr<RigidBody>;
}

//@tachyon-struct
interface MeshPatch {
  //@tachyon-field Vec3[2][3]
  verts: Vec3[][];
  //@tachyon-field u32
  count: number;
}

const infoPtr = unsafe.alloc<LayoutInfo>();
const info = unsafe.cast<LayoutInfo>(infoPtr);

function check(sym: string, sz: number, al: number, offs: number[]) {
  unsafe.call(ABI[sym], "void(ptr)", info);
  if (info.size !== sz || info.align !== al) {
    throw new Error(sym + " size/align mismatch: js=" + sz + "/" + al + " c=" + info.size + "/" + info.align);
  }
  const cOffs = [info.off0, info.off1, info.off2, info.off3, info.off4];
  for (let i = 0; i < offs.length; i++) {
    if (cOffs[i] !== offs[i]) {
      throw new Error(sym + " off" + i + " mismatch: js=" + offs[i] + " c=" + cOffs[i]);
    }
  }
}

check("abi_get_layout_basic", unsafe.sizeof<LayoutBasic>(), unsafe.alignof<LayoutBasic>(), [
  unsafe.offsetof<LayoutBasic>("a"),
  unsafe.offsetof<LayoutBasic>("b"),
  unsafe.offsetof<LayoutBasic>("c"),
  unsafe.offsetof<LayoutBasic>("d"),
  unsafe.offsetof<LayoutBasic>("e"),
]);

check("abi_get_layout_packed", unsafe.sizeof<LayoutPacked>(), unsafe.alignof<LayoutPacked>(), [
  unsafe.offsetof<LayoutPacked>("tag"),
  unsafe.offsetof<LayoutPacked>("val"),
  unsafe.offsetof<LayoutPacked>("flags"),
  unsafe.offsetof<LayoutPacked>("weight"),
]);

check("abi_get_layout_aligned64", unsafe.sizeof<LayoutAligned64>(), unsafe.alignof<LayoutAligned64>(), [
  unsafe.offsetof<LayoutAligned64>("x"),
  unsafe.offsetof<LayoutAligned64>("y"),
  unsafe.offsetof<LayoutAligned64>("id"),
]);

check("abi_get_layout_field_align", unsafe.sizeof<LayoutFieldAlign>(), unsafe.alignof<LayoutFieldAlign>(), [
  unsafe.offsetof<LayoutFieldAlign>("tag"),
  unsafe.offsetof<LayoutFieldAlign>("aligned_i32"),
  unsafe.offsetof<LayoutFieldAlign>("tail"),
]);

check("abi_get_layout_rigid_body", unsafe.sizeof<RigidBody>(), unsafe.alignof<RigidBody>(), [
  unsafe.offsetof<RigidBody>("pos"),
  unsafe.offsetof<RigidBody>("inertia"),
  unsafe.offsetof<RigidBody>("tags"),
  unsafe.offsetof<RigidBody>("id"),
  unsafe.offsetof<RigidBody>("next"),
]);

check("abi_get_layout_mesh_patch", unsafe.sizeof<MeshPatch>(), unsafe.alignof<MeshPatch>(), [
  unsafe.offsetof<MeshPatch>("verts"),
  unsafe.offsetof<MeshPatch>("count"),
]);

unsafe.free(infoPtr, unsafe.sizeof<LayoutInfo>(), unsafe.alignof<LayoutInfo>());
print("01_layouts:OK");
