#ifndef TACHYON_UNSAFE_C_ABI_FIXTURES_H
#define TACHYON_UNSAFE_C_ABI_FIXTURES_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * 1. Layout verification structs (repr(C), repr(packed), align(64), field align)
 * -------------------------------------------------------------------------- */

typedef struct {
    int8_t   a;
    int32_t  b;
    uint16_t c;
    double   d;
    bool     e;
} LayoutBasic;

typedef struct __attribute__((packed)) {
    uint8_t  tag;
    int32_t  val;
    uint16_t flags;
    double   weight;
} LayoutPacked;

typedef struct __attribute__((aligned(64))) {
    double   x;
    double   y;
    int32_t  id;
} LayoutAligned64;

typedef struct {
    uint8_t  tag;
    _Alignas(16) int32_t aligned_i32;
    uint8_t  tail;
} LayoutFieldAlign;

typedef struct {
    double x;
    double y;
    double z;
} Vec3;

typedef struct {
    Vec3     pos;
    double   inertia[3][3];
    int32_t  tags[4];
    int32_t  id;
    void    *next;
} RigidBody;

typedef struct {
    Vec3     verts[2][3];
    uint32_t count;
} MeshPatch;

/* Layout metadata query exported to JS */
typedef struct {
    uint64_t size;
    uint64_t align;
    uint64_t off0;
    uint64_t off1;
    uint64_t off2;
    uint64_t off3;
    uint64_t off4;
} LayoutInfo;

void abi_get_layout_basic(LayoutInfo *out);
void abi_get_layout_packed(LayoutInfo *out);
void abi_get_layout_aligned64(LayoutInfo *out);
void abi_get_layout_field_align(LayoutInfo *out);
void abi_get_layout_rigid_body(LayoutInfo *out);
void abi_get_layout_mesh_patch(LayoutInfo *out);

/* --------------------------------------------------------------------------
 * 2. Nested struct & multi-dimensional array mutation / checksum
 * -------------------------------------------------------------------------- */

double abi_sum_rigid_body(const RigidBody *b);
void   abi_fill_rigid_body(RigidBody *b, int32_t id, double scale);
double abi_sum_mesh_patch(const MeshPatch *m);

/* --------------------------------------------------------------------------
 * 3. Out-parameters (&u32, &f64, &ptr) & pointer unwrapping
 * -------------------------------------------------------------------------- */

int32_t abi_divmod_u32(uint32_t a, uint32_t b, uint32_t *out_q, uint32_t *out_r);
void    abi_stats_f64(const double *arr, uint32_t len, double *out_sum, double *out_max);
int32_t abi_count_linked_ids(const RigidBody *head);

/* --------------------------------------------------------------------------
 * 4. Scalar & register-spill calling conventions (>6 ints, >8 floats, mixed, variadic)
 * -------------------------------------------------------------------------- */

int64_t abi_sum_10_i64(
    int64_t a0, int64_t a1, int64_t a2, int64_t a3, int64_t a4,
    int64_t a5, int64_t a6, int64_t a7, int64_t a8, int64_t a9);

double abi_sum_12_f64(
    double f0, double f1, double f2, double f3, double f4, double f5,
    double f6, double f7, double f8, double f9, double f10, double f11);

double abi_mixed_args(
    int32_t i0, double d0, int16_t i1, float f1, uint32_t i2, double d2,
    int64_t i3, float f3, int8_t i4, double d4, uint64_t i5, double d5,
    int32_t i6, double d6, int32_t i7, double d7, double d8, double d9);

double abi_variadic_weighted_sum(int32_t count, ...);

/* --------------------------------------------------------------------------
 * 5. VTable / function pointer struct fields
 * -------------------------------------------------------------------------- */

typedef int32_t (*abi_op_fn)(void *ctx, int32_t x, double factor);

typedef struct {
    void      *ctx;
    abi_op_fn  compute;
    void      *raw_fn;
} HandlerVTable;

void    abi_init_handler_vtable(HandlerVTable *vt, int32_t *bias_ptr);
int32_t abi_invoke_handler(const HandlerVTable *vt, int32_t x, double factor);

/* --------------------------------------------------------------------------
 * 6. By-value struct passing and returning (SysV AMD64 / AAPCS64 ABI classes)
 * -------------------------------------------------------------------------- */

/* 8 bytes: INTEGER */
typedef struct {
    int32_t a;
    int32_t b;
} PairI32;

/* 16 bytes: SSE + SSE */
typedef struct {
    double x;
    double y;
} Vec2F64;

/* 16 bytes: INTEGER + SSE (mixed eightbytes) */
typedef struct {
    int64_t tag;
    double  value;
} TaggedF64;

/* 12 bytes: SSE (two f32) + INTEGER (i32) -> 2 eightbytes */
typedef struct {
    float   x;
    float   y;
    int32_t flag;
} PointF32Flag;

/* 24 bytes (>16B): MEMORY / hidden sret pointer */
typedef struct {
    double x;
    double y;
    double z;
} BigVec3;

/* 40 bytes (>16B): MEMORY with mixed fields */
typedef struct {
    int64_t id;
    double  m[4];
} BigPayload;

PairI32      abi_add_pair_i32(PairI32 p, PairI32 q);
Vec2F64      abi_add_vec2_f64(Vec2F64 a, Vec2F64 b);
TaggedF64    abi_scale_tagged_f64(TaggedF64 t, double k, int64_t delta);
PointF32Flag abi_flip_point_f32(PointF32Flag p);
BigVec3      abi_cross_big_vec3(BigVec3 a, BigVec3 b);
BigPayload   abi_make_big_payload(int64_t id, BigVec3 v, double w);

/* --------------------------------------------------------------------------
 * 7. Export table helper so JS tests can obtain raw function pointers
 * -------------------------------------------------------------------------- */

uintptr_t abi_lookup_symbol(const char *name);

#ifdef __cplusplus
}
#endif

#endif /* TACHYON_UNSAFE_C_ABI_FIXTURES_H */
