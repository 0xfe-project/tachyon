#include "c_abi_fixtures.h"

#include <stdarg.h>
#include <string.h>

void abi_get_layout_basic(LayoutInfo *out) {
    out->size  = sizeof(LayoutBasic);
    out->align = _Alignof(LayoutBasic);
    out->off0  = offsetof(LayoutBasic, a);
    out->off1  = offsetof(LayoutBasic, b);
    out->off2  = offsetof(LayoutBasic, c);
    out->off3  = offsetof(LayoutBasic, d);
    out->off4  = offsetof(LayoutBasic, e);
}

void abi_get_layout_packed(LayoutInfo *out) {
    out->size  = sizeof(LayoutPacked);
    out->align = _Alignof(LayoutPacked);
    out->off0  = offsetof(LayoutPacked, tag);
    out->off1  = offsetof(LayoutPacked, val);
    out->off2  = offsetof(LayoutPacked, flags);
    out->off3  = offsetof(LayoutPacked, weight);
    out->off4  = 0;
}

void abi_get_layout_aligned64(LayoutInfo *out) {
    out->size  = sizeof(LayoutAligned64);
    out->align = _Alignof(LayoutAligned64);
    out->off0  = offsetof(LayoutAligned64, x);
    out->off1  = offsetof(LayoutAligned64, y);
    out->off2  = offsetof(LayoutAligned64, id);
    out->off3  = 0;
    out->off4  = 0;
}

void abi_get_layout_field_align(LayoutInfo *out) {
    out->size  = sizeof(LayoutFieldAlign);
    out->align = _Alignof(LayoutFieldAlign);
    out->off0  = offsetof(LayoutFieldAlign, tag);
    out->off1  = offsetof(LayoutFieldAlign, aligned_i32);
    out->off2  = offsetof(LayoutFieldAlign, tail);
    out->off3  = 0;
    out->off4  = 0;
}

void abi_get_layout_rigid_body(LayoutInfo *out) {
    out->size  = sizeof(RigidBody);
    out->align = _Alignof(RigidBody);
    out->off0  = offsetof(RigidBody, pos);
    out->off1  = offsetof(RigidBody, inertia);
    out->off2  = offsetof(RigidBody, tags);
    out->off3  = offsetof(RigidBody, id);
    out->off4  = offsetof(RigidBody, next);
}

void abi_get_layout_mesh_patch(LayoutInfo *out) {
    out->size  = sizeof(MeshPatch);
    out->align = _Alignof(MeshPatch);
    out->off0  = offsetof(MeshPatch, verts);
    out->off1  = offsetof(MeshPatch, count);
    out->off2  = 0;
    out->off3  = 0;
    out->off4  = 0;
}

double abi_sum_rigid_body(const RigidBody *b) {
    double acc = b->pos.x + b->pos.y + b->pos.z + (double)b->id;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            acc += b->inertia[i][j];
        }
    }
    for (int i = 0; i < 4; i++) {
        acc += (double)b->tags[i];
    }
    return acc;
}

void abi_fill_rigid_body(RigidBody *b, int32_t id, double scale) {
    b->pos.x = 1.0 * scale;
    b->pos.y = 2.0 * scale;
    b->pos.z = 3.0 * scale;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            b->inertia[i][j] = (double)(i * 3 + j + 1) * scale;
        }
    }
    for (int i = 0; i < 4; i++) {
        b->tags[i] = id * 10 + i;
    }
    b->id = id;
}

double abi_sum_mesh_patch(const MeshPatch *m) {
    double acc = (double)m->count;
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 3; j++) {
            acc += m->verts[i][j].x + m->verts[i][j].y + m->verts[i][j].z;
        }
    }
    return acc;
}

int32_t abi_divmod_u32(uint32_t a, uint32_t b, uint32_t *out_q, uint32_t *out_r) {
    if (b == 0) {
        return -1;
    }
    if (out_q) *out_q = a / b;
    if (out_r) *out_r = a % b;
    return 0;
}

void abi_stats_f64(const double *arr, uint32_t len, double *out_sum, double *out_max) {
    double sum = 0.0;
    double mx = len > 0 ? arr[0] : 0.0;
    for (uint32_t i = 0; i < len; i++) {
        sum += arr[i];
        if (arr[i] > mx) mx = arr[i];
    }
    if (out_sum) *out_sum = sum;
    if (out_max) *out_max = mx;
}

int32_t abi_count_linked_ids(const RigidBody *head) {
    int32_t sum = 0;
    const RigidBody *cur = head;
    int guard = 0;
    while (cur != NULL && guard < 1024) {
        sum += cur->id;
        cur = (const RigidBody *)cur->next;
        guard++;
    }
    return sum;
}

int64_t abi_sum_10_i64(
    int64_t a0, int64_t a1, int64_t a2, int64_t a3, int64_t a4,
    int64_t a5, int64_t a6, int64_t a7, int64_t a8, int64_t a9) {
    return a0 * 1 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 +
           a5 * 6 + a6 * 7 + a7 * 8 + a8 * 9 + a9 * 10;
}

double abi_sum_12_f64(
    double f0, double f1, double f2, double f3, double f4, double f5,
    double f6, double f7, double f8, double f9, double f10, double f11) {
    return f0 + f1 * 2.0 + f2 * 3.0 + f3 * 4.0 + f4 * 5.0 + f5 * 6.0 +
           f6 * 7.0 + f7 * 8.0 + f8 * 9.0 + f9 * 10.0 + f10 * 11.0 + f11 * 12.0;
}

double abi_mixed_args(
    int32_t i0, double d0, int16_t i1, float f1, uint32_t i2, double d2,
    int64_t i3, float f3, int8_t i4, double d4, uint64_t i5, double d5,
    int32_t i6, double d6, int32_t i7, double d7, double d8, double d9) {
    double ints = (double)i0 + (double)i1 + (double)i2 + (double)i3 +
                  (double)i4 + (double)i5 + (double)i6 + (double)i7;
    double flts = d0 + (double)f1 + d2 + (double)f3 + d4 + d5 + d6 + d7 + d8 + d9;
    return ints * 100.0 + flts;
}

/* Expects count pairs of (int32_t weight, double value) */
double abi_variadic_weighted_sum(int32_t count, ...) {
    va_list ap;
    va_start(ap, count);
    double total = 0.0;
    for (int32_t i = 0; i < count; i++) {
        int32_t w = va_arg(ap, int32_t);
        double v = va_arg(ap, double);
        total += (double)w * v;
    }
    va_end(ap);
    return total;
}

static int32_t default_handler_compute(void *ctx, int32_t x, double factor) {
    int32_t bias = ctx ? *(const int32_t *)ctx : 0;
    return (int32_t)((double)(x + bias) * factor);
}

static int64_t raw_triple_add(int64_t a, int64_t b, int64_t c) {
    return a * 100 + b * 10 + c;
}

void abi_init_handler_vtable(HandlerVTable *vt, int32_t *bias_ptr) {
    vt->ctx = (void *)bias_ptr;
    vt->compute = default_handler_compute;
    vt->raw_fn = (void *)(uintptr_t)raw_triple_add;
}

int32_t abi_invoke_handler(const HandlerVTable *vt, int32_t x, double factor) {
    if (!vt || !vt->compute) return -999;
    return vt->compute(vt->ctx, x, factor);
}

PairI32 abi_add_pair_i32(PairI32 p, PairI32 q) {
    PairI32 out = { p.a + q.a, p.b + q.b };
    return out;
}

Vec2F64 abi_add_vec2_f64(Vec2F64 a, Vec2F64 b) {
    Vec2F64 out = { a.x + b.x, a.y + b.y };
    return out;
}

TaggedF64 abi_scale_tagged_f64(TaggedF64 t, double k, int64_t delta) {
    TaggedF64 out = { t.tag + delta, t.value * k };
    return out;
}

PointF32Flag abi_flip_point_f32(PointF32Flag p) {
    PointF32Flag out = { p.y, p.x, -p.flag };
    return out;
}

BigVec3 abi_cross_big_vec3(BigVec3 a, BigVec3 b) {
    BigVec3 out = {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
    return out;
}

BigPayload abi_make_big_payload(int64_t id, BigVec3 v, double w) {
    BigPayload out;
    out.id = id;
    out.m[0] = v.x;
    out.m[1] = v.y;
    out.m[2] = v.z;
    out.m[3] = w;
    return out;
}

uintptr_t abi_lookup_symbol(const char *name) {
    if (!name) return 0;
    if (strcmp(name, "abi_get_layout_basic") == 0) return (uintptr_t)abi_get_layout_basic;
    if (strcmp(name, "abi_get_layout_packed") == 0) return (uintptr_t)abi_get_layout_packed;
    if (strcmp(name, "abi_get_layout_aligned64") == 0) return (uintptr_t)abi_get_layout_aligned64;
    if (strcmp(name, "abi_get_layout_field_align") == 0) return (uintptr_t)abi_get_layout_field_align;
    if (strcmp(name, "abi_get_layout_rigid_body") == 0) return (uintptr_t)abi_get_layout_rigid_body;
    if (strcmp(name, "abi_get_layout_mesh_patch") == 0) return (uintptr_t)abi_get_layout_mesh_patch;
    if (strcmp(name, "abi_sum_rigid_body") == 0) return (uintptr_t)abi_sum_rigid_body;
    if (strcmp(name, "abi_fill_rigid_body") == 0) return (uintptr_t)abi_fill_rigid_body;
    if (strcmp(name, "abi_sum_mesh_patch") == 0) return (uintptr_t)abi_sum_mesh_patch;
    if (strcmp(name, "abi_divmod_u32") == 0) return (uintptr_t)abi_divmod_u32;
    if (strcmp(name, "abi_stats_f64") == 0) return (uintptr_t)abi_stats_f64;
    if (strcmp(name, "abi_count_linked_ids") == 0) return (uintptr_t)abi_count_linked_ids;
    if (strcmp(name, "abi_sum_10_i64") == 0) return (uintptr_t)abi_sum_10_i64;
    if (strcmp(name, "abi_sum_12_f64") == 0) return (uintptr_t)abi_sum_12_f64;
    if (strcmp(name, "abi_mixed_args") == 0) return (uintptr_t)abi_mixed_args;
    if (strcmp(name, "abi_variadic_weighted_sum") == 0) return (uintptr_t)abi_variadic_weighted_sum;
    if (strcmp(name, "abi_init_handler_vtable") == 0) return (uintptr_t)abi_init_handler_vtable;
    if (strcmp(name, "abi_invoke_handler") == 0) return (uintptr_t)abi_invoke_handler;
    if (strcmp(name, "abi_add_pair_i32") == 0) return (uintptr_t)abi_add_pair_i32;
    if (strcmp(name, "abi_add_vec2_f64") == 0) return (uintptr_t)abi_add_vec2_f64;
    if (strcmp(name, "abi_scale_tagged_f64") == 0) return (uintptr_t)abi_scale_tagged_f64;
    if (strcmp(name, "abi_flip_point_f32") == 0) return (uintptr_t)abi_flip_point_f32;
    if (strcmp(name, "abi_cross_big_vec3") == 0) return (uintptr_t)abi_cross_big_vec3;
    if (strcmp(name, "abi_make_big_payload") == 0) return (uintptr_t)abi_make_big_payload;
    return 0;
}
