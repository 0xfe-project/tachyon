//! Object/array/typed-array literal creation and property/element/length access lowering.

use njvm_ir::{BinaryOp, Expr as NExpr, MemType, Op, Type};
use tachyon_frontend::TypedArrayKind;

use crate::helpers::typed_array_ctor_name;
use crate::ir::{
    ConstLit, Effects, Expr, ExprKind, LocalId, PropKey, ShapeDescId, ShapeSlotHint, StringId,
    ValType,
};

use super::abi::{
    BOXED_MIN, CANON_NAN_BITS, HV_ARRAY_PROTO_ID, HV_ARRAY_PUSH_FN, HV_ARRAY_PUSH_SLOT,
    HV_BUMP_OBJ_CUR, HV_BUMP_OBJ_END, HV_BUMP_VAL_CUR, HV_BUMP_VAL_END, HV_DEFAULT_ARRAY_SHAPE,
    HV_OBJECTS_LEN, HV_OBJECTS_LIVE_PTR, HV_OBJECTS_PTR, HV_SHAPE_EPOCH, HV_STR_CHAR_CODE_AT_FN,
    HV_STR_CHAR_CODE_AT_SLOT, HV_STR_PROTO_ID, HV_STRINGS_LEN, HV_STRINGS_PTR, HV_VALUES_PTR,
    OBJ_HDR_ELEMENTS_LOG, OBJ_HDR_ELEMENTS_START, OBJ_HDR_FLAGS, OBJ_HDR_KIND, OBJ_HDR_PAYLOAD,
    OBJ_HDR_SHAPE, OBJ_HDR_SIZE, OBJ_HDR_SLOTS_LOG, OBJ_HDR_SLOTS_START, PROP_IC_EPOCH,
    PROP_IC_SHAPES, PROP_IC_SLOTS, SHAPE_NONE, STR_ENTRY_BYTES_PTR, STR_ENTRY_INLINE_BYTES,
    STR_ENTRY_IS_INLINE, STR_ENTRY_LEN, STR_ENTRY_SIZE, TAG_INT32, TAG_INT32_HI, TAG_OBJECT,
    TAG_OBJECT_HI, TAG_STRING_HI, VAL_EMPTY, VAL_FALSE, VAL_NULL, VAL_TRUE, VAL_UNDEFINED,
};
use super::ir_helpers::{
    FnBuilder, bin, c_i32, c_null, c_u32, c_u64, call_c_op, conv, elem_cap_nonzero_expr, is_tag_hi,
    lget, load, load_heap_view, load_u8_u32, load_u32, load_u64, lset, ptr_add_const, ptr_add_u64,
    ptr_elem_u32, raw_double_expr, store,
};
use super::{FnCtx, NjvmBackendError, NjvmEmitter};

fn const_jsval_bits(expr: &Expr) -> Option<u64> {
    let inner = match &expr.kind {
        ExprKind::Convert { arg, .. } if expr.ty == ValType::JsVal => arg.as_ref(),
        _ => expr,
    };
    let ExprKind::Const(c) = &inner.kind else {
        return None;
    };
    match *c {
        ConstLit::I32(n) => Some(TAG_INT32 | (n as u32 as u64)),
        ConstLit::U32(n) => {
            if n <= i32::MAX as u32 {
                Some(TAG_INT32 | u64::from(n))
            } else {
                Some((n as f64).to_bits())
            }
        }
        ConstLit::F64(f) => {
            if f.is_nan() {
                Some(CANON_NAN_BITS)
            } else if f == 0.0 && !f.is_sign_negative() {
                Some(TAG_INT32)
            } else if f >= f64::from(i32::MIN)
                && f <= f64::from(i32::MAX)
                && f64::from(f as i32) == f
                && !(f == 0.0 && f.is_sign_negative())
            {
                Some(TAG_INT32 | ((f as i32) as u32 as u64))
            } else {
                Some(f.to_bits())
            }
        }
        ConstLit::Bool(true) => Some(VAL_TRUE),
        ConstLit::Bool(false) => Some(VAL_FALSE),
        ConstLit::Null => Some(VAL_NULL),
        ConstLit::Undefined => Some(VAL_UNDEFINED),
        ConstLit::String(_) => None,
    }
}

struct FieldsCopyPlan {
    src_local: LocalId,
    src_shape: ShapeDescId,
    max_slot: u32,
}

fn detect_fields_copy(values: &[Expr]) -> Option<FieldsCopyPlan> {
    if values.len() < 2 || values.len() > 16 {
        return None;
    }
    let mut candidate: Option<(LocalId, ShapeDescId)> = None;
    let mut copied_count = 0usize;
    let mut max_slot = 0u32;
    for v in values {
        let inner = match &v.kind {
            ExprKind::Convert { arg, .. } if v.ty == ValType::JsVal => arg.as_ref(),
            _ => v,
        };
        if let ExprKind::PropGet {
            object,
            key: PropKey::Named(_),
            shape_hint: Some(hint),
            ..
        } = &inner.kind
            && let ExprKind::Local(src_lid) = object.kind
            && object.ty == ValType::JsVal
        {
            match candidate {
                None => {
                    candidate = Some((src_lid, hint.shape));
                    copied_count += 1;
                    max_slot = max_slot.max(hint.slot);
                }
                Some((cl, cs)) if cl == src_lid && cs == hint.shape => {
                    copied_count += 1;
                    max_slot = max_slot.max(hint.slot);
                }
                _ => return None,
            }
        } else if v.fx.contains(Effects::CALL)
            || v.fx.contains(Effects::WRITE_MEM)
            || v.fx.contains(Effects::WRITE_LOCAL)
        {
            return None;
        }
    }
    if copied_count >= 2 {
        let (src_local, src_shape) = candidate?;
        Some(FieldsCopyPlan {
            src_local,
            src_shape,
            max_slot,
        })
    } else {
        None
    }
}

enum FieldInitVal {
    Const(u64),
    Local(u32),
}

impl<'a> NjvmEmitter<'a> {
    /// Emits the inline bump-pointer allocation body once guards have passed:
    /// bumps `bump_obj_cur` (and `bump_val_cur` when `cap > 0`), writes the 20-byte
    /// `ObjectHeader`, sets the live bit in `objects_live_ptr`, and returns
    /// `(oid_local, vcur_local_opt, dst_u64_expr)`.
    #[allow(clippy::too_many_arguments)]
    fn emit_bump_alloc_commit(
        &self,
        fb: &mut FnBuilder,
        hv: u32,
        shape_expr: NExpr,
        oid: u32,
        vcur: Option<u32>,
        cap: u32,
        is_array: bool,
        payload: u32,
    ) {
        fb.emit(store(
            MemType::I32,
            lget(hv),
            bin(BinaryOp::Add, lget(oid), c_u32(1), Type::U32),
            HV_BUMP_OBJ_CUR,
            4,
        ));
        if let Some(vc) = vcur {
            fb.emit(store(
                MemType::I32,
                lget(hv),
                bin(BinaryOp::Add, lget(vc), c_u32(cap), Type::U32),
                HV_BUMP_VAL_CUR,
                4,
            ));
        }
        let objs_ptr = load(MemType::Ptr, lget(hv), HV_OBJECTS_PTR, 8);
        let hdr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            hdr,
            ptr_elem_u32(objs_ptr, lget(oid), u64::from(OBJ_HDR_SIZE)),
        ));
        let log_byte: u32 = if cap == 0 { 0xFF } else { cap.trailing_zeros() };
        let (slots_start, elements_start, tail_word) = if is_array {
            let tw = 0xFFu32 | (log_byte << 8) | (1u32 << 16) | (0x01u32 << 24);
            (c_u32(0), vcur.map_or_else(|| c_u32(0), lget), tw)
        } else {
            let tw = (log_byte | (0xFFu32 << 8)) | (0x01u32 << 24);
            (vcur.map_or_else(|| c_u32(0), lget), c_u32(0), tw)
        };
        fb.emit(store(MemType::I32, lget(hdr), shape_expr, OBJ_HDR_SHAPE, 4));
        fb.emit(store(
            MemType::I32,
            lget(hdr),
            slots_start,
            OBJ_HDR_SLOTS_START,
            4,
        ));
        fb.emit(store(
            MemType::I32,
            lget(hdr),
            elements_start,
            OBJ_HDR_ELEMENTS_START,
            4,
        ));
        fb.emit(store(
            MemType::I32,
            lget(hdr),
            c_u32(payload),
            OBJ_HDR_PAYLOAD,
            4,
        ));
        fb.emit(store(
            MemType::I32,
            lget(hdr),
            c_u32(tail_word),
            OBJ_HDR_SLOTS_LOG,
            4,
        ));

        // Set live bit: objects_live_ptr[oid >> 6] |= 1u64 << (oid & 63)
        let live_ptr = load(MemType::Ptr, lget(hv), HV_OBJECTS_LIVE_PTR, 8);
        let word_idx = bin(BinaryOp::Shr, lget(oid), c_u32(6), Type::U32);
        let bit_idx = conv(
            Type::U32,
            Type::U64,
            bin(BinaryOp::And, lget(oid), c_u32(63), Type::U32),
        );
        let word_addr = fb.add_local(Type::Ptr);
        fb.emit(lset(word_addr, ptr_elem_u32(live_ptr, word_idx, 8)));
        let mask = bin(BinaryOp::Shl, c_u64(1), bit_idx, Type::U64);
        let updated = bin(BinaryOp::Or, load_u64(lget(word_addr), 0), mask, Type::U64);
        fb.emit(store(MemType::I64, lget(word_addr), updated, 0, 8));
    }

    pub(super) fn emit_new_obj(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        shape: ShapeDescId,
        values: &[Expr],
    ) -> Result<u32, NjvmBackendError> {
        let sg = self.shapes[shape.0 as usize];
        let n = values.len() as u32;
        let cap = if n == 0 { 0 } else { n.next_power_of_two() };
        let dst = fb.add_local(Type::U64);
        fb.emit(lset(dst, c_u64(VAL_UNDEFINED)));

        // Fast path A: FieldsCopy — 2+ fields copied from the same known-shape local object.
        if let Some(plan) = detect_fields_copy(values)
            && self
                .aot_module
                .shapes
                .get(plan.src_shape.0 as usize)
                .is_some()
        {
            let src_njvm = fb.add_local(Type::U64);
            let src_expr = ctx.read_local(fb, plan.src_local);
            fb.emit(lset(src_njvm, src_expr));
            let slow_eval = fb.fresh_label();
            let done = fb.fresh_label();
            let hv = fb.add_local(Type::Ptr);
            fb.emit(lset(hv, load_heap_view(lget(ctx.cx_local))));
            let cur_ep = fb.add_local(Type::U32);
            fb.emit(lset(cur_ep, load_u32(lget(hv), HV_SHAPE_EPOCH)));

            // Check target shape cache
            let dst_sh = fb.add_local(Type::U32);
            fb.emit(lset(
                dst_sh,
                load_u32(NExpr::ExternGlobalAddr(sg.shape_cache_gid), 0),
            ));
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Eq, lget(dst_sh), c_u32(SHAPE_NONE), Type::U32),
                target: slow_eval,
            });
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Ne,
                    load_u32(NExpr::ExternGlobalAddr(sg.shape_epoch_gid), 0),
                    lget(cur_ep),
                    Type::U32,
                ),
                target: slow_eval,
            });

            // Check source shape cache & object header
            let src_sg = self.shapes[plan.src_shape.0 as usize];
            let src_sh = fb.add_local(Type::U32);
            fb.emit(lset(
                src_sh,
                load_u32(NExpr::ExternGlobalAddr(src_sg.shape_cache_gid), 0),
            ));
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Eq, lget(src_sh), c_u32(SHAPE_NONE), Type::U32),
                target: slow_eval,
            });
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Ne,
                    load_u32(NExpr::ExternGlobalAddr(src_sg.shape_epoch_gid), 0),
                    lget(cur_ep),
                    Type::U32,
                ),
                target: slow_eval,
            });
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Eq,
                    is_tag_hi(lget(src_njvm), TAG_OBJECT_HI),
                    c_i32(0),
                    Type::I32,
                ),
                target: slow_eval,
            });
            let src_oid = fb.add_local(Type::U32);
            fb.emit(lset(src_oid, conv(Type::U64, Type::U32, lget(src_njvm))));
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Ge,
                    lget(src_oid),
                    load_u32(lget(hv), HV_OBJECTS_LEN),
                    Type::U32,
                ),
                target: slow_eval,
            });
            let src_hdr = fb.add_local(Type::Ptr);
            fb.emit(lset(
                src_hdr,
                ptr_elem_u32(
                    load(MemType::Ptr, lget(hv), HV_OBJECTS_PTR, 8),
                    lget(src_oid),
                    u64::from(OBJ_HDR_SIZE),
                ),
            ));
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Ne,
                    load_u32(lget(src_hdr), OBJ_HDR_SHAPE),
                    lget(src_sh),
                    Type::U32,
                ),
                target: slow_eval,
            });
            let src_slog = fb.add_local(Type::U32);
            fb.emit(lset(
                src_slog,
                load_u8_u32(lget(src_hdr), OBJ_HDR_SLOTS_LOG),
            ));
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Ge, lget(src_slog), c_u32(32), Type::U32),
                target: slow_eval,
            });
            if plan.max_slot > 0 {
                let min_log = 32 - plan.max_slot.leading_zeros();
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Lt, lget(src_slog), c_u32(min_log), Type::U32),
                    target: slow_eval,
                });
            }

            // Check bump slab room
            let oid = fb.add_local(Type::U32);
            fb.emit(lset(oid, load_u32(lget(hv), HV_BUMP_OBJ_CUR)));
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Ge,
                    lget(oid),
                    load_u32(lget(hv), HV_BUMP_OBJ_END),
                    Type::U32,
                ),
                target: slow_eval,
            });
            let vcur = fb.add_local(Type::U32);
            fb.emit(lset(vcur, load_u32(lget(hv), HV_BUMP_VAL_CUR)));
            let vavail = bin(
                BinaryOp::Sub,
                load_u32(lget(hv), HV_BUMP_VAL_END),
                lget(vcur),
                Type::U32,
            );
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Lt, vavail, c_u32(cap), Type::U32),
                target: slow_eval,
            });

            // Evaluate pure non-copied, non-const fields before committing bump allocation
            let mut pure_locals: Vec<(usize, u32)> = Vec::new();
            for (i, vexpr) in values.iter().enumerate() {
                if const_jsval_bits(vexpr).is_some() {
                    continue;
                }
                let inner = match &vexpr.kind {
                    ExprKind::Convert { arg, .. } if vexpr.ty == ValType::JsVal => arg.as_ref(),
                    _ => vexpr,
                };
                if matches!(
                    &inner.kind,
                    ExprKind::PropGet {
                        object,
                        key: PropKey::Named(_),
                        shape_hint: Some(_),
                        ..
                    } if matches!(object.kind, ExprKind::Local(l) if l == plan.src_local)
                ) {
                    continue;
                }
                let v = self.emit_expr(fb, ctx, vexpr)?;
                let vb = self.emit_box_jsval(fb, ctx, v, vexpr)?;
                pure_locals.push((i, vb));
            }

            self.emit_bump_alloc_commit(fb, hv, lget(dst_sh), oid, Some(vcur), cap, false, 0);

            let vals_ptr = fb.add_local(Type::Ptr);
            fb.emit(lset(
                vals_ptr,
                load(MemType::Ptr, lget(hv), HV_VALUES_PTR, 8),
            ));
            let src_vals = fb.add_local(Type::Ptr);
            fb.emit(lset(
                src_vals,
                ptr_elem_u32(
                    lget(vals_ptr),
                    load_u32(lget(src_hdr), OBJ_HDR_SLOTS_START),
                    8,
                ),
            ));
            let dst_vals = fb.add_local(Type::Ptr);
            fb.emit(lset(dst_vals, ptr_elem_u32(lget(vals_ptr), lget(vcur), 8)));

            let mut pure_idx = 0usize;
            for (i, vexpr) in values.iter().enumerate() {
                let off = (i as u32) * 8;
                if let Some(bits) = const_jsval_bits(vexpr) {
                    fb.emit(store(MemType::I64, lget(dst_vals), c_u64(bits), off, 8));
                    continue;
                }
                let inner = match &vexpr.kind {
                    ExprKind::Convert { arg, .. } if vexpr.ty == ValType::JsVal => arg.as_ref(),
                    _ => vexpr,
                };
                if let ExprKind::PropGet {
                    object,
                    key: PropKey::Named(_),
                    shape_hint: Some(hint),
                    ..
                } = &inner.kind
                    && matches!(object.kind, ExprKind::Local(l) if l == plan.src_local)
                {
                    let val = load_u64(lget(src_vals), hint.slot * 8);
                    fb.emit(store(MemType::I64, lget(dst_vals), val, off, 8));
                } else {
                    let (_, vl) = pure_locals[pure_idx];
                    pure_idx += 1;
                    fb.emit(store(MemType::I64, lget(dst_vals), lget(vl), off, 8));
                }
            }
            fb.emit(lset(
                dst,
                bin(
                    BinaryOp::Or,
                    c_u64(TAG_OBJECT),
                    conv(Type::U32, Type::U64, lget(oid)),
                    Type::U64,
                ),
            ));
            fb.emit(Op::Jmp { target: done });

            fb.emit_label(slow_eval);
            let slow_dst = self.emit_new_obj_standard(fb, ctx, shape, values)?;
            fb.emit(lset(dst, lget(slow_dst)));
            fb.emit_label(done);
            return Ok(dst);
        }

        self.emit_new_obj_standard(fb, ctx, shape, values)
    }

    fn emit_new_obj_standard(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        shape: ShapeDescId,
        values: &[Expr],
    ) -> Result<u32, NjvmBackendError> {
        let mut init_vals = Vec::with_capacity(values.len());
        let saved = ctx.active_temp_roots;
        for vexpr in values {
            if let Some(bits) = const_jsval_bits(vexpr) {
                init_vals.push(FieldInitVal::Const(bits));
            } else {
                let v = self.emit_expr(fb, ctx, vexpr)?;
                let vb = self.emit_box_jsval(fb, ctx, v, vexpr)?;
                ctx.push_temp_roots(fb, &[lget(vb)]);
                init_vals.push(FieldInitVal::Local(vb));
            }
        }
        let dst = fb.add_local(Type::U64);
        fb.emit(lset(dst, c_u64(VAL_UNDEFINED)));

        let sg = self.shapes[shape.0 as usize];
        let n = init_vals.len() as u32;
        let cap = if n == 0 { 0 } else { n.next_power_of_two() };

        // Inline bump-pointer allocation fast path (up to 16 fields).
        let slow = fb.fresh_label();
        let done = fb.fresh_label();
        if n <= 16 {
            let hv = fb.add_local(Type::Ptr);
            fb.emit(lset(hv, load_heap_view(lget(ctx.cx_local))));
            let sh = fb.add_local(Type::U32);
            fb.emit(lset(
                sh,
                load_u32(NExpr::ExternGlobalAddr(sg.shape_cache_gid), 0),
            ));
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Eq, lget(sh), c_u32(SHAPE_NONE), Type::U32),
                target: slow,
            });
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Ne,
                    load_u32(NExpr::ExternGlobalAddr(sg.shape_epoch_gid), 0),
                    load_u32(lget(hv), HV_SHAPE_EPOCH),
                    Type::U32,
                ),
                target: slow,
            });
            let oid = fb.add_local(Type::U32);
            fb.emit(lset(oid, load_u32(lget(hv), HV_BUMP_OBJ_CUR)));
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Ge,
                    lget(oid),
                    load_u32(lget(hv), HV_BUMP_OBJ_END),
                    Type::U32,
                ),
                target: slow,
            });
            let vcur_opt = if cap > 0 {
                let vcur = fb.add_local(Type::U32);
                fb.emit(lset(vcur, load_u32(lget(hv), HV_BUMP_VAL_CUR)));
                let vavail = bin(
                    BinaryOp::Sub,
                    load_u32(lget(hv), HV_BUMP_VAL_END),
                    lget(vcur),
                    Type::U32,
                );
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Lt, vavail, c_u32(cap), Type::U32),
                    target: slow,
                });
                Some(vcur)
            } else {
                None
            };
            self.emit_bump_alloc_commit(fb, hv, lget(sh), oid, vcur_opt, cap, false, 0);
            if let Some(vcur) = vcur_opt {
                let vals_ptr = load(MemType::Ptr, lget(hv), HV_VALUES_PTR, 8);
                let dst_vals = fb.add_local(Type::Ptr);
                fb.emit(lset(dst_vals, ptr_elem_u32(vals_ptr, lget(vcur), 8)));
                for (i, iv) in init_vals.iter().enumerate() {
                    let expr = match *iv {
                        FieldInitVal::Const(bits) => c_u64(bits),
                        FieldInitVal::Local(vl) => lget(vl),
                    };
                    fb.emit(store(MemType::I64, lget(dst_vals), expr, (i as u32) * 8, 8));
                }
            }
            fb.emit(lset(
                dst,
                bin(
                    BinaryOp::Or,
                    c_u64(TAG_OBJECT),
                    conv(Type::U32, Type::U64, lget(oid)),
                    Type::U64,
                ),
            ));
            fb.emit(Op::Jmp { target: done });
        }

        fb.emit_label(slow);
        let fn_new_obj = self.mb.fn_new_object_lit_cached();
        if init_vals.is_empty() {
            fb.emit(call_c_op(
                fn_new_obj,
                vec![
                    lget(ctx.cx_local),
                    c_null(),
                    c_null(),
                    c_u64(0),
                    NExpr::ExternGlobalAddr(sg.shape_cache_gid),
                    NExpr::ExternGlobalAddr(sg.shape_epoch_gid),
                    fb.frame_ptr(ctx.scratch_u64_off),
                ],
                Some(ctx.st_local),
            ));
        } else {
            let keys_off = fb.alloc_frame_slot(n * 16, 8);
            let vals_off = fb.alloc_frame_slot(n * 8, 8);
            let shape_desc = &self.aot_module.shapes[shape.0 as usize];
            for (i, &key_sid) in shape_desc.keys.iter().enumerate() {
                let str_g = self.strings[key_sid.0 as usize];
                let entry_off = keys_off + (i as u32) * 16;
                fb.emit(store(
                    MemType::Ptr,
                    fb.frame_ptr(entry_off),
                    NExpr::ExternGlobalAddr(str_g.bytes_gid),
                    0,
                    8,
                ));
                fb.emit(store(
                    MemType::I64,
                    fb.frame_ptr(entry_off + 8),
                    c_u64(str_g.len),
                    0,
                    8,
                ));
            }
            for (i, iv) in init_vals.iter().enumerate() {
                let expr = match *iv {
                    FieldInitVal::Const(bits) => c_u64(bits),
                    FieldInitVal::Local(vl) => lget(vl),
                };
                fb.emit(store(
                    MemType::I64,
                    fb.frame_ptr(vals_off + (i as u32) * 8),
                    expr,
                    0,
                    8,
                ));
            }
            fb.emit(call_c_op(
                fn_new_obj,
                vec![
                    lget(ctx.cx_local),
                    fb.frame_ptr(keys_off),
                    fb.frame_ptr(vals_off),
                    c_u64(u64::from(n)),
                    NExpr::ExternGlobalAddr(sg.shape_cache_gid),
                    NExpr::ExternGlobalAddr(sg.shape_epoch_gid),
                    fb.frame_ptr(ctx.scratch_u64_off),
                ],
                Some(ctx.st_local),
            ));
        }
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        fb.emit_label(done);
        ctx.pop_temp_roots(fb, saved);
        Ok(dst)
    }

    pub(super) fn emit_new_array(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        elements: &[Expr],
    ) -> Result<u32, NjvmBackendError> {
        let mut init_vals = Vec::with_capacity(elements.len());
        let saved = ctx.active_temp_roots;
        for eexpr in elements {
            if let Some(bits) = const_jsval_bits(eexpr) {
                init_vals.push(FieldInitVal::Const(bits));
            } else {
                let v = self.emit_expr(fb, ctx, eexpr)?;
                let vb = self.emit_box_jsval(fb, ctx, v, eexpr)?;
                ctx.push_temp_roots(fb, &[lget(vb)]);
                init_vals.push(FieldInitVal::Local(vb));
            }
        }
        let dst = fb.add_local(Type::U64);
        fb.emit(lset(dst, c_u64(VAL_UNDEFINED)));

        let n = init_vals.len() as u32;
        let cap = if n == 0 { 0 } else { n.next_power_of_two() };
        let slow = fb.fresh_label();
        let done = fb.fresh_label();

        if n <= 16 {
            let hv = fb.add_local(Type::Ptr);
            fb.emit(lset(hv, load_heap_view(lget(ctx.cx_local))));
            let def_sh = fb.add_local(Type::U32);
            fb.emit(lset(def_sh, load_u32(lget(hv), HV_DEFAULT_ARRAY_SHAPE)));
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Eq, lget(def_sh), c_u32(SHAPE_NONE), Type::U32),
                target: slow,
            });
            let oid = fb.add_local(Type::U32);
            fb.emit(lset(oid, load_u32(lget(hv), HV_BUMP_OBJ_CUR)));
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Ge,
                    lget(oid),
                    load_u32(lget(hv), HV_BUMP_OBJ_END),
                    Type::U32,
                ),
                target: slow,
            });
            let vcur_opt = if cap > 0 {
                let vcur = fb.add_local(Type::U32);
                fb.emit(lset(vcur, load_u32(lget(hv), HV_BUMP_VAL_CUR)));
                let vavail = bin(
                    BinaryOp::Sub,
                    load_u32(lget(hv), HV_BUMP_VAL_END),
                    lget(vcur),
                    Type::U32,
                );
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Lt, vavail, c_u32(cap), Type::U32),
                    target: slow,
                });
                Some(vcur)
            } else {
                None
            };
            self.emit_bump_alloc_commit(fb, hv, lget(def_sh), oid, vcur_opt, cap, true, n);
            if let Some(vcur) = vcur_opt {
                let vals_ptr = load(MemType::Ptr, lget(hv), HV_VALUES_PTR, 8);
                let dst_vals = fb.add_local(Type::Ptr);
                fb.emit(lset(dst_vals, ptr_elem_u32(vals_ptr, lget(vcur), 8)));
                for (i, iv) in init_vals.iter().enumerate() {
                    let expr = match *iv {
                        FieldInitVal::Const(bits) => c_u64(bits),
                        FieldInitVal::Local(vl) => lget(vl),
                    };
                    fb.emit(store(MemType::I64, lget(dst_vals), expr, (i as u32) * 8, 8));
                }
            }
            fb.emit(lset(
                dst,
                bin(
                    BinaryOp::Or,
                    c_u64(TAG_OBJECT),
                    conv(Type::U32, Type::U64, lget(oid)),
                    Type::U64,
                ),
            ));
            fb.emit(Op::Jmp { target: done });
        }

        fb.emit_label(slow);
        let fn_na = self.mb.fn_new_array();
        if init_vals.is_empty() {
            fb.emit(call_c_op(
                fn_na,
                vec![
                    lget(ctx.cx_local),
                    c_null(),
                    c_u64(0),
                    fb.frame_ptr(ctx.scratch_u64_off),
                ],
                Some(ctx.st_local),
            ));
        } else {
            let arr_off = fb.alloc_frame_slot(n * 8, 8);
            for (i, iv) in init_vals.iter().enumerate() {
                let expr = match *iv {
                    FieldInitVal::Const(bits) => c_u64(bits),
                    FieldInitVal::Local(vl) => lget(vl),
                };
                fb.emit(store(
                    MemType::I64,
                    fb.frame_ptr(arr_off + (i as u32) * 8),
                    expr,
                    0,
                    8,
                ));
            }
            fb.emit(call_c_op(
                fn_na,
                vec![
                    lget(ctx.cx_local),
                    fb.frame_ptr(arr_off),
                    c_u64(u64::from(n)),
                    fb.frame_ptr(ctx.scratch_u64_off),
                ],
                Some(ctx.st_local),
            ));
        }
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        fb.emit_label(done);
        ctx.pop_temp_roots(fb, saved);
        Ok(dst)
    }

    pub(super) fn emit_new_typed_array(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        kind: TypedArrayKind,
        arg: &Expr,
    ) -> Result<u32, NjvmBackendError> {
        let a = self.emit_expr(fb, ctx, arg)?;
        let ab = self.emit_box_jsval(fb, ctx, a, arg)?;
        let ctor_name = typed_array_ctor_name(kind);
        let ctor_gid = self.mb.add_rodata(
            format!(
                "__tachyon_tactor_{}_{}",
                ctor_name,
                self.mb.module.extern_globals.len()
            ),
            ctor_name.as_bytes(),
            1,
        );
        let saved = ctx.push_temp_roots(fb, &[lget(ab)]);
        let fn_gg = self.mb.fn_get_global();
        fb.emit(call_c_op(
            fn_gg,
            vec![
                lget(ctx.cx_local),
                NExpr::ExternGlobalAddr(ctor_gid),
                c_u64(ctor_name.len() as u64),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        let ctor_val = fb.add_local(Type::U64);
        fb.emit(lset(
            ctor_val,
            load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0),
        ));
        ctx.push_temp_roots(fb, &[lget(ctor_val)]);

        let arg_off = fb.alloc_frame_slot(8, 8);
        fb.emit(store(MemType::I64, fb.frame_ptr(arg_off), lget(ab), 0, 8));
        let fn_ctor = self.mb.fn_construct();
        fb.emit(call_c_op(
            fn_ctor,
            vec![
                lget(ctx.cx_local),
                lget(ctor_val),
                fb.frame_ptr(arg_off),
                c_u64(1),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        let dst = fb.add_local(Type::U64);
        fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        Ok(dst)
    }

    pub(super) fn emit_prop_get(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        object: &Expr,
        key: &PropKey,
        shape_hint: Option<ShapeSlotHint>,
        res_ty: ValType,
    ) -> Result<u32, NjvmBackendError> {
        // Scalar-replaced non-escaping `{ value, done }` iterator result fast path
        if let PropKey::Named(sid) = key
            && let ExprKind::Local(lid) = object.kind
            && let Some(sir) = ctx.scalar_iter_results.get(&lid).copied()
        {
            let key_name = self
                .aot_module
                .strings
                .get(sid.0 as usize)
                .map(String::as_str);
            if key_name == Some("value") {
                let s_off = ctx
                    .root_slots_off
                    .expect("scalar iter result requires root frame");
                let raw = fb.add_local(Type::U64);
                fb.emit(lset(
                    raw,
                    load_u64(fb.frame_ptr(s_off + sir.val_root_slot * 8), 0),
                ));
                let dummy = Expr::const_undefined();
                return self.emit_coerce_local(fb, ctx, raw, ValType::JsVal, res_ty, &dummy);
            } else if key_name == Some("done") {
                if res_ty == ValType::I32 {
                    let d = fb.add_local(Type::I32);
                    fb.emit(lset(d, lget(sir.done_local)));
                    return Ok(d);
                }
                let boxed = fb.add_local(Type::U64);
                fb.emit(lset(
                    boxed,
                    super::ir_helpers::box_bool_expr(lget(sir.done_local)),
                ));
                let dummy = Expr::const_undefined();
                return self.emit_coerce_local(fb, ctx, boxed, ValType::JsVal, res_ty, &dummy);
            }
        }
        let obj = self.emit_expr(fb, ctx, object)?;
        let obj_box = self.emit_box_jsval(fb, ctx, obj, object)?;
        let dst = fb.add_local(Type::U64);
        fb.emit(lset(dst, c_u64(VAL_UNDEFINED)));

        match key {
            PropKey::Named(sid) => {
                if let Some(hint) = shape_hint
                    && let ExprKind::Local(lid) = object.kind
                    && let Some(fo) = ctx.fast_objects.get(&lid).cloned()
                    && fo.shape == hint.shape
                    && hint.slot < fo.min_slots
                {
                    let slow = fb.fresh_label();
                    let done = fb.fresh_label();
                    fb.emit(Op::JmpIf {
                        cond: bin(
                            BinaryOp::Eq,
                            conv(Type::Ptr, Type::U64, lget(fo.ptr_local)),
                            c_u64(0),
                            Type::U64,
                        ),
                        target: slow,
                    });
                    fb.emit(lset(dst, load_u64(lget(fo.ptr_local), hint.slot * 8)));
                    fb.emit(Op::Jmp { target: done });

                    fb.emit_label(slow);
                    self.emit_prop_get_ic(fb, ctx, obj_box, *sid, dst);
                    fb.emit_label(done);
                } else if let Some(hint) = shape_hint {
                    let slow = fb.fresh_label();
                    let done = fb.fresh_label();
                    self.emit_known_slot_get_guard(fb, ctx.cx_local, obj_box, hint, dst, slow);
                    fb.emit(Op::Jmp { target: done });
                    fb.emit_label(slow);
                    self.emit_prop_get_slow_call(fb, ctx, obj_box, *sid, dst);
                    fb.emit_label(done);
                } else {
                    let key_str = &self.aot_module.strings[sid.0 as usize];
                    if key_str == "length" {
                        if let ExprKind::Local(lid) = object.kind
                            && let Some(fa) = ctx.fast_arrays.get(&lid).cloned()
                        {
                            let slow = fb.fresh_label();
                            let done = fb.fresh_label();
                            fb.emit(Op::JmpIf {
                                cond: bin(
                                    BinaryOp::Eq,
                                    conv(Type::Ptr, Type::U64, lget(fa.ptr_local)),
                                    c_u64(0),
                                    Type::U64,
                                ),
                                target: slow,
                            });
                            fb.emit(lset(
                                dst,
                                super::ir_helpers::box_u32_expr(lget(fa.len_local)),
                            ));
                            fb.emit(Op::Jmp { target: done });
                            fb.emit_label(slow);
                            self.emit_prop_get_ic(fb, ctx, obj_box, *sid, dst);
                            fb.emit_label(done);
                        } else {
                            let slow = fb.fresh_label();
                            let done = fb.fresh_label();
                            self.emit_str_len_fast(fb, ctx.cx_local, obj_box, dst, slow);
                            fb.emit(Op::Jmp { target: done });
                            fb.emit_label(slow);
                            self.emit_prop_get_ic(fb, ctx, obj_box, *sid, dst);
                            fb.emit_label(done);
                        }
                    } else {
                        self.emit_prop_get_ic(fb, ctx, obj_box, *sid, dst);
                    }
                }
            }
            PropKey::Computed(kexpr) => {
                let saved_o = if super::expr_may_allocate(kexpr) {
                    Some(ctx.push_temp_roots(fb, &[lget(obj_box)]))
                } else {
                    None
                };
                let kv = self.emit_expr(fb, ctx, kexpr)?;
                let kbox = self.emit_box_jsval(fb, ctx, kv, kexpr)?;
                if let Some(s) = saved_o {
                    ctx.pop_temp_roots(fb, s);
                }

                let slow = fb.fresh_label();
                let done = fb.fresh_label();
                let idx_u32 = fb.add_local(Type::U32);
                self.emit_val_to_u32_index(fb, kbox, idx_u32, slow);
                self.emit_elem_get_fast(fb, ctx.cx_local, obj_box, idx_u32, dst, slow);
                fb.emit(Op::Jmp { target: done });

                fb.emit_label(slow);
                let saved = ctx.push_temp_roots(fb, &[lget(obj_box), lget(kbox)]);
                let fn_gp = self.mb.fn_get_prop();
                fb.emit(call_c_op(
                    fn_gp,
                    vec![
                        lget(ctx.cx_local),
                        lget(obj_box),
                        lget(kbox),
                        fb.frame_ptr(ctx.scratch_u64_off),
                    ],
                    Some(ctx.st_local),
                ));
                ctx.pop_temp_roots(fb, saved);
                fb.emit_check_status(ctx.st_local, ctx.err_target());
                fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
                self.emit_refresh_fast_buffers(fb, ctx);
                fb.emit_label(done);
            }
        }

        let dummy = Expr::const_undefined();
        self.emit_coerce_local(fb, ctx, dst, ValType::JsVal, res_ty, &dummy)
    }

    /// Zero-FFI inline IC fast path for property get, falling back to tachyon_prop_get_slow_raw.
    pub(super) fn emit_prop_get_ic(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        obj_box: u32,
        sid: StringId,
        dst_u64: u32,
    ) {
        let ic_gid = self.alloc_prop_ic();
        let sg = self.strings[sid.0 as usize];
        let slow = fb.fresh_label();
        let done = fb.fresh_label();

        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                is_tag_hi(lget(obj_box), TAG_OBJECT_HI),
                c_i32(0),
                Type::I32,
            ),
            target: slow,
        });
        let hv = fb.add_local(Type::Ptr);
        fb.emit(lset(hv, load_heap_view(lget(ctx.cx_local))));
        let oid = fb.add_local(Type::U32);
        fb.emit(lset(oid, conv(Type::U64, Type::U32, lget(obj_box))));
        let ic_ptr = fb.add_local(Type::Ptr);
        fb.emit(lset(ic_ptr, NExpr::ExternGlobalAddr(ic_gid)));
        let ic_epoch = load_u32(lget(ic_ptr), PROP_IC_EPOCH);
        let hv_epoch = load_u32(lget(hv), HV_SHAPE_EPOCH);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ne, ic_epoch, hv_epoch, Type::U32),
            target: slow,
        });
        let obj_len = load_u32(lget(hv), HV_OBJECTS_LEN);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(oid), obj_len, Type::U32),
            target: slow,
        });

        let objs_ptr = load(MemType::Ptr, lget(hv), HV_OBJECTS_PTR, 8);
        let hdr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            hdr,
            ptr_elem_u32(objs_ptr, lget(oid), u64::from(OBJ_HDR_SIZE)),
        ));
        let sh = fb.add_local(Type::U32);
        fb.emit(lset(sh, load_u32(lget(hdr), OBJ_HDR_SHAPE)));
        let idx = fb.add_local(Type::U32);
        fb.emit(lset(idx, bin(BinaryOp::And, lget(sh), c_u32(3), Type::U32)));
        let cached_sh = load_u32(
            ptr_elem_u32(ptr_add_const(lget(ic_ptr), PROP_IC_SHAPES), lget(idx), 4),
            0,
        );
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ne, cached_sh, lget(sh), Type::U32),
            target: slow,
        });
        let slot = fb.add_local(Type::U32);
        fb.emit(lset(
            slot,
            load_u32(
                ptr_elem_u32(ptr_add_const(lget(ic_ptr), PROP_IC_SLOTS), lget(idx), 4),
                0,
            ),
        ));
        let slog = fb.add_local(Type::U32);
        fb.emit(lset(slog, load_u8_u32(lget(hdr), OBJ_HDR_SLOTS_LOG)));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(slog), c_u32(0xFF), Type::U32),
            target: slow,
        });
        let cap = bin(BinaryOp::Shl, c_u32(1), lget(slog), Type::U32);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(slot), cap, Type::U32),
            target: slow,
        });
        let sstart = load_u32(lget(hdr), OBJ_HDR_SLOTS_START);
        let vals_ptr = load(MemType::Ptr, lget(hv), HV_VALUES_PTR, 8);
        let total_idx = bin(BinaryOp::Add, sstart, lget(slot), Type::U32);
        fb.emit(lset(
            dst_u64,
            load_u64(ptr_elem_u32(vals_ptr, total_idx, 8), 0),
        ));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(slow);
        let saved = ctx.push_temp_roots(fb, &[lget(obj_box)]);
        let fn_slow = self.mb.fn_prop_get_slow();
        fb.emit(call_c_op(
            fn_slow,
            vec![
                lget(ctx.cx_local),
                lget(obj_box),
                NExpr::ExternGlobalAddr(sg.bytes_gid),
                c_u64(sg.len),
                NExpr::ExternGlobalAddr(ic_gid),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit(lset(
            dst_u64,
            load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0),
        ));
        self.emit_refresh_fast_buffers(fb, ctx);
        fb.emit_label(done);
    }

    /// Cold fallback for `emit_known_slot_get_guard` miss: invokes `tachyon_prop_get_slow_raw`
    /// directly without duplicating a second inline IC probe on the slow path.
    fn emit_prop_get_slow_call(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        obj_box: u32,
        sid: StringId,
        dst_u64: u32,
    ) {
        let ic_gid = self.alloc_prop_ic();
        let sg = self.strings[sid.0 as usize];
        let saved = ctx.push_temp_roots(fb, &[lget(obj_box)]);
        let fn_slow = self.mb.fn_prop_get_slow();
        fb.emit(call_c_op(
            fn_slow,
            vec![
                lget(ctx.cx_local),
                lget(obj_box),
                NExpr::ExternGlobalAddr(sg.bytes_gid),
                c_u64(sg.len),
                NExpr::ExternGlobalAddr(ic_gid),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit(lset(
            dst_u64,
            load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0),
        ));
        self.emit_refresh_fast_buffers(fb, ctx);
    }

    fn emit_known_slot_get_guard(
        &self,
        fb: &mut FnBuilder,
        cx_local: u32,
        obj_box: u32,
        hint: ShapeSlotHint,
        dst_u64: u32,
        fail: njvm_ir::LabelId,
    ) {
        let sg = self.shapes[hint.shape.0 as usize];
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                is_tag_hi(lget(obj_box), TAG_OBJECT_HI),
                c_i32(0),
                Type::I32,
            ),
            target: fail,
        });
        let hv = fb.add_local(Type::Ptr);
        fb.emit(lset(hv, load_heap_view(lget(cx_local))));
        let oid = fb.add_local(Type::U32);
        fb.emit(lset(oid, conv(Type::U64, Type::U32, lget(obj_box))));
        let cached_ep = fb.add_local(Type::U32);
        fb.emit(lset(
            cached_ep,
            load_u32(NExpr::ExternGlobalAddr(sg.shape_epoch_gid), 0),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(cached_ep), c_u32(0), Type::U32),
            target: fail,
        });
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                lget(cached_ep),
                load_u32(lget(hv), HV_SHAPE_EPOCH),
                Type::U32,
            ),
            target: fail,
        });
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ge,
                lget(oid),
                load_u32(lget(hv), HV_OBJECTS_LEN),
                Type::U32,
            ),
            target: fail,
        });
        let objs_ptr = load(MemType::Ptr, lget(hv), HV_OBJECTS_PTR, 8);
        let hdr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            hdr,
            ptr_elem_u32(objs_ptr, lget(oid), u64::from(OBJ_HDR_SIZE)),
        ));
        let cached_sh = load_u32(NExpr::ExternGlobalAddr(sg.shape_cache_gid), 0);
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                load_u32(lget(hdr), OBJ_HDR_SHAPE),
                cached_sh,
                Type::U32,
            ),
            target: fail,
        });
        let slog = fb.add_local(Type::U32);
        fb.emit(lset(slog, load_u8_u32(lget(hdr), OBJ_HDR_SLOTS_LOG)));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(slog), c_u32(32), Type::U32),
            target: fail,
        });
        if hint.slot > 0 {
            let min_log = 32 - hint.slot.leading_zeros();
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Lt, lget(slog), c_u32(min_log), Type::U32),
                target: fail,
            });
        }
        let sstart = load_u32(lget(hdr), OBJ_HDR_SLOTS_START);
        let vals_ptr = load(MemType::Ptr, lget(hv), HV_VALUES_PTR, 8);
        let total_idx = if hint.slot == 0 {
            sstart
        } else {
            bin(BinaryOp::Add, sstart, c_u32(hint.slot), Type::U32)
        };
        fb.emit(lset(
            dst_u64,
            load_u64(ptr_elem_u32(vals_ptr, total_idx, 8), 0),
        ));
    }

    pub(super) fn emit_elem_get(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        container: &Expr,
        index: &Expr,
        typed: Option<TypedArrayKind>,
        res_ty: ValType,
    ) -> Result<u32, NjvmBackendError> {
        if let ExprKind::Local(lid) = container.kind
            && let Some(fa) = ctx.fast_arrays.get(&lid).cloned()
        {
            let idx_v = self.emit_expr(fb, ctx, index)?;
            let slow = fb.fresh_label();
            let done = fb.fresh_label();
            let idx_u32 = fb.add_local(Type::U32);
            self.emit_extract_u32_index(fb, ctx, idx_v, index.ty, idx_u32, slow);
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Eq,
                    conv(Type::Ptr, Type::U64, lget(fa.ptr_local)),
                    c_u64(0),
                    Type::U64,
                ),
                target: slow,
            });
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Ge, lget(idx_u32), lget(fa.len_local), Type::U32),
                target: slow,
            });

            if let Some(tk) = fa.typed {
                let dst = fb.add_local(super::abi::val_type_to_njvm(res_ty).unwrap_or(Type::F64));
                self.emit_typed_array_load(fb, ctx, fa.ptr_local, idx_u32, tk, res_ty, dst);
                fb.emit(Op::Jmp { target: done });

                fb.emit_label(slow);
                let cont_val = ctx.read_local(fb, lid);
                let cont_l = fb.add_local(Type::U64);
                fb.emit(lset(cont_l, cont_val));
                let idx_box = self.emit_box_jsval(fb, ctx, idx_v, index)?;
                let saved = ctx.push_temp_roots(fb, &[lget(cont_l), lget(idx_box)]);
                let fn_ge = self.mb.fn_get_elem();
                fb.emit(call_c_op(
                    fn_ge,
                    vec![
                        lget(ctx.cx_local),
                        lget(cont_l),
                        lget(idx_box),
                        fb.frame_ptr(ctx.scratch_u64_off),
                    ],
                    Some(ctx.st_local),
                ));
                ctx.pop_temp_roots(fb, saved);
                fb.emit_check_status(ctx.st_local, ctx.err_target());
                let raw = fb.add_local(Type::U64);
                fb.emit(lset(raw, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
                let dummy = Expr::const_undefined();
                let coerced =
                    self.emit_coerce_local(fb, ctx, raw, ValType::JsVal, res_ty, &dummy)?;
                fb.emit(lset(dst, lget(coerced)));
                self.emit_refresh_fast_buffers(fb, ctx);
                fb.emit_label(done);
                return Ok(dst);
            } else {
                let dst_u64 = fb.add_local(Type::U64);
                let v = fb.add_local(Type::U64);
                fb.emit(lset(
                    v,
                    load_u64(ptr_elem_u32(lget(fa.ptr_local), lget(idx_u32), 8), 0),
                ));
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Eq, lget(v), c_u64(VAL_EMPTY), Type::U64),
                    target: slow,
                });
                fb.emit(lset(dst_u64, lget(v)));
                fb.emit(Op::Jmp { target: done });

                fb.emit_label(slow);
                let cont_val = ctx.read_local(fb, lid);
                let cont_l = fb.add_local(Type::U64);
                fb.emit(lset(cont_l, cont_val));
                let idx_box = self.emit_box_jsval(fb, ctx, idx_v, index)?;
                let saved = ctx.push_temp_roots(fb, &[lget(cont_l), lget(idx_box)]);
                let fn_ge = self.mb.fn_get_elem();
                fb.emit(call_c_op(
                    fn_ge,
                    vec![
                        lget(ctx.cx_local),
                        lget(cont_l),
                        lget(idx_box),
                        fb.frame_ptr(ctx.scratch_u64_off),
                    ],
                    Some(ctx.st_local),
                ));
                ctx.pop_temp_roots(fb, saved);
                fb.emit_check_status(ctx.st_local, ctx.err_target());
                fb.emit(lset(
                    dst_u64,
                    load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0),
                ));
                self.emit_refresh_fast_buffers(fb, ctx);
                fb.emit_label(done);

                let dummy = Expr::const_undefined();
                return self.emit_coerce_local(fb, ctx, dst_u64, ValType::JsVal, res_ty, &dummy);
            }
        }

        let cont = self.emit_expr(fb, ctx, container)?;
        let cont_box = self.emit_box_jsval(fb, ctx, cont, container)?;
        let saved_c = if super::expr_may_allocate(index) {
            Some(ctx.push_temp_roots(fb, &[lget(cont_box)]))
        } else {
            None
        };
        let idx_v = self.emit_expr(fb, ctx, index)?;
        if let Some(s) = saved_c {
            ctx.pop_temp_roots(fb, s);
        }

        let dst_u64 = fb.add_local(Type::U64);
        fb.emit(lset(dst_u64, c_u64(VAL_UNDEFINED)));

        let slow = fb.fresh_label();
        let done = fb.fresh_label();
        if typed.is_none() {
            let idx_u32 = fb.add_local(Type::U32);
            self.emit_extract_u32_index(fb, ctx, idx_v, index.ty, idx_u32, slow);
            self.emit_elem_get_fast(fb, ctx.cx_local, cont_box, idx_u32, dst_u64, slow);
            fb.emit(Op::Jmp { target: done });
        }

        fb.emit_label(slow);
        let idx_box = self.emit_box_jsval(fb, ctx, idx_v, index)?;
        let saved = ctx.push_temp_roots(fb, &[lget(cont_box), lget(idx_box)]);
        let fn_ge = self.mb.fn_get_elem();
        fb.emit(call_c_op(
            fn_ge,
            vec![
                lget(ctx.cx_local),
                lget(cont_box),
                lget(idx_box),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit(lset(
            dst_u64,
            load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0),
        ));
        self.emit_refresh_fast_buffers(fb, ctx);
        fb.emit_label(done);

        let dummy = Expr::const_undefined();
        self.emit_coerce_local(fb, ctx, dst_u64, ValType::JsVal, res_ty, &dummy)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_typed_array_load(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        ptr_local: u32,
        idx_u32: u32,
        tk: TypedArrayKind,
        res_ty: ValType,
        dst: u32,
    ) {
        let dummy = Expr::const_undefined();
        let (raw_local, raw_ty) = match tk {
            TypedArrayKind::Int8 => {
                let l = fb.add_local(Type::I32);
                fb.emit(lset(
                    l,
                    conv(
                        Type::I8,
                        Type::I32,
                        load(
                            MemType::I8,
                            ptr_elem_u32(lget(ptr_local), lget(idx_u32), 1),
                            0,
                            1,
                        ),
                    ),
                ));
                (l, ValType::I32)
            }
            TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
                let l = fb.add_local(Type::I32);
                fb.emit(lset(
                    l,
                    conv(
                        Type::U8,
                        Type::I32,
                        load(
                            MemType::U8,
                            ptr_elem_u32(lget(ptr_local), lget(idx_u32), 1),
                            0,
                            1,
                        ),
                    ),
                ));
                (l, ValType::I32)
            }
            TypedArrayKind::Int16 => {
                let l = fb.add_local(Type::I32);
                fb.emit(lset(
                    l,
                    conv(
                        Type::I16,
                        Type::I32,
                        load(
                            MemType::I16,
                            ptr_elem_u32(lget(ptr_local), lget(idx_u32), 2),
                            0,
                            2,
                        ),
                    ),
                ));
                (l, ValType::I32)
            }
            TypedArrayKind::Uint16 => {
                let l = fb.add_local(Type::I32);
                fb.emit(lset(
                    l,
                    conv(
                        Type::U16,
                        Type::I32,
                        load(
                            MemType::U16,
                            ptr_elem_u32(lget(ptr_local), lget(idx_u32), 2),
                            0,
                            2,
                        ),
                    ),
                ));
                (l, ValType::I32)
            }
            TypedArrayKind::Int32 => {
                let l = fb.add_local(Type::I32);
                fb.emit(lset(
                    l,
                    load(
                        MemType::I32,
                        ptr_elem_u32(lget(ptr_local), lget(idx_u32), 4),
                        0,
                        4,
                    ),
                ));
                (l, ValType::I32)
            }
            TypedArrayKind::Uint32 => {
                let l = fb.add_local(Type::U32);
                fb.emit(lset(
                    l,
                    load_u32(ptr_elem_u32(lget(ptr_local), lget(idx_u32), 4), 0),
                ));
                (l, ValType::U32)
            }
            TypedArrayKind::Float32 => {
                let l = fb.add_local(Type::F64);
                fb.emit(lset(
                    l,
                    conv(
                        Type::F32,
                        Type::F64,
                        load(
                            MemType::F32,
                            ptr_elem_u32(lget(ptr_local), lget(idx_u32), 4),
                            0,
                            4,
                        ),
                    ),
                ));
                (l, ValType::F64)
            }
            TypedArrayKind::Float64 => {
                let l = fb.add_local(Type::F64);
                fb.emit(lset(
                    l,
                    load(
                        MemType::F64,
                        ptr_elem_u32(lget(ptr_local), lget(idx_u32), 8),
                        0,
                        8,
                    ),
                ));
                (l, ValType::F64)
            }
            TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => {
                let l = fb.add_local(Type::U64);
                fb.emit(lset(
                    l,
                    load_u64(ptr_elem_u32(lget(ptr_local), lget(idx_u32), 8), 0),
                ));
                (l, ValType::JsVal)
            }
        };
        let coerced = self
            .emit_coerce_local(fb, ctx, raw_local, raw_ty, res_ty, &dummy)
            .unwrap();
        fb.emit(lset(dst, lget(coerced)));
    }

    pub(super) fn emit_elem_get_fast(
        &self,
        fb: &mut FnBuilder,
        cx_local: u32,
        arr_u64: u32,
        idx_u32: u32,
        out_u64: u32,
        fail: njvm_ir::LabelId,
    ) {
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                is_tag_hi(lget(arr_u64), TAG_OBJECT_HI),
                c_i32(0),
                Type::I32,
            ),
            target: fail,
        });
        let hv = fb.add_local(Type::Ptr);
        fb.emit(lset(hv, load_heap_view(lget(cx_local))));
        let oid = fb.add_local(Type::U32);
        fb.emit(lset(oid, conv(Type::U64, Type::U32, lget(arr_u64))));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ge,
                lget(oid),
                load_u32(lget(hv), HV_OBJECTS_LEN),
                Type::U32,
            ),
            target: fail,
        });
        let objs_ptr = load(MemType::Ptr, lget(hv), HV_OBJECTS_PTR, 8);
        let hdr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            hdr,
            ptr_elem_u32(objs_ptr, lget(oid), u64::from(OBJ_HDR_SIZE)),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                load_u8_u32(lget(hdr), OBJ_HDR_KIND),
                c_u32(1),
                Type::U32,
            ),
            target: fail,
        });
        let flags = load_u8_u32(lget(hdr), OBJ_HDR_FLAGS);
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                bin(BinaryOp::And, flags, c_u32(0x40), Type::U32),
                c_u32(0),
                Type::U32,
            ),
            target: fail,
        });
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ge,
                lget(idx_u32),
                load_u32(lget(hdr), OBJ_HDR_PAYLOAD),
                Type::U32,
            ),
            target: fail,
        });
        let elog = fb.add_local(Type::U32);
        fb.emit(lset(elog, load_u8_u32(lget(hdr), OBJ_HDR_ELEMENTS_LOG)));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(elog), c_u32(0xFF), Type::U32),
            target: fail,
        });
        let cap = elem_cap_nonzero_expr(lget(elog));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(idx_u32), cap, Type::U32),
            target: fail,
        });
        let estart = load_u32(lget(hdr), OBJ_HDR_ELEMENTS_START);
        let vals_ptr = load(MemType::Ptr, lget(hv), HV_VALUES_PTR, 8);
        let v = fb.add_local(Type::U64);
        fb.emit(lset(
            v,
            load_u64(
                ptr_elem_u32(
                    vals_ptr,
                    bin(BinaryOp::Add, estart, lget(idx_u32), Type::U32),
                    8,
                ),
                0,
            ),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(v), c_u64(VAL_EMPTY), Type::U64),
            target: fail,
        });
        fb.emit(lset(out_u64, lget(v)));
    }

    pub(super) fn emit_str_len_fast(
        &self,
        fb: &mut FnBuilder,
        cx_local: u32,
        val_u64: u32,
        out_u64: u32,
        fail: njvm_ir::LabelId,
    ) {
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                is_tag_hi(lget(val_u64), TAG_STRING_HI),
                c_i32(0),
                Type::I32,
            ),
            target: fail,
        });
        let hv = fb.add_local(Type::Ptr);
        fb.emit(lset(hv, load_heap_view(lget(cx_local))));
        let sid = fb.add_local(Type::U32);
        fb.emit(lset(sid, conv(Type::U64, Type::U32, lget(val_u64))));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ge,
                lget(sid),
                load_u32(lget(hv), HV_STRINGS_LEN),
                Type::U32,
            ),
            target: fail,
        });
        let sptr = load(MemType::Ptr, lget(hv), HV_STRINGS_PTR, 8);
        let se = ptr_elem_u32(sptr, lget(sid), u64::from(STR_ENTRY_SIZE));
        let slen = load_u32(se, STR_ENTRY_LEN);
        fb.emit(lset(
            out_u64,
            bin(
                BinaryOp::Or,
                c_u64(TAG_INT32),
                conv(Type::U32, Type::U64, slen),
                Type::U64,
            ),
        ));
    }

    pub(super) fn emit_len_get(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        container: &Expr,
        res_ty: ValType,
    ) -> Result<u32, NjvmBackendError> {
        if let ExprKind::Local(lid) = container.kind
            && let Some(fa) = ctx.fast_arrays.get(&lid).cloned()
        {
            let slow = fb.fresh_label();
            let done = fb.fresh_label();
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Eq,
                    conv(Type::Ptr, Type::U64, lget(fa.ptr_local)),
                    c_u64(0),
                    Type::U64,
                ),
                target: slow,
            });
            let dst = fb.add_local(super::abi::val_type_to_njvm(res_ty).unwrap_or(Type::I32));
            let dummy = Expr::const_undefined();
            let c_len =
                self.emit_coerce_local(fb, ctx, fa.len_local, ValType::U32, res_ty, &dummy)?;
            fb.emit(lset(dst, lget(c_len)));
            fb.emit(Op::Jmp { target: done });

            fb.emit_label(slow);
            let cont_val = ctx.read_local(fb, lid);
            let cont_l = fb.add_local(Type::U64);
            fb.emit(lset(cont_l, cont_val));
            let saved = ctx.push_temp_roots(fb, &[lget(cont_l)]);
            let fn_lg = self.mb.fn_len_get();
            fb.emit(call_c_op(
                fn_lg,
                vec![
                    lget(ctx.cx_local),
                    lget(cont_l),
                    fb.frame_ptr(ctx.scratch_u64_off),
                ],
                Some(ctx.st_local),
            ));
            ctx.pop_temp_roots(fb, saved);
            fb.emit_check_status(ctx.st_local, ctx.err_target());
            let raw_len = fb.add_local(Type::U32);
            fb.emit(lset(
                raw_len,
                load_u32(fb.frame_ptr(ctx.scratch_u64_off), 0),
            ));
            let c2 = self.emit_coerce_local(fb, ctx, raw_len, ValType::U32, res_ty, &dummy)?;
            fb.emit(lset(dst, lget(c2)));
            fb.emit_label(done);
            return Ok(dst);
        }

        let cont = self.emit_expr(fb, ctx, container)?;
        let cont_box = self.emit_box_jsval(fb, ctx, cont, container)?;
        let dst_u64 = fb.add_local(Type::U64);
        let try_arr = fb.fresh_label();
        let slow = fb.fresh_label();
        let done = fb.fresh_label();

        self.emit_str_len_fast(fb, ctx.cx_local, cont_box, dst_u64, try_arr);
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(try_arr);
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                is_tag_hi(lget(cont_box), TAG_OBJECT_HI),
                c_i32(0),
                Type::I32,
            ),
            target: slow,
        });
        let hv = fb.add_local(Type::Ptr);
        fb.emit(lset(hv, load_heap_view(lget(ctx.cx_local))));
        let oid = fb.add_local(Type::U32);
        fb.emit(lset(oid, conv(Type::U64, Type::U32, lget(cont_box))));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ge,
                lget(oid),
                load_u32(lget(hv), HV_OBJECTS_LEN),
                Type::U32,
            ),
            target: slow,
        });
        let objs_ptr = load(MemType::Ptr, lget(hv), HV_OBJECTS_PTR, 8);
        let hdr = ptr_elem_u32(objs_ptr, lget(oid), u64::from(OBJ_HDR_SIZE));
        let hdr_l = fb.add_local(Type::Ptr);
        fb.emit(lset(hdr_l, hdr));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                load_u8_u32(lget(hdr_l), OBJ_HDR_KIND),
                c_u32(1),
                Type::U32,
            ),
            target: slow,
        });
        let alen = fb.add_local(Type::U32);
        fb.emit(lset(alen, load_u32(lget(hdr_l), OBJ_HDR_PAYLOAD)));
        fb.emit(lset(dst_u64, super::ir_helpers::box_u32_expr(lget(alen))));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(slow);
        let saved = ctx.push_temp_roots(fb, &[lget(cont_box)]);
        let fn_lg = self.mb.fn_len_get();
        fb.emit(call_c_op(
            fn_lg,
            vec![
                lget(ctx.cx_local),
                lget(cont_box),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        let raw_len = fb.add_local(Type::U32);
        fb.emit(lset(
            raw_len,
            load_u32(fb.frame_ptr(ctx.scratch_u64_off), 0),
        ));
        fb.emit(lset(
            dst_u64,
            super::ir_helpers::box_u32_expr(lget(raw_len)),
        ));
        self.emit_refresh_fast_buffers(fb, ctx);
        fb.emit_label(done);

        let dummy = Expr::const_undefined();
        self.emit_coerce_local(fb, ctx, dst_u64, ValType::JsVal, res_ty, &dummy)
    }

    pub(super) fn emit_array_push1(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        array: &Expr,
        value: &Expr,
    ) -> Result<u32, NjvmBackendError> {
        let r = self.emit_expr(fb, ctx, array)?;
        let rbox = self.emit_box_jsval(fb, ctx, r, array)?;
        let saved_r = ctx.push_temp_roots(fb, &[lget(rbox)]);
        let a = self.emit_expr(fb, ctx, value)?;
        let abox = self.emit_box_jsval(fb, ctx, a, value)?;
        ctx.pop_temp_roots(fb, saved_r);

        let dst = fb.add_local(Type::U64);
        let slow = fb.fresh_label();
        let done = fb.fresh_label();

        self.emit_array_push1_fast(fb, ctx.cx_local, rbox, abox, Some(dst), slow);
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(slow);
        let saved = ctx.push_temp_roots(fb, &[lget(rbox), lget(abox)]);
        let fn_p1 = self.mb.fn_array_push1();
        fb.emit(call_c_op(
            fn_p1,
            vec![
                lget(ctx.cx_local),
                lget(rbox),
                lget(abox),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        self.emit_refresh_fast_buffers(fb, ctx);
        fb.emit_label(done);
        Ok(dst)
    }

    pub(super) fn emit_array_push1_fast(
        &self,
        fb: &mut FnBuilder,
        cx_local: u32,
        arr_u64: u32,
        val_u64: u32,
        out_u64: Option<u32>,
        fail: njvm_ir::LabelId,
    ) {
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                is_tag_hi(lget(arr_u64), TAG_OBJECT_HI),
                c_i32(0),
                Type::I32,
            ),
            target: fail,
        });
        let hv = fb.add_local(Type::Ptr);
        fb.emit(lset(hv, load_heap_view(lget(cx_local))));
        let oid = fb.add_local(Type::U32);
        fb.emit(lset(oid, conv(Type::U64, Type::U32, lget(arr_u64))));
        let def_sh = fb.add_local(Type::U32);
        fb.emit(lset(def_sh, load_u32(lget(hv), HV_DEFAULT_ARRAY_SHAPE)));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(def_sh), c_u32(SHAPE_NONE), Type::U32),
            target: fail,
        });
        let obj_len = fb.add_local(Type::U32);
        fb.emit(lset(obj_len, load_u32(lget(hv), HV_OBJECTS_LEN)));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(oid), lget(obj_len), Type::U32),
            target: fail,
        });
        let objs_ptr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            objs_ptr,
            load(MemType::Ptr, lget(hv), HV_OBJECTS_PTR, 8),
        ));
        let hdr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            hdr,
            ptr_elem_u32(lget(objs_ptr), lget(oid), u64::from(OBJ_HDR_SIZE)),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                load_u32(lget(hdr), OBJ_HDR_SHAPE),
                lget(def_sh),
                Type::U32,
            ),
            target: fail,
        });
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                load_u8_u32(lget(hdr), OBJ_HDR_KIND),
                c_u32(1),
                Type::U32,
            ),
            target: fail,
        });
        let flags = fb.add_local(Type::U32);
        fb.emit(lset(flags, load_u8_u32(lget(hdr), OBJ_HDR_FLAGS)));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                bin(BinaryOp::And, lget(flags), c_u32(0x01), Type::U32),
                c_u32(0),
                Type::U32,
            ),
            target: fail,
        });
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                bin(BinaryOp::And, lget(flags), c_u32(0xC0), Type::U32),
                c_u32(0),
                Type::U32,
            ),
            target: fail,
        });
        let len = fb.add_local(Type::U32);
        fb.emit(lset(len, load_u32(lget(hdr), OBJ_HDR_PAYLOAD)));
        let elog = fb.add_local(Type::U32);
        fb.emit(lset(elog, load_u8_u32(lget(hdr), OBJ_HDR_ELEMENTS_LOG)));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(elog), c_u32(0xFF), Type::U32),
            target: fail,
        });
        let cap = elem_cap_nonzero_expr(lget(elog));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(len), cap, Type::U32),
            target: fail,
        });
        let proto_id = fb.add_local(Type::U32);
        fb.emit(lset(proto_id, load_u32(lget(hv), HV_ARRAY_PROTO_ID)));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(proto_id), lget(obj_len), Type::U32),
            target: fail,
        });
        let phdr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            phdr,
            ptr_elem_u32(lget(objs_ptr), lget(proto_id), u64::from(OBJ_HDR_SIZE)),
        ));
        let pslog = fb.add_local(Type::U32);
        fb.emit(lset(pslog, load_u8_u32(lget(phdr), OBJ_HDR_SLOTS_LOG)));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(pslog), c_u32(0xFF), Type::U32),
            target: fail,
        });
        let push_slot = fb.add_local(Type::U32);
        fb.emit(lset(push_slot, load_u32(lget(hv), HV_ARRAY_PUSH_SLOT)));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ge,
                lget(push_slot),
                bin(BinaryOp::Shl, c_u32(1), lget(pslog), Type::U32),
                Type::U32,
            ),
            target: fail,
        });
        let vals_ptr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            vals_ptr,
            load(MemType::Ptr, lget(hv), HV_VALUES_PTR, 8),
        ));
        let pstart = load_u32(lget(phdr), OBJ_HDR_SLOTS_START);
        let proto_push = load_u64(
            ptr_elem_u32(
                lget(vals_ptr),
                bin(BinaryOp::Add, pstart, lget(push_slot), Type::U32),
                8,
            ),
            0,
        );
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                proto_push,
                load_u64(lget(hv), HV_ARRAY_PUSH_FN),
                Type::U64,
            ),
            target: fail,
        });
        let estart = load_u32(lget(hdr), OBJ_HDR_ELEMENTS_START);
        fb.emit(store(
            MemType::I64,
            ptr_elem_u32(
                lget(vals_ptr),
                bin(BinaryOp::Add, estart, lget(len), Type::U32),
                8,
            ),
            lget(val_u64),
            0,
            8,
        ));
        let nlen = fb.add_local(Type::U32);
        fb.emit(lset(
            nlen,
            bin(BinaryOp::Add, lget(len), c_u32(1), Type::U32),
        ));
        fb.emit(store(
            MemType::I32,
            lget(hdr),
            lget(nlen),
            OBJ_HDR_PAYLOAD,
            4,
        ));
        if let Some(dst) = out_u64 {
            fb.emit(lset(dst, super::ir_helpers::box_u32_expr(lget(nlen))));
        }
    }

    pub(super) fn emit_str_char_code_at(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        string: &Expr,
        index: &Expr,
    ) -> Result<u32, NjvmBackendError> {
        let r = self.emit_expr(fb, ctx, string)?;
        let rbox = self.emit_box_jsval(fb, ctx, r, string)?;
        let saved_r = ctx.push_temp_roots(fb, &[lget(rbox)]);
        let a = self.emit_expr(fb, ctx, index)?;
        let abox = self.emit_box_jsval(fb, ctx, a, index)?;
        ctx.pop_temp_roots(fb, saved_r);

        let dst = fb.add_local(Type::U64);
        let slow = fb.fresh_label();
        let done = fb.fresh_label();

        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                is_tag_hi(lget(rbox), TAG_STRING_HI),
                c_i32(0),
                Type::I32,
            ),
            target: slow,
        });
        let pos = fb.add_local(Type::I32);
        let pos_ok = fb.fresh_label();
        let try_f64 = fb.fresh_label();
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                bin(BinaryOp::Shr, lget(abox), c_u64(48), Type::U64),
                c_u64(TAG_INT32_HI),
                Type::U64,
            ),
            target: try_f64,
        });
        fb.emit(lset(pos, conv(Type::U64, Type::I32, lget(abox))));
        fb.emit(Op::Jmp { target: pos_ok });
        fb.emit_label(try_f64);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(abox), c_u64(BOXED_MIN), Type::U64),
            target: slow,
        });
        let d = fb.add_local(Type::F64);
        fb.emit(lset(d, raw_double_expr(lget(abox))));
        fb.emit(lset(pos, conv(Type::F64, Type::I32, lget(d))));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                conv(Type::I32, Type::F64, lget(pos)),
                lget(d),
                Type::F64,
            ),
            target: slow,
        });
        fb.emit_label(pos_ok);

        let hv = fb.add_local(Type::Ptr);
        fb.emit(lset(hv, load_heap_view(lget(ctx.cx_local))));
        let sid = fb.add_local(Type::U32);
        fb.emit(lset(sid, conv(Type::U64, Type::U32, lget(rbox))));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ge,
                lget(sid),
                load_u32(lget(hv), HV_STRINGS_LEN),
                Type::U32,
            ),
            target: slow,
        });
        let proto_id = fb.add_local(Type::U32);
        fb.emit(lset(proto_id, load_u32(lget(hv), HV_STR_PROTO_ID)));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ge,
                lget(proto_id),
                load_u32(lget(hv), HV_OBJECTS_LEN),
                Type::U32,
            ),
            target: slow,
        });
        let objs_ptr = load(MemType::Ptr, lget(hv), HV_OBJECTS_PTR, 8);
        let phdr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            phdr,
            ptr_elem_u32(objs_ptr, lget(proto_id), u64::from(OBJ_HDR_SIZE)),
        ));
        let pslog = fb.add_local(Type::U32);
        fb.emit(lset(pslog, load_u8_u32(lget(phdr), OBJ_HDR_SLOTS_LOG)));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(pslog), c_u32(0xFF), Type::U32),
            target: slow,
        });
        let cc_slot = fb.add_local(Type::U32);
        fb.emit(lset(cc_slot, load_u32(lget(hv), HV_STR_CHAR_CODE_AT_SLOT)));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ge,
                lget(cc_slot),
                bin(BinaryOp::Shl, c_u32(1), lget(pslog), Type::U32),
                Type::U32,
            ),
            target: slow,
        });
        let vals_ptr = load(MemType::Ptr, lget(hv), HV_VALUES_PTR, 8);
        let pstart = load_u32(lget(phdr), OBJ_HDR_SLOTS_START);
        let proto_cc = load_u64(
            ptr_elem_u32(
                vals_ptr,
                bin(BinaryOp::Add, pstart, lget(cc_slot), Type::U32),
                8,
            ),
            0,
        );
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                proto_cc,
                load_u64(lget(hv), HV_STR_CHAR_CODE_AT_FN),
                Type::U64,
            ),
            target: slow,
        });

        let sptr = load(MemType::Ptr, lget(hv), HV_STRINGS_PTR, 8);
        let se = fb.add_local(Type::Ptr);
        fb.emit(lset(
            se,
            ptr_elem_u32(sptr, lget(sid), u64::from(STR_ENTRY_SIZE)),
        ));
        let is_inl = load_u8_u32(lget(se), STR_ENTRY_IS_INLINE);
        let bptr = fb.add_local(Type::Ptr);
        let use_heap = fb.fresh_label();
        let got_bptr = fb.fresh_label();
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, is_inl, c_u32(0), Type::U32),
            target: use_heap,
        });
        fb.emit(lset(bptr, ptr_add_const(lget(se), STR_ENTRY_INLINE_BYTES)));
        fb.emit(Op::Jmp { target: got_bptr });
        fb.emit_label(use_heap);
        fb.emit(lset(
            bptr,
            load(MemType::Ptr, lget(se), STR_ENTRY_BYTES_PTR, 8),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                conv(Type::Ptr, Type::U64, lget(bptr)),
                c_u64(0),
                Type::U64,
            ),
            target: slow,
        });
        fb.emit_label(got_bptr);

        let slen = load_u32(lget(se), STR_ENTRY_LEN);
        let oob = fb.fresh_label();
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Lt, lget(pos), c_i32(0), Type::I32),
            target: oob,
        });
        let upos = conv(Type::I32, Type::U32, lget(pos));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, upos.clone(), slen, Type::U32),
            target: oob,
        });
        let ch = load_u8_u32(ptr_add_u64(lget(bptr), conv(Type::U32, Type::U64, upos)), 0);
        fb.emit(lset(
            dst,
            bin(
                BinaryOp::Or,
                c_u64(TAG_INT32),
                conv(Type::U32, Type::U64, ch),
                Type::U64,
            ),
        ));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(oob);
        fb.emit(lset(dst, c_u64(CANON_NAN_BITS)));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(slow);
        let saved = ctx.push_temp_roots(fb, &[lget(rbox), lget(abox)]);
        let fn_cca = self.mb.fn_str_char_code_at();
        fb.emit(call_c_op(
            fn_cca,
            vec![
                lget(ctx.cx_local),
                lget(rbox),
                lget(abox),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        self.emit_refresh_fast_buffers(fb, ctx);
        fb.emit_label(done);
        Ok(dst)
    }
}
