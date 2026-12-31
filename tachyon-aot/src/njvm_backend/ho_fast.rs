//! Shape-guarded direct-buffer fast loops for `ArrayFilterMapReduce`, `ArrayFilterLen`,
//! and `ArrayHoCall` (`map` / `forEach`) in `NjvmBackend`.
//!
//! Hoists `AotHeapView`, shape epoch/id, object header table, value slab pointer, and
//! dense array element buffers ONCE before the loop so every element performs a single
//! shape check and direct unboxed register arithmetic, with exact mid-loop fallback to
//! the generic loop at the current index `mi` on any guard miss.

use std::collections::{HashMap, HashSet};

use njvm_ir::{BinaryOp, Expr as NExpr, LabelId as NLabelId, MemType, Op, Type};

use crate::ir::{
    BinOp, ConstLit, ConvertOp, Expr, ExprKind, FuncId, LocalId, PropKey, ShapeDescId, Stmt,
    StmtKind, UnOp,
};
use crate::module::{AotModule, FunctionLowering};

use super::abi::{
    HV_OBJECTS_LEN, HV_OBJECTS_PTR, HV_SHAPE_EPOCH, HV_VALUES_PTR, OBJ_HDR_SHAPE, OBJ_HDR_SIZE,
    OBJ_HDR_SLOTS_LOG, OBJ_HDR_SLOTS_START, TAG_OBJECT_HI,
};
use super::ir_helpers::{
    FnBuilder, bin, c_f64, c_i32, c_u32, c_u64, call_c_op, conv, is_tag_hi, lget, load,
    load_heap_view, load_u8_u32, load_u32, load_u64, lset, ptr_elem_u32, store,
};
use super::loop_versioning::emit_unbox_num_or_fail;
use super::{FnCtx, NjvmEmitter};

/// Checks that `expr` only reads numeric constants, `param` properties with the same `ShapeDescId`,
/// and pure numeric arithmetic/comparisons (no calls, no allocations, no side effects).
fn check_shape_expr(
    e: &Expr,
    param: LocalId,
    shape: &mut Option<ShapeDescId>,
    slots: &mut HashSet<u32>,
    allow_cmp: bool,
) -> bool {
    match &e.kind {
        ExprKind::Const(ConstLit::I32(_) | ConstLit::U32(_) | ConstLit::F64(_)) => true,
        ExprKind::PropGet {
            object,
            key: PropKey::Named(_),
            shape_hint: Some(hint),
            ..
        } if matches!(object.kind, ExprKind::Local(l) if l == param) => {
            match *shape {
                None => *shape = Some(hint.shape),
                Some(prev) if prev != hint.shape => return false,
                _ => {}
            }
            slots.insert(hint.slot);
            true
        }
        ExprKind::Convert {
            op:
                ConvertOp::I32ToF64
                | ConvertOp::U32ToF64
                | ConvertOp::BoxF64
                | ConvertOp::BoxI32
                | ConvertOp::BoxU32
                | ConvertOp::BoxBool
                | ConvertOp::UnboxF64,
            arg,
        } => check_shape_expr(arg, param, shape, slots, allow_cmp),
        ExprKind::Unary {
            op: UnOp::Neg | UnOp::JsToNumber,
            arg,
            ..
        } => check_shape_expr(arg, param, shape, slots, allow_cmp),
        ExprKind::Binary { op, lhs, rhs, .. } => {
            let arith = matches!(
                op,
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::JsAdd
            );
            let cmp = allow_cmp
                && matches!(
                    op,
                    BinOp::Eq
                        | BinOp::Ne
                        | BinOp::Lt
                        | BinOp::Le
                        | BinOp::Gt
                        | BinOp::Ge
                        | BinOp::JsEq
                        | BinOp::JsStrictEq
                        | BinOp::JsLt
                        | BinOp::JsLe
                        | BinOp::JsGt
                        | BinOp::JsGe
                );
            (arith || cmp)
                && check_shape_expr(lhs, param, shape, slots, false)
                && check_shape_expr(rhs, param, shape, slots, false)
        }
        _ => false,
    }
}

/// Extracts a single-return expression from a compiled callback taking 1 param `(e)`.
fn extract_single_return(module: &AotModule, fid: FuncId) -> Option<(LocalId, Expr)> {
    let f = module.functions.get(fid.0 as usize)?;
    if f.params.is_empty() || !f.upvalues.is_empty() {
        return None;
    }
    let FunctionLowering::Compiled { body, .. } = &f.lowering else {
        return None;
    };
    match body.as_slice() {
        [
            Stmt {
                kind: StmtKind::Return { value: Some(e) },
                ..
            },
            ..,
        ] => Some((f.params[0], e.clone())),
        _ => None,
    }
}

/// Recognizes a pure 2-param numeric binary reducer `(a, v) => a + v` (or `-`, `*`).
fn match_binary_reducer(module: &AotModule, fid: FuncId) -> Option<BinaryOp> {
    let f = module.functions.get(fid.0 as usize)?;
    if f.params.len() < 2 || !f.upvalues.is_empty() {
        return None;
    }
    let FunctionLowering::Compiled { body, .. } = &f.lowering else {
        return None;
    };
    let [
        Stmt {
            kind: StmtKind::Return { value: Some(e) },
            ..
        },
        ..,
    ] = body.as_slice()
    else {
        return None;
    };
    fn strip_conv(e: &Expr) -> &Expr {
        match &e.kind {
            ExprKind::Convert {
                op: ConvertOp::BoxF64 | ConvertOp::UnboxF64,
                arg,
            } => strip_conv(arg),
            ExprKind::Unary {
                op: UnOp::JsToNumber,
                arg,
                ..
            } => strip_conv(arg),
            _ => e,
        }
    }
    let ExprKind::Binary { op, lhs, rhs, .. } = &strip_conv(e).kind else {
        return None;
    };
    let nop = match op {
        BinOp::Add | BinOp::JsAdd => BinaryOp::Add,
        BinOp::Sub => BinaryOp::Sub,
        BinOp::Mul => BinaryOp::Mul,
        _ => return None,
    };
    let a = f.params[0];
    let v = f.params[1];
    let l_ok = matches!(strip_conv(lhs).kind, ExprKind::Local(l) if l == a);
    let r_ok = matches!(strip_conv(rhs).kind, ExprKind::Local(l) if l == v);
    (l_ok && r_ok).then_some(nop)
}

/// Emits a shape-guarded numeric expression using pre-loaded slot F64 values.
fn emit_shape_f64_expr(fb: &mut FnBuilder, e: &Expr, slot_f64: &HashMap<u32, u32>) -> u32 {
    match &e.kind {
        ExprKind::Const(ConstLit::I32(v)) => {
            let l = fb.add_local(Type::F64);
            fb.emit(lset(l, c_f64(f64::from(*v))));
            l
        }
        ExprKind::Const(ConstLit::U32(v)) => {
            let l = fb.add_local(Type::F64);
            fb.emit(lset(l, c_f64(f64::from(*v))));
            l
        }
        ExprKind::Const(ConstLit::F64(v)) => {
            let l = fb.add_local(Type::F64);
            fb.emit(lset(l, c_f64(*v)));
            l
        }
        ExprKind::PropGet {
            shape_hint: Some(hint),
            ..
        } => slot_f64[&hint.slot],
        ExprKind::Convert { arg, .. } => emit_shape_f64_expr(fb, arg, slot_f64),
        ExprKind::Unary { op, arg, .. } => {
            let a = emit_shape_f64_expr(fb, arg, slot_f64);
            if *op == UnOp::Neg {
                let out = fb.add_local(Type::F64);
                fb.emit(lset(
                    out,
                    NExpr::Unary {
                        op: njvm_ir::UnaryOp::Neg,
                        val: Box::new(lget(a)),
                        ty: Type::F64,
                    },
                ));
                out
            } else {
                a
            }
        }
        ExprKind::Binary { op, lhs, rhs, .. } => {
            let l = emit_shape_f64_expr(fb, lhs, slot_f64);
            let r = emit_shape_f64_expr(fb, rhs, slot_f64);
            let nop = match op {
                BinOp::Add | BinOp::JsAdd => BinaryOp::Add,
                BinOp::Sub => BinaryOp::Sub,
                BinOp::Mul => BinaryOp::Mul,
                BinOp::Div => BinaryOp::Div,
                _ => unreachable!(),
            };
            let out = fb.add_local(Type::F64);
            fb.emit(lset(out, bin(nop, lget(l), lget(r), Type::F64)));
            out
        }
        _ => unreachable!(),
    }
}

/// Emits a boolean predicate over pre-loaded slot F64 values, returning an I32 (0 or 1).
fn emit_shape_cond_i32(fb: &mut FnBuilder, mut e: &Expr, slot_f64: &HashMap<u32, u32>) -> u32 {
    while let ExprKind::Convert {
        op: ConvertOp::BoxBool | ConvertOp::BoxI32 | ConvertOp::BoxF64 | ConvertOp::UnboxF64,
        arg,
    } = &e.kind
    {
        e = arg;
    }
    let ExprKind::Binary { op, lhs, rhs, .. } = &e.kind else {
        // Truthy numeric: val != 0.0
        let v = emit_shape_f64_expr(fb, e, slot_f64);
        let out = fb.add_local(Type::I32);
        fb.emit(lset(out, bin(BinaryOp::Ne, lget(v), c_f64(0.0), Type::F64)));
        return out;
    };
    let nop = match op {
        BinOp::Eq | BinOp::JsEq | BinOp::JsStrictEq => Some(BinaryOp::Eq),
        BinOp::Ne => Some(BinaryOp::Ne),
        BinOp::Lt | BinOp::JsLt => Some(BinaryOp::Lt),
        BinOp::Le | BinOp::JsLe => Some(BinaryOp::Le),
        BinOp::Gt | BinOp::JsGt => Some(BinaryOp::Gt),
        BinOp::Ge | BinOp::JsGe => Some(BinaryOp::Ge),
        _ => None,
    };
    let out = fb.add_local(Type::I32);
    if let Some(cmp_op) = nop {
        let l = emit_shape_f64_expr(fb, lhs, slot_f64);
        let r = emit_shape_f64_expr(fb, rhs, slot_f64);
        fb.emit(lset(out, bin(cmp_op, lget(l), lget(r), Type::F64)));
    } else {
        let v = emit_shape_f64_expr(fb, e, slot_f64);
        fb.emit(lset(out, bin(BinaryOp::Ne, lget(v), c_f64(0.0), Type::F64)));
    }
    out
}

/// Hoisted heap + shape metadata checked ONCE before the array-HO loop.
struct HoistedShapeEnv {
    objs_ptr: u32,
    objs_len: u32,
    vals_ptr: u32,
    cached_sh: u32,
    min_log: u32,
}

impl<'a> NjvmEmitter<'a> {
    fn emit_hoist_shape_env(
        &self,
        fb: &mut FnBuilder,
        cx_local: u32,
        shape: ShapeDescId,
        max_slot: u32,
        fail: NLabelId,
    ) -> HoistedShapeEnv {
        let sg = self.shapes[shape.0 as usize];
        let hv = fb.add_local(Type::Ptr);
        fb.emit(lset(hv, load_heap_view(lget(cx_local))));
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
        let cached_sh = fb.add_local(Type::U32);
        fb.emit(lset(
            cached_sh,
            load_u32(NExpr::ExternGlobalAddr(sg.shape_cache_gid), 0),
        ));
        let objs_ptr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            objs_ptr,
            load(MemType::Ptr, lget(hv), HV_OBJECTS_PTR, 8),
        ));
        let objs_len = fb.add_local(Type::U32);
        fb.emit(lset(objs_len, load_u32(lget(hv), HV_OBJECTS_LEN)));
        let vals_ptr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            vals_ptr,
            load(MemType::Ptr, lget(hv), HV_VALUES_PTR, 8),
        ));
        let min_log = if max_slot == 0 {
            0
        } else {
            32 - max_slot.leading_zeros()
        };
        HoistedShapeEnv {
            objs_ptr,
            objs_len,
            vals_ptr,
            cached_sh,
            min_log,
        }
    }

    /// Checks that `mel` is an object of `senv.cached_sh` and loads each slot in `sorted_slots`
    /// as an unboxed `F64` into the returned map, jumping to `fail` on any guard miss.
    fn emit_load_elem_shape_slots(
        &self,
        fb: &mut FnBuilder,
        mel: u32,
        senv: &HoistedShapeEnv,
        sorted_slots: &[u32],
        fail: NLabelId,
    ) -> HashMap<u32, u32> {
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                is_tag_hi(lget(mel), TAG_OBJECT_HI),
                c_i32(0),
                Type::I32,
            ),
            target: fail,
        });
        let oid = fb.add_local(Type::U32);
        fb.emit(lset(oid, conv(Type::U64, Type::U32, lget(mel))));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(oid), lget(senv.objs_len), Type::U32),
            target: fail,
        });
        let hdr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            hdr,
            ptr_elem_u32(lget(senv.objs_ptr), lget(oid), u64::from(OBJ_HDR_SIZE)),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                load_u32(lget(hdr), OBJ_HDR_SHAPE),
                lget(senv.cached_sh),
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
        if senv.min_log > 0 {
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Lt, lget(slog), c_u32(senv.min_log), Type::U32),
                target: fail,
            });
        }
        let sstart = fb.add_local(Type::U32);
        fb.emit(lset(sstart, load_u32(lget(hdr), OBJ_HDR_SLOTS_START)));
        let slot_base = fb.add_local(Type::Ptr);
        fb.emit(lset(
            slot_base,
            ptr_elem_u32(lget(senv.vals_ptr), lget(sstart), 8),
        ));
        let mut out = HashMap::with_capacity(sorted_slots.len());
        for &slot in sorted_slots {
            let fl = fb.add_local(Type::F64);
            emit_unbox_num_or_fail(fb, load_u64(lget(slot_base), slot * 8), fl, fail);
            out.insert(slot, fl);
        }
        out
    }

    /// Fast loop for `arr.filter(f).map(m).reduce(r, init)` over uniform-shape object arrays.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_emit_fast_fmr(
        &self,
        fb: &mut FnBuilder,
        ctx: &FnCtx<'a>,
        mbuf_off: u32,
        mlen: u32,
        ibox: u32,
        acc_slot_off: u32,
        acc_root_idx: u32,
        mi: u32,
        filter_cb: FuncId,
        map_cb: FuncId,
        reduce_cb: FuncId,
        loop_exit: NLabelId,
    ) -> bool {
        let Some((fp, fe)) = extract_single_return(self.aot_module, filter_cb) else {
            return false;
        };
        let Some((mp, me)) = extract_single_return(self.aot_module, map_cb) else {
            return false;
        };
        let Some(red_op) = match_binary_reducer(self.aot_module, reduce_cb) else {
            return false;
        };
        let mut shape = None;
        let mut slots = HashSet::new();
        if !check_shape_expr(&fe, fp, &mut shape, &mut slots, true)
            || !check_shape_expr(&me, mp, &mut shape, &mut slots, false)
        {
            return false;
        }
        let Some(shape) = shape else { return false };
        if slots.is_empty() {
            return false;
        }
        let mut sorted_slots: Vec<u32> = slots.into_iter().collect();
        sorted_slots.sort_unstable();
        let max_slot = *sorted_slots.last().unwrap();

        let fallback_entry = fb.fresh_label();
        let fallback_sync = fb.fresh_label();
        let fast_head = fb.fresh_label();
        let fast_next = fb.fresh_label();
        let fast_done = fb.fresh_label();

        let acc_f = fb.add_local(Type::F64);
        emit_unbox_num_or_fail(fb, lget(ibox), acc_f, fallback_entry);
        let mbuf = fb.add_local(Type::Ptr);
        fb.emit(lset(mbuf, load(MemType::Ptr, fb.frame_ptr(mbuf_off), 0, 8)));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                conv(Type::Ptr, Type::U64, lget(mbuf)),
                c_u64(0),
                Type::U64,
            ),
            target: fallback_entry,
        });
        let senv = self.emit_hoist_shape_env(fb, ctx.cx_local, shape, max_slot, fallback_entry);

        fb.emit_label(fast_head);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(mi), lget(mlen), Type::U32),
            target: fast_done,
        });
        let mel = fb.add_local(Type::U64);
        fb.emit(lset(
            mel,
            load_u64(ptr_elem_u32(lget(mbuf), lget(mi), 8), 0),
        ));
        let slot_f64 =
            self.emit_load_elem_shape_slots(fb, mel, &senv, &sorted_slots, fallback_sync);
        let cond_i32 = emit_shape_cond_i32(fb, &fe, &slot_f64);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(cond_i32), c_i32(0), Type::I32),
            target: fast_next,
        });
        let mapped_f = emit_shape_f64_expr(fb, &me, &slot_f64);
        fb.emit(lset(
            acc_f,
            bin(red_op, lget(acc_f), lget(mapped_f), Type::F64),
        ));
        fb.emit_label(fast_next);
        fb.emit(lset(mi, bin(BinaryOp::Add, lget(mi), c_u32(1), Type::U32)));
        fb.emit(Op::Jmp { target: fast_head });

        fb.emit_label(fast_done);
        let boxed_done = fb.add_local(Type::U64);
        fb.emit_box_f64_into(lget(acc_f), boxed_done);
        fb.emit(store(
            MemType::I64,
            fb.frame_ptr(acc_slot_off),
            lget(boxed_done),
            0,
            8,
        ));
        fb.emit(Op::Jmp { target: loop_exit });

        fb.emit_label(fallback_sync);
        let boxed_fb = fb.add_local(Type::U64);
        fb.emit_box_f64_into(lget(acc_f), boxed_fb);
        fb.emit(store(
            MemType::I64,
            fb.frame_ptr(acc_slot_off),
            lget(boxed_fb),
            0,
            8,
        ));
        if let Some(slots_off) = ctx.root_slots_off {
            fb.emit(store(
                MemType::I64,
                fb.frame_ptr(slots_off + acc_root_idx * 8),
                lget(boxed_fb),
                0,
                8,
            ));
        }
        fb.emit_label(fallback_entry);
        true
    }

    /// Fast loop for `arr.filter(f).length` over uniform-shape object arrays.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_emit_fast_filter_len(
        &self,
        fb: &mut FnBuilder,
        ctx: &FnCtx<'a>,
        mbuf_off: u32,
        mlen: u32,
        mi: u32,
        dst_count: u32,
        filter_cb: FuncId,
        loop_exit: NLabelId,
    ) -> bool {
        let Some((fp, fe)) = extract_single_return(self.aot_module, filter_cb) else {
            return false;
        };
        let mut shape = None;
        let mut slots = HashSet::new();
        if !check_shape_expr(&fe, fp, &mut shape, &mut slots, true) {
            return false;
        }
        let Some(shape) = shape else { return false };
        if slots.is_empty() {
            return false;
        }
        let mut sorted_slots: Vec<u32> = slots.into_iter().collect();
        sorted_slots.sort_unstable();
        let max_slot = *sorted_slots.last().unwrap();

        let fallback_entry = fb.fresh_label();
        let fast_head = fb.fresh_label();
        let fast_next = fb.fresh_label();

        let mbuf = fb.add_local(Type::Ptr);
        fb.emit(lset(mbuf, load(MemType::Ptr, fb.frame_ptr(mbuf_off), 0, 8)));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                conv(Type::Ptr, Type::U64, lget(mbuf)),
                c_u64(0),
                Type::U64,
            ),
            target: fallback_entry,
        });
        let senv = self.emit_hoist_shape_env(fb, ctx.cx_local, shape, max_slot, fallback_entry);

        fb.emit_label(fast_head);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(mi), lget(mlen), Type::U32),
            target: loop_exit,
        });
        let mel = fb.add_local(Type::U64);
        fb.emit(lset(
            mel,
            load_u64(ptr_elem_u32(lget(mbuf), lget(mi), 8), 0),
        ));
        let slot_f64 =
            self.emit_load_elem_shape_slots(fb, mel, &senv, &sorted_slots, fallback_entry);
        let cond_i32 = emit_shape_cond_i32(fb, &fe, &slot_f64);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(cond_i32), c_i32(0), Type::I32),
            target: fast_next,
        });
        fb.emit(lset(
            dst_count,
            bin(BinaryOp::Add, lget(dst_count), c_i32(1), Type::I32),
        ));
        fb.emit_label(fast_next);
        fb.emit(lset(mi, bin(BinaryOp::Add, lget(mi), c_u32(1), Type::U32)));
        fb.emit(Op::Jmp { target: fast_head });

        fb.emit_label(fallback_entry);
        true
    }

    /// Fast loop for `arr.map(e => num_expr(e))` over uniform-shape object arrays.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_emit_fast_map(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &FnCtx<'a>,
        rbox: u32,
        mlen: u32,
        dst_arr: u32,
        mi: u32,
        map_cb: FuncId,
        loop_exit: NLabelId,
    ) -> bool {
        let Some((mp, me)) = extract_single_return(self.aot_module, map_cb) else {
            return false;
        };
        let mut shape = None;
        let mut slots = HashSet::new();
        if !check_shape_expr(&me, mp, &mut shape, &mut slots, false) {
            return false;
        }
        let Some(shape) = shape else { return false };
        if slots.is_empty() {
            return false;
        }
        let mut sorted_slots: Vec<u32> = slots.into_iter().collect();
        sorted_slots.sort_unstable();
        let max_slot = *sorted_slots.last().unwrap();

        let fallback_entry = fb.fresh_label();
        let fast_head = fb.fresh_label();

        // Refresh rbox's element buffer AFTER tachyon_new_array_sized (which may reallocate values_ptr!)
        let rbuf_off = fb.alloc_frame_slot(8, 8);
        let rlen_off = fb.alloc_frame_slot(4, 4);
        let rok = fb.add_local(Type::U8);
        let fn_afb = self.mb.fn_array_fast_buf();
        fb.emit(call_c_op(
            fn_afb,
            vec![
                lget(ctx.cx_local),
                lget(rbox),
                fb.frame_ptr(rbuf_off),
                fb.frame_ptr(rlen_off),
            ],
            Some(rok),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                conv(Type::U8, Type::I32, lget(rok)),
                c_i32(0),
                Type::I32,
            ),
            target: fallback_entry,
        });
        let mbuf = fb.add_local(Type::Ptr);
        fb.emit(lset(mbuf, load(MemType::Ptr, fb.frame_ptr(rbuf_off), 0, 8)));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Lt,
                load_u32(fb.frame_ptr(rlen_off), 0),
                lget(mlen),
                Type::U32,
            ),
            target: fallback_entry,
        });
        let dbuf_off = fb.alloc_frame_slot(8, 8);
        let dlen_off = fb.alloc_frame_slot(4, 4);
        let dok = fb.add_local(Type::U8);
        fb.emit(call_c_op(
            fn_afb,
            vec![
                lget(ctx.cx_local),
                lget(dst_arr),
                fb.frame_ptr(dbuf_off),
                fb.frame_ptr(dlen_off),
            ],
            Some(dok),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                conv(Type::U8, Type::I32, lget(dok)),
                c_i32(0),
                Type::I32,
            ),
            target: fallback_entry,
        });
        let dbuf = fb.add_local(Type::Ptr);
        fb.emit(lset(dbuf, load(MemType::Ptr, fb.frame_ptr(dbuf_off), 0, 8)));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Lt,
                load_u32(fb.frame_ptr(dlen_off), 0),
                lget(mlen),
                Type::U32,
            ),
            target: fallback_entry,
        });
        let senv = self.emit_hoist_shape_env(fb, ctx.cx_local, shape, max_slot, fallback_entry);

        fb.emit_label(fast_head);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(mi), lget(mlen), Type::U32),
            target: loop_exit,
        });
        let mel = fb.add_local(Type::U64);
        fb.emit(lset(
            mel,
            load_u64(ptr_elem_u32(lget(mbuf), lget(mi), 8), 0),
        ));
        let slot_f64 =
            self.emit_load_elem_shape_slots(fb, mel, &senv, &sorted_slots, fallback_entry);
        let res_f = emit_shape_f64_expr(fb, &me, &slot_f64);
        let boxed = fb.add_local(Type::U64);
        fb.emit_box_f64_into(lget(res_f), boxed);
        fb.emit(store(
            MemType::I64,
            ptr_elem_u32(lget(dbuf), lget(mi), 8),
            lget(boxed),
            0,
            8,
        ));
        fb.emit(lset(mi, bin(BinaryOp::Add, lget(mi), c_u32(1), Type::U32)));
        fb.emit(Op::Jmp { target: fast_head });

        fb.emit_label(fallback_entry);
        true
    }

    /// Fast loop for `arr.forEach(e => { bucket[idx(e)] = bucket[idx(e)] + val(e); })`
    /// over uniform-shape object arrays with a single captured dense bucket array.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_emit_fast_foreach_bucket(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &FnCtx<'a>,
        rbox: u32,
        mbuf_off: u32,
        mlen: u32,
        cap_locals: &[u32],
        mi: u32,
        cb_id: FuncId,
        loop_exit: NLabelId,
    ) -> bool {
        if cap_locals.len() != 1 {
            return false;
        }
        let f = &self.aot_module.functions[cb_id.0 as usize];
        if f.params.is_empty() {
            return false;
        }
        let param = f.params[0];
        let FunctionLowering::Compiled { body, .. } = &f.lowering else {
            return false;
        };
        // Unwrap a single unlabeled block if present, ignoring trailing void Return.
        let mut stmts: &[Stmt] = body;
        if let [
            Stmt {
                kind:
                    StmtKind::Block {
                        label: None,
                        body: inner,
                    },
                ..
            },
            ..,
        ] = stmts
        {
            stmts = inner;
        }
        let Some(first) = stmts.first() else {
            return false;
        };
        // Ensure no other observable statements after the first.
        if stmts.len() > 1
            && !stmts[1..]
                .iter()
                .all(|s| matches!(s.kind, StmtKind::Return { value: None }))
        {
            return false;
        }
        // Match `PropSet { object: UpvalueGet(0), key: Computed(idx_e), value: JsAdd/Add(lhs, rhs) }`
        // or `ElemSet { container: UpvalueGet(0), index: idx_e, value: JsAdd/Add(lhs, rhs) }`
        let (idx_e, rhs_val) = match &first.kind {
            StmtKind::PropSet {
                object,
                key: PropKey::Computed(k),
                value,
                ..
            } if matches!(object.kind, ExprKind::UpvalueGet { slot: 0 }) => (k.as_ref(), value),
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } if matches!(container.kind, ExprKind::UpvalueGet { slot: 0 }) => (index, value),
            _ => return false,
        };
        // Match `value = (bucket[idx_e] + val_e)` where lhs reads the same bucket at the same `idx_e`.
        let ExprKind::Binary {
            op: BinOp::Add | BinOp::JsAdd,
            lhs,
            rhs,
            ..
        } = &rhs_val.kind
        else {
            return false;
        };
        fn strip_num(e: &Expr) -> &Expr {
            match &e.kind {
                ExprKind::Convert {
                    op: ConvertOp::UnboxF64 | ConvertOp::BoxF64,
                    arg,
                } => strip_num(arg),
                ExprKind::Unary {
                    op: UnOp::JsToNumber,
                    arg,
                    ..
                } => strip_num(arg),
                _ => e,
            }
        }
        let lhs_idx = match &strip_num(lhs).kind {
            ExprKind::PropGet {
                object,
                key: PropKey::Computed(k),
                ..
            } if matches!(object.kind, ExprKind::UpvalueGet { slot: 0 }) => k.as_ref(),
            ExprKind::ElemGet {
                container, index, ..
            } if matches!(container.kind, ExprKind::UpvalueGet { slot: 0 }) => index.as_ref(),
            _ => return false,
        };
        // Require both index expressions to be the exact same `PropGet(param, shape_hint)`
        let (
            ExprKind::PropGet {
                object: o1,
                shape_hint: Some(h1),
                ..
            },
            ExprKind::PropGet {
                object: o2,
                shape_hint: Some(h2),
                ..
            },
        ) = (&strip_num(idx_e).kind, &strip_num(lhs_idx).kind)
        else {
            return false;
        };
        if !matches!(o1.kind, ExprKind::Local(l) if l == param)
            || !matches!(o2.kind, ExprKind::Local(l) if l == param)
            || h1.shape != h2.shape
            || h1.slot != h2.slot
        {
            return false;
        }
        let mut shape = Some(h1.shape);
        let mut slots = HashSet::new();
        slots.insert(h1.slot);
        if !check_shape_expr(rhs, param, &mut shape, &mut slots, false) {
            return false;
        }
        let shape = shape.unwrap();
        let mut sorted_slots: Vec<u32> = slots.into_iter().collect();
        sorted_slots.sort_unstable();
        let max_slot = *sorted_slots.last().unwrap();
        let idx_slot = h1.slot;
        let val_expr = rhs.clone();

        let fallback_entry = fb.fresh_label();
        let fast_head = fb.fresh_label();

        // Ensure captured bucket array does not alias `rbox` and has a dense fast buffer.
        let cap_box = cap_locals[0];
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(cap_box), lget(rbox), Type::U64),
            target: fallback_entry,
        });
        // Refresh rbox's element buffer AFTER tachyon_make_env (which may reallocate values_ptr!)
        let _ = mbuf_off;
        let rbuf_off = fb.alloc_frame_slot(8, 8);
        let rlen_off = fb.alloc_frame_slot(4, 4);
        let rok = fb.add_local(Type::U8);
        let fn_afb = self.mb.fn_array_fast_buf();
        fb.emit(call_c_op(
            fn_afb,
            vec![
                lget(ctx.cx_local),
                lget(rbox),
                fb.frame_ptr(rbuf_off),
                fb.frame_ptr(rlen_off),
            ],
            Some(rok),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                conv(Type::U8, Type::I32, lget(rok)),
                c_i32(0),
                Type::I32,
            ),
            target: fallback_entry,
        });
        let mbuf = fb.add_local(Type::Ptr);
        fb.emit(lset(mbuf, load(MemType::Ptr, fb.frame_ptr(rbuf_off), 0, 8)));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Lt,
                load_u32(fb.frame_ptr(rlen_off), 0),
                lget(mlen),
                Type::U32,
            ),
            target: fallback_entry,
        });
        let bbuf_off = fb.alloc_frame_slot(8, 8);
        let blen_off = fb.alloc_frame_slot(4, 4);
        let bok = fb.add_local(Type::U8);
        fb.emit(call_c_op(
            fn_afb,
            vec![
                lget(ctx.cx_local),
                lget(cap_box),
                fb.frame_ptr(bbuf_off),
                fb.frame_ptr(blen_off),
            ],
            Some(bok),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                conv(Type::U8, Type::I32, lget(bok)),
                c_i32(0),
                Type::I32,
            ),
            target: fallback_entry,
        });
        let bbuf = fb.add_local(Type::Ptr);
        fb.emit(lset(bbuf, load(MemType::Ptr, fb.frame_ptr(bbuf_off), 0, 8)));
        let blen = fb.add_local(Type::U32);
        fb.emit(lset(blen, load_u32(fb.frame_ptr(blen_off), 0)));
        let senv = self.emit_hoist_shape_env(fb, ctx.cx_local, shape, max_slot, fallback_entry);

        fb.emit_label(fast_head);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(mi), lget(mlen), Type::U32),
            target: loop_exit,
        });
        let mel = fb.add_local(Type::U64);
        fb.emit(lset(
            mel,
            load_u64(ptr_elem_u32(lget(mbuf), lget(mi), 8), 0),
        ));
        let slot_f64 =
            self.emit_load_elem_shape_slots(fb, mel, &senv, &sorted_slots, fallback_entry);
        // Extract non-negative integer index from `idx_slot` and verify exact integer < blen
        let idx_f = slot_f64[&idx_slot];
        let idx_i = fb.add_local(Type::I32);
        fb.emit(lset(idx_i, conv(Type::F64, Type::I32, lget(idx_f))));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                conv(Type::I32, Type::F64, lget(idx_i)),
                lget(idx_f),
                Type::F64,
            ),
            target: fallback_entry,
        });
        let idx_u = fb.add_local(Type::U32);
        fb.emit(lset(idx_u, conv(Type::I32, Type::U32, lget(idx_i))));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(idx_u), lget(blen), Type::U32),
            target: fallback_entry,
        });
        let elem_ptr = fb.add_local(Type::Ptr);
        fb.emit(lset(elem_ptr, ptr_elem_u32(lget(bbuf), lget(idx_u), 8)));
        let cur_f = fb.add_local(Type::F64);
        emit_unbox_num_or_fail(fb, load_u64(lget(elem_ptr), 0), cur_f, fallback_entry);
        let add_f = emit_shape_f64_expr(fb, &val_expr, &slot_f64);
        let sum_f = fb.add_local(Type::F64);
        fb.emit(lset(
            sum_f,
            bin(BinaryOp::Add, lget(cur_f), lget(add_f), Type::F64),
        ));
        let boxed = fb.add_local(Type::U64);
        fb.emit_box_f64_into(lget(sum_f), boxed);
        fb.emit(store(MemType::I64, lget(elem_ptr), lget(boxed), 0, 8));
        fb.emit(lset(mi, bin(BinaryOp::Add, lget(mi), c_u32(1), Type::U32)));
        fb.emit(Op::Jmp { target: fast_head });

        fb.emit_label(fallback_entry);
        true
    }
}
