//! Structured AOT IR statement lowering for `NjvmBackend`.

use njvm_ir::{BinaryOp, Expr as NExpr, MemType, Op, Type};
use tachyon_frontend::TypedArrayKind;

use std::collections::HashSet;

use crate::ir::{
    BinOp, ConvertOp, DenseAxpyHint, Expr, ExprKind, LocalId, PropKey, SoaId, Stmt, StmtKind,
    UnOp, ValType,
};

use super::abi::{
    BOXED_MIN, HV_OBJECTS_LEN, HV_OBJECTS_PTR, HV_SHAPE_EPOCH, HV_VALUES_PTR,
    OBJ_HDR_ELEMENTS_LOG, OBJ_HDR_ELEMENTS_START, OBJ_HDR_FLAGS, OBJ_HDR_KIND, OBJ_HDR_PAYLOAD,
    OBJ_HDR_SHAPE, OBJ_HDR_SIZE, OBJ_HDR_SLOTS_LOG, OBJ_HDR_SLOTS_START, PROP_IC_EPOCH,
    PROP_IC_SHAPES, PROP_IC_SLOTS, SOA_CAP, SOA_DATA, SOA_LEN, STATUS_OK, TAG_OBJECT_HI,
    VAL_EMPTY,
};
use super::ir_helpers::{
    FnBuilder, bin, c_f64, c_i32, c_null, c_u32, c_u64, call_c_op, conv,
    elem_cap_expr, is_f64_val, is_int32_val, is_tag_hi, lget, load, load_heap_view, load_u32,
    load_u64, load_u8_u32, lset, ptr_add_const, ptr_add_u64, ptr_elem_u32, raw_double_expr, store,
};
use super::{
    FastBufLocals, FastObjLocals, FnCtx, HoistedSoaLocals, NjvmBackendError, NjvmEmitter,
};

impl<'a> NjvmEmitter<'a> {
    pub(super) fn emit_stmts(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        stmts: &[Stmt],
    ) -> Result<(), NjvmBackendError> {
        let mut i = 0;
        while i < stmts.len() {
            // Fuse `upvalue[s] = expr; return upvalue[s];` (e.g. stateful counter closures)
            // to eliminate the redundant upvalue read immediately after writing it.
            if i + 1 < stmts.len()
                && let StmtKind::AssignUpvalue { slot, value } = &stmts[i].kind
                && let StmtKind::Return { value: Some(ret_expr) } = &stmts[i + 1].kind
                && let ExprKind::UpvalueGet { slot: rslot } = ret_expr.kind
                && *slot == rslot
            {
                let val_l = self.emit_expr(fb, ctx, value)?;
                let vbox = self.emit_box_jsval(fb, ctx, val_l, value)?;
                fb.emit_upvalue_set(ctx.cx_local, *slot, lget(vbox));
                if let Some(rv) = ctx.ret_val_local {
                    let ret_ty = ctx.func.return_type;
                    let dummy = Expr::const_undefined();
                    let coerced = self.emit_coerce_local(fb, ctx, vbox, ValType::JsVal, ret_ty, &dummy)?;
                    fb.emit(lset(rv, lget(coerced)));
                }
                fb.emit(Op::Jmp { target: ctx.done_label });
                i += 2;
                continue;
            }
            self.emit_stmt(fb, ctx, &stmts[i])?;
            i += 1;
        }
        Ok(())
    }

    pub(super) fn emit_stmt(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        stmt: &Stmt,
    ) -> Result<(), NjvmBackendError> {
        match &stmt.kind {
            StmtKind::Expr(e) => {
                let _ = self.emit_expr(fb, ctx, e)?;
                Ok(())
            }
            StmtKind::AssignLocal { local, value } => {
                let decl = &ctx.func.locals[local.0 as usize];
                let val_l = self.emit_expr(fb, ctx, value)?;
                let coerced = self.emit_coerce_local(fb, ctx, val_l, value.ty, decl.ty, value)?;
                ctx.write_local(fb, *local, lget(coerced));
                if ctx.fast_arrays.contains_key(local) || ctx.fast_objects.contains_key(local) {
                    if let Some(fa) = ctx.fast_arrays.get(local).cloned() {
                        let v = ctx.read_local(fb, *local);
                        self.emit_fetch_fast_buf(fb, ctx, v, &fa);
                    }
                    if let Some(fo) = ctx.fast_objects.get(local).cloned() {
                        let v = ctx.read_local(fb, *local);
                        self.emit_hoist_obj_slots(
                            fb,
                            ctx.cx_local,
                            v,
                            fo.shape,
                            fo.min_slots,
                            fo.ptr_local,
                        );
                    }
                }
                Ok(())
            }
            StmtKind::AssignGlobal { name, value, .. } => {
                let val_l = self.emit_expr(fb, ctx, value)?;
                let vbox = self.emit_box_jsval(fb, ctx, val_l, value)?;
                let sg = self.strings[name.0 as usize];
                let saved = ctx.push_temp_roots(fb, &[lget(vbox)]);
                let fn_sg = self.mb.fn_set_global();
                fb.emit(call_c_op(
                    fn_sg,
                    vec![
                        lget(ctx.cx_local),
                        NExpr::ExternGlobalAddr(sg.bytes_gid),
                        c_u64(sg.len),
                        lget(vbox),
                    ],
                    Some(ctx.st_local),
                ));
                ctx.pop_temp_roots(fb, saved);
                fb.emit_check_status(ctx.st_local, ctx.err_target());
                Ok(())
            }
            StmtKind::AssignUpvalue { slot, value } => {
                let val_l = self.emit_expr(fb, ctx, value)?;
                let vbox = self.emit_box_jsval(fb, ctx, val_l, value)?;
                fb.emit_upvalue_set(ctx.cx_local, *slot, lget(vbox));
                Ok(())
            }
            StmtKind::PropSet {
                object,
                key,
                value,
                shape_hint,
                ..
            } => self.emit_prop_set(fb, ctx, object, key, value, *shape_hint),
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => self.emit_elem_set(fb, ctx, container, index, value),
            StmtKind::Block { label, body } => {
                let end_lbl = fb.fresh_label();
                if label.is_some() {
                    ctx.break_targets.push((*label, end_lbl));
                }
                self.emit_stmts(fb, ctx, body)?;
                if label.is_some() {
                    ctx.break_targets.pop();
                    fb.emit_label(end_lbl);
                }
                Ok(())
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let cv = self.emit_expr(fb, ctx, cond)?;
                let cbool = self.emit_truthy_local(fb, ctx, cv, cond.ty);
                let else_lbl = fb.fresh_label();
                let end_lbl = fb.fresh_label();
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Eq, lget(cbool), c_i32(0), Type::I32),
                    target: if else_body.is_some() { else_lbl } else { end_lbl },
                });
                for s in then_body {
                    self.emit_stmt(fb, ctx, s)?;
                }
                if let Some(eb) = else_body {
                    fb.emit(Op::Jmp { target: end_lbl });
                    fb.emit_label(else_lbl);
                    for s in eb {
                        self.emit_stmt(fb, ctx, s)?;
                    }
                }
                fb.emit_label(end_lbl);
                Ok(())
            }
            StmtKind::Loop {
                label,
                cond,
                update,
                body,
                hoisted_containers,
                hoisted_objects,
                dense_axpy,
            } => {
                // Hoist loop-invariant array / typed-array / object slot pointers
                let mut added_arrays = Vec::new();
                for hc in hoisted_containers {
                    if ctx.fast_arrays.contains_key(&hc.local) {
                        continue;
                    }
                    let ptr_local = fb.add_local(Type::Ptr);
                    let len_local = fb.add_local(Type::U32);
                    let binding = FastBufLocals {
                        ptr_local,
                        len_local,
                        typed: hc.typed,
                    };
                    let cval = ctx.read_local(fb, hc.local);
                    self.emit_fetch_fast_buf(fb, ctx, cval, &binding);
                    ctx.fast_arrays.insert(hc.local, binding);
                    added_arrays.push(hc.local);
                }
                let mut added_objs = Vec::new();
                for ho in hoisted_objects {
                    if ctx.fast_objects.contains_key(&ho.local) {
                        continue;
                    }
                    let ptr_local = fb.add_local(Type::Ptr);
                    let oval = ctx.read_local(fb, ho.local);
                    self.emit_hoist_obj_slots(
                        fb,
                        ctx.cx_local,
                        oval,
                        ho.shape,
                        ho.min_slots,
                        ptr_local,
                    );
                    ctx.fast_objects.insert(
                        ho.local,
                        FastObjLocals {
                            ptr_local,
                            shape: ho.shape,
                            min_slots: ho.min_slots,
                        },
                    );
                    added_objs.push(ho.local);
                }

                // Hoist SoA buffer metadata (data, len, cap) for SoAs used in this loop without Push/Reset.
                let mut added_soas = Vec::new();
                if !ctx.soa_bindings.is_empty() {
                    let (mut used_soas, mut mutated_soas) = (HashSet::new(), HashSet::new());
                    if let Some(c) = cond {
                        collect_soa_expr(c, &mut used_soas, &mut mutated_soas);
                    }
                    collect_soa_stmts(body, &mut used_soas, &mut mutated_soas);
                    if let Some(upd) = update {
                        collect_soa_stmts(upd, &mut used_soas, &mut mutated_soas);
                    }
                    let mut hoist_ids: Vec<SoaId> = used_soas
                        .into_iter()
                        .filter(|id| !mutated_soas.contains(id) && !ctx.fast_soas.contains_key(id))
                        .collect();
                    hoist_ids.sort_by_key(|id| id.0);
                    for soa_id in hoist_ids {
                        if let Some(b) = ctx.soa_bindings.get(&soa_id).copied() {
                            let data_local = fb.add_local(Type::Ptr);
                            let len_local = fb.add_local(Type::U32);
                            let cap_u64_local = fb.add_local(Type::U64);
                            let buf = fb.frame_ptr(b.buf_off);
                            fb.emit(lset(data_local, load(MemType::Ptr, buf.clone(), SOA_DATA, 8)));
                            fb.emit(lset(len_local, load_u32(buf.clone(), SOA_LEN)));
                            fb.emit(lset(
                                cap_u64_local,
                                conv(Type::U32, Type::U64, load_u32(buf, SOA_CAP)),
                            ));
                            ctx.fast_soas.insert(
                                soa_id,
                                HoistedSoaLocals {
                                    data_local,
                                    len_local,
                                    cap_u64_local,
                                },
                            );
                            added_soas.push(soa_id);
                        }
                    }
                }

                let head_lbl = fb.fresh_label();
                let cont_lbl = fb.fresh_label();
                let end_lbl = fb.fresh_label();

                // Emit vectorizable dense f64 AXPY fast path before the scalar fallback loop.
                if let Some(axpy) = dense_axpy {
                    self.emit_dense_axpy_fast_loop(fb, ctx, axpy, end_lbl)?;
                }

                ctx.break_targets.push((*label, end_lbl));
                ctx.continue_targets.push((*label, cont_lbl));

                fb.emit_label(head_lbl);
                if let Some(c) = cond {
                    let cv = self.emit_expr(fb, ctx, c)?;
                    let cbool = self.emit_truthy_local(fb, ctx, cv, c.ty);
                    fb.emit(Op::JmpIf {
                        cond: bin(BinaryOp::Eq, lget(cbool), c_i32(0), Type::I32),
                        target: end_lbl,
                    });
                }
                for s in body {
                    self.emit_stmt(fb, ctx, s)?;
                }
                fb.emit_label(cont_lbl);
                if let Some(upd) = update {
                    for s in upd {
                        self.emit_stmt(fb, ctx, s)?;
                    }
                }
                fb.emit(Op::Jmp { target: head_lbl });
                fb.emit_label(end_lbl);

                ctx.break_targets.pop();
                ctx.continue_targets.pop();
                for lid in added_arrays {
                    ctx.fast_arrays.remove(&lid);
                }
                for lid in added_objs {
                    ctx.fast_objects.remove(&lid);
                }
                for soa_id in added_soas {
                    ctx.fast_soas.remove(&soa_id);
                }
                Ok(())
            }
            StmtKind::Switch {
                label,
                subject,
                cases,
                default_body,
            } => {
                let subj = self.emit_expr(fb, ctx, subject)?;
                let subj_ty = subject.ty;
                let end_lbl = fb.fresh_label();
                let default_lbl = fb.fresh_label();
                let case_lbls: Vec<_> = (0..cases.len()).map(|_| fb.fresh_label()).collect();

                ctx.break_targets.push((*label, end_lbl));

                let saved = if subj_ty == ValType::JsVal {
                    ctx.push_temp_roots(fb, &[lget(subj)])
                } else {
                    ctx.active_temp_roots
                };

                for (i, case) in cases.iter().enumerate() {
                    let tv = self.emit_expr(fb, ctx, &case.test)?;
                    let eq_l = self.emit_strict_eq_locals(fb, ctx, subj, subj_ty, tv, case.test.ty);
                    fb.emit(Op::JmpIf {
                        cond: bin(BinaryOp::Ne, lget(eq_l), c_i32(0), Type::I32),
                        target: case_lbls[i],
                    });
                }
                ctx.pop_temp_roots(fb, saved);
                fb.emit(Op::Jmp {
                    target: if default_body.is_some() {
                        default_lbl
                    } else {
                        end_lbl
                    },
                });

                for (i, case) in cases.iter().enumerate() {
                    fb.emit_label(case_lbls[i]);
                    for s in &case.body {
                        self.emit_stmt(fb, ctx, s)?;
                    }
                }
                if let Some(db) = default_body {
                    fb.emit_label(default_lbl);
                    for s in db {
                        self.emit_stmt(fb, ctx, s)?;
                    }
                }
                fb.emit_label(end_lbl);
                ctx.break_targets.pop();
                Ok(())
            }
            StmtKind::Break { label } => {
                let target = ctx.find_break(*label).ok_or_else(|| NjvmBackendError {
                    message: format!("unresolved break label {:?}", label),
                })?;
                fb.emit(Op::Jmp { target });
                Ok(())
            }
            StmtKind::Continue { label } => {
                let target = ctx.find_continue(*label).ok_or_else(|| NjvmBackendError {
                    message: format!("unresolved continue label {:?}", label),
                })?;
                fb.emit(Op::Jmp { target });
                Ok(())
            }
            StmtKind::Return { value } => {
                if let Some(expr) = value {
                    let v = self.emit_expr(fb, ctx, expr)?;
                    if let Some(rv) = ctx.ret_val_local {
                        let coerced = self.emit_coerce_local(
                            fb,
                            ctx,
                            v,
                            expr.ty,
                            ctx.func.return_type,
                            expr,
                        )?;
                        fb.emit(lset(rv, lget(coerced)));
                    }
                } else if let Some(rv) = ctx.ret_val_local {
                    fb.emit(lset(rv, super::default_zero_expr(ctx.func.return_type)));
                }
                fb.emit(Op::Jmp {
                    target: ctx.done_label,
                });
                Ok(())
            }
            StmtKind::Throw { value, .. } => {
                let v = self.emit_expr(fb, ctx, value)?;
                let vbox = self.emit_box_jsval(fb, ctx, v, value)?;
                let fn_throw = self.mb.fn_throw();
                fb.emit(call_c_op(
                    fn_throw,
                    vec![lget(ctx.cx_local), lget(vbox)],
                    Some(ctx.st_local),
                ));
                fb.emit(Op::Jmp {
                    target: ctx.err_target(),
                });
                Ok(())
            }
            StmtKind::Try {
                try_body,
                catch_local,
                catch_body,
                finally_body,
            } => {
                let catch_lbl = fb.fresh_label();
                let finally_lbl = fb.fresh_label();
                let pending_err = fb.add_local(Type::I32);
                fb.emit(lset(pending_err, c_i32(STATUS_OK)));

                ctx.catch_targets.push(catch_lbl);
                for s in try_body {
                    self.emit_stmt(fb, ctx, s)?;
                }
                ctx.catch_targets.pop();
                fb.emit(Op::Jmp {
                    target: finally_lbl,
                });

                fb.emit_label(catch_lbl);
                if let Some(frame_off) = ctx.root_frame_off {
                    ctx.root_frame_touched = true;
                    let count = ctx.fixed_root_slots + ctx.active_temp_roots;
                    fb.emit(store(
                        MemType::I32,
                        fb.frame_ptr(frame_off),
                        c_u32(count),
                        super::abi::ROOT_FRAME_COUNT,
                        4,
                    ));
                }
                if let Some(cb) = catch_body {
                    let take_ex = self.mb.fn_take_exception();
                    let ex_val = fb.add_local(Type::U64);
                    fb.emit(call_c_op(take_ex, vec![lget(ctx.cx_local)], Some(ex_val)));
                    fb.emit(lset(ctx.st_local, c_i32(STATUS_OK)));
                    if let Some(cl) = catch_local {
                        let decl = &ctx.func.locals[cl.0 as usize];
                        let dummy = crate::ir::Expr::const_undefined();
                        let coerced = self.emit_coerce_local(
                            fb,
                            ctx,
                            ex_val,
                            ValType::JsVal,
                            decl.ty,
                            &dummy,
                        )?;
                        ctx.write_local(fb, *cl, lget(coerced));
                    }
                    if finally_body.is_some() {
                        let catch_err_lbl = fb.fresh_label();
                        ctx.catch_targets.push(catch_err_lbl);
                        for s in cb {
                            self.emit_stmt(fb, ctx, s)?;
                        }
                        ctx.catch_targets.pop();
                        fb.emit(Op::Jmp {
                            target: finally_lbl,
                        });
                        fb.emit_label(catch_err_lbl);
                        fb.emit(lset(pending_err, lget(ctx.st_local)));
                        fb.emit(lset(ctx.st_local, c_i32(STATUS_OK)));
                    } else {
                        for s in cb {
                            self.emit_stmt(fb, ctx, s)?;
                        }
                    }
                } else {
                    fb.emit(lset(pending_err, lget(ctx.st_local)));
                    fb.emit(lset(ctx.st_local, c_i32(STATUS_OK)));
                }

                fb.emit_label(finally_lbl);
                if let Some(fin) = finally_body {
                    for s in fin {
                        self.emit_stmt(fb, ctx, s)?;
                    }
                }
                let ok_lbl = fb.fresh_label();
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Eq, lget(pending_err), c_i32(STATUS_OK), Type::I32),
                    target: ok_lbl,
                });
                fb.emit(lset(ctx.st_local, lget(pending_err)));
                fb.emit(Op::Jmp {
                    target: ctx.err_target(),
                });
                fb.emit_label(ok_lbl);
                Ok(())
            }
            StmtKind::SoaSet {
                soa,
                index,
                field,
                value,
            } => {
                let iv = self.emit_expr(fb, ctx, index)?;
                let ii = self.emit_coerce_local(fb, ctx, iv, index.ty, ValType::I32, index)?;
                let vv = self.emit_expr(fb, ctx, value)?;
                let vf = self.emit_coerce_local(fb, ctx, vv, value.ty, ValType::F64, value)?;
                let u_idx = fb.add_local(Type::U32);
                fb.emit(lset(u_idx, conv(Type::I32, Type::U32, lget(ii))));
                let (data_ptr, len_expr, cap_u64) = if let Some(hs) = ctx.fast_soas.get(soa).copied() {
                    (lget(hs.data_local), lget(hs.len_local), lget(hs.cap_u64_local))
                } else {
                    let b = ctx.soa_bindings[soa];
                    let buf = fb.frame_ptr(b.buf_off);
                    (
                        load(MemType::Ptr, buf.clone(), SOA_DATA, 8),
                        load_u32(buf.clone(), SOA_LEN),
                        conv(Type::U32, Type::U64, load_u32(buf, SOA_CAP)),
                    )
                };
                let skip = fb.fresh_label();
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Ge, lget(u_idx), len_expr, Type::U32),
                    target: skip,
                });
                let idx_u64 = conv(Type::U32, Type::U64, lget(u_idx));
                let offset_elems = if *field == 0 {
                    idx_u64
                } else {
                    bin(
                        BinaryOp::Add,
                        bin(BinaryOp::Mul, c_u64(u64::from(*field)), cap_u64, Type::U64),
                        idx_u64,
                        Type::U64,
                    )
                };
                let elem_ptr = ptr_add_u64(
                    data_ptr,
                    bin(BinaryOp::Shl, offset_elems, c_u64(3), Type::U64),
                );
                fb.emit(store(MemType::F64, elem_ptr, lget(vf), 0, 8));
                fb.emit_label(skip);
                Ok(())
            }
        }
    }

    fn emit_prop_set(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        object: &crate::ir::Expr,
        key: &PropKey,
        value: &crate::ir::Expr,
        shape_hint: Option<crate::ir::ShapeSlotHint>,
    ) -> Result<(), NjvmBackendError> {
        // Hoisted object fast path
        if let crate::ir::ExprKind::Local(lid) = object.kind
            && let Some(hint) = shape_hint
            && let Some(fo) = ctx.fast_objects.get(&lid).cloned()
            && fo.shape == hint.shape
            && hint.slot < fo.min_slots
            && let PropKey::Named(sid) = key
        {
            let val_l = self.emit_expr(fb, ctx, value)?;
            let vbox = self.emit_box_jsval(fb, ctx, val_l, value)?;
            let slow_lbl = fb.fresh_label();
            let done_lbl = fb.fresh_label();
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Eq, lget(fo.ptr_local), c_null(), Type::Ptr),
                target: slow_lbl,
            });
            fb.emit(store(
                MemType::I64,
                ptr_add_const(lget(fo.ptr_local), hint.slot * 8),
                lget(vbox),
                0,
                8,
            ));
            fb.emit(Op::Jmp { target: done_lbl });
            fb.emit_label(slow_lbl);
            let obj_l = fb.add_local(Type::U64);
            fb.emit(lset(obj_l, ctx.read_local(fb, lid)));
            self.emit_prop_set_ic(fb, ctx, obj_l, *sid, vbox);
            self.emit_refresh_fast_buffers(fb, ctx);
            fb.emit_label(done_lbl);
            return Ok(());
        }

        let obj_l = self.emit_expr(fb, ctx, object)?;
        let obj_box = self.emit_box_jsval(fb, ctx, obj_l, object)?;
        let need_obj_root = matches!(key, PropKey::Computed(k) if super::expr_may_allocate(k))
            || super::expr_may_allocate(value);
        let saved_t = if need_obj_root {
            Some(ctx.push_temp_roots(fb, &[lget(obj_box)]))
        } else {
            None
        };

        match key {
            PropKey::Named(sid) => {
                let val_l = self.emit_expr(fb, ctx, value)?;
                let val_box = self.emit_box_jsval(fb, ctx, val_l, value)?;
                if let Some(s) = saved_t {
                    ctx.pop_temp_roots(fb, s);
                }
                if let Some(hint) = shape_hint {
                    let slow = fb.fresh_label();
                    let done = fb.fresh_label();
                    self.emit_known_slot_set_guard(fb, ctx.cx_local, obj_box, hint, val_box, slow);
                    fb.emit(Op::Jmp { target: done });
                    fb.emit_label(slow);
                    self.emit_prop_set_ic(fb, ctx, obj_box, *sid, val_box);
                    fb.emit_label(done);
                } else {
                    self.emit_prop_set_ic(fb, ctx, obj_box, *sid, val_box);
                }
            }
            PropKey::Computed(kexpr) => {
                let kv = self.emit_expr(fb, ctx, kexpr)?;
                let kbox = self.emit_box_jsval(fb, ctx, kv, kexpr)?;
                let saved_k = if super::expr_may_allocate(value) {
                    Some(ctx.push_temp_roots(fb, &[lget(kbox)]))
                } else {
                    None
                };
                let val_l = self.emit_expr(fb, ctx, value)?;
                let val_box = self.emit_box_jsval(fb, ctx, val_l, value)?;
                if let Some(s) = saved_k {
                    ctx.pop_temp_roots(fb, s);
                }
                if let Some(s) = saved_t {
                    ctx.pop_temp_roots(fb, s);
                }

                // Inline dense array fast path when computed key is a non-negative integer
                let slow = fb.fresh_label();
                let done = fb.fresh_label();
                let idx_u32 = fb.add_local(Type::U32);
                self.emit_val_to_u32_index(fb, kbox, idx_u32, slow);
                self.emit_elem_set_fast(fb, ctx.cx_local, obj_box, idx_u32, val_box, slow);
                fb.emit(Op::Jmp { target: done });
                fb.emit_label(slow);
                let saved = ctx.push_temp_roots(fb, &[lget(obj_box), lget(kbox), lget(val_box)]);
                let fn_sp = self.mb.fn_set_prop();
                fb.emit(call_c_op(
                    fn_sp,
                    vec![lget(ctx.cx_local), lget(obj_box), lget(kbox), lget(val_box)],
                    Some(ctx.st_local),
                ));
                ctx.pop_temp_roots(fb, saved);
                fb.emit_check_status(ctx.st_local, ctx.err_target());
                fb.emit_label(done);
            }
        }
        Ok(())
    }

    /// Emits zero-FFI 4-way inline IC property set with cold fallback `tachyon_prop_set_slow_raw`.
    pub(super) fn emit_prop_set_ic(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        obj_box: u32,
        sid: crate::ir::StringId,
        val_box: u32,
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
        let ic_ptr = NExpr::ExternGlobalAddr(ic_gid);
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                load_u32(ic_ptr.clone(), PROP_IC_EPOCH),
                load_u32(lget(hv), HV_SHAPE_EPOCH),
                Type::U32,
            ),
            target: slow,
        });
        let oid = fb.add_local(Type::U32);
        fb.emit(lset(oid, conv(Type::U64, Type::U32, lget(obj_box))));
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
            ptr_elem_u32(ptr_add_const(ic_ptr.clone(), PROP_IC_SHAPES), lget(idx), 4),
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
                ptr_elem_u32(ptr_add_const(ic_ptr.clone(), PROP_IC_SLOTS), lget(idx), 4),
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
        let vidx = bin(BinaryOp::Add, sstart, lget(slot), Type::U32);
        fb.emit(store(
            MemType::I64,
            ptr_elem_u32(vals_ptr, vidx, 8),
            lget(val_box),
            0,
            8,
        ));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(slow);
        let saved = ctx.push_temp_roots(fb, &[lget(obj_box), lget(val_box)]);
        let fn_slow = self.mb.fn_prop_set_slow();
        fb.emit(call_c_op(
            fn_slow,
            vec![
                lget(ctx.cx_local),
                lget(obj_box),
                NExpr::ExternGlobalAddr(sg.bytes_gid),
                c_u64(sg.len),
                lget(val_box),
                ic_ptr,
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit_label(done);
    }

    fn emit_known_slot_set_guard(
        &mut self,
        fb: &mut FnBuilder,
        cx_local: u32,
        obj_box: u32,
        hint: crate::ir::ShapeSlotHint,
        val_box: u32,
        slow: njvm_ir::LabelId,
    ) {
        let sg = self.shapes[hint.shape.0 as usize];
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                is_tag_hi(lget(obj_box), TAG_OBJECT_HI),
                c_i32(0),
                Type::I32,
            ),
            target: slow,
        });
        let cached_ep = fb.add_local(Type::U32);
        fb.emit(lset(
            cached_ep,
            load_u32(NExpr::ExternGlobalAddr(sg.shape_epoch_gid), 0),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(cached_ep), c_u32(0), Type::U32),
            target: slow,
        });
        let hv = fb.add_local(Type::Ptr);
        fb.emit(lset(hv, load_heap_view(lget(cx_local))));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                lget(cached_ep),
                load_u32(lget(hv), HV_SHAPE_EPOCH),
                Type::U32,
            ),
            target: slow,
        });
        let oid = fb.add_local(Type::U32);
        fb.emit(lset(oid, conv(Type::U64, Type::U32, lget(obj_box))));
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
            target: slow,
        });
        let slog = fb.add_local(Type::U32);
        fb.emit(lset(slog, load_u8_u32(lget(hdr), OBJ_HDR_SLOTS_LOG)));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(slog), c_u32(0xFF), Type::U32),
            target: slow,
        });
        let cap = bin(BinaryOp::Shl, c_u32(1), lget(slog), Type::U32);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, c_u32(hint.slot), cap, Type::U32),
            target: slow,
        });
        let sstart = load_u32(lget(hdr), OBJ_HDR_SLOTS_START);
        let vals_ptr = load(MemType::Ptr, lget(hv), HV_VALUES_PTR, 8);
        let vidx = bin(BinaryOp::Add, sstart, c_u32(hint.slot), Type::U32);
        fb.emit(store(
            MemType::I64,
            ptr_elem_u32(vals_ptr, vidx, 8),
            lget(val_box),
            0,
            8,
        ));
    }

    fn emit_elem_set(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        container: &crate::ir::Expr,
        index: &crate::ir::Expr,
        value: &crate::ir::Expr,
    ) -> Result<(), NjvmBackendError> {
        // Fast hoisted buffer path inside hot loop
        if let crate::ir::ExprKind::Local(lid) = container.kind
            && let Some(fa) = ctx.fast_arrays.get(&lid).cloned()
        {
            let idx_v = self.emit_expr(fb, ctx, index)?;
            let done = fb.fresh_label();

            // Speculative pure-f64 dense array update (e.g. row[k] = row[k] + aij * bj[k])
            if fa.typed.is_none()
                && matches!(index.ty, ValType::F64 | ValType::I32)
                && let ExprKind::Local(idx_lid) = index.kind
                && matches!(value.kind, ExprKind::Binary { op: BinOp::JsAdd, .. })
                && can_emit_dense_number(ctx, value, idx_lid)
            {
                let dense_fail = fb.fresh_label();
                let d_idx = fb.add_local(Type::U32);
                self.emit_extract_u32_index(fb, ctx, idx_v, index.ty, d_idx, dense_fail);
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Eq, lget(fa.ptr_local), c_null(), Type::Ptr),
                    target: dense_fail,
                });
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Ge, lget(d_idx), lget(fa.len_local), Type::U32),
                    target: dense_fail,
                });
                let res_f64 = emit_dense_number(fb, ctx, value, idx_lid, d_idx, dense_fail);
                let res_box = fb.add_local(Type::U64);
                fb.emit_box_f64_into(lget(res_f64), res_box);
                fb.emit(store(
                    MemType::I64,
                    ptr_elem_u32(lget(fa.ptr_local), lget(d_idx), 8),
                    lget(res_box),
                    0,
                    8,
                ));
                fb.emit(Op::Jmp { target: done });
                fb.emit_label(dense_fail);
            }

            let val_v = self.emit_expr(fb, ctx, value)?;
            let slow = fb.fresh_label();

            let idx_u32 = fb.add_local(Type::U32);
            self.emit_extract_u32_index(fb, ctx, idx_v, index.ty, idx_u32, slow);
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Eq, lget(fa.ptr_local), c_null(), Type::Ptr),
                target: slow,
            });
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Ge, lget(idx_u32), lget(fa.len_local), Type::U32),
                target: slow,
            });
            match fa.typed {
                None => {
                    let vbox = self.emit_box_jsval(fb, ctx, val_v, value)?;
                    fb.emit(store(
                        MemType::I64,
                        ptr_elem_u32(lget(fa.ptr_local), lget(idx_u32), 8),
                        lget(vbox),
                        0,
                        8,
                    ));
                }
                Some(tk) => {
                    self.emit_typed_array_store(fb, ctx, fa.ptr_local, idx_u32, val_v, value.ty, tk);
                }
            }
            fb.emit(Op::Jmp { target: done });

            fb.emit_label(slow);
            let cont_box = fb.add_local(Type::U64);
            fb.emit(lset(cont_box, ctx.read_local(fb, lid)));
            let idx_box = self.emit_box_jsval(fb, ctx, idx_v, index)?;
            let val_box = self.emit_box_jsval(fb, ctx, val_v, value)?;
            let saved = ctx.push_temp_roots(fb, &[lget(cont_box), lget(idx_box), lget(val_box)]);
            let fn_se = self.mb.fn_set_elem();
            fb.emit(call_c_op(
                fn_se,
                vec![lget(ctx.cx_local), lget(cont_box), lget(idx_box), lget(val_box)],
                Some(ctx.st_local),
            ));
            ctx.pop_temp_roots(fb, saved);
            fb.emit_check_status(ctx.st_local, ctx.err_target());
            self.emit_refresh_fast_buffers(fb, ctx);
            fb.emit_label(done);
            return Ok(());
        }

        // General path: inline dense array fast path + tachyon_set_elem fallback
        let cont = self.emit_expr(fb, ctx, container)?;
        let cont_box = self.emit_box_jsval(fb, ctx, cont, container)?;
        let need_cont_root = super::expr_may_allocate(index) || super::expr_may_allocate(value);
        let saved_t = if need_cont_root {
            Some(ctx.push_temp_roots(fb, &[lget(cont_box)]))
        } else {
            None
        };
        let idx_v = self.emit_expr(fb, ctx, index)?;
        let idx_box = self.emit_box_jsval(fb, ctx, idx_v, index)?;
        let saved_i = if super::expr_may_allocate(value) {
            Some(ctx.push_temp_roots(fb, &[lget(idx_box)]))
        } else {
            None
        };
        let val_v = self.emit_expr(fb, ctx, value)?;
        let val_box = self.emit_box_jsval(fb, ctx, val_v, value)?;
        if let Some(s) = saved_i {
            ctx.pop_temp_roots(fb, s);
        }
        if let Some(s) = saved_t {
            ctx.pop_temp_roots(fb, s);
        }

        let slow = fb.fresh_label();
        let done = fb.fresh_label();
        let idx_u32 = fb.add_local(Type::U32);
        self.emit_extract_u32_index(fb, ctx, idx_v, index.ty, idx_u32, slow);
        self.emit_elem_set_fast(fb, ctx.cx_local, cont_box, idx_u32, val_box, slow);
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(slow);
        let saved = ctx.push_temp_roots(fb, &[lget(cont_box), lget(idx_box), lget(val_box)]);
        let fn_se = self.mb.fn_set_elem();
        fb.emit(call_c_op(
            fn_se,
            vec![lget(ctx.cx_local), lget(cont_box), lget(idx_box), lget(val_box)],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit_label(done);
        Ok(())
    }

    /// Converts an already-evaluated index local into `u32` if non-negative integer; otherwise jumps to `fail`.
    pub(super) fn emit_extract_u32_index(
        &mut self,
        fb: &mut FnBuilder,
        _ctx: &FnCtx<'_>,
        val_local: u32,
        ty: ValType,
        dst_u32: u32,
        fail: njvm_ir::LabelId,
    ) {
        match ty {
            ValType::I32 => {
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Lt, lget(val_local), c_i32(0), Type::I32),
                    target: fail,
                });
                fb.emit(lset(dst_u32, conv(Type::I32, Type::U32, lget(val_local))));
            }
            ValType::U32 => {
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Ge, lget(val_local), c_u32(0x8000_0000), Type::U32),
                    target: fail,
                });
                fb.emit(lset(dst_u32, lget(val_local)));
            }
            ValType::F64 => {
                // !(v >= 0.0) rejects both negative numbers AND NaN in one comparison.
                fb.emit(Op::JmpIf {
                    cond: bin(
                        BinaryOp::Eq,
                        bin(BinaryOp::Ge, lget(val_local), c_f64(0.0), Type::F64),
                        c_i32(0),
                        Type::I32,
                    ),
                    target: fail,
                });
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Ge, lget(val_local), c_f64(2_147_483_648.0), Type::F64),
                    target: fail,
                });
                let iv = fb.add_local(Type::I32);
                fb.emit(lset(iv, conv(Type::F64, Type::I32, lget(val_local))));
                fb.emit(Op::JmpIf {
                    cond: bin(
                        BinaryOp::Ne,
                        conv(Type::I32, Type::F64, lget(iv)),
                        lget(val_local),
                        Type::F64,
                    ),
                    target: fail,
                });
                fb.emit(lset(dst_u32, conv(Type::I32, Type::U32, lget(iv))));
            }
            ValType::JsVal => {
                self.emit_val_to_u32_index(fb, val_local, dst_u32, fail);
            }
            ValType::None | ValType::Ptr => {
                fb.emit(Op::Jmp { target: fail });
            }
        }
    }

    pub(super) fn emit_val_to_u32_index(
        &mut self,
        fb: &mut FnBuilder,
        key_u64: u32,
        dst_u32: u32,
        fail: njvm_ir::LabelId,
    ) {
        let not_smi = fb.fresh_label();
        let ok = fb.fresh_label();
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, is_int32_val(lget(key_u64)), c_i32(0), Type::I32),
            target: not_smi,
        });
        let iv = fb.add_local(Type::I32);
        fb.emit(lset(iv, conv(Type::U64, Type::I32, lget(key_u64))));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Lt, lget(iv), c_i32(0), Type::I32),
            target: fail,
        });
        fb.emit(lset(dst_u32, conv(Type::I32, Type::U32, lget(iv))));
        fb.emit(Op::Jmp { target: ok });

        fb.emit_label(not_smi);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, is_f64_val(lget(key_u64)), c_i32(0), Type::I32),
            target: fail,
        });
        let d = fb.add_local(Type::F64);
        fb.emit(lset(d, raw_double_expr(lget(key_u64))));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Lt, lget(d), c_f64(0.0), Type::F64),
            target: fail,
        });
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(d), c_f64(2_147_483_648.0), Type::F64),
            target: fail,
        });
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ne, lget(d), lget(d), Type::F64),
            target: fail,
        });
        let iv2 = fb.add_local(Type::I32);
        fb.emit(lset(iv2, conv(Type::F64, Type::I32, lget(d))));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ne, conv(Type::I32, Type::F64, lget(iv2)), lget(d), Type::F64),
            target: fail,
        });
        fb.emit(lset(dst_u32, conv(Type::I32, Type::U32, lget(iv2))));
        fb.emit_label(ok);
    }

    /// Zero-FFI dense array element store (matches `tachyon_elem_set_fast`). Jumps to `fail` on miss.
    pub(super) fn emit_elem_set_fast(
        &mut self,
        fb: &mut FnBuilder,
        cx_local: u32,
        arr_u64: u32,
        idx_u32: u32,
        val_u64: u32,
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
        let flags = fb.add_local(Type::U32);
        fb.emit(lset(flags, load_u8_u32(lget(hdr), OBJ_HDR_FLAGS)));
        // Need (flags & 0x01) != 0 && (flags & 0xC0) == 0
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
        let cap = elem_cap_expr(lget(elog));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(idx_u32), cap, Type::U32),
            target: fail,
        });
        let estart = load_u32(lget(hdr), OBJ_HDR_ELEMENTS_START);
        let vals_ptr = load(MemType::Ptr, lget(hv), HV_VALUES_PTR, 8);
        let slot_ptr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            slot_ptr,
            ptr_elem_u32(vals_ptr, bin(BinaryOp::Add, estart, lget(idx_u32), Type::U32), 8),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                load_u64(lget(slot_ptr), 0),
                c_u64(VAL_EMPTY),
                Type::U64,
            ),
            target: fail,
        });
        fb.emit(store(MemType::I64, lget(slot_ptr), lget(val_u64), 0, 8));
    }

    pub(super) fn emit_typed_array_store(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        ptr_local: u32,
        idx_u32: u32,
        val_local: u32,
        val_ty: ValType,
        tk: TypedArrayKind,
    ) {
        let dummy = crate::ir::Expr::const_i32(0);
        match tk {
            TypedArrayKind::Int8 | TypedArrayKind::Uint8 => {
                let vi = self
                    .emit_coerce_local(fb, ctx, val_local, val_ty, ValType::I32, &dummy)
                    .unwrap();
                fb.emit(store(
                    MemType::U8,
                    ptr_elem_u32(lget(ptr_local), lget(idx_u32), 1),
                    lget(vi),
                    0,
                    1,
                ));
            }
            TypedArrayKind::Uint8Clamped => {
                let vf = self
                    .emit_coerce_local(fb, ctx, val_local, val_ty, ValType::F64, &dummy)
                    .unwrap();
                let clamped = fb.add_local(Type::I32);
                let l_zero = fb.fresh_label();
                let l_max = fb.fresh_label();
                let l_done = fb.fresh_label();
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Ne, lget(vf), lget(vf), Type::F64),
                    target: l_zero,
                });
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Le, lget(vf), c_f64(0.0), Type::F64),
                    target: l_zero,
                });
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Ge, lget(vf), c_f64(255.0), Type::F64),
                    target: l_max,
                });
                let rounded = fb.add_local(Type::F64);
                fb.emit(lset(
                    rounded,
                    super::ir_helpers::un(njvm_ir::UnaryOp::Nearest, lget(vf), Type::F64),
                ));
                fb.emit(lset(clamped, conv(Type::F64, Type::I32, lget(rounded))));
                fb.emit(Op::Jmp { target: l_done });
                fb.emit_label(l_zero);
                fb.emit(lset(clamped, c_i32(0)));
                fb.emit(Op::Jmp { target: l_done });
                fb.emit_label(l_max);
                fb.emit(lset(clamped, c_i32(255)));
                fb.emit_label(l_done);
                fb.emit(store(
                    MemType::U8,
                    ptr_elem_u32(lget(ptr_local), lget(idx_u32), 1),
                    lget(clamped),
                    0,
                    1,
                ));
            }
            TypedArrayKind::Int16 | TypedArrayKind::Uint16 => {
                let vi = self
                    .emit_coerce_local(fb, ctx, val_local, val_ty, ValType::I32, &dummy)
                    .unwrap();
                fb.emit(store(
                    MemType::U16,
                    ptr_elem_u32(lget(ptr_local), lget(idx_u32), 2),
                    lget(vi),
                    0,
                    2,
                ));
            }
            TypedArrayKind::Int32 | TypedArrayKind::Uint32 => {
                let vi = self
                    .emit_coerce_local(fb, ctx, val_local, val_ty, ValType::I32, &dummy)
                    .unwrap();
                fb.emit(store(
                    MemType::I32,
                    ptr_elem_u32(lget(ptr_local), lget(idx_u32), 4),
                    lget(vi),
                    0,
                    4,
                ));
            }
            TypedArrayKind::Float32 => {
                let vf = self
                    .emit_coerce_local(fb, ctx, val_local, val_ty, ValType::F64, &dummy)
                    .unwrap();
                let vf32 = conv(Type::F64, Type::F32, lget(vf));
                fb.emit(store(
                    MemType::F32,
                    ptr_elem_u32(lget(ptr_local), lget(idx_u32), 4),
                    vf32,
                    0,
                    4,
                ));
            }
            TypedArrayKind::Float64 => {
                let vf = self
                    .emit_coerce_local(fb, ctx, val_local, val_ty, ValType::F64, &dummy)
                    .unwrap();
                fb.emit(store(
                    MemType::F64,
                    ptr_elem_u32(lget(ptr_local), lget(idx_u32), 8),
                    lget(vf),
                    0,
                    8,
                ));
            }
            TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => {
                let vb = self
                    .emit_coerce_local(fb, ctx, val_local, val_ty, ValType::JsVal, &dummy)
                    .unwrap();
                fb.emit(store(
                    MemType::I64,
                    ptr_elem_u32(lget(ptr_local), lget(idx_u32), 8),
                    lget(vb),
                    0,
                    8,
                ));
            }
        }
    }

    pub(super) fn emit_strict_eq_locals(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        lhs: u32,
        lhs_ty: ValType,
        rhs: u32,
        rhs_ty: ValType,
    ) -> u32 {
        let out = fb.add_local(Type::I32);
        if lhs_ty == ValType::I32 && rhs_ty == ValType::I32 {
            fb.emit(lset(out, bin(BinaryOp::Eq, lget(lhs), lget(rhs), Type::I32)));
            return out;
        }
        if lhs_ty == ValType::F64 && rhs_ty == ValType::F64 {
            fb.emit(lset(out, bin(BinaryOp::Eq, lget(lhs), lget(rhs), Type::F64)));
            return out;
        }
        let dummy = crate::ir::Expr::const_undefined();
        let lb = self
            .emit_coerce_local(fb, ctx, lhs, lhs_ty, ValType::JsVal, &dummy)
            .unwrap();
        let rb = self
            .emit_coerce_local(fb, ctx, rhs, rhs_ty, ValType::JsVal, &dummy)
            .unwrap();
        let fn_se = self.mb.fn_strict_eq();
        let b8 = fb.add_local(Type::U8);
        fb.emit(call_c_op(
            fn_se,
            vec![lget(ctx.cx_local), lget(lb), lget(rb)],
            Some(b8),
        ));
        fb.emit(lset(
            out,
            bin(
                BinaryOp::Ne,
                conv(Type::U8, Type::I32, lget(b8)),
                c_i32(0),
                Type::I32,
            ),
        ));
        out
    }

    /// Emits a vectorizable unboxed-f64 AXPY fast path matching CBackend dense_axpy.
    fn emit_dense_axpy_fast_loop(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        axpy: &DenseAxpyHint,
        loop_end_lbl: njvm_ir::LabelId,
    ) -> Result<(), NjvmBackendError> {
        let Some(dst_fb) = ctx.fast_arrays.get(&axpy.dst).cloned() else {
            return Ok(());
        };
        let Some(src_fb) = ctx.fast_arrays.get(&axpy.src).cloned() else {
            return Ok(());
        };
        if dst_fb.typed.is_some() || src_fb.typed.is_some() {
            return Ok(());
        }

        let lim_v = self.emit_expr(fb, ctx, &axpy.limit)?;
        let lim_i = self.emit_coerce_local(fb, ctx, lim_v, axpy.limit.ty, ValType::I32, &axpy.limit)?;
        let sc_ty = ctx.func.locals[axpy.scalar.0 as usize].ty;

        let fallback = fb.fresh_label();
        let sc_f64 = fb.add_local(Type::F64);
        match sc_ty {
            ValType::F64 => {
                fb.emit(lset(sc_f64, ctx.read_local(fb, axpy.scalar)));
                let sc_bits = super::ir_helpers::bitcast(Type::F64, Type::U64, lget(sc_f64));
                let exp_mask = c_u64(0x7FF0_0000_0000_0000);
                fb.emit(Op::JmpIf {
                    cond: bin(
                        BinaryOp::Eq,
                        bin(BinaryOp::And, sc_bits, exp_mask.clone(), Type::U64),
                        exp_mask,
                        Type::U64,
                    ),
                    target: fallback,
                });
            }
            ValType::I32 => {
                fb.emit(lset(
                    sc_f64,
                    conv(Type::I32, Type::F64, ctx.read_local(fb, axpy.scalar)),
                ));
            }
            ValType::U32 => {
                fb.emit(lset(
                    sc_f64,
                    conv(Type::U32, Type::F64, ctx.read_local(fb, axpy.scalar)),
                ));
            }
            ValType::JsVal => {
                let sc_raw = fb.add_local(Type::U64);
                fb.emit(lset(sc_raw, ctx.read_local(fb, axpy.scalar)));
                let exp_mask = c_u64(0x7FF0_0000_0000_0000);
                fb.emit(Op::JmpIf {
                    cond: bin(
                        BinaryOp::Eq,
                        bin(BinaryOp::And, lget(sc_raw), exp_mask.clone(), Type::U64),
                        exp_mask,
                        Type::U64,
                    ),
                    target: fallback,
                });
                fb.emit(lset(sc_f64, raw_double_expr(lget(sc_raw))));
            }
            _ => return Ok(()),
        }

        let idx_i = fb.add_local(Type::I32);
        fb.emit(lset(idx_i, ctx.read_local(fb, axpy.idx)));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Lt, lget(idx_i), c_i32(0), Type::I32),
            target: fallback,
        });
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Le, lget(lim_i), lget(idx_i), Type::I32),
            target: fallback,
        });
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(dst_fb.ptr_local), c_null(), Type::Ptr),
            target: fallback,
        });
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(src_fb.ptr_local), c_null(), Type::Ptr),
            target: fallback,
        });
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                lget(dst_fb.ptr_local),
                lget(src_fb.ptr_local),
                Type::Ptr,
            ),
            target: fallback,
        });
        let lim_u = fb.add_local(Type::U32);
        fb.emit(lset(lim_u, conv(Type::I32, Type::U32, lget(lim_i))));
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Gt, lget(lim_u), lget(dst_fb.len_local), Type::U32),
            target: fallback,
        });
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Gt, lget(lim_u), lget(src_fb.len_local), Type::U32),
            target: fallback,
        });

        // Pre-scan: ensure all elements in dst[idx..limit] and src[idx..limit] are finite IEEE f64.
        // Uses pointer induction + hoisted exp_mask + 2x unrolling for minimal overhead.
        let exp_mask_l = fb.add_local(Type::U64);
        fb.emit(lset(exp_mask_l, c_u64(0x7FF0_0000_0000_0000)));
        let scan_k = fb.add_local(Type::I32);
        fb.emit(lset(scan_k, lget(idx_i)));
        let scan_dp = fb.add_local(Type::Ptr);
        let scan_sp = fb.add_local(Type::Ptr);
        let start_u = conv(Type::I32, Type::U32, lget(idx_i));
        fb.emit(lset(
            scan_dp,
            ptr_elem_u32(lget(dst_fb.ptr_local), start_u.clone(), 8),
        ));
        fb.emit(lset(
            scan_sp,
            ptr_elem_u32(lget(src_fb.ptr_local), start_u, 8),
        ));
        let scan2_lim = fb.add_local(Type::I32);
        fb.emit(lset(
            scan2_lim,
            bin(BinaryOp::Sub, lget(lim_i), c_i32(1), Type::I32),
        ));
        let scan2_head = fb.fresh_label();
        let scan_tail = fb.fresh_label();
        let scan_done = fb.fresh_label();
        fb.emit_label(scan2_head);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(scan_k), lget(scan2_lim), Type::I32),
            target: scan_tail,
        });
        // Check 2 elements from dst and 2 from src using bitwise trick:
        // ((w & exp_mask) == exp_mask) iff (((w & exp_mask) ^ exp_mask) == 0).
        let d0 = bin(
            BinaryOp::Eq,
            bin(BinaryOp::And, load_u64(lget(scan_dp), 0), lget(exp_mask_l), Type::U64),
            lget(exp_mask_l),
            Type::U64,
        );
        let s0 = bin(
            BinaryOp::Eq,
            bin(BinaryOp::And, load_u64(lget(scan_sp), 0), lget(exp_mask_l), Type::U64),
            lget(exp_mask_l),
            Type::U64,
        );
        let d1 = bin(
            BinaryOp::Eq,
            bin(BinaryOp::And, load_u64(lget(scan_dp), 8), lget(exp_mask_l), Type::U64),
            lget(exp_mask_l),
            Type::U64,
        );
        let s1 = bin(
            BinaryOp::Eq,
            bin(BinaryOp::And, load_u64(lget(scan_sp), 8), lget(exp_mask_l), Type::U64),
            lget(exp_mask_l),
            Type::U64,
        );
        let bad01 = bin(
            BinaryOp::Or,
            bin(BinaryOp::Or, d0, s0, Type::I32),
            bin(BinaryOp::Or, d1, s1, Type::I32),
            Type::I32,
        );
        fb.emit(Op::JmpIf {
            cond: bad01,
            target: fallback,
        });
        fb.emit(lset(scan_dp, ptr_add_const(lget(scan_dp), 16)));
        fb.emit(lset(scan_sp, ptr_add_const(lget(scan_sp), 16)));
        fb.emit(lset(
            scan_k,
            bin(BinaryOp::Add, lget(scan_k), c_i32(2), Type::I32),
        ));
        fb.emit(Op::Jmp { target: scan2_head });

        fb.emit_label(scan_tail);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(scan_k), lget(lim_i), Type::I32),
            target: scan_done,
        });
        let dt = bin(
            BinaryOp::Eq,
            bin(BinaryOp::And, load_u64(lget(scan_dp), 0), lget(exp_mask_l), Type::U64),
            lget(exp_mask_l),
            Type::U64,
        );
        let st = bin(
            BinaryOp::Eq,
            bin(BinaryOp::And, load_u64(lget(scan_sp), 0), lget(exp_mask_l), Type::U64),
            lget(exp_mask_l),
            Type::U64,
        );
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Or, dt, st, Type::I32),
            target: fallback,
        });
        fb.emit_label(scan_done);

        // Tight pure-F64 AXPY kernel (pointer-based, zero boxing, ready for NJVM O2+ auto-vectorization)
        let k_local = fb.add_local(Type::I32);
        fb.emit(lset(k_local, lget(idx_i)));
        let axpy_head = fb.fresh_label();
        let axpy_done = fb.fresh_label();
        fb.emit_label(axpy_head);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(k_local), lget(lim_i), Type::I32),
            target: axpy_done,
        });
        let ku = conv(Type::I32, Type::U32, lget(k_local));
        let dp = ptr_elem_u32(lget(dst_fb.ptr_local), ku.clone(), 8);
        let sp = ptr_elem_u32(lget(src_fb.ptr_local), ku, 8);
        let dv = load(MemType::F64, dp.clone(), 0, 8);
        let sv = load(MemType::F64, sp, 0, 8);
        let prod = bin(BinaryOp::Mul, lget(sc_f64), sv, Type::F64);
        let sum = bin(BinaryOp::Add, dv, prod, Type::F64);
        fb.emit(store(MemType::F64, dp, sum, 0, 8));
        fb.emit(lset(
            k_local,
            bin(BinaryOp::Add, lget(k_local), c_i32(1), Type::I32),
        ));
        fb.emit(Op::Jmp { target: axpy_head });
        fb.emit_label(axpy_done);

        ctx.write_local(fb, axpy.idx, lget(lim_i));
        fb.emit(Op::Jmp {
            target: loop_end_lbl,
        });
        fb.emit_label(fallback);
        Ok(())
    }
}

fn can_emit_dense_number(ctx: &FnCtx<'_>, expr: &Expr, index: LocalId) -> bool {
    match &expr.kind {
        ExprKind::Local(_) if expr.ty == ValType::JsVal => true,
        ExprKind::ElemGet {
            container,
            index: key,
            typed: None,
            ..
        } if matches!(key.kind, ExprKind::Local(id) if id == index) => {
            let ExprKind::Local(cid) = container.kind else {
                return false;
            };
            matches!(ctx.fast_arrays.get(&cid), Some(fb) if fb.typed.is_none())
        }
        ExprKind::Unary {
            op: UnOp::JsToNumber,
            arg,
            ..
        }
        | ExprKind::Convert {
            op: ConvertOp::BoxF64,
            arg,
        } => can_emit_dense_number(ctx, arg, index),
        ExprKind::Binary { op, lhs, rhs, .. } => {
            matches!(
                op,
                BinOp::JsAdd | BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div
            ) && can_emit_dense_number(ctx, lhs, index)
                && can_emit_dense_number(ctx, rhs, index)
        }
        _ => false,
    }
}

fn emit_dense_number(
    fb: &mut FnBuilder,
    ctx: &FnCtx<'_>,
    expr: &Expr,
    index: LocalId,
    idx_u32: u32,
    fail: njvm_ir::LabelId,
) -> u32 {
    match &expr.kind {
        ExprKind::Local(lid) => {
            let raw = fb.add_local(Type::U64);
            fb.emit(lset(raw, ctx.read_local(fb, *lid)));
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Ge, lget(raw), c_u64(BOXED_MIN), Type::U64),
                target: fail,
            });
            let out = fb.add_local(Type::F64);
            fb.emit(lset(out, raw_double_expr(lget(raw))));
            out
        }
        ExprKind::ElemGet { container, .. } => {
            let ExprKind::Local(cid) = container.kind else {
                unreachable!()
            };
            let fa = &ctx.fast_arrays[&cid];
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Eq, lget(fa.ptr_local), c_null(), Type::Ptr),
                target: fail,
            });
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Ge, lget(idx_u32), lget(fa.len_local), Type::U32),
                target: fail,
            });
            let raw = fb.add_local(Type::U64);
            fb.emit(lset(
                raw,
                load_u64(ptr_elem_u32(lget(fa.ptr_local), lget(idx_u32), 8), 0),
            ));
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Ge, lget(raw), c_u64(BOXED_MIN), Type::U64),
                target: fail,
            });
            let out = fb.add_local(Type::F64);
            fb.emit(lset(out, raw_double_expr(lget(raw))));
            out
        }
        ExprKind::Unary {
            op: UnOp::JsToNumber,
            arg,
            ..
        }
        | ExprKind::Convert {
            op: ConvertOp::BoxF64,
            arg,
        } => emit_dense_number(fb, ctx, arg, index, idx_u32, fail),
        ExprKind::Binary { op, lhs, rhs, .. } => {
            let l = emit_dense_number(fb, ctx, lhs, index, idx_u32, fail);
            let r = emit_dense_number(fb, ctx, rhs, index, idx_u32, fail);
            let nop = match op {
                BinOp::JsAdd | BinOp::Add => BinaryOp::Add,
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

fn collect_soa_stmts(stmts: &[Stmt], used: &mut HashSet<SoaId>, mutated: &mut HashSet<SoaId>) {
    for s in stmts {
        match &s.kind {
            StmtKind::Expr(e)
            | StmtKind::AssignLocal { value: e, .. }
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. } => collect_soa_expr(e, used, mutated),
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                collect_soa_expr(object, used, mutated);
                if let PropKey::Computed(k) = key {
                    collect_soa_expr(k, used, mutated);
                }
                collect_soa_expr(value, used, mutated);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                collect_soa_expr(container, used, mutated);
                collect_soa_expr(index, used, mutated);
                collect_soa_expr(value, used, mutated);
            }
            StmtKind::Block { body, .. } => collect_soa_stmts(body, used, mutated),
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_soa_expr(cond, used, mutated);
                collect_soa_stmts(then_body, used, mutated);
                if let Some(eb) = else_body {
                    collect_soa_stmts(eb, used, mutated);
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond {
                    collect_soa_expr(c, used, mutated);
                }
                collect_soa_stmts(body, used, mutated);
                if let Some(upd) = update {
                    collect_soa_stmts(upd, used, mutated);
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                collect_soa_expr(subject, used, mutated);
                for c in cases {
                    collect_soa_expr(&c.test, used, mutated);
                    collect_soa_stmts(&c.body, used, mutated);
                }
                if let Some(db) = default_body {
                    collect_soa_stmts(db, used, mutated);
                }
            }
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    collect_soa_expr(v, used, mutated);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                collect_soa_stmts(try_body, used, mutated);
                if let Some(cb) = catch_body {
                    collect_soa_stmts(cb, used, mutated);
                }
                if let Some(fb) = finally_body {
                    collect_soa_stmts(fb, used, mutated);
                }
            }
            StmtKind::SoaSet {
                soa, index, value, ..
            } => {
                used.insert(*soa);
                collect_soa_expr(index, used, mutated);
                collect_soa_expr(value, used, mutated);
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
        }
    }
}

fn collect_soa_expr(expr: &Expr, used: &mut HashSet<SoaId>, mutated: &mut HashSet<SoaId>) {
    match &expr.kind {
        ExprKind::SoaPush { soa, fields } => {
            used.insert(*soa);
            mutated.insert(*soa);
            for f in fields {
                collect_soa_expr(f, used, mutated);
            }
        }
        ExprKind::SoaReset { soa } => {
            used.insert(*soa);
            mutated.insert(*soa);
        }
        ExprKind::SoaGet { soa, index, .. } => {
            used.insert(*soa);
            collect_soa_expr(index, used, mutated);
        }
        ExprKind::SoaLen { soa } => {
            used.insert(*soa);
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_soa_expr(lhs, used, mutated);
            collect_soa_expr(rhs, used, mutated);
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. } => collect_soa_expr(arg, used, mutated),
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_soa_expr(cond, used, mutated);
            collect_soa_expr(then_expr, used, mutated);
            collect_soa_expr(else_expr, used, mutated);
        }
        ExprKind::NewObj { values, .. }
        | ExprKind::NewArray {
            elements: values, ..
        }
        | ExprKind::CallDirect { args: values, .. }
        | ExprKind::CallAbi { args: values, .. }
        | ExprKind::MakeClosure {
            captures: values, ..
        } => {
            for v in values {
                collect_soa_expr(v, used, mutated);
            }
        }
        ExprKind::PropGet { object, key, .. } => {
            collect_soa_expr(object, used, mutated);
            if let PropKey::Computed(k) = key {
                collect_soa_expr(k, used, mutated);
            }
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            collect_soa_expr(container, used, mutated);
            collect_soa_expr(index, used, mutated);
        }
        ExprKind::LenGet { container } => collect_soa_expr(container, used, mutated),
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            collect_soa_expr(callee, used, mutated);
            if let Some(t) = this_arg {
                collect_soa_expr(t, used, mutated);
            }
            for a in args {
                collect_soa_expr(a, used, mutated);
            }
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            collect_soa_expr(array, used, mutated);
            for c in captures {
                collect_soa_expr(c, used, mutated);
            }
            if let Some(i) = init {
                collect_soa_expr(i, used, mutated);
            }
        }
        ExprKind::ArrayPush1 { array, value, .. } => {
            collect_soa_expr(array, used, mutated);
            collect_soa_expr(value, used, mutated);
        }
        ExprKind::StrCharCodeAt { string, index, .. } => {
            collect_soa_expr(string, used, mutated);
            collect_soa_expr(index, used, mutated);
        }
        ExprKind::ArrayFilterMapReduce {
            array,
            filter_caps,
            map_caps,
            reduce_caps,
            init,
            ..
        } => {
            collect_soa_expr(array, used, mutated);
            for c in filter_caps.iter().chain(map_caps).chain(reduce_caps) {
                collect_soa_expr(c, used, mutated);
            }
            collect_soa_expr(init, used, mutated);
        }
        ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => {
            collect_soa_expr(array, used, mutated);
            for c in filter_caps {
                collect_soa_expr(c, used, mutated);
            }
        }
        ExprKind::RawMemLoad { ptr, offset, .. } => {
            collect_soa_expr(ptr, used, mutated);
            collect_soa_expr(offset, used, mutated);
        }
        ExprKind::RawMemStore {
            ptr, offset, value, ..
        } => {
            collect_soa_expr(ptr, used, mutated);
            collect_soa_expr(offset, used, mutated);
            collect_soa_expr(value, used, mutated);
        }
        ExprKind::NumStrLen { value, .. } => collect_soa_expr(value, used, mutated),
        ExprKind::NumStrCharCodeAt { value, index, .. } => {
            collect_soa_expr(value, used, mutated);
            collect_soa_expr(index, used, mutated);
        }
        ExprKind::Const(_)
        | ExprKind::Local(_)
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::This => {}
    }
}
