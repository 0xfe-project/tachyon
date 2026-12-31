//! Structured AOT IR statement lowering for `NjvmBackend`.

use njvm_ir::{BinaryOp, Expr as NExpr, MemType, Op, Type};
use tachyon_frontend::TypedArrayKind;

use std::collections::HashSet;

use crate::ir::{
    BinOp, ConstLit, ConvertOp, DenseAxpyHint, Expr, ExprKind, LocalId, PropKey, SoaId, Stmt,
    StmtKind, UnOp, ValType,
};

use super::abi::{
    BOXED_MIN, HV_OBJECTS_LEN, HV_OBJECTS_PTR, HV_SHAPE_EPOCH, HV_VALUES_PTR, OBJ_HDR_ELEMENTS_LOG,
    OBJ_HDR_ELEMENTS_START, OBJ_HDR_FLAGS, OBJ_HDR_KIND, OBJ_HDR_PAYLOAD, OBJ_HDR_SHAPE,
    OBJ_HDR_SIZE, OBJ_HDR_SLOTS_LOG, OBJ_HDR_SLOTS_START, PROP_IC_EPOCH, PROP_IC_SHAPES,
    PROP_IC_SLOTS, SOA_CAP, SOA_DATA, SOA_LEN, STATUS_OK, TAG_OBJECT_HI, VAL_EMPTY,
};
use super::ir_helpers::{
    FnBuilder, bin, c_f64, c_i32, c_null, c_u32, c_u64, call_c_op, conv, elem_cap_expr, is_f64_val,
    is_int32_val, is_tag_hi, lget, load, load_heap_view, load_u8_u32, load_u32, load_u64, lset,
    ptr_add_const, ptr_add_u64, ptr_elem_u32, raw_double_expr, store,
};
use super::{FastBufLocals, FastObjLocals, FnCtx, HoistedSoaLocals, NjvmBackendError, NjvmEmitter};

impl<'a> NjvmEmitter<'a> {
    /// Emits a devirtualized, zero-allocation `r = g.next([arg])` into scalar-replaced
    /// `(sir.val_root_slot, sir.done_local)` with shape + proto_epoch guards and full
    /// spec-compliant slow fallback.
    fn emit_fast_gen_next_unboxed(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        sir: super::ScalarIterResult,
        arg_expr: Option<&Expr>,
    ) -> Result<(), NjvmBackendError> {
        let fg = ctx.fast_gens[&sir.gen_local];
        let s_off = ctx
            .root_slots_off
            .expect("scalar iter result requires root frame");
        let val_slot_off = s_off + sir.val_root_slot * 8;

        // Evaluate optional argument first (and box to JsVal)
        let (arg_u64, has_arg) = if let Some(ae) = arg_expr {
            let av = self.emit_expr(fb, ctx, ae)?;
            let ab = self.emit_box_jsval(fb, ctx, av, ae)?;
            (ab, 1u32)
        } else {
            let u = fb.add_local(Type::U64);
            fb.emit(lset(u, c_u64(super::abi::VAL_UNDEFINED)));
            (u, 0u32)
        };

        let g_val = fb.add_local(Type::U64);
        fb.emit(lset(g_val, ctx.read_local(fb, sir.gen_local)));

        let need_prepare = fb.fresh_label();
        let slow_path = fb.fresh_label();
        let fast_ready = fb.fresh_label();
        let is_completed = fb.fresh_label();
        let is_yield = fb.fresh_label();
        let done_lbl = fb.fresh_label();

        // Fast guard: slots_ptr != null && hv.proto_epoch == fg.epoch_local && hdr(g).shape == fg.shape_local
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                conv(Type::Ptr, Type::U64, lget(fg.slots_ptr_local)),
                c_u64(0),
                Type::U64,
            ),
            target: need_prepare,
        });
        let hv = fb.add_local(Type::Ptr);
        fb.emit(lset(hv, load_heap_view(lget(ctx.cx_local))));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                load_u32(lget(hv), super::abi::HV_PROTO_EPOCH),
                lget(fg.epoch_local),
                Type::U32,
            ),
            target: need_prepare,
        });
        let oid = fb.add_local(Type::U32);
        fb.emit(lset(oid, conv(Type::U64, Type::U32, lget(g_val))));
        let objs_ptr = load(MemType::Ptr, lget(hv), HV_OBJECTS_PTR, 8);
        let hdr = ptr_elem_u32(objs_ptr, lget(oid), u64::from(OBJ_HDR_SIZE));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                load_u32(hdr, OBJ_HDR_SHAPE),
                lget(fg.shape_local),
                Type::U32,
            ),
            target: need_prepare,
        });
        fb.emit(Op::Jmp { target: fast_ready });

        // Prepare cache once per generator lifetime (or after prototype mutation)
        fb.emit_label(need_prepare);
        let saved_prep = ctx.push_temp_roots(fb, &[lget(arg_u64)]);
        let ok_prep = fb.add_local(Type::I32);
        let fn_prep = self.mb.fn_gen_next_prepare();
        fb.emit(call_c_op(
            fn_prep,
            vec![
                lget(ctx.cx_local),
                lget(g_val),
                NExpr::FuncAddr(fg.resume_idx),
                fb.frame_ptr(ctx.scratch_ptr_off),
                fb.frame_ptr(ctx.scratch_u32_off),
                fb.frame_ptr(ctx.scratch_u8_off),
            ],
            Some(ok_prep),
        ));
        ctx.pop_temp_roots(fb, saved_prep);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(ok_prep), c_i32(0), Type::I32),
            target: slow_path,
        });
        fb.emit(lset(
            fg.slots_ptr_local,
            load(MemType::Ptr, fb.frame_ptr(ctx.scratch_ptr_off), 0, 8),
        ));
        fb.emit(lset(
            fg.shape_local,
            load_u32(fb.frame_ptr(ctx.scratch_u32_off), 0),
        ));
        fb.emit(lset(
            fg.epoch_local,
            load_u32(fb.frame_ptr(ctx.scratch_u8_off), 0),
        ));

        // Fast resume: check lifecycle state in slots_ptr[1] (offset 8)
        fb.emit_label(fast_ready);
        let life_state = fb.add_local(Type::U32);
        fb.emit(lset(life_state, load_u32(lget(fg.slots_ptr_local), 8)));
        // COMPLETED (3) -> { value: undefined, done: true }
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, lget(life_state), c_u32(3), Type::U32),
            target: is_completed,
        });
        // EXECUTING (2) or unexpected (> 1) -> slow path (throws TypeError)
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Gt, lget(life_state), c_u32(1), Type::U32),
            target: slow_path,
        });

        // mode = (life_state == 0) ? 0 (START) : 1 (NEXT)
        let mode = fb.add_local(Type::U32);
        let input = fb.add_local(Type::U64);
        let is_start = bin(BinaryOp::Eq, lget(life_state), c_u32(0), Type::U32);
        fb.emit(lset(
            mode,
            super::ir_helpers::sel(is_start.clone(), c_u32(0), c_u32(1)),
        ));
        fb.emit(lset(
            input,
            super::ir_helpers::sel(is_start, c_u64(super::abi::VAL_UNDEFINED), lget(arg_u64)),
        ));

        // Mark lifecycle state = EXECUTING (2) in slots_ptr[1]
        fb.emit(store(
            MemType::I64,
            lget(fg.slots_ptr_local),
            c_u64(super::abi::TAG_INT32 | 2u64),
            8,
            8,
        ));

        // Direct native call to resume_idx(cx, slots_ptr, input, mode, &out_kind, &out_val)
        let out_kind_off = fb.alloc_frame_slot(4, 4);
        let out_val_off = fb.alloc_frame_slot(8, 8);
        fb.emit(lset(
            ctx.st_local,
            NExpr::Call {
                func_idx: fg.resume_idx,
                args: vec![
                    lget(ctx.cx_local),
                    lget(fg.slots_ptr_local),
                    lget(input),
                    lget(mode),
                    fb.frame_ptr(out_kind_off),
                    fb.frame_ptr(out_val_off),
                ],
            },
        ));

        let resume_ok = fb.fresh_label();
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                lget(ctx.st_local),
                c_i32(STATUS_OK),
                Type::I32,
            ),
            target: resume_ok,
        });
        // Exception thrown inside generator: complete it and propagate error
        let fn_comp_err = self.mb.fn_coro_complete();
        fb.emit(call_c_op(
            fn_comp_err,
            vec![lget(ctx.cx_local), lget(g_val)],
            None,
        ));
        fb.emit(Op::Jmp {
            target: ctx.err_target(),
        });

        fb.emit_label(resume_ok);
        let out_kind = load_u32(fb.frame_ptr(out_kind_off), 0);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Eq, out_kind, c_u32(1), Type::U32),
            target: is_yield,
        });

        // Completed (out_kind == 0): complete generator, set val = out_val, done = 1
        let final_val = load_u64(fb.frame_ptr(out_val_off), 0);
        fb.emit(store(
            MemType::I64,
            fb.frame_ptr(val_slot_off),
            final_val,
            0,
            8,
        ));
        fb.emit(lset(sir.done_local, c_i32(1)));
        let fn_comp = self.mb.fn_coro_complete();
        fb.emit(call_c_op(
            fn_comp,
            vec![lget(ctx.cx_local), lget(g_val)],
            None,
        ));
        fb.emit(Op::Jmp { target: done_lbl });

        // Yielded (out_kind == 1): set lifecycle state = YIELD (1), val = out_val, done = 0
        fb.emit_label(is_yield);
        fb.emit(store(
            MemType::I64,
            lget(fg.slots_ptr_local),
            c_u64(super::abi::TAG_INT32 | 1u64),
            8,
            8,
        ));
        let yield_val = load_u64(fb.frame_ptr(out_val_off), 0);
        fb.emit(store(
            MemType::I64,
            fb.frame_ptr(val_slot_off),
            yield_val,
            0,
            8,
        ));
        fb.emit(lset(sir.done_local, c_i32(0)));
        fb.emit(Op::Jmp { target: done_lbl });

        // Already completed
        fb.emit_label(is_completed);
        fb.emit(store(
            MemType::I64,
            fb.frame_ptr(val_slot_off),
            c_u64(super::abi::VAL_UNDEFINED),
            0,
            8,
        ));
        fb.emit(lset(sir.done_local, c_i32(1)));
        fb.emit(Op::Jmp { target: done_lbl });

        // Slow spec-compliant fallback
        fb.emit_label(slow_path);
        let saved_slow = ctx.push_temp_roots(fb, &[lget(arg_u64)]);
        let fn_slow = self.mb.fn_gen_next_unboxed_slow();
        fb.emit(call_c_op(
            fn_slow,
            vec![
                lget(ctx.cx_local),
                lget(g_val),
                lget(arg_u64),
                c_u32(has_arg),
                fb.frame_ptr(ctx.scratch_u64_off),
                fb.frame_ptr(ctx.scratch_u32_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved_slow);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit(store(
            MemType::I64,
            fb.frame_ptr(val_slot_off),
            load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0),
            0,
            8,
        ));
        fb.emit(lset(
            sir.done_local,
            load(MemType::I32, fb.frame_ptr(ctx.scratch_u32_off), 0, 4),
        ));

        fb.emit_label(done_lbl);
        Ok(())
    }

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
                && let StmtKind::Return {
                    value: Some(ret_expr),
                } = &stmts[i + 1].kind
                && let ExprKind::UpvalueGet { slot: rslot } = ret_expr.kind
                && *slot == rslot
            {
                let val_l = self.emit_expr(fb, ctx, value)?;
                let vbox = self.emit_box_jsval(fb, ctx, val_l, value)?;
                fb.emit_upvalue_set(ctx.cx_local, *slot, lget(vbox));
                if let Some(rv) = ctx.ret_val_local {
                    let ret_ty = ctx.func.return_type;
                    let dummy = Expr::const_undefined();
                    let coerced =
                        self.emit_coerce_local(fb, ctx, vbox, ValType::JsVal, ret_ty, &dummy)?;
                    fb.emit(lset(rv, lget(coerced)));
                }
                fb.emit(Op::Jmp {
                    target: ctx.done_label,
                });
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
                if let Some(sir) = ctx.scalar_iter_results.get(local).copied()
                    && let ExprKind::CallDynamic { args, .. } = &value.kind
                {
                    self.emit_fast_gen_next_unboxed(fb, ctx, sir, args.first())?;
                    return Ok(());
                }
                let decl = &ctx.func.locals[local.0 as usize];
                let val_l = self.emit_expr(fb, ctx, value)?;
                let coerced = self.emit_coerce_local(fb, ctx, val_l, value.ty, decl.ty, value)?;
                ctx.write_local(fb, *local, lget(coerced));
                if let Some(fg) = ctx.fast_gens.get(local).copied() {
                    fb.emit(lset(fg.slots_ptr_local, c_null()));
                }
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
                let else_lbl = fb.fresh_label();
                let end_lbl = fb.fresh_label();
                let false_target = if else_body.is_some() {
                    else_lbl
                } else {
                    end_lbl
                };
                self.emit_branch_if_falsy(fb, ctx, cond, false_target)?;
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
                            fb.emit(lset(
                                data_local,
                                load(MemType::Ptr, buf.clone(), SOA_DATA, 8),
                            ));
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
                } else if hoisted_containers.is_empty() && hoisted_objects.is_empty() {
                    // Loop Versioning (Bun-style): try a pure-I64 fast version with entry
                    // integer-range guards and zero-side-effect fallback/iteration-restart.
                    self.try_emit_versioned_i64_loop(
                        fb,
                        ctx,
                        cond.as_ref(),
                        body,
                        update.as_deref(),
                        end_lbl,
                    );
                } else if !hoisted_containers.is_empty()
                    && hoisted_objects.is_empty()
                    && !self.try_emit_versioned_closure_loop(
                        fb,
                        ctx,
                        cond.as_ref(),
                        body,
                        update.as_deref(),
                        end_lbl,
                    )
                {
                    self.try_emit_versioned_numeric_array_loop(
                        fb,
                        ctx,
                        cond.as_ref(),
                        body,
                        update.as_deref(),
                        end_lbl,
                    );
                }

                ctx.break_targets.push((*label, end_lbl));
                ctx.continue_targets.push((*label, cont_lbl));

                fb.emit_label(head_lbl);
                if let Some(c) = cond {
                    self.emit_branch_if_falsy(fb, ctx, c, end_lbl)?;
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
                default_index,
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

                // Emit case bodies and default body in original source order so fallthrough
                // across `default:` (both into and out of `default:`) matches ECMAScript.
                let def_pos = default_index.unwrap_or(cases.len());
                for (i, case) in cases.iter().enumerate() {
                    if i == def_pos
                        && let Some(db) = default_body
                    {
                        fb.emit_label(default_lbl);
                        for s in db {
                            self.emit_stmt(fb, ctx, s)?;
                        }
                    }
                    fb.emit_label(case_lbls[i]);
                    for s in &case.body {
                        self.emit_stmt(fb, ctx, s)?;
                    }
                }
                if def_pos >= cases.len()
                    && let Some(db) = default_body
                {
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
                let target_idx = match label {
                    None => ctx.break_targets.len().checked_sub(1),
                    Some(lbl) => ctx
                        .break_targets
                        .iter()
                        .rposition(|(l, _)| *l == Some(*lbl)),
                }
                .ok_or_else(|| NjvmBackendError {
                    message: format!("unresolved break label {:?}", label),
                })?;
                let target = ctx.break_targets[target_idx].1;
                if let Some(frame) = ctx.finally_stack.last_mut()
                    && target_idx < frame.break_depth
                {
                    let code = match frame.exit_targets.iter().position(|&t| t == target) {
                        Some(pos) => 3 + pos as i32,
                        None => {
                            let pos = frame.exit_targets.len();
                            frame.exit_targets.push(target);
                            3 + pos as i32
                        }
                    };
                    let pk = frame.pending_kind;
                    let fl = frame.finally_lbl;
                    fb.emit(lset(pk, c_i32(code)));
                    fb.emit(Op::Jmp { target: fl });
                    return Ok(());
                }
                fb.emit(Op::Jmp { target });
                Ok(())
            }
            StmtKind::Continue { label } => {
                let target_idx = match label {
                    None => ctx.continue_targets.len().checked_sub(1),
                    Some(lbl) => ctx
                        .continue_targets
                        .iter()
                        .rposition(|(l, _)| *l == Some(*lbl)),
                }
                .ok_or_else(|| NjvmBackendError {
                    message: format!("unresolved continue label {:?}", label),
                })?;
                let target = ctx.continue_targets[target_idx].1;
                if let Some(frame) = ctx.finally_stack.last_mut()
                    && target_idx < frame.continue_depth
                {
                    let code = match frame.exit_targets.iter().position(|&t| t == target) {
                        Some(pos) => 3 + pos as i32,
                        None => {
                            let pos = frame.exit_targets.len();
                            frame.exit_targets.push(target);
                            3 + pos as i32
                        }
                    };
                    let pk = frame.pending_kind;
                    let fl = frame.finally_lbl;
                    fb.emit(lset(pk, c_i32(code)));
                    fb.emit(Op::Jmp { target: fl });
                    return Ok(());
                }
                fb.emit(Op::Jmp { target });
                Ok(())
            }
            StmtKind::Suspend {
                kind,
                value,
                result_local,
                state_id,
            } => {
                // 1. Evaluate suspend expression and box to JsVal.
                // Fast path: when suspending at `await Promise.resolve(arg)` and global
                // Promise/Promise.resolve are pristine, evaluate `arg` directly (zero wrapper Promise).
                let promise_resolve_arg = if *kind == crate::ir::SuspendKind::Await
                    && let ExprKind::CallDynamic {
                        callee,
                        this_arg: Some(this_e),
                        args,
                        is_new: false,
                        ..
                    } = &value.kind
                    && args.len() == 1
                    && let ExprKind::GlobalGet { name: p_name } = this_e.kind
                    && self
                        .aot_module
                        .strings
                        .get(p_name.0 as usize)
                        .map(String::as_str)
                        == Some("Promise")
                    && let ExprKind::PropGet {
                        object,
                        key: PropKey::Named(r_name),
                        ..
                    } = &callee.kind
                    && let ExprKind::GlobalGet { name: op_name } = object.kind
                    && op_name == p_name
                    && self
                        .aot_module
                        .strings
                        .get(r_name.0 as usize)
                        .map(String::as_str)
                        == Some("resolve")
                {
                    Some(&args[0])
                } else {
                    None
                };
                let vbox = if let Some(arg_expr) = promise_resolve_arg {
                    let res_box = fb.add_local(Type::U64);
                    let slow_lbl = fb.fresh_label();
                    let got_lbl = fb.fresh_label();
                    let is_pristine = fb.add_local(Type::I32);
                    let fn_pr = self.mb.fn_is_pristine_promise_resolve();
                    fb.emit(call_c_op(
                        fn_pr,
                        vec![lget(ctx.cx_local)],
                        Some(is_pristine),
                    ));
                    fb.emit(Op::JmpIf {
                        cond: bin(BinaryOp::Eq, lget(is_pristine), c_i32(0), Type::I32),
                        target: slow_lbl,
                    });
                    let av = self.emit_expr(fb, ctx, arg_expr)?;
                    let ab = self.emit_box_jsval(fb, ctx, av, arg_expr)?;
                    fb.emit(lset(res_box, lget(ab)));
                    fb.emit(Op::Jmp { target: got_lbl });
                    fb.emit_label(slow_lbl);
                    let v = self.emit_expr(fb, ctx, value)?;
                    let vb = self.emit_box_jsval(fb, ctx, v, value)?;
                    fb.emit(lset(res_box, lget(vb)));
                    fb.emit_label(got_lbl);
                    res_box
                } else {
                    let v = self.emit_expr(fb, ctx, value)?;
                    self.emit_box_jsval(fb, ctx, v, value)?
                };
                let coro = ctx
                    .coro
                    .as_ref()
                    .expect("StmtKind::Suspend outside coroutine resume function");
                let slots_ptr_local = coro.slots_ptr_local;
                let input_val_local = coro.input_val_local;
                let resume_mode_local = coro.resume_mode_local;
                let out_kind_local = coro.out_kind_local;
                let resume_lbl = coro.resume_labels[state_id];
                let live_frame_slots: Vec<(LocalId, u32)> = coro
                    .live_at_state
                    .get(state_id)
                    .map(|list| {
                        list.iter()
                            .filter_map(|lid| coro.local_frame_slots.get(lid).map(|&s| (*lid, s)))
                            .collect()
                    })
                    .unwrap_or_default();

                // 2. Spill only locals live across this suspend point directly into slots_ptr[1 + fslot]
                for (lid, fslot) in live_frame_slots {
                    let decl = &ctx.func.locals[lid.0 as usize];
                    let raw_expr = match decl.ty {
                        ValType::JsVal => ctx.read_local(fb, lid),
                        ValType::I32 => super::ir_helpers::box_i32_expr(ctx.read_local(fb, lid)),
                        ValType::U32 => super::ir_helpers::box_u32_expr(ctx.read_local(fb, lid)),
                        ValType::F64 => {
                            let b = fb.add_local(Type::U64);
                            fb.emit_box_f64_into(ctx.read_local(fb, lid), b);
                            lget(b)
                        }
                        ValType::Ptr | ValType::None => c_u64(super::abi::VAL_UNDEFINED),
                    };
                    fb.emit(store(
                        MemType::I64,
                        lget(slots_ptr_local),
                        raw_expr,
                        (2 + fslot) * 8,
                        8,
                    ));
                }

                // 3. Save sm_state = *state_id directly as GC-safe SMI at slots_ptr[0]
                fb.emit(store(
                    MemType::I64,
                    lget(slots_ptr_local),
                    c_u64(super::abi::TAG_INT32 | (*state_id as u64)),
                    0,
                    8,
                ));

                // 4. Write out_kind (1 = YIELD, 2 = AWAIT) and ret_val = vbox, then jump to done_label
                let kind_code = match kind {
                    crate::ir::SuspendKind::Yield => 1u32,
                    crate::ir::SuspendKind::Await => 2u32,
                };
                fb.emit(lset(out_kind_local, c_u32(kind_code)));
                if let Some(rv) = ctx.ret_val_local {
                    fb.emit(lset(rv, lget(vbox)));
                }
                fb.emit(Op::Jmp {
                    target: ctx.done_label,
                });

                // 5. Resume point label
                fb.emit_label(resume_lbl);

                // Check resume_mode: 3 = THROW -> throw input_val
                let not_throw_lbl = fb.fresh_label();
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Ne, lget(resume_mode_local), c_u32(3), Type::U32),
                    target: not_throw_lbl,
                });
                let fn_throw = self.mb.fn_throw();
                fb.emit(call_c_op(
                    fn_throw,
                    vec![lget(ctx.cx_local), lget(input_val_local)],
                    Some(ctx.st_local),
                ));
                fb.emit(Op::Jmp {
                    target: ctx.err_target(),
                });
                fb.emit_label(not_throw_lbl);

                // Check resume_mode: 2 = RETURN -> run finally_stack or complete with input_val
                let not_return_lbl = fb.fresh_label();
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Ne, lget(resume_mode_local), c_u32(2), Type::U32),
                    target: not_return_lbl,
                });
                fb.emit(lset(out_kind_local, c_u32(0)));
                if let Some(rv) = ctx.ret_val_local {
                    fb.emit(lset(rv, lget(input_val_local)));
                }
                if let Some(frame) = ctx.finally_stack.last() {
                    let pk = frame.pending_kind;
                    let fl = frame.finally_lbl;
                    fb.emit(lset(pk, c_i32(2)));
                    fb.emit(Op::Jmp { target: fl });
                } else {
                    fb.emit(Op::Jmp {
                        target: ctx.done_label,
                    });
                }
                fb.emit_label(not_return_lbl);

                // Normal resumption (NEXT / FULFILLED): write input_val into result_local
                ctx.write_local(fb, *result_local, lget(input_val_local));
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
                if let Some(coro) = &ctx.coro {
                    fb.emit(lset(coro.out_kind_local, c_u32(0)));
                }
                if let Some(frame) = ctx.finally_stack.last() {
                    let pk = frame.pending_kind;
                    let fl = frame.finally_lbl;
                    fb.emit(lset(pk, c_i32(2)));
                    fb.emit(Op::Jmp { target: fl });
                    return Ok(());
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
                let pending_kind = if finally_body.is_some() {
                    let pk = fb.add_local(Type::I32);
                    fb.emit(lset(pk, c_i32(0)));
                    ctx.finally_stack.push(super::FinallyFrame {
                        finally_lbl,
                        pending_kind: pk,
                        break_depth: ctx.break_targets.len(),
                        continue_depth: ctx.continue_targets.len(),
                        exit_targets: Vec::new(),
                    });
                    Some(pk)
                } else {
                    None
                };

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
                    if let Some(pk) = pending_kind {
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
                        fb.emit(lset(pk, c_i32(1)));
                        fb.emit(lset(ctx.st_local, c_i32(STATUS_OK)));
                    } else {
                        for s in cb {
                            self.emit_stmt(fb, ctx, s)?;
                        }
                    }
                } else {
                    fb.emit(lset(pending_err, lget(ctx.st_local)));
                    if let Some(pk) = pending_kind {
                        fb.emit(lset(pk, c_i32(1)));
                    }
                    fb.emit(lset(ctx.st_local, c_i32(STATUS_OK)));
                }

                let popped_frame = if pending_kind.is_some() {
                    ctx.finally_stack.pop()
                } else {
                    None
                };

                fb.emit_label(finally_lbl);
                if let Some(fin) = finally_body {
                    for s in fin {
                        self.emit_stmt(fb, ctx, s)?;
                    }
                }
                let ok_lbl = fb.fresh_label();
                if let Some(frame) = popped_frame {
                    let pk = frame.pending_kind;
                    fb.emit(Op::JmpIf {
                        cond: bin(BinaryOp::Eq, lget(pk), c_i32(0), Type::I32),
                        target: ok_lbl,
                    });
                    let not_err_lbl = fb.fresh_label();
                    fb.emit(Op::JmpIf {
                        cond: bin(BinaryOp::Ne, lget(pk), c_i32(1), Type::I32),
                        target: not_err_lbl,
                    });
                    fb.emit(lset(ctx.st_local, lget(pending_err)));
                    fb.emit(Op::Jmp {
                        target: ctx.err_target(),
                    });
                    fb.emit_label(not_err_lbl);
                    let not_ret_lbl = fb.fresh_label();
                    fb.emit(Op::JmpIf {
                        cond: bin(BinaryOp::Ne, lget(pk), c_i32(2), Type::I32),
                        target: not_ret_lbl,
                    });
                    if let Some(outer) = ctx.finally_stack.last() {
                        fb.emit(lset(outer.pending_kind, c_i32(2)));
                        fb.emit(Op::Jmp {
                            target: outer.finally_lbl,
                        });
                    } else {
                        fb.emit(Op::Jmp {
                            target: ctx.done_label,
                        });
                    }
                    fb.emit_label(not_ret_lbl);
                    for (idx, &target) in frame.exit_targets.iter().enumerate() {
                        let next_lbl = fb.fresh_label();
                        fb.emit(Op::JmpIf {
                            cond: bin(BinaryOp::Ne, lget(pk), c_i32(3 + idx as i32), Type::I32),
                            target: next_lbl,
                        });
                        if let Some(outer) = ctx.finally_stack.last_mut() {
                            let outer_needs = ctx
                                .break_targets
                                .iter()
                                .position(|(_, l)| *l == target)
                                .is_some_and(|p| p < outer.break_depth)
                                || ctx
                                    .continue_targets
                                    .iter()
                                    .position(|(_, l)| *l == target)
                                    .is_some_and(|p| p < outer.continue_depth);
                            if outer_needs {
                                let ocode =
                                    match outer.exit_targets.iter().position(|&t| t == target) {
                                        Some(p) => 3 + p as i32,
                                        None => {
                                            let p = outer.exit_targets.len();
                                            outer.exit_targets.push(target);
                                            3 + p as i32
                                        }
                                    };
                                fb.emit(lset(outer.pending_kind, c_i32(ocode)));
                                fb.emit(Op::Jmp {
                                    target: outer.finally_lbl,
                                });
                            } else {
                                fb.emit(Op::Jmp { target });
                            }
                        } else {
                            fb.emit(Op::Jmp { target });
                        }
                        fb.emit_label(next_lbl);
                    }
                } else {
                    fb.emit(Op::JmpIf {
                        cond: bin(BinaryOp::Eq, lget(pending_err), c_i32(STATUS_OK), Type::I32),
                        target: ok_lbl,
                    });
                    fb.emit(lset(ctx.st_local, lget(pending_err)));
                    fb.emit(Op::Jmp {
                        target: ctx.err_target(),
                    });
                }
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
                let (data_ptr, len_expr, cap_u64) =
                    if let Some(hs) = ctx.fast_soas.get(soa).copied() {
                        (
                            lget(hs.data_local),
                            lget(hs.len_local),
                            lget(hs.cap_u64_local),
                        )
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
                && matches!(
                    value.kind,
                    ExprKind::Binary {
                        op: BinOp::JsAdd,
                        ..
                    }
                )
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
                    self.emit_typed_array_store(
                        fb,
                        ctx,
                        fa.ptr_local,
                        idx_u32,
                        val_v,
                        value.ty,
                        tk,
                    );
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
                vec![
                    lget(ctx.cx_local),
                    lget(cont_box),
                    lget(idx_box),
                    lget(val_box),
                ],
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
            vec![
                lget(ctx.cx_local),
                lget(cont_box),
                lget(idx_box),
                lget(val_box),
            ],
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
                    cond: bin(
                        BinaryOp::Ge,
                        lget(val_local),
                        c_f64(2_147_483_648.0),
                        Type::F64,
                    ),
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
            cond: bin(
                BinaryOp::Eq,
                is_int32_val(lget(key_u64)),
                c_i32(0),
                Type::I32,
            ),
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
            cond: bin(
                BinaryOp::Ne,
                conv(Type::I32, Type::F64, lget(iv2)),
                lget(d),
                Type::F64,
            ),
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
            ptr_elem_u32(
                vals_ptr,
                bin(BinaryOp::Add, estart, lget(idx_u32), Type::U32),
                8,
            ),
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

    #[allow(clippy::too_many_arguments)]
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
            fb.emit(lset(
                out,
                bin(BinaryOp::Eq, lget(lhs), lget(rhs), Type::I32),
            ));
            return out;
        }
        if lhs_ty == ValType::F64 && rhs_ty == ValType::F64 {
            fb.emit(lset(
                out,
                bin(BinaryOp::Eq, lget(lhs), lget(rhs), Type::F64),
            ));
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

    /// Emits a vectorizable unboxed-f64 AXPY fast path for `DenseAxpyHint` loops.
    /// Loop Versioning: emits a speculative pure-I64 fast loop for numeric integer/modulo loops.
    ///
    /// On entry, validates that all referenced F64 locals are exact non-negative integers in
    /// `[0, 2^31 - 1]`. Inside the loop, every arithmetic op runs in native 64-bit integer
    /// registers (with Mersenne `2^k - 1`, power-of-2 bitmask, and Barrett constant-divisor
    /// reductions instead of `idiv`). If an intermediate value ever leaves `[0, 2^52]`, the
    /// fast loop writes back the pre-iteration state of mutated locals and jumps to the slow
    /// F64 loop to restart the current iteration with exact IEEE-754 semantics.
    fn try_emit_versioned_i64_loop(
        &self,
        fb: &mut FnBuilder,
        ctx: &FnCtx<'a>,
        cond: Option<&Expr>,
        body: &[Stmt],
        update: Option<&[Stmt]>,
        loop_end_lbl: njvm_ir::LabelId,
    ) {
        let Some(cond_expr) = cond else {
            return;
        };
        let mut read_f64: Vec<LocalId> = Vec::new();
        let mut written_f64: Vec<LocalId> = Vec::new();
        let mut has_rem = false;
        if !i64_loop_expr_ok(cond_expr, ctx, &mut read_f64, &mut has_rem)
            || !i64_loop_stmts_ok(body, ctx, &mut read_f64, &mut written_f64, &mut has_rem)
            || !update.is_none_or(|u| {
                i64_loop_stmts_ok(u, ctx, &mut read_f64, &mut written_f64, &mut has_rem)
            })
        {
            return;
        }
        // Only worthwhile when the loop actually operates on F64 locals and has a Rem/Mul/Add
        // (plain I32 loops already run in native I32).
        if written_f64.is_empty() || !has_rem {
            return;
        }
        read_f64.sort_by_key(|id| id.0);
        read_f64.dedup();
        written_f64.sort_by_key(|id| id.0);
        written_f64.dedup();
        let mut all_f64 = read_f64.clone();
        for &w in &written_f64 {
            if !all_f64.contains(&w) {
                all_f64.push(w);
            }
        }
        all_f64.sort_by_key(|id| id.0);

        // Guard entry: every read F64 local must be an exact non-negative integer < 2^31.
        let fallback_entry = fb.fresh_label();
        let mut i64_map: std::collections::HashMap<LocalId, u32> = std::collections::HashMap::new();
        for &lid in &all_f64 {
            let il = fb.add_local(Type::I64);
            i64_map.insert(lid, il);
            let fv = ctx.read_local(fb, lid);
            if read_f64.contains(&lid) {
                let fl = fb.add_local(Type::F64);
                fb.emit(lset(fl, fv));
                fb.emit(Op::JmpIf {
                    cond: bin(
                        BinaryOp::Eq,
                        bin(BinaryOp::Ge, lget(fl), c_f64(0.0), Type::F64),
                        c_i32(0),
                        Type::I32,
                    ),
                    target: fallback_entry,
                });
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Ge, lget(fl), c_f64(2_147_483_648.0), Type::F64),
                    target: fallback_entry,
                });
                fb.emit(lset(il, conv(Type::F64, Type::I64, lget(fl))));
                fb.emit(Op::JmpIf {
                    cond: bin(
                        BinaryOp::Ne,
                        conv(Type::I64, Type::F64, lget(il)),
                        lget(fl),
                        Type::F64,
                    ),
                    target: fallback_entry,
                });
            } else {
                fb.emit(lset(il, super::ir_helpers::c_i64(0)));
            }
        }

        // Snapshot slots for iteration-restart on overflow inside the fast loop.
        let mut snap_map: Vec<(LocalId, u32, u32)> = Vec::with_capacity(written_f64.len());
        for &lid in &written_f64 {
            let snap = fb.add_local(Type::I64);
            snap_map.push((lid, i64_map[&lid], snap));
        }

        let fast_head = fb.fresh_label();
        let fast_done = fb.fresh_label();
        let fast_restart = fb.fresh_label();

        fb.emit_label(fast_head);
        // Evaluate condition in I64
        let cval = emit_i64_loop_expr(fb, ctx, cond_expr, &i64_map, fast_restart);
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                lget(cval),
                super::ir_helpers::c_i64(0),
                Type::I64,
            ),
            target: fast_done,
        });

        // Snapshot pre-iteration values of mutated F64 locals so any mid-iteration guard failure
        // can cleanly restore them and restart the iteration in the slow F64 loop.
        for &(_, cur, snap) in &snap_map {
            fb.emit(lset(snap, lget(cur)));
        }

        emit_i64_loop_stmts(fb, ctx, body, &i64_map, fast_restart);
        if let Some(upd) = update {
            emit_i64_loop_stmts(fb, ctx, upd, &i64_map, fast_restart);
        }
        fb.emit(Op::Jmp { target: fast_head });

        // Normal exit: write back all mutated F64 locals and skip slow loop.
        fb.emit_label(fast_done);
        for &lid in &written_f64 {
            let il = i64_map[&lid];
            ctx.write_local(fb, lid, conv(Type::I64, Type::F64, lget(il)));
        }
        fb.emit(Op::Jmp {
            target: loop_end_lbl,
        });

        // Iteration restart: restore pre-iteration snapshot and fall through to slow F64 loop.
        fb.emit_label(fast_restart);
        for &(lid, _, snap) in &snap_map {
            ctx.write_local(fb, lid, conv(Type::I64, Type::F64, lget(snap)));
        }

        fb.emit_label(fallback_entry);
    }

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
        let lim_i =
            self.emit_coerce_local(fb, ctx, lim_v, axpy.limit.ty, ValType::I32, &axpy.limit)?;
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

        // V128 SIMD pre-scan: ensure all elements in dst[idx..limit] and src[idx..limit]
        // are finite IEEE f64 (exponent bits != 0x7FF), accumulating any mismatch into a
        // single V128 mask with zero inner-loop branches and 4x unrolling (32 bytes / iter).
        let exp_mask_l = fb.add_local(Type::U64);
        fb.emit(lset(exp_mask_l, c_u64(0x7FF0_0000_0000_0000)));
        let mut mask_bytes = [0u8; 16];
        mask_bytes[0..8].copy_from_slice(&0x7FF0_0000_0000_0000u64.to_le_bytes());
        mask_bytes[8..16].copy_from_slice(&0x7FF0_0000_0000_0000u64.to_le_bytes());
        let mut one_bytes = [0u8; 16];
        one_bytes[0..8].copy_from_slice(&0x0010_0000_0000_0000u64.to_le_bytes());
        one_bytes[8..16].copy_from_slice(&0x0010_0000_0000_0000u64.to_le_bytes());
        let mut sign_bytes = [0u8; 16];
        sign_bytes[0..8].copy_from_slice(&0x8000_0000_0000_0000u64.to_le_bytes());
        sign_bytes[8..16].copy_from_slice(&0x8000_0000_0000_0000u64.to_le_bytes());
        let v_mask = fb.add_local(Type::V128);
        fb.emit(lset(
            v_mask,
            NExpr::Const {
                ty: Type::V128,
                val: njvm_ir::ConstVal::V128(mask_bytes),
            },
        ));
        let v_one = fb.add_local(Type::V128);
        fb.emit(lset(
            v_one,
            NExpr::Const {
                ty: Type::V128,
                val: njvm_ir::ConstVal::V128(one_bytes),
            },
        ));
        let v_sign = fb.add_local(Type::V128);
        fb.emit(lset(
            v_sign,
            NExpr::Const {
                ty: Type::V128,
                val: njvm_ir::ConstVal::V128(sign_bytes),
            },
        ));
        let v_bad = fb.add_local(Type::V128);
        fb.emit(lset(
            v_bad,
            NExpr::Const {
                ty: Type::V128,
                val: njvm_ir::ConstVal::V128([0u8; 16]),
            },
        ));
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
        // For any IEEE-754 double or NaN-boxed JsVal w, exponent == 0x7FF iff
        // bit 63 of ((w & 0x7FF0...) + 0x0010...) is 1.
        let simd_bad_bits = |v: NExpr, vm: u32, vo: u32| -> NExpr {
            let masked = NExpr::SimdBinary {
                op: njvm_ir::SimdBinaryOp::V128And,
                lhs: Box::new(v),
                rhs: Box::new(lget(vm)),
            };
            NExpr::SimdBinary {
                op: njvm_ir::SimdBinaryOp::Add(njvm_ir::SimdLaneShape::I64x2),
                lhs: Box::new(masked),
                rhs: Box::new(lget(vo)),
            }
        };
        let simd_or = |a: NExpr, b: NExpr| -> NExpr {
            NExpr::SimdBinary {
                op: njvm_ir::SimdBinaryOp::V128Or,
                lhs: Box::new(a),
                rhs: Box::new(b),
            }
        };

        let scan4_lim = fb.add_local(Type::I32);
        fb.emit(lset(
            scan4_lim,
            bin(BinaryOp::Sub, lget(lim_i), c_i32(3), Type::I32),
        ));
        let scan4_head = fb.fresh_label();
        let scan_tail = fb.fresh_label();
        let scan_done = fb.fresh_label();
        fb.emit_label(scan4_head);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(scan_k), lget(scan4_lim), Type::I32),
            target: scan_tail,
        });
        let vd0 = simd_bad_bits(load(MemType::V128, lget(scan_dp), 0, 8), v_mask, v_one);
        let vs0 = simd_bad_bits(load(MemType::V128, lget(scan_sp), 0, 8), v_mask, v_one);
        let vd1 = simd_bad_bits(load(MemType::V128, lget(scan_dp), 16, 8), v_mask, v_one);
        let vs1 = simd_bad_bits(load(MemType::V128, lget(scan_sp), 16, 8), v_mask, v_one);
        let b01 = simd_or(simd_or(vd0, vs0), simd_or(vd1, vs1));
        fb.emit(lset(v_bad, simd_or(lget(v_bad), b01)));
        fb.emit(lset(scan_dp, ptr_add_const(lget(scan_dp), 32)));
        fb.emit(lset(scan_sp, ptr_add_const(lget(scan_sp), 32)));
        fb.emit(lset(
            scan_k,
            bin(BinaryOp::Add, lget(scan_k), c_i32(4), Type::I32),
        ));
        fb.emit(Op::Jmp { target: scan4_head });

        fb.emit_label(scan_tail);
        let bad_sign = NExpr::SimdBinary {
            op: njvm_ir::SimdBinaryOp::V128And,
            lhs: Box::new(lget(v_bad)),
            rhs: Box::new(lget(v_sign)),
        };
        fb.emit(Op::JmpIf {
            cond: NExpr::SimdUnary {
                op: njvm_ir::SimdUnaryOp::V128AnyTrue,
                val: Box::new(bad_sign),
            },
            target: fallback,
        });
        let scan_tail_loop = fb.fresh_label();
        fb.emit_label(scan_tail_loop);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(scan_k), lget(lim_i), Type::I32),
            target: scan_done,
        });
        let dt = bin(
            BinaryOp::Eq,
            bin(
                BinaryOp::And,
                load_u64(lget(scan_dp), 0),
                lget(exp_mask_l),
                Type::U64,
            ),
            lget(exp_mask_l),
            Type::U64,
        );
        let st = bin(
            BinaryOp::Eq,
            bin(
                BinaryOp::And,
                load_u64(lget(scan_sp), 0),
                lget(exp_mask_l),
                Type::U64,
            ),
            lget(exp_mask_l),
            Type::U64,
        );
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Or, dt, st, Type::I32),
            target: fallback,
        });
        fb.emit(lset(scan_dp, ptr_add_const(lget(scan_dp), 8)));
        fb.emit(lset(scan_sp, ptr_add_const(lget(scan_sp), 8)));
        fb.emit(lset(
            scan_k,
            bin(BinaryOp::Add, lget(scan_k), c_i32(1), Type::I32),
        ));
        fb.emit(Op::Jmp {
            target: scan_tail_loop,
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

#[allow(clippy::only_used_in_recursion)]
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

fn i64_exact_const(e: &Expr) -> Option<i64> {
    match &e.kind {
        ExprKind::Const(ConstLit::I32(v)) if *v >= 0 => Some(i64::from(*v)),
        ExprKind::Const(ConstLit::U32(v)) => Some(i64::from(*v)),
        ExprKind::Const(ConstLit::F64(v))
            if v.is_finite() && *v >= 0.0 && *v <= 2_147_483_647.0 && (*v as i64) as f64 == *v =>
        {
            Some(*v as i64)
        }
        _ => None,
    }
}

fn i64_loop_expr_ok(
    e: &Expr,
    ctx: &FnCtx<'_>,
    read_f64: &mut Vec<LocalId>,
    has_rem: &mut bool,
) -> bool {
    match &e.kind {
        ExprKind::Const(_) => i64_exact_const(e).is_some(),
        ExprKind::Local(lid) => match ctx.func.locals[lid.0 as usize].ty {
            ValType::I32 => true,
            ValType::F64 => {
                read_f64.push(*lid);
                true
            }
            _ => false,
        },
        ExprKind::Convert {
            op: ConvertOp::I32ToF64,
            arg,
        } => i64_loop_expr_ok(arg, ctx, read_f64, has_rem),
        ExprKind::Binary { op, lhs, rhs, .. } => match op {
            BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Eq
            | BinOp::Ne
            | BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge => {
                i64_loop_expr_ok(lhs, ctx, read_f64, has_rem)
                    && i64_loop_expr_ok(rhs, ctx, read_f64, has_rem)
            }
            BinOp::Rem => {
                *has_rem = true;
                i64_exact_const(rhs).is_some_and(|c| (2..=2_147_483_647).contains(&c))
                    && i64_loop_expr_ok(lhs, ctx, read_f64, has_rem)
            }
            _ => false,
        },
        _ => false,
    }
}

fn i64_loop_stmts_ok(
    stmts: &[Stmt],
    ctx: &FnCtx<'_>,
    read_f64: &mut Vec<LocalId>,
    written_f64: &mut Vec<LocalId>,
    has_rem: &mut bool,
) -> bool {
    stmts.iter().all(|s| match &s.kind {
        StmtKind::AssignLocal { local, value } => {
            let ty = ctx.func.locals[local.0 as usize].ty;
            match ty {
                ValType::I32 => i64_loop_expr_ok(value, ctx, read_f64, has_rem),
                ValType::F64 => {
                    written_f64.push(*local);
                    i64_loop_expr_ok(value, ctx, read_f64, has_rem)
                }
                _ => false,
            }
        }
        StmtKind::Block { label: None, body } => {
            i64_loop_stmts_ok(body, ctx, read_f64, written_f64, has_rem)
        }
        StmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            i64_loop_expr_ok(cond, ctx, read_f64, has_rem)
                && i64_loop_stmts_ok(then_body, ctx, read_f64, written_f64, has_rem)
                && else_body
                    .as_deref()
                    .is_none_or(|eb| i64_loop_stmts_ok(eb, ctx, read_f64, written_f64, has_rem))
        }
        _ => false,
    })
}

fn emit_i64_loop_stmts(
    fb: &mut FnBuilder,
    ctx: &FnCtx<'_>,
    stmts: &[Stmt],
    i64_map: &std::collections::HashMap<LocalId, u32>,
    restart: njvm_ir::LabelId,
) {
    for s in stmts {
        match &s.kind {
            StmtKind::AssignLocal { local, value } => {
                let v = emit_i64_loop_expr(fb, ctx, value, i64_map, restart);
                if let Some(&il) = i64_map.get(local) {
                    // Ensure assigned value stays within exact non-negative JS safe-int range [0, 2^52].
                    fb.emit(Op::JmpIf {
                        cond: bin(
                            BinaryOp::Gt,
                            conv(Type::I64, Type::U64, lget(v)),
                            c_u64(1u64 << 52),
                            Type::U64,
                        ),
                        target: restart,
                    });
                    fb.emit(lset(il, lget(v)));
                } else {
                    // I32 induction variable
                    ctx.write_local(fb, *local, conv(Type::I64, Type::I32, lget(v)));
                }
            }
            StmtKind::Block { body, .. } => {
                emit_i64_loop_stmts(fb, ctx, body, i64_map, restart);
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let cv = emit_i64_loop_expr(fb, ctx, cond, i64_map, restart);
                let else_lbl = fb.fresh_label();
                let end_lbl = fb.fresh_label();
                fb.emit(Op::JmpIf {
                    cond: bin(
                        BinaryOp::Eq,
                        lget(cv),
                        super::ir_helpers::c_i64(0),
                        Type::I64,
                    ),
                    target: if else_body.is_some() {
                        else_lbl
                    } else {
                        end_lbl
                    },
                });
                emit_i64_loop_stmts(fb, ctx, then_body, i64_map, restart);
                if let Some(eb) = else_body {
                    fb.emit(Op::Jmp { target: end_lbl });
                    fb.emit_label(else_lbl);
                    emit_i64_loop_stmts(fb, ctx, eb, i64_map, restart);
                }
                fb.emit_label(end_lbl);
            }
            _ => unreachable!(),
        }
    }
}

fn emit_i64_loop_expr(
    fb: &mut FnBuilder,
    ctx: &FnCtx<'_>,
    e: &Expr,
    i64_map: &std::collections::HashMap<LocalId, u32>,
    restart: njvm_ir::LabelId,
) -> u32 {
    let dst = fb.add_local(Type::I64);
    match &e.kind {
        ExprKind::Const(_) => {
            let v = i64_exact_const(e).unwrap_or(0);
            fb.emit(lset(dst, super::ir_helpers::c_i64(v)));
        }
        ExprKind::Local(lid) => {
            if let Some(&il) = i64_map.get(lid) {
                fb.emit(lset(dst, lget(il)));
            } else {
                fb.emit(lset(
                    dst,
                    conv(Type::I32, Type::I64, ctx.read_local(fb, *lid)),
                ));
            }
        }
        ExprKind::Convert {
            op: ConvertOp::I32ToF64,
            arg,
        } => {
            let v = emit_i64_loop_expr(fb, ctx, arg, i64_map, restart);
            fb.emit(lset(dst, lget(v)));
        }
        ExprKind::Binary { op, lhs, rhs, .. } => {
            let l = emit_i64_loop_expr(fb, ctx, lhs, i64_map, restart);
            if *op == BinOp::Rem {
                let d = i64_exact_const(rhs).unwrap();
                // Guard dividend is in [0, 2^52] (unsigned check catches negative values too)
                fb.emit(Op::JmpIf {
                    cond: bin(
                        BinaryOp::Gt,
                        conv(Type::I64, Type::U64, lget(l)),
                        c_u64(1u64 << 52),
                        Type::U64,
                    ),
                    target: restart,
                });
                let du = d as u64;
                if du.is_power_of_two() {
                    fb.emit(lset(
                        dst,
                        bin(
                            BinaryOp::And,
                            lget(l),
                            super::ir_helpers::c_i64(d - 1),
                            Type::I64,
                        ),
                    ));
                } else if du == 0x7fff_ffff {
                    // Exact Mersenne prime reduction mod (2^31 - 1) for all 0 <= n <= 2^52:
                    // t = (n & M) + (n >> 31); if t >= M { t -= M; }
                    let m_c = super::ir_helpers::c_i64(0x7fff_ffff);
                    let t = fb.add_local(Type::I64);
                    let lo = bin(BinaryOp::And, lget(l), m_c.clone(), Type::I64);
                    let hi = bin(
                        BinaryOp::Shr,
                        lget(l),
                        super::ir_helpers::c_i64(31),
                        Type::I64,
                    );
                    fb.emit(lset(t, bin(BinaryOp::Add, lo, hi, Type::I64)));
                    let ok_lbl = fb.fresh_label();
                    fb.emit(Op::JmpIf {
                        cond: bin(BinaryOp::Lt, lget(t), m_c.clone(), Type::I64),
                        target: ok_lbl,
                    });
                    fb.emit(lset(t, bin(BinaryOp::Sub, lget(t), m_c, Type::I64)));
                    fb.emit_label(ok_lbl);
                    fb.emit(lset(dst, lget(t)));
                } else {
                    // Barrett reduction for 0 <= n < 2^31 using m = floor(2^32 / d);
                    // fallback to U64 Rem if n >= 2^31.
                    let big_lbl = fb.fresh_label();
                    let done_lbl = fb.fresh_label();
                    fb.emit(Op::JmpIf {
                        cond: bin(
                            BinaryOp::Ge,
                            lget(l),
                            super::ir_helpers::c_i64(0x8000_0000),
                            Type::I64,
                        ),
                        target: big_lbl,
                    });
                    let magic = (1u64 << 32) / du;
                    let nu = conv(Type::I64, Type::U64, lget(l));
                    let q = bin(
                        BinaryOp::Shr,
                        bin(BinaryOp::Mul, nu.clone(), c_u64(magic), Type::U64),
                        c_u64(32),
                        Type::U64,
                    );
                    let r = fb.add_local(Type::U64);
                    fb.emit(lset(
                        r,
                        bin(
                            BinaryOp::Sub,
                            nu,
                            bin(BinaryOp::Mul, q, c_u64(du), Type::U64),
                            Type::U64,
                        ),
                    ));
                    let r_ok = fb.fresh_label();
                    fb.emit(Op::JmpIf {
                        cond: bin(BinaryOp::Lt, lget(r), c_u64(du), Type::U64),
                        target: r_ok,
                    });
                    fb.emit(lset(r, bin(BinaryOp::Sub, lget(r), c_u64(du), Type::U64)));
                    fb.emit_label(r_ok);
                    fb.emit(lset(dst, conv(Type::U64, Type::I64, lget(r))));
                    fb.emit(Op::Jmp { target: done_lbl });
                    fb.emit_label(big_lbl);
                    fb.emit(lset(
                        dst,
                        bin(
                            BinaryOp::Rem,
                            lget(l),
                            super::ir_helpers::c_i64(d),
                            Type::I64,
                        ),
                    ));
                    fb.emit_label(done_lbl);
                }
                return dst;
            }
            let r = emit_i64_loop_expr(fb, ctx, rhs, i64_map, restart);
            match op {
                BinOp::Add => fb.emit(lset(dst, bin(BinaryOp::Add, lget(l), lget(r), Type::I64))),
                BinOp::Sub => fb.emit(lset(dst, bin(BinaryOp::Sub, lget(l), lget(r), Type::I64))),
                BinOp::Mul => fb.emit(lset(dst, bin(BinaryOp::Mul, lget(l), lget(r), Type::I64))),
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    let nop = match op {
                        BinOp::Eq => BinaryOp::Eq,
                        BinOp::Ne => BinaryOp::Ne,
                        BinOp::Lt => BinaryOp::Lt,
                        BinOp::Le => BinaryOp::Le,
                        BinOp::Gt => BinaryOp::Gt,
                        BinOp::Ge => BinaryOp::Ge,
                        _ => unreachable!(),
                    };
                    fb.emit(lset(
                        dst,
                        conv(Type::I32, Type::I64, bin(nop, lget(l), lget(r), Type::I64)),
                    ));
                }
                _ => unreachable!(),
            }
        }
        _ => unreachable!(),
    }
    dst
}

fn collect_soa_stmts(stmts: &[Stmt], used: &mut HashSet<SoaId>, mutated: &mut HashSet<SoaId>) {
    for s in stmts {
        match &s.kind {
            StmtKind::Expr(e)
            | StmtKind::AssignLocal { value: e, .. }
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. }
            | StmtKind::Suspend { value: e, .. } => collect_soa_expr(e, used, mutated),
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
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Logical { lhs, rhs, .. } => {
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
