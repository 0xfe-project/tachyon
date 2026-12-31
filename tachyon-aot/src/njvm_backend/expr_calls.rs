//! CallDirect, CallDynamic, CallAbi, MakeClosure, and Array higher-order fused loop lowering.

use njvm_ir::{AbiType, BinaryOp, Expr as NExpr, MemType, Op, Type};

use crate::ir::{AbiSymbolId, ArrayHoMethod, Expr, ExprKind, FuncId, PropKey, StringId, ValType};

use super::abi::{
    CLOSURE_SLOT_ENTRY, CLOSURE_SLOT_ENV, CLOSURE_SLOT_ID, CLOSURE_SLOT_SIZE, CX_CALLEE_OBJ,
    CX_ENV_OBJ, HV_CLOSURES, TAG_OBJECT_HI, VAL_UNDEFINED, val_type_to_njvm,
};
use super::ir_helpers::{
    FnBuilder, bin, box_u32_expr, c_i32, c_null, c_u32, c_u64, call_c_op, conv, is_tag_hi, lget,
    load, load_heap_view, load_u32, load_u64, lset, ptr_elem_u32, store,
};
use super::{FnCtx, NjvmBackendError, NjvmEmitter, default_zero_expr};

fn val_type_to_abi(ty: ValType) -> AbiType {
    match ty {
        ValType::None => AbiType::Void,
        ValType::I32 => AbiType::I32,
        ValType::U32 => AbiType::U32,
        ValType::F64 => AbiType::F64,
        ValType::JsVal => AbiType::U64,
        ValType::Ptr => AbiType::Ptr,
    }
}

impl<'a> NjvmEmitter<'a> {
    fn emit_swap_env_inline(&self, fb: &mut FnBuilder, cx_local: u32, new_env: NExpr) -> u32 {
        let prev = fb.add_local(Type::U32);
        fb.emit(lset(prev, load_u32(lget(cx_local), CX_ENV_OBJ)));
        fb.emit(store(MemType::I32, lget(cx_local), new_env, CX_ENV_OBJ, 4));
        prev
    }

    fn emit_restore_env_inline(&self, fb: &mut FnBuilder, cx_local: u32, prev_env: u32) {
        fb.emit(store(
            MemType::I32,
            lget(cx_local),
            lget(prev_env),
            CX_ENV_OBJ,
            4,
        ));
    }

    fn emit_swap_callee_inline(&self, fb: &mut FnBuilder, cx_local: u32, new_callee: NExpr) -> u32 {
        let prev = fb.add_local(Type::U32);
        fb.emit(lset(prev, load_u32(lget(cx_local), CX_CALLEE_OBJ)));
        fb.emit(store(
            MemType::I32,
            lget(cx_local),
            new_callee,
            CX_CALLEE_OBJ,
            4,
        ));
        prev
    }

    fn emit_restore_callee_inline(&self, fb: &mut FnBuilder, cx_local: u32, prev_callee: u32) {
        fb.emit(store(
            MemType::I32,
            lget(cx_local),
            lget(prev_callee),
            CX_CALLEE_OBJ,
            4,
        ));
    }

    /// Calls a compiled AotFunction directly via NJVM `Op::Call`.
    /// Expects `eval_args` to have length matching `target.params.len()`, already coerced.
    fn emit_direct_call_raw(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        func_id: FuncId,
        this_val: NExpr,
        eval_args: Vec<NExpr>,
        out_ptr: Option<NExpr>,
    ) {
        let (direct_idx, _) = self.func_indices[&func_id];
        let mut call_args =
            Vec::with_capacity(2 + eval_args.len() + usize::from(out_ptr.is_some()));
        call_args.push(lget(ctx.cx_local));
        call_args.push(this_val);
        call_args.extend(eval_args);
        if let Some(optr) = out_ptr {
            call_args.push(optr);
        }
        fb.emit(lset(
            ctx.st_local,
            NExpr::Call {
                func_idx: direct_idx,
                args: call_args,
            },
        ));
    }

    /// Inline cached closure dispatch (`TachyonClosureSlot` table lookup + indirect call).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_call_cached(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        callee_box: u32,
        this_expr: NExpr,
        args_ptr: NExpr,
        argc: u64,
        out_u64: u32,
    ) {
        let slow = fb.fresh_label();
        let done = fb.fresh_label();

        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                is_tag_hi(lget(callee_box), TAG_OBJECT_HI),
                c_i32(0),
                Type::I32,
            ),
            target: slow,
        });
        let hv = fb.add_local(Type::Ptr);
        fb.emit(lset(hv, load_heap_view(lget(ctx.cx_local))));
        let slots = fb.add_local(Type::Ptr);
        fb.emit(lset(slots, load(MemType::Ptr, lget(hv), HV_CLOSURES, 8)));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                conv(Type::Ptr, Type::U64, lget(slots)),
                c_u64(0),
                Type::U64,
            ),
            target: slow,
        });
        let oid = fb.add_local(Type::U32);
        fb.emit(lset(oid, conv(Type::U64, Type::U32, lget(callee_box))));
        let idx = bin(BinaryOp::And, lget(oid), c_u32(2047), Type::U32);
        let hit = fb.add_local(Type::Ptr);
        fb.emit(lset(
            hit,
            ptr_elem_u32(lget(slots), idx, u64::from(CLOSURE_SLOT_SIZE)),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                load_u32(lget(hit), CLOSURE_SLOT_ID),
                lget(oid),
                Type::U32,
            ),
            target: slow,
        });
        let entry_ptr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            entry_ptr,
            load(MemType::Ptr, lget(hit), CLOSURE_SLOT_ENTRY, 8),
        ));
        let env_id = load_u32(lget(hit), CLOSURE_SLOT_ENV);
        let prev_env = self.emit_swap_env_inline(fb, ctx.cx_local, env_id);
        let prev_callee = self.emit_swap_callee_inline(fb, ctx.cx_local, lget(oid));
        let entry_sig = self.mb.intern_sig(
            vec![
                AbiType::Ptr,
                AbiType::U64,
                AbiType::Ptr,
                AbiType::U64,
                AbiType::Ptr,
            ],
            AbiType::I32,
        );
        fb.emit(Op::CallCIndirect {
            sig_idx: entry_sig,
            callee: lget(entry_ptr),
            args: vec![
                lget(ctx.cx_local),
                this_expr.clone(),
                args_ptr.clone(),
                c_u64(argc),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            sret_dst: None,
            ret_local: Some(ctx.st_local),
        });
        self.emit_restore_callee_inline(fb, ctx.cx_local, prev_callee);
        self.emit_restore_env_inline(fb, ctx.cx_local, prev_env);
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(slow);
        let fn_call = self.mb.fn_call();
        fb.emit(call_c_op(
            fn_call,
            vec![
                lget(ctx.cx_local),
                lget(callee_box),
                this_expr,
                args_ptr,
                c_u64(argc),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));

        fb.emit_label(done);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit(lset(
            out_u64,
            load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0),
        ));
    }

    pub(super) fn emit_call_direct(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        func: FuncId,
        args: &[Expr],
        res_ty: ValType,
    ) -> Result<u32, NjvmBackendError> {
        let target = &self.aot_module.functions[func.0 as usize];
        let target_is_compiled = target.is_compiled();
        let target_ret_ty = target.return_type;
        let target_param_tys: Vec<ValType> = target
            .params
            .iter()
            .map(|pid| target.locals[pid.0 as usize].ty)
            .collect();
        let target_name = target.name.clone().unwrap_or_default();

        let saved = ctx.active_temp_roots;
        let mut evaluated: Vec<(u32, ValType)> =
            Vec::with_capacity(args.len().max(target_param_tys.len()));
        for (i, a) in args.iter().enumerate() {
            let v = self.emit_expr(fb, ctx, a)?;
            let pty = target_param_tys.get(i).copied().unwrap_or(a.ty);
            let c = self.emit_coerce_local(fb, ctx, v, a.ty, pty, a)?;
            if pty == ValType::JsVal {
                ctx.push_temp_roots(fb, &[lget(c)]);
            }
            evaluated.push((c, pty));
        }
        while evaluated.len() < target_param_tys.len() {
            let pty = target_param_tys[evaluated.len()];
            let ty = val_type_to_njvm(pty).unwrap_or(Type::I32);
            let zl = fb.add_local(ty);
            fb.emit(lset(zl, default_zero_expr(pty)));
            evaluated.push((zl, pty));
        }

        let ret_njvm_ty = val_type_to_njvm(target_ret_ty).unwrap_or(Type::I32);
        let dst = fb.add_local(ret_njvm_ty);
        if target_ret_ty != ValType::None {
            fb.emit(lset(dst, default_zero_expr(target_ret_ty)));
        }

        if target_is_compiled {
            let mut call_args = Vec::with_capacity(target_param_tys.len());
            for (arg_l, pty) in evaluated.iter().take(target_param_tys.len()) {
                if *pty != ValType::None {
                    call_args.push(lget(*arg_l));
                }
            }
            if self.pure_fast_funcs.contains(&func) {
                let (direct_idx, _) = self.func_indices[&func];
                let call_expr = NExpr::Call {
                    func_idx: direct_idx,
                    args: call_args,
                };
                if target_ret_ty != ValType::None {
                    fb.emit(lset(dst, call_expr));
                } else {
                    fb.emit(Op::Drop { val: call_expr });
                }
                ctx.pop_temp_roots(fb, saved);
            } else {
                let out_off = if target_ret_ty != ValType::None {
                    Some(fb.alloc_frame_slot(8, 8))
                } else {
                    None
                };
                self.emit_direct_call_raw(
                    fb,
                    ctx,
                    func,
                    c_u64(VAL_UNDEFINED),
                    call_args,
                    out_off.map(|off| fb.frame_ptr(off)),
                );
                ctx.pop_temp_roots(fb, saved);
                fb.emit_check_status(ctx.st_local, ctx.err_target());
                if let Some(off) = out_off {
                    let val_expr = match target_ret_ty {
                        ValType::I32 => load(MemType::I32, fb.frame_ptr(off), 0, 4),
                        ValType::U32 => load_u32(fb.frame_ptr(off), 0),
                        ValType::F64 => load(MemType::F64, fb.frame_ptr(off), 0, 8),
                        ValType::JsVal => load_u64(fb.frame_ptr(off), 0),
                        ValType::Ptr => load(MemType::Ptr, fb.frame_ptr(off), 0, 8),
                        ValType::None => unreachable!(),
                    };
                    fb.emit(lset(dst, val_expr));
                }
            }
        } else {
            // Fallback function: lookup global and call via tachyon_call
            let fname_gid = self.mb.add_rodata(
                format!(
                    "__tachyon_fbname_{}_{}",
                    func.0,
                    self.mb.module.extern_globals.len()
                ),
                target_name.as_bytes(),
                1,
            );
            let fn_gg = self.mb.fn_get_global();
            fb.emit(call_c_op(
                fn_gg,
                vec![
                    lget(ctx.cx_local),
                    NExpr::ExternGlobalAddr(fname_gid),
                    c_u64(target_name.len() as u64),
                    fb.frame_ptr(ctx.scratch_u64_off),
                ],
                Some(ctx.st_local),
            ));
            fb.emit_check_status(ctx.st_local, ctx.err_target());
            let callee_v = fb.add_local(Type::U64);
            fb.emit(lset(
                callee_v,
                load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0),
            ));
            ctx.push_temp_roots(fb, &[lget(callee_v)]);

            let dummy = Expr::const_undefined();
            let mut boxed = Vec::with_capacity(evaluated.len());
            for (al, pty) in &evaluated {
                let b = self.emit_coerce_local(fb, ctx, *al, *pty, ValType::JsVal, &dummy)?;
                boxed.push(b);
            }
            let (args_ptr, argc) = if boxed.is_empty() {
                (c_null(), 0u64)
            } else {
                let off = fb.alloc_frame_slot((boxed.len() as u32) * 8, 8);
                for (i, &bl) in boxed.iter().enumerate() {
                    fb.emit(store(
                        MemType::I64,
                        fb.frame_ptr(off + (i as u32) * 8),
                        lget(bl),
                        0,
                        8,
                    ));
                }
                (fb.frame_ptr(off), boxed.len() as u64)
            };
            let fn_call = self.mb.fn_call();
            fb.emit(call_c_op(
                fn_call,
                vec![
                    lget(ctx.cx_local),
                    lget(callee_v),
                    c_u64(VAL_UNDEFINED),
                    args_ptr,
                    c_u64(argc),
                    fb.frame_ptr(ctx.scratch_u64_off),
                ],
                Some(ctx.st_local),
            ));
            ctx.pop_temp_roots(fb, saved);
            fb.emit_check_status(ctx.st_local, ctx.err_target());
            if target_ret_ty != ValType::None {
                let raw = fb.add_local(Type::U64);
                fb.emit(lset(raw, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
                let c =
                    self.emit_coerce_local(fb, ctx, raw, ValType::JsVal, target_ret_ty, &dummy)?;
                fb.emit(lset(dst, lget(c)));
            }
        }

        self.emit_refresh_fast_buffers(fb, ctx);
        if res_ty == ValType::None {
            let z = fb.add_local(Type::I32);
            fb.emit(lset(z, c_i32(0)));
            Ok(z)
        } else {
            let dummy = Expr::const_undefined();
            self.emit_coerce_local(fb, ctx, dst, target_ret_ty, res_ty, &dummy)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_call_dynamic(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        callee: &Expr,
        this_arg: Option<&Expr>,
        args: &[Expr],
        is_new: bool,
        known_callee: Option<FuncId>,
        res_ty: ValType,
    ) -> Result<u32, NjvmBackendError> {
        // Scan->Link IsClosureOf fast path: when static analysis proves `callee` is a
        // single compiled closure target `fid`, emit a 1-compare `entry_ptr == FuncAddr(entry_idx)`
        // guard and call `direct_idx` directly with UNBOXED register arguments (zero stack arg
        // array, zero boxing/unboxing, zero indirect call).
        if !is_new
            && let Some(target_fid) = known_callee
            && let Some(&(direct_idx, entry_idx)) = self.func_indices.get(&target_fid)
        {
            let target_fn = &self.aot_module.functions[target_fid.0 as usize];
            if target_fn.is_compiled() && !self.pure_fast_funcs.contains(&target_fid) {
                let target_ret_ty = target_fn.return_type;
                let target_param_tys: Vec<ValType> = target_fn
                    .params
                    .iter()
                    .map(|pid| target_fn.locals[pid.0 as usize].ty)
                    .collect();
                let saved = ctx.active_temp_roots;
                let this_box = if let Some(t) = this_arg {
                    let tv = self.emit_expr(fb, ctx, t)?;
                    let tb = self.emit_box_jsval(fb, ctx, tv, t)?;
                    ctx.push_temp_roots(fb, &[lget(tb)]);
                    Some(tb)
                } else {
                    None
                };
                let cv = self.emit_expr(fb, ctx, callee)?;
                let callee_box = self.emit_box_jsval(fb, ctx, cv, callee)?;
                let args_may_alloc = args.iter().any(super::expr_may_allocate);
                if args_may_alloc {
                    ctx.push_temp_roots(fb, &[lget(callee_box)]);
                }
                let mut eval_raw: Vec<(u32, ValType)> = Vec::with_capacity(args.len());
                for (i, a) in args.iter().enumerate() {
                    let pty = target_param_tys.get(i).copied().unwrap_or(ValType::JsVal);
                    let unwrapped = if pty.is_numeric() {
                        match &a.kind {
                            ExprKind::Convert {
                                op:
                                    crate::ir::ConvertOp::BoxI32
                                    | crate::ir::ConvertOp::BoxU32
                                    | crate::ir::ConvertOp::BoxF64,
                                arg,
                            } => arg.as_ref(),
                            _ => a,
                        }
                    } else {
                        a
                    };
                    let av = self.emit_expr(fb, ctx, unwrapped)?;
                    if unwrapped.ty == ValType::JsVal && args_may_alloc {
                        ctx.push_temp_roots(fb, &[lget(av)]);
                    }
                    eval_raw.push((av, unwrapped.ty));
                }

                let dst = fb.add_local(Type::U64);
                fb.emit(lset(dst, c_u64(VAL_UNDEFINED)));
                let slow = fb.fresh_label();
                let done = fb.fresh_label();

                // IsClosureOf check via TachyonClosureSlot
                fb.emit(Op::JmpIf {
                    cond: bin(
                        BinaryOp::Eq,
                        is_tag_hi(lget(callee_box), TAG_OBJECT_HI),
                        c_i32(0),
                        Type::I32,
                    ),
                    target: slow,
                });
                let hv = fb.add_local(Type::Ptr);
                fb.emit(lset(hv, load_heap_view(lget(ctx.cx_local))));
                let slots = fb.add_local(Type::Ptr);
                fb.emit(lset(slots, load(MemType::Ptr, lget(hv), HV_CLOSURES, 8)));
                fb.emit(Op::JmpIf {
                    cond: bin(
                        BinaryOp::Eq,
                        conv(Type::Ptr, Type::U64, lget(slots)),
                        c_u64(0),
                        Type::U64,
                    ),
                    target: slow,
                });
                let oid = fb.add_local(Type::U32);
                fb.emit(lset(oid, conv(Type::U64, Type::U32, lget(callee_box))));
                let idx = bin(BinaryOp::And, lget(oid), c_u32(2047), Type::U32);
                let hit = fb.add_local(Type::Ptr);
                fb.emit(lset(
                    hit,
                    ptr_elem_u32(lget(slots), idx, u64::from(CLOSURE_SLOT_SIZE)),
                ));
                fb.emit(Op::JmpIf {
                    cond: bin(
                        BinaryOp::Ne,
                        load_u32(lget(hit), CLOSURE_SLOT_ID),
                        lget(oid),
                        Type::U32,
                    ),
                    target: slow,
                });
                let entry_ptr = load(MemType::Ptr, lget(hit), CLOSURE_SLOT_ENTRY, 8);
                fb.emit(Op::JmpIf {
                    cond: bin(
                        BinaryOp::Ne,
                        entry_ptr,
                        NExpr::FuncAddr(entry_idx),
                        Type::Ptr,
                    ),
                    target: slow,
                });

                // Fast path: swap env_obj and direct-call `direct_idx` with unboxed args!
                let env_id = load_u32(lget(hit), CLOSURE_SLOT_ENV);
                let prev_env = self.emit_swap_env_inline(fb, ctx.cx_local, env_id);
                let prev_callee = self.emit_swap_callee_inline(fb, ctx.cx_local, lget(oid));
                let dummy = Expr::const_undefined();
                let mut call_args = Vec::with_capacity(2 + target_param_tys.len() + 1);
                call_args.push(lget(ctx.cx_local));
                call_args.push(this_box.map_or_else(|| c_u64(VAL_UNDEFINED), lget));
                for (i, &pty) in target_param_tys.iter().enumerate() {
                    if pty == ValType::None {
                        continue;
                    }
                    if let Some(&(al, aty)) = eval_raw.get(i) {
                        let c = self.emit_coerce_local(fb, ctx, al, aty, pty, &dummy)?;
                        call_args.push(lget(c));
                    } else {
                        call_args.push(default_zero_expr(pty));
                    }
                }
                let out_off = if target_ret_ty != ValType::None {
                    Some(fb.alloc_frame_slot(8, 8))
                } else {
                    None
                };
                if let Some(off) = out_off {
                    call_args.push(fb.frame_ptr(off));
                }
                fb.emit(lset(
                    ctx.st_local,
                    NExpr::Call {
                        func_idx: direct_idx,
                        args: call_args,
                    },
                ));
                self.emit_restore_callee_inline(fb, ctx.cx_local, prev_callee);
                self.emit_restore_env_inline(fb, ctx.cx_local, prev_env);
                fb.emit_check_status(ctx.st_local, ctx.err_target());
                if let Some(off) = out_off {
                    match target_ret_ty {
                        ValType::JsVal => {
                            fb.emit(lset(dst, load_u64(fb.frame_ptr(off), 0)));
                        }
                        ValType::F64 => {
                            let fv = load(MemType::F64, fb.frame_ptr(off), 0, 8);
                            fb.emit_box_f64_into(fv, dst);
                        }
                        ValType::I32 => {
                            let iv = load(MemType::I32, fb.frame_ptr(off), 0, 4);
                            fb.emit(lset(dst, super::ir_helpers::box_i32_expr(iv)));
                        }
                        ValType::U32 => {
                            let uv = load_u32(fb.frame_ptr(off), 0);
                            fb.emit(lset(dst, box_u32_expr(uv)));
                        }
                        ValType::Ptr => {
                            let pv = load(MemType::Ptr, fb.frame_ptr(off), 0, 8);
                            fb.emit(lset(dst, conv(Type::Ptr, Type::U64, pv)));
                        }
                        ValType::None => {}
                    }
                }
                fb.emit(Op::Jmp { target: done });

                // Slow fallback: box args and invoke generic `tachyon_call`
                fb.emit_label(slow);
                let slow_saved = ctx.active_temp_roots;
                if !args_may_alloc {
                    ctx.push_temp_roots(fb, &[lget(callee_box)]);
                }
                let mut boxed_args = Vec::with_capacity(eval_raw.len());
                for (i, &(al, aty)) in eval_raw.iter().enumerate() {
                    let ab = self.emit_coerce_local(fb, ctx, al, aty, ValType::JsVal, &args[i])?;
                    if aty == ValType::JsVal && !args_may_alloc {
                        ctx.push_temp_roots(fb, &[lget(ab)]);
                    }
                    boxed_args.push(ab);
                }
                let (args_ptr, argc) = if boxed_args.is_empty() {
                    (c_null(), 0u64)
                } else {
                    let off = fb.alloc_frame_slot((boxed_args.len() as u32) * 8, 8);
                    for (i, &bl) in boxed_args.iter().enumerate() {
                        fb.emit(store(
                            MemType::I64,
                            fb.frame_ptr(off + (i as u32) * 8),
                            lget(bl),
                            0,
                            8,
                        ));
                    }
                    (fb.frame_ptr(off), boxed_args.len() as u64)
                };
                let fn_call = self.mb.fn_call();
                fb.emit(call_c_op(
                    fn_call,
                    vec![
                        lget(ctx.cx_local),
                        lget(callee_box),
                        this_box.map_or_else(|| c_u64(VAL_UNDEFINED), lget),
                        args_ptr,
                        c_u64(argc),
                        fb.frame_ptr(ctx.scratch_u64_off),
                    ],
                    Some(ctx.st_local),
                ));
                ctx.pop_temp_roots(fb, slow_saved);
                fb.emit_check_status(ctx.st_local, ctx.err_target());
                fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
                self.emit_refresh_fast_buffers(fb, ctx);

                fb.emit_label(done);
                ctx.pop_temp_roots(fb, saved);
                return self.emit_coerce_local(fb, ctx, dst, ValType::JsVal, res_ty, &dummy);
            }
        }
        fn expr_needs_root(ctx: &FnCtx<'_>, e: &Expr) -> bool {
            if matches!(
                e.ty,
                ValType::I32 | ValType::U32 | ValType::F64 | ValType::None
            ) {
                return false;
            }
            if let ExprKind::Local(lid) = e.kind
                && ctx.jsval_root_slots.contains_key(&lid)
            {
                return false;
            }
            true
        }
        let saved = ctx.active_temp_roots;
        let this_box = if let Some(t) = this_arg {
            let tv = self.emit_expr(fb, ctx, t)?;
            let tb = self.emit_box_jsval(fb, ctx, tv, t)?;
            if expr_needs_root(ctx, t) {
                ctx.push_temp_roots(fb, &[lget(tb)]);
            }
            Some(tb)
        } else {
            None
        };
        let callee_box = if let ExprKind::PropGet {
            object,
            key: PropKey::Named(sid),
            ..
        } = &callee.kind
            && this_arg == Some(object.as_ref())
        {
            let tb = this_box.unwrap();
            let m = fb.add_local(Type::U64);
            self.emit_prop_get_ic(fb, ctx, tb, *sid, m);
            m
        } else {
            let cv = self.emit_expr(fb, ctx, callee)?;
            self.emit_box_jsval(fb, ctx, cv, callee)?
        };
        let args_may_alloc = args.iter().any(super::expr_may_allocate);
        if args_may_alloc && expr_needs_root(ctx, callee) {
            ctx.push_temp_roots(fb, &[lget(callee_box)]);
        }

        let mut boxed_args = Vec::with_capacity(args.len());
        let mut pending_roots: Vec<NExpr> = Vec::new();
        if !args_may_alloc && expr_needs_root(ctx, callee) {
            pending_roots.push(lget(callee_box));
        }
        for a in args {
            let av = self.emit_expr(fb, ctx, a)?;
            let ab = self.emit_box_jsval(fb, ctx, av, a)?;
            if expr_needs_root(ctx, a) {
                if args_may_alloc {
                    ctx.push_temp_roots(fb, &[lget(ab)]);
                } else {
                    pending_roots.push(lget(ab));
                }
            }
            boxed_args.push(ab);
        }
        if !pending_roots.is_empty() {
            ctx.push_temp_roots(fb, &pending_roots);
        }

        let (args_ptr, argc) = if boxed_args.is_empty() {
            (c_null(), 0u64)
        } else {
            let off = fb.alloc_frame_slot((boxed_args.len() as u32) * 8, 8);
            for (i, &al) in boxed_args.iter().enumerate() {
                fb.emit(store(
                    MemType::I64,
                    fb.frame_ptr(off + (i as u32) * 8),
                    lget(al),
                    0,
                    8,
                ));
            }
            (fb.frame_ptr(off), boxed_args.len() as u64)
        };

        let dst = fb.add_local(Type::U64);
        fb.emit(lset(dst, c_u64(VAL_UNDEFINED)));
        if is_new {
            let fn_ctor = self.mb.fn_construct();
            fb.emit(call_c_op(
                fn_ctor,
                vec![
                    lget(ctx.cx_local),
                    lget(callee_box),
                    args_ptr,
                    c_u64(argc),
                    fb.frame_ptr(ctx.scratch_u64_off),
                ],
                Some(ctx.st_local),
            ));
            ctx.pop_temp_roots(fb, saved);
            fb.emit_check_status(ctx.st_local, ctx.err_target());
            fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        } else {
            let this_expr = this_box.map_or_else(|| c_u64(VAL_UNDEFINED), lget);
            self.emit_call_cached(fb, ctx, callee_box, this_expr, args_ptr, argc, dst);
            ctx.pop_temp_roots(fb, saved);
        }
        self.emit_refresh_fast_buffers(fb, ctx);
        let dummy = Expr::const_undefined();
        self.emit_coerce_local(fb, ctx, dst, ValType::JsVal, res_ty, &dummy)
    }

    pub(super) fn emit_call_abi(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        symbol: AbiSymbolId,
        args: &[Expr],
    ) -> Result<u32, NjvmBackendError> {
        let sym = &self.aot_module.abi_symbols[symbol.0 as usize];
        let sym_name = sym.name.clone();
        let sym_ret = sym.return_type;
        if sym_name == "tachyon_import_module_raw"
            && args.len() == 1
            && let ExprKind::Const(crate::ir::ConstLit::String(sid)) = args[0].kind
        {
            let sg = self.strings[sid.0 as usize];
            let dst = fb.add_local(Type::U64);
            fb.emit(lset(dst, c_u64(VAL_UNDEFINED)));
            let fn_imp = self.mb.fn_import_module_raw();
            fb.emit(call_c_op(
                fn_imp,
                vec![
                    lget(ctx.cx_local),
                    NExpr::ExternGlobalAddr(sg.bytes_gid),
                    c_u64(sg.len),
                    fb.frame_ptr(ctx.scratch_u64_off),
                ],
                Some(ctx.st_local),
            ));
            fb.emit_check_status(ctx.st_local, ctx.err_target());
            fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
            return Ok(dst);
        }
        if (sym_name == "tachyon_json_parse_1" || sym_name == "tachyon_json_stringify_1")
            && args.len() == 1
        {
            let saved = ctx.active_temp_roots;
            let arg_v = self.emit_expr(fb, ctx, &args[0])?;
            let arg_b = self.emit_box_jsval(fb, ctx, arg_v, &args[0])?;
            ctx.push_temp_roots(fb, &[lget(arg_b)]);
            let dst = fb.add_local(Type::U64);
            fb.emit(lset(dst, c_u64(VAL_UNDEFINED)));
            let fn_json = if sym_name == "tachyon_json_parse_1" {
                self.mb.fn_json_parse_1()
            } else {
                self.mb.fn_json_stringify_1()
            };
            fb.emit(call_c_op(
                fn_json,
                vec![
                    lget(ctx.cx_local),
                    lget(arg_b),
                    fb.frame_ptr(ctx.scratch_u64_off),
                ],
                Some(ctx.st_local),
            ));
            ctx.pop_temp_roots(fb, saved);
            fb.emit_check_status(ctx.st_local, ctx.err_target());
            fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
            return Ok(dst);
        }
        if sym_name == "tachyon_dynamic_import_raw" && args.len() == 2 {
            let saved = ctx.active_temp_roots;
            let spec_v = self.emit_expr(fb, ctx, &args[0])?;
            ctx.push_temp_roots(fb, &[lget(spec_v)]);
            let opts_v = self.emit_expr(fb, ctx, &args[1])?;
            ctx.push_temp_roots(fb, &[lget(opts_v)]);
            let dst = fb.add_local(Type::U64);
            fb.emit(lset(dst, c_u64(VAL_UNDEFINED)));
            let fn_dyn = self.mb.fn_dynamic_import_raw();
            fb.emit(call_c_op(
                fn_dyn,
                vec![
                    lget(ctx.cx_local),
                    lget(spec_v),
                    lget(opts_v),
                    fb.frame_ptr(ctx.scratch_u64_off),
                ],
                Some(ctx.st_local),
            ));
            ctx.pop_temp_roots(fb, saved);
            fb.emit_check_status(ctx.st_local, ctx.err_target());
            fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
            return Ok(dst);
        }
        let sym_params: Vec<AbiType> = args.iter().map(|a| val_type_to_abi(a.ty)).collect();
        let saved = ctx.active_temp_roots;
        let mut eval_args = Vec::with_capacity(args.len());
        for a in args {
            let v = self.emit_expr(fb, ctx, a)?;
            if a.ty == ValType::JsVal {
                ctx.push_temp_roots(fb, &[lget(v)]);
            }
            eval_args.push(lget(v));
        }
        let ext_idx = self
            .mb
            .intern_extern_fn(&sym_name, sym_params, val_type_to_abi(sym_ret));
        let ret_local = val_type_to_njvm(sym_ret).map(|t| fb.add_local(t));
        fb.emit(call_c_op(ext_idx, eval_args, ret_local));
        ctx.pop_temp_roots(fb, saved);
        Ok(ret_local.unwrap_or_else(|| {
            let z = fb.add_local(Type::I32);
            fb.emit(lset(z, c_i32(0)));
            z
        }))
    }

    pub(super) fn emit_make_closure(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        func: FuncId,
        captures: &[Expr],
        _static_cache_slot: Option<u32>,
    ) -> Result<u32, NjvmBackendError> {
        let saved = ctx.active_temp_roots;
        let mut cap_locals = Vec::with_capacity(captures.len());
        for c in captures {
            let v = self.emit_expr(fb, ctx, c)?;
            let vb = self.emit_box_jsval(fb, ctx, v, c)?;
            ctx.push_temp_roots(fb, &[lget(vb)]);
            cap_locals.push(vb);
        }
        let (_, entry_idx) = self.func_indices[&func];
        let (caps_ptr, cap_cnt) = if cap_locals.is_empty() {
            (c_null(), 0u64)
        } else {
            let off = fb.alloc_frame_slot((cap_locals.len() as u32) * 8, 8);
            for (i, &cl) in cap_locals.iter().enumerate() {
                fb.emit(store(
                    MemType::I64,
                    fb.frame_ptr(off + (i as u32) * 8),
                    lget(cl),
                    0,
                    8,
                ));
            }
            (fb.frame_ptr(off), cap_locals.len() as u64)
        };
        let coro_kind = self.aot_module.functions[func.0 as usize].coroutine;
        if coro_kind.is_coroutine() {
            let fn_mc = self.mb.fn_make_coro_closure();
            fb.emit(call_c_op(
                fn_mc,
                vec![
                    lget(ctx.cx_local),
                    NExpr::FuncAddr(entry_idx),
                    c_u32(coro_kind.abi_tag()),
                    caps_ptr,
                    c_u64(cap_cnt),
                    fb.frame_ptr(ctx.scratch_u64_off),
                ],
                Some(ctx.st_local),
            ));
        } else {
            let fn_mc = self.mb.fn_make_closure();
            fb.emit(call_c_op(
                fn_mc,
                vec![
                    lget(ctx.cx_local),
                    NExpr::FuncAddr(entry_idx),
                    caps_ptr,
                    c_u64(cap_cnt),
                    fb.frame_ptr(ctx.scratch_u64_off),
                ],
                Some(ctx.st_local),
            ));
        }
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        let dst = fb.add_local(Type::U64);
        fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        Ok(dst)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_array_ho_call(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        array: &Expr,
        method: ArrayHoMethod,
        method_name: StringId,
        callback: FuncId,
        captures: &[Expr],
        init: Option<&Expr>,
    ) -> Result<u32, NjvmBackendError> {
        let saved = ctx.active_temp_roots;
        let rv = self.emit_expr(fb, ctx, array)?;
        let rbox = self.emit_box_jsval(fb, ctx, rv, array)?;
        ctx.push_temp_roots(fb, &[lget(rbox)]);

        let mut cap_locals = Vec::with_capacity(captures.len());
        for c in captures {
            let cv = self.emit_expr(fb, ctx, c)?;
            let cb = self.emit_box_jsval(fb, ctx, cv, c)?;
            ctx.push_temp_roots(fb, &[lget(cb)]);
            cap_locals.push(cb);
        }
        let init_box = if let Some(init_expr) = init {
            let iv = self.emit_expr(fb, ctx, init_expr)?;
            let ib = self.emit_box_jsval(fb, ctx, iv, init_expr)?;
            ctx.push_temp_roots(fb, &[lget(ib)]);
            Some(ib)
        } else {
            None
        };

        let dst = fb.add_local(Type::U64);
        fb.emit(lset(dst, c_u64(VAL_UNDEFINED)));

        let method_id = method.runtime_id();
        let mbuf_off = fb.alloc_frame_slot(8, 8);
        let mlen_off = fb.alloc_frame_slot(4, 4);
        let ok_l = fb.add_local(Type::U8);
        let fn_amb = self.mb.fn_array_method_buf();
        fb.emit(call_c_op(
            fn_amb,
            vec![
                lget(ctx.cx_local),
                lget(rbox),
                c_u32(method_id),
                fb.frame_ptr(mbuf_off),
                fb.frame_ptr(mlen_off),
            ],
            Some(ok_l),
        ));

        let slow = fb.fresh_label();
        let done = fb.fresh_label();
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                conv(Type::U8, Type::I32, lget(ok_l)),
                c_i32(0),
                Type::I32,
            ),
            target: slow,
        });

        // Fast inline loop path
        let mlen = fb.add_local(Type::U32);
        fb.emit(lset(mlen, load_u32(fb.frame_ptr(mlen_off), 0)));
        let acc_slot_off = fb.alloc_frame_slot(8, 8);
        let init_val = init_box.map_or_else(|| c_u64(VAL_UNDEFINED), lget);
        fb.emit(store(
            MemType::I64,
            fb.frame_ptr(acc_slot_off),
            init_val.clone(),
            0,
            8,
        ));

        let inner_saved = ctx.active_temp_roots;
        // Keep accumulator rooted in a dedicated temp root slot index so we can update it in place
        let acc_root_idx = ctx.fixed_root_slots + ctx.active_temp_roots;
        ctx.push_temp_roots(fb, &[init_val]);

        if method_id == 0 {
            let fn_na = self.mb.fn_new_array();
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
            fb.emit_check_status(ctx.st_local, ctx.err_target());
            fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        } else if method_id == 1 {
            let fn_nas = self.mb.fn_new_array_sized();
            fb.emit(call_c_op(
                fn_nas,
                vec![
                    lget(ctx.cx_local),
                    lget(mlen),
                    fb.frame_ptr(ctx.scratch_u64_off),
                ],
                Some(ctx.st_local),
            ));
            fb.emit_check_status(ctx.st_local, ctx.err_target());
            fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        }
        ctx.push_temp_roots(fb, &[lget(dst)]);

        let prev_env = if !cap_locals.is_empty() {
            let coff = fb.alloc_frame_slot((cap_locals.len() as u32) * 8, 8);
            for (i, &cl) in cap_locals.iter().enumerate() {
                fb.emit(store(
                    MemType::I64,
                    fb.frame_ptr(coff + (i as u32) * 8),
                    lget(cl),
                    0,
                    8,
                ));
            }
            let fn_me = self.mb.fn_make_env();
            fb.emit(call_c_op(
                fn_me,
                vec![
                    lget(ctx.cx_local),
                    fb.frame_ptr(coff),
                    c_u64(cap_locals.len() as u64),
                    fb.frame_ptr(ctx.scratch_u64_off),
                ],
                Some(ctx.st_local),
            ));
            fb.emit_check_status(ctx.st_local, ctx.err_target());
            let env_val = fb.add_local(Type::U64);
            fb.emit(lset(
                env_val,
                load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0),
            ));
            ctx.push_temp_roots(fb, &[lget(env_val)]);
            self.emit_swap_env_inline(fb, ctx.cx_local, conv(Type::U64, Type::U32, lget(env_val)))
        } else {
            self.emit_swap_env_inline(fb, ctx.cx_local, c_u32(0xFFFF_FFFF))
        };

        let cb_err = fb.fresh_label();
        let loop_head = fb.fresh_label();
        let loop_exit = fb.fresh_label();
        let mi = fb.add_local(Type::U32);
        fb.emit(lset(mi, c_u32(0)));
        let emitted_fast_ho = if method_id == 1 && cap_locals.is_empty() {
            self.try_emit_fast_map(fb, ctx, rbox, mlen, dst, mi, callback, loop_exit)
        } else if method_id == 3 {
            self.try_emit_fast_foreach_bucket(
                fb,
                ctx,
                rbox,
                mbuf_off,
                mlen,
                &cap_locals,
                mi,
                callback,
                loop_exit,
            )
        } else {
            false
        };
        fb.emit_label(loop_head);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(mi), lget(mlen), Type::U32),
            target: loop_exit,
        });

        let mel = fb.add_local(Type::U64);
        let get_slow = fb.fresh_label();
        let get_done = fb.fresh_label();
        if !emitted_fast_ho {
            self.emit_elem_get_fast(fb, ctx.cx_local, rbox, mi, mel, get_slow);
            fb.emit(Op::Jmp { target: get_done });
        }
        fb.emit_label(get_slow);
        let fn_ge = self.mb.fn_get_elem();
        fb.emit(call_c_op(
            fn_ge,
            vec![
                lget(ctx.cx_local),
                lget(rbox),
                box_u32_expr(lget(mi)),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        fb.emit_check_status(ctx.st_local, cb_err);
        fb.emit(lset(mel, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        fb.emit_label(get_done);

        let loop_saved = ctx.active_temp_roots;
        ctx.push_temp_roots(fb, &[lget(mel)]);

        let cb_fn = &self.aot_module.functions[callback.0 as usize];
        let mut cb_ret_ty = cb_fn.return_type;
        let cb_param_tys: Vec<ValType> = cb_fn
            .params
            .iter()
            .map(|pid| cb_fn.locals[pid.0 as usize].ty)
            .collect();
        let is_reduce = method.is_reduce();
        let dummy = Expr::const_undefined();
        let cb_ret_local = if emitted_fast_ho {
            let raw_args = if is_reduce {
                vec![
                    load_u64(fb.frame_ptr(acc_slot_off), 0),
                    lget(mel),
                    box_u32_expr(lget(mi)),
                    lget(rbox),
                ]
            } else {
                vec![lget(mel), box_u32_expr(lget(mi)), lget(rbox)]
            };
            let res = self.emit_cold_cb_entry_call(fb, ctx, callback, &raw_args, cb_err);
            if let Some((l, ty)) = res {
                cb_ret_ty = ty;
                Some(l)
            } else {
                None
            }
        } else {
            let mut cb_args = Vec::with_capacity(cb_param_tys.len());
            for (pi, &pty) in cb_param_tys.iter().enumerate() {
                let raw_l = fb.add_local(Type::U64);
                let raw_e = if is_reduce {
                    match pi {
                        0 => load_u64(fb.frame_ptr(acc_slot_off), 0),
                        1 => lget(mel),
                        2 => box_u32_expr(lget(mi)),
                        3 => lget(rbox),
                        _ => c_u64(VAL_UNDEFINED),
                    }
                } else {
                    match pi {
                        0 => lget(mel),
                        1 => box_u32_expr(lget(mi)),
                        2 => lget(rbox),
                        _ => c_u64(VAL_UNDEFINED),
                    }
                };
                fb.emit(lset(raw_l, raw_e));
                let coerced =
                    self.emit_coerce_local(fb, ctx, raw_l, ValType::JsVal, pty, &dummy)?;
                if pty != ValType::None {
                    cb_args.push(lget(coerced));
                }
            }

            if self.pure_fast_funcs.contains(&callback) {
                let (direct_idx, _) = self.func_indices[&callback];
                let call_expr = NExpr::Call {
                    func_idx: direct_idx,
                    args: cb_args,
                };
                if cb_ret_ty != ValType::None {
                    let ty = val_type_to_njvm(cb_ret_ty).unwrap_or(Type::U64);
                    let l = fb.add_local(ty);
                    fb.emit(lset(l, call_expr));
                    Some(l)
                } else {
                    fb.emit(Op::Drop { val: call_expr });
                    None
                }
            } else {
                let cb_out_off = if cb_ret_ty != ValType::None {
                    Some(fb.alloc_frame_slot(8, 8))
                } else {
                    None
                };
                self.emit_direct_call_raw(
                    fb,
                    ctx,
                    callback,
                    c_u64(VAL_UNDEFINED),
                    cb_args,
                    cb_out_off.map(|off| fb.frame_ptr(off)),
                );
                fb.emit_check_status(ctx.st_local, cb_err);

                cb_out_off.map(|off| {
                    let ty = val_type_to_njvm(cb_ret_ty).unwrap_or(Type::U64);
                    let l = fb.add_local(ty);
                    let val_expr = match cb_ret_ty {
                        ValType::I32 => load(MemType::I32, fb.frame_ptr(off), 0, 4),
                        ValType::U32 => load_u32(fb.frame_ptr(off), 0),
                        ValType::F64 => load(MemType::F64, fb.frame_ptr(off), 0, 8),
                        ValType::JsVal => load_u64(fb.frame_ptr(off), 0),
                        ValType::Ptr => load(MemType::Ptr, fb.frame_ptr(off), 0, 8),
                        ValType::None => unreachable!(),
                    };
                    fb.emit(lset(l, val_expr));
                    l
                })
            }
        };

        if method_id == 0 {
            // filter
            if let Some(rl) = cb_ret_local {
                let truth = self.emit_truthy_local(fb, ctx, rl, cb_ret_ty);
                let skip_push = fb.fresh_label();
                let push_slow = fb.fresh_label();
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Eq, lget(truth), c_i32(0), Type::I32),
                    target: skip_push,
                });
                self.emit_array_push1_fast(fb, ctx.cx_local, dst, mel, None, push_slow);
                fb.emit(Op::Jmp { target: skip_push });
                fb.emit_label(push_slow);
                let fn_p1 = self.mb.fn_array_push1();
                fb.emit(call_c_op(
                    fn_p1,
                    vec![lget(ctx.cx_local), lget(dst), lget(mel), c_null()],
                    Some(ctx.st_local),
                ));
                fb.emit_check_status(ctx.st_local, cb_err);
                fb.emit_label(skip_push);
            }
        } else if method_id == 1 {
            // map
            let mval = if let Some(rl) = cb_ret_local {
                self.emit_coerce_local(fb, ctx, rl, cb_ret_ty, ValType::JsVal, &dummy)?
            } else {
                let u = fb.add_local(Type::U64);
                fb.emit(lset(u, c_u64(VAL_UNDEFINED)));
                u
            };
            let set_slow = fb.fresh_label();
            let set_done = fb.fresh_label();
            if !emitted_fast_ho {
                self.emit_elem_set_fast(fb, ctx.cx_local, dst, mi, mval, set_slow);
                fb.emit(Op::Jmp { target: set_done });
            }
            fb.emit_label(set_slow);
            let fn_se = self.mb.fn_set_elem();
            fb.emit(call_c_op(
                fn_se,
                vec![
                    lget(ctx.cx_local),
                    lget(dst),
                    box_u32_expr(lget(mi)),
                    lget(mval),
                ],
                Some(ctx.st_local),
            ));
            fb.emit_check_status(ctx.st_local, cb_err);
            fb.emit_label(set_done);
        } else if method_id == 2 {
            // reduce
            let mval = if let Some(rl) = cb_ret_local {
                self.emit_coerce_local(fb, ctx, rl, cb_ret_ty, ValType::JsVal, &dummy)?
            } else {
                let u = fb.add_local(Type::U64);
                fb.emit(lset(u, c_u64(VAL_UNDEFINED)));
                u
            };
            fb.emit(store(
                MemType::I64,
                fb.frame_ptr(acc_slot_off),
                lget(mval),
                0,
                8,
            ));
            if let Some(slots_off) = ctx.root_slots_off {
                fb.emit(store(
                    MemType::I64,
                    fb.frame_ptr(slots_off + acc_root_idx * 8),
                    lget(mval),
                    0,
                    8,
                ));
            }
        }

        ctx.pop_temp_roots(fb, loop_saved);
        fb.emit(lset(mi, bin(BinaryOp::Add, lget(mi), c_u32(1), Type::U32)));
        fb.emit(Op::Jmp { target: loop_head });

        fb.emit_label(cb_err);
        self.emit_restore_env_inline(fb, ctx.cx_local, prev_env);
        fb.emit(Op::Jmp {
            target: ctx.err_target(),
        });

        fb.emit_label(loop_exit);
        self.emit_restore_env_inline(fb, ctx.cx_local, prev_env);
        if method_id == 2 {
            fb.emit(lset(dst, load_u64(fb.frame_ptr(acc_slot_off), 0)));
        }
        ctx.pop_temp_roots(fb, inner_saved);
        fb.emit(Op::Jmp { target: done });

        // Fallback path: construct closure, look up method, call generically
        fb.emit_label(slow);
        let (_, cb_entry_idx) = self.func_indices[&callback];
        let (caps_ptr, cap_cnt) = if cap_locals.is_empty() {
            (c_null(), 0u64)
        } else {
            let coff = fb.alloc_frame_slot((cap_locals.len() as u32) * 8, 8);
            for (i, &cl) in cap_locals.iter().enumerate() {
                fb.emit(store(
                    MemType::I64,
                    fb.frame_ptr(coff + (i as u32) * 8),
                    lget(cl),
                    0,
                    8,
                ));
            }
            (fb.frame_ptr(coff), cap_locals.len() as u64)
        };
        let fn_mc = self.mb.fn_make_closure();
        fb.emit(call_c_op(
            fn_mc,
            vec![
                lget(ctx.cx_local),
                NExpr::FuncAddr(cb_entry_idx),
                caps_ptr,
                c_u64(cap_cnt),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        let fb_fn = fb.add_local(Type::U64);
        fb.emit(lset(fb_fn, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        let fb_saved = ctx.active_temp_roots;
        ctx.push_temp_roots(fb, &[lget(fb_fn)]);

        let fb_prop = fb.add_local(Type::U64);
        self.emit_prop_get_ic(fb, ctx, rbox, method_name, fb_prop);
        ctx.push_temp_roots(fb, &[lget(fb_prop)]);

        let (cargs_ptr, cargs_cnt) = if let Some(ib) = init_box {
            let off = fb.alloc_frame_slot(16, 8);
            fb.emit(store(MemType::I64, fb.frame_ptr(off), lget(fb_fn), 0, 8));
            fb.emit(store(MemType::I64, fb.frame_ptr(off + 8), lget(ib), 0, 8));
            (fb.frame_ptr(off), 2u64)
        } else {
            let off = fb.alloc_frame_slot(8, 8);
            fb.emit(store(MemType::I64, fb.frame_ptr(off), lget(fb_fn), 0, 8));
            (fb.frame_ptr(off), 1u64)
        };
        let fn_call = self.mb.fn_call();
        fb.emit(call_c_op(
            fn_call,
            vec![
                lget(ctx.cx_local),
                lget(fb_prop),
                lget(rbox),
                cargs_ptr,
                c_u64(cargs_cnt),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, fb_saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));

        fb.emit_label(done);
        ctx.pop_temp_roots(fb, saved);
        self.emit_refresh_fast_buffers(fb, ctx);
        Ok(dst)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_array_filter_map_reduce(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        array: &Expr,
        filter_cb: FuncId,
        _filter_caps: &[Expr],
        map_cb: FuncId,
        _map_caps: &[Expr],
        reduce_cb: FuncId,
        _reduce_caps: &[Expr],
        init: &Expr,
    ) -> Result<u32, NjvmBackendError> {
        let saved = ctx.active_temp_roots;
        let rv = self.emit_expr(fb, ctx, array)?;
        let rbox = self.emit_box_jsval(fb, ctx, rv, array)?;
        ctx.push_temp_roots(fb, &[lget(rbox)]);
        let iv = self.emit_expr(fb, ctx, init)?;
        let ibox = self.emit_box_jsval(fb, ctx, iv, init)?;
        ctx.push_temp_roots(fb, &[lget(ibox)]);

        let dst = fb.add_local(Type::U64);
        fb.emit(lset(dst, c_u64(VAL_UNDEFINED)));
        let mbuf_off = fb.alloc_frame_slot(8, 8);
        let mlen_off = fb.alloc_frame_slot(4, 4);
        let ok_l = fb.add_local(Type::U8);
        let fn_amb = self.mb.fn_array_method_buf();
        fb.emit(call_c_op(
            fn_amb,
            vec![
                lget(ctx.cx_local),
                lget(rbox),
                c_u32(0),
                fb.frame_ptr(mbuf_off),
                fb.frame_ptr(mlen_off),
            ],
            Some(ok_l),
        ));
        let slow = fb.fresh_label();
        let done = fb.fresh_label();
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                conv(Type::U8, Type::I32, lget(ok_l)),
                c_i32(0),
                Type::I32,
            ),
            target: slow,
        });

        let mlen = fb.add_local(Type::U32);
        fb.emit(lset(mlen, load_u32(fb.frame_ptr(mlen_off), 0)));
        let acc_slot_off = fb.alloc_frame_slot(8, 8);
        fb.emit(store(
            MemType::I64,
            fb.frame_ptr(acc_slot_off),
            lget(ibox),
            0,
            8,
        ));
        let acc_root_idx = ctx.fixed_root_slots + ctx.active_temp_roots;
        ctx.push_temp_roots(fb, &[lget(ibox)]);

        let prev_env = self.emit_swap_env_inline(fb, ctx.cx_local, c_u32(0xFFFF_FFFF));
        let cb_err = fb.fresh_label();
        let loop_head = fb.fresh_label();
        let loop_next = fb.fresh_label();
        let loop_exit = fb.fresh_label();
        let mi = fb.add_local(Type::U32);
        fb.emit(lset(mi, c_u32(0)));
        let mfi = fb.add_local(Type::U32);
        fb.emit(lset(mfi, c_u32(0)));
        let emitted_fast_fmr = self.try_emit_fast_fmr(
            fb,
            ctx,
            mbuf_off,
            mlen,
            ibox,
            acc_slot_off,
            acc_root_idx,
            mi,
            filter_cb,
            map_cb,
            reduce_cb,
            loop_exit,
        );
        fb.emit_label(loop_head);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(mi), lget(mlen), Type::U32),
            target: loop_exit,
        });

        let mel = fb.add_local(Type::U64);
        let get_slow = fb.fresh_label();
        let get_done = fb.fresh_label();
        if !emitted_fast_fmr {
            self.emit_elem_get_fast(fb, ctx.cx_local, rbox, mi, mel, get_slow);
            fb.emit(Op::Jmp { target: get_done });
        }
        fb.emit_label(get_slow);
        let fn_ge = self.mb.fn_get_elem();
        fb.emit(call_c_op(
            fn_ge,
            vec![
                lget(ctx.cx_local),
                lget(rbox),
                box_u32_expr(lget(mi)),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        fb.emit_check_status(ctx.st_local, cb_err);
        fb.emit(lset(mel, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        fb.emit_label(get_done);

        let iter_saved = ctx.active_temp_roots;
        ctx.push_temp_roots(fb, &[lget(mel)]);
        let dummy = Expr::const_undefined();

        // 1. Filter callback (use cold entry call when fast loop already handles the hot path)
        let f_ret = if emitted_fast_fmr {
            self.emit_cold_cb_entry_call(
                fb,
                ctx,
                filter_cb,
                &[lget(mel), box_u32_expr(lget(mi)), lget(rbox)],
                cb_err,
            )
        } else {
            self.emit_inline_cb_call(
                fb,
                ctx,
                filter_cb,
                &[lget(mel), box_u32_expr(lget(mi)), lget(rbox)],
                cb_err,
            )?
        };
        if let Some((fl, fty)) = f_ret {
            let truth = self.emit_truthy_local(fb, ctx, fl, fty);
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Eq, lget(truth), c_i32(0), Type::I32),
                target: loop_next,
            });
        } else {
            fb.emit(Op::Jmp { target: loop_next });
        }

        // 2. Map callback
        let m_ret = if emitted_fast_fmr {
            self.emit_cold_cb_entry_call(
                fb,
                ctx,
                map_cb,
                &[lget(mel), box_u32_expr(lget(mfi)), c_u64(VAL_UNDEFINED)],
                cb_err,
            )
        } else {
            self.emit_inline_cb_call(
                fb,
                ctx,
                map_cb,
                &[lget(mel), box_u32_expr(lget(mfi)), c_u64(VAL_UNDEFINED)],
                cb_err,
            )?
        };
        let mapped = if let Some((ml, mty)) = m_ret {
            self.emit_coerce_local(fb, ctx, ml, mty, ValType::JsVal, &dummy)?
        } else {
            let u = fb.add_local(Type::U64);
            fb.emit(lset(u, c_u64(VAL_UNDEFINED)));
            u
        };
        ctx.push_temp_roots(fb, &[lget(mapped)]);

        // 3. Reduce callback
        let cur_acc = load_u64(fb.frame_ptr(acc_slot_off), 0);
        let r_ret = if emitted_fast_fmr {
            self.emit_cold_cb_entry_call(
                fb,
                ctx,
                reduce_cb,
                &[
                    cur_acc,
                    lget(mapped),
                    box_u32_expr(lget(mfi)),
                    c_u64(VAL_UNDEFINED),
                ],
                cb_err,
            )
        } else {
            self.emit_inline_cb_call(
                fb,
                ctx,
                reduce_cb,
                &[
                    cur_acc,
                    lget(mapped),
                    box_u32_expr(lget(mfi)),
                    c_u64(VAL_UNDEFINED),
                ],
                cb_err,
            )?
        };
        let next_acc = if let Some((rl, rty)) = r_ret {
            self.emit_coerce_local(fb, ctx, rl, rty, ValType::JsVal, &dummy)?
        } else {
            let u = fb.add_local(Type::U64);
            fb.emit(lset(u, c_u64(VAL_UNDEFINED)));
            u
        };
        fb.emit(store(
            MemType::I64,
            fb.frame_ptr(acc_slot_off),
            lget(next_acc),
            0,
            8,
        ));
        if let Some(slots_off) = ctx.root_slots_off {
            fb.emit(store(
                MemType::I64,
                fb.frame_ptr(slots_off + acc_root_idx * 8),
                lget(next_acc),
                0,
                8,
            ));
        }
        fb.emit(lset(
            mfi,
            bin(BinaryOp::Add, lget(mfi), c_u32(1), Type::U32),
        ));

        fb.emit_label(loop_next);
        ctx.pop_temp_roots(fb, iter_saved);
        fb.emit(lset(mi, bin(BinaryOp::Add, lget(mi), c_u32(1), Type::U32)));
        fb.emit(Op::Jmp { target: loop_head });

        fb.emit_label(cb_err);
        self.emit_restore_env_inline(fb, ctx.cx_local, prev_env);
        fb.emit(Op::Jmp {
            target: ctx.err_target(),
        });

        fb.emit_label(loop_exit);
        self.emit_restore_env_inline(fb, ctx.cx_local, prev_env);
        fb.emit(lset(dst, load_u64(fb.frame_ptr(acc_slot_off), 0)));
        fb.emit(Op::Jmp { target: done });

        // Slow fallback: array.filter(f).map(m).reduce(r, init)
        fb.emit_label(slow);
        let f_cl = self.emit_zero_cap_closure(fb, ctx, filter_cb);
        ctx.push_temp_roots(fb, &[lget(f_cl)]);
        let a1 = self.emit_call_method_by_name(fb, ctx, rbox, "filter", &[lget(f_cl)]);
        ctx.push_temp_roots(fb, &[lget(a1)]);
        let m_cl = self.emit_zero_cap_closure(fb, ctx, map_cb);
        ctx.push_temp_roots(fb, &[lget(m_cl)]);
        let a2 = self.emit_call_method_by_name(fb, ctx, a1, "map", &[lget(m_cl)]);
        ctx.push_temp_roots(fb, &[lget(a2)]);
        let r_cl = self.emit_zero_cap_closure(fb, ctx, reduce_cb);
        ctx.push_temp_roots(fb, &[lget(r_cl)]);
        let res = self.emit_call_method_by_name(fb, ctx, a2, "reduce", &[lget(r_cl), lget(ibox)]);
        fb.emit(lset(dst, lget(res)));

        fb.emit_label(done);
        ctx.pop_temp_roots(fb, saved);
        self.emit_refresh_fast_buffers(fb, ctx);
        Ok(dst)
    }

    pub(super) fn emit_array_filter_len(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        array: &Expr,
        filter_cb: FuncId,
        _filter_caps: &[Expr],
    ) -> Result<u32, NjvmBackendError> {
        let saved = ctx.active_temp_roots;
        let rv = self.emit_expr(fb, ctx, array)?;
        let rbox = self.emit_box_jsval(fb, ctx, rv, array)?;
        ctx.push_temp_roots(fb, &[lget(rbox)]);

        let dst = fb.add_local(Type::I32);
        fb.emit(lset(dst, c_i32(0)));
        let mbuf_off = fb.alloc_frame_slot(8, 8);
        let mlen_off = fb.alloc_frame_slot(4, 4);
        let ok_l = fb.add_local(Type::U8);
        let fn_amb = self.mb.fn_array_method_buf();
        fb.emit(call_c_op(
            fn_amb,
            vec![
                lget(ctx.cx_local),
                lget(rbox),
                c_u32(0),
                fb.frame_ptr(mbuf_off),
                fb.frame_ptr(mlen_off),
            ],
            Some(ok_l),
        ));
        let slow = fb.fresh_label();
        let done = fb.fresh_label();
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                conv(Type::U8, Type::I32, lget(ok_l)),
                c_i32(0),
                Type::I32,
            ),
            target: slow,
        });

        let mlen = fb.add_local(Type::U32);
        fb.emit(lset(mlen, load_u32(fb.frame_ptr(mlen_off), 0)));
        let prev_env = self.emit_swap_env_inline(fb, ctx.cx_local, c_u32(0xFFFF_FFFF));
        let cb_err = fb.fresh_label();
        let loop_head = fb.fresh_label();
        let loop_next = fb.fresh_label();
        let loop_exit = fb.fresh_label();
        let mi = fb.add_local(Type::U32);
        fb.emit(lset(mi, c_u32(0)));
        let emitted_fast_flen =
            self.try_emit_fast_filter_len(fb, ctx, mbuf_off, mlen, mi, dst, filter_cb, loop_exit);
        fb.emit_label(loop_head);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(mi), lget(mlen), Type::U32),
            target: loop_exit,
        });
        let mel = fb.add_local(Type::U64);
        let get_slow = fb.fresh_label();
        let get_done = fb.fresh_label();
        if !emitted_fast_flen {
            self.emit_elem_get_fast(fb, ctx.cx_local, rbox, mi, mel, get_slow);
            fb.emit(Op::Jmp { target: get_done });
        }
        fb.emit_label(get_slow);
        let fn_ge = self.mb.fn_get_elem();
        fb.emit(call_c_op(
            fn_ge,
            vec![
                lget(ctx.cx_local),
                lget(rbox),
                box_u32_expr(lget(mi)),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        fb.emit_check_status(ctx.st_local, cb_err);
        fb.emit(lset(mel, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        fb.emit_label(get_done);

        let iter_saved = ctx.active_temp_roots;
        ctx.push_temp_roots(fb, &[lget(mel)]);
        let f_ret = if emitted_fast_flen {
            self.emit_cold_cb_entry_call(
                fb,
                ctx,
                filter_cb,
                &[lget(mel), box_u32_expr(lget(mi)), lget(rbox)],
                cb_err,
            )
        } else {
            self.emit_inline_cb_call(
                fb,
                ctx,
                filter_cb,
                &[lget(mel), box_u32_expr(lget(mi)), lget(rbox)],
                cb_err,
            )?
        };
        if let Some((fl, fty)) = f_ret {
            let truth = self.emit_truthy_local(fb, ctx, fl, fty);
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Eq, lget(truth), c_i32(0), Type::I32),
                target: loop_next,
            });
            fb.emit(lset(
                dst,
                bin(BinaryOp::Add, lget(dst), c_i32(1), Type::I32),
            ));
        }
        fb.emit_label(loop_next);
        ctx.pop_temp_roots(fb, iter_saved);
        fb.emit(lset(mi, bin(BinaryOp::Add, lget(mi), c_u32(1), Type::U32)));
        fb.emit(Op::Jmp { target: loop_head });

        fb.emit_label(cb_err);
        self.emit_restore_env_inline(fb, ctx.cx_local, prev_env);
        fb.emit(Op::Jmp {
            target: ctx.err_target(),
        });

        fb.emit_label(loop_exit);
        self.emit_restore_env_inline(fb, ctx.cx_local, prev_env);
        fb.emit(Op::Jmp { target: done });

        // Slow fallback
        fb.emit_label(slow);
        let f_cl = self.emit_zero_cap_closure(fb, ctx, filter_cb);
        ctx.push_temp_roots(fb, &[lget(f_cl)]);
        let filtered = self.emit_call_method_by_name(fb, ctx, rbox, "filter", &[lget(f_cl)]);
        ctx.push_temp_roots(fb, &[lget(filtered)]);
        let fn_lg = self.mb.fn_len_get();
        fb.emit(call_c_op(
            fn_lg,
            vec![
                lget(ctx.cx_local),
                lget(filtered),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        let raw_len = fb.add_local(Type::U32);
        fb.emit(lset(
            raw_len,
            load_u32(fb.frame_ptr(ctx.scratch_u64_off), 0),
        ));
        fb.emit(lset(dst, conv(Type::U32, Type::I32, lget(raw_len))));

        fb.emit_label(done);
        ctx.pop_temp_roots(fb, saved);
        self.emit_refresh_fast_buffers(fb, ctx);
        Ok(dst)
    }

    /// Calls a compiled callback via its unified ABI entry wrapper (`tachyon_entry_K`)
    /// so NJVM does not inline cold fallback callback bodies into large caller functions.
    fn emit_cold_cb_entry_call(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        cb_id: FuncId,
        raw_args: &[NExpr],
        on_err: njvm_ir::LabelId,
    ) -> Option<(u32, ValType)> {
        let (_, entry_idx) = self.func_indices[&cb_id];
        let (args_ptr, argc) = if raw_args.is_empty() {
            (c_null(), 0u64)
        } else {
            let off = fb.alloc_frame_slot((raw_args.len() as u32) * 8, 8);
            for (i, a) in raw_args.iter().enumerate() {
                fb.emit(store(
                    MemType::I64,
                    fb.frame_ptr(off + (i as u32) * 8),
                    a.clone(),
                    0,
                    8,
                ));
            }
            (fb.frame_ptr(off), raw_args.len() as u64)
        };
        let out_off = fb.alloc_frame_slot(8, 8);
        fb.emit(store(
            MemType::I64,
            fb.frame_ptr(out_off),
            c_u64(VAL_UNDEFINED),
            0,
            8,
        ));
        fb.emit(lset(
            ctx.st_local,
            NExpr::Call {
                func_idx: entry_idx,
                args: vec![
                    lget(ctx.cx_local),
                    c_u64(VAL_UNDEFINED),
                    args_ptr,
                    c_u64(argc),
                    fb.frame_ptr(out_off),
                ],
            },
        ));
        fb.emit_check_status(ctx.st_local, on_err);
        let l = fb.add_local(Type::U64);
        fb.emit(lset(l, load_u64(fb.frame_ptr(out_off), 0)));
        Some((l, ValType::JsVal))
    }

    fn emit_inline_cb_call(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        cb_id: FuncId,
        raw_args: &[NExpr],
        on_err: njvm_ir::LabelId,
    ) -> Result<Option<(u32, ValType)>, NjvmBackendError> {
        let cb_fn = &self.aot_module.functions[cb_id.0 as usize];
        let cb_ret_ty = cb_fn.return_type;
        let cb_param_tys: Vec<ValType> = cb_fn
            .params
            .iter()
            .map(|pid| cb_fn.locals[pid.0 as usize].ty)
            .collect();
        let dummy = Expr::const_undefined();
        let mut cb_args = Vec::with_capacity(cb_param_tys.len());
        for (pi, &pty) in cb_param_tys.iter().enumerate() {
            let rl = fb.add_local(Type::U64);
            let re = raw_args
                .get(pi)
                .cloned()
                .unwrap_or_else(|| c_u64(VAL_UNDEFINED));
            fb.emit(lset(rl, re));
            let coerced = self.emit_coerce_local(fb, ctx, rl, ValType::JsVal, pty, &dummy)?;
            if pty != ValType::None {
                cb_args.push(lget(coerced));
            }
        }
        if self.pure_fast_funcs.contains(&cb_id) {
            let (direct_idx, _) = self.func_indices[&cb_id];
            let call_expr = NExpr::Call {
                func_idx: direct_idx,
                args: cb_args,
            };
            if cb_ret_ty != ValType::None {
                let ty = val_type_to_njvm(cb_ret_ty).unwrap_or(Type::U64);
                let l = fb.add_local(ty);
                fb.emit(lset(l, call_expr));
                Ok(Some((l, cb_ret_ty)))
            } else {
                fb.emit(Op::Drop { val: call_expr });
                Ok(None)
            }
        } else {
            let out_off = if cb_ret_ty != ValType::None {
                Some(fb.alloc_frame_slot(8, 8))
            } else {
                None
            };
            self.emit_direct_call_raw(
                fb,
                ctx,
                cb_id,
                c_u64(VAL_UNDEFINED),
                cb_args,
                out_off.map(|off| fb.frame_ptr(off)),
            );
            fb.emit_check_status(ctx.st_local, on_err);
            Ok(out_off.map(|off| {
                let ty = val_type_to_njvm(cb_ret_ty).unwrap_or(Type::U64);
                let l = fb.add_local(ty);
                let val_expr = match cb_ret_ty {
                    ValType::I32 => load(MemType::I32, fb.frame_ptr(off), 0, 4),
                    ValType::U32 => load_u32(fb.frame_ptr(off), 0),
                    ValType::F64 => load(MemType::F64, fb.frame_ptr(off), 0, 8),
                    ValType::JsVal => load_u64(fb.frame_ptr(off), 0),
                    ValType::Ptr => load(MemType::Ptr, fb.frame_ptr(off), 0, 8),
                    ValType::None => unreachable!(),
                };
                fb.emit(lset(l, val_expr));
                (l, cb_ret_ty)
            }))
        }
    }

    fn emit_zero_cap_closure(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        func: FuncId,
    ) -> u32 {
        let (_, entry_idx) = self.func_indices[&func];
        let fn_mc = self.mb.fn_make_closure();
        fb.emit(call_c_op(
            fn_mc,
            vec![
                lget(ctx.cx_local),
                NExpr::FuncAddr(entry_idx),
                c_null(),
                c_u64(0),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        let cl = fb.add_local(Type::U64);
        fb.emit(lset(cl, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        cl
    }

    fn emit_call_method_by_name(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        recv_u64: u32,
        method: &str,
        args: &[NExpr],
    ) -> u32 {
        let m_gid = self.mb.add_rodata(
            format!(
                "__tachyon_mname_{}_{}",
                method,
                self.mb.module.extern_globals.len()
            ),
            method.as_bytes(),
            1,
        );
        let ic_gid = self.alloc_prop_ic();
        let fn_slow = self.mb.fn_prop_get_slow();
        fb.emit(call_c_op(
            fn_slow,
            vec![
                lget(ctx.cx_local),
                lget(recv_u64),
                NExpr::ExternGlobalAddr(m_gid),
                c_u64(method.len() as u64),
                NExpr::ExternGlobalAddr(ic_gid),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        let mfn = fb.add_local(Type::U64);
        fb.emit(lset(mfn, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        let s = ctx.push_temp_roots(fb, &[lget(mfn)]);

        let off = fb.alloc_frame_slot((args.len() as u32).max(1) * 8, 8);
        for (i, a) in args.iter().enumerate() {
            fb.emit(store(
                MemType::I64,
                fb.frame_ptr(off + (i as u32) * 8),
                a.clone(),
                0,
                8,
            ));
        }
        let fn_call = self.mb.fn_call();
        fb.emit(call_c_op(
            fn_call,
            vec![
                lget(ctx.cx_local),
                lget(mfn),
                lget(recv_u64),
                fb.frame_ptr(off),
                c_u64(args.len() as u64),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, s);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        let res = fb.add_local(Type::U64);
        fb.emit(lset(res, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        res
    }
}
