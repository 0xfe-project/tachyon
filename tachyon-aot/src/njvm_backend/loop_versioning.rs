//! Bun-style Typed Loop Versioning with Iteration Restart for `NjvmBackend`.
//!
//! Emits side-effect-free fast loop versions with pre-loop type/layout guards and
//! zero-side-effect iteration restart into the generic scalar fallback loop:
//! 1. Dense numeric array scan/reduction loops (unboxing `JsVal` accumulators into F64
//!    registers and CSE-caching repeated `arr[idx]` loads within each iteration).
//! 2. Hoisted-closure-array numeric loops (pre-verifying `ClosureSlot` identity and
//!    upvalue slot indices once before the loop, inlining the closure arithmetic directly
//!    with zero FFI, zero shadow-root traffic, and zero return-value boxing).

use std::collections::{HashMap, HashSet};

use njvm_ir::{BinaryOp, Expr as NExpr, LabelId as NLabelId, MemType, Op, Type};

use crate::ir::{
    BinOp, ConstLit, ConvertOp, Expr, ExprKind, FuncId, LocalId, PropKey, Stmt, StmtKind, UnOp,
    ValType,
};
use crate::module::FunctionLowering;

use super::abi::{
    BOXED_MIN, CLOSURE_SLOT_ENTRY, CLOSURE_SLOT_ENV_SLOTS_CAP, CLOSURE_SLOT_ENV_SLOTS_START,
    CLOSURE_SLOT_ID, CLOSURE_SLOT_SIZE, HV_CLOSURES, HV_VALUES_PTR, TAG_INT32_HI, TAG_OBJECT_HI,
};
use super::ir_helpers::{
    FnBuilder, bin, c_f64, c_i32, c_u32, c_u64, conv, is_tag_hi, lget, load, load_heap_view,
    load_u32, load_u64, lset, ptr_elem_u32, raw_double_expr, store,
};
use super::{FnCtx, NjvmEmitter};

/// Unboxes a `JsVal` (U64) expected to be a JS number (raw f64 or tagged i32) into `out_f64`,
/// jumping to `fail` if it is neither (including `VAL_EMPTY` holes).
pub(super) fn emit_unbox_num_or_fail(
    fb: &mut FnBuilder,
    val_u64: NExpr,
    out_f64: u32,
    fail: NLabelId,
) {
    let v = fb.add_local(Type::U64);
    fb.emit(lset(v, val_u64));
    let is_i32 = fb.fresh_label();
    let ok = fb.fresh_label();
    fb.emit(Op::JmpIf {
        cond: bin(BinaryOp::Ge, lget(v), c_u64(BOXED_MIN), Type::U64),
        target: is_i32,
    });
    fb.emit(lset(out_f64, raw_double_expr(lget(v))));
    fb.emit(Op::Jmp { target: ok });
    fb.emit_label(is_i32);
    fb.emit(Op::JmpIf {
        cond: bin(
            BinaryOp::Ne,
            bin(BinaryOp::Shr, lget(v), c_u64(48), Type::U64),
            c_u64(TAG_INT32_HI),
            Type::U64,
        ),
        target: fail,
    });
    fb.emit(lset(
        out_f64,
        conv(Type::I32, Type::F64, conv(Type::U64, Type::I32, lget(v))),
    ));
    fb.emit_label(ok);
}

/// Unboxes a `JsVal` (U64) ALREADY PROVEN to be a JS number (raw f64 or tagged i32) into `out_f64`.
fn emit_unbox_proven_num(fb: &mut FnBuilder, val_u64: NExpr, out_f64: u32) {
    let v = fb.add_local(Type::U64);
    fb.emit(lset(v, val_u64));
    let is_i32 = fb.fresh_label();
    let ok = fb.fresh_label();
    fb.emit(Op::JmpIf {
        cond: bin(BinaryOp::Ge, lget(v), c_u64(BOXED_MIN), Type::U64),
        target: is_i32,
    });
    fb.emit(lset(out_f64, raw_double_expr(lget(v))));
    fb.emit(Op::Jmp { target: ok });
    fb.emit_label(is_i32);
    fb.emit(lset(
        out_f64,
        conv(Type::I32, Type::F64, conv(Type::U64, Type::I32, lget(v))),
    ));
    fb.emit_label(ok);
}

// ============================================================================
// 1. Dense Numeric Array Scan / Reduction Loop Versioning
// ============================================================================

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
enum IdxForm {
    Local(LocalId),
    LocalSubOne(LocalId),
}

fn match_idx_form(e: &Expr, iv: LocalId) -> Option<IdxForm> {
    match &e.kind {
        ExprKind::Local(l) if *l == iv => Some(IdxForm::Local(iv)),
        ExprKind::Convert {
            op: ConvertOp::I32ToF64 | ConvertOp::U32ToF64 | ConvertOp::F64ToI32,
            arg,
        } => match_idx_form(arg, iv),
        ExprKind::Binary {
            op: BinOp::Sub,
            lhs,
            rhs,
            ..
        } if matches!(lhs.kind, ExprKind::Local(l) if l == iv)
            && matches!(
                rhs.kind,
                ExprKind::Const(ConstLit::I32(1)) | ExprKind::Const(ConstLit::F64(1.0))
            ) =>
        {
            Some(IdxForm::LocalSubOne(iv))
        }
        ExprKind::Binary {
            op: BinOp::Sub,
            lhs,
            rhs,
            ..
        } => {
            if let ExprKind::Convert {
                op: ConvertOp::I32ToF64,
                arg,
            } = &lhs.kind
                && matches!(arg.kind, ExprKind::Local(l) if l == iv)
                && matches!(rhs.kind, ExprKind::Const(ConstLit::F64(v)) if v == 1.0)
            {
                Some(IdxForm::LocalSubOne(iv))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn match_step_plus_one(update: Option<&[Stmt]>, iv: LocalId) -> bool {
    let Some([stmt]) = update else { return false };
    let StmtKind::AssignLocal { local, value } = &stmt.kind else {
        return false;
    };
    if *local != iv {
        return false;
    }
    let ExprKind::Binary {
        op: BinOp::Add,
        lhs,
        rhs,
        ..
    } = &value.kind
    else {
        return false;
    };
    matches!(lhs.kind, ExprKind::Local(l) if l == iv)
        && matches!(rhs.kind, ExprKind::Const(ConstLit::I32(1)))
}

enum ScanBound {
    ConstI32(i32),
    HoistedLen(LocalId),
}

fn match_scan_cond(
    cond: Option<&Expr>,
    ctx: &FnCtx<'_>,
    strings: &[String],
) -> Option<(LocalId, ScanBound)> {
    let c = cond?;
    let ExprKind::Binary {
        op: BinOp::Lt | BinOp::JsLt,
        lhs,
        rhs,
        ..
    } = &c.kind
    else {
        return None;
    };
    let iv = match &lhs.kind {
        ExprKind::Local(l) if ctx.func.locals[l.0 as usize].ty == ValType::I32 => *l,
        ExprKind::Convert {
            op: ConvertOp::BoxI32 | ConvertOp::I32ToF64,
            arg,
        } => match arg.kind {
            ExprKind::Local(l) if ctx.func.locals[l.0 as usize].ty == ValType::I32 => l,
            _ => return None,
        },
        _ => return None,
    };
    let bound = match &rhs.kind {
        ExprKind::Const(ConstLit::I32(n)) if *n >= 0 => ScanBound::ConstI32(*n),
        ExprKind::LenGet { container } => match container.kind {
            ExprKind::Local(arr) if ctx.fast_arrays.contains_key(&arr) => {
                ScanBound::HoistedLen(arr)
            }
            _ => return None,
        },
        ExprKind::PropGet {
            object,
            key: PropKey::Named(sid),
            ..
        } if strings.get(sid.0 as usize).map(String::as_str) == Some("length") => {
            match object.kind {
                ExprKind::Local(arr) if ctx.fast_arrays.contains_key(&arr) => {
                    ScanBound::HoistedLen(arr)
                }
                _ => return None,
            }
        }
        _ => return None,
    };
    Some((iv, bound))
}

fn scan_expr_ok(
    e: &Expr,
    ctx: &FnCtx<'_>,
    iv: LocalId,
    used_arrs: &mut HashSet<LocalId>,
    jsval_accs: &mut HashSet<LocalId>,
) -> bool {
    match &e.kind {
        ExprKind::Const(ConstLit::I32(_) | ConstLit::U32(_) | ConstLit::F64(_)) => true,
        ExprKind::Local(l) => match ctx.func.locals[l.0 as usize].ty {
            ValType::I32 | ValType::U32 | ValType::F64 => true,
            ValType::JsVal => {
                if ctx.fast_arrays.contains_key(l) {
                    return false;
                }
                jsval_accs.insert(*l);
                true
            }
            _ => false,
        },
        ExprKind::Convert {
            op:
                ConvertOp::I32ToF64
                | ConvertOp::U32ToF64
                | ConvertOp::BoxF64
                | ConvertOp::BoxI32
                | ConvertOp::UnboxF64,
            arg,
        } => scan_expr_ok(arg, ctx, iv, used_arrs, jsval_accs),
        ExprKind::ElemGet {
            container,
            index,
            typed: None,
            ..
        } => {
            if let ExprKind::Local(arr) = container.kind
                && ctx
                    .fast_arrays
                    .get(&arr)
                    .is_some_and(|fa| fa.typed.is_none())
                && match_idx_form(index, iv).is_some()
            {
                used_arrs.insert(arr);
                true
            } else {
                false
            }
        }
        ExprKind::Binary { op, lhs, rhs, .. } => {
            matches!(
                op,
                BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::JsAdd
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge
                    | BinOp::JsLt
                    | BinOp::JsLe
                    | BinOp::JsGt
                    | BinOp::JsGe
            ) && scan_expr_ok(lhs, ctx, iv, used_arrs, jsval_accs)
                && scan_expr_ok(rhs, ctx, iv, used_arrs, jsval_accs)
        }
        _ => false,
    }
}

fn scan_stmts_ok(
    stmts: &[Stmt],
    ctx: &FnCtx<'_>,
    iv: LocalId,
    used_arrs: &mut HashSet<LocalId>,
    jsval_accs: &mut HashSet<LocalId>,
    written_locals: &mut HashSet<LocalId>,
) -> bool {
    stmts.iter().all(|s| match &s.kind {
        StmtKind::AssignLocal { local, value } => {
            if *local == iv || ctx.fast_arrays.contains_key(local) {
                return false;
            }
            let ty = ctx.func.locals[local.0 as usize].ty;
            if !matches!(ty, ValType::I32 | ValType::F64 | ValType::JsVal) {
                return false;
            }
            if ty == ValType::JsVal {
                jsval_accs.insert(*local);
            }
            written_locals.insert(*local);
            scan_expr_ok(value, ctx, iv, used_arrs, jsval_accs)
        }
        StmtKind::Block { label: None, body } => {
            scan_stmts_ok(body, ctx, iv, used_arrs, jsval_accs, written_locals)
        }
        StmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            matches!(
                cond.kind,
                ExprKind::Binary {
                    op: BinOp::Lt
                        | BinOp::Le
                        | BinOp::Gt
                        | BinOp::Ge
                        | BinOp::JsLt
                        | BinOp::JsLe
                        | BinOp::JsGt
                        | BinOp::JsGe,
                    ..
                }
            ) && scan_expr_ok(cond, ctx, iv, used_arrs, jsval_accs)
                && scan_stmts_ok(then_body, ctx, iv, used_arrs, jsval_accs, written_locals)
                && else_body.as_deref().is_none_or(|eb| {
                    scan_stmts_ok(eb, ctx, iv, used_arrs, jsval_accs, written_locals)
                })
        }
        _ => false,
    })
}

fn is_cmp_binop(op: BinOp) -> Option<BinaryOp> {
    match op {
        BinOp::Lt | BinOp::JsLt => Some(BinaryOp::Lt),
        BinOp::Le | BinOp::JsLe => Some(BinaryOp::Le),
        BinOp::Gt | BinOp::JsGt => Some(BinaryOp::Gt),
        BinOp::Ge | BinOp::JsGe => Some(BinaryOp::Ge),
        _ => None,
    }
}

fn emit_scan_f64_expr(
    fb: &mut FnBuilder,
    ctx: &FnCtx<'_>,
    e: &Expr,
    iv: LocalId,
    jsval_f64: &HashMap<LocalId, u32>,
    f64_accs: &HashMap<LocalId, u32>,
    elem_cache: &HashMap<(LocalId, IdxForm), u32>,
) -> u32 {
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
        ExprKind::Local(lid) => {
            if let Some(&fl) = jsval_f64.get(lid) {
                return fl;
            }
            if let Some(&fl) = f64_accs.get(lid) {
                return fl;
            }
            let l = fb.add_local(Type::F64);
            match ctx.func.locals[lid.0 as usize].ty {
                ValType::F64 => fb.emit(lset(l, ctx.read_local(fb, *lid))),
                ValType::I32 => fb.emit(lset(
                    l,
                    conv(Type::I32, Type::F64, ctx.read_local(fb, *lid)),
                )),
                ValType::U32 => fb.emit(lset(
                    l,
                    conv(Type::U32, Type::F64, ctx.read_local(fb, *lid)),
                )),
                _ => unreachable!(),
            }
            l
        }
        ExprKind::Convert { arg, .. } => {
            emit_scan_f64_expr(fb, ctx, arg, iv, jsval_f64, f64_accs, elem_cache)
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            let ExprKind::Local(arr) = container.kind else {
                unreachable!()
            };
            let form = match_idx_form(index, iv).unwrap();
            elem_cache[&(arr, form)]
        }
        ExprKind::Binary { op, lhs, rhs, .. } => {
            let l = emit_scan_f64_expr(fb, ctx, lhs, iv, jsval_f64, f64_accs, elem_cache);
            let r = emit_scan_f64_expr(fb, ctx, rhs, iv, jsval_f64, f64_accs, elem_cache);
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

fn emit_scan_stmts(
    fb: &mut FnBuilder,
    ctx: &FnCtx<'_>,
    stmts: &[Stmt],
    iv: LocalId,
    jsval_f64: &HashMap<LocalId, u32>,
    f64_accs: &HashMap<LocalId, u32>,
    elem_cache: &HashMap<(LocalId, IdxForm), u32>,
) {
    for s in stmts {
        match &s.kind {
            StmtKind::AssignLocal { local, value } => {
                if let Some(&fl) = jsval_f64.get(local) {
                    let v = emit_scan_f64_expr(fb, ctx, value, iv, jsval_f64, f64_accs, elem_cache);
                    fb.emit(lset(fl, lget(v)));
                } else if let Some(&fl) = f64_accs.get(local) {
                    let v = emit_scan_f64_expr(fb, ctx, value, iv, jsval_f64, f64_accs, elem_cache);
                    fb.emit(lset(fl, lget(v)));
                } else {
                    // I32 counter (e.g. drops++)
                    let ty = ctx.func.locals[local.0 as usize].ty;
                    if ty == ValType::I32
                        && let ExprKind::Binary {
                            op: BinOp::Add,
                            lhs,
                            rhs,
                            ..
                        } = &value.kind
                        && matches!(lhs.kind, ExprKind::Local(l) if l == *local)
                        && matches!(rhs.kind, ExprKind::Const(ConstLit::I32(1)))
                    {
                        let cur = ctx.read_local(fb, *local);
                        ctx.write_local(fb, *local, bin(BinaryOp::Add, cur, c_i32(1), Type::I32));
                    } else {
                        let v =
                            emit_scan_f64_expr(fb, ctx, value, iv, jsval_f64, f64_accs, elem_cache);
                        ctx.write_local(fb, *local, conv(Type::F64, Type::I32, lget(v)));
                    }
                }
            }
            StmtKind::Block { body, .. } => {
                emit_scan_stmts(fb, ctx, body, iv, jsval_f64, f64_accs, elem_cache);
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let ExprKind::Binary { op, lhs, rhs, .. } = &cond.kind else {
                    unreachable!()
                };
                let nop = is_cmp_binop(*op).unwrap();
                let l = emit_scan_f64_expr(fb, ctx, lhs, iv, jsval_f64, f64_accs, elem_cache);
                let r = emit_scan_f64_expr(fb, ctx, rhs, iv, jsval_f64, f64_accs, elem_cache);
                let else_lbl = fb.fresh_label();
                let end_lbl = fb.fresh_label();
                fb.emit(Op::JmpIf {
                    cond: bin(
                        BinaryOp::Eq,
                        bin(nop, lget(l), lget(r), Type::F64),
                        c_i32(0),
                        Type::I32,
                    ),
                    target: if else_body.is_some() {
                        else_lbl
                    } else {
                        end_lbl
                    },
                });
                emit_scan_stmts(fb, ctx, then_body, iv, jsval_f64, f64_accs, elem_cache);
                if let Some(eb) = else_body {
                    fb.emit(Op::Jmp { target: end_lbl });
                    fb.emit_label(else_lbl);
                    emit_scan_stmts(fb, ctx, eb, iv, jsval_f64, f64_accs, elem_cache);
                }
                fb.emit_label(end_lbl);
            }
            _ => unreachable!(),
        }
    }
}

fn preload_scan_elems(
    stmts: &[Stmt],
    fb: &mut FnBuilder,
    ctx: &FnCtx<'_>,
    iv: LocalId,
    cache: &mut HashMap<(LocalId, IdxForm), u32>,
    restart: NLabelId,
) {
    fn walk_expr(
        e: &Expr,
        fb: &mut FnBuilder,
        ctx: &FnCtx<'_>,
        iv: LocalId,
        cache: &mut HashMap<(LocalId, IdxForm), u32>,
        restart: NLabelId,
    ) {
        match &e.kind {
            ExprKind::ElemGet {
                container, index, ..
            } => {
                if let ExprKind::Local(arr) = container.kind
                    && let Some(form) = match_idx_form(index, iv)
                    && !cache.contains_key(&(arr, form))
                {
                    let fa = &ctx.fast_arrays[&arr];
                    let idx_l = fb.add_local(Type::U32);
                    match form {
                        IdxForm::Local(l) => {
                            fb.emit(lset(
                                idx_l,
                                conv(Type::I32, Type::U32, ctx.read_local(fb, l)),
                            ));
                        }
                        IdxForm::LocalSubOne(l) => {
                            let sub = fb.add_local(Type::I32);
                            fb.emit(lset(
                                sub,
                                bin(BinaryOp::Sub, ctx.read_local(fb, l), c_i32(1), Type::I32),
                            ));
                            fb.emit(Op::JmpIf {
                                cond: bin(BinaryOp::Lt, lget(sub), c_i32(0), Type::I32),
                                target: restart,
                            });
                            fb.emit(lset(idx_l, conv(Type::I32, Type::U32, lget(sub))));
                        }
                    }
                    fb.emit(Op::JmpIf {
                        cond: bin(BinaryOp::Ge, lget(idx_l), lget(fa.len_local), Type::U32),
                        target: restart,
                    });
                    let raw = load_u64(ptr_elem_u32(lget(fa.ptr_local), lget(idx_l), 8), 0);
                    let out = fb.add_local(Type::F64);
                    emit_unbox_num_or_fail(fb, raw, out, restart);
                    cache.insert((arr, form), out);
                }
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                walk_expr(lhs, fb, ctx, iv, cache, restart);
                walk_expr(rhs, fb, ctx, iv, cache, restart);
            }
            ExprKind::Convert { arg, .. } => walk_expr(arg, fb, ctx, iv, cache, restart),
            _ => {}
        }
    }
    for s in stmts {
        match &s.kind {
            StmtKind::AssignLocal { value, .. } => walk_expr(value, fb, ctx, iv, cache, restart),
            StmtKind::Block { body, .. } => preload_scan_elems(body, fb, ctx, iv, cache, restart),
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                walk_expr(cond, fb, ctx, iv, cache, restart);
                preload_scan_elems(then_body, fb, ctx, iv, cache, restart);
                if let Some(eb) = else_body {
                    preload_scan_elems(eb, fb, ctx, iv, cache, restart);
                }
            }
            _ => {}
        }
    }
}

impl<'a> NjvmEmitter<'a> {
    pub(super) fn try_emit_versioned_numeric_array_loop(
        &self,
        fb: &mut FnBuilder,
        ctx: &FnCtx<'a>,
        cond: Option<&Expr>,
        body: &[Stmt],
        update: Option<&[Stmt]>,
        end_lbl: NLabelId,
    ) -> bool {
        let Some((iv, bound)) = match_scan_cond(cond, ctx, &self.aot_module.strings) else {
            return false;
        };
        if !match_step_plus_one(update, iv) {
            return false;
        }
        let mut used_arrs = HashSet::new();
        let mut jsval_accs = HashSet::new();
        let mut written_locals = HashSet::new();
        if !scan_stmts_ok(
            body,
            ctx,
            iv,
            &mut used_arrs,
            &mut jsval_accs,
            &mut written_locals,
        ) {
            return false;
        }
        if used_arrs.is_empty() || jsval_accs.is_empty() {
            return false;
        }
        let slow_entry = fb.fresh_label();
        let restart_lbl = fb.fresh_label();
        let fast_head = fb.fresh_label();
        let fast_done = fb.fresh_label();

        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Lt, ctx.read_local(fb, iv), c_i32(0), Type::I32),
            target: slow_entry,
        });
        let mut sorted_arrs: Vec<LocalId> = used_arrs.into_iter().collect();
        sorted_arrs.sort_by_key(|l| l.0);
        for arr in &sorted_arrs {
            let fa = &ctx.fast_arrays[arr];
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Eq,
                    conv(Type::Ptr, Type::U64, lget(fa.ptr_local)),
                    c_u64(0),
                    Type::U64,
                ),
                target: slow_entry,
            });
        }
        let bound_l = fb.add_local(Type::I32);
        match bound {
            ScanBound::ConstI32(n) => fb.emit(lset(bound_l, c_i32(n))),
            ScanBound::HoistedLen(arr) => {
                let fa = &ctx.fast_arrays[&arr];
                fb.emit(Op::JmpIf {
                    cond: bin(
                        BinaryOp::Eq,
                        conv(Type::Ptr, Type::U64, lget(fa.ptr_local)),
                        c_u64(0),
                        Type::U64,
                    ),
                    target: slow_entry,
                });
                fb.emit(Op::JmpIf {
                    cond: bin(
                        BinaryOp::Gt,
                        lget(fa.len_local),
                        c_u32(i32::MAX as u32),
                        Type::U32,
                    ),
                    target: slow_entry,
                });
                fb.emit(lset(
                    bound_l,
                    conv(Type::U32, Type::I32, lget(fa.len_local)),
                ));
            }
        }

        let mut sorted_jsvals: Vec<LocalId> = jsval_accs.into_iter().collect();
        sorted_jsvals.sort_by_key(|l| l.0);
        let mut jsval_f64 = HashMap::new();
        for &lid in &sorted_jsvals {
            let fl = fb.add_local(Type::F64);
            emit_unbox_num_or_fail(fb, ctx.read_local(fb, lid), fl, slow_entry);
            jsval_f64.insert(lid, fl);
        }
        let mut f64_accs = HashMap::new();
        for &lid in &written_locals {
            if ctx.func.locals[lid.0 as usize].ty == ValType::F64 {
                let fl = fb.add_local(Type::F64);
                fb.emit(lset(fl, ctx.read_local(fb, lid)));
                f64_accs.insert(lid, fl);
            }
        }

        fb.emit_label(fast_head);
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ge,
                ctx.read_local(fb, iv),
                lget(bound_l),
                Type::I32,
            ),
            target: fast_done,
        });
        let mut elem_cache: HashMap<(LocalId, IdxForm), u32> = HashMap::new();
        preload_scan_elems(body, fb, ctx, iv, &mut elem_cache, restart_lbl);
        emit_scan_stmts(fb, ctx, body, iv, &jsval_f64, &f64_accs, &elem_cache);
        ctx.write_local(
            fb,
            iv,
            bin(BinaryOp::Add, ctx.read_local(fb, iv), c_i32(1), Type::I32),
        );
        fb.emit(Op::Jmp { target: fast_head });

        fb.emit_label(fast_done);
        for &lid in &sorted_jsvals {
            if written_locals.contains(&lid) {
                let boxed = fb.add_local(Type::U64);
                fb.emit_box_f64_into(lget(jsval_f64[&lid]), boxed);
                ctx.write_local(fb, lid, lget(boxed));
            }
        }
        for (&lid, &fl) in &f64_accs {
            ctx.write_local(fb, lid, lget(fl));
        }
        fb.emit(Op::Jmp { target: end_lbl });

        fb.emit_label(restart_lbl);
        for &lid in &sorted_jsvals {
            if written_locals.contains(&lid) {
                let boxed = fb.add_local(Type::U64);
                fb.emit_box_f64_into(lget(jsval_f64[&lid]), boxed);
                ctx.write_local(fb, lid, lget(boxed));
            }
        }
        for (&lid, &fl) in &f64_accs {
            ctx.write_local(fb, lid, lget(fl));
        }

        fb.emit_label(slow_entry);
        true
    }
}

// ============================================================================
// 2. Hoisted-Closure-Array Numeric Loop Versioning (Inline Closure Arithmetic)
// ============================================================================

const MAX_CLOSURE_TABLE_LEN: u32 = 256;

enum InlineClosureKind {
    PureExpr(Expr),
    MutateAndReturn { slot: u32, rhs: Expr },
}

fn check_inline_closure_expr(e: &Expr, params: &[LocalId], uv_slots: &mut HashSet<u32>) -> bool {
    match &e.kind {
        ExprKind::Const(ConstLit::I32(_) | ConstLit::U32(_) | ConstLit::F64(_)) => true,
        ExprKind::Local(l) => params.contains(l),
        ExprKind::UpvalueGet { slot } => {
            uv_slots.insert(*slot);
            true
        }
        ExprKind::Convert {
            op:
                ConvertOp::I32ToF64
                | ConvertOp::U32ToF64
                | ConvertOp::BoxF64
                | ConvertOp::BoxI32
                | ConvertOp::UnboxF64,
            arg,
        } => check_inline_closure_expr(arg, params, uv_slots),
        ExprKind::Unary {
            op: UnOp::Neg | UnOp::JsToNumber,
            arg,
            ..
        } => check_inline_closure_expr(arg, params, uv_slots),
        ExprKind::Binary { op, lhs, rhs, .. } => {
            matches!(
                op,
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::JsAdd
            ) && check_inline_closure_expr(lhs, params, uv_slots)
                && check_inline_closure_expr(rhs, params, uv_slots)
        }
        _ => false,
    }
}

fn analyze_inline_closure(
    module: &crate::module::AotModule,
    fid: FuncId,
) -> Option<(InlineClosureKind, Vec<LocalId>, Vec<u32>, bool)> {
    let f = module.functions.get(fid.0 as usize)?;
    let FunctionLowering::Compiled { body, .. } = &f.lowering else {
        return None;
    };
    let mut uv_slots = HashSet::new();
    let kind = match body.as_slice() {
        [
            Stmt {
                kind: StmtKind::Return { value: Some(e) },
                ..
            },
            ..,
        ] => {
            if !check_inline_closure_expr(e, &f.params, &mut uv_slots) {
                return None;
            }
            InlineClosureKind::PureExpr(e.clone())
        }
        [
            Stmt {
                kind: StmtKind::AssignUpvalue { slot, value },
                ..
            },
            Stmt {
                kind: StmtKind::Return { value: Some(ret_e) },
                ..
            },
            ..,
        ] if matches!(ret_e.kind, ExprKind::UpvalueGet { slot: rs } if rs == *slot) => {
            uv_slots.insert(*slot);
            if !check_inline_closure_expr(value, &f.params, &mut uv_slots) {
                return None;
            }
            InlineClosureKind::MutateAndReturn {
                slot: *slot,
                rhs: value.clone(),
            }
        }
        _ => return None,
    };
    let mut slots: Vec<u32> = uv_slots.into_iter().collect();
    slots.sort_unstable();
    // Single-slot read-only upvalue closures can pre-unbox their f64 capture into a flat table.
    let single_readonly = matches!(kind, InlineClosureKind::PureExpr(_))
        && slots.len() == 1
        && f.upvalues
            .iter()
            .any(|u| u.slot == slots[0] && u.is_readonly);
    Some((kind, f.params.clone(), slots, single_readonly))
}

struct ClosureCallInfo {
    arr_local: LocalId,
    target_fid: FuncId,
    max_uv_slot: u32,
    uv_slots: Vec<u32>,
    single_readonly: bool,
}

fn closure_loop_expr_ok(
    e: &Expr,
    ctx: &FnCtx<'_>,
    module: &crate::module::AotModule,
    jsval_accs: &mut HashSet<LocalId>,
    cl_calls: &mut HashMap<LocalId, ClosureCallInfo>,
) -> bool {
    match &e.kind {
        ExprKind::Const(ConstLit::I32(_) | ConstLit::U32(_) | ConstLit::F64(_)) => true,
        ExprKind::Local(l) => match ctx.func.locals[l.0 as usize].ty {
            ValType::I32 | ValType::U32 | ValType::F64 => true,
            ValType::JsVal => {
                if ctx.fast_arrays.contains_key(l) {
                    return false;
                }
                jsval_accs.insert(*l);
                true
            }
            _ => false,
        },
        ExprKind::Convert {
            op:
                ConvertOp::I32ToF64
                | ConvertOp::U32ToF64
                | ConvertOp::BoxF64
                | ConvertOp::BoxI32
                | ConvertOp::UnboxF64,
            arg,
        } => closure_loop_expr_ok(arg, ctx, module, jsval_accs, cl_calls),
        ExprKind::Binary { op, lhs, rhs, .. } => {
            matches!(
                op,
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::JsAdd | BinOp::BitAnd
            ) && closure_loop_expr_ok(lhs, ctx, module, jsval_accs, cl_calls)
                && closure_loop_expr_ok(rhs, ctx, module, jsval_accs, cl_calls)
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            is_new: false,
            known_callee: Some(fid),
            ..
        } => {
            if let Some(t) = this_arg
                && !matches!(t.kind, ExprKind::Local(_) | ExprKind::Const(_))
            {
                return false;
            }
            let ExprKind::ElemGet {
                container,
                index,
                typed: None,
                ..
            } = &callee.kind
            else {
                return false;
            };
            let ExprKind::Local(arr) = container.kind else {
                return false;
            };
            if !ctx
                .fast_arrays
                .get(&arr)
                .is_some_and(|fa| fa.typed.is_none())
            {
                return false;
            }
            if !matches!(index.ty, ValType::I32 | ValType::U32) {
                return false;
            }
            let Some((_, _, uv_slots, single_readonly)) = analyze_inline_closure(module, *fid)
            else {
                return false;
            };
            if uv_slots.is_empty() {
                return false;
            }
            let max_uv_slot = *uv_slots.last().unwrap();
            if let Some(prev) = cl_calls.get(&arr) {
                if prev.target_fid != *fid {
                    return false;
                }
            } else {
                cl_calls.insert(
                    arr,
                    ClosureCallInfo {
                        arr_local: arr,
                        target_fid: *fid,
                        max_uv_slot,
                        uv_slots,
                        single_readonly,
                    },
                );
            }
            closure_loop_expr_ok(index, ctx, module, jsval_accs, cl_calls)
                && args
                    .iter()
                    .all(|a| closure_loop_expr_ok(a, ctx, module, jsval_accs, cl_calls))
        }
        _ => false,
    }
}

enum UvAccess {
    /// Pre-unboxed single read-only f64 value directly in an XMM local.
    RoF64(u32),
    /// Direct pointer to the mutable slot (`&vals_ptr[sstart + slot]`) when all accesses use the same slot.
    DirectSlotPtr { slot: u32, ptr_local: u32 },
    /// General `vals_ptr` + `sstart` offset.
    General { vals_ptr: u32, sstart: u32 },
}

fn emit_closure_inline_expr(
    fb: &mut FnBuilder,
    e: &Expr,
    param_map: &HashMap<LocalId, u32>,
    uv: &UvAccess,
) -> u32 {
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
        ExprKind::Local(lid) => param_map[lid],
        ExprKind::UpvalueGet { slot } => match *uv {
            UvAccess::RoF64(fl) => fl,
            UvAccess::DirectSlotPtr { slot: s, ptr_local } if s == *slot => {
                let raw = load_u64(lget(ptr_local), 0);
                let out = fb.add_local(Type::F64);
                emit_unbox_proven_num(fb, raw, out);
                out
            }
            UvAccess::General { vals_ptr, sstart } => {
                let idx = if *slot == 0 {
                    lget(sstart)
                } else {
                    bin(BinaryOp::Add, lget(sstart), c_u32(*slot), Type::U32)
                };
                let raw = load_u64(ptr_elem_u32(lget(vals_ptr), idx, 8), 0);
                let out = fb.add_local(Type::F64);
                emit_unbox_proven_num(fb, raw, out);
                out
            }
            UvAccess::DirectSlotPtr { .. } => unreachable!(),
        },
        ExprKind::Convert { arg, .. } => emit_closure_inline_expr(fb, arg, param_map, uv),
        ExprKind::Unary { op, arg, .. } => {
            let a = emit_closure_inline_expr(fb, arg, param_map, uv);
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
            let l = emit_closure_inline_expr(fb, lhs, param_map, uv);
            let r = emit_closure_inline_expr(fb, rhs, param_map, uv);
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

fn emit_closure_loop_i32(
    fb: &mut FnBuilder,
    ctx: &FnCtx<'_>,
    e: &Expr,
    i32_reg_map: &HashMap<LocalId, u32>,
) -> u32 {
    match &e.kind {
        ExprKind::Const(ConstLit::I32(v)) => {
            let l = fb.add_local(Type::I32);
            fb.emit(lset(l, c_i32(*v)));
            l
        }
        ExprKind::Local(lid) => {
            if let Some(&rl) = i32_reg_map.get(lid) {
                return rl;
            }
            let l = fb.add_local(Type::I32);
            fb.emit(lset(l, ctx.read_local(fb, *lid)));
            l
        }
        ExprKind::Binary {
            op: BinOp::BitAnd,
            lhs,
            rhs,
            ..
        } => {
            let a = emit_closure_loop_i32(fb, ctx, lhs, i32_reg_map);
            let b = emit_closure_loop_i32(fb, ctx, rhs, i32_reg_map);
            let l = fb.add_local(Type::I32);
            fb.emit(lset(l, bin(BinaryOp::And, lget(a), lget(b), Type::I32)));
            l
        }
        _ => unreachable!(),
    }
}

enum ClosureTableKind {
    /// Pointer to `f64[256]` stack table holding pre-unboxed read-only captures.
    RoF64Ptr(u32),
    /// Pointer to `u32[256]` stack table holding `env_slots_start`.
    SstartPtr(u32),
}

#[allow(clippy::too_many_arguments)]
fn emit_closure_loop_f64(
    fb: &mut FnBuilder,
    ctx: &FnCtx<'_>,
    module: &crate::module::AotModule,
    e: &Expr,
    jsval_f64: &HashMap<LocalId, u32>,
    i32_reg_map: &HashMap<LocalId, u32>,
    i32_f64_cache: &mut HashMap<LocalId, u32>,
    tables: &HashMap<LocalId, ClosureTableKind>,
    vals_ptr: u32,
) -> u32 {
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
        ExprKind::Local(lid) => {
            if let Some(&fl) = jsval_f64.get(lid) {
                return fl;
            }
            if let Some(&fl) = i32_f64_cache.get(lid) {
                return fl;
            }
            if let Some(&rl) = i32_reg_map.get(lid) {
                let l = fb.add_local(Type::F64);
                fb.emit(lset(l, conv(Type::I32, Type::F64, lget(rl))));
                i32_f64_cache.insert(*lid, l);
                return l;
            }
            let l = fb.add_local(Type::F64);
            match ctx.func.locals[lid.0 as usize].ty {
                ValType::F64 => fb.emit(lset(l, ctx.read_local(fb, *lid))),
                ValType::I32 => fb.emit(lset(
                    l,
                    conv(Type::I32, Type::F64, ctx.read_local(fb, *lid)),
                )),
                ValType::U32 => fb.emit(lset(
                    l,
                    conv(Type::U32, Type::F64, ctx.read_local(fb, *lid)),
                )),
                _ => unreachable!(),
            }
            l
        }
        ExprKind::Convert { arg, .. } => emit_closure_loop_f64(
            fb,
            ctx,
            module,
            arg,
            jsval_f64,
            i32_reg_map,
            i32_f64_cache,
            tables,
            vals_ptr,
        ),
        ExprKind::Binary { op, lhs, rhs, .. } => {
            let l = emit_closure_loop_f64(
                fb,
                ctx,
                module,
                lhs,
                jsval_f64,
                i32_reg_map,
                i32_f64_cache,
                tables,
                vals_ptr,
            );
            let r = emit_closure_loop_f64(
                fb,
                ctx,
                module,
                rhs,
                jsval_f64,
                i32_reg_map,
                i32_f64_cache,
                tables,
                vals_ptr,
            );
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
        ExprKind::CallDynamic {
            callee,
            args,
            known_callee: Some(fid),
            ..
        } => {
            let ExprKind::ElemGet {
                container, index, ..
            } = &callee.kind
            else {
                unreachable!()
            };
            let ExprKind::Local(arr) = container.kind else {
                unreachable!()
            };
            let idx_i32 = emit_closure_loop_i32(fb, ctx, index, i32_reg_map);
            let idx_u32 = fb.add_local(Type::U32);
            fb.emit(lset(idx_u32, conv(Type::I32, Type::U32, lget(idx_i32))));

            let (kind, params, uv_slots, _) = analyze_inline_closure(module, *fid).unwrap();
            let mut param_map = HashMap::new();
            for (i, &pid) in params.iter().enumerate() {
                let arg_f = if let Some(a) = args.get(i) {
                    emit_closure_loop_f64(
                        fb,
                        ctx,
                        module,
                        a,
                        jsval_f64,
                        i32_reg_map,
                        i32_f64_cache,
                        tables,
                        vals_ptr,
                    )
                } else {
                    let nan_l = fb.add_local(Type::F64);
                    fb.emit(lset(nan_l, c_f64(f64::NAN)));
                    nan_l
                };
                param_map.insert(pid, arg_f);
            }
            match (&tables[&arr], kind) {
                (ClosureTableKind::RoF64Ptr(tbl_ptr), InlineClosureKind::PureExpr(ret_e)) => {
                    let uv_f64 = fb.add_local(Type::F64);
                    fb.emit(lset(
                        uv_f64,
                        load(
                            MemType::F64,
                            ptr_elem_u32(lget(*tbl_ptr), lget(idx_u32), 8),
                            0,
                            8,
                        ),
                    ));
                    emit_closure_inline_expr(fb, &ret_e, &param_map, &UvAccess::RoF64(uv_f64))
                }
                (ClosureTableKind::SstartPtr(tbl_ptr), InlineClosureKind::PureExpr(ret_e)) => {
                    let sstart = fb.add_local(Type::U32);
                    fb.emit(lset(
                        sstart,
                        load_u32(ptr_elem_u32(lget(*tbl_ptr), lget(idx_u32), 4), 0),
                    ));
                    emit_closure_inline_expr(
                        fb,
                        &ret_e,
                        &param_map,
                        &UvAccess::General { vals_ptr, sstart },
                    )
                }
                (
                    ClosureTableKind::SstartPtr(tbl_ptr),
                    InlineClosureKind::MutateAndReturn { slot, rhs },
                ) => {
                    let sstart = fb.add_local(Type::U32);
                    fb.emit(lset(
                        sstart,
                        load_u32(ptr_elem_u32(lget(*tbl_ptr), lget(idx_u32), 4), 0),
                    ));
                    let slot_idx = if slot == 0 {
                        lget(sstart)
                    } else {
                        bin(BinaryOp::Add, lget(sstart), c_u32(slot), Type::U32)
                    };
                    let slot_ptr = fb.add_local(Type::Ptr);
                    fb.emit(lset(slot_ptr, ptr_elem_u32(lget(vals_ptr), slot_idx, 8)));
                    let uv = if uv_slots.len() == 1 && uv_slots[0] == slot {
                        UvAccess::DirectSlotPtr {
                            slot,
                            ptr_local: slot_ptr,
                        }
                    } else {
                        UvAccess::General { vals_ptr, sstart }
                    };
                    let v = emit_closure_inline_expr(fb, &rhs, &param_map, &uv);
                    let boxed = fb.add_local(Type::U64);
                    fb.emit_box_f64_into(lget(v), boxed);
                    fb.emit(store(MemType::I64, lget(slot_ptr), lget(boxed), 0, 8));
                    v
                }
                _ => unreachable!(),
            }
        }
        _ => unreachable!(),
    }
}

fn collect_closure_idx_guards<'b>(e: &'b Expr, out: &mut Vec<(LocalId, &'b Expr)>) {
    match &e.kind {
        ExprKind::CallDynamic { callee, args, .. } => {
            if let ExprKind::ElemGet {
                container, index, ..
            } = &callee.kind
                && let ExprKind::Local(arr) = container.kind
            {
                out.push((arr, index));
            }
            for a in args {
                collect_closure_idx_guards(a, out);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_closure_idx_guards(lhs, out);
            collect_closure_idx_guards(rhs, out);
        }
        ExprKind::Convert { arg, .. } => collect_closure_idx_guards(arg, out),
        _ => {}
    }
}

impl<'a> NjvmEmitter<'a> {
    pub(super) fn try_emit_versioned_closure_loop(
        &self,
        fb: &mut FnBuilder,
        ctx: &FnCtx<'a>,
        cond: Option<&Expr>,
        body: &[Stmt],
        update: Option<&[Stmt]>,
        end_lbl: NLabelId,
    ) -> bool {
        let Some((iv, ScanBound::ConstI32(bound_n))) =
            match_scan_cond(cond, ctx, &self.aot_module.strings)
        else {
            return false;
        };
        if !match_step_plus_one(update, iv) {
            return false;
        }
        let mut flat_body: Vec<&Stmt> = Vec::new();
        fn flatten_stmts<'s>(stmts: &'s [Stmt], out: &mut Vec<&'s Stmt>) -> bool {
            for s in stmts {
                match &s.kind {
                    StmtKind::Block { label: None, body } => {
                        if !flatten_stmts(body, out) {
                            return false;
                        }
                    }
                    StmtKind::AssignLocal { .. } => out.push(s),
                    _ => return false,
                }
            }
            true
        }
        if !flatten_stmts(body, &mut flat_body) || flat_body.is_empty() {
            return false;
        }
        let mut jsval_accs = HashSet::new();
        let mut cl_calls = HashMap::new();
        let mut i32_temps: HashMap<LocalId, Option<u32>> = HashMap::new();
        let mut written_jsvals = HashSet::new();
        for &s in &flat_body {
            let StmtKind::AssignLocal { local, value } = &s.kind else {
                return false;
            };
            if *local == iv || ctx.fast_arrays.contains_key(local) {
                return false;
            }
            let ty = ctx.func.locals[local.0 as usize].ty;
            match ty {
                ValType::I32 => {
                    let ExprKind::Binary {
                        op: BinOp::BitAnd,
                        rhs,
                        ..
                    } = &value.kind
                    else {
                        return false;
                    };
                    let mask_bound = match rhs.kind {
                        ExprKind::Const(ConstLit::I32(m)) if m >= 0 => Some(m as u32),
                        _ => None,
                    };
                    i32_temps.insert(*local, mask_bound);
                    if !closure_loop_expr_ok(
                        value,
                        ctx,
                        self.aot_module,
                        &mut jsval_accs,
                        &mut cl_calls,
                    ) {
                        return false;
                    }
                }
                ValType::JsVal => {
                    jsval_accs.insert(*local);
                    written_jsvals.insert(*local);
                    if !closure_loop_expr_ok(
                        value,
                        ctx,
                        self.aot_module,
                        &mut jsval_accs,
                        &mut cl_calls,
                    ) {
                        return false;
                    }
                }
                ValType::F64 => {
                    if !closure_loop_expr_ok(
                        value,
                        ctx,
                        self.aot_module,
                        &mut jsval_accs,
                        &mut cl_calls,
                    ) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        if cl_calls.is_empty() {
            return false;
        }

        let slow_entry = fb.fresh_label();
        let restart_lbl = fb.fresh_label();
        let fast_head = fb.fresh_label();
        let fast_done = fb.fresh_label();

        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Lt, ctx.read_local(fb, iv), c_i32(0), Type::I32),
            target: slow_entry,
        });
        let hv = fb.add_local(Type::Ptr);
        fb.emit(lset(hv, load_heap_view(lget(ctx.cx_local))));
        let closures_ptr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            closures_ptr,
            load(MemType::Ptr, lget(hv), HV_CLOSURES, 8),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                conv(Type::Ptr, Type::U64, lget(closures_ptr)),
                c_u64(0),
                Type::U64,
            ),
            target: slow_entry,
        });
        let vals_ptr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            vals_ptr,
            load(MemType::Ptr, lget(hv), HV_VALUES_PTR, 8),
        ));

        let mut sorted_jsvals: Vec<LocalId> = jsval_accs.into_iter().collect();
        sorted_jsvals.sort_by_key(|l| l.0);
        let mut jsval_f64 = HashMap::new();
        for &lid in &sorted_jsvals {
            let fl = fb.add_local(Type::F64);
            emit_unbox_num_or_fail(fb, ctx.read_local(fb, lid), fl, slow_entry);
            jsval_f64.insert(lid, fl);
        }

        // Check whether every masked index `i = r & mask` can be proven in-bounds before the loop.
        let mut pre_checked_arrs: HashSet<LocalId> = HashSet::new();
        let mut sorted_cl: Vec<ClosureCallInfo> = cl_calls.into_values().collect();
        sorted_cl.sort_by_key(|c| c.arr_local.0);
        let mut tables: HashMap<LocalId, ClosureTableKind> = HashMap::new();
        for info in &sorted_cl {
            let fa = &ctx.fast_arrays[&info.arr_local];
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Eq,
                    conv(Type::Ptr, Type::U64, lget(fa.ptr_local)),
                    c_u64(0),
                    Type::U64,
                ),
                target: slow_entry,
            });
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Gt,
                    lget(fa.len_local),
                    c_u32(MAX_CLOSURE_TABLE_LEN),
                    Type::U32,
                ),
                target: slow_entry,
            });
            let tbl_ptr = fb.add_local(Type::Ptr);
            if info.single_readonly {
                let tbl_off = fb.alloc_frame_slot(MAX_CLOSURE_TABLE_LEN * 8, 8);
                fb.emit(lset(tbl_ptr, fb.frame_ptr(tbl_off)));
                tables.insert(info.arr_local, ClosureTableKind::RoF64Ptr(tbl_ptr));
            } else {
                let tbl_off = fb.alloc_frame_slot(MAX_CLOSURE_TABLE_LEN * 4, 4);
                fb.emit(lset(tbl_ptr, fb.frame_ptr(tbl_off)));
                tables.insert(info.arr_local, ClosureTableKind::SstartPtr(tbl_ptr));
            }
            let (_, entry_idx) = self.func_indices[&info.target_fid];

            let pre_head = fb.fresh_label();
            let pre_done = fb.fresh_label();
            let j = fb.add_local(Type::U32);
            fb.emit(lset(j, c_u32(0)));
            fb.emit_label(pre_head);
            fb.emit(Op::JmpIf {
                cond: bin(BinaryOp::Ge, lget(j), lget(fa.len_local), Type::U32),
                target: pre_done,
            });
            let el = fb.add_local(Type::U64);
            fb.emit(lset(
                el,
                load_u64(ptr_elem_u32(lget(fa.ptr_local), lget(j), 8), 0),
            ));
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Eq,
                    is_tag_hi(lget(el), TAG_OBJECT_HI),
                    c_i32(0),
                    Type::I32,
                ),
                target: slow_entry,
            });
            let oid = fb.add_local(Type::U32);
            fb.emit(lset(oid, conv(Type::U64, Type::U32, lget(el))));
            let cidx = bin(BinaryOp::And, lget(oid), c_u32(2047), Type::U32);
            let hit = fb.add_local(Type::Ptr);
            fb.emit(lset(
                hit,
                ptr_elem_u32(lget(closures_ptr), cidx, u64::from(CLOSURE_SLOT_SIZE)),
            ));
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Ne,
                    load_u32(lget(hit), CLOSURE_SLOT_ID),
                    lget(oid),
                    Type::U32,
                ),
                target: slow_entry,
            });
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Ne,
                    load(MemType::Ptr, lget(hit), CLOSURE_SLOT_ENTRY, 8),
                    NExpr::FuncAddr(entry_idx),
                    Type::Ptr,
                ),
                target: slow_entry,
            });
            fb.emit(Op::JmpIf {
                cond: bin(
                    BinaryOp::Le,
                    load_u32(lget(hit), CLOSURE_SLOT_ENV_SLOTS_CAP),
                    c_u32(info.max_uv_slot),
                    Type::U32,
                ),
                target: slow_entry,
            });
            let sstart = fb.add_local(Type::U32);
            fb.emit(lset(
                sstart,
                load_u32(lget(hit), CLOSURE_SLOT_ENV_SLOTS_START),
            ));
            if info.single_readonly {
                let uv_slot = info.uv_slots[0];
                let sidx = if uv_slot == 0 {
                    lget(sstart)
                } else {
                    bin(BinaryOp::Add, lget(sstart), c_u32(uv_slot), Type::U32)
                };
                let val_f = fb.add_local(Type::F64);
                emit_unbox_num_or_fail(
                    fb,
                    load_u64(ptr_elem_u32(lget(vals_ptr), sidx, 8), 0),
                    val_f,
                    slow_entry,
                );
                fb.emit(store(
                    MemType::F64,
                    ptr_elem_u32(lget(tbl_ptr), lget(j), 8),
                    lget(val_f),
                    0,
                    8,
                ));
            } else {
                for &uv_slot in &info.uv_slots {
                    let sidx = if uv_slot == 0 {
                        lget(sstart)
                    } else {
                        bin(BinaryOp::Add, lget(sstart), c_u32(uv_slot), Type::U32)
                    };
                    let tmp_f = fb.add_local(Type::F64);
                    emit_unbox_num_or_fail(
                        fb,
                        load_u64(ptr_elem_u32(lget(vals_ptr), sidx, 8), 0),
                        tmp_f,
                        slow_entry,
                    );
                }
                fb.emit(store(
                    MemType::I32,
                    ptr_elem_u32(lget(tbl_ptr), lget(j), 4),
                    lget(sstart),
                    0,
                    4,
                ));
            }
            fb.emit(lset(j, bin(BinaryOp::Add, lget(j), c_u32(1), Type::U32)));
            fb.emit(Op::Jmp { target: pre_head });
            fb.emit_label(pre_done);
        }

        // Pre-check masked index bounds BEFORE the loop so hot iterations need zero bounds checks!
        let mut all_guards = Vec::new();
        for &s in &flat_body {
            if let StmtKind::AssignLocal { local, value } = &s.kind
                && !i32_temps.contains_key(local)
            {
                collect_closure_idx_guards(value, &mut all_guards);
            }
        }
        for &(arr, idx_e) in &all_guards {
            if let ExprKind::Local(il) = idx_e.kind
                && let Some(Some(mask)) = i32_temps.get(&il)
                && pre_checked_arrs.insert(arr)
            {
                let fa = &ctx.fast_arrays[&arr];
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Ge, c_u32(*mask), lget(fa.len_local), Type::U32),
                    target: slow_entry,
                });
            }
        }

        // Keep iv and i32 temps in dedicated loop-local registers (zero stack traffic in hot loop!)
        let iv_reg = fb.add_local(Type::I32);
        fb.emit(lset(iv_reg, ctx.read_local(fb, iv)));
        let mut i32_reg_map: HashMap<LocalId, u32> = HashMap::new();
        i32_reg_map.insert(iv, iv_reg);
        for &tl in i32_temps.keys() {
            i32_reg_map.insert(tl, fb.add_local(Type::I32));
        }

        fb.emit_label(fast_head);
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(iv_reg), c_i32(bound_n), Type::I32),
            target: fast_done,
        });
        let mut i32_f64_cache: HashMap<LocalId, u32> = HashMap::new();
        for &s in &flat_body {
            let StmtKind::AssignLocal { local, value } = &s.kind else {
                unreachable!()
            };
            if let Some(&tl) = i32_reg_map.get(local) {
                let v = emit_closure_loop_i32(fb, ctx, value, &i32_reg_map);
                fb.emit(lset(tl, lget(v)));
                continue;
            }
            let mut guards = Vec::new();
            collect_closure_idx_guards(value, &mut guards);
            let mut checked: HashSet<(LocalId, Option<LocalId>)> = HashSet::new();
            for (arr, idx_e) in guards {
                if pre_checked_arrs.contains(&arr) {
                    continue;
                }
                let key = (
                    arr,
                    match idx_e.kind {
                        ExprKind::Local(l) => Some(l),
                        _ => None,
                    },
                );
                if key.1.is_some() && !checked.insert(key) {
                    continue;
                }
                let fa = &ctx.fast_arrays[&arr];
                let idx_i = emit_closure_loop_i32(fb, ctx, idx_e, &i32_reg_map);
                fb.emit(Op::JmpIf {
                    cond: bin(
                        BinaryOp::Ge,
                        conv(Type::I32, Type::U32, lget(idx_i)),
                        lget(fa.len_local),
                        Type::U32,
                    ),
                    target: restart_lbl,
                });
            }
            let v = emit_closure_loop_f64(
                fb,
                ctx,
                self.aot_module,
                value,
                &jsval_f64,
                &i32_reg_map,
                &mut i32_f64_cache,
                &tables,
                vals_ptr,
            );
            if let Some(&fl) = jsval_f64.get(local) {
                fb.emit(lset(fl, lget(v)));
            } else {
                ctx.write_local(fb, *local, lget(v));
            }
        }
        fb.emit(lset(
            iv_reg,
            bin(BinaryOp::Add, lget(iv_reg), c_i32(1), Type::I32),
        ));
        fb.emit(Op::Jmp { target: fast_head });

        fb.emit_label(fast_done);
        ctx.write_local(fb, iv, lget(iv_reg));
        for &lid in &sorted_jsvals {
            if written_jsvals.contains(&lid) {
                let boxed = fb.add_local(Type::U64);
                fb.emit_box_f64_into(lget(jsval_f64[&lid]), boxed);
                ctx.write_local(fb, lid, lget(boxed));
            }
        }
        fb.emit(Op::Jmp { target: end_lbl });

        fb.emit_label(restart_lbl);
        ctx.write_local(fb, iv, lget(iv_reg));
        for &lid in &sorted_jsvals {
            if written_jsvals.contains(&lid) {
                let boxed = fb.add_local(Type::U64);
                fb.emit_box_f64_into(lget(jsval_f64[&lid]), boxed);
                ctx.write_local(fb, lid, lget(boxed));
            }
        }

        fb.emit_label(slow_entry);
        true
    }
}
