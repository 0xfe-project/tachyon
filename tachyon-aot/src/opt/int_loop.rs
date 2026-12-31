//! Simple counted integer loop counter demotion (`F64 -> I32`).
//!
//! Demotes `ValType::F64` loop induction variables to `ValType::I32` when:
//! - Every assignment to the local is either an exact non-negative `i32` constant
//!   (below `i32::MAX / 2`) or `local = local + 1` (with `F64` / `I32` literal `1`).
//! - The loop condition bounds `local < bound` (or `local <= bound`) where `bound`
//!   is either an exact `i32` constant `<= 1_000_000_000`, a `LenGet`, or an `I32` local.
//! - The local is not modified anywhere else (including not captured as an upvalue).
//!
//! This eliminates per-iteration `double -> int32_t -> double` round-trip checks
//! in hoisted array/typed-array indexing and loop increments.

use std::collections::HashSet;

use crate::ir::{
    BinOp, ConstLit, ConvertOp, Expr, ExprKind, LocalId, PropKey, Stmt, StmtKind, ValType,
};
use crate::module::{AotFunction, AotModule, FunctionLowering};

pub fn run(module: &mut AotModule) {
    for func in &mut module.functions {
        demote_in_function(func);
    }
}

fn demote_in_function(func: &mut AotFunction) {
    let FunctionLowering::Compiled { body, .. } = &mut func.lowering else {
        return;
    };

    let mut bounded_counters = HashSet::new();
    collect_bounded_counters(body, &func.locals, &mut bounded_counters);
    if bounded_counters.is_empty() {
        return;
    }

    let mut demoted = HashSet::new();
    loop {
        let mut added = false;
        for &lid in &bounded_counters {
            if demoted.contains(&lid) {
                continue;
            }
            let loc = &func.locals[lid.0 as usize];
            if loc.is_param || loc.ty != ValType::F64 {
                continue;
            }
            let mut ok = true;
            let mut has_assign = false;
            verify_counter_assigns(body, lid, &demoted, &mut has_assign, &mut ok);
            if has_assign && ok {
                demoted.insert(lid);
                added = true;
            }
        }
        if !added {
            break;
        }
    }

    if demoted.is_empty() {
        return;
    }

    for &lid in &demoted {
        func.locals[lid.0 as usize].ty = ValType::I32;
    }
    rewrite_stmts(body, &demoted);
}

fn is_small_nonneg_int_const(e: &Expr) -> Option<i32> {
    match &e.kind {
        ExprKind::Const(ConstLit::I32(v)) if *v >= 0 && *v <= 1_000_000_000 => Some(*v),
        ExprKind::Const(ConstLit::F64(v))
            if v.is_finite() && *v >= 0.0 && *v <= 1_000_000_000.0 && (*v as i32) as f64 == *v =>
        {
            Some(*v as i32)
        }
        _ => None,
    }
}

fn is_one_const(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Const(ConstLit::I32(1)) => true,
        ExprKind::Const(ConstLit::F64(v)) => *v == 1.0,
        _ => false,
    }
}

fn is_i32_bound(e: &Expr, locals: &[crate::module::LocalDecl]) -> bool {
    if is_small_nonneg_int_const(e).is_some() {
        return true;
    }
    match &e.kind {
        ExprKind::LenGet { .. } => true,
        ExprKind::Local(lid) => locals
            .get(lid.0 as usize)
            .is_some_and(|l| l.ty == ValType::I32),
        ExprKind::Convert {
            op: ConvertOp::I32ToF64,
            ..
        } => true,
        _ => false,
    }
}

fn collect_bounded_counters(
    stmts: &[Stmt],
    locals: &[crate::module::LocalDecl],
    out: &mut HashSet<LocalId>,
) {
    for s in stmts {
        match &s.kind {
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond
                    && let ExprKind::Binary {
                        op: BinOp::Lt | BinOp::Le,
                        lhs,
                        rhs,
                        ..
                    } = &c.kind
                    && let ExprKind::Local(lid) = lhs.kind
                    && is_i32_bound(rhs, locals)
                {
                    out.insert(lid);
                }
                collect_bounded_counters(body, locals, out);
                if let Some(u) = update {
                    collect_bounded_counters(u, locals, out);
                }
            }
            StmtKind::Block { body, .. } => collect_bounded_counters(body, locals, out),
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_bounded_counters(then_body, locals, out);
                if let Some(eb) = else_body {
                    collect_bounded_counters(eb, locals, out);
                }
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    collect_bounded_counters(&c.body, locals, out);
                }
                if let Some(d) = default_body {
                    collect_bounded_counters(d, locals, out);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                collect_bounded_counters(try_body, locals, out);
                if let Some(cb) = catch_body {
                    collect_bounded_counters(cb, locals, out);
                }
                if let Some(fb) = finally_body {
                    collect_bounded_counters(fb, locals, out);
                }
            }
            _ => {}
        }
    }
}

fn extract_known_i32_local(e: &Expr, known_i32: &HashSet<LocalId>) -> Option<LocalId> {
    match &e.kind {
        ExprKind::Local(id) if known_i32.contains(id) => Some(*id),
        ExprKind::Convert {
            op: ConvertOp::I32ToF64,
            arg,
        } => match arg.kind {
            ExprKind::Local(id) if known_i32.contains(&id) => Some(id),
            _ => None,
        },
        _ => None,
    }
}

fn is_valid_counter_rhs(lid: LocalId, e: &Expr, known_i32: &HashSet<LocalId>) -> bool {
    if is_small_nonneg_int_const(e).is_some() {
        return true;
    }
    if let ExprKind::Binary {
        op: BinOp::Add,
        lhs,
        rhs,
        ..
    } = &e.kind
        && let ExprKind::Local(id) = lhs.kind
        && (id == lid || known_i32.contains(&id))
        && is_one_const(rhs)
    {
        return true;
    }
    if let ExprKind::Binary {
        op: BinOp::Rem,
        lhs,
        rhs,
        ..
    } = &e.kind
        && extract_known_i32_local(lhs, known_i32).is_some()
        && is_small_nonneg_int_const(rhs).is_some_and(|c| c >= 1)
    {
        return true;
    }
    false
}

fn verify_counter_assigns(
    stmts: &[Stmt],
    lid: LocalId,
    known_i32: &HashSet<LocalId>,
    has_assign: &mut bool,
    ok: &mut bool,
) {
    if !*ok {
        return;
    }
    for s in stmts {
        match &s.kind {
            StmtKind::AssignLocal { local, value } if *local == lid => {
                *has_assign = true;
                if !is_valid_counter_rhs(lid, value, known_i32) {
                    *ok = false;
                    return;
                }
            }
            StmtKind::Block { body, .. } => {
                verify_counter_assigns(body, lid, known_i32, has_assign, ok)
            }
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                verify_counter_assigns(then_body, lid, known_i32, has_assign, ok);
                if let Some(eb) = else_body {
                    verify_counter_assigns(eb, lid, known_i32, has_assign, ok);
                }
            }
            StmtKind::Loop { body, update, .. } => {
                verify_counter_assigns(body, lid, known_i32, has_assign, ok);
                if let Some(u) = update {
                    verify_counter_assigns(u, lid, known_i32, has_assign, ok);
                }
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    verify_counter_assigns(&c.body, lid, known_i32, has_assign, ok);
                }
                if let Some(d) = default_body {
                    verify_counter_assigns(d, lid, known_i32, has_assign, ok);
                }
            }
            StmtKind::Try {
                try_body,
                catch_local,
                catch_body,
                finally_body,
            } => {
                if *catch_local == Some(lid) {
                    *ok = false;
                    return;
                }
                verify_counter_assigns(try_body, lid, known_i32, has_assign, ok);
                if let Some(cb) = catch_body {
                    verify_counter_assigns(cb, lid, known_i32, has_assign, ok);
                }
                if let Some(fb) = finally_body {
                    verify_counter_assigns(fb, lid, known_i32, has_assign, ok);
                }
            }
            _ => {}
        }
    }
}

fn rewrite_stmts(stmts: &mut [Stmt], demoted: &HashSet<LocalId>) {
    for s in stmts {
        match &mut s.kind {
            StmtKind::AssignLocal { local, value } => {
                if demoted.contains(local) {
                    if let Some(v) = is_small_nonneg_int_const(value) {
                        *value = Expr::const_i32(v);
                    } else if let ExprKind::Binary {
                        op: BinOp::Add,
                        lhs,
                        rhs,
                        ..
                    } = &value.kind
                        && let ExprKind::Local(src_id) = lhs.kind
                        && (src_id == *local || demoted.contains(&src_id))
                        && is_one_const(rhs)
                    {
                        *value = Expr::binary(
                            BinOp::Add,
                            ValType::I32,
                            Expr::local(src_id, ValType::I32),
                            Expr::const_i32(1),
                        );
                    } else if let ExprKind::Binary {
                        op: BinOp::Rem,
                        lhs,
                        rhs,
                        ..
                    } = &value.kind
                        && let Some(src_id) = extract_known_i32_local(lhs, demoted)
                        && let Some(c) = is_small_nonneg_int_const(rhs)
                        && c >= 1
                    {
                        if (c as u32).is_power_of_two() {
                            *value = Expr::binary(
                                BinOp::BitAnd,
                                ValType::I32,
                                Expr::local(src_id, ValType::I32),
                                Expr::const_i32(c - 1),
                            );
                        } else {
                            *value = Expr::binary(
                                BinOp::Rem,
                                ValType::I32,
                                Expr::local(src_id, ValType::I32),
                                Expr::const_i32(c),
                            );
                        }
                    }
                } else {
                    rewrite_expr(value, demoted);
                }
            }
            StmtKind::Expr(e)
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. }
            | StmtKind::Suspend { value: e, .. } => rewrite_expr(e, demoted),
            StmtKind::SoaSet { index, value, .. } => {
                rewrite_expr(index, demoted);
                rewrite_expr(value, demoted);
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                rewrite_expr(object, demoted);
                if let PropKey::Computed(k) = key {
                    rewrite_expr(k, demoted);
                }
                rewrite_expr(value, demoted);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                rewrite_expr(container, demoted);
                rewrite_expr(index, demoted);
                rewrite_expr(value, demoted);
            }
            StmtKind::Block { body, .. } => rewrite_stmts(body, demoted),
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                rewrite_expr(cond, demoted);
                rewrite_stmts(then_body, demoted);
                if let Some(eb) = else_body {
                    rewrite_stmts(eb, demoted);
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond {
                    rewrite_expr(c, demoted);
                }
                rewrite_stmts(body, demoted);
                if let Some(u) = update {
                    rewrite_stmts(u, demoted);
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                rewrite_expr(subject, demoted);
                for c in cases {
                    rewrite_expr(&mut c.test, demoted);
                    rewrite_stmts(&mut c.body, demoted);
                }
                if let Some(d) = default_body {
                    rewrite_stmts(d, demoted);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                rewrite_stmts(try_body, demoted);
                if let Some(cb) = catch_body {
                    rewrite_stmts(cb, demoted);
                }
                if let Some(fb) = finally_body {
                    rewrite_stmts(fb, demoted);
                }
            }
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    rewrite_expr(v, demoted);
                }
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
        }
    }
}

fn rewrite_expr(expr: &mut Expr, demoted: &HashSet<LocalId>) {
    match &mut expr.kind {
        ExprKind::Local(lid) => {
            if demoted.contains(lid) {
                expr.ty = ValType::I32;
            }
        }
        ExprKind::Binary { op, lhs, rhs, .. } => {
            rewrite_expr(lhs, demoted);
            rewrite_expr(rhs, demoted);
            // If comparing an I32 counter against a small integer F64 constant, turn the constant into I32 for pure int compare.
            if matches!(
                op,
                BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
            ) {
                if lhs.ty == ValType::I32
                    && let Some(v) = is_small_nonneg_int_const(rhs)
                {
                    **rhs = Expr::const_i32(v);
                } else if rhs.ty == ValType::I32
                    && let Some(v) = is_small_nonneg_int_const(lhs)
                {
                    **lhs = Expr::const_i32(v);
                }
            }
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. }
        | ExprKind::LenGet { container: arg } => {
            rewrite_expr(arg, demoted);
            // Fix BoxF64(Local(i32)) -> BoxI32(Local(i32))
            if let ExprKind::Convert {
                op: op @ ConvertOp::BoxF64,
                arg,
            } = &mut expr.kind
                && arg.ty == ValType::I32
            {
                *op = ConvertOp::BoxI32;
            }
        }
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            rewrite_expr(cond, demoted);
            rewrite_expr(then_expr, demoted);
            rewrite_expr(else_expr, demoted);
        }
        ExprKind::Logical { lhs, rhs, .. } => {
            rewrite_expr(lhs, demoted);
            rewrite_expr(rhs, demoted);
        }
        ExprKind::NewObj { values, .. } => {
            for v in values {
                rewrite_expr(v, demoted);
            }
        }
        ExprKind::NewArray { elements, .. } => {
            for e in elements {
                rewrite_expr(e, demoted);
            }
        }
        ExprKind::PropGet { object, key, .. } => {
            rewrite_expr(object, demoted);
            if let PropKey::Computed(k) = key {
                rewrite_expr(k, demoted);
            }
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            rewrite_expr(container, demoted);
            rewrite_expr(index, demoted);
        }
        ExprKind::CallDirect { args, .. }
        | ExprKind::CallAbi { args, .. }
        | ExprKind::MakeClosure { captures: args, .. } => {
            for a in args {
                rewrite_expr(a, demoted);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            rewrite_expr(callee, demoted);
            if let Some(t) = this_arg {
                rewrite_expr(t, demoted);
            }
            for a in args {
                rewrite_expr(a, demoted);
            }
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            rewrite_expr(array, demoted);
            for c in captures {
                rewrite_expr(c, demoted);
            }
            if let Some(i) = init {
                rewrite_expr(i, demoted);
            }
        }
        ExprKind::ArrayPush1 { array, value, .. } => {
            rewrite_expr(array, demoted);
            rewrite_expr(value, demoted);
        }
        ExprKind::StrCharCodeAt { string, index, .. } => {
            rewrite_expr(string, demoted);
            rewrite_expr(index, demoted);
        }
        ExprKind::ArrayFilterMapReduce {
            array,
            filter_caps,
            map_caps,
            reduce_caps,
            init,
            ..
        } => {
            rewrite_expr(array, demoted);
            for c in filter_caps
                .iter_mut()
                .chain(map_caps.iter_mut())
                .chain(reduce_caps.iter_mut())
            {
                rewrite_expr(c, demoted);
            }
            rewrite_expr(init, demoted);
        }
        ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => {
            rewrite_expr(array, demoted);
            for c in filter_caps {
                rewrite_expr(c, demoted);
            }
        }
        ExprKind::RawMemLoad { ptr, offset, .. } => {
            rewrite_expr(ptr, demoted);
            rewrite_expr(offset, demoted);
        }
        ExprKind::RawMemStore {
            ptr, offset, value, ..
        } => {
            rewrite_expr(ptr, demoted);
            rewrite_expr(offset, demoted);
            rewrite_expr(value, demoted);
        }
        ExprKind::NumStrLen { value, .. } => rewrite_expr(value, demoted),
        ExprKind::NumStrCharCodeAt { value, index, .. } => {
            rewrite_expr(value, demoted);
            rewrite_expr(index, demoted);
        }
        ExprKind::SoaPush { fields, .. } => {
            for f in fields {
                rewrite_expr(f, demoted);
            }
        }
        ExprKind::SoaGet { index, .. } => rewrite_expr(index, demoted),
        ExprKind::SoaReset { .. } | ExprKind::SoaLen { .. } => {}
        ExprKind::Const(_)
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::This => {}
    }
}
