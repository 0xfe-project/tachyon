//! Flow-insensitive numeric local promotion and dynamic-op specialization.
//!
//! Fixes cases where JS/TS inference leaves numeric accumulators, loop counters,
//! or closure-call results as `ValType::JsVal` (for example `let sum = 0; sum += ...`,
//! `let acc = 0; acc += r.a - r.b;`, or `const hi = stack[top];`), forcing every
//! arithmetic op to run `tachyon_add_num_fast` + shadow-root slot traffic.
//!
//! Promotion rule (sound for JS semantics):
//! - A non-param `ValType::JsVal` local `L` is promoted to `ValType::F64` iff:
//!   1. `L` is not a `catch` binding.
//!   2. Every `AssignLocal { local: L, value }` assigns a value whose type is
//!      guaranteed numeric (`I32`, `U32`, `F64`, or a numeric `Convert`, or a
//!      `JsAdd` whose both operands are guaranteed numeric).
//! - After promoting locals, rewrites `JsAdd` / `JsEq` / `JsLt` / `JsLe` / `JsGt` / `JsGe`
//!   whose both operands are `F64`/`I32`/`U32` into direct `F64` binary ops, and strips
//!   redundant `BoxF64`/`UnboxF64`/`JsToNumber` pairs.

use std::collections::HashSet;

use crate::ir::{BinOp, ConvertOp, Expr, ExprKind, LocalId, PropKey, Stmt, StmtKind, UnOp, ValType};
use crate::module::{AotFunction, AotModule, FunctionLowering};

pub fn run(module: &mut AotModule) {
    for func in &mut module.functions {
        optimize_function(func);
    }
}

fn optimize_function(func: &mut AotFunction) {
    let FunctionLowering::Compiled { body, .. } = &mut func.lowering else {
        return;
    };

    // Collect catch locals (never promote).
    let mut catch_locals = HashSet::new();
    collect_catch_locals(body, &mut catch_locals);

    // Fixpoint: find JsVal locals whose every assignment is guaranteed numeric.
    let mut promoted: HashSet<LocalId> = HashSet::new();
    loop {
        let mut newly_promoted = Vec::new();
        for loc in &func.locals {
            if loc.is_param
                || loc.ty != ValType::JsVal
                || catch_locals.contains(&loc.id)
                || promoted.contains(&loc.id)
            {
                continue;
            }
            let mut has_assign = false;
            let mut all_numeric = true;
            check_local_assigns(body, loc.id, &promoted, &mut has_assign, &mut all_numeric);
            if has_assign && all_numeric {
                newly_promoted.push(loc.id);
            }
        }
        if newly_promoted.is_empty() {
            break;
        }
        for lid in newly_promoted {
            promoted.insert(lid);
        }
    }

    if !promoted.is_empty() {
        for lid in &promoted {
            func.locals[lid.0 as usize].ty = ValType::F64;
        }
        rewrite_stmts(body, &promoted);
    } else {
        // Still run expression simplification (e.g. redundant Box/Unbox or F64 JsAdd).
        simplify_stmts(body);
    }
}

fn collect_catch_locals(stmts: &[Stmt], out: &mut HashSet<LocalId>) {
    for s in stmts {
        match &s.kind {
            StmtKind::Block { body, .. } => collect_catch_locals(body, out),
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_catch_locals(then_body, out);
                if let Some(eb) = else_body {
                    collect_catch_locals(eb, out);
                }
            }
            StmtKind::Loop { body, update, .. } => {
                collect_catch_locals(body, out);
                if let Some(u) = update {
                    collect_catch_locals(u, out);
                }
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    collect_catch_locals(&c.body, out);
                }
                if let Some(d) = default_body {
                    collect_catch_locals(d, out);
                }
            }
            StmtKind::Try {
                try_body,
                catch_local,
                catch_body,
                finally_body,
            } => {
                collect_catch_locals(try_body, out);
                if let Some(cl) = catch_local {
                    out.insert(*cl);
                }
                if let Some(cb) = catch_body {
                    collect_catch_locals(cb, out);
                }
                if let Some(fb) = finally_body {
                    collect_catch_locals(fb, out);
                }
            }
            _ => {}
        }
    }
}

fn is_guaranteed_numeric(e: &Expr, promoted: &HashSet<LocalId>) -> bool {
    if e.ty.is_numeric() {
        return true;
    }
    match &e.kind {
        ExprKind::Local(lid) => promoted.contains(lid),
        ExprKind::Convert { op, .. } => matches!(
            op,
            ConvertOp::BoxI32 | ConvertOp::BoxU32 | ConvertOp::BoxF64
        ),
        ExprKind::Binary {
            op: BinOp::JsAdd,
            lhs,
            rhs,
            ..
        } => is_guaranteed_numeric(lhs, promoted) && is_guaranteed_numeric(rhs, promoted),
        ExprKind::Select {
            then_expr,
            else_expr,
            ..
        } => is_guaranteed_numeric(then_expr, promoted) && is_guaranteed_numeric(else_expr, promoted),
        _ => false,
    }
}

fn check_local_assigns(
    stmts: &[Stmt],
    target: LocalId,
    promoted: &HashSet<LocalId>,
    has_assign: &mut bool,
    all_numeric: &mut bool,
) {
    if !*all_numeric {
        return;
    }
    for s in stmts {
        match &s.kind {
            StmtKind::AssignLocal { local, value } if *local == target => {
                *has_assign = true;
                if !is_guaranteed_numeric(value, promoted) {
                    *all_numeric = false;
                    return;
                }
            }
            StmtKind::Block { body, .. } => {
                check_local_assigns(body, target, promoted, has_assign, all_numeric);
            }
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                check_local_assigns(then_body, target, promoted, has_assign, all_numeric);
                if let Some(eb) = else_body {
                    check_local_assigns(eb, target, promoted, has_assign, all_numeric);
                }
            }
            StmtKind::Loop { body, update, .. } => {
                check_local_assigns(body, target, promoted, has_assign, all_numeric);
                if let Some(u) = update {
                    check_local_assigns(u, target, promoted, has_assign, all_numeric);
                }
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    check_local_assigns(&c.body, target, promoted, has_assign, all_numeric);
                }
                if let Some(d) = default_body {
                    check_local_assigns(d, target, promoted, has_assign, all_numeric);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                check_local_assigns(try_body, target, promoted, has_assign, all_numeric);
                if let Some(cb) = catch_body {
                    check_local_assigns(cb, target, promoted, has_assign, all_numeric);
                }
                if let Some(fb) = finally_body {
                    check_local_assigns(fb, target, promoted, has_assign, all_numeric);
                }
            }
            _ => {}
        }
    }
}

fn to_f64(e: Expr) -> Expr {
    match e.ty {
        ValType::F64 => e,
        ValType::I32 => Expr::convert(ConvertOp::I32ToF64, e),
        ValType::U32 => Expr::convert(ConvertOp::U32ToF64, e),
        ValType::JsVal => match e.kind {
            ExprKind::Convert {
                op: ConvertOp::BoxF64,
                arg,
            } => *arg,
            ExprKind::Convert {
                op: ConvertOp::BoxI32,
                arg,
            } => Expr::convert(ConvertOp::I32ToF64, *arg),
            ExprKind::Convert {
                op: ConvertOp::BoxU32,
                arg,
            } => Expr::convert(ConvertOp::U32ToF64, *arg),
            _ => Expr::unary(UnOp::JsToNumber, ValType::F64, e),
        },
        _ => e,
    }
}

fn rewrite_stmts(stmts: &mut [Stmt], promoted: &HashSet<LocalId>) {
    for stmt in stmts {
        rewrite_stmt(stmt, promoted);
    }
}

fn rewrite_stmt(stmt: &mut Stmt, promoted: &HashSet<LocalId>) {
    match &mut stmt.kind {
        StmtKind::Expr(e) => rewrite_expr(e, promoted),
        StmtKind::AssignLocal { local, value } => {
            rewrite_expr(value, promoted);
            if promoted.contains(local) {
                let owned = std::mem::replace(value, Expr::const_f64(0.0));
                *value = to_f64(owned);
            }
        }
        StmtKind::AssignGlobal { value, .. } | StmtKind::AssignUpvalue { value, .. } => {
            rewrite_expr(value, promoted);
        }
        StmtKind::PropSet {
            object, key, value, ..
        } => {
            rewrite_expr(object, promoted);
            if let PropKey::Computed(k) = key {
                rewrite_expr(k, promoted);
            }
            rewrite_expr(value, promoted);
        }
        StmtKind::ElemSet {
            container,
            index,
            value,
            ..
        } => {
            rewrite_expr(container, promoted);
            rewrite_expr(index, promoted);
            rewrite_expr(value, promoted);
        }
        StmtKind::Block { body, .. } => rewrite_stmts(body, promoted),
        StmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            rewrite_expr(cond, promoted);
            rewrite_stmts(then_body, promoted);
            if let Some(eb) = else_body {
                rewrite_stmts(eb, promoted);
            }
        }
        StmtKind::Loop {
            cond, update, body, ..
        } => {
            if let Some(c) = cond {
                rewrite_expr(c, promoted);
            }
            rewrite_stmts(body, promoted);
            if let Some(u) = update {
                rewrite_stmts(u, promoted);
            }
        }
        StmtKind::Switch {
            subject,
            cases,
            default_body,
            ..
        } => {
            rewrite_expr(subject, promoted);
            for c in cases {
                rewrite_expr(&mut c.test, promoted);
                rewrite_stmts(&mut c.body, promoted);
            }
            if let Some(d) = default_body {
                rewrite_stmts(d, promoted);
            }
        }
        StmtKind::Try {
            try_body,
            catch_body,
            finally_body,
            ..
        } => {
            rewrite_stmts(try_body, promoted);
            if let Some(cb) = catch_body {
                rewrite_stmts(cb, promoted);
            }
            if let Some(fb) = finally_body {
                rewrite_stmts(fb, promoted);
            }
        }
        StmtKind::Return { value } => {
            if let Some(v) = value {
                rewrite_expr(v, promoted);
            }
        }
        StmtKind::Throw { value, .. } => rewrite_expr(value, promoted),
        StmtKind::SoaSet { index, value, .. } => {
            rewrite_expr(index, promoted);
            rewrite_expr(value, promoted);
        }
        StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
    }
}

fn rewrite_expr(expr: &mut Expr, promoted: &HashSet<LocalId>) {
    match &mut expr.kind {
        ExprKind::Local(lid) => {
            if promoted.contains(lid) {
                expr.ty = ValType::F64;
            }
            return;
        }
        ExprKind::Const(_)
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::This => return,
        ExprKind::Binary { lhs, rhs, .. } => {
            rewrite_expr(lhs, promoted);
            rewrite_expr(rhs, promoted);
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. } => {
            rewrite_expr(arg, promoted);
        }
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            rewrite_expr(cond, promoted);
            rewrite_expr(then_expr, promoted);
            rewrite_expr(else_expr, promoted);
        }
        ExprKind::NewObj { values, .. } => {
            for v in values {
                rewrite_expr(v, promoted);
            }
            return;
        }
        ExprKind::NewArray { elements, .. } => {
            for e in elements {
                rewrite_expr(e, promoted);
            }
            return;
        }
        ExprKind::PropGet { object, key, .. } => {
            rewrite_expr(object, promoted);
            if let PropKey::Computed(k) = key {
                rewrite_expr(k, promoted);
            }
            return;
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            rewrite_expr(container, promoted);
            rewrite_expr(index, promoted);
            return;
        }
        ExprKind::LenGet { container } => {
            rewrite_expr(container, promoted);
            return;
        }
        ExprKind::CallDirect { args, .. }
        | ExprKind::CallAbi { args, .. }
        | ExprKind::MakeClosure { captures: args, .. } => {
            for a in args {
                rewrite_expr(a, promoted);
            }
            return;
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            rewrite_expr(callee, promoted);
            if let Some(t) = this_arg {
                rewrite_expr(t, promoted);
            }
            for a in args {
                rewrite_expr(a, promoted);
            }
            return;
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            rewrite_expr(array, promoted);
            for c in captures {
                rewrite_expr(c, promoted);
            }
            if let Some(i) = init {
                rewrite_expr(i, promoted);
            }
            return;
        }
        ExprKind::ArrayPush1 { array, value, .. } => {
            rewrite_expr(array, promoted);
            rewrite_expr(value, promoted);
            return;
        }
        ExprKind::StrCharCodeAt { string, index, .. } => {
            rewrite_expr(string, promoted);
            rewrite_expr(index, promoted);
            return;
        }
        ExprKind::ArrayFilterMapReduce {
            array,
            filter_caps,
            map_caps,
            reduce_caps,
            init,
            ..
        } => {
            rewrite_expr(array, promoted);
            for c in filter_caps.iter_mut().chain(map_caps.iter_mut()).chain(reduce_caps.iter_mut()) {
                rewrite_expr(c, promoted);
            }
            rewrite_expr(init, promoted);
            return;
        }
        ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => {
            rewrite_expr(array, promoted);
            for c in filter_caps {
                rewrite_expr(c, promoted);
            }
            return;
        }
        ExprKind::RawMemLoad { ptr, offset, .. } => {
            rewrite_expr(ptr, promoted);
            rewrite_expr(offset, promoted);
            return;
        }
        ExprKind::RawMemStore {
            ptr, offset, value, ..
        } => {
            rewrite_expr(ptr, promoted);
            rewrite_expr(offset, promoted);
            rewrite_expr(value, promoted);
            return;
        }
        ExprKind::NumStrLen { value, .. } => {
            rewrite_expr(value, promoted);
            return;
        }
        ExprKind::NumStrCharCodeAt { value, index, .. } => {
            rewrite_expr(value, promoted);
            rewrite_expr(index, promoted);
            return;
        }
        ExprKind::SoaPush { fields, .. } => {
            for f in fields {
                rewrite_expr(f, promoted);
            }
            return;
        }
        ExprKind::SoaGet { index, .. } => {
            rewrite_expr(index, promoted);
            return;
        }
        ExprKind::SoaReset { .. } | ExprKind::SoaLen { .. } => return,
    }

    simplify_expr_node(expr);
}

fn simplify_stmts(stmts: &mut [Stmt]) {
    let empty = HashSet::new();
    rewrite_stmts(stmts, &empty);
}

fn is_boxed_num(e: &Expr) -> bool {
    e.ty.is_numeric()
        || matches!(
            &e.kind,
            ExprKind::Convert {
                op: ConvertOp::BoxI32 | ConvertOp::BoxU32 | ConvertOp::BoxF64,
                ..
            }
        )
}

fn simplify_expr_node(expr: &mut Expr) {
    // Unbox/JsToNumber of a numeric or boxed-numeric expression.
    if let ExprKind::Unary {
        op: UnOp::JsToNumber,
        arg,
        ..
    } = &mut expr.kind
        && is_boxed_num(arg)
    {
        let owned = std::mem::replace(arg.as_mut(), Expr::const_f64(0.0));
        *expr = to_f64(owned);
        return;
    }
    if let ExprKind::Convert {
        op: ConvertOp::UnboxF64,
        arg,
    } = &mut expr.kind
        && is_boxed_num(arg)
    {
        let owned = std::mem::replace(arg.as_mut(), Expr::const_f64(0.0));
        *expr = to_f64(owned);
        return;
    }

    // JsAdd / JsLt / JsLe / JsGt / JsGe / JsStrictEq on two guaranteed-numeric operands -> direct F64 op.
    let replace_bin = match &expr.kind {
        ExprKind::Binary { op, lhs, rhs, .. } if is_boxed_num(lhs) && is_boxed_num(rhs) => {
            match op {
                BinOp::JsAdd => Some((BinOp::Add, ValType::F64)),
                BinOp::JsLt => Some((BinOp::Lt, ValType::F64)),
                BinOp::JsLe => Some((BinOp::Le, ValType::F64)),
                BinOp::JsGt => Some((BinOp::Gt, ValType::F64)),
                BinOp::JsGe => Some((BinOp::Ge, ValType::F64)),
                BinOp::JsStrictEq | BinOp::JsEq => Some((BinOp::Eq, ValType::F64)),
                _ => None,
            }
        }
        _ => None,
    };
    if let Some((new_op, op_ty)) = replace_bin
        && let ExprKind::Binary { lhs, rhs, .. } = &mut expr.kind
    {
        let l = std::mem::replace(lhs.as_mut(), Expr::const_f64(0.0));
        let r = std::mem::replace(rhs.as_mut(), Expr::const_f64(0.0));
        *expr = Expr::binary(new_op, op_ty, to_f64(l), to_f64(r));
    }
}
