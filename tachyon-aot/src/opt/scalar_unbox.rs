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

use crate::ir::{
    BinOp, ConvertOp, Expr, ExprKind, LocalId, PropKey, Stmt, StmtKind, UnOp, ValType,
};
use crate::module::{AotFunction, AotModule, FunctionLowering};

pub fn run(module: &mut AotModule) {
    for func in &mut module.functions {
        if !func.coroutine.is_coroutine() {
            optimize_function(func);
        }
    }
    promote_numeric_return_types(module);
}

/// Interprocedural fixpoint: promote `AotFunction::return_type` from `JsVal` to `F64`
/// whenever a compiled function always returns explicitly and every `Return` expression
/// is guaranteed numeric (allowing self/mutual recursion among candidate functions).
fn promote_numeric_return_types(module: &mut AotModule) {
    use crate::ir::FuncId;

    let mut candidates: HashSet<FuncId> = HashSet::new();
    for f in &module.functions {
        if f.coroutine.is_coroutine()
            || f.return_type != ValType::JsVal
            || Some(f.id) == module.entry_function
        {
            continue;
        }
        let FunctionLowering::Compiled { body, .. } = &f.lowering else {
            continue;
        };
        if stmts_always_return(body) {
            candidates.insert(f.id);
        }
    }
    if candidates.is_empty() {
        return;
    }

    // Greatest fixpoint: eliminate any candidate with a non-numeric return expression.
    loop {
        let mut removed = Vec::new();
        for &fid in &candidates {
            let FunctionLowering::Compiled { body, .. } =
                &module.functions[fid.0 as usize].lowering
            else {
                removed.push(fid);
                continue;
            };
            if !all_returns_numeric(body, &candidates) {
                removed.push(fid);
            }
        }
        if removed.is_empty() {
            break;
        }
        for fid in removed {
            candidates.remove(&fid);
        }
    }

    if candidates.is_empty() {
        return;
    }

    for &fid in &candidates {
        let func = &mut module.functions[fid.0 as usize];
        func.return_type = ValType::F64;
    }

    // Rewrite CallDirect result types and Return expressions across all functions, then re-run local unboxing.
    for func in &mut module.functions {
        let is_promoted_fn = candidates.contains(&func.id);
        if let FunctionLowering::Compiled { body, .. } = &mut func.lowering {
            rewrite_promoted_calls_stmts(body, &candidates, is_promoted_fn);
        }
        optimize_function(func);
    }
}

fn stmts_always_return(stmts: &[Stmt]) -> bool {
    for s in stmts {
        match &s.kind {
            StmtKind::Return { .. } | StmtKind::Throw { .. } => return true,
            StmtKind::Block { body, .. } => {
                if stmts_always_return(body) {
                    return true;
                }
            }
            StmtKind::If {
                then_body,
                else_body: Some(eb),
                ..
            } => {
                if stmts_always_return(then_body) && stmts_always_return(eb) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn expr_is_numeric_with_calls(e: &Expr, candidates: &HashSet<crate::ir::FuncId>) -> bool {
    if e.ty.is_numeric() {
        return true;
    }
    match &e.kind {
        ExprKind::Convert { op, .. } => matches!(
            op,
            ConvertOp::BoxI32 | ConvertOp::BoxU32 | ConvertOp::BoxF64
        ),
        ExprKind::CallDirect { func, .. } => candidates.contains(func),
        ExprKind::Binary {
            op: BinOp::JsAdd,
            lhs,
            rhs,
            ..
        } => {
            expr_is_numeric_with_calls(lhs, candidates)
                && expr_is_numeric_with_calls(rhs, candidates)
        }
        ExprKind::Select {
            then_expr,
            else_expr,
            ..
        } => {
            expr_is_numeric_with_calls(then_expr, candidates)
                && expr_is_numeric_with_calls(else_expr, candidates)
        }
        ExprKind::Logical { lhs, rhs, .. } => {
            expr_is_numeric_with_calls(lhs, candidates)
                && expr_is_numeric_with_calls(rhs, candidates)
        }
        _ => false,
    }
}

fn all_returns_numeric(stmts: &[Stmt], candidates: &HashSet<crate::ir::FuncId>) -> bool {
    for s in stmts {
        match &s.kind {
            StmtKind::Return { value } => {
                let Some(v) = value else {
                    return false;
                };
                if !expr_is_numeric_with_calls(v, candidates) {
                    return false;
                }
            }
            StmtKind::Block { body, .. } => {
                if !all_returns_numeric(body, candidates) {
                    return false;
                }
            }
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                if !all_returns_numeric(then_body, candidates) {
                    return false;
                }
                if let Some(eb) = else_body
                    && !all_returns_numeric(eb, candidates)
                {
                    return false;
                }
            }
            StmtKind::Loop { body, update, .. } => {
                if !all_returns_numeric(body, candidates) {
                    return false;
                }
                if let Some(u) = update
                    && !all_returns_numeric(u, candidates)
                {
                    return false;
                }
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    if !all_returns_numeric(&c.body, candidates) {
                        return false;
                    }
                }
                if let Some(d) = default_body
                    && !all_returns_numeric(d, candidates)
                {
                    return false;
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                if !all_returns_numeric(try_body, candidates) {
                    return false;
                }
                if let Some(cb) = catch_body
                    && !all_returns_numeric(cb, candidates)
                {
                    return false;
                }
                if let Some(fb) = finally_body
                    && !all_returns_numeric(fb, candidates)
                {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

fn rewrite_promoted_calls_stmts(
    stmts: &mut [Stmt],
    candidates: &HashSet<crate::ir::FuncId>,
    in_promoted_fn: bool,
) {
    for s in stmts {
        match &mut s.kind {
            StmtKind::Expr(e)
            | StmtKind::AssignLocal { value: e, .. }
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. } => rewrite_promoted_calls_expr(e, candidates),
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    rewrite_promoted_calls_expr(v, candidates);
                    if in_promoted_fn && v.ty != ValType::F64 {
                        let owned = std::mem::replace(v, Expr::const_f64(0.0));
                        *v = to_f64(owned);
                    }
                }
            }
            StmtKind::SoaSet { index, value, .. } => {
                rewrite_promoted_calls_expr(index, candidates);
                rewrite_promoted_calls_expr(value, candidates);
            }
            StmtKind::Suspend { value, .. } => {
                rewrite_promoted_calls_expr(value, candidates);
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                rewrite_promoted_calls_expr(object, candidates);
                if let PropKey::Computed(k) = key {
                    rewrite_promoted_calls_expr(k, candidates);
                }
                rewrite_promoted_calls_expr(value, candidates);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                rewrite_promoted_calls_expr(container, candidates);
                rewrite_promoted_calls_expr(index, candidates);
                rewrite_promoted_calls_expr(value, candidates);
            }
            StmtKind::Block { body, .. } => {
                rewrite_promoted_calls_stmts(body, candidates, in_promoted_fn);
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                rewrite_promoted_calls_expr(cond, candidates);
                rewrite_promoted_calls_stmts(then_body, candidates, in_promoted_fn);
                if let Some(eb) = else_body {
                    rewrite_promoted_calls_stmts(eb, candidates, in_promoted_fn);
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond {
                    rewrite_promoted_calls_expr(c, candidates);
                }
                rewrite_promoted_calls_stmts(body, candidates, in_promoted_fn);
                if let Some(u) = update {
                    rewrite_promoted_calls_stmts(u, candidates, in_promoted_fn);
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                rewrite_promoted_calls_expr(subject, candidates);
                for c in cases {
                    rewrite_promoted_calls_expr(&mut c.test, candidates);
                    rewrite_promoted_calls_stmts(&mut c.body, candidates, in_promoted_fn);
                }
                if let Some(d) = default_body {
                    rewrite_promoted_calls_stmts(d, candidates, in_promoted_fn);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                rewrite_promoted_calls_stmts(try_body, candidates, in_promoted_fn);
                if let Some(cb) = catch_body {
                    rewrite_promoted_calls_stmts(cb, candidates, in_promoted_fn);
                }
                if let Some(fb) = finally_body {
                    rewrite_promoted_calls_stmts(fb, candidates, in_promoted_fn);
                }
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
        }
    }
}

fn rewrite_promoted_calls_expr(expr: &mut Expr, candidates: &HashSet<crate::ir::FuncId>) {
    match &mut expr.kind {
        ExprKind::CallDirect { func, args, .. } => {
            for a in args {
                rewrite_promoted_calls_expr(a, candidates);
            }
            if candidates.contains(func) {
                expr.ty = ValType::F64;
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            rewrite_promoted_calls_expr(lhs, candidates);
            rewrite_promoted_calls_expr(rhs, candidates);
            simplify_expr_node(expr);
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. } => {
            rewrite_promoted_calls_expr(arg, candidates);
            simplify_expr_node(expr);
        }
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            rewrite_promoted_calls_expr(cond, candidates);
            rewrite_promoted_calls_expr(then_expr, candidates);
            rewrite_promoted_calls_expr(else_expr, candidates);
            simplify_expr_node(expr);
        }
        ExprKind::Logical { lhs, rhs, .. } => {
            rewrite_promoted_calls_expr(lhs, candidates);
            rewrite_promoted_calls_expr(rhs, candidates);
            simplify_expr_node(expr);
        }
        ExprKind::NewObj { values, .. } => {
            for v in values {
                rewrite_promoted_calls_expr(v, candidates);
            }
        }
        ExprKind::NewArray { elements, .. } => {
            for e in elements {
                rewrite_promoted_calls_expr(e, candidates);
            }
        }
        ExprKind::PropGet { object, key, .. } => {
            rewrite_promoted_calls_expr(object, candidates);
            if let PropKey::Computed(k) = key {
                rewrite_promoted_calls_expr(k, candidates);
            }
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            rewrite_promoted_calls_expr(container, candidates);
            rewrite_promoted_calls_expr(index, candidates);
        }
        ExprKind::LenGet { container } => rewrite_promoted_calls_expr(container, candidates),
        ExprKind::CallAbi { args, .. } | ExprKind::MakeClosure { captures: args, .. } => {
            for a in args {
                rewrite_promoted_calls_expr(a, candidates);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            rewrite_promoted_calls_expr(callee, candidates);
            if let Some(t) = this_arg {
                rewrite_promoted_calls_expr(t, candidates);
            }
            for a in args {
                rewrite_promoted_calls_expr(a, candidates);
            }
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            rewrite_promoted_calls_expr(array, candidates);
            for c in captures {
                rewrite_promoted_calls_expr(c, candidates);
            }
            if let Some(i) = init {
                rewrite_promoted_calls_expr(i, candidates);
            }
        }
        ExprKind::ArrayPush1 { array, value, .. } => {
            rewrite_promoted_calls_expr(array, candidates);
            rewrite_promoted_calls_expr(value, candidates);
        }
        ExprKind::StrCharCodeAt { string, index, .. } => {
            rewrite_promoted_calls_expr(string, candidates);
            rewrite_promoted_calls_expr(index, candidates);
        }
        ExprKind::ArrayFilterMapReduce {
            array,
            filter_caps,
            map_caps,
            reduce_caps,
            init,
            ..
        } => {
            rewrite_promoted_calls_expr(array, candidates);
            for c in filter_caps
                .iter_mut()
                .chain(map_caps.iter_mut())
                .chain(reduce_caps.iter_mut())
            {
                rewrite_promoted_calls_expr(c, candidates);
            }
            rewrite_promoted_calls_expr(init, candidates);
        }
        ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => {
            rewrite_promoted_calls_expr(array, candidates);
            for c in filter_caps {
                rewrite_promoted_calls_expr(c, candidates);
            }
        }
        ExprKind::RawMemLoad { ptr, offset, .. } => {
            rewrite_promoted_calls_expr(ptr, candidates);
            rewrite_promoted_calls_expr(offset, candidates);
        }
        ExprKind::RawMemStore {
            ptr, offset, value, ..
        } => {
            rewrite_promoted_calls_expr(ptr, candidates);
            rewrite_promoted_calls_expr(offset, candidates);
            rewrite_promoted_calls_expr(value, candidates);
        }
        ExprKind::NumStrLen { value, .. } => rewrite_promoted_calls_expr(value, candidates),
        ExprKind::NumStrCharCodeAt { value, index, .. } => {
            rewrite_promoted_calls_expr(value, candidates);
            rewrite_promoted_calls_expr(index, candidates);
        }
        ExprKind::SoaPush { fields, .. } => {
            for f in fields {
                rewrite_promoted_calls_expr(f, candidates);
            }
        }
        ExprKind::SoaGet { index, .. } => rewrite_promoted_calls_expr(index, candidates),
        ExprKind::Const(_)
        | ExprKind::Local(_)
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::This
        | ExprKind::SoaReset { .. }
        | ExprKind::SoaLen { .. } => {}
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
        } => {
            is_guaranteed_numeric(then_expr, promoted) && is_guaranteed_numeric(else_expr, promoted)
        }
        ExprKind::Logical { lhs, rhs, .. } => {
            is_guaranteed_numeric(lhs, promoted) && is_guaranteed_numeric(rhs, promoted)
        }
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
        StmtKind::Throw { value, .. } | StmtKind::Suspend { value, .. } => {
            rewrite_expr(value, promoted)
        }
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
        ExprKind::Logical { lhs, rhs, .. } => {
            rewrite_expr(lhs, promoted);
            rewrite_expr(rhs, promoted);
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
            for c in filter_caps
                .iter_mut()
                .chain(map_caps.iter_mut())
                .chain(reduce_caps.iter_mut())
            {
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
        ExprKind::Binary { op, lhs, rhs, .. } if is_boxed_num(lhs) && is_boxed_num(rhs) => match op
        {
            BinOp::JsAdd => Some((BinOp::Add, ValType::F64)),
            BinOp::JsLt => Some((BinOp::Lt, ValType::F64)),
            BinOp::JsLe => Some((BinOp::Le, ValType::F64)),
            BinOp::JsGt => Some((BinOp::Gt, ValType::F64)),
            BinOp::JsGe => Some((BinOp::Ge, ValType::F64)),
            BinOp::JsStrictEq | BinOp::JsEq => Some((BinOp::Eq, ValType::F64)),
            _ => None,
        },
        _ => None,
    };
    if let Some((new_op, op_ty)) = replace_bin
        && let ExprKind::Binary { lhs, rhs, .. } = &mut expr.kind
    {
        let l = std::mem::replace(lhs.as_mut(), Expr::const_f64(0.0));
        let r = std::mem::replace(rhs.as_mut(), Expr::const_f64(0.0));
        *expr = Expr::binary(new_op, op_ty, to_f64(l), to_f64(r));
        return;
    }

    // Select whose both arms are guaranteed numeric -> direct F64 select.
    if expr.ty == ValType::JsVal
        && let ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } = &mut expr.kind
        && is_boxed_num(then_expr)
        && is_boxed_num(else_expr)
    {
        let c = std::mem::replace(cond.as_mut(), Expr::const_i32(0));
        let t = std::mem::replace(then_expr.as_mut(), Expr::const_f64(0.0));
        let e = std::mem::replace(else_expr.as_mut(), Expr::const_f64(0.0));
        *expr = Expr::select(c, to_f64(t), to_f64(e));
        return;
    }
    if expr.ty == ValType::JsVal
        && let ExprKind::Logical { op, lhs, rhs } = &mut expr.kind
        && is_boxed_num(lhs)
        && is_boxed_num(rhs)
    {
        let op = *op;
        let l = std::mem::replace(lhs.as_mut(), Expr::const_f64(0.0));
        let r = std::mem::replace(rhs.as_mut(), Expr::const_f64(0.0));
        *expr = Expr::logical(op, to_f64(l), to_f64(r));
    }
}
