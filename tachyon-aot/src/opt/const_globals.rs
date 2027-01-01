//! Module-level immutable constant global folding (`const_globals`).

use std::collections::{HashMap, HashSet};

use crate::ir::{ConstLit, Effects, Expr, ExprKind, PropKey, Stmt, StmtKind, StringId, ValType};
use crate::module::{AotModule, FunctionLowering};

pub fn run(module: &mut AotModule) {
    if !module
        .functions
        .iter()
        .all(|f| matches!(f.lowering, FunctionLowering::Compiled { .. }))
    {
        return;
    }

    // Bail out if any function references the global object directly (globalThis,
    // Reflect, eval, Function, or top-level/sloppy `this` property mutation),
    // which can mutate `var` / global object properties outside `AssignGlobal`.
    for func in &module.functions {
        if let FunctionLowering::Compiled { body, .. } = &func.lowering
            && stmts_may_mutate_global_object(body, module)
        {
            return;
        }
    }

    let mut write_counts: HashMap<StringId, usize> = HashMap::new();
    for func in &module.functions {
        if let FunctionLowering::Compiled { body, .. } = &func.lowering {
            count_global_writes(body, &mut write_counts);
        }
    }

    let Some(entry_id) = module.entry_function else {
        return;
    };
    let entry_idx = entry_id.0 as usize;
    let Some(entry_fn) = module.functions.get(entry_idx) else {
        return;
    };
    let FunctionLowering::Compiled { body, .. } = &entry_fn.lowering else {
        return;
    };

    let mut const_globals: HashMap<StringId, (ConstLit, ValType)> = HashMap::new();
    let mut poisoned: HashSet<StringId> = HashSet::new();

    for stmt in body {
        match &stmt.kind {
            StmtKind::AssignGlobal { name, value, .. } => {
                if write_counts.get(name).copied().unwrap_or(0) == 1
                    && !poisoned.contains(name)
                    && let Some((lit, ty)) = extract_primitive_const(value)
                {
                    const_globals.insert(*name, (lit, ty));
                    continue;
                }
                poisoned.insert(*name);
            }
            StmtKind::AssignLocal { value, .. } => {
                if value.fx.contains(Effects::CALL) || value.fx.contains(Effects::WRITE_MEM) {
                    break;
                }
            }
            _ => break,
        }
    }

    if const_globals.is_empty() {
        return;
    }

    for func in &mut module.functions {
        if let FunctionLowering::Compiled { body, .. } = &mut func.lowering {
            rewrite_stmts(body, &const_globals);
        }
    }
}

fn extract_primitive_const(expr: &Expr) -> Option<(ConstLit, ValType)> {
    let inner = match &expr.kind {
        ExprKind::Convert { arg, .. } => arg.as_ref(),
        _ => expr,
    };
    match &inner.kind {
        ExprKind::Const(
            c @ (ConstLit::I32(_)
            | ConstLit::U32(_)
            | ConstLit::F64(_)
            | ConstLit::Bool(_)
            | ConstLit::Null
            | ConstLit::Undefined),
        ) => Some((*c, inner.ty)),
        _ => None,
    }
}

fn count_global_writes(stmts: &[Stmt], counts: &mut HashMap<StringId, usize>) {
    for stmt in stmts {
        match &stmt.kind {
            StmtKind::AssignGlobal { name, .. } => {
                *counts.entry(*name).or_insert(0) += 1;
            }
            StmtKind::Block { body, .. } => count_global_writes(body, counts),
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                count_global_writes(then_body, counts);
                if let Some(eb) = else_body {
                    count_global_writes(eb, counts);
                }
            }
            StmtKind::Loop { update, body, .. } => {
                if let Some(u) = update {
                    count_global_writes(u, counts);
                }
                count_global_writes(body, counts);
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    count_global_writes(&c.body, counts);
                }
                if let Some(d) = default_body {
                    count_global_writes(d, counts);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                count_global_writes(try_body, counts);
                if let Some(cb) = catch_body {
                    count_global_writes(cb, counts);
                }
                if let Some(fb) = finally_body {
                    count_global_writes(fb, counts);
                }
            }
            _ => {}
        }
    }
}

fn rewrite_stmts(stmts: &mut [Stmt], consts: &HashMap<StringId, (ConstLit, ValType)>) {
    for stmt in stmts {
        match &mut stmt.kind {
            StmtKind::Expr(e)
            | StmtKind::AssignLocal { value: e, .. }
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. }
            | StmtKind::Suspend { value: e, .. } => rewrite_expr(e, consts),
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                rewrite_expr(object, consts);
                if let PropKey::Computed(k) = key {
                    rewrite_expr(k, consts);
                }
                rewrite_expr(value, consts);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                rewrite_expr(container, consts);
                rewrite_expr(index, consts);
                rewrite_expr(value, consts);
            }
            StmtKind::SoaSet { index, value, .. } => {
                rewrite_expr(index, consts);
                rewrite_expr(value, consts);
            }
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    rewrite_expr(v, consts);
                }
            }
            StmtKind::Block { body, .. } => rewrite_stmts(body, consts),
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                rewrite_expr(cond, consts);
                rewrite_stmts(then_body, consts);
                if let Some(eb) = else_body {
                    rewrite_stmts(eb, consts);
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond {
                    rewrite_expr(c, consts);
                }
                if let Some(u) = update {
                    rewrite_stmts(u, consts);
                }
                rewrite_stmts(body, consts);
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                rewrite_expr(subject, consts);
                for c in cases {
                    rewrite_expr(&mut c.test, consts);
                    rewrite_stmts(&mut c.body, consts);
                }
                if let Some(d) = default_body {
                    rewrite_stmts(d, consts);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                rewrite_stmts(try_body, consts);
                if let Some(cb) = catch_body {
                    rewrite_stmts(cb, consts);
                }
                if let Some(fb) = finally_body {
                    rewrite_stmts(fb, consts);
                }
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
        }
    }
}

fn rewrite_expr(expr: &mut Expr, consts: &HashMap<StringId, (ConstLit, ValType)>) {
    if let ExprKind::GlobalGet { name } = expr.kind
        && let Some(&(lit, ty)) = consts.get(&name)
    {
        if expr.ty == ty {
            expr.kind = ExprKind::Const(lit);
            expr.fx = Effects::NONE;
        } else if expr.ty == ValType::JsVal {
            let inner = Expr {
                kind: ExprKind::Const(lit),
                ty,
                fx: Effects::NONE,
            };
            let conv_op = match ty {
                ValType::I32 => Some(crate::ir::ConvertOp::BoxI32),
                ValType::U32 => Some(crate::ir::ConvertOp::BoxU32),
                ValType::F64 => Some(crate::ir::ConvertOp::BoxF64),
                _ => None,
            };
            if let Some(op) = conv_op {
                *expr = Expr::convert(op, inner);
            }
        }
        return;
    }
    match &mut expr.kind {
        ExprKind::Const(_)
        | ExprKind::Local(_)
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::This => {}
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Logical { lhs, rhs, .. } => {
            rewrite_expr(lhs, consts);
            rewrite_expr(rhs, consts);
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. } => rewrite_expr(arg, consts),
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            rewrite_expr(cond, consts);
            rewrite_expr(then_expr, consts);
            rewrite_expr(else_expr, consts);
        }
        ExprKind::NewObj { values, .. } => {
            for v in values {
                rewrite_expr(v, consts);
            }
        }
        ExprKind::NewArray { elements, .. } => {
            for e in elements {
                rewrite_expr(e, consts);
            }
        }
        ExprKind::PropGet { object, key, .. } => {
            rewrite_expr(object, consts);
            if let PropKey::Computed(k) = key {
                rewrite_expr(k, consts);
            }
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            rewrite_expr(container, consts);
            rewrite_expr(index, consts);
        }
        ExprKind::LenGet { container } => rewrite_expr(container, consts),
        ExprKind::CallDirect { args, .. } | ExprKind::CallAbi { args, .. } => {
            for a in args {
                rewrite_expr(a, consts);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            rewrite_expr(callee, consts);
            if let Some(t) = this_arg {
                rewrite_expr(t, consts);
            }
            for a in args {
                rewrite_expr(a, consts);
            }
        }
        ExprKind::MakeClosure { captures, .. } => {
            for c in captures {
                rewrite_expr(c, consts);
            }
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            rewrite_expr(array, consts);
            for c in captures {
                rewrite_expr(c, consts);
            }
            if let Some(i) = init {
                rewrite_expr(i, consts);
            }
        }
        ExprKind::ArrayPush1 { array, value, .. } => {
            rewrite_expr(array, consts);
            rewrite_expr(value, consts);
        }
        ExprKind::SoaGet { index, .. } => rewrite_expr(index, consts),
        ExprKind::RawMemLoad { ptr, offset, .. } => {
            rewrite_expr(ptr, consts);
            rewrite_expr(offset, consts);
        }
        ExprKind::RawMemStore {
            ptr, offset, value, ..
        } => {
            rewrite_expr(ptr, consts);
            rewrite_expr(offset, consts);
            rewrite_expr(value, consts);
        }
        _ => {}
    }
}

fn stmts_may_mutate_global_object(stmts: &[Stmt], module: &AotModule) -> bool {
    for stmt in stmts {
        match &stmt.kind {
            StmtKind::Expr(e)
            | StmtKind::AssignLocal { value: e, .. }
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. } => {
                if expr_may_alias_global_object(e, module) {
                    return true;
                }
            }
            StmtKind::Return { value: Some(e) } => {
                if expr_may_alias_global_object(e, module) {
                    return true;
                }
            }
            StmtKind::PropSet { object, value, .. } => {
                if matches!(object.kind, ExprKind::This | ExprKind::GlobalGet { .. })
                    || expr_may_alias_global_object(object, module)
                    || expr_may_alias_global_object(value, module)
                {
                    return true;
                }
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                if matches!(container.kind, ExprKind::This | ExprKind::GlobalGet { .. })
                    || expr_may_alias_global_object(container, module)
                    || expr_may_alias_global_object(index, module)
                    || expr_may_alias_global_object(value, module)
                {
                    return true;
                }
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                if expr_may_alias_global_object(cond, module)
                    || stmts_may_mutate_global_object(then_body, module)
                    || else_body
                        .as_ref()
                        .is_some_and(|eb| stmts_may_mutate_global_object(eb, module))
                {
                    return true;
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if cond
                    .as_ref()
                    .is_some_and(|c| expr_may_alias_global_object(c, module))
                    || update
                        .as_ref()
                        .is_some_and(|u| stmts_may_mutate_global_object(u, module))
                    || stmts_may_mutate_global_object(body, module)
                {
                    return true;
                }
            }
            StmtKind::Block { body, .. } => {
                if stmts_may_mutate_global_object(body, module) {
                    return true;
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                if expr_may_alias_global_object(subject, module) {
                    return true;
                }
                for c in cases {
                    if expr_may_alias_global_object(&c.test, module)
                        || stmts_may_mutate_global_object(&c.body, module)
                    {
                        return true;
                    }
                }
                if default_body
                    .as_ref()
                    .is_some_and(|d| stmts_may_mutate_global_object(d, module))
                {
                    return true;
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                if stmts_may_mutate_global_object(try_body, module)
                    || catch_body
                        .as_ref()
                        .is_some_and(|cb| stmts_may_mutate_global_object(cb, module))
                    || finally_body
                        .as_ref()
                        .is_some_and(|fb| stmts_may_mutate_global_object(fb, module))
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn expr_may_alias_global_object(expr: &Expr, module: &AotModule) -> bool {
    match &expr.kind {
        ExprKind::GlobalGet { name } => {
            matches!(
                module.strings.get(name.0 as usize).map(|s| s.as_str()),
                Some("globalThis" | "global" | "window" | "self" | "eval" | "Reflect" | "Function")
            )
        }
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Logical { lhs, rhs, .. } => {
            expr_may_alias_global_object(lhs, module) || expr_may_alias_global_object(rhs, module)
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. } => expr_may_alias_global_object(arg, module),
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_may_alias_global_object(cond, module)
                || expr_may_alias_global_object(then_expr, module)
                || expr_may_alias_global_object(else_expr, module)
        }
        ExprKind::NewObj { values, .. } => values
            .iter()
            .any(|v| expr_may_alias_global_object(v, module)),
        ExprKind::NewArray { elements, .. } => elements
            .iter()
            .any(|e| expr_may_alias_global_object(e, module)),
        ExprKind::PropGet { object, key, .. } => {
            expr_may_alias_global_object(object, module)
                || matches!(key, PropKey::Computed(k) if expr_may_alias_global_object(k, module))
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            expr_may_alias_global_object(container, module)
                || expr_may_alias_global_object(index, module)
        }
        ExprKind::LenGet { container } => expr_may_alias_global_object(container, module),
        ExprKind::CallDirect { args, .. } | ExprKind::CallAbi { args, .. } => {
            args.iter().any(|a| expr_may_alias_global_object(a, module))
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            expr_may_alias_global_object(callee, module)
                || this_arg
                    .as_ref()
                    .is_some_and(|t| expr_may_alias_global_object(t, module))
                || args.iter().any(|a| expr_may_alias_global_object(a, module))
        }
        ExprKind::MakeClosure { captures, .. } => captures
            .iter()
            .any(|c| expr_may_alias_global_object(c, module)),
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            expr_may_alias_global_object(array, module)
                || captures
                    .iter()
                    .any(|c| expr_may_alias_global_object(c, module))
                || init
                    .as_ref()
                    .is_some_and(|i| expr_may_alias_global_object(i, module))
        }
        ExprKind::ArrayPush1 { array, value, .. } => {
            expr_may_alias_global_object(array, module)
                || expr_may_alias_global_object(value, module)
        }
        _ => false,
    }
}
