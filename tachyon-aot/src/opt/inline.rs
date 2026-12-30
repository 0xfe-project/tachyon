//! Small single-expression function inliner.
//!
//! Inlines `CallDirect` to compiled functions whose body is a single `Return { value: Some(e) }`
//! with no upvalues, no `this` reference, and small expression size (e.g. `makeRec(i) => ({ ... })`).
//! Argument expressions are evaluated once into fresh locals (preserving JS left-to-right
//! evaluation order and side effects) before substituting into the returned expression.

use std::collections::HashMap;

use crate::ir::{Expr, ExprKind, FuncId, LocalId, PropKey, Stmt, StmtKind};
use crate::module::{AotFunction, AotModule, FunctionLowering, LocalDecl};

pub fn run(module: &mut AotModule) {
    // Identify inlineable single-return pure-wrapper functions.
    let mut candidates: HashMap<FuncId, (Vec<LocalId>, Expr)> = HashMap::new();
    for func in &module.functions {
        if func.coroutine.is_coroutine() || !func.upvalues.is_empty() || func.params.len() > 4 {
            continue;
        }
        let FunctionLowering::Compiled { body, .. } = &func.lowering else {
            continue;
        };
        if body.len() != 1 {
            continue;
        }
        let StmtKind::Return { value: Some(ret_e) } = &body[0].kind else {
            continue;
        };
        // Only inline small functions whose body only references params (no non-param locals, no `this`, no recursion).
        if expr_inlineable(ret_e, func.id, &func.params) {
            candidates.insert(func.id, (func.params.clone(), ret_e.clone()));
        }
    }

    if candidates.is_empty() {
        return;
    }

    for func in &mut module.functions {
        let fid = func.id;
        let mut locals = std::mem::take(&mut func.locals);
        let FunctionLowering::Compiled { body, .. } = &mut func.lowering else {
            func.locals = locals;
            continue;
        };
        inline_in_stmts(body, fid, &candidates, &mut locals);
        func.locals = locals;
    }
}

fn expr_inlineable(e: &Expr, self_id: FuncId, params: &[LocalId]) -> bool {
    match &e.kind {
        ExprKind::Const(_) => true,
        ExprKind::Local(lid) => params.contains(lid),
        ExprKind::This | ExprKind::UpvalueGet { .. } | ExprKind::GlobalGet { .. } => false,
        ExprKind::Binary { lhs, rhs, .. } => {
            expr_inlineable(lhs, self_id, params) && expr_inlineable(rhs, self_id, params)
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::LenGet { container: arg } => expr_inlineable(arg, self_id, params),
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_inlineable(cond, self_id, params)
                && expr_inlineable(then_expr, self_id, params)
                && expr_inlineable(else_expr, self_id, params)
        }
        ExprKind::Logical { lhs, rhs, .. } => {
            expr_inlineable(lhs, self_id, params) && expr_inlineable(rhs, self_id, params)
        }
        ExprKind::NewObj { values, .. } => values
            .iter()
            .all(|v| expr_inlineable(v, self_id, params)),
        ExprKind::NewArray { elements, .. } => elements
            .iter()
            .all(|el| expr_inlineable(el, self_id, params)),
        ExprKind::PropGet { object, key, .. } => {
            expr_inlineable(object, self_id, params)
                && match key {
                    PropKey::Named(_) => true,
                    PropKey::Computed(k) => expr_inlineable(k, self_id, params),
                }
        }
        ExprKind::ElemGet {
            container, index, ..
        } => expr_inlineable(container, self_id, params) && expr_inlineable(index, self_id, params),
        ExprKind::CallDirect { func, args, .. } => {
            *func != self_id
                && args.iter().all(|a| expr_inlineable(a, self_id, params))
        }
        _ => false,
    }
}

fn is_trivially_duplicable(e: &Expr) -> bool {
    matches!(e.kind, ExprKind::Const(_) | ExprKind::Local(_))
}

fn subst_expr(e: &Expr, map: &HashMap<LocalId, Expr>) -> Expr {
    let kind = match &e.kind {
        ExprKind::Local(lid) => {
            if let Some(repl) = map.get(lid) {
                return repl.clone();
            }
            ExprKind::Local(*lid)
        }
        ExprKind::Const(c) => ExprKind::Const(c.clone()),
        ExprKind::Binary {
            op,
            lhs,
            rhs,
            safepoint,
        } => ExprKind::Binary {
            op: *op,
            lhs: Box::new(subst_expr(lhs, map)),
            rhs: Box::new(subst_expr(rhs, map)),
            safepoint: *safepoint,
        },
        ExprKind::Unary { op, arg, safepoint } => ExprKind::Unary {
            op: *op,
            arg: Box::new(subst_expr(arg, map)),
            safepoint: *safepoint,
        },
        ExprKind::Convert { op, arg } => ExprKind::Convert {
            op: *op,
            arg: Box::new(subst_expr(arg, map)),
        },
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => ExprKind::Select {
            cond: Box::new(subst_expr(cond, map)),
            then_expr: Box::new(subst_expr(then_expr, map)),
            else_expr: Box::new(subst_expr(else_expr, map)),
        },
        ExprKind::Logical { op, lhs, rhs } => ExprKind::Logical {
            op: *op,
            lhs: Box::new(subst_expr(lhs, map)),
            rhs: Box::new(subst_expr(rhs, map)),
        },
        ExprKind::NewObj {
            shape,
            values,
            safepoint,
        } => ExprKind::NewObj {
            shape: *shape,
            values: values.iter().map(|v| subst_expr(v, map)).collect(),
            safepoint: *safepoint,
        },
        ExprKind::NewArray {
            elements,
            safepoint,
        } => ExprKind::NewArray {
            elements: elements.iter().map(|el| subst_expr(el, map)).collect(),
            safepoint: *safepoint,
        },
        ExprKind::PropGet {
            object,
            key,
            shape_hint,
            safepoint,
        } => ExprKind::PropGet {
            object: Box::new(subst_expr(object, map)),
            key: match key {
                PropKey::Named(s) => PropKey::Named(*s),
                PropKey::Computed(k) => PropKey::Computed(Box::new(subst_expr(k, map))),
            },
            shape_hint: *shape_hint,
            safepoint: *safepoint,
        },
        ExprKind::ElemGet {
            container,
            index,
            typed,
            safepoint,
        } => ExprKind::ElemGet {
            container: Box::new(subst_expr(container, map)),
            index: Box::new(subst_expr(index, map)),
            typed: *typed,
            safepoint: *safepoint,
        },
        ExprKind::LenGet { container } => ExprKind::LenGet {
            container: Box::new(subst_expr(container, map)),
        },
        ExprKind::CallDirect {
            func,
            args,
            safepoint,
        } => ExprKind::CallDirect {
            func: *func,
            args: args.iter().map(|a| subst_expr(a, map)).collect(),
            safepoint: *safepoint,
        },
        other => other.clone(),
    };
    Expr {
        kind,
        ty: e.ty,
        fx: e.fx,
    }
}

fn inline_in_stmts(
    stmts: &mut Vec<Stmt>,
    caller_id: FuncId,
    candidates: &HashMap<FuncId, (Vec<LocalId>, Expr)>,
    locals: &mut Vec<LocalDecl>,
) {
    let mut out = Vec::with_capacity(stmts.len());
    for mut stmt in std::mem::take(stmts) {
        let mut pre = Vec::new();
        match &mut stmt.kind {
            StmtKind::Expr(e)
            | StmtKind::AssignLocal { value: e, .. }
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. } => {
                inline_in_expr(e, caller_id, candidates, locals, &mut pre);
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                inline_in_expr(object, caller_id, candidates, locals, &mut pre);
                if let PropKey::Computed(k) = key {
                    inline_in_expr(k, caller_id, candidates, locals, &mut pre);
                }
                inline_in_expr(value, caller_id, candidates, locals, &mut pre);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                inline_in_expr(container, caller_id, candidates, locals, &mut pre);
                inline_in_expr(index, caller_id, candidates, locals, &mut pre);
                inline_in_expr(value, caller_id, candidates, locals, &mut pre);
            }
            StmtKind::Block { body, .. } => inline_in_stmts(body, caller_id, candidates, locals),
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                inline_in_expr(cond, caller_id, candidates, locals, &mut pre);
                inline_in_stmts(then_body, caller_id, candidates, locals);
                if let Some(eb) = else_body {
                    inline_in_stmts(eb, caller_id, candidates, locals);
                }
            }
            StmtKind::Loop {
                update, body, ..
            } => {
                inline_in_stmts(body, caller_id, candidates, locals);
                if let Some(u) = update {
                    inline_in_stmts(u, caller_id, candidates, locals);
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                inline_in_expr(subject, caller_id, candidates, locals, &mut pre);
                for c in cases {
                    inline_in_stmts(&mut c.body, caller_id, candidates, locals);
                }
                if let Some(d) = default_body {
                    inline_in_stmts(d, caller_id, candidates, locals);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                inline_in_stmts(try_body, caller_id, candidates, locals);
                if let Some(cb) = catch_body {
                    inline_in_stmts(cb, caller_id, candidates, locals);
                }
                if let Some(fb) = finally_body {
                    inline_in_stmts(fb, caller_id, candidates, locals);
                }
            }
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    inline_in_expr(v, caller_id, candidates, locals, &mut pre);
                }
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
            StmtKind::SoaSet { index, value, .. } => {
                inline_in_expr(index, caller_id, candidates, locals, &mut pre);
                inline_in_expr(value, caller_id, candidates, locals, &mut pre);
            }
            StmtKind::Suspend { value, .. } => {
                inline_in_expr(value, caller_id, candidates, locals, &mut pre);
            }
        }
        out.extend(pre);
        out.push(stmt);
    }
    *stmts = out;
}

fn inline_in_expr(
    expr: &mut Expr,
    caller_id: FuncId,
    candidates: &HashMap<FuncId, (Vec<LocalId>, Expr)>,
    locals: &mut Vec<LocalDecl>,
    pre: &mut Vec<Stmt>,
) {
    match &mut expr.kind {
        ExprKind::ArrayPush1 { array, value, .. } => {
            inline_in_expr(array, caller_id, candidates, locals, pre);
            inline_in_expr(value, caller_id, candidates, locals, pre);
            return;
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            inline_in_expr(lhs, caller_id, candidates, locals, pre);
            inline_in_expr(rhs, caller_id, candidates, locals, pre);
            return;
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::LenGet { container: arg } => {
            inline_in_expr(arg, caller_id, candidates, locals, pre);
            return;
        }
        ExprKind::NewObj { values, .. } => {
            for v in values {
                inline_in_expr(v, caller_id, candidates, locals, pre);
            }
            return;
        }
        ExprKind::NewArray { elements, .. } => {
            for el in elements {
                inline_in_expr(el, caller_id, candidates, locals, pre);
            }
            return;
        }
        ExprKind::CallDirect { func, args, .. } => {
            for a in args.iter_mut() {
                inline_in_expr(a, caller_id, candidates, locals, pre);
            }
            if *func != caller_id
                && let Some((params, ret_expr)) = candidates.get(func)
                && args.len() == params.len()
            {
                let mut map = HashMap::new();
                for (pid, arg) in params.iter().zip(args.iter()) {
                    if is_trivially_duplicable(arg) {
                        map.insert(*pid, arg.clone());
                    } else {
                        let new_id = LocalId(locals.len() as u32);
                        locals.push(LocalDecl {
                            id: new_id,
                            name: format!("_inl_{}", new_id.0),
                            ty: arg.ty,
                            is_param: false,
                            symbol_id: None,
                        });
                        pre.push(Stmt::assign_local(new_id, arg.clone()));
                        map.insert(*pid, Expr::local(new_id, arg.ty));
                    }
                }
                *expr = subst_expr(ret_expr, &map);
            }
        }
        _ => {}
    }
}

#[allow(dead_code)]
fn _unused(_f: &AotFunction) {}
