//! Loop-invariant dense Array / TypedArray buffer hoisting analysis.
//!
//! Populates `StmtKind::Loop { hoisted_containers, .. }` in the mid-end so all
//! backends share the exact same container hoisting decisions.

use std::collections::HashSet;

use tachyon_frontend::TypedArrayKind;

use std::collections::HashMap;

use crate::ir::{
    BinOp, ConstLit, ConvertOp, DenseAxpyHint, Expr, ExprKind, HoistedContainer, HoistedObject,
    LocalId, PropKey, ShapeDescId, Stmt, StmtKind, UnOp, ValType,
};
use crate::module::{AotFunction, AotModule, FunctionLowering};

pub fn run(module: &mut AotModule) {
    let safe_callees: HashSet<crate::ir::FuncId> = module
        .functions
        .iter()
        .filter_map(|f| {
            let FunctionLowering::Compiled { body, .. } = &f.lowering else {
                return None;
            };
            let no_mut = body
                .iter()
                .all(|s| !stmt_may_call(s) && !stmt_mutates_container(s));
            no_mut.then_some(f.id)
        })
        .collect();
    for func in &mut module.functions {
        let local_tys: Vec<ValType> = func.locals.iter().map(|l| l.ty).collect();
        let FunctionLowering::Compiled { body, .. } = &mut func.lowering else {
            continue;
        };
        let mut active = HashSet::new();
        hoist_stmts(&local_tys, body, &mut active, &safe_callees);
    }
}

fn stmt_mutates_container(s: &Stmt) -> bool {
    match &s.kind {
        StmtKind::ElemSet { .. } | StmtKind::PropSet { .. } | StmtKind::AssignGlobal { .. } => true,
        StmtKind::Block { body, .. } => body.iter().any(stmt_mutates_container),
        StmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            then_body.iter().any(stmt_mutates_container)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| eb.iter().any(stmt_mutates_container))
        }
        StmtKind::Loop { body, update, .. } => {
            body.iter().any(stmt_mutates_container)
                || update
                    .as_deref()
                    .is_some_and(|u| u.iter().any(stmt_mutates_container))
        }
        StmtKind::Switch {
            cases,
            default_body,
            ..
        } => {
            cases
                .iter()
                .any(|c| c.body.iter().any(stmt_mutates_container))
                || default_body
                    .as_deref()
                    .is_some_and(|d| d.iter().any(stmt_mutates_container))
        }
        StmtKind::Try {
            try_body,
            catch_body,
            finally_body,
            ..
        } => {
            try_body.iter().any(stmt_mutates_container)
                || catch_body
                    .as_deref()
                    .is_some_and(|b| b.iter().any(stmt_mutates_container))
                || finally_body
                    .as_deref()
                    .is_some_and(|b| b.iter().any(stmt_mutates_container))
        }
        _ => false,
    }
}

fn hoist_stmts(
    local_tys: &[ValType],
    stmts: &mut [Stmt],
    active: &mut HashSet<LocalId>,
    safe_callees: &HashSet<crate::ir::FuncId>,
) {
    for stmt in stmts {
        match &mut stmt.kind {
            StmtKind::Block { body, .. } => hoist_stmts(local_tys, body, active, safe_callees),
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                hoist_stmts(local_tys, then_body, active, safe_callees);
                if let Some(eb) = else_body {
                    hoist_stmts(local_tys, eb, active, safe_callees);
                }
            }
            StmtKind::Loop {
                cond,
                update,
                body,
                hoisted_containers,
                hoisted_objects,
                dense_axpy,
                ..
            } => {
                let candidates = find_hoistable_containers(
                    local_tys,
                    cond.as_ref(),
                    body,
                    update.as_deref(),
                    active,
                    safe_callees,
                );
                *hoisted_containers = candidates.clone();
                *hoisted_objects =
                    find_hoistable_objects(local_tys, cond.as_ref(), body, update.as_deref());
                for c in &candidates {
                    active.insert(c.local);
                }
                *dense_axpy =
                    detect_dense_axpy(local_tys, cond.as_ref(), update.as_deref(), body, active);
                hoist_stmts(local_tys, body, active, safe_callees);
                if let Some(u) = update {
                    hoist_stmts(local_tys, u, active, safe_callees);
                }
                for c in &candidates {
                    active.remove(&c.local);
                }
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for case in cases {
                    hoist_stmts(local_tys, &mut case.body, active, safe_callees);
                }
                if let Some(def) = default_body {
                    hoist_stmts(local_tys, def, active, safe_callees);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                hoist_stmts(local_tys, try_body, active, safe_callees);
                if let Some(cb) = catch_body {
                    hoist_stmts(local_tys, cb, active, safe_callees);
                }
                if let Some(fb) = finally_body {
                    hoist_stmts(local_tys, fb, active, safe_callees);
                }
            }
            _ => {}
        }
    }
}

fn expr_may_mutate_containers(e: &Expr, safe_callees: &HashSet<crate::ir::FuncId>) -> bool {
    match &e.kind {
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            is_new: false,
            known_callee: Some(fid),
            ..
        } if safe_callees.contains(fid) => {
            expr_may_mutate_containers(callee, safe_callees)
                || this_arg
                    .as_deref()
                    .is_some_and(|t| expr_may_mutate_containers(t, safe_callees))
                || args
                    .iter()
                    .any(|a| expr_may_mutate_containers(a, safe_callees))
        }
        ExprKind::CallDirect { func, args, .. } if safe_callees.contains(func) => args
            .iter()
            .any(|a| expr_may_mutate_containers(a, safe_callees)),
        ExprKind::Binary { op, lhs, rhs, .. } => {
            (op.may_call()
                && !matches!(
                    op,
                    BinOp::JsAdd
                        | BinOp::JsEq
                        | BinOp::JsLt
                        | BinOp::JsLe
                        | BinOp::JsGt
                        | BinOp::JsGe
                ))
                || expr_may_mutate_containers(lhs, safe_callees)
                || expr_may_mutate_containers(rhs, safe_callees)
        }
        ExprKind::Unary { op, arg, .. } => {
            (op.may_call() && !matches!(op, UnOp::JsToNumber | UnOp::JsTruthy))
                || expr_may_mutate_containers(arg, safe_callees)
        }
        ExprKind::Convert { arg, .. } | ExprKind::LenGet { container: arg } => {
            expr_may_mutate_containers(arg, safe_callees)
        }
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_may_mutate_containers(cond, safe_callees)
                || expr_may_mutate_containers(then_expr, safe_callees)
                || expr_may_mutate_containers(else_expr, safe_callees)
        }
        ExprKind::Logical { lhs, rhs, .. } => {
            expr_may_mutate_containers(lhs, safe_callees)
                || expr_may_mutate_containers(rhs, safe_callees)
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            expr_may_mutate_containers(container, safe_callees)
                || expr_may_mutate_containers(index, safe_callees)
        }
        ExprKind::PropGet { object, key, .. } => {
            expr_may_mutate_containers(object, safe_callees)
                || matches!(key, PropKey::Computed(k) if expr_may_mutate_containers(k, safe_callees))
        }
        ExprKind::Const(_)
        | ExprKind::Local(_)
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::This => false,
        _ => true,
    }
}

fn stmt_may_mutate_containers(s: &Stmt, safe_callees: &HashSet<crate::ir::FuncId>) -> bool {
    match &s.kind {
        StmtKind::Expr(e)
        | StmtKind::AssignLocal { value: e, .. }
        | StmtKind::AssignGlobal { value: e, .. }
        | StmtKind::AssignUpvalue { value: e, .. }
        | StmtKind::Throw { value: e, .. } => expr_may_mutate_containers(e, safe_callees),
        StmtKind::Return { value } => value
            .as_ref()
            .is_some_and(|v| expr_may_mutate_containers(v, safe_callees)),
        StmtKind::ElemSet {
            container,
            index,
            value,
            ..
        } => {
            expr_may_mutate_containers(container, safe_callees)
                || expr_may_mutate_containers(index, safe_callees)
                || expr_may_mutate_containers(value, safe_callees)
        }
        StmtKind::PropSet {
            object, key, value, ..
        } => {
            expr_may_mutate_containers(object, safe_callees)
                || matches!(key, PropKey::Computed(k) if expr_may_mutate_containers(k, safe_callees))
                || expr_may_mutate_containers(value, safe_callees)
        }
        StmtKind::Block { body, .. } => body
            .iter()
            .any(|x| stmt_may_mutate_containers(x, safe_callees)),
        StmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_may_mutate_containers(cond, safe_callees)
                || then_body
                    .iter()
                    .any(|x| stmt_may_mutate_containers(x, safe_callees))
                || else_body.as_deref().is_some_and(|eb| {
                    eb.iter()
                        .any(|x| stmt_may_mutate_containers(x, safe_callees))
                })
        }
        StmtKind::Loop {
            cond, update, body, ..
        } => {
            cond.as_ref()
                .is_some_and(|c| expr_may_mutate_containers(c, safe_callees))
                || body
                    .iter()
                    .any(|x| stmt_may_mutate_containers(x, safe_callees))
                || update.as_deref().is_some_and(|u| {
                    u.iter()
                        .any(|x| stmt_may_mutate_containers(x, safe_callees))
                })
        }
        StmtKind::Break { .. } | StmtKind::Continue { .. } => false,
        _ => true,
    }
}

fn find_hoistable_containers(
    local_tys: &[ValType],
    cond: Option<&Expr>,
    body: &[Stmt],
    update: Option<&[Stmt]>,
    already_active: &HashSet<LocalId>,
    safe_callees: &HashSet<crate::ir::FuncId>,
) -> Vec<HoistedContainer> {
    let has_call = cond.is_some_and(|c| expr_may_mutate_containers(c, safe_callees))
        || body
            .iter()
            .any(|s| stmt_may_mutate_containers(s, safe_callees))
        || update.is_some_and(|u| {
            u.iter()
                .any(|s| stmt_may_mutate_containers(s, safe_callees))
        });
    if has_call {
        return Vec::new();
    }
    let mut reassigned = HashSet::new();
    let mut containers: Vec<(LocalId, Option<TypedArrayKind>)> = Vec::new();
    let mut seen = HashSet::new();
    if let Some(c) = cond {
        collect_containers_expr(c, &mut containers, &mut seen);
    }
    collect_containers_stmts(body, &mut reassigned, &mut containers, &mut seen);
    if let Some(u) = update {
        collect_containers_stmts(u, &mut reassigned, &mut containers, &mut seen);
    }
    containers
        .into_iter()
        .filter(|(lid, tk)| {
            !already_active.contains(lid)
                && !reassigned.contains(lid)
                && local_tys
                    .get(lid.0 as usize)
                    .is_some_and(|ty| *ty == ValType::JsVal)
                && !matches!(
                    tk,
                    Some(TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64)
                )
        })
        .take(8)
        .map(|(local, typed)| HoistedContainer { local, typed })
        .collect()
}

pub fn expr_may_call(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::CallDirect { .. }
        | ExprKind::CallDynamic { .. }
        | ExprKind::CallAbi { .. }
        | ExprKind::ArrayHoCall { .. }
        | ExprKind::ArrayPush1 { .. }
        | ExprKind::StrCharCodeAt { .. }
        | ExprKind::ArrayFilterMapReduce { .. }
        | ExprKind::ArrayFilterLen { .. }
        | ExprKind::NewObj { .. }
        | ExprKind::NewArray { .. }
        | ExprKind::NewTypedArray { .. }
        | ExprKind::MakeClosure { .. } => true,
        ExprKind::Binary { op, lhs, rhs, .. } => {
            (op.may_call()
                && !matches!(
                    op,
                    BinOp::JsAdd
                        | BinOp::JsEq
                        | BinOp::JsLt
                        | BinOp::JsLe
                        | BinOp::JsGt
                        | BinOp::JsGe
                ))
                || expr_may_call(lhs)
                || expr_may_call(rhs)
        }
        ExprKind::Unary { op, arg, .. } => {
            (op.may_call() && !matches!(op, UnOp::JsToNumber | UnOp::JsTruthy))
                || expr_may_call(arg)
        }
        ExprKind::Convert { arg, .. } | ExprKind::LenGet { container: arg } => expr_may_call(arg),
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => expr_may_call(cond) || expr_may_call(then_expr) || expr_may_call(else_expr),
        ExprKind::Logical { lhs, rhs, .. } => expr_may_call(lhs) || expr_may_call(rhs),
        ExprKind::PropGet { object, key, .. } => {
            expr_may_call(object) || matches!(key, PropKey::Computed(k) if expr_may_call(k))
        }
        ExprKind::ElemGet {
            container, index, ..
        } => expr_may_call(container) || expr_may_call(index),
        ExprKind::RawMemLoad { ptr, offset, .. } => expr_may_call(ptr) || expr_may_call(offset),
        ExprKind::RawMemStore {
            ptr, offset, value, ..
        } => expr_may_call(ptr) || expr_may_call(offset) || expr_may_call(value),
        ExprKind::NumStrLen { value, .. } => expr_may_call(value),
        ExprKind::NumStrCharCodeAt { value, index, .. } => {
            expr_may_call(value) || expr_may_call(index)
        }
        ExprKind::SoaPush { fields, .. } => fields.iter().any(expr_may_call),
        ExprKind::SoaGet { index, .. } => expr_may_call(index),
        ExprKind::SoaReset { .. } | ExprKind::SoaLen { .. } => false,
        ExprKind::Const(_)
        | ExprKind::Local(_)
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::This => false,
    }
}

pub fn stmt_may_call(s: &Stmt) -> bool {
    match &s.kind {
        StmtKind::Expr(e)
        | StmtKind::AssignLocal { value: e, .. }
        | StmtKind::AssignGlobal { value: e, .. }
        | StmtKind::AssignUpvalue { value: e, .. }
        | StmtKind::Throw { value: e, .. } => expr_may_call(e),
        StmtKind::Suspend { .. } => true,
        StmtKind::SoaSet { index, value, .. } => expr_may_call(index) || expr_may_call(value),
        StmtKind::PropSet {
            object, key, value, ..
        } => {
            expr_may_call(object)
                || matches!(key, PropKey::Computed(k) if expr_may_call(k))
                || expr_may_call(value)
        }
        StmtKind::ElemSet {
            container,
            index,
            value,
            ..
        } => expr_may_call(container) || expr_may_call(index) || expr_may_call(value),
        StmtKind::Block { body, .. } => body.iter().any(stmt_may_call),
        StmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_may_call(cond)
                || then_body.iter().any(stmt_may_call)
                || else_body
                    .as_ref()
                    .is_some_and(|eb| eb.iter().any(stmt_may_call))
        }
        StmtKind::Loop {
            cond, update, body, ..
        } => {
            cond.as_ref().is_some_and(expr_may_call)
                || body.iter().any(stmt_may_call)
                || update.as_ref().is_some_and(|u| u.iter().any(stmt_may_call))
        }
        StmtKind::Switch {
            subject,
            cases,
            default_body,
            ..
        } => {
            expr_may_call(subject)
                || cases
                    .iter()
                    .any(|c| expr_may_call(&c.test) || c.body.iter().any(stmt_may_call))
                || default_body
                    .as_ref()
                    .is_some_and(|d| d.iter().any(stmt_may_call))
        }
        StmtKind::Return { value } => value.as_ref().is_some_and(expr_may_call),
        StmtKind::Try { .. } => true,
        StmtKind::Break { .. } | StmtKind::Continue { .. } => false,
    }
}

fn collect_containers_stmts(
    stmts: &[Stmt],
    reassigned: &mut HashSet<LocalId>,
    out: &mut Vec<(LocalId, Option<TypedArrayKind>)>,
    seen: &mut HashSet<LocalId>,
) {
    for s in stmts {
        match &s.kind {
            StmtKind::AssignLocal { local, value } => {
                reassigned.insert(*local);
                collect_containers_expr(value, out, seen);
            }
            StmtKind::Expr(e)
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. } => collect_containers_expr(e, out, seen),
            StmtKind::Suspend {
                value,
                result_local,
                ..
            } => {
                reassigned.insert(*result_local);
                collect_containers_expr(value, out, seen);
            }
            StmtKind::SoaSet { index, value, .. } => {
                collect_containers_expr(index, out, seen);
                collect_containers_expr(value, out, seen);
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                collect_containers_expr(object, out, seen);
                if let PropKey::Computed(k) = key {
                    collect_containers_expr(k, out, seen);
                }
                collect_containers_expr(value, out, seen);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                typed,
                ..
            } => {
                if let ExprKind::Local(lid) = container.kind
                    && seen.insert(lid)
                {
                    out.push((lid, *typed));
                }
                collect_containers_expr(container, out, seen);
                collect_containers_expr(index, out, seen);
                collect_containers_expr(value, out, seen);
            }
            StmtKind::Block { body, .. } => collect_containers_stmts(body, reassigned, out, seen),
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_containers_expr(cond, out, seen);
                collect_containers_stmts(then_body, reassigned, out, seen);
                if let Some(eb) = else_body {
                    collect_containers_stmts(eb, reassigned, out, seen);
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond {
                    collect_containers_expr(c, out, seen);
                }
                collect_containers_stmts(body, reassigned, out, seen);
                if let Some(u) = update {
                    collect_containers_stmts(u, reassigned, out, seen);
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                collect_containers_expr(subject, out, seen);
                for c in cases {
                    collect_containers_expr(&c.test, out, seen);
                    collect_containers_stmts(&c.body, reassigned, out, seen);
                }
                if let Some(d) = default_body {
                    collect_containers_stmts(d, reassigned, out, seen);
                }
            }
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    collect_containers_expr(v, out, seen);
                }
            }
            StmtKind::Try { .. } | StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
        }
    }
}

fn collect_containers_expr(
    e: &Expr,
    out: &mut Vec<(LocalId, Option<TypedArrayKind>)>,
    seen: &mut HashSet<LocalId>,
) {
    match &e.kind {
        ExprKind::ElemGet {
            container,
            index,
            typed,
            ..
        } => {
            if let ExprKind::Local(lid) = container.kind
                && seen.insert(lid)
            {
                out.push((lid, *typed));
            }
            collect_containers_expr(container, out, seen);
            collect_containers_expr(index, out, seen);
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_containers_expr(lhs, out, seen);
            collect_containers_expr(rhs, out, seen);
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::LenGet { container: arg } => collect_containers_expr(arg, out, seen),
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_containers_expr(cond, out, seen);
            collect_containers_expr(then_expr, out, seen);
            collect_containers_expr(else_expr, out, seen);
        }
        ExprKind::Logical { lhs, rhs, .. } => {
            collect_containers_expr(lhs, out, seen);
            collect_containers_expr(rhs, out, seen);
        }
        ExprKind::PropGet { object, key, .. } => {
            collect_containers_expr(object, out, seen);
            if let PropKey::Computed(k) = key {
                collect_containers_expr(k, out, seen);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            collect_containers_expr(callee, out, seen);
            if let Some(t) = this_arg {
                collect_containers_expr(t, out, seen);
            }
            for a in args {
                collect_containers_expr(a, out, seen);
            }
        }
        ExprKind::CallDirect { args, .. } => {
            for a in args {
                collect_containers_expr(a, out, seen);
            }
        }
        _ => {}
    }
}

fn find_hoistable_objects(
    local_tys: &[ValType],
    cond: Option<&Expr>,
    body: &[Stmt],
    update: Option<&[Stmt]>,
) -> Vec<HoistedObject> {
    let has_call = cond.is_some_and(expr_may_call)
        || body.iter().any(stmt_may_call)
        || update.is_some_and(|u| u.iter().any(stmt_may_call));
    if has_call {
        return Vec::new();
    }
    let mut reassigned = HashSet::new();
    let mut objs: HashMap<LocalId, (ShapeDescId, u32)> = HashMap::new();
    let mut conflict = HashSet::new();
    fn walk_expr(
        e: &Expr,
        objs: &mut HashMap<LocalId, (ShapeDescId, u32)>,
        conflict: &mut HashSet<LocalId>,
    ) {
        match &e.kind {
            ExprKind::PropGet {
                object,
                key,
                shape_hint,
                ..
            } => {
                if let Some(hint) = shape_hint
                    && let ExprKind::Local(lid) = object.kind
                {
                    match objs.get_mut(&lid) {
                        None => {
                            objs.insert(lid, (hint.shape, hint.slot + 1));
                        }
                        Some((sh, max_slot)) if *sh == hint.shape => {
                            if hint.slot + 1 > *max_slot {
                                *max_slot = hint.slot + 1;
                            }
                        }
                        Some(_) => {
                            conflict.insert(lid);
                        }
                    }
                }
                walk_expr(object, objs, conflict);
                if let PropKey::Computed(k) = key {
                    walk_expr(k, objs, conflict);
                }
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                walk_expr(lhs, objs, conflict);
                walk_expr(rhs, objs, conflict);
            }
            ExprKind::Unary { arg, .. }
            | ExprKind::Convert { arg, .. }
            | ExprKind::LenGet { container: arg } => walk_expr(arg, objs, conflict),
            ExprKind::Select {
                cond,
                then_expr,
                else_expr,
            } => {
                walk_expr(cond, objs, conflict);
                walk_expr(then_expr, objs, conflict);
                walk_expr(else_expr, objs, conflict);
            }
            ExprKind::Logical { lhs, rhs, .. } => {
                walk_expr(lhs, objs, conflict);
                walk_expr(rhs, objs, conflict);
            }
            ExprKind::ElemGet {
                container, index, ..
            } => {
                walk_expr(container, objs, conflict);
                walk_expr(index, objs, conflict);
            }
            _ => {}
        }
    }
    fn walk_stmts(
        stmts: &[Stmt],
        reassigned: &mut HashSet<LocalId>,
        objs: &mut HashMap<LocalId, (ShapeDescId, u32)>,
        conflict: &mut HashSet<LocalId>,
    ) {
        for s in stmts {
            match &s.kind {
                StmtKind::AssignLocal { local, value } => {
                    reassigned.insert(*local);
                    walk_expr(value, objs, conflict);
                }
                StmtKind::Expr(e)
                | StmtKind::AssignGlobal { value: e, .. }
                | StmtKind::AssignUpvalue { value: e, .. }
                | StmtKind::Throw { value: e, .. } => walk_expr(e, objs, conflict),
                StmtKind::Suspend {
                    value,
                    result_local,
                    ..
                } => {
                    reassigned.insert(*result_local);
                    walk_expr(value, objs, conflict);
                }
                StmtKind::SoaSet { index, value, .. } => {
                    walk_expr(index, objs, conflict);
                    walk_expr(value, objs, conflict);
                }
                StmtKind::PropSet {
                    object,
                    key,
                    value,
                    shape_hint,
                    ..
                } => {
                    if let Some(hint) = shape_hint
                        && let ExprKind::Local(lid) = object.kind
                    {
                        match objs.get_mut(&lid) {
                            None => {
                                objs.insert(lid, (hint.shape, hint.slot + 1));
                            }
                            Some((sh, max_slot)) if *sh == hint.shape => {
                                if hint.slot + 1 > *max_slot {
                                    *max_slot = hint.slot + 1;
                                }
                            }
                            Some(_) => {
                                conflict.insert(lid);
                            }
                        }
                    }
                    walk_expr(object, objs, conflict);
                    if let PropKey::Computed(k) = key {
                        walk_expr(k, objs, conflict);
                    }
                    walk_expr(value, objs, conflict);
                }
                StmtKind::ElemSet {
                    container,
                    index,
                    value,
                    ..
                } => {
                    walk_expr(container, objs, conflict);
                    walk_expr(index, objs, conflict);
                    walk_expr(value, objs, conflict);
                }
                StmtKind::Block { body, .. } => walk_stmts(body, reassigned, objs, conflict),
                StmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    walk_expr(cond, objs, conflict);
                    walk_stmts(then_body, reassigned, objs, conflict);
                    if let Some(eb) = else_body {
                        walk_stmts(eb, reassigned, objs, conflict);
                    }
                }
                StmtKind::Loop {
                    cond, update, body, ..
                } => {
                    if let Some(c) = cond {
                        walk_expr(c, objs, conflict);
                    }
                    walk_stmts(body, reassigned, objs, conflict);
                    if let Some(u) = update {
                        walk_stmts(u, reassigned, objs, conflict);
                    }
                }
                StmtKind::Return { value: Some(v) } => walk_expr(v, objs, conflict),
                _ => {}
            }
        }
    }
    if let Some(c) = cond {
        walk_expr(c, &mut objs, &mut conflict);
    }
    walk_stmts(body, &mut reassigned, &mut objs, &mut conflict);
    if let Some(u) = update {
        walk_stmts(u, &mut reassigned, &mut objs, &mut conflict);
    }
    let mut out: Vec<HoistedObject> = objs
        .into_iter()
        .filter(|(lid, _)| {
            !reassigned.contains(lid)
                && !conflict.contains(lid)
                && local_tys
                    .get(lid.0 as usize)
                    .is_some_and(|ty| *ty == ValType::JsVal)
        })
        .map(|(local, (shape, min_slots))| HoistedObject {
            local,
            shape,
            min_slots,
        })
        .collect();
    out.sort_by_key(|o| o.local.0);
    out.truncate(8);
    out
}

#[allow(dead_code)]
fn _assert_func_ref(_f: &AotFunction) {}

fn unwrap_single_stmt(mut stmts: &[Stmt]) -> Option<&Stmt> {
    loop {
        if stmts.len() != 1 {
            return None;
        }
        match &stmts[0].kind {
            StmtKind::Block { label: None, body } => stmts = body,
            _ => return Some(&stmts[0]),
        }
    }
}

fn is_const_one(e: &Expr) -> bool {
    match e.kind {
        ExprKind::Const(ConstLit::I32(1)) | ExprKind::Const(ConstLit::U32(1)) => true,
        ExprKind::Const(ConstLit::F64(v)) => v == 1.0,
        _ => false,
    }
}

fn detect_dense_axpy(
    local_tys: &[ValType],
    cond: Option<&Expr>,
    update: Option<&[Stmt]>,
    body: &[Stmt],
    active_containers: &HashSet<LocalId>,
) -> Option<DenseAxpyHint> {
    let cond = cond?;
    let update = update?;
    // cond: idx < limit  (with I32Lt or F64Lt)
    let (idx_lid, limit) = match &cond.kind {
        ExprKind::Binary {
            op: BinOp::Lt,
            lhs,
            rhs,
            ..
        } => {
            let ExprKind::Local(idx_lid) = lhs.kind else {
                return None;
            };
            if local_tys.get(idx_lid.0 as usize) != Some(&ValType::I32) {
                return None;
            }
            if !rhs.fx.is_pure() {
                return None;
            }
            (idx_lid, rhs.clone())
        }
        _ => return None,
    };
    // update: idx = idx + 1
    let upd_stmt = unwrap_single_stmt(update)?;
    let StmtKind::AssignLocal {
        local: upd_lid,
        value: upd_val,
    } = &upd_stmt.kind
    else {
        return None;
    };
    if *upd_lid != idx_lid {
        return None;
    }
    match &upd_val.kind {
        ExprKind::Binary {
            op: BinOp::Add,
            lhs,
            rhs,
            ..
        } if matches!(lhs.kind, ExprKind::Local(l) if l == idx_lid) && is_const_one(rhs) => {}
        _ => return None,
    }
    // body: single ElemSet { dst, idx, JsAdd(ElemGet(dst, idx), JsMul/F64Mul(scalar, ElemGet(src, idx))) }
    let body_stmt = unwrap_single_stmt(body)?;
    let StmtKind::ElemSet {
        container,
        index,
        value,
        typed: None,
        ..
    } = &body_stmt.kind
    else {
        return None;
    };
    let ExprKind::Local(dst) = container.kind else {
        return None;
    };
    if !matches!(index.kind, ExprKind::Local(l) if l == idx_lid) {
        return None;
    }
    if !active_containers.contains(&dst) {
        return None;
    }
    fn strip_num_wrap(mut e: &Expr) -> &Expr {
        loop {
            match &e.kind {
                ExprKind::Unary {
                    op: UnOp::JsToNumber,
                    arg,
                    ..
                }
                | ExprKind::Convert {
                    op: ConvertOp::BoxF64 | ConvertOp::UnboxF64,
                    arg,
                } => e = arg,
                _ => return e,
            }
        }
    }
    let ExprKind::Binary {
        op: BinOp::JsAdd | BinOp::Add,
        lhs: add_lhs,
        rhs: add_rhs,
        ..
    } = &strip_num_wrap(value).kind
    else {
        return None;
    };
    // lhs must be ElemGet(dst, idx)
    match &strip_num_wrap(add_lhs).kind {
        ExprKind::ElemGet {
            container: c,
            index: i,
            typed: None,
            ..
        } if matches!(c.kind, ExprKind::Local(l) if l == dst)
            && matches!(i.kind, ExprKind::Local(l) if l == idx_lid) => {}
        _ => return None,
    }
    // rhs must be Mul(Local(scalar), ElemGet(src, idx)) or Mul(ElemGet(src, idx), Local(scalar))
    let ExprKind::Binary {
        op: BinOp::Mul,
        lhs: mul_lhs,
        rhs: mul_rhs,
        ..
    } = &strip_num_wrap(add_rhs).kind
    else {
        return None;
    };
    let mul_lhs = strip_num_wrap(mul_lhs);
    let mul_rhs = strip_num_wrap(mul_rhs);
    let extract_src = |e: &Expr| -> Option<LocalId> {
        match &strip_num_wrap(e).kind {
            ExprKind::ElemGet {
                container: c,
                index: i,
                typed: None,
                ..
            } if matches!(i.kind, ExprKind::Local(l) if l == idx_lid) => {
                if let ExprKind::Local(src) = c.kind {
                    Some(src)
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    let (scalar, src) =
        if let (ExprKind::Local(s), Some(src)) = (&mul_lhs.kind, extract_src(mul_rhs)) {
            (*s, src)
        } else if let (Some(src), ExprKind::Local(s)) = (extract_src(mul_lhs), &mul_rhs.kind) {
            (*s, src)
        } else {
            return None;
        };
    if !active_containers.contains(&src) {
        return None;
    }
    if scalar == idx_lid || scalar == dst || scalar == src {
        return None;
    }
    Some(DenseAxpyHint {
        idx: idx_lid,
        limit,
        dst,
        src,
        scalar,
    })
}
