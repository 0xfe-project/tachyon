//! C formatting and IR query helpers for `CBackend`.

use std::collections::HashSet;
use std::fmt::Write;

use tachyon_frontend::TypedArrayKind;

use crate::ir::{
    BinOp, ConstLit, ConvertOp, Expr, ExprKind, LabelId, LocalId, PropKey, Stmt, StmtKind, UnOp,
    ValType,
};
use crate::module::AotFunction;

pub(super) fn c_type(ty: ValType) -> &'static str {
    match ty {
        ValType::None => "void",
        ValType::I32 => "int32_t",
        ValType::U32 => "uint32_t",
        ValType::F64 => "double",
        ValType::JsVal => "uint64_t",
        ValType::Ptr => "void *",
    }
}

pub(super) fn c_zero(ty: ValType) -> &'static str {
    match ty {
        ValType::None => "0",
        ValType::I32 => "0",
        ValType::U32 => "0U",
        ValType::F64 => "0.0",
        ValType::JsVal => "TACHYON_VAL_UNDEFINED",
        ValType::Ptr => "NULL",
    }
}

pub(super) fn fmt_c_f64(v: f64) -> String {
    if v.is_nan() {
        "((double)NAN)".to_owned()
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            "((double)INFINITY)".to_owned()
        } else {
            "(-((double)INFINITY))".to_owned()
        }
    } else if v == 0.0 && v.is_sign_negative() {
        "(-0.0)".to_owned()
    } else {
        let s = format!("{v:.17e}");
        format!("({s})")
    }
}

pub(super) fn escape_c_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() + 8);
    for &b in bytes {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x20..=0x7E => out.push(b as char),
            _ => {
                // Split hex escape with string literal concatenation so following hex digits are not eaten.
                let _ = write!(out, "\\x{b:02x}\"\"");
            }
        }
    }
    out
}

pub(super) fn find_target(stack: &[(Option<LabelId>, String)], label: Option<LabelId>) -> Option<String> {
    match label {
        None => stack.last().map(|(_, s)| s.clone()),
        Some(l) => stack
            .iter()
            .rev()
            .find(|(lbl, _)| *lbl == Some(l))
            .map(|(_, s)| s.clone()),
    }
}

pub(super) fn typed_array_ctor_name(kind: TypedArrayKind) -> &'static str {
    match kind {
        TypedArrayKind::Int8 => "Int8Array",
        TypedArrayKind::Uint8 => "Uint8Array",
        TypedArrayKind::Uint8Clamped => "Uint8ClampedArray",
        TypedArrayKind::Int16 => "Int16Array",
        TypedArrayKind::Uint16 => "Uint16Array",
        TypedArrayKind::Int32 => "Int32Array",
        TypedArrayKind::Uint32 => "Uint32Array",
        TypedArrayKind::Float32 => "Float32Array",
        TypedArrayKind::Float64 => "Float64Array",
        TypedArrayKind::BigInt64 => "BigInt64Array",
        TypedArrayKind::BigUint64 => "BigUint64Array",
    }
}

pub(super) fn typed_array_val_type(kind: TypedArrayKind) -> ValType {
    match kind {
        TypedArrayKind::Int8
        | TypedArrayKind::Uint8
        | TypedArrayKind::Uint8Clamped
        | TypedArrayKind::Int16
        | TypedArrayKind::Uint16
        | TypedArrayKind::Int32 => ValType::I32,
        TypedArrayKind::Uint32 => ValType::U32,
        TypedArrayKind::Float32 | TypedArrayKind::Float64 => ValType::F64,
        TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => ValType::JsVal,
    }
}

/// Finds `JsVal` local containers (dense Arrays or TypedArrays) accessed via `ElemGet` / `ElemSet`
/// inside a loop that contains no calls and does not reassign those locals, enabling fast/slow
/// dual-body loop buffer hoisting.
pub(super) fn find_hoistable_containers(
    func: &AotFunction,
    cond: Option<&Expr>,
    body: &[Stmt],
    update: Option<&[Stmt]>,
) -> Vec<(LocalId, Option<TypedArrayKind>)> {
    // If the loop body or condition may call into JS/runtime (which could resize or detach buffers),
    // skip hoisting.
    let has_call = cond.is_some_and(expr_may_call)
        || body.iter().any(stmt_may_call)
        || update.is_some_and(|u| u.iter().any(stmt_may_call));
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
            !reassigned.contains(lid)
                && func
                    .locals
                    .get(lid.0 as usize)
                    .is_some_and(|l| l.ty == ValType::JsVal)
                && !matches!(
                    tk,
                    Some(TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64)
                )
        })
        .take(8)
        .collect()
}

pub(super) fn expr_may_call(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::CallDirect { .. }
        | ExprKind::CallDynamic { .. }
        | ExprKind::CallAbi { .. }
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
            (op.may_call() && !matches!(op, UnOp::JsToNumber)) || expr_may_call(arg)
        }
        ExprKind::Convert { arg, .. } => expr_may_call(arg),
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => expr_may_call(cond) || expr_may_call(then_expr) || expr_may_call(else_expr),
        ExprKind::PropGet { object, key, .. } => {
            expr_may_call(object) || matches!(key, PropKey::Computed(k) if expr_may_call(k))
        }
        ExprKind::ElemGet {
            container, index, ..
        } => expr_may_call(container) || expr_may_call(index),
        ExprKind::LenGet { container } => expr_may_call(container),
        _ => false,
    }
}

pub(super) fn stmt_may_call(s: &Stmt) -> bool {
    match &s.kind {
        StmtKind::Expr(e)
        | StmtKind::AssignLocal { value: e, .. }
        | StmtKind::AssignUpvalue { value: e, .. } => expr_may_call(e),
        StmtKind::AssignGlobal { .. } | StmtKind::Throw { .. } | StmtKind::Try { .. } => true,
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
        StmtKind::Break { .. } | StmtKind::Continue { .. } => false,
    }
}

pub(super) fn collect_containers_stmts(
    stmts: &[Stmt],
    reassigned: &mut HashSet<LocalId>,
    out: &mut Vec<(LocalId, Option<TypedArrayKind>)>,
    seen: &mut HashSet<LocalId>,
) {
    for s in stmts {
        match &s.kind {
            StmtKind::Expr(e) | StmtKind::AssignUpvalue { value: e, .. } => {
                collect_containers_expr(e, out, seen);
            }
            StmtKind::AssignLocal { local, value } => {
                reassigned.insert(*local);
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
            _ => {}
        }
    }
}

pub(super) fn collect_containers_expr(
    expr: &Expr,
    out: &mut Vec<(LocalId, Option<TypedArrayKind>)>,
    seen: &mut HashSet<LocalId>,
) {
    match &expr.kind {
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
            collect_containers_expr(index, out, seen);
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_containers_expr(lhs, out, seen);
            collect_containers_expr(rhs, out, seen);
        }
        ExprKind::Unary { arg, .. } | ExprKind::Convert { arg, .. } => {
            collect_containers_expr(arg, out, seen);
        }
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_containers_expr(cond, out, seen);
            collect_containers_expr(then_expr, out, seen);
            collect_containers_expr(else_expr, out, seen);
        }
        ExprKind::PropGet { object, key, .. } => {
            collect_containers_expr(object, out, seen);
            if let PropKey::Computed(k) = key {
                collect_containers_expr(k, out, seen);
            }
        }
        _ => {}
    }
}

pub(super) fn is_bool_expr(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Const(ConstLit::Bool(_)) => true,
        ExprKind::Unary {
            op: UnOp::Not | UnOp::JsTruthy,
            ..
        } => true,
        ExprKind::Binary {
            op:
                BinOp::Eq
                | BinOp::Ne
                | BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::JsEq
                | BinOp::JsStrictEq
                | BinOp::JsLt
                | BinOp::JsLe
                | BinOp::JsGt
                | BinOp::JsGe,
            ..
        } => true,
        ExprKind::Convert {
            op: ConvertOp::UnboxBool,
            ..
        } => true,
        ExprKind::Select {
            then_expr,
            else_expr,
            ..
        } => is_bool_expr(then_expr) && is_bool_expr(else_expr),
        _ => false,
    }
}

pub(super) fn stmts_use_this(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_uses_this)
}

pub(super) fn stmt_uses_this(s: &Stmt) -> bool {
    match &s.kind {
        StmtKind::Expr(e)
        | StmtKind::AssignLocal { value: e, .. }
        | StmtKind::AssignGlobal { value: e, .. }
        | StmtKind::AssignUpvalue { value: e, .. }
        | StmtKind::Throw { value: e, .. } => expr_uses_this(e),
        StmtKind::PropSet {
            object, key, value, ..
        } => {
            expr_uses_this(object)
                || matches!(key, PropKey::Computed(k) if expr_uses_this(k))
                || expr_uses_this(value)
        }
        StmtKind::ElemSet {
            container,
            index,
            value,
            ..
        } => expr_uses_this(container) || expr_uses_this(index) || expr_uses_this(value),
        StmtKind::Block { body, .. } => stmts_use_this(body),
        StmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_uses_this(cond)
                || stmts_use_this(then_body)
                || else_body.as_deref().is_some_and(stmts_use_this)
        }
        StmtKind::Loop {
            cond, update, body, ..
        } => {
            cond.as_ref().is_some_and(expr_uses_this)
                || stmts_use_this(body)
                || update.as_deref().is_some_and(stmts_use_this)
        }
        StmtKind::Switch {
            subject,
            cases,
            default_body,
            ..
        } => {
            expr_uses_this(subject)
                || cases
                    .iter()
                    .any(|c| expr_uses_this(&c.test) || stmts_use_this(&c.body))
                || default_body.as_deref().is_some_and(stmts_use_this)
        }
        StmtKind::Return { value } => value.as_ref().is_some_and(expr_uses_this),
        StmtKind::Try {
            try_body,
            catch_body,
            finally_body,
            ..
        } => {
            stmts_use_this(try_body)
                || catch_body.as_deref().is_some_and(stmts_use_this)
                || finally_body.as_deref().is_some_and(stmts_use_this)
        }
        StmtKind::Break { .. } | StmtKind::Continue { .. } => false,
    }
}

pub(super) fn expr_uses_this(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::This => true,
        ExprKind::Const(_)
        | ExprKind::Local(_)
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. } => false,
        ExprKind::Binary { lhs, rhs, .. } => expr_uses_this(lhs) || expr_uses_this(rhs),
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. } => expr_uses_this(arg),
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => expr_uses_this(cond) || expr_uses_this(then_expr) || expr_uses_this(else_expr),
        ExprKind::NewObj { values, .. } => values.iter().any(expr_uses_this),
        ExprKind::NewArray { elements, .. } => elements.iter().any(expr_uses_this),
        ExprKind::PropGet { object, key, .. } => {
            expr_uses_this(object) || matches!(key, PropKey::Computed(k) if expr_uses_this(k))
        }
        ExprKind::ElemGet {
            container, index, ..
        } => expr_uses_this(container) || expr_uses_this(index),
        ExprKind::LenGet { container } => expr_uses_this(container),
        ExprKind::CallDirect { args, .. } | ExprKind::CallAbi { args, .. } => {
            args.iter().any(expr_uses_this)
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            expr_uses_this(callee)
                || this_arg.as_deref().is_some_and(expr_uses_this)
                || args.iter().any(expr_uses_this)
        }
        ExprKind::MakeClosure { captures, .. } => captures.iter().any(expr_uses_this),
    }
}

