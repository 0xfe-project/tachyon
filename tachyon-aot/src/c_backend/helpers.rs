//! C formatting and IR query helpers for `CBackend`.

use std::fmt::Write;

use tachyon_frontend::TypedArrayKind;

use crate::ir::{
    BinOp, ConstLit, ConvertOp, Expr, ExprKind, LabelId, PropKey, Stmt, StmtKind, UnOp,
    ValType,
};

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
        StmtKind::SoaSet { index, value, .. } => expr_uses_this(index) || expr_uses_this(value),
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
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            expr_uses_this(array)
                || captures.iter().any(expr_uses_this)
                || init.as_deref().is_some_and(expr_uses_this)
        }
        ExprKind::ArrayPush1 { array, value, .. } => expr_uses_this(array) || expr_uses_this(value),
        ExprKind::StrCharCodeAt { string, index, .. } => {
            expr_uses_this(string) || expr_uses_this(index)
        }
        ExprKind::ArrayFilterMapReduce {
            array,
            filter_caps,
            map_caps,
            reduce_caps,
            init,
            ..
        } => {
            expr_uses_this(array)
                || filter_caps.iter().any(expr_uses_this)
                || map_caps.iter().any(expr_uses_this)
                || reduce_caps.iter().any(expr_uses_this)
                || expr_uses_this(init)
        }
        ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => expr_uses_this(array) || filter_caps.iter().any(expr_uses_this),
        ExprKind::RawMemLoad { ptr, offset, .. } => expr_uses_this(ptr) || expr_uses_this(offset),
        ExprKind::RawMemStore {
            ptr, offset, value, ..
        } => expr_uses_this(ptr) || expr_uses_this(offset) || expr_uses_this(value),
        ExprKind::NumStrLen { value, .. } => expr_uses_this(value),
        ExprKind::NumStrCharCodeAt { value, index, .. } => expr_uses_this(value) || expr_uses_this(index),
        ExprKind::SoaPush { fields, .. } => fields.iter().any(expr_uses_this),
        ExprKind::SoaGet { index, .. } => expr_uses_this(index),
        ExprKind::SoaReset { .. } | ExprKind::SoaLen { .. } => false
    }
}

