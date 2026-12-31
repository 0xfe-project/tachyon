//! Type coercion, constant conversion, and AST/IR helper utilities for lowering.

use tachyon_frontend::syntax::AssignmentOperator;
use tachyon_frontend::{BindingMetadata, ConstValue, PrimitiveType, TsTypeHint, TypedArrayKind};

use crate::ir::{BinOp, ConvertOp, Expr, PropKey, Stmt, UnOp, ValType};
use crate::module::FallbackReason;

use super::ModuleLowerer;

pub(super) fn apply_compound_assign(
    op: AssignmentOperator,
    cur: Expr,
    rhs: Expr,
) -> Result<Expr, FallbackReason> {
    if op == AssignmentOperator::Assign {
        return Ok(rhs);
    }
    let both_i32 = cur.ty == ValType::I32 && rhs.ty == ValType::I32;
    let bin_op = match op {
        AssignmentOperator::Addition => {
            if both_i32 {
                return Ok(Expr::binary(BinOp::Add, ValType::I32, cur, rhs));
            } else if cur.ty.is_numeric() && rhs.ty.is_numeric() {
                return Ok(Expr::binary(
                    BinOp::Add,
                    ValType::F64,
                    coerce_expr(cur, ValType::F64),
                    coerce_expr(rhs, ValType::F64),
                ));
            }
            return Ok(Expr::binary(
                BinOp::JsAdd,
                ValType::JsVal,
                coerce_expr(cur, ValType::JsVal),
                coerce_expr(rhs, ValType::JsVal),
            ));
        }
        AssignmentOperator::Subtraction => BinOp::Sub,
        AssignmentOperator::Multiplication => BinOp::Mul,
        AssignmentOperator::Division => BinOp::Div,
        AssignmentOperator::Remainder => BinOp::Rem,
        AssignmentOperator::BitwiseAnd => BinOp::BitAnd,
        AssignmentOperator::BitwiseOR => BinOp::BitOr,
        AssignmentOperator::BitwiseXOR => BinOp::BitXor,
        AssignmentOperator::ShiftLeft => BinOp::Shl,
        AssignmentOperator::ShiftRight => BinOp::Shr,
        AssignmentOperator::ShiftRightZeroFill => BinOp::UShr,
        other => {
            return Err(FallbackReason::UnsupportedExpression(format!(
                "compound assignment {other:?}"
            )));
        }
    };
    match bin_op {
        BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => Ok(Expr::binary(
            bin_op,
            ValType::I32,
            coerce_expr(cur, ValType::I32),
            coerce_expr(rhs, ValType::I32),
        )),
        BinOp::UShr => Ok(Expr::binary(
            BinOp::UShr,
            ValType::U32,
            coerce_expr(cur, ValType::I32),
            coerce_expr(rhs, ValType::I32),
        )),
        BinOp::Sub | BinOp::Mul if both_i32 => Ok(Expr::binary(
            bin_op,
            ValType::F64,
            to_f64_expr(cur),
            to_f64_expr(rhs),
        )),
        _ => Ok(Expr::binary(
            bin_op,
            ValType::F64,
            to_f64_expr(cur),
            to_f64_expr(rhs),
        )),
    }
}

pub(super) fn binding_val_type(meta: &BindingMetadata) -> ValType {
    if let Some(hint) = &meta.ts_type {
        let t = ts_hint_to_val_type(hint);
        if t != ValType::JsVal {
            if t == ValType::F64 && meta.local_type == PrimitiveType::I32 {
                return ValType::I32;
            }
            return t;
        }
    }
    primitive_to_val_type(meta.local_type)
}

pub(super) fn ts_hint_to_val_type(hint: &TsTypeHint) -> ValType {
    match hint {
        TsTypeHint::Number => ValType::F64,
        TsTypeHint::Boolean => ValType::I32,
        _ => ValType::JsVal,
    }
}

pub(super) fn primitive_to_val_type(prim: PrimitiveType) -> ValType {
    match prim {
        PrimitiveType::I32 => ValType::I32,
        PrimitiveType::F64 => ValType::F64,
        PrimitiveType::JsVal => ValType::JsVal,
    }
}

pub(super) fn const_value_to_expr(m: &mut ModuleLowerer<'_>, cv: &ConstValue) -> Expr {
    match cv {
        ConstValue::Number(v) => {
            if is_exact_i32(*v) {
                Expr::const_i32(*v as i32)
            } else {
                Expr::const_f64(*v)
            }
        }
        ConstValue::Boolean(b) => Expr::const_bool(*b),
        ConstValue::String(s) => Expr::const_string(m.module.intern_string(s)),
        ConstValue::Null => Expr::const_null(),
        ConstValue::Undefined => Expr::const_undefined(),
    }
}

pub(super) fn is_exact_i32(v: f64) -> bool {
    v.is_finite() && !(v == 0.0 && v.is_sign_negative()) && (v as i32 as f64) == v
}

pub(super) fn to_f64_expr(expr: Expr) -> Expr {
    match expr.ty {
        ValType::F64 => expr,
        ValType::I32 => Expr::convert(ConvertOp::I32ToF64, expr),
        ValType::U32 => Expr::convert(ConvertOp::U32ToF64, expr),
        _ => Expr::unary(UnOp::JsToNumber, ValType::F64, expr),
    }
}

pub(super) fn coerce_expr(expr: Expr, target: ValType) -> Expr {
    if expr.ty == target || target == ValType::None {
        return expr;
    }
    match (expr.ty, target) {
        (ValType::I32, ValType::F64) => Expr::convert(ConvertOp::I32ToF64, expr),
        (ValType::U32, ValType::F64) => Expr::convert(ConvertOp::U32ToF64, expr),
        (ValType::F64, ValType::I32) => Expr::convert(ConvertOp::F64ToI32, expr),
        (ValType::F64, ValType::U32) => Expr::convert(ConvertOp::F64ToU32, expr),
        (ValType::I32, ValType::U32) => Expr::convert(ConvertOp::I32ToU32, expr),
        (ValType::U32, ValType::I32) => Expr::convert(ConvertOp::U32ToI32, expr),
        (ValType::I32, ValType::JsVal) => {
            if is_bool_ir_expr(&expr) {
                Expr::convert(ConvertOp::BoxBool, expr)
            } else {
                Expr::convert(ConvertOp::BoxI32, expr)
            }
        }
        (ValType::U32, ValType::JsVal) => Expr::convert(ConvertOp::BoxU32, expr),
        (ValType::F64, ValType::JsVal) => Expr::convert(ConvertOp::BoxF64, expr),
        (ValType::JsVal, ValType::I32) => Expr::convert(ConvertOp::UnboxI32, expr),
        (ValType::JsVal, ValType::F64) => Expr::convert(ConvertOp::UnboxF64, expr),
        _ => expr,
    }
}

pub(super) fn typed_array_ctor(name: &str) -> Option<TypedArrayKind> {
    match name {
        "Int8Array" => Some(TypedArrayKind::Int8),
        "Uint8Array" => Some(TypedArrayKind::Uint8),
        "Uint8ClampedArray" => Some(TypedArrayKind::Uint8Clamped),
        "Int16Array" => Some(TypedArrayKind::Int16),
        "Uint16Array" => Some(TypedArrayKind::Uint16),
        "Int32Array" => Some(TypedArrayKind::Int32),
        "Uint32Array" => Some(TypedArrayKind::Uint32),
        "Float32Array" => Some(TypedArrayKind::Float32),
        "Float64Array" => Some(TypedArrayKind::Float64),
        "BigInt64Array" => Some(TypedArrayKind::BigInt64),
        "BigUint64Array" => Some(TypedArrayKind::BigUint64),
        _ => None,
    }
}

pub(super) fn collect_referenced_globals_stmts(
    stmts: &[Stmt],
    strings: &[String],
    out: &mut std::collections::HashSet<String>,
) {
    for s in stmts {
        match &s.kind {
            crate::ir::StmtKind::Expr(e) => collect_referenced_globals_expr(e, strings, out),
            crate::ir::StmtKind::AssignLocal { value, .. }
            | crate::ir::StmtKind::AssignUpvalue { value, .. } => {
                collect_referenced_globals_expr(value, strings, out);
            }
            crate::ir::StmtKind::AssignGlobal { name, value, .. } => {
                if let Some(s) = strings.get(name.0 as usize) {
                    out.insert(s.clone());
                }
                collect_referenced_globals_expr(value, strings, out);
            }
            crate::ir::StmtKind::PropSet {
                object, key, value, ..
            } => {
                collect_referenced_globals_expr(object, strings, out);
                if let PropKey::Computed(k) = key {
                    collect_referenced_globals_expr(k, strings, out);
                }
                collect_referenced_globals_expr(value, strings, out);
            }
            crate::ir::StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                collect_referenced_globals_expr(container, strings, out);
                collect_referenced_globals_expr(index, strings, out);
                collect_referenced_globals_expr(value, strings, out);
            }
            crate::ir::StmtKind::Block { body, .. } => {
                collect_referenced_globals_stmts(body, strings, out);
            }
            crate::ir::StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_referenced_globals_expr(cond, strings, out);
                collect_referenced_globals_stmts(then_body, strings, out);
                if let Some(eb) = else_body {
                    collect_referenced_globals_stmts(eb, strings, out);
                }
            }
            crate::ir::StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond {
                    collect_referenced_globals_expr(c, strings, out);
                }
                collect_referenced_globals_stmts(body, strings, out);
                if let Some(u) = update {
                    collect_referenced_globals_stmts(u, strings, out);
                }
            }
            crate::ir::StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                collect_referenced_globals_expr(subject, strings, out);
                for c in cases {
                    collect_referenced_globals_expr(&c.test, strings, out);
                    collect_referenced_globals_stmts(&c.body, strings, out);
                }
                if let Some(d) = default_body {
                    collect_referenced_globals_stmts(d, strings, out);
                }
            }
            crate::ir::StmtKind::Return { value } => {
                if let Some(v) = value {
                    collect_referenced_globals_expr(v, strings, out);
                }
            }
            crate::ir::StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                collect_referenced_globals_stmts(try_body, strings, out);
                if let Some(cb) = catch_body {
                    collect_referenced_globals_stmts(cb, strings, out);
                }
                if let Some(fb) = finally_body {
                    collect_referenced_globals_stmts(fb, strings, out);
                }
            }
            crate::ir::StmtKind::Throw { value, .. }
            | crate::ir::StmtKind::Suspend { value, .. } => {
                collect_referenced_globals_expr(value, strings, out);
            }
            crate::ir::StmtKind::SoaSet { index, value, .. } => {
                collect_referenced_globals_expr(index, strings, out);
                collect_referenced_globals_expr(value, strings, out);
            }
            crate::ir::StmtKind::Break { .. } | crate::ir::StmtKind::Continue { .. } => {}
        }
    }
}

pub(super) fn collect_referenced_globals_expr(
    expr: &Expr,
    strings: &[String],
    out: &mut std::collections::HashSet<String>,
) {
    match &expr.kind {
        crate::ir::ExprKind::GlobalGet { name } => {
            if let Some(s) = strings.get(name.0 as usize) {
                out.insert(s.clone());
            }
        }
        crate::ir::ExprKind::Binary { lhs, rhs, .. }
        | crate::ir::ExprKind::Logical { lhs, rhs, .. } => {
            collect_referenced_globals_expr(lhs, strings, out);
            collect_referenced_globals_expr(rhs, strings, out);
        }
        crate::ir::ExprKind::Unary { arg, .. }
        | crate::ir::ExprKind::Convert { arg, .. }
        | crate::ir::ExprKind::NewTypedArray { arg, .. } => {
            collect_referenced_globals_expr(arg, strings, out);
        }
        crate::ir::ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_referenced_globals_expr(cond, strings, out);
            collect_referenced_globals_expr(then_expr, strings, out);
            collect_referenced_globals_expr(else_expr, strings, out);
        }
        crate::ir::ExprKind::NewObj { values, .. } => {
            for v in values {
                collect_referenced_globals_expr(v, strings, out);
            }
        }
        crate::ir::ExprKind::NewArray { elements, .. } => {
            for e in elements {
                collect_referenced_globals_expr(e, strings, out);
            }
        }
        crate::ir::ExprKind::PropGet { object, key, .. } => {
            collect_referenced_globals_expr(object, strings, out);
            if let PropKey::Computed(k) = key {
                collect_referenced_globals_expr(k, strings, out);
            }
        }
        crate::ir::ExprKind::ElemGet {
            container, index, ..
        } => {
            collect_referenced_globals_expr(container, strings, out);
            collect_referenced_globals_expr(index, strings, out);
        }
        crate::ir::ExprKind::LenGet { container } => {
            collect_referenced_globals_expr(container, strings, out);
        }
        crate::ir::ExprKind::CallDirect { args, .. }
        | crate::ir::ExprKind::CallAbi { args, .. } => {
            for a in args {
                collect_referenced_globals_expr(a, strings, out);
            }
        }
        crate::ir::ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            collect_referenced_globals_expr(callee, strings, out);
            if let Some(t) = this_arg {
                collect_referenced_globals_expr(t, strings, out);
            }
            for a in args {
                collect_referenced_globals_expr(a, strings, out);
            }
        }
        crate::ir::ExprKind::MakeClosure { captures, .. } => {
            for c in captures {
                collect_referenced_globals_expr(c, strings, out);
            }
        }
        crate::ir::ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            collect_referenced_globals_expr(array, strings, out);
            for c in captures {
                collect_referenced_globals_expr(c, strings, out);
            }
            if let Some(i) = init {
                collect_referenced_globals_expr(i, strings, out);
            }
        }
        crate::ir::ExprKind::ArrayPush1 { array, value, .. } => {
            collect_referenced_globals_expr(array, strings, out);
            collect_referenced_globals_expr(value, strings, out);
        }
        crate::ir::ExprKind::StrCharCodeAt { string, index, .. } => {
            collect_referenced_globals_expr(string, strings, out);
            collect_referenced_globals_expr(index, strings, out);
        }
        crate::ir::ExprKind::ArrayFilterMapReduce {
            array,
            filter_caps,
            map_caps,
            reduce_caps,
            init,
            ..
        } => {
            collect_referenced_globals_expr(array, strings, out);
            for c in filter_caps
                .iter()
                .chain(map_caps.iter())
                .chain(reduce_caps.iter())
            {
                collect_referenced_globals_expr(c, strings, out);
            }
            collect_referenced_globals_expr(init, strings, out);
        }
        crate::ir::ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => {
            collect_referenced_globals_expr(array, strings, out);
            for c in filter_caps {
                collect_referenced_globals_expr(c, strings, out);
            }
        }
        crate::ir::ExprKind::RawMemLoad { ptr, offset, .. } => {
            collect_referenced_globals_expr(ptr, strings, out);
            collect_referenced_globals_expr(offset, strings, out);
        }
        crate::ir::ExprKind::RawMemStore {
            ptr, offset, value, ..
        } => {
            collect_referenced_globals_expr(ptr, strings, out);
            collect_referenced_globals_expr(offset, strings, out);
            collect_referenced_globals_expr(value, strings, out);
        }
        crate::ir::ExprKind::NumStrLen { value, .. } => {
            collect_referenced_globals_expr(value, strings, out);
        }
        crate::ir::ExprKind::NumStrCharCodeAt { value, index, .. } => {
            collect_referenced_globals_expr(value, strings, out);
            collect_referenced_globals_expr(index, strings, out);
        }
        crate::ir::ExprKind::SoaPush { fields, .. } => {
            for f in fields {
                collect_referenced_globals_expr(f, strings, out);
            }
        }
        crate::ir::ExprKind::SoaGet { index, .. } => {
            collect_referenced_globals_expr(index, strings, out);
        }
        crate::ir::ExprKind::SoaReset { .. } | crate::ir::ExprKind::SoaLen { .. } => {}
        _ => {}
    }
}

pub(super) fn is_bool_ir_expr(expr: &Expr) -> bool {
    match &expr.kind {
        crate::ir::ExprKind::Const(crate::ir::ConstLit::Bool(_)) => true,
        crate::ir::ExprKind::Unary {
            op: UnOp::Not | UnOp::JsTruthy,
            ..
        } => true,
        crate::ir::ExprKind::Binary {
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
        crate::ir::ExprKind::Convert {
            op: ConvertOp::UnboxBool,
            ..
        } => true,
        crate::ir::ExprKind::Select {
            then_expr,
            else_expr,
            ..
        } => is_bool_ir_expr(then_expr) && is_bool_ir_expr(else_expr),
        crate::ir::ExprKind::Logical { lhs, rhs, .. } => {
            is_bool_ir_expr(lhs) && is_bool_ir_expr(rhs)
        }
        _ => false,
    }
}

pub(super) fn as_bool_expr(expr: Expr) -> Expr {
    match expr.kind {
        crate::ir::ExprKind::Const(crate::ir::ConstLit::I32(v)) => Expr::const_bool(v != 0),
        _ => expr,
    }
}
