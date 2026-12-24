//! Build-time constant folding for AOT IR expressions.

use super::expr::{Expr, ExprKind};
use super::types::{BinOp, ConstLit, ConvertOp, UnOp, ValType};

pub(super) fn const_truthiness(expr: &Expr) -> Option<bool> {
    match expr.kind {
        ExprKind::Const(ConstLit::Bool(b)) => Some(b),
        ExprKind::Const(ConstLit::I32(n)) => Some(n != 0),
        ExprKind::Const(ConstLit::U32(n)) => Some(n != 0),
        ExprKind::Const(ConstLit::F64(n)) => Some(n != 0.0 && !n.is_nan()),
        ExprKind::Const(ConstLit::Null | ConstLit::Undefined) => Some(false),
        _ => None,
    }
}

pub(super) fn fold_binary(op: BinOp, operand_ty: ValType, lhs: &Expr, rhs: &Expr) -> Option<Expr> {
    let (ExprKind::Const(a), ExprKind::Const(b)) = (&lhs.kind, &rhs.kind) else {
        return None;
    };
    match (operand_ty, *a, *b) {
        (ValType::I32, ConstLit::I32(x), ConstLit::I32(y)) => match op {
            BinOp::Add => Some(Expr::const_i32(x.wrapping_add(y))),
            BinOp::Sub => Some(Expr::const_i32(x.wrapping_sub(y))),
            BinOp::Mul => Some(Expr::const_i32(x.wrapping_mul(y))),
            BinOp::Div if y != 0 && !(x == i32::MIN && y == -1) => Some(Expr::const_i32(x / y)),
            BinOp::Rem if y != 0 && !(x == i32::MIN && y == -1) => Some(Expr::const_i32(x % y)),
            BinOp::BitAnd => Some(Expr::const_i32(x & y)),
            BinOp::BitOr => Some(Expr::const_i32(x | y)),
            BinOp::BitXor => Some(Expr::const_i32(x ^ y)),
            BinOp::Shl => Some(Expr::const_i32(x.wrapping_shl((y as u32) & 31))),
            BinOp::Shr => Some(Expr::const_i32(x.wrapping_shr((y as u32) & 31))),
            BinOp::UShr => Some(Expr::const_u32((x as u32).wrapping_shr((y as u32) & 31))),
            BinOp::Eq => Some(Expr::const_i32(i32::from(x == y))),
            BinOp::Ne => Some(Expr::const_i32(i32::from(x != y))),
            BinOp::Lt => Some(Expr::const_i32(i32::from(x < y))),
            BinOp::Le => Some(Expr::const_i32(i32::from(x <= y))),
            BinOp::Gt => Some(Expr::const_i32(i32::from(x > y))),
            BinOp::Ge => Some(Expr::const_i32(i32::from(x >= y))),
            _ => None,
        },
        (ValType::U32, ConstLit::U32(x), ConstLit::U32(y)) => match op {
            BinOp::Add => Some(Expr::const_u32(x.wrapping_add(y))),
            BinOp::Sub => Some(Expr::const_u32(x.wrapping_sub(y))),
            BinOp::Mul => Some(Expr::const_u32(x.wrapping_mul(y))),
            BinOp::Div if y != 0 => Some(Expr::const_u32(x / y)),
            BinOp::Rem if y != 0 => Some(Expr::const_u32(x % y)),
            BinOp::BitAnd => Some(Expr::const_u32(x & y)),
            BinOp::BitOr => Some(Expr::const_u32(x | y)),
            BinOp::BitXor => Some(Expr::const_u32(x ^ y)),
            BinOp::Shl => Some(Expr::const_u32(x.wrapping_shl(y & 31))),
            BinOp::Shr | BinOp::UShr => Some(Expr::const_u32(x.wrapping_shr(y & 31))),
            BinOp::Eq => Some(Expr::const_i32(i32::from(x == y))),
            BinOp::Ne => Some(Expr::const_i32(i32::from(x != y))),
            BinOp::Lt => Some(Expr::const_i32(i32::from(x < y))),
            BinOp::Le => Some(Expr::const_i32(i32::from(x <= y))),
            BinOp::Gt => Some(Expr::const_i32(i32::from(x > y))),
            BinOp::Ge => Some(Expr::const_i32(i32::from(x >= y))),
            _ => None,
        },
        (ValType::F64, ConstLit::F64(x), ConstLit::F64(y)) => match op {
            BinOp::Add => Some(Expr::const_f64(x + y)),
            BinOp::Sub => Some(Expr::const_f64(x - y)),
            BinOp::Mul => Some(Expr::const_f64(x * y)),
            BinOp::Div => Some(Expr::const_f64(x / y)),
            BinOp::Rem => Some(Expr::const_f64(x % y)),
            BinOp::Eq => Some(Expr::const_i32(i32::from(x == y))),
            BinOp::Ne => Some(Expr::const_i32(i32::from(x != y))),
            BinOp::Lt => Some(Expr::const_i32(i32::from(x < y))),
            BinOp::Le => Some(Expr::const_i32(i32::from(x <= y))),
            BinOp::Gt => Some(Expr::const_i32(i32::from(x > y))),
            BinOp::Ge => Some(Expr::const_i32(i32::from(x >= y))),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn fold_unary(op: UnOp, result_ty: ValType, arg: &Expr) -> Option<Expr> {
    let ExprKind::Const(lit) = arg.kind else {
        return None;
    };
    match (op, result_ty, lit) {
        (UnOp::Neg, ValType::I32, ConstLit::I32(x)) if x != i32::MIN => Some(Expr::const_i32(-x)),
        (UnOp::Neg, ValType::F64, ConstLit::F64(x)) => Some(Expr::const_f64(-x)),
        (UnOp::BitNot, ValType::I32, ConstLit::I32(x)) => Some(Expr::const_i32(!x)),
        (UnOp::BitNot, ValType::U32, ConstLit::U32(x)) => Some(Expr::const_u32(!x)),
        (UnOp::Not, _, _) => const_truthiness(arg).map(|b| Expr::const_i32(i32::from(!b))),
        (UnOp::JsTruthy, _, _) => const_truthiness(arg).map(|b| Expr::const_i32(i32::from(b))),
        (UnOp::Abs, ValType::F64, ConstLit::F64(x)) => Some(Expr::const_f64(x.abs())),
        (UnOp::Floor, ValType::F64, ConstLit::F64(x)) => Some(Expr::const_f64(x.floor())),
        (UnOp::Ceil, ValType::F64, ConstLit::F64(x)) => Some(Expr::const_f64(x.ceil())),
        (UnOp::Trunc, ValType::F64, ConstLit::F64(x)) => Some(Expr::const_f64(x.trunc())),
        (UnOp::Round, ValType::F64, ConstLit::F64(x)) => {
            let r = if x.is_nan()
                || x.is_infinite()
                || x == 0.0
                || x.abs() >= 4_503_599_627_370_496.0
            {
                x
            } else if (-0.5..0.0).contains(&x) {
                -0.0
            } else if x > 0.0 && x < 0.5 {
                0.0
            } else {
                (x + 0.5).floor()
            };
            Some(Expr::const_f64(r))
        }
        (UnOp::Sqrt, ValType::F64, ConstLit::F64(x)) => Some(Expr::const_f64(x.sqrt())),
        _ => None,
    }
}

pub(super) fn fold_convert(op: ConvertOp, arg: &Expr) -> Option<Expr> {
    let ExprKind::Const(lit) = arg.kind else {
        return None;
    };
    match (op, lit) {
        (ConvertOp::I32ToF64, ConstLit::I32(x)) => Some(Expr::const_f64(f64::from(x))),
        (ConvertOp::U32ToF64, ConstLit::U32(x)) => Some(Expr::const_f64(f64::from(x))),
        (ConvertOp::I32ToU32, ConstLit::I32(x)) => Some(Expr::const_u32(x as u32)),
        (ConvertOp::U32ToI32, ConstLit::U32(x)) => Some(Expr::const_i32(x as i32)),
        (ConvertOp::F64ToI32, ConstLit::F64(x)) => {
            if !x.is_finite() || x == 0.0 {
                Some(Expr::const_i32(0))
            } else {
                let rem = x.trunc().rem_euclid(4_294_967_296.0);
                Some(Expr::const_i32((rem as u32) as i32))
            }
        }
        (ConvertOp::F64ToU32, ConstLit::F64(x)) => {
            if !x.is_finite() || x == 0.0 {
                Some(Expr::const_u32(0))
            } else {
                let rem = x.trunc().rem_euclid(4_294_967_296.0);
                Some(Expr::const_u32(rem as u32))
            }
        }
        _ => None,
    }
}

