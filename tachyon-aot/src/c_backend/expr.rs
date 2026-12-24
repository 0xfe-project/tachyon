//! Expression, typed-array, and coercion emission for `CEmitter`.

use std::fmt::Write;

use tachyon_frontend::TypedArrayKind;

use crate::ir::{
    BinOp, ConstLit, ConvertOp, Expr, ExprKind, PropKey, RawScalarKind, UnOp, ValType,
};

use super::helpers::{
    c_type, c_zero, fmt_c_f64, is_bool_expr, typed_array_ctor_name, typed_array_val_type,
};
use super::{CBackendError, CEmitter, FnEmitCtx};

impl<'a> CEmitter<'a> {
    pub(super) fn emit_expr(
        &mut self,
        ctx: &mut FnEmitCtx<'a>,
        expr: &Expr,
        indent: usize,
    ) -> Result<String, CBackendError> {
        let pad = "    ".repeat(indent);
        match &expr.kind {
            ExprKind::Const(lit) => match lit {
                ConstLit::I32(v) => {
                    if *v == i32::MIN {
                        Ok("(-2147483647 - 1)".to_owned())
                    } else {
                        Ok(format!("({v})"))
                    }
                }
                ConstLit::U32(v) => Ok(format!("({v}U)")),
                ConstLit::F64(v) => Ok(fmt_c_f64(*v)),
                ConstLit::Bool(b) => Ok(if *b { "1".to_owned() } else { "0".to_owned() }),
                ConstLit::Null => Ok("TACHYON_VAL_NULL".to_owned()),
                ConstLit::Undefined => Ok("TACHYON_VAL_UNDEFINED".to_owned()),
                ConstLit::String(sid) => {
                    writeln!(
                        self.out,
                        "{pad}if (__builtin_expect(tachyon_sval_hv_{0} != (const void *)tachyon_heap_view(cx), 0)) {{",
                        sid.0
                    )?;
                    writeln!(
                        self.out,
                        "{pad}    _st = tachyon_const_string(cx, tachyon_str_{0}, &tachyon_sval_{0});",
                        sid.0
                    )?;
                    self.emit_err_jump(ctx, indent + 1)?;
                    writeln!(
                        self.out,
                        "{pad}    tachyon_sval_hv_{0} = (const void *)tachyon_heap_view(cx);",
                        sid.0
                    )?;
                    writeln!(self.out, "{pad}}}")?;
                    let dst = format!("tachyon_sval_{}", sid.0);
                    ctx.non_heap_temps.insert(dst.clone());
                    Ok(dst)
                }
            },
            ExprKind::Local(lid) => Ok(ctx.local_expr(*lid)),
            ExprKind::This => {
                if let Some(s) = ctx.this_root_slot {
                    Ok(format!("_rslots[{s}]"))
                } else {
                    Ok("_this".to_owned())
                }
            }
            ExprKind::GlobalGet { name } => {
                let dst = self.fresh_tmp("glob");
                writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                let mark = self.emit_root_enter(ctx, None, &[], indent)?;
                writeln!(
                    self.out,
                    "{pad}_st = tachyon_get_global(cx, tachyon_str_{}, &{dst});",
                    name.0
                )?;
                self.emit_root_exit(ctx, mark, indent)?;
                self.emit_err_jump(ctx, indent)?;
                Ok(dst)
            }
            ExprKind::UpvalueGet { slot } => {
                let raw = self.fresh_tmp("upv");
                writeln!(
                    self.out,
                    "{pad}uint64_t {raw} = tachyon_upvalue_get_inline(cx, {slot}U);"
                )?;
                self.emit_coerce(ctx, &raw, ValType::JsVal, expr.ty, indent)
            }
            ExprKind::Binary {
                op,
                lhs,
                rhs,
                safepoint,
            } => {
                let l = self.emit_expr(ctx, lhs, indent)?;
                let saved_t = ctx.active_temp_roots.len();
                if lhs.ty == ValType::JsVal {
                    self.push_temp_root(ctx, &l, indent)?;
                }
                let r = self.emit_expr(ctx, rhs, indent)?;
                self.restore_temp_roots(ctx, saved_t, indent)?;
                let dst = self.fresh_tmp("bin");
                match op {
                    BinOp::JsAdd => {
                        let lb = self.emit_box_jsval(ctx, &l, lhs, indent)?;
                        let rb = self.emit_box_jsval(ctx, &r, rhs, indent)?;
                        writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                        writeln!(
                            self.out,
                            "{pad}if (!tachyon_add_num_fast({lb}, {rb}, &{dst})) {{"
                        )?;
                        let mark = self.emit_root_enter(
                            ctx,
                            *safepoint,
                            &[lb.clone(), rb.clone()],
                            indent + 1,
                        )?;
                        writeln!(
                            self.out,
                            "{pad}    _st = tachyon_add(cx, {lb}, {rb}, &{dst});"
                        )?;
                        self.emit_root_exit(ctx, mark, indent + 1)?;
                        self.emit_err_jump(ctx, indent + 1)?;
                        self.emit_refresh_fast_arrays(ctx, indent + 1)?;
                        writeln!(self.out, "{pad}}}")?;
                        Ok(dst)
                    }
                    BinOp::JsEq => {
                        let lb = self.emit_box_jsval(ctx, &l, lhs, indent)?;
                        let rb = self.emit_box_jsval(ctx, &r, rhs, indent)?;
                        let b = self.fresh_tmp("eq");
                        writeln!(self.out, "{pad}bool {b} = false;")?;
                        writeln!(
                            self.out,
                            "{pad}if (__builtin_expect(!tachyon_eq_num_fast({lb}, {rb}, &{b}), 0)) {{"
                        )?;
                        let mark = self.emit_root_enter(
                            ctx,
                            *safepoint,
                            &[lb.clone(), rb.clone()],
                            indent + 1,
                        )?;
                        writeln!(self.out, "{pad}    _st = tachyon_eq(cx, {lb}, {rb}, &{b});")?;
                        self.emit_root_exit(ctx, mark, indent + 1)?;
                        self.emit_err_jump(ctx, indent + 1)?;
                        self.emit_refresh_fast_arrays(ctx, indent + 1)?;
                        writeln!(self.out, "{pad}}}")?;
                        writeln!(self.out, "{pad}int32_t {dst} = {b} ? 1 : 0;")?;
                        Ok(dst)
                    }
                    BinOp::JsStrictEq => self.emit_strict_eq(ctx, &l, lhs.ty, &r, rhs.ty, indent),
                    BinOp::JsLt | BinOp::JsLe | BinOp::JsGt | BinOp::JsGe => {
                        let lb = self.emit_box_jsval(ctx, &l, lhs, indent)?;
                        let rb = self.emit_box_jsval(ctx, &r, rhs, indent)?;
                        let cmp_op = match op {
                            BinOp::JsLt => "TACHYON_ABI_CMP_OP_LT",
                            BinOp::JsLe => "TACHYON_ABI_CMP_OP_LTE",
                            BinOp::JsGt => "TACHYON_ABI_CMP_OP_GT",
                            BinOp::JsGe => "TACHYON_ABI_CMP_OP_GTE",
                            _ => unreachable!(),
                        };
                        let b = self.fresh_tmp("cmp");
                        writeln!(self.out, "{pad}bool {b} = false;")?;
                        writeln!(
                            self.out,
                            "{pad}if (__builtin_expect(!tachyon_cmp_num_fast({cmp_op}, {lb}, {rb}, &{b}), 0)) {{"
                        )?;
                        let mark = self.emit_root_enter(
                            ctx,
                            *safepoint,
                            &[lb.clone(), rb.clone()],
                            indent + 1,
                        )?;
                        writeln!(
                            self.out,
                            "{pad}    _st = tachyon_cmp(cx, {cmp_op}, {lb}, {rb}, &{b});"
                        )?;
                        self.emit_root_exit(ctx, mark, indent + 1)?;
                        self.emit_err_jump(ctx, indent + 1)?;
                        self.emit_refresh_fast_arrays(ctx, indent + 1)?;
                        writeln!(self.out, "{pad}}}")?;
                        writeln!(self.out, "{pad}int32_t {dst} = {b} ? 1 : 0;")?;
                        Ok(dst)
                    }
                    BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
                    | BinOp::Shl
                    | BinOp::Shr
                    | BinOp::UShr => {
                        let li = self.emit_coerce(ctx, &l, lhs.ty, ValType::I32, indent)?;
                        let ri = self.emit_coerce(ctx, &r, rhs.ty, ValType::I32, indent)?;
                        match op {
                            BinOp::BitAnd => {
                                writeln!(self.out, "{pad}int32_t {dst} = ({li}) & ({ri});")?
                            }
                            BinOp::BitOr => {
                                writeln!(self.out, "{pad}int32_t {dst} = ({li}) | ({ri});")?
                            }
                            BinOp::BitXor => {
                                writeln!(self.out, "{pad}int32_t {dst} = ({li}) ^ ({ri});")?
                            }
                            BinOp::Shl => writeln!(
                                self.out,
                                "{pad}int32_t {dst} = (int32_t)((uint32_t)({li}) << ((uint32_t)({ri}) & 31U));"
                            )?,
                            BinOp::Shr => writeln!(
                                self.out,
                                "{pad}int32_t {dst} = ({li}) >> ((uint32_t)({ri}) & 31U);"
                            )?,
                            BinOp::UShr => writeln!(
                                self.out,
                                "{pad}uint32_t {dst} = ((uint32_t)({li})) >> ((uint32_t)({ri}) & 31U);"
                            )?,
                            _ => unreachable!(),
                        }
                        Ok(dst)
                    }
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        let op_s = match op {
                            BinOp::Eq => "==",
                            BinOp::Ne => "!=",
                            BinOp::Lt => "<",
                            BinOp::Le => "<=",
                            BinOp::Gt => ">",
                            BinOp::Ge => ">=",
                            _ => unreachable!(),
                        };
                        if lhs.ty == ValType::I32 && rhs.ty == ValType::I32 {
                            writeln!(
                                self.out,
                                "{pad}int32_t {dst} = (({l}) {op_s} ({r})) ? 1 : 0;"
                            )?;
                        } else {
                            let lf = self.emit_coerce(ctx, &l, lhs.ty, ValType::F64, indent)?;
                            let rf = self.emit_coerce(ctx, &r, rhs.ty, ValType::F64, indent)?;
                            writeln!(
                                self.out,
                                "{pad}int32_t {dst} = (({lf}) {op_s} ({rf})) ? 1 : 0;"
                            )?;
                        }
                        Ok(dst)
                    }
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem => {
                        if expr.ty == ValType::I32 {
                            let li = self.emit_coerce(ctx, &l, lhs.ty, ValType::I32, indent)?;
                            let ri = self.emit_coerce(ctx, &r, rhs.ty, ValType::I32, indent)?;
                            match op {
                                BinOp::Add => writeln!(
                                    self.out,
                                    "{pad}int32_t {dst} = (int32_t)((uint32_t)({li}) + (uint32_t)({ri}));"
                                )?,
                                BinOp::Sub => writeln!(
                                    self.out,
                                    "{pad}int32_t {dst} = (int32_t)((uint32_t)({li}) - (uint32_t)({ri}));"
                                )?,
                                BinOp::Mul => writeln!(
                                    self.out,
                                    "{pad}int32_t {dst} = (int32_t)((uint32_t)({li}) * (uint32_t)({ri}));"
                                )?,
                                BinOp::Div => writeln!(
                                    self.out,
                                    "{pad}int32_t {dst} = tachyon_to_i32((double)({li}) / (double)({ri}));"
                                )?,
                                BinOp::Rem => writeln!(
                                    self.out,
                                    "{pad}int32_t {dst} = tachyon_to_i32(fmod((double)({li}), (double)({ri})));"
                                )?,
                                _ => unreachable!(),
                            }
                        } else {
                            let lf = self.emit_coerce(ctx, &l, lhs.ty, ValType::F64, indent)?;
                            let rf = self.emit_coerce(ctx, &r, rhs.ty, ValType::F64, indent)?;
                            match op {
                                BinOp::Add => {
                                    writeln!(self.out, "{pad}double {dst} = ({lf}) + ({rf});")?
                                }
                                BinOp::Sub => {
                                    writeln!(self.out, "{pad}double {dst} = ({lf}) - ({rf});")?
                                }
                                BinOp::Mul => {
                                    writeln!(self.out, "{pad}double {dst} = ({lf}) * ({rf});")?
                                }
                                BinOp::Div => {
                                    writeln!(self.out, "{pad}double {dst} = ({lf}) / ({rf});")?
                                }
                                BinOp::Rem => writeln!(
                                    self.out,
                                    "{pad}double {dst} = tachyon_fmod_fast({lf}, {rf});"
                                )?,
                                _ => unreachable!(),
                            }
                        }
                        Ok(dst)
                    }
                }
            }
            ExprKind::Unary { op, arg, safepoint } => {
                let a = self.emit_expr(ctx, arg, indent)?;
                let dst = self.fresh_tmp("un");
                match op {
                    UnOp::Neg => {
                        if expr.ty == ValType::I32 {
                            let ai = self.emit_coerce(ctx, &a, arg.ty, ValType::I32, indent)?;
                            writeln!(
                                self.out,
                                "{pad}int32_t {dst} = (int32_t)(0U - (uint32_t)({ai}));"
                            )?;
                        } else {
                            let af = self.emit_coerce(ctx, &a, arg.ty, ValType::F64, indent)?;
                            writeln!(self.out, "{pad}double {dst} = -({af});")?;
                        }
                        Ok(dst)
                    }
                    UnOp::Not => {
                        let b = self.emit_truthy(ctx, &a, arg.ty, indent)?;
                        writeln!(self.out, "{pad}int32_t {dst} = ({b}) ? 0 : 1;")?;
                        Ok(dst)
                    }
                    UnOp::BitNot => {
                        let ai = self.emit_coerce(ctx, &a, arg.ty, ValType::I32, indent)?;
                        writeln!(self.out, "{pad}int32_t {dst} = ~({ai});")?;
                        Ok(dst)
                    }
                    UnOp::Abs => {
                        let af = self.emit_coerce(ctx, &a, arg.ty, ValType::F64, indent)?;
                        writeln!(self.out, "{pad}double {dst} = fabs({af});")?;
                        Ok(dst)
                    }
                    UnOp::Floor => {
                        let af = self.emit_coerce(ctx, &a, arg.ty, ValType::F64, indent)?;
                        writeln!(self.out, "{pad}double {dst} = floor({af});")?;
                        Ok(dst)
                    }
                    UnOp::Ceil => {
                        let af = self.emit_coerce(ctx, &a, arg.ty, ValType::F64, indent)?;
                        writeln!(self.out, "{pad}double {dst} = ceil({af});")?;
                        Ok(dst)
                    }
                    UnOp::Trunc => {
                        let af = self.emit_coerce(ctx, &a, arg.ty, ValType::F64, indent)?;
                        writeln!(self.out, "{pad}double {dst} = trunc({af});")?;
                        Ok(dst)
                    }
                    UnOp::Round => {
                        let af = self.emit_coerce(ctx, &a, arg.ty, ValType::F64, indent)?;
                        writeln!(self.out, "{pad}double {dst} = tachyon_js_round({af});")?;
                        Ok(dst)
                    }
                    UnOp::Sqrt => {
                        let af = self.emit_coerce(ctx, &a, arg.ty, ValType::F64, indent)?;
                        writeln!(self.out, "{pad}double {dst} = sqrt({af});")?;
                        Ok(dst)
                    }
                    UnOp::JsTruthy => self.emit_truthy(ctx, &a, arg.ty, indent),
                    UnOp::JsTypeof => {
                        let ab = self.emit_coerce(ctx, &a, arg.ty, ValType::JsVal, indent)?;
                        writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                        let mark = self.emit_root_enter(
                            ctx,
                            *safepoint,
                            std::slice::from_ref(&ab),
                            indent,
                        )?;
                        writeln!(self.out, "{pad}_st = tachyon_typeof(cx, {ab}, &{dst});")?;
                        self.emit_root_exit(ctx, mark, indent)?;
                        self.emit_err_jump(ctx, indent)?;
                        Ok(dst)
                    }
                    UnOp::JsToNumber => {
                        if arg.ty.is_numeric() {
                            self.emit_coerce(ctx, &a, arg.ty, ValType::F64, indent)
                        } else {
                            let ab = self.emit_coerce(ctx, &a, arg.ty, ValType::JsVal, indent)?;
                            writeln!(self.out, "{pad}double {dst} = 0.0;")?;
                            writeln!(
                                self.out,
                                "{pad}if (!tachyon_try_unbox_f64({ab}, &{dst})) {{"
                            )?;
                            let mark = self.emit_root_enter(
                                ctx,
                                *safepoint,
                                std::slice::from_ref(&ab),
                                indent + 1,
                            )?;
                            writeln!(
                                self.out,
                                "{pad}    _st = tachyon_to_number(cx, {ab}, &{dst});"
                            )?;
                            self.emit_root_exit(ctx, mark, indent + 1)?;
                            self.emit_err_jump(ctx, indent + 1)?;
                            self.emit_refresh_fast_arrays(ctx, indent + 1)?;
                            writeln!(self.out, "{pad}}}")?;
                            Ok(dst)
                        }
                    }
                }
            }
            ExprKind::Convert { op, arg } => {
                let a = self.emit_expr(ctx, arg, indent)?;
                let dst = self.fresh_tmp("cvt");
                match op {
                    ConvertOp::I32ToF64 => {
                        writeln!(self.out, "{pad}double {dst} = (double)({a});")?
                    }
                    ConvertOp::U32ToF64 => {
                        writeln!(self.out, "{pad}double {dst} = (double)({a});")?
                    }
                    ConvertOp::F64ToI32 => {
                        if arg.ty == ValType::I32 {
                            writeln!(self.out, "{pad}int32_t {dst} = ({a});")?
                        } else {
                            writeln!(self.out, "{pad}int32_t {dst} = tachyon_to_i32({a});")?
                        }
                    }
                    ConvertOp::F64ToU32 => {
                        writeln!(self.out, "{pad}uint32_t {dst} = tachyon_to_u32({a});")?
                    }
                    ConvertOp::I32ToU32 => {
                        writeln!(self.out, "{pad}uint32_t {dst} = (uint32_t)({a});")?
                    }
                    ConvertOp::U32ToI32 => {
                        writeln!(self.out, "{pad}int32_t {dst} = (int32_t)({a});")?
                    }
                    ConvertOp::BoxI32 => {
                        writeln!(self.out, "{pad}uint64_t {dst} = tachyon_box_i32({a});")?
                    }
                    ConvertOp::BoxU32 => {
                        writeln!(self.out, "{pad}uint64_t {dst} = tachyon_box_u32({a});")?
                    }
                    ConvertOp::BoxF64 => {
                        writeln!(self.out, "{pad}uint64_t {dst} = tachyon_box_f64({a});")?
                    }
                    ConvertOp::BoxBool => {
                        writeln!(self.out, "{pad}uint64_t {dst} = tachyon_box_bool({a});")?
                    }
                    ConvertOp::UnboxI32 => match arg.ty {
                        ValType::I32 => writeln!(self.out, "{pad}int32_t {dst} = ({a});")?,
                        ValType::U32 => writeln!(self.out, "{pad}int32_t {dst} = (int32_t)({a});")?,
                        ValType::F64 => writeln!(self.out, "{pad}int32_t {dst} = tachyon_to_i32({a});")?,
                        _ => {
                            writeln!(
                                self.out,
                                "{pad}int32_t {dst} = tachyon_unbox_i32_fast(cx, {a}, &_st);"
                            )?;
                            self.emit_err_jump(ctx, indent)?;
                        }
                    },
                    ConvertOp::UnboxF64 => match arg.ty {
                        ValType::F64 => writeln!(self.out, "{pad}double {dst} = ({a});")?,
                        ValType::I32 | ValType::U32 => {
                            writeln!(self.out, "{pad}double {dst} = (double)({a});")?
                        }
                        _ => {
                            writeln!(
                                self.out,
                                "{pad}double {dst} = tachyon_unbox_f64_fast(cx, {a}, &_st);"
                            )?;
                            self.emit_err_jump(ctx, indent)?;
                        }
                    },
                    ConvertOp::UnboxBool => {
                        writeln!(
                            self.out,
                            "{pad}int32_t {dst} = tachyon_truthy_fast(cx, {a});"
                        )?;
                    }
                }
                Ok(dst)
            }
            ExprKind::Select {
                cond,
                then_expr,
                else_expr,
            } => {
                let cv = self.emit_expr(ctx, cond, indent)?;
                let cb = self.emit_truthy(ctx, &cv, cond.ty, indent)?;
                let dst = self.fresh_tmp("sel");
                if expr.ty != ValType::None {
                    writeln!(
                        self.out,
                        "{pad}{} {dst} = {};",
                        c_type(expr.ty),
                        c_zero(expr.ty)
                    )?;
                }
                writeln!(self.out, "{pad}if ({cb}) {{")?;
                let tv = self.emit_expr(ctx, then_expr, indent + 1)?;
                if expr.ty != ValType::None {
                    let tc = self.emit_coerce(ctx, &tv, then_expr.ty, expr.ty, indent + 1)?;
                    writeln!(self.out, "{pad}    {dst} = {tc};")?;
                }
                writeln!(self.out, "{pad}}} else {{")?;
                let ev = self.emit_expr(ctx, else_expr, indent + 1)?;
                if expr.ty != ValType::None {
                    let ec = self.emit_coerce(ctx, &ev, else_expr.ty, expr.ty, indent + 1)?;
                    writeln!(self.out, "{pad}    {dst} = {ec};")?;
                }
                writeln!(self.out, "{pad}}}")?;
                Ok(dst)
            }
            ExprKind::NewObj {
                shape,
                values,
                safepoint,
            } => {
                let mut vals = Vec::with_capacity(values.len());
                let saved_temps = ctx.active_temp_roots.len();
                for vexpr in values {
                    let v = self.emit_expr(ctx, vexpr, indent)?;
                    let vb = self.emit_box_jsval(ctx, &v, vexpr, indent)?;
                    self.push_temp_root(ctx, &vb, indent)?;
                    vals.push(vb);
                }
                self.restore_temp_roots(ctx, saved_temps, indent)?;
                let dst = self.fresh_tmp("obj");
                writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                let mark = self.emit_root_enter(ctx, *safepoint, &vals, indent)?;
                if vals.is_empty() {
                    writeln!(
                        self.out,
                        "{pad}_st = tachyon_new_object_lit_cached(cx, NULL, NULL, 0U, &tachyon_shape_cache_{0}, &tachyon_shape_epoch_{0}, &{dst});",
                        shape.0
                    )?;
                } else {
                    let arr_var = self.fresh_tmp("ovals");
                    writeln!(
                        self.out,
                        "{pad}uint64_t {arr_var}[{}] = {{ {} }};",
                        vals.len(),
                        vals.join(", ")
                    )?;
                    writeln!(
                        self.out,
                        "{pad}_st = tachyon_new_object_lit_cached(cx, tachyon_shape_keys_{0}, {arr_var}, {1}U, &tachyon_shape_cache_{0}, &tachyon_shape_epoch_{0}, &{dst});",
                        shape.0,
                        vals.len()
                    )?;
                }
                self.emit_root_exit(ctx, mark, indent)?;
                self.emit_err_jump(ctx, indent)?;
                Ok(dst)
            }
            ExprKind::NewArray {
                elements,
                safepoint,
            } => {
                let mut vals = Vec::with_capacity(elements.len());
                let saved_temps = ctx.active_temp_roots.len();
                for eexpr in elements {
                    let v = self.emit_expr(ctx, eexpr, indent)?;
                    let vb = self.emit_box_jsval(ctx, &v, eexpr, indent)?;
                    self.push_temp_root(ctx, &vb, indent)?;
                    vals.push(vb);
                }
                self.restore_temp_roots(ctx, saved_temps, indent)?;
                let dst = self.fresh_tmp("arr");
                writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                let mark = self.emit_root_enter(ctx, *safepoint, &vals, indent)?;
                if vals.is_empty() {
                    writeln!(
                        self.out,
                        "{pad}_st = tachyon_new_array(cx, NULL, 0U, &{dst});"
                    )?;
                } else {
                    let arr_var = self.fresh_tmp("aelems");
                    writeln!(
                        self.out,
                        "{pad}uint64_t {arr_var}[{}] = {{ {} }};",
                        vals.len(),
                        vals.join(", ")
                    )?;
                    writeln!(
                        self.out,
                        "{pad}_st = tachyon_new_array(cx, {arr_var}, {}U, &{dst});",
                        vals.len()
                    )?;
                }
                self.emit_root_exit(ctx, mark, indent)?;
                self.emit_err_jump(ctx, indent)?;
                Ok(dst)
            }
            ExprKind::NewTypedArray {
                kind,
                arg,
                safepoint,
            } => {
                let a = self.emit_expr(ctx, arg, indent)?;
                let ab = self.emit_coerce(ctx, &a, arg.ty, ValType::JsVal, indent)?;
                let ctor_name = typed_array_ctor_name(*kind);
                let ctor_var = self.fresh_tmp("tactor");
                let dst = self.fresh_tmp("ta");
                writeln!(
                    self.out,
                    "{pad}uint64_t {ctor_var} = TACHYON_VAL_UNDEFINED;"
                )?;
                writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                let mark =
                    self.emit_root_enter(ctx, *safepoint, std::slice::from_ref(&ab), indent)?;
                writeln!(
                    self.out,
                    "{pad}_st = tachyon_get_global(cx, TACHYON_ABI_STR(\"{ctor_name}\"), &{ctor_var});"
                )?;
                self.emit_err_jump(ctx, indent)?;
                writeln!(self.out, "{pad}uint64_t {dst}_args[1] = {{ {ab} }};")?;
                writeln!(
                    self.out,
                    "{pad}_st = tachyon_construct(cx, {ctor_var}, {dst}_args, 1U, &{dst});"
                )?;
                self.emit_root_exit(ctx, mark, indent)?;
                self.emit_err_jump(ctx, indent)?;
                Ok(dst)
            }
            ExprKind::PropGet {
                object,
                key,
                shape_hint,
                safepoint,
            } => {
                let obj = self.emit_expr(ctx, object, indent)?;
                let obj_box = self.emit_coerce(ctx, &obj, object.ty, ValType::JsVal, indent)?;
                let dst = self.fresh_tmp("prop");
                writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                match key {
                    PropKey::Named(sid) => {
                        // Mid-end shape guard fast path (or hoisted object slots pointer)
                        if let Some(hint) = shape_hint {
                            let shape_id = hint.shape;
                            let slot_idx = hint.slot;
                            if let ExprKind::Local(lid) = object.kind
                                && let Some(fo) = ctx.fast_objects.get(&lid).cloned()
                                && fo.shape == shape_id
                                && slot_idx < fo.min_slots
                            {
                                writeln!(self.out, "{pad}if (__builtin_expect({} != NULL, 1)) {{", fo.ptr_var)?;
                                writeln!(self.out, "{pad}    {dst} = {}[{slot_idx}U];", fo.ptr_var)?;
                                writeln!(self.out, "{pad}}} else {{")?;
                                let ic_id = self.fresh_ic();
                                writeln!(self.out, "{pad}    static TachyonPropIC _ic_{ic_id} = TACHYON_PROP_IC_INIT;")?;
                                let mark = self.emit_root_enter(ctx, *safepoint, std::slice::from_ref(&obj_box), indent + 1)?;
                                writeln!(self.out, "{pad}    _st = tachyon_prop_get_shared(cx, {obj_box}, tachyon_str_{}, &_ic_{ic_id}, &{dst});", sid.0)?;
                                self.emit_root_exit(ctx, mark, indent + 1)?;
                                self.emit_err_jump(ctx, indent + 1)?;
                                self.emit_refresh_fast_arrays(ctx, indent + 1)?;
                                writeln!(self.out, "{pad}}}")?;
                                return self.emit_coerce(ctx, &dst, ValType::JsVal, expr.ty, indent);
                            }
                            writeln!(
                                self.out,
                                "{pad}if (__builtin_expect(!tachyon_known_slot_get(cx, {obj_box}, tachyon_shape_cache_{0}, tachyon_shape_epoch_{0}, {slot_idx}U, &{dst}), 0)) {{",
                                shape_id.0
                            )?;
                            let ic_id = self.fresh_ic();
                            writeln!(
                                self.out,
                                "{pad}    static TachyonPropIC _ic_{ic_id} = TACHYON_PROP_IC_INIT;"
                            )?;
                            let mark = self.emit_root_enter(
                                ctx,
                                *safepoint,
                                std::slice::from_ref(&obj_box),
                                indent + 1,
                            )?;
                            writeln!(
                                self.out,
                                "{pad}    _st = tachyon_prop_get_shared(cx, {obj_box}, tachyon_str_{}, &_ic_{ic_id}, &{dst});",
                                sid.0
                            )?;
                            self.emit_root_exit(ctx, mark, indent + 1)?;
                            self.emit_err_jump(ctx, indent + 1)?;
                            writeln!(self.out, "{pad}}}")?;
                            return self.emit_coerce(ctx, &dst, ValType::JsVal, expr.ty, indent);
                        }

                        if self.module.strings.get(sid.0 as usize).map(String::as_str) == Some("length") {
                            writeln!(
                                self.out,
                                "{pad}if (__builtin_expect(!tachyon_str_len_fast(cx, {obj_box}, &{dst}), 0)) {{"
                            )?;
                            let ic_id = self.fresh_ic();
                            writeln!(
                                self.out,
                                "{pad}    static TachyonPropIC _ic_{ic_id} = TACHYON_PROP_IC_INIT;"
                            )?;
                            let mark = self.emit_root_enter(
                                ctx,
                                *safepoint,
                                std::slice::from_ref(&obj_box),
                                indent + 1,
                            )?;
                            let helper = if ctx.loop_depth > 0 {
                                "tachyon_prop_get_inline"
                            } else {
                                "tachyon_prop_get_shared"
                            };
                            writeln!(
                                self.out,
                                "{pad}    _st = {helper}(cx, {obj_box}, tachyon_str_{}, &_ic_{ic_id}, &{dst});",
                                sid.0
                            )?;
                            self.emit_root_exit(ctx, mark, indent + 1)?;
                            self.emit_err_jump(ctx, indent + 1)?;
                            writeln!(self.out, "{pad}}}")?;
                            return self.emit_coerce(ctx, &dst, ValType::JsVal, expr.ty, indent);
                        }
                        let ic_id = self.fresh_ic();
                        writeln!(
                            self.out,
                            "{pad}static TachyonPropIC _ic_{ic_id} = TACHYON_PROP_IC_INIT;"
                        )?;
                        let mark = self.emit_root_enter(
                            ctx,
                            *safepoint,
                            std::slice::from_ref(&obj_box),
                            indent,
                        )?;
                        let helper = if ctx.loop_depth > 0 {
                            "tachyon_prop_get_inline"
                        } else {
                            "tachyon_prop_get_shared"
                        };
                        writeln!(
                            self.out,
                            "{pad}_st = {helper}(cx, {obj_box}, tachyon_str_{}, &_ic_{ic_id}, &{dst});",
                            sid.0
                        )?;
                        self.emit_root_exit(ctx, mark, indent)?;
                        self.emit_err_jump(ctx, indent)?;
                    }
                    PropKey::Computed(kexpr) => {
                        let saved_t = ctx.active_temp_roots.len();
                        self.push_temp_root(ctx, &obj_box, indent)?;
                        let k = self.emit_expr(ctx, kexpr, indent)?;
                        self.restore_temp_roots(ctx, saved_t, indent)?;
                        let k_box = self.emit_coerce(ctx, &k, kexpr.ty, ValType::JsVal, indent)?;
                        writeln!(
                            self.out,
                            "{pad}if (__builtin_expect(!tachyon_computed_get_fast(cx, {obj_box}, {k_box}, &{dst}), 0)) {{"
                        )?;
                        let mark = self.emit_root_enter(
                            ctx,
                            *safepoint,
                            &[obj_box.clone(), k_box.clone()],
                            indent + 1,
                        )?;
                        writeln!(
                            self.out,
                            "{pad}    _st = tachyon_get_prop(cx, {obj_box}, {k_box}, &{dst});"
                        )?;
                        self.emit_root_exit(ctx, mark, indent + 1)?;
                        self.emit_err_jump(ctx, indent + 1)?;
                        writeln!(self.out, "{pad}}}")?;
                    }
                }
                self.emit_coerce(ctx, &dst, ValType::JsVal, expr.ty, indent)
            }
            ExprKind::ElemGet {
                container,
                index,
                safepoint,
                ..
            } => {
                // Fast hoisted buffer path inside hot fast-loop
                if let ExprKind::Local(lid) = container.kind
                    && let Some(fb) = ctx.fast_arrays.get(&lid).cloned()
                {
                    let idx_v = self.emit_expr(ctx, index, indent)?;
                    let (idx_i, idx_cond) = if index.ty == ValType::F64 {
                        let tmp_i = self.fresh_tmp("fidx");
                        writeln!(
                            self.out,
                            "{pad}int32_t {tmp_i} = tachyon_index_or_neg({idx_v});"
                        )?;
                        (
                            tmp_i.clone(),
                            format!(
                                "{tmp_i} >= 0 && (double){tmp_i} == ({idx_v}) && (uint32_t){tmp_i} < {}",
                                fb.len_var
                            ),
                        )
                    } else {
                        let tmp_i =
                            self.emit_coerce(ctx, &idx_v, index.ty, ValType::I32, indent)?;
                        (tmp_i.clone(), format!("(uint32_t){tmp_i} < {}", fb.len_var))
                    };
                    let dst = self.fresh_tmp("felem");
                    writeln!(
                        self.out,
                        "{pad}{} {dst} = {};",
                        c_type(expr.ty),
                        c_zero(expr.ty)
                    )?;
                    let pad_inner = "    ".repeat(indent + 1);
                    writeln!(self.out, "{pad}if (__builtin_expect({idx_cond}, 1)) {{")?;
                    match fb.typed {
                        None => {
                            let raw = self.fresh_tmp("fraw");
                            writeln!(
                                self.out,
                                "{pad_inner}uint64_t {raw} = {}[(uint32_t){idx_i}];",
                                fb.ptr_var
                            )?;
                            let c =
                                self.emit_coerce(ctx, &raw, ValType::JsVal, expr.ty, indent + 1)?;
                            writeln!(self.out, "{pad_inner}{dst} = {c};")?;
                        }
                        Some(tk) => {
                            let loaded =
                                self.emit_typed_array_load(&fb.ptr_var, &idx_i, tk, indent + 1)?;
                            let loaded_ty = typed_array_val_type(tk);
                            let c =
                                self.emit_coerce(ctx, &loaded, loaded_ty, expr.ty, indent + 1)?;
                            writeln!(self.out, "{pad_inner}{dst} = {c};")?;
                        }
                    }
                    writeln!(self.out, "{pad}}} else {{")?;
                    let cont_box = ctx.local_expr(lid);
                    let idx_box =
                        self.emit_coerce(ctx, &idx_v, index.ty, ValType::JsVal, indent + 1)?;
                    let raw_fb = self.fresh_tmp("elemfb");
                    writeln!(
                        self.out,
                        "{pad_inner}uint64_t {raw_fb} = TACHYON_VAL_UNDEFINED;"
                    )?;
                    let mark = self.emit_root_enter(
                        ctx,
                        *safepoint,
                        &[cont_box.clone(), idx_box.clone()],
                        indent + 1,
                    )?;
                    writeln!(
                        self.out,
                        "{pad_inner}_st = tachyon_get_elem(cx, {cont_box}, {idx_box}, &{raw_fb});"
                    )?;
                    self.emit_root_exit(ctx, mark, indent + 1)?;
                    self.emit_err_jump(ctx, indent + 1)?;
                    self.emit_refresh_fast_arrays(ctx, indent + 1)?;
                    let c = self.emit_coerce(ctx, &raw_fb, ValType::JsVal, expr.ty, indent + 1)?;
                    writeln!(self.out, "{pad_inner}{dst} = {c};")?;
                    writeln!(self.out, "{pad}}}")?;
                    return Ok(dst);
                }

                let cont = self.emit_expr(ctx, container, indent)?;
                let cont_box =
                    self.emit_coerce(ctx, &cont, container.ty, ValType::JsVal, indent)?;
                let saved_t = ctx.active_temp_roots.len();
                self.push_temp_root(ctx, &cont_box, indent)?;
                let idx = self.emit_expr(ctx, index, indent)?;
                self.restore_temp_roots(ctx, saved_t, indent)?;
                let dst = self.fresh_tmp("elem");
                writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                let fast_ok = if index.ty == ValType::I32 || index.ty == ValType::U32 {
                    format!(
                        "((uint32_t)({idx}) < 0x80000000U && tachyon_elem_get_fast(cx, {cont_box}, (uint32_t)({idx}), &{dst}))"
                    )
                } else if index.ty == ValType::F64 {
                    let fi = self.fresh_tmp("fidx");
                    writeln!(self.out, "{pad}int32_t {fi} = tachyon_index_or_neg({idx});")?;
                    format!(
                        "((double){fi} == ({idx}) && {fi} >= 0 && tachyon_elem_get_fast(cx, {cont_box}, (uint32_t){fi}, &{dst}))"
                    )
                } else {
                    let fi = self.fresh_tmp("fidx");
                    writeln!(
                        self.out,
                        "{pad}int32_t {fi} = ((({idx}) >> 48) == 0xFFF9ULL) ? (int32_t)(uint32_t)({idx}) : -1;"
                    )?;
                    format!(
                        "({fi} >= 0 && tachyon_elem_get_fast(cx, {cont_box}, (uint32_t){fi}, &{dst}))"
                    )
                };
                writeln!(self.out, "{pad}if (__builtin_expect(!{fast_ok}, 0)) {{")?;
                let idx_box = self.emit_coerce(ctx, &idx, index.ty, ValType::JsVal, indent + 1)?;
                let mark = self.emit_root_enter(
                    ctx,
                    *safepoint,
                    &[cont_box.clone(), idx_box.clone()],
                    indent + 1,
                )?;
                writeln!(
                    self.out,
                    "{pad}    _st = tachyon_get_elem(cx, {cont_box}, {idx_box}, &{dst});"
                )?;
                self.emit_root_exit(ctx, mark, indent + 1)?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{pad}}}")?;
                self.emit_coerce(ctx, &dst, ValType::JsVal, expr.ty, indent)
            }
            ExprKind::LenGet { container } => {
                if let ExprKind::Local(lid) = container.kind
                    && let Some(fb) = ctx.fast_arrays.get(&lid).cloned()
                {
                    let dst = self.fresh_tmp("len");
                    let lexpr = ctx.local_expr(lid);
                    writeln!(self.out, "{pad}uint32_t {dst} = 0U;")?;
                    writeln!(
                        self.out,
                        "{pad}if (__builtin_expect({} != NULL, 1)) {{",
                        fb.ptr_var
                    )?;
                    writeln!(self.out, "{pad}    {dst} = {};", fb.len_var)?;
                    writeln!(self.out, "{pad}}} else {{")?;
                    writeln!(
                        self.out,
                        "{pad}    _st = tachyon_len_get(cx, {lexpr}, &{dst});"
                    )?;
                    self.emit_err_jump(ctx, indent + 1)?;
                    writeln!(self.out, "{pad}}}")?;
                    return Ok(dst);
                }
                let cont = self.emit_expr(ctx, container, indent)?;
                let cont_box =
                    self.emit_coerce(ctx, &cont, container.ty, ValType::JsVal, indent)?;
                let dst = self.fresh_tmp("len");
                writeln!(self.out, "{pad}uint32_t {dst} = 0U;")?;
                writeln!(
                    self.out,
                    "{pad}if (__builtin_expect((({cont_box}) >> 48) == 0xFFFBULL && (uint32_t)({cont_box}) < tachyon_heap_view(cx)->objects_len && tachyon_heap_view(cx)->objects_ptr[(uint32_t)({cont_box})].kind == 1U, 1)) {{"
                )?;
                writeln!(
                    self.out,
                    "{pad}    {dst} = tachyon_heap_view(cx)->objects_ptr[(uint32_t)({cont_box})].payload;"
                )?;
                writeln!(self.out, "{pad}}} else {{")?;
                let mark =
                    self.emit_root_enter(ctx, None, std::slice::from_ref(&cont_box), indent + 1)?;
                writeln!(
                    self.out,
                    "{pad}    _st = tachyon_len_get(cx, {cont_box}, &{dst});"
                )?;
                self.emit_root_exit(ctx, mark, indent + 1)?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{pad}}}")?;
                Ok(dst)
            }
            ExprKind::CallDirect {
                func,
                args,
                safepoint,
            } => {
                let target = &self.module.functions[func.0 as usize];
                let mut evaluated = Vec::with_capacity(args.len());
                let mut extra_roots = Vec::new();
                let saved_temps = ctx.active_temp_roots.len();
                for (i, aexpr) in args.iter().enumerate() {
                    let v = self.emit_expr(ctx, aexpr, indent)?;
                    let target_ty = target
                        .params
                        .get(i)
                        .map(|pid| target.locals[pid.0 as usize].ty)
                        .unwrap_or(ValType::JsVal);
                    let c = if target_ty == ValType::JsVal {
                        self.emit_box_jsval(ctx, &v, aexpr, indent)?
                    } else {
                        self.emit_coerce(ctx, &v, aexpr.ty, target_ty, indent)?
                    };
                    if target_ty == ValType::JsVal {
                        self.push_temp_root(ctx, &c, indent)?;
                        extra_roots.push(c.clone());
                    }
                    evaluated.push((c, target_ty));
                }
                self.restore_temp_roots(ctx, saved_temps, indent)?;
                // Pad missing parameters with default zero/undefined values
                for i in evaluated.len()..target.params.len() {
                    let pid = target.params[i];
                    let ty = target.locals[pid.0 as usize].ty;
                    evaluated.push((c_zero(ty).to_owned(), ty));
                }
                let dst = self.fresh_tmp("call");
                if target.return_type != ValType::None {
                    writeln!(
                        self.out,
                        "{pad}{} {dst} = {};",
                        c_type(target.return_type),
                        c_zero(target.return_type)
                    )?;
                }
                let mark = self.emit_root_enter(ctx, *safepoint, &extra_roots, indent)?;
                if target.is_compiled() {
                    write!(
                        self.out,
                        "{pad}_st = tachyon_fn_{}(cx, TACHYON_VAL_UNDEFINED",
                        target.id.0
                    )?;
                    for (arg_v, _) in evaluated.iter().take(target.params.len()) {
                        write!(self.out, ", {arg_v}")?;
                    }
                    if target.return_type != ValType::None {
                        write!(self.out, ", &{dst}")?;
                    }
                    writeln!(self.out, ");")?;
                } else {
                    // Fallback function: look up on global and call via tachyon_call
                    let fname = target.name.as_deref().unwrap_or("");
                    let callee_v = self.fresh_tmp("fbcallee");
                    writeln!(
                        self.out,
                        "{pad}uint64_t {callee_v} = TACHYON_VAL_UNDEFINED;"
                    )?;
                    writeln!(
                        self.out,
                        "{pad}_st = tachyon_get_global(cx, TACHYON_ABI_STR(\"{fname}\"), &{callee_v});"
                    )?;
                    self.emit_err_jump(ctx, indent)?;
                    let mut boxed_args = Vec::new();
                    for (arg_v, ty) in &evaluated {
                        boxed_args.push(self.emit_coerce(
                            ctx,
                            arg_v,
                            *ty,
                            ValType::JsVal,
                            indent,
                        )?);
                    }
                    let raw_res = self.fresh_tmp("fbres");
                    writeln!(self.out, "{pad}uint64_t {raw_res} = TACHYON_VAL_UNDEFINED;")?;
                    if boxed_args.is_empty() {
                        writeln!(
                            self.out,
                            "{pad}_st = tachyon_call(cx, {callee_v}, TACHYON_VAL_UNDEFINED, NULL, 0U, &{raw_res});"
                        )?;
                    } else {
                        let arr_v = self.fresh_tmp("fbargs");
                        writeln!(
                            self.out,
                            "{pad}uint64_t {arr_v}[{}] = {{ {} }};",
                            boxed_args.len(),
                            boxed_args.join(", ")
                        )?;
                        writeln!(
                            self.out,
                            "{pad}_st = tachyon_call(cx, {callee_v}, TACHYON_VAL_UNDEFINED, {arr_v}, {}U, &{raw_res});",
                            boxed_args.len()
                        )?;
                    }
                    self.emit_err_jump(ctx, indent)?;
                    if target.return_type != ValType::None {
                        let c = self.emit_coerce(
                            ctx,
                            &raw_res,
                            ValType::JsVal,
                            target.return_type,
                            indent,
                        )?;
                        writeln!(self.out, "{pad}{dst} = {c};")?;
                    }
                }
                self.emit_root_exit(ctx, mark, indent)?;
                self.emit_err_jump(ctx, indent)?;
                if expr.ty == ValType::None {
                    Ok("0".to_owned())
                } else {
                    self.emit_coerce(ctx, &dst, target.return_type, expr.ty, indent)
                }
            }
            ExprKind::CallDynamic {
                callee,
                this_arg,
                args,
                is_new,
                safepoint,
            } => {
                let mut extra_roots = Vec::new();
                let saved_temps = ctx.active_temp_roots.len();
                let this_box = if let Some(t) = this_arg {
                    let tv = self.emit_expr(ctx, t, indent)?;
                    let tb = self.emit_coerce(ctx, &tv, t.ty, ValType::JsVal, indent)?;
                    self.push_temp_root(ctx, &tb, indent)?;
                    extra_roots.push(tb.clone());
                    tb
                } else {
                    "TACHYON_VAL_UNDEFINED".to_owned()
                };
                let cv = if let ExprKind::PropGet {
                    object,
                    key: PropKey::Named(sid),
                    ..
                } = &callee.kind
                    && this_arg.as_deref() == Some(object.as_ref())
                {
                    let dst = self.fresh_tmp("method");
                    let ic = self.fresh_ic();
                    writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                    writeln!(
                        self.out,
                        "{pad}static TachyonPropIC _ic_{ic} = TACHYON_PROP_IC_INIT;"
                    )?;
                    writeln!(
                        self.out,
                        "{pad}_st = tachyon_prop_get_shared(cx, {this_box}, tachyon_str_{}, &_ic_{ic}, &{dst});",
                        sid.0
                    )?;
                    self.emit_err_jump(ctx, indent)?;
                    dst
                } else {
                    self.emit_expr(ctx, callee, indent)?
                };
                let callee_box = self.emit_coerce(ctx, &cv, callee.ty, ValType::JsVal, indent)?;
                self.push_temp_root(ctx, &callee_box, indent)?;
                extra_roots.push(callee_box.clone());
                let mut boxed_args = Vec::with_capacity(args.len());
                for a in args {
                    let av = self.emit_expr(ctx, a, indent)?;
                    let ab = self.emit_box_jsval(ctx, &av, a, indent)?;
                    self.push_temp_root(ctx, &ab, indent)?;
                    extra_roots.push(ab.clone());
                    boxed_args.push(ab);
                }
                self.restore_temp_roots(ctx, saved_temps, indent)?;
                let dst = self.fresh_tmp("dcall");
                writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                let mark = self.emit_root_enter(ctx, *safepoint, &extra_roots, indent)?;
                if boxed_args.is_empty() {
                    if *is_new {
                        writeln!(
                            self.out,
                            "{pad}_st = tachyon_construct(cx, {callee_box}, NULL, 0U, &{dst});"
                        )?;
                    } else {
                        writeln!(
                            self.out,
                            "{pad}_st = tachyon_call_cached(cx, {callee_box}, {this_box}, NULL, 0U, &{dst});"
                        )?;
                    }
                } else {
                    let arr_v = self.fresh_tmp("cargs");
                    writeln!(
                        self.out,
                        "{pad}uint64_t {arr_v}[{}] = {{ {} }};",
                        boxed_args.len(),
                        boxed_args.join(", ")
                    )?;
                    if *is_new {
                        writeln!(
                            self.out,
                            "{pad}_st = tachyon_construct(cx, {callee_box}, {arr_v}, {}U, &{dst});",
                            boxed_args.len()
                        )?;
                    } else {
                        writeln!(
                            self.out,
                            "{pad}_st = tachyon_call_cached(cx, {callee_box}, {this_box}, {arr_v}, {}U, &{dst});",
                            boxed_args.len()
                        )?;
                    }
                }
                self.emit_root_exit(ctx, mark, indent)?;
                self.emit_err_jump(ctx, indent)?;
                self.emit_coerce(ctx, &dst, ValType::JsVal, expr.ty, indent)
            }
            ExprKind::CallAbi {
                symbol,
                args,
                safepoint,
            } => {
                let sym = &self.module.abi_symbols[symbol.0 as usize];
                let mut vals = Vec::with_capacity(args.len());
                let mut extra_roots = Vec::new();
                for a in args {
                    let v = self.emit_expr(ctx, a, indent)?;
                    if a.ty == ValType::JsVal {
                        extra_roots.push(v.clone());
                    }
                    vals.push(v);
                }
                let dst = self.fresh_tmp("abi");
                let mark = self.emit_root_enter(ctx, *safepoint, &extra_roots, indent)?;
                if sym.return_type == ValType::None {
                    writeln!(self.out, "{pad}{}({});", sym.name, vals.join(", "))?;
                } else {
                    writeln!(
                        self.out,
                        "{pad}{} {dst} = {}({});",
                        c_type(sym.return_type),
                        sym.name,
                        vals.join(", ")
                    )?;
                }
                self.emit_root_exit(ctx, mark, indent)?;
                Ok(dst)
            }
            ExprKind::MakeClosure {
                func,
                captures,
                safepoint,
                ..
            } => {
                let mut cap_vals = Vec::with_capacity(captures.len());
                let saved_temps = ctx.active_temp_roots.len();
                for c in captures {
                    let v = self.emit_expr(ctx, c, indent)?;
                    let vb = self.emit_box_jsval(ctx, &v, c, indent)?;
                    self.push_temp_root(ctx, &vb, indent)?;
                    cap_vals.push(vb);
                }
                self.restore_temp_roots(ctx, saved_temps, indent)?;
                let dst = self.fresh_tmp("clos");
                writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                let mark = self.emit_root_enter(ctx, *safepoint, &cap_vals, indent)?;
                if cap_vals.is_empty() {
                    writeln!(
                        self.out,
                        "{pad}_st = tachyon_make_closure(cx, (const void *)(uintptr_t)tachyon_entry_{}, NULL, 0U, &{dst});",
                        func.0
                    )?;
                } else {
                    let arr_v = self.fresh_tmp("caps");
                    writeln!(
                        self.out,
                        "{pad}uint64_t {arr_v}[{}] = {{ {} }};",
                        cap_vals.len(),
                        cap_vals.join(", ")
                    )?;
                    writeln!(
                        self.out,
                        "{pad}_st = tachyon_make_closure(cx, (const void *)(uintptr_t)tachyon_entry_{}, {arr_v}, {}U, &{dst});",
                        func.0,
                        cap_vals.len()
                    )?;
                }
                self.emit_root_exit(ctx, mark, indent)?;
                self.emit_err_jump(ctx, indent)?;
                Ok(dst)
            }
            ExprKind::StrCharCodeAt {
                string,
                index,
                safepoint,
            } => {
                let saved_temps = ctx.active_temp_roots.len();
                let rv = self.emit_expr(ctx, string, indent)?;
                let rbox = self.emit_coerce(ctx, &rv, string.ty, ValType::JsVal, indent)?;
                self.push_temp_root(ctx, &rbox, indent)?;
                let av = self.emit_expr(ctx, index, indent)?;
                let abox = self.emit_box_jsval(ctx, &av, index, indent)?;
                self.push_temp_root(ctx, &abox, indent)?;
                self.restore_temp_roots(ctx, saved_temps, indent)?;
                let dst = self.fresh_tmp("cc");
                writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                writeln!(
                    self.out,
                    "{pad}if (__builtin_expect(!tachyon_str_char_code_at_fast(cx, {rbox}, {abox}, &{dst}), 0)) {{"
                )?;
                let mark = self.emit_root_enter(
                    ctx,
                    *safepoint,
                    &[rbox.clone(), abox.clone()],
                    indent + 1,
                )?;
                writeln!(
                    self.out,
                    "{pad}    _st = tachyon_str_char_code_at(cx, {rbox}, {abox}, &{dst});"
                )?;
                self.emit_root_exit(ctx, mark, indent + 1)?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{pad}}}")?;
                self.emit_coerce(ctx, &dst, ValType::JsVal, expr.ty, indent)
            }
            ExprKind::ArrayPush1 {
                array,
                value,
                safepoint,
            } => {
                let saved_temps = ctx.active_temp_roots.len();
                let rv = self.emit_expr(ctx, array, indent)?;
                let rbox = self.emit_coerce(ctx, &rv, array.ty, ValType::JsVal, indent)?;
                self.push_temp_root(ctx, &rbox, indent)?;
                let av = self.emit_expr(ctx, value, indent)?;
                let abox = self.emit_box_jsval(ctx, &av, value, indent)?;
                self.push_temp_root(ctx, &abox, indent)?;
                self.restore_temp_roots(ctx, saved_temps, indent)?;
                let dst = self.fresh_tmp("push");
                writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                writeln!(
                    self.out,
                    "{pad}if (__builtin_expect(!tachyon_array_push1_fast(cx, {rbox}, {abox}, &{dst}), 0)) {{"
                )?;
                let mark = self.emit_root_enter(
                    ctx,
                    *safepoint,
                    &[rbox.clone(), abox.clone()],
                    indent + 1,
                )?;
                writeln!(
                    self.out,
                    "{pad}    _st = tachyon_array_push1(cx, {rbox}, {abox}, &{dst});"
                )?;
                self.emit_root_exit(ctx, mark, indent + 1)?;
                self.emit_err_jump(ctx, indent + 1)?;
                self.emit_refresh_fast_arrays(ctx, indent + 1)?;
                writeln!(self.out, "{pad}}}")?;
                self.emit_coerce(ctx, &dst, ValType::JsVal, expr.ty, indent)
            }
            ExprKind::ArrayHoCall {
                array: this_expr,
                method,
                method_name: sid,
                callback: cb_fn_id,
                captures,
                init,
                safepoint: _,
            } => {
                let method_id = method.runtime_id();
                let is_reduce = method.is_reduce();
                let cb_fn = &self.module.functions[cb_fn_id.0 as usize];
                    let saved_temps = ctx.active_temp_roots.len();
                    let rv = self.emit_expr(ctx, this_expr, indent)?;
                    let rbox = self.emit_coerce(ctx, &rv, this_expr.ty, ValType::JsVal, indent)?;
                    self.push_temp_root(ctx, &rbox, indent)?;
                    let mut cap_vals = Vec::with_capacity(captures.len());
                    for c in captures {
                        let cv = self.emit_expr(ctx, c, indent)?;
                        let cb = self.emit_box_jsval(ctx, &cv, c, indent)?;
                        self.push_temp_root(ctx, &cb, indent)?;
                        cap_vals.push(cb);
                    }
                    let init_box = if let Some(init_expr) = init {
                        let iv = self.emit_expr(ctx, init_expr, indent)?;
                        let ib = self.emit_box_jsval(ctx, &iv, init_expr, indent)?;
                        self.push_temp_root(ctx, &ib, indent)?;
                        Some(ib)
                    } else {
                        None
                    };
                    let dst = self.fresh_tmp("hm");
                    writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                    let mbuf = self.fresh_tmp("mbuf");
                    let mlen = self.fresh_tmp("mlen");
                    writeln!(self.out, "{pad}uint64_t *{mbuf} = NULL;")?;
                    writeln!(self.out, "{pad}uint32_t {mlen} = 0U;")?;
                    writeln!(
                        self.out,
                        "{pad}if (__builtin_expect(tachyon_array_method_buf(cx, {rbox}, {method_id}U, &{mbuf}, &{mlen}), 1)) {{"
                    )?;
                    let p1 = "    ".repeat(indent + 1);
                    let p2 = "    ".repeat(indent + 2);
                    // Allocate output array or initialize accumulator
                    let acc_var = self.fresh_tmp("macc");
                    let env_var = self.fresh_tmp("menv");
                    let prev_env = self.fresh_tmp("mprenv");
                    writeln!(
                        self.out,
                        "{p1}uint64_t {acc_var} = {};",
                        init_box.as_deref().unwrap_or("TACHYON_VAL_UNDEFINED")
                    )?;
                    writeln!(self.out, "{p1}uint64_t {env_var} = TACHYON_VAL_UNDEFINED;")?;
                    let inner_saved = ctx.active_temp_roots.len();
                    self.push_temp_root(ctx, &acc_var, indent + 1)?;
                    if method_id == 0 {
                        writeln!(
                            self.out,
                            "{p1}_st = tachyon_new_array(cx, NULL, 0U, &{dst});"
                        )?;
                        self.emit_err_jump(ctx, indent + 1)?;
                    } else if method_id == 1 {
                        writeln!(
                            self.out,
                            "{p1}_st = tachyon_new_array_sized(cx, {mlen}, &{dst});"
                        )?;
                        self.emit_err_jump(ctx, indent + 1)?;
                    }
                    self.push_temp_root(ctx, &dst, indent + 1)?;
                    if !cap_vals.is_empty() {
                        let carr = self.fresh_tmp("mcaps");
                        writeln!(
                            self.out,
                            "{p1}uint64_t {carr}[{}] = {{ {} }};",
                            cap_vals.len(),
                            cap_vals.join(", ")
                        )?;
                        writeln!(
                            self.out,
                            "{p1}_st = tachyon_make_env(cx, {carr}, {}U, &{env_var});",
                            cap_vals.len()
                        )?;
                        self.emit_err_jump(ctx, indent + 1)?;
                        self.push_temp_root(ctx, &env_var, indent + 1)?;
                        writeln!(
                            self.out,
                            "{p1}uint32_t {prev_env} = tachyon_swap_env_raw(cx, (uint32_t){env_var});"
                        )?;
                    } else {
                        writeln!(
                            self.out,
                            "{p1}uint32_t {prev_env} = tachyon_swap_env_raw(cx, 0xFFFFFFFFU);"
                        )?;
                    }
                    let on_error = ctx
                        .catch_targets
                        .last()
                        .map(String::as_str)
                        .unwrap_or("L_fn_err")
                        .to_owned();
                    let mi = self.fresh_tmp("mi");
                    let mel = self.fresh_tmp("mel");
                    writeln!(
                        self.out,
                        "{p1}for (uint32_t {mi} = 0U; {mi} < {mlen}; {mi}++) {{"
                    )?;
                    writeln!(self.out, "{p2}uint64_t {mel} = TACHYON_VAL_UNDEFINED;")?;
                    writeln!(
                        self.out,
                        "{p2}if (__builtin_expect(!tachyon_elem_get_fast(cx, {rbox}, {mi}, &{mel}), 0)) {{"
                    )?;
                    writeln!(
                        self.out,
                        "{p2}    _st = tachyon_get_elem(cx, {rbox}, tachyon_box_u32({mi}), &{mel});"
                    )?;
                    writeln!(
                        self.out,
                        "{p2}    if (_st != TACHYON_ABI_STATUS_OK) {{ tachyon_swap_env_raw(cx, {prev_env}); goto {on_error}; }}"
                    )?;
                    writeln!(self.out, "{p2}}}")?;
                    let loop_saved = ctx.active_temp_roots.len();
                    self.push_temp_root(ctx, &mel, indent + 2)?;
                    // Build callback argument list matching cb_fn's direct C signature
                    let mut cb_args = Vec::with_capacity(cb_fn.params.len());
                    for (pi, &pid) in cb_fn.params.iter().enumerate() {
                        let pty = cb_fn.locals[pid.0 as usize].ty;
                        let raw_arg = if is_reduce {
                            match pi {
                                0 => acc_var.clone(),
                                1 => mel.clone(),
                                2 => format!("tachyon_box_u32({mi})"),
                                3 => rbox.clone(),
                                _ => "TACHYON_VAL_UNDEFINED".to_owned(),
                            }
                        } else {
                            match pi {
                                0 => mel.clone(),
                                1 => format!("tachyon_box_u32({mi})"),
                                2 => rbox.clone(),
                                _ => "TACHYON_VAL_UNDEFINED".to_owned(),
                            }
                        };
                        let coerced =
                            self.emit_coerce(ctx, &raw_arg, ValType::JsVal, pty, indent + 2)?;
                        cb_args.push(coerced);
                    }
                    let cb_ret = self.fresh_tmp("mres");
                    if cb_fn.return_type != ValType::None {
                        writeln!(
                            self.out,
                            "{p2}{} {cb_ret} = {};",
                            c_type(cb_fn.return_type),
                            c_zero(cb_fn.return_type)
                        )?;
                    }
                    write!(
                        self.out,
                        "{p2}_st = tachyon_fn_{}(cx, TACHYON_VAL_UNDEFINED",
                        cb_fn_id.0
                    )?;
                    for a in &cb_args {
                        write!(self.out, ", {a}")?;
                    }
                    if cb_fn.return_type != ValType::None {
                        write!(self.out, ", &{cb_ret}")?;
                    }
                    writeln!(self.out, ");")?;
                    writeln!(
                        self.out,
                        "{p2}if (_st != TACHYON_ABI_STATUS_OK) {{ tachyon_swap_env_raw(cx, {prev_env}); goto {on_error}; }}"
                    )?;
                    if method_id == 0 {
                        // filter
                        let cond_expr = if cb_fn.return_type == ValType::None {
                            "0".to_owned()
                        } else {
                            self.emit_truthy(ctx, &cb_ret, cb_fn.return_type, indent + 2)?
                        };
                        writeln!(self.out, "{p2}if ({cond_expr}) {{")?;
                        writeln!(
                            self.out,
                            "{p2}    if (__builtin_expect(!tachyon_array_push1_fast(cx, {dst}, {mel}, NULL), 0)) {{"
                        )?;
                        writeln!(
                            self.out,
                            "{p2}        _st = tachyon_array_push1(cx, {dst}, {mel}, NULL);"
                        )?;
                        writeln!(
                            self.out,
                            "{p2}        if (_st != TACHYON_ABI_STATUS_OK) {{ tachyon_swap_env_raw(cx, {prev_env}); goto {on_error}; }}"
                        )?;
                        writeln!(self.out, "{p2}    }}")?;
                        writeln!(self.out, "{p2}}}")?;
                    } else if method_id == 1 {
                        // map
                        let mval = if cb_fn.return_type == ValType::None {
                            "TACHYON_VAL_UNDEFINED".to_owned()
                        } else {
                            self.emit_coerce(
                                ctx,
                                &cb_ret,
                                cb_fn.return_type,
                                ValType::JsVal,
                                indent + 2,
                            )?
                        };
                        writeln!(
                            self.out,
                            "{p2}if (__builtin_expect(!tachyon_elem_set_fast(cx, {dst}, {mi}, {mval}), 0)) {{"
                        )?;
                        writeln!(
                            self.out,
                            "{p2}    _st = tachyon_set_elem(cx, {dst}, tachyon_box_u32({mi}), {mval});"
                        )?;
                        writeln!(
                            self.out,
                            "{p2}    if (_st != TACHYON_ABI_STATUS_OK) {{ tachyon_swap_env_raw(cx, {prev_env}); goto {on_error}; }}"
                        )?;
                        writeln!(self.out, "{p2}}}")?;
                    } else if method_id == 2 {
                        // reduce
                        let mval = if cb_fn.return_type == ValType::None {
                            "TACHYON_VAL_UNDEFINED".to_owned()
                        } else {
                            self.emit_coerce(
                                ctx,
                                &cb_ret,
                                cb_fn.return_type,
                                ValType::JsVal,
                                indent + 2,
                            )?
                        };
                        writeln!(self.out, "{p2}{acc_var} = {mval};")?;
                        // Update the shadow root slot holding acc_var!
                        if let Some(acc_slot) =
                            ctx.active_temp_roots.iter().position(|r| r == &acc_var)
                        {
                            writeln!(
                                self.out,
                                "{p2}_rslots[{}] = {acc_var};",
                                ctx.fixed_root_slots + acc_slot
                            )?;
                        }
                    }
                    self.restore_temp_roots(ctx, loop_saved, indent + 2)?;
                    writeln!(self.out, "{p1}}}")?;
                    writeln!(self.out, "{p1}tachyon_swap_env_raw(cx, {prev_env});")?;
                    if method_id == 2 {
                        writeln!(self.out, "{p1}{dst} = {acc_var};")?;
                    }
                    self.restore_temp_roots(ctx, inner_saved, indent + 1)?;
                    writeln!(self.out, "{pad}}} else {{")?;
                    // Fallback path: construct closure, look up method, call generically
                    let fb_fn = self.fresh_tmp("mcb");
                    writeln!(self.out, "{p1}uint64_t {fb_fn} = TACHYON_VAL_UNDEFINED;")?;
                    if cap_vals.is_empty() {
                        writeln!(
                            self.out,
                            "{p1}_st = tachyon_make_closure(cx, (const void *)(uintptr_t)tachyon_entry_{}, NULL, 0U, &{fb_fn});",
                            cb_fn_id.0
                        )?;
                    } else {
                        let carr = self.fresh_tmp("mcaps_fb");
                        writeln!(
                            self.out,
                            "{p1}uint64_t {carr}[{}] = {{ {} }};",
                            cap_vals.len(),
                            cap_vals.join(", ")
                        )?;
                        writeln!(
                            self.out,
                            "{p1}_st = tachyon_make_closure(cx, (const void *)(uintptr_t)tachyon_entry_{}, {carr}, {}U, &{fb_fn});",
                            cb_fn_id.0,
                            cap_vals.len()
                        )?;
                    }
                    self.emit_err_jump(ctx, indent + 1)?;
                    let fb_saved = ctx.active_temp_roots.len();
                    self.push_temp_root(ctx, &fb_fn, indent + 1)?;
                    let fb_prop = self.fresh_tmp("mprop");
                    let fb_ic = self.fresh_ic();
                    writeln!(self.out, "{p1}uint64_t {fb_prop} = TACHYON_VAL_UNDEFINED;")?;
                    writeln!(
                        self.out,
                        "{p1}static TachyonPropIC _ic_{fb_ic} = TACHYON_PROP_IC_INIT;"
                    )?;
                    writeln!(
                        self.out,
                        "{p1}_st = tachyon_prop_get_shared(cx, {rbox}, tachyon_str_{}, &_ic_{fb_ic}, &{fb_prop});",
                        sid.0
                    )?;
                    self.emit_err_jump(ctx, indent + 1)?;
                    self.push_temp_root(ctx, &fb_prop, indent + 1)?;
                    if let Some(ref ib) = init_box {
                        let cargs = self.fresh_tmp("mcargs");
                        writeln!(self.out, "{p1}uint64_t {cargs}[2] = {{ {fb_fn}, {ib} }};")?;
                        writeln!(
                            self.out,
                            "{p1}_st = tachyon_call(cx, {fb_prop}, {rbox}, {cargs}, 2U, &{dst});"
                        )?;
                    } else {
                        let cargs = self.fresh_tmp("mcargs");
                        writeln!(self.out, "{p1}uint64_t {cargs}[1] = {{ {fb_fn} }};")?;
                        writeln!(
                            self.out,
                            "{p1}_st = tachyon_call(cx, {fb_prop}, {rbox}, {cargs}, 1U, &{dst});"
                        )?;
                    }
                    self.restore_temp_roots(ctx, fb_saved, indent + 1)?;
                    self.emit_err_jump(ctx, indent + 1)?;
                    writeln!(self.out, "{pad}}}")?;
                    self.restore_temp_roots(ctx, saved_temps, indent)?;
                    self.emit_refresh_fast_arrays(ctx, indent)?;
                    return self.emit_coerce(ctx, &dst, ValType::JsVal, expr.ty, indent);
            }
            ExprKind::ArrayFilterLen {
                array,
                filter_cb,
                ..
            } => {
                let cb_fn = &self.module.functions[filter_cb.0 as usize];
                let saved_temps = ctx.active_temp_roots.len();
                let rv = self.emit_expr(ctx, array, indent)?;
                let rbox = self.emit_coerce(ctx, &rv, array.ty, ValType::JsVal, indent)?;
                self.push_temp_root(ctx, &rbox, indent)?;
                let dst = self.fresh_tmp("flen_res");
                writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                let mbuf = self.fresh_tmp("fmbuf");
                let mlen = self.fresh_tmp("fmlen");
                writeln!(self.out, "{pad}uint64_t *{mbuf} = NULL;")?;
                writeln!(self.out, "{pad}uint32_t {mlen} = 0U;")?;
                writeln!(
                    self.out,
                    "{pad}if (__builtin_expect(tachyon_array_method_buf(cx, {rbox}, 0U, &{mbuf}, &{mlen}), 1)) {{"
                )?;
                let p1 = "    ".repeat(indent + 1);
                let p2 = "    ".repeat(indent + 2);
                let cnt = self.fresh_tmp("fcnt");
                let prev_env = self.fresh_tmp("fprenv");
                writeln!(self.out, "{p1}uint32_t {cnt} = 0U;")?;
                writeln!(self.out, "{p1}uint32_t {prev_env} = tachyon_swap_env_raw(cx, 0xFFFFFFFFU);")?;
                let on_error = ctx.catch_targets.last().map(String::as_str).unwrap_or("L_fn_err").to_owned();
                let mi = self.fresh_tmp("fi");
                let mel = self.fresh_tmp("fel");
                writeln!(self.out, "{p1}for (uint32_t {mi} = 0U; {mi} < {mlen}; {mi}++) {{")?;
                writeln!(self.out, "{p2}uint64_t {mel} = TACHYON_VAL_UNDEFINED;")?;
                writeln!(self.out, "{p2}if (__builtin_expect(!tachyon_elem_get_fast(cx, {rbox}, {mi}, &{mel}), 0)) {{")?;
                writeln!(self.out, "{p2}    _st = tachyon_get_elem(cx, {rbox}, tachyon_box_u32({mi}), &{mel});")?;
                writeln!(self.out, "{p2}    if (_st != TACHYON_ABI_STATUS_OK) {{ tachyon_swap_env_raw(cx, {prev_env}); goto {on_error}; }}")?;
                writeln!(self.out, "{p2}}}")?;
                let mut cb_args = Vec::with_capacity(cb_fn.params.len());
                for (pi, &pid) in cb_fn.params.iter().enumerate() {
                    let pty = cb_fn.locals[pid.0 as usize].ty;
                    let raw_arg = match pi {
                        0 => mel.clone(),
                        1 => format!("tachyon_box_u32({mi})"),
                        2 => rbox.clone(),
                        _ => "TACHYON_VAL_UNDEFINED".to_owned(),
                    };
                    cb_args.push(self.emit_coerce(ctx, &raw_arg, ValType::JsVal, pty, indent + 2)?);
                }
                let cb_ret = self.fresh_tmp("fres");
                if cb_fn.return_type != ValType::None {
                    writeln!(self.out, "{p2}{} {cb_ret} = {};", c_type(cb_fn.return_type), c_zero(cb_fn.return_type))?;
                }
                write!(self.out, "{p2}_st = tachyon_fn_{}(cx, TACHYON_VAL_UNDEFINED", filter_cb.0)?;
                for a in &cb_args { write!(self.out, ", {a}")?; }
                if cb_fn.return_type != ValType::None { write!(self.out, ", &{cb_ret}")?; }
                writeln!(self.out, ");")?;
                writeln!(self.out, "{p2}if (_st != TACHYON_ABI_STATUS_OK) {{ tachyon_swap_env_raw(cx, {prev_env}); goto {on_error}; }}")?;
                let cond_str = match cb_fn.return_type {
                    ValType::I32 | ValType::U32 => format!("({cb_ret} != 0)"),
                    ValType::F64 => format!("({cb_ret} != 0.0 && !isnan({cb_ret}))"),
                    ValType::JsVal => format!("(tachyon_truthy_fast(cx, {cb_ret}) != 0)"),
                    _ => "false".to_owned(),
                };
                writeln!(self.out, "{p2}if ({cond_str}) {cnt}++;")?;
                writeln!(self.out, "{p1}}}")?;
                writeln!(self.out, "{p1}tachyon_swap_env_raw(cx, {prev_env});")?;
                writeln!(self.out, "{p1}{dst} = tachyon_box_u32({cnt});")?;
                writeln!(self.out, "{pad}}} else {{")?;
                let fb_fn = self.fresh_tmp("ffn");
                let fb_prop = self.fresh_tmp("fprop");
                let fb_arr = self.fresh_tmp("farr");
                let fb_len = self.fresh_tmp("flen_fb");
                let fb_ic = self.fresh_ic();
                writeln!(self.out, "{p1}uint64_t {fb_fn} = TACHYON_VAL_UNDEFINED;")?;
                writeln!(self.out, "{p1}_st = tachyon_make_closure(cx, (const void *)(uintptr_t)tachyon_entry_{}, NULL, 0U, &{fb_fn});", filter_cb.0)?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{p1}uint64_t {fb_prop} = TACHYON_VAL_UNDEFINED;")?;
                writeln!(self.out, "{p1}static TachyonPropIC _ic_{fb_ic} = TACHYON_PROP_IC_INIT;")?;
                writeln!(self.out, "{p1}_st = tachyon_prop_get_shared(cx, {rbox}, TACHYON_ABI_STR(\"filter\"), &_ic_{fb_ic}, &{fb_prop});")?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{p1}uint64_t {fb_arr} = TACHYON_VAL_UNDEFINED;")?;
                writeln!(self.out, "{p1}uint64_t _fa[1] = {{ {fb_fn} }};")?;
                writeln!(self.out, "{p1}_st = tachyon_call(cx, {fb_prop}, {rbox}, _fa, 1U, &{fb_arr});")?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{p1}uint32_t {fb_len} = 0U;")?;
                writeln!(self.out, "{p1}_st = tachyon_len_get(cx, {fb_arr}, &{fb_len});")?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{p1}{dst} = tachyon_box_u32({fb_len});")?;
                writeln!(self.out, "{pad}}}")?;
                self.restore_temp_roots(ctx, saved_temps, indent)?;
                self.emit_refresh_fast_arrays(ctx, indent)?;
                self.emit_coerce(ctx, &dst, ValType::JsVal, expr.ty, indent)
            }
            ExprKind::ArrayFilterMapReduce {
                array,
                filter_cb,
                map_cb,
                reduce_cb,
                init,
                ..
            } => {
                let f_fn = &self.module.functions[filter_cb.0 as usize];
                let m_fn = &self.module.functions[map_cb.0 as usize];
                let r_fn = &self.module.functions[reduce_cb.0 as usize];
                let saved_temps = ctx.active_temp_roots.len();
                let rv = self.emit_expr(ctx, array, indent)?;
                let rbox = self.emit_coerce(ctx, &rv, array.ty, ValType::JsVal, indent)?;
                self.push_temp_root(ctx, &rbox, indent)?;
                let iv = self.emit_expr(ctx, init, indent)?;
                let ibox = self.emit_box_jsval(ctx, &iv, init, indent)?;
                self.push_temp_root(ctx, &ibox, indent)?;
                let dst = self.fresh_tmp("fmr");
                writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                let mbuf = self.fresh_tmp("fmrbuf");
                let mlen = self.fresh_tmp("fmrlen");
                writeln!(self.out, "{pad}uint64_t *{mbuf} = NULL;")?;
                writeln!(self.out, "{pad}uint32_t {mlen} = 0U;")?;
                // Guard that arr is a dense standard Array with unmodified filter/map/reduce on Array.prototype.
                writeln!(
                    self.out,
                    "{pad}if (__builtin_expect(tachyon_array_method_buf(cx, {rbox}, 0U, &{mbuf}, &{mlen}) && tachyon_array_method_buf(cx, {rbox}, 1U, &{mbuf}, &{mlen}) && tachyon_array_method_buf(cx, {rbox}, 2U, &{mbuf}, &{mlen}), 1)) {{"
                )?;
                let p1 = "    ".repeat(indent + 1);
                let p2 = "    ".repeat(indent + 2);
                let p3 = "    ".repeat(indent + 3);
                let acc_var = self.fresh_tmp("fmracc");
                let prev_env = self.fresh_tmp("fmrprenv");
                writeln!(self.out, "{p1}uint64_t {acc_var} = {ibox};")?;
                let inner_saved = ctx.active_temp_roots.len();
                self.push_temp_root(ctx, &acc_var, indent + 1)?;
                writeln!(self.out, "{p1}uint32_t {prev_env} = tachyon_swap_env_raw(cx, 0xFFFFFFFFU);")?;
                let on_error = ctx.catch_targets.last().map(String::as_str).unwrap_or("L_fn_err").to_owned();
                let mi = self.fresh_tmp("fmri");
                let out_idx = self.fresh_tmp("fmroi");
                let mel = self.fresh_tmp("fmrel");
                writeln!(self.out, "{p1}uint32_t {out_idx} = 0U;")?;
                writeln!(self.out, "{p1}for (uint32_t {mi} = 0U; {mi} < {mlen}; {mi}++) {{")?;
                writeln!(self.out, "{p2}uint64_t {mel} = TACHYON_VAL_UNDEFINED;")?;
                writeln!(self.out, "{p2}if (__builtin_expect(!tachyon_elem_get_fast(cx, {rbox}, {mi}, &{mel}), 0)) {{")?;
                writeln!(self.out, "{p2}    _st = tachyon_get_elem(cx, {rbox}, tachyon_box_u32({mi}), &{mel});")?;
                writeln!(self.out, "{p2}    if (_st != TACHYON_ABI_STATUS_OK) {{ tachyon_swap_env_raw(cx, {prev_env}); goto {on_error}; }}")?;
                writeln!(self.out, "{p2}}}")?;
                // 1) filter_cb(el, mi, arr)
                let mut f_args = Vec::with_capacity(f_fn.params.len());
                for (pi, &pid) in f_fn.params.iter().enumerate() {
                    let pty = f_fn.locals[pid.0 as usize].ty;
                    let raw = match pi {
                        0 => mel.clone(),
                        1 => format!("tachyon_box_u32({mi})"),
                        2 => rbox.clone(),
                        _ => "TACHYON_VAL_UNDEFINED".to_owned(),
                    };
                    f_args.push(self.emit_coerce(ctx, &raw, ValType::JsVal, pty, indent + 2)?);
                }
                let f_ret = self.fresh_tmp("fmr_f");
                if f_fn.return_type != ValType::None {
                    writeln!(self.out, "{p2}{} {f_ret} = {};", c_type(f_fn.return_type), c_zero(f_fn.return_type))?;
                }
                write!(self.out, "{p2}_st = tachyon_fn_{}(cx, TACHYON_VAL_UNDEFINED", filter_cb.0)?;
                for a in &f_args { write!(self.out, ", {a}")?; }
                if f_fn.return_type != ValType::None { write!(self.out, ", &{f_ret}")?; }
                writeln!(self.out, ");")?;
                writeln!(self.out, "{p2}if (_st != TACHYON_ABI_STATUS_OK) {{ tachyon_swap_env_raw(cx, {prev_env}); goto {on_error}; }}")?;
                let f_cond = match f_fn.return_type {
                    ValType::I32 | ValType::U32 => format!("({f_ret} != 0)"),
                    ValType::F64 => format!("({f_ret} != 0.0 && !isnan({f_ret}))"),
                    ValType::JsVal => format!("(tachyon_truthy_fast(cx, {f_ret}) != 0)"),
                    _ => "false".to_owned(),
                };
                writeln!(self.out, "{p2}if ({f_cond}) {{")?;
                // 2) map_cb(el, out_idx, arr)
                let mut m_args = Vec::with_capacity(m_fn.params.len());
                for (pi, &pid) in m_fn.params.iter().enumerate() {
                    let pty = m_fn.locals[pid.0 as usize].ty;
                    let raw = match pi {
                        0 => mel.clone(),
                        1 => format!("tachyon_box_u32({out_idx})"),
                        2 => rbox.clone(),
                        _ => "TACHYON_VAL_UNDEFINED".to_owned(),
                    };
                    m_args.push(self.emit_coerce(ctx, &raw, ValType::JsVal, pty, indent + 3)?);
                }
                let m_ret = self.fresh_tmp("fmr_m");
                if m_fn.return_type != ValType::None {
                    writeln!(self.out, "{p3}{} {m_ret} = {};", c_type(m_fn.return_type), c_zero(m_fn.return_type))?;
                }
                write!(self.out, "{p3}_st = tachyon_fn_{}(cx, TACHYON_VAL_UNDEFINED", map_cb.0)?;
                for a in &m_args { write!(self.out, ", {a}")?; }
                if m_fn.return_type != ValType::None { write!(self.out, ", &{m_ret}")?; }
                writeln!(self.out, ");")?;
                writeln!(self.out, "{p3}if (_st != TACHYON_ABI_STATUS_OK) {{ tachyon_swap_env_raw(cx, {prev_env}); goto {on_error}; }}")?;
                let m_boxed = match m_fn.return_type {
                    ValType::JsVal => m_ret.clone(),
                    ValType::I32 => format!("tachyon_box_i32({m_ret})"),
                    ValType::U32 => format!("tachyon_box_u32({m_ret})"),
                    ValType::F64 => format!("tachyon_box_f64({m_ret})"),
                    _ => "TACHYON_VAL_UNDEFINED".to_owned(),
                };
                // 3) reduce_cb(acc, mapped, out_idx, arr)
                let mut r_args = Vec::with_capacity(r_fn.params.len());
                for (pi, &pid) in r_fn.params.iter().enumerate() {
                    let pty = r_fn.locals[pid.0 as usize].ty;
                    let raw = match pi {
                        0 => acc_var.clone(),
                        1 => m_boxed.clone(),
                        2 => format!("tachyon_box_u32({out_idx})"),
                        3 => rbox.clone(),
                        _ => "TACHYON_VAL_UNDEFINED".to_owned(),
                    };
                    r_args.push(self.emit_coerce(ctx, &raw, ValType::JsVal, pty, indent + 3)?);
                }
                let r_ret = self.fresh_tmp("fmr_r");
                if r_fn.return_type != ValType::None {
                    writeln!(self.out, "{p3}{} {r_ret} = {};", c_type(r_fn.return_type), c_zero(r_fn.return_type))?;
                }
                write!(self.out, "{p3}_st = tachyon_fn_{}(cx, TACHYON_VAL_UNDEFINED", reduce_cb.0)?;
                for a in &r_args { write!(self.out, ", {a}")?; }
                if r_fn.return_type != ValType::None { write!(self.out, ", &{r_ret}")?; }
                writeln!(self.out, ");")?;
                writeln!(self.out, "{p3}if (_st != TACHYON_ABI_STATUS_OK) {{ tachyon_swap_env_raw(cx, {prev_env}); goto {on_error}; }}")?;
                let r_boxed = match r_fn.return_type {
                    ValType::JsVal => r_ret.clone(),
                    ValType::I32 => format!("tachyon_box_i32({r_ret})"),
                    ValType::U32 => format!("tachyon_box_u32({r_ret})"),
                    ValType::F64 => format!("tachyon_box_f64({r_ret})"),
                    _ => "TACHYON_VAL_UNDEFINED".to_owned(),
                };
                writeln!(self.out, "{p3}{acc_var} = {r_boxed};")?;
                writeln!(self.out, "{p3}{out_idx}++;")?;
                writeln!(self.out, "{p2}}}")?;
                writeln!(self.out, "{p1}}}")?;
                writeln!(self.out, "{p1}tachyon_swap_env_raw(cx, {prev_env});")?;
                writeln!(self.out, "{p1}{dst} = {acc_var};")?;
                self.restore_temp_roots(ctx, inner_saved, indent + 1)?;
                writeln!(self.out, "{pad}}} else {{")?;
                // Fallback: invoke filter -> map -> reduce via standard JS calls.
                let ff = self.fresh_tmp("fmr_ff");
                let mf = self.fresh_tmp("fmr_mf");
                let rf = self.fresh_tmp("fmr_rf");
                let fp = self.fresh_tmp("fmr_fp");
                let mp = self.fresh_tmp("fmr_mp");
                let rp = self.fresh_tmp("fmr_rp");
                let a1 = self.fresh_tmp("fmr_a1");
                let a2 = self.fresh_tmp("fmr_a2");
                let ic1 = self.fresh_ic();
                let ic2 = self.fresh_ic();
                let ic3 = self.fresh_ic();
                writeln!(self.out, "{p1}uint64_t {ff} = TACHYON_VAL_UNDEFINED, {mf} = TACHYON_VAL_UNDEFINED, {rf} = TACHYON_VAL_UNDEFINED;")?;
                writeln!(self.out, "{p1}_st = tachyon_make_closure(cx, (const void *)(uintptr_t)tachyon_entry_{}, NULL, 0U, &{ff});", filter_cb.0)?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{p1}_st = tachyon_make_closure(cx, (const void *)(uintptr_t)tachyon_entry_{}, NULL, 0U, &{mf});", map_cb.0)?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{p1}_st = tachyon_make_closure(cx, (const void *)(uintptr_t)tachyon_entry_{}, NULL, 0U, &{rf});", reduce_cb.0)?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{p1}uint64_t {fp} = TACHYON_VAL_UNDEFINED, {a1} = TACHYON_VAL_UNDEFINED;")?;
                writeln!(self.out, "{p1}static TachyonPropIC _ic_{ic1} = TACHYON_PROP_IC_INIT;")?;
                writeln!(self.out, "{p1}_st = tachyon_prop_get_shared(cx, {rbox}, TACHYON_ABI_STR(\"filter\"), &_ic_{ic1}, &{fp});")?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{p1}uint64_t _c1[1] = {{ {ff} }}; _st = tachyon_call(cx, {fp}, {rbox}, _c1, 1U, &{a1});")?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{p1}uint64_t {mp} = TACHYON_VAL_UNDEFINED, {a2} = TACHYON_VAL_UNDEFINED;")?;
                writeln!(self.out, "{p1}static TachyonPropIC _ic_{ic2} = TACHYON_PROP_IC_INIT;")?;
                writeln!(self.out, "{p1}_st = tachyon_prop_get_shared(cx, {a1}, TACHYON_ABI_STR(\"map\"), &_ic_{ic2}, &{mp});")?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{p1}uint64_t _c2[1] = {{ {mf} }}; _st = tachyon_call(cx, {mp}, {a1}, _c2, 1U, &{a2});")?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{p1}uint64_t {rp} = TACHYON_VAL_UNDEFINED;")?;
                writeln!(self.out, "{p1}static TachyonPropIC _ic_{ic3} = TACHYON_PROP_IC_INIT;")?;
                writeln!(self.out, "{p1}_st = tachyon_prop_get_shared(cx, {a2}, TACHYON_ABI_STR(\"reduce\"), &_ic_{ic3}, &{rp});")?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{p1}uint64_t _c3[2] = {{ {rf}, {ibox} }}; _st = tachyon_call(cx, {rp}, {a2}, _c3, 2U, &{dst});")?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{pad}}}")?;
                self.restore_temp_roots(ctx, saved_temps, indent)?;
                self.emit_refresh_fast_arrays(ctx, indent)?;
                self.emit_coerce(ctx, &dst, ValType::JsVal, expr.ty, indent)
            }
            ExprKind::RawMemLoad { ptr, offset, kind } => {
                let pv = self.emit_expr(ctx, ptr, indent)?;
                let pf = self.emit_coerce(ctx, &pv, ptr.ty, ValType::F64, indent)?;
                let ov = self.emit_expr(ctx, offset, indent)?;
                let of = self.emit_coerce(ctx, &ov, offset.ty, ValType::F64, indent)?;
                let addr = self.fresh_tmp("rptr");
                writeln!(
                    self.out,
                    "{pad}const uint8_t *{addr} = (const uint8_t *)(uintptr_t)((uint64_t)({pf}) + (uint64_t)(int64_t)({of}));"
                )?;
                let dst = self.fresh_tmp("rload");
                match kind {
                    RawScalarKind::I8 => {
                        writeln!(self.out, "{pad}int8_t {dst}_raw = 0; memcpy(&{dst}_raw, {addr}, 1); int32_t {dst} = (int32_t){dst}_raw;")?;
                    }
                    RawScalarKind::U8 => {
                        writeln!(self.out, "{pad}uint8_t {dst}_raw = 0; memcpy(&{dst}_raw, {addr}, 1); int32_t {dst} = (int32_t){dst}_raw;")?;
                    }
                    RawScalarKind::I16 => {
                        writeln!(self.out, "{pad}int16_t {dst}_raw = 0; memcpy(&{dst}_raw, {addr}, 2); int32_t {dst} = (int32_t){dst}_raw;")?;
                    }
                    RawScalarKind::U16 => {
                        writeln!(self.out, "{pad}uint16_t {dst}_raw = 0; memcpy(&{dst}_raw, {addr}, 2); int32_t {dst} = (int32_t){dst}_raw;")?;
                    }
                    RawScalarKind::I32 => {
                        writeln!(self.out, "{pad}int32_t {dst} = 0; memcpy(&{dst}, {addr}, 4);")?;
                    }
                    RawScalarKind::U32 => {
                        writeln!(self.out, "{pad}uint32_t {dst} = 0; memcpy(&{dst}, {addr}, 4);")?;
                    }
                    RawScalarKind::I64 => {
                        writeln!(self.out, "{pad}int64_t {dst}_raw = 0; memcpy(&{dst}_raw, {addr}, 8); double {dst} = (double){dst}_raw;")?;
                    }
                    RawScalarKind::U64 => {
                        writeln!(self.out, "{pad}uint64_t {dst}_raw = 0; memcpy(&{dst}_raw, {addr}, 8); double {dst} = (double){dst}_raw;")?;
                    }
                    RawScalarKind::F32 => {
                        writeln!(self.out, "{pad}float {dst}_raw = 0.0f; memcpy(&{dst}_raw, {addr}, 4); double {dst} = (double){dst}_raw;")?;
                    }
                    RawScalarKind::F64 => {
                        writeln!(self.out, "{pad}double {dst} = 0.0; memcpy(&{dst}, {addr}, 8);")?;
                    }
                    RawScalarKind::Bool => {
                        writeln!(self.out, "{pad}uint8_t {dst}_raw = 0; memcpy(&{dst}_raw, {addr}, 1); int32_t {dst} = ({dst}_raw != 0) ? 1 : 0;")?;
                    }
                    RawScalarKind::Ptr => {
                        writeln!(self.out, "{pad}uintptr_t {dst}_raw = 0; memcpy(&{dst}_raw, {addr}, sizeof(uintptr_t)); double {dst} = (double)(uint64_t){dst}_raw;")?;
                    }
                }
                Ok(dst)
            }
            ExprKind::RawMemStore {
                ptr,
                offset,
                value,
                kind,
            } => {
                let pv = self.emit_expr(ctx, ptr, indent)?;
                let pf = self.emit_coerce(ctx, &pv, ptr.ty, ValType::F64, indent)?;
                let ov = self.emit_expr(ctx, offset, indent)?;
                let of = self.emit_coerce(ctx, &ov, offset.ty, ValType::F64, indent)?;
                let vv = self.emit_expr(ctx, value, indent)?;
                let addr = self.fresh_tmp("wptr");
                writeln!(
                    self.out,
                    "{pad}uint8_t *{addr} = (uint8_t *)(uintptr_t)((uint64_t)({pf}) + (uint64_t)(int64_t)({of}));"
                )?;
                let tmp = self.fresh_tmp("wval");
                match kind {
                    RawScalarKind::I8 => {
                        let vi = self.emit_coerce(ctx, &vv, value.ty, ValType::I32, indent)?;
                        writeln!(self.out, "{pad}int8_t {tmp} = (int8_t)({vi}); memcpy({addr}, &{tmp}, 1);")?;
                    }
                    RawScalarKind::U8 => {
                        let vi = self.emit_coerce(ctx, &vv, value.ty, ValType::I32, indent)?;
                        writeln!(self.out, "{pad}uint8_t {tmp} = (uint8_t)({vi}); memcpy({addr}, &{tmp}, 1);")?;
                    }
                    RawScalarKind::I16 => {
                        let vi = self.emit_coerce(ctx, &vv, value.ty, ValType::I32, indent)?;
                        writeln!(self.out, "{pad}int16_t {tmp} = (int16_t)({vi}); memcpy({addr}, &{tmp}, 2);")?;
                    }
                    RawScalarKind::U16 => {
                        let vi = self.emit_coerce(ctx, &vv, value.ty, ValType::I32, indent)?;
                        writeln!(self.out, "{pad}uint16_t {tmp} = (uint16_t)({vi}); memcpy({addr}, &{tmp}, 2);")?;
                    }
                    RawScalarKind::I32 => {
                        let vi = self.emit_coerce(ctx, &vv, value.ty, ValType::I32, indent)?;
                        writeln!(self.out, "{pad}int32_t {tmp} = ({vi}); memcpy({addr}, &{tmp}, 4);")?;
                    }
                    RawScalarKind::U32 => {
                        let vu = self.emit_coerce(ctx, &vv, value.ty, ValType::U32, indent)?;
                        writeln!(self.out, "{pad}uint32_t {tmp} = ({vu}); memcpy({addr}, &{tmp}, 4);")?;
                    }
                    RawScalarKind::I64 => {
                        let vf = self.emit_coerce(ctx, &vv, value.ty, ValType::F64, indent)?;
                        writeln!(self.out, "{pad}int64_t {tmp} = (int64_t)({vf}); memcpy({addr}, &{tmp}, 8);")?;
                    }
                    RawScalarKind::U64 => {
                        let vf = self.emit_coerce(ctx, &vv, value.ty, ValType::F64, indent)?;
                        writeln!(self.out, "{pad}uint64_t {tmp} = (uint64_t)({vf}); memcpy({addr}, &{tmp}, 8);")?;
                    }
                    RawScalarKind::F32 => {
                        let vf = self.emit_coerce(ctx, &vv, value.ty, ValType::F64, indent)?;
                        writeln!(self.out, "{pad}float {tmp} = (float)({vf}); memcpy({addr}, &{tmp}, 4);")?;
                    }
                    RawScalarKind::F64 => {
                        let vf = self.emit_coerce(ctx, &vv, value.ty, ValType::F64, indent)?;
                        writeln!(self.out, "{pad}double {tmp} = ({vf}); memcpy({addr}, &{tmp}, 8);")?;
                    }
                    RawScalarKind::Bool => {
                        let vb = self.emit_truthy(ctx, &vv, value.ty, indent)?;
                        writeln!(self.out, "{pad}uint8_t {tmp} = ({vb} != 0) ? 1U : 0U; memcpy({addr}, &{tmp}, 1);")?;
                    }
                    RawScalarKind::Ptr => {
                        let vf = self.emit_coerce(ctx, &vv, value.ty, ValType::F64, indent)?;
                        writeln!(self.out, "{pad}uintptr_t {tmp} = (uintptr_t)(uint64_t)({vf}); memcpy({addr}, &{tmp}, sizeof(uintptr_t));")?;
                    }
                }
                Ok("TACHYON_VAL_UNDEFINED".to_owned())
            }
            ExprKind::NumStrLen { value, safepoint } => {
                let v = self.emit_expr(ctx, value, indent)?;
                let vf = self.emit_coerce(ctx, &v, value.ty, ValType::F64, indent)?;
                let dst = self.fresh_tmp("nslen");
                writeln!(self.out, "{pad}double {dst} = 0.0;")?;
                writeln!(self.out, "{pad}if (__builtin_expect(!tachyon_i32_dec_len({vf}, &{dst}), 0)) {{")?;
                let tmp_s = self.fresh_tmp("nsstr");
                let empty_s = self.fresh_tmp("nsemp");
                let box_v = self.fresh_tmp("nsbox");
                writeln!(self.out, "{pad}    uint64_t {box_v} = tachyon_box_f64({vf});")?;
                writeln!(self.out, "{pad}    uint64_t {empty_s} = TACHYON_VAL_UNDEFINED;")?;
                writeln!(self.out, "{pad}    uint64_t {tmp_s} = TACHYON_VAL_UNDEFINED;")?;
                let mark = self.emit_root_enter(ctx, *safepoint, std::slice::from_ref(&box_v), indent + 1)?;
                writeln!(self.out, "{pad}    _st = tachyon_const_string(cx, TACHYON_ABI_STR(\"\"), &{empty_s});")?;
                writeln!(self.out, "{pad}    if (_st == TACHYON_ABI_STATUS_OK) _st = tachyon_add(cx, {box_v}, {empty_s}, &{tmp_s});")?;
                writeln!(self.out, "{pad}    if (_st == TACHYON_ABI_STATUS_OK) {{ uint64_t _l = 0; if (tachyon_str_len_fast(cx, {tmp_s}, &_l)) {{ tachyon_try_unbox_f64(_l, &{dst}); }} }}")?;
                self.emit_root_exit(ctx, mark, indent + 1)?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{pad}}}")?;
                self.emit_coerce(ctx, &dst, ValType::F64, expr.ty, indent)
            }
            ExprKind::NumStrCharCodeAt { value, index, safepoint } => {
                let v = self.emit_expr(ctx, value, indent)?;
                let vf = self.emit_coerce(ctx, &v, value.ty, ValType::F64, indent)?;
                let idx = self.emit_expr(ctx, index, indent)?;
                let idxf = self.emit_coerce(ctx, &idx, index.ty, ValType::F64, indent)?;
                let dst = self.fresh_tmp("nscc");
                writeln!(self.out, "{pad}double {dst} = 0.0;")?;
                writeln!(self.out, "{pad}if (__builtin_expect(!tachyon_i32_dec_char_code_at(cx, {vf}, {idxf}, &{dst}), 0)) {{")?;
                let tmp_s = self.fresh_tmp("nsstr");
                let empty_s = self.fresh_tmp("nsemp");
                let box_v = self.fresh_tmp("nsbox");
                let box_i = self.fresh_tmp("nsidx");
                let out_cc = self.fresh_tmp("nsout");
                writeln!(self.out, "{pad}    uint64_t {box_v} = tachyon_box_f64({vf});")?;
                writeln!(self.out, "{pad}    uint64_t {box_i} = tachyon_box_f64({idxf});")?;
                writeln!(self.out, "{pad}    uint64_t {empty_s} = TACHYON_VAL_UNDEFINED;")?;
                writeln!(self.out, "{pad}    uint64_t {tmp_s} = TACHYON_VAL_UNDEFINED;")?;
                writeln!(self.out, "{pad}    uint64_t {out_cc} = TACHYON_VAL_UNDEFINED;")?;
                let mark = self.emit_root_enter(ctx, *safepoint, &[box_v.clone(), box_i.clone()], indent + 1)?;
                writeln!(self.out, "{pad}    _st = tachyon_const_string(cx, TACHYON_ABI_STR(\"\"), &{empty_s});")?;
                writeln!(self.out, "{pad}    if (_st == TACHYON_ABI_STATUS_OK) _st = tachyon_add(cx, {box_v}, {empty_s}, &{tmp_s});")?;
                writeln!(self.out, "{pad}    if (_st == TACHYON_ABI_STATUS_OK) _st = tachyon_str_char_code_at(cx, {tmp_s}, {box_i}, &{out_cc});")?;
                writeln!(self.out, "{pad}    if (_st == TACHYON_ABI_STATUS_OK) {{ tachyon_try_unbox_f64({out_cc}, &{dst}); }}")?;
                self.emit_root_exit(ctx, mark, indent + 1)?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{pad}}}")?;
                self.emit_coerce(ctx, &dst, ValType::F64, expr.ty, indent)
            }
            ExprKind::SoaReset { soa } => {
                writeln!(self.out, "{pad}_soa_{}.len = 0U;", soa.0)?;
                Ok("0".to_owned())
            }
            ExprKind::SoaLen { soa } => {
                let dst = self.fresh_tmp("soaln");
                writeln!(self.out, "{pad}int32_t {dst} = (int32_t)_soa_{}.len;", soa.0)?;
                self.emit_coerce(ctx, &dst, ValType::I32, expr.ty, indent)
            }
            ExprKind::SoaPush { soa, fields } => {
                let mut fvals = Vec::with_capacity(fields.len());
                for f in fields {
                    let v = self.emit_expr(ctx, f, indent)?;
                    let vf = self.emit_coerce(ctx, &v, f.ty, ValType::F64, indent)?;
                    fvals.push(vf);
                }
                let idx_var = self.fresh_tmp("soai");
                writeln!(
                    self.out,
                    "{pad}if (__builtin_expect(_soa_{0}.len >= _soa_{0}.cap, 0)) tachyon_soa_grow(&_soa_{0});",
                    soa.0
                )?;
                writeln!(self.out, "{pad}uint32_t {idx_var} = _soa_{0}.len++;", soa.0)?;
                for (fi, fv) in fvals.iter().enumerate() {
                    writeln!(
                        self.out,
                        "{pad}_soa_{0}.data[(size_t){fi}U * (size_t)_soa_{0}.cap + {idx_var}] = {fv};",
                        soa.0
                    )?;
                }
                let nlen = self.fresh_tmp("soalen");
                writeln!(self.out, "{pad}int32_t {nlen} = (int32_t)_soa_{0}.len;", soa.0)?;
                self.emit_coerce(ctx, &nlen, ValType::I32, expr.ty, indent)
            }
            ExprKind::SoaGet { soa, index, field } => {
                let iv = self.emit_expr(ctx, index, indent)?;
                let ii = self.emit_coerce(ctx, &iv, index.ty, ValType::I32, indent)?;
                let dst = self.fresh_tmp("soag");
                writeln!(
                    self.out,
                    "{pad}double {dst} = (__builtin_expect((uint32_t)({ii}) < _soa_{0}.len, 1)) ? _soa_{0}.data[(size_t){field}U * (size_t)_soa_{0}.cap + (uint32_t)({ii})] : NAN;",
                    soa.0
                )?;
                self.emit_coerce(ctx, &dst, ValType::F64, expr.ty, indent)
            }
        }
    }

    fn emit_typed_array_load(
        &mut self,
        ptr_var: &str,
        idx_var: &str,
        tk: TypedArrayKind,
        indent: usize,
    ) -> Result<String, CBackendError> {
        let pad = "    ".repeat(indent);
        let dst = self.fresh_tmp("taload");
        match tk {
            TypedArrayKind::Int8 => writeln!(
                self.out,
                "{pad}int32_t {dst} = (int32_t)((const int8_t *){ptr_var})[(uint32_t){idx_var}];"
            )?,
            TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => writeln!(
                self.out,
                "{pad}int32_t {dst} = (int32_t)((const uint8_t *){ptr_var})[(uint32_t){idx_var}];"
            )?,
            TypedArrayKind::Int16 => writeln!(
                self.out,
                "{pad}int32_t {dst} = (int32_t)((const int16_t *){ptr_var})[(uint32_t){idx_var}];"
            )?,
            TypedArrayKind::Uint16 => writeln!(
                self.out,
                "{pad}int32_t {dst} = (int32_t)((const uint16_t *){ptr_var})[(uint32_t){idx_var}];"
            )?,
            TypedArrayKind::Int32 => writeln!(
                self.out,
                "{pad}int32_t {dst} = ((const int32_t *){ptr_var})[(uint32_t){idx_var}];"
            )?,
            TypedArrayKind::Uint32 => writeln!(
                self.out,
                "{pad}uint32_t {dst} = ((const uint32_t *){ptr_var})[(uint32_t){idx_var}];"
            )?,
            TypedArrayKind::Float32 => writeln!(
                self.out,
                "{pad}double {dst} = (double)((const float *){ptr_var})[(uint32_t){idx_var}];"
            )?,
            TypedArrayKind::Float64 => writeln!(
                self.out,
                "{pad}double {dst} = ((const double *){ptr_var})[(uint32_t){idx_var}];"
            )?,
            TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => {
                writeln!(self.out, "{pad}double {dst} = 0.0;")?
            }
        }
        Ok(dst)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_typed_array_store(
        &mut self,
        ctx: &mut FnEmitCtx<'a>,
        ptr_var: &str,
        idx_var: &str,
        val_var: &str,
        val_ty: ValType,
        tk: TypedArrayKind,
        indent: usize,
    ) -> Result<(), CBackendError> {
        let pad = "    ".repeat(indent);
        match tk {
            TypedArrayKind::Int8 => {
                let v = self.emit_coerce(ctx, val_var, val_ty, ValType::I32, indent)?;
                writeln!(
                    self.out,
                    "{pad}((int8_t *){ptr_var})[(uint32_t){idx_var}] = (int8_t)({v});"
                )?;
            }
            TypedArrayKind::Uint8 => {
                let v = self.emit_coerce(ctx, val_var, val_ty, ValType::I32, indent)?;
                writeln!(
                    self.out,
                    "{pad}((uint8_t *){ptr_var})[(uint32_t){idx_var}] = (uint8_t)({v});"
                )?;
            }
            TypedArrayKind::Uint8Clamped => {
                let v = self.emit_coerce(ctx, val_var, val_ty, ValType::F64, indent)?;
                writeln!(
                    self.out,
                    "{pad}double _cl = ({v}); uint8_t _cv = isnan(_cl) || _cl <= 0.0 ? 0U : (_cl >= 255.0 ? 255U : (uint8_t)lrint(_cl));"
                )?;
                writeln!(
                    self.out,
                    "{pad}((uint8_t *){ptr_var})[(uint32_t){idx_var}] = _cv;"
                )?;
            }
            TypedArrayKind::Int16 => {
                let v = self.emit_coerce(ctx, val_var, val_ty, ValType::I32, indent)?;
                writeln!(
                    self.out,
                    "{pad}((int16_t *){ptr_var})[(uint32_t){idx_var}] = (int16_t)({v});"
                )?;
            }
            TypedArrayKind::Uint16 => {
                let v = self.emit_coerce(ctx, val_var, val_ty, ValType::I32, indent)?;
                writeln!(
                    self.out,
                    "{pad}((uint16_t *){ptr_var})[(uint32_t){idx_var}] = (uint16_t)({v});"
                )?;
            }
            TypedArrayKind::Int32 => {
                let v = self.emit_coerce(ctx, val_var, val_ty, ValType::I32, indent)?;
                writeln!(
                    self.out,
                    "{pad}((int32_t *){ptr_var})[(uint32_t){idx_var}] = ({v});"
                )?;
            }
            TypedArrayKind::Uint32 => {
                let v = self.emit_coerce(ctx, val_var, val_ty, ValType::U32, indent)?;
                writeln!(
                    self.out,
                    "{pad}((uint32_t *){ptr_var})[(uint32_t){idx_var}] = ({v});"
                )?;
            }
            TypedArrayKind::Float32 => {
                let v = self.emit_coerce(ctx, val_var, val_ty, ValType::F64, indent)?;
                writeln!(
                    self.out,
                    "{pad}((float *){ptr_var})[(uint32_t){idx_var}] = (float)({v});"
                )?;
            }
            TypedArrayKind::Float64 => {
                let v = self.emit_coerce(ctx, val_var, val_ty, ValType::F64, indent)?;
                writeln!(
                    self.out,
                    "{pad}((double *){ptr_var})[(uint32_t){idx_var}] = ({v});"
                )?;
            }
            TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => {}
        }
        Ok(())
    }

    pub(super) fn emit_truthy(
        &mut self,
        _ctx: &mut FnEmitCtx<'_>,
        val: &str,
        ty: ValType,
        indent: usize,
    ) -> Result<String, CBackendError> {
        let pad = "    ".repeat(indent);
        match ty {
            ValType::I32 | ValType::U32 => Ok(format!("(({val}) != 0)")),
            ValType::F64 => Ok(format!("(({val}) != 0.0 && !isnan({val}))")),
            ValType::JsVal => {
                let dst = self.fresh_tmp("tr");
                writeln!(
                    self.out,
                    "{pad}int32_t {dst} = tachyon_truthy_fast(cx, {val});"
                )?;
                Ok(dst)
            }
            ValType::Ptr => Ok(format!("(({val}) != NULL)")),
            ValType::None => Ok("0".to_owned()),
        }
    }

    pub(super) fn emit_strict_eq(
        &mut self,
        ctx: &mut FnEmitCtx<'_>,
        lhs: &str,
        lty: ValType,
        rhs: &str,
        rty: ValType,
        indent: usize,
    ) -> Result<String, CBackendError> {
        let pad = "    ".repeat(indent);
        let dst = self.fresh_tmp("seq");
        if lty == ValType::I32 && rty == ValType::I32 {
            writeln!(
                self.out,
                "{pad}int32_t {dst} = (({lhs}) == ({rhs})) ? 1 : 0;"
            )?;
        } else if lty.is_numeric() && rty.is_numeric() {
            let lf = self.emit_coerce(ctx, lhs, lty, ValType::F64, indent)?;
            let rf = self.emit_coerce(ctx, rhs, rty, ValType::F64, indent)?;
            writeln!(self.out, "{pad}int32_t {dst} = (({lf}) == ({rf})) ? 1 : 0;")?;
        } else {
            let lb = self.emit_coerce(ctx, lhs, lty, ValType::JsVal, indent)?;
            let rb = self.emit_coerce(ctx, rhs, rty, ValType::JsVal, indent)?;
            writeln!(self.out, "{pad}bool {dst} = false;")?;
            writeln!(
                self.out,
                "{pad}if (!tachyon_eq_num_fast({lb}, {rb}, &{dst})) {dst} = tachyon_strict_eq(cx, {lb}, {rb});"
            )?;
        }
        Ok(dst)
    }

    pub(super) fn emit_box_jsval(
        &mut self,
        ctx: &mut FnEmitCtx<'_>,
        val: &str,
        expr: &Expr,
        indent: usize,
    ) -> Result<String, CBackendError> {
        if expr.ty == ValType::I32 && is_bool_expr(expr) {
            let pad = "    ".repeat(indent);
            let dst = self.fresh_tmp("c");
            writeln!(self.out, "{pad}uint64_t {dst} = tachyon_box_bool({val});")?;
            ctx.non_heap_temps.insert(dst.clone());
            return Ok(dst);
        }
        self.emit_coerce(ctx, val, expr.ty, ValType::JsVal, indent)
    }

    pub(super) fn emit_coerce(
        &mut self,
        ctx: &mut FnEmitCtx<'_>,
        val: &str,
        from: ValType,
        to: ValType,
        indent: usize,
    ) -> Result<String, CBackendError> {
        if from == to || to == ValType::None {
            return Ok(val.to_owned());
        }
        let pad = "    ".repeat(indent);
        let dst = self.fresh_tmp("c");
        match (from, to) {
            (ValType::I32, ValType::F64) | (ValType::U32, ValType::F64) => {
                writeln!(self.out, "{pad}double {dst} = (double)({val});")?;
            }
            (ValType::F64, ValType::I32) => {
                writeln!(self.out, "{pad}int32_t {dst} = tachyon_to_i32({val});")?;
            }
            (ValType::F64, ValType::U32) => {
                writeln!(self.out, "{pad}uint32_t {dst} = tachyon_to_u32({val});")?;
            }
            (ValType::I32, ValType::U32) => {
                writeln!(self.out, "{pad}uint32_t {dst} = (uint32_t)({val});")?;
            }
            (ValType::U32, ValType::I32) => {
                writeln!(self.out, "{pad}int32_t {dst} = (int32_t)({val});")?;
            }
            (ValType::I32, ValType::JsVal) => {
                writeln!(self.out, "{pad}uint64_t {dst} = tachyon_box_i32({val});")?;
                ctx.non_heap_temps.insert(dst.clone());
            }
            (ValType::U32, ValType::JsVal) => {
                writeln!(self.out, "{pad}uint64_t {dst} = tachyon_box_u32({val});")?;
                ctx.non_heap_temps.insert(dst.clone());
            }
            (ValType::F64, ValType::JsVal) => {
                writeln!(self.out, "{pad}uint64_t {dst} = tachyon_box_f64({val});")?;
                ctx.non_heap_temps.insert(dst.clone());
            }
            (ValType::JsVal, ValType::I32) => {
                writeln!(
                    self.out,
                    "{pad}int32_t {dst} = tachyon_unbox_i32_fast(cx, {val}, &_st);"
                )?;
                self.emit_err_jump(ctx, indent)?;
            }
            (ValType::JsVal, ValType::U32) => {
                writeln!(
                    self.out,
                    "{pad}uint32_t {dst} = (uint32_t)tachyon_unbox_i32_fast(cx, {val}, &_st);"
                )?;
                self.emit_err_jump(ctx, indent)?;
            }
            (ValType::JsVal, ValType::F64) => {
                writeln!(
                    self.out,
                    "{pad}double {dst} = tachyon_unbox_f64_fast(cx, {val}, &_st);"
                )?;
                self.emit_err_jump(ctx, indent)?;
            }
            (ValType::None, ValType::JsVal) => {
                writeln!(self.out, "{pad}uint64_t {dst} = TACHYON_VAL_UNDEFINED;")?;
                ctx.non_heap_temps.insert(dst.clone());
            }
            (ValType::None, ValType::I32) => {
                writeln!(self.out, "{pad}int32_t {dst} = 0;")?;
            }
            (ValType::None, ValType::F64) => {
                writeln!(self.out, "{pad}double {dst} = NAN;")?;
            }
            _ => return Ok(val.to_owned()),
        }
        Ok(dst)
    }

}
