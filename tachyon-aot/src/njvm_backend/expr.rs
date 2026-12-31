//! Expression core dispatch, coercions, truthiness, binary/unary/convert/select/raw/SoA lowering.

use njvm_ir::{BinaryOp, Expr as NExpr, MemType, Op, Type, UnaryOp};

use crate::helpers::is_bool_expr;
use crate::ir::{BinOp, ConstLit, ConvertOp, Expr, ExprKind, RawScalarKind, UnOp, ValType};

use super::abi::{
    BOXED_MIN, SOA_CAP, SOA_DATA, SOA_LEN, TAG_INT32_HI, VAL_NULL, VAL_UNDEFINED, val_type_to_njvm,
};
use super::ir_helpers::{
    FnBuilder, bin, box_bool_expr, box_f64_expr, box_i32_expr, box_u32_expr, c_f64, c_i32, c_i64,
    c_u32, c_u64, call_c_op, conv, lget, load, load_u32, load_u64, lset, ptr_add_u64,
    raw_double_expr, store, un,
};
use super::{FnCtx, NjvmBackendError, NjvmEmitter, default_zero_expr};

impl<'a> NjvmEmitter<'a> {
    pub(super) fn emit_expr(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        expr: &Expr,
    ) -> Result<u32, NjvmBackendError> {
        match &expr.kind {
            ExprKind::Const(lit) => self.emit_const(fb, ctx, *lit),
            ExprKind::Local(lid) => {
                if let Some(&idx) = ctx.scalar_locals.get(lid) {
                    Ok(idx)
                } else {
                    let decl = &ctx.func.locals[lid.0 as usize];
                    let ty = val_type_to_njvm(decl.ty).unwrap_or(Type::I32);
                    let dst = fb.add_local(ty);
                    let val = ctx.read_local(fb, *lid);
                    fb.emit(lset(dst, val));
                    Ok(dst)
                }
            }
            ExprKind::GlobalGet { name } => {
                let sg = self.strings[name.0 as usize];
                let dst = fb.add_local(Type::U64);
                fb.emit(lset(dst, c_u64(VAL_UNDEFINED)));
                let fn_gg = self.mb.fn_get_global();
                fb.emit(call_c_op(
                    fn_gg,
                    vec![
                        lget(ctx.cx_local),
                        NExpr::ExternGlobalAddr(sg.bytes_gid),
                        c_u64(sg.len),
                        fb.frame_ptr(ctx.scratch_u64_off),
                    ],
                    Some(ctx.st_local),
                ));
                fb.emit_check_status(ctx.st_local, ctx.err_target());
                fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
                Ok(dst)
            }
            ExprKind::UpvalueGet { slot } => {
                let raw = fb.add_local(Type::U64);
                fb.emit_upvalue_get(ctx.cx_local, *slot, raw);
                self.emit_coerce_local(fb, ctx, raw, ValType::JsVal, expr.ty, expr)
            }
            ExprKind::This => {
                let dst = fb.add_local(Type::U64);
                let val = ctx.read_this(fb);
                fb.emit(lset(dst, val));
                Ok(dst)
            }
            ExprKind::Binary {
                op,
                lhs,
                rhs,
                safepoint: _,
            } => self.emit_binary(fb, ctx, *op, lhs, rhs, expr.ty),
            ExprKind::Unary {
                op,
                arg,
                safepoint: _,
            } => self.emit_unary(fb, ctx, *op, arg, expr.ty),
            ExprKind::Convert { op, arg } => self.emit_convert(fb, ctx, *op, arg),
            ExprKind::Select {
                cond,
                then_expr,
                else_expr,
            } => self.emit_select(fb, ctx, cond, then_expr, else_expr, expr.ty),
            ExprKind::Logical { op, lhs, rhs } => {
                self.emit_logical(fb, ctx, *op, lhs, rhs, expr.ty)
            }
            ExprKind::NewObj {
                shape,
                values,
                safepoint: _,
            } => self.emit_new_obj(fb, ctx, *shape, values),
            ExprKind::NewArray {
                elements,
                safepoint: _,
            } => self.emit_new_array(fb, ctx, elements),
            ExprKind::NewTypedArray {
                kind,
                arg,
                safepoint: _,
            } => self.emit_new_typed_array(fb, ctx, *kind, arg),
            ExprKind::PropGet {
                object,
                key,
                shape_hint,
                safepoint: _,
            } => self.emit_prop_get(fb, ctx, object, key, *shape_hint, expr.ty),
            ExprKind::ElemGet {
                container,
                index,
                typed,
                safepoint: _,
            } => self.emit_elem_get(fb, ctx, container, index, *typed, expr.ty),
            ExprKind::LenGet { container } => self.emit_len_get(fb, ctx, container, expr.ty),
            ExprKind::CallDirect {
                func,
                args,
                safepoint: _,
            } => self.emit_call_direct(fb, ctx, *func, args, expr.ty),
            ExprKind::CallDynamic {
                callee,
                this_arg,
                args,
                is_new,
                known_callee,
                safepoint: _,
            } => self.emit_call_dynamic(
                fb,
                ctx,
                callee,
                this_arg.as_deref(),
                args,
                *is_new,
                *known_callee,
                expr.ty,
            ),
            ExprKind::CallAbi {
                symbol,
                args,
                safepoint: _,
            } => self.emit_call_abi(fb, ctx, *symbol, args),
            ExprKind::MakeClosure {
                func,
                captures,
                static_cache_slot,
                safepoint: _,
            } => self.emit_make_closure(fb, ctx, *func, captures, *static_cache_slot),
            ExprKind::ArrayHoCall {
                array,
                method,
                method_name,
                callback,
                captures,
                init,
                safepoint: _,
            } => {
                let raw = self.emit_array_ho_call(
                    fb,
                    ctx,
                    array,
                    *method,
                    *method_name,
                    *callback,
                    captures,
                    init.as_deref(),
                )?;
                self.emit_coerce_local(fb, ctx, raw, ValType::JsVal, expr.ty, expr)
            }
            ExprKind::ArrayPush1 {
                array,
                value,
                safepoint: _,
            } => {
                let raw = self.emit_array_push1(fb, ctx, array, value)?;
                self.emit_coerce_local(fb, ctx, raw, ValType::JsVal, expr.ty, expr)
            }
            ExprKind::StrCharCodeAt {
                string,
                index,
                safepoint: _,
            } => {
                let raw = self.emit_str_char_code_at(fb, ctx, string, index)?;
                self.emit_coerce_local(fb, ctx, raw, ValType::JsVal, expr.ty, expr)
            }
            ExprKind::ArrayFilterMapReduce {
                array,
                filter_cb,
                filter_caps,
                map_cb,
                map_caps,
                reduce_cb,
                reduce_caps,
                init,
                safepoint: _,
            } => {
                let raw = self.emit_array_filter_map_reduce(
                    fb,
                    ctx,
                    array,
                    *filter_cb,
                    filter_caps,
                    *map_cb,
                    map_caps,
                    *reduce_cb,
                    reduce_caps,
                    init,
                )?;
                self.emit_coerce_local(fb, ctx, raw, ValType::JsVal, expr.ty, expr)
            }
            ExprKind::ArrayFilterLen {
                array,
                filter_cb,
                filter_caps,
                safepoint: _,
            } => {
                let raw = self.emit_array_filter_len(fb, ctx, array, *filter_cb, filter_caps)?;
                self.emit_coerce_local(fb, ctx, raw, ValType::I32, expr.ty, expr)
            }
            ExprKind::RawMemLoad { ptr, offset, kind } => {
                self.emit_raw_mem_load(fb, ctx, ptr, offset, *kind)
            }
            ExprKind::RawMemStore {
                ptr,
                offset,
                value,
                kind,
            } => self.emit_raw_mem_store(fb, ctx, ptr, offset, value, *kind),
            ExprKind::NumStrLen {
                value,
                safepoint: _,
            } => self.emit_num_str_len(fb, ctx, value),
            ExprKind::NumStrCharCodeAt {
                value,
                index,
                safepoint: _,
            } => self.emit_num_str_char_code_at(fb, ctx, value, index),
            ExprKind::SoaPush { soa, fields } => self.emit_soa_push(fb, ctx, *soa, fields),
            ExprKind::SoaGet { soa, index, field } => {
                self.emit_soa_get(fb, ctx, *soa, index, *field)
            }
            ExprKind::SoaReset { soa } => {
                let b = ctx.soa_bindings[soa];
                fb.emit(store(
                    MemType::I32,
                    fb.frame_ptr(b.buf_off),
                    c_u32(0),
                    SOA_LEN,
                    4,
                ));
                let dst = fb.add_local(Type::I32);
                fb.emit(lset(dst, c_i32(0)));
                Ok(dst)
            }
            ExprKind::SoaLen { soa } => {
                let len_expr = if let Some(hs) = ctx.fast_soas.get(soa) {
                    lget(hs.len_local)
                } else {
                    let b = ctx.soa_bindings[soa];
                    load_u32(fb.frame_ptr(b.buf_off), SOA_LEN)
                };
                let dst = fb.add_local(Type::I32);
                fb.emit(lset(dst, conv(Type::U32, Type::I32, len_expr)));
                Ok(dst)
            }
        }
    }

    fn emit_const(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        lit: ConstLit,
    ) -> Result<u32, NjvmBackendError> {
        match lit {
            ConstLit::I32(v) => {
                let dst = fb.add_local(Type::I32);
                fb.emit(lset(dst, c_i32(v)));
                Ok(dst)
            }
            ConstLit::U32(v) => {
                let dst = fb.add_local(Type::U32);
                fb.emit(lset(dst, c_u32(v)));
                Ok(dst)
            }
            ConstLit::F64(v) => {
                let dst = fb.add_local(Type::F64);
                fb.emit(lset(dst, c_f64(v)));
                Ok(dst)
            }
            ConstLit::Bool(b) => {
                let dst = fb.add_local(Type::I32);
                fb.emit(lset(dst, c_i32(i32::from(b))));
                Ok(dst)
            }
            ConstLit::Null => {
                let dst = fb.add_local(Type::U64);
                fb.emit(lset(dst, c_u64(VAL_NULL)));
                Ok(dst)
            }
            ConstLit::Undefined => {
                let dst = fb.add_local(Type::U64);
                fb.emit(lset(dst, c_u64(VAL_UNDEFINED)));
                Ok(dst)
            }
            ConstLit::String(sid) => {
                let dst = fb.add_local(Type::U64);
                self.emit_intern_string(fb, ctx, sid, dst);
                Ok(dst)
            }
        }
    }

    pub(super) fn emit_box_jsval(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        val_local: u32,
        expr: &Expr,
    ) -> Result<u32, NjvmBackendError> {
        if expr.ty == ValType::I32 && is_bool_expr(expr) {
            let dst = fb.add_local(Type::U64);
            fb.emit(lset(dst, box_bool_expr(lget(val_local))));
            return Ok(dst);
        }
        self.emit_coerce_local(fb, ctx, val_local, expr.ty, ValType::JsVal, expr)
    }

    pub(super) fn emit_coerce_local(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        val_local: u32,
        from: ValType,
        to: ValType,
        src_expr: &Expr,
    ) -> Result<u32, NjvmBackendError> {
        if from == to {
            return Ok(val_local);
        }
        match (from, to) {
            (_, ValType::None) => Ok(val_local),
            (ValType::None, _) => {
                let ty = val_type_to_njvm(to).unwrap_or(Type::I32);
                let dst = fb.add_local(ty);
                fb.emit(lset(dst, default_zero_expr(to)));
                Ok(dst)
            }
            (ValType::I32, ValType::F64) => {
                let dst = fb.add_local(Type::F64);
                fb.emit(lset(dst, conv(Type::I32, Type::F64, lget(val_local))));
                Ok(dst)
            }
            (ValType::U32, ValType::F64) => {
                let dst = fb.add_local(Type::F64);
                fb.emit(lset(dst, conv(Type::U32, Type::F64, lget(val_local))));
                Ok(dst)
            }
            (ValType::I32, ValType::U32) => {
                let dst = fb.add_local(Type::U32);
                fb.emit(lset(dst, conv(Type::I32, Type::U32, lget(val_local))));
                Ok(dst)
            }
            (ValType::U32, ValType::I32) => {
                let dst = fb.add_local(Type::I32);
                fb.emit(lset(dst, conv(Type::U32, Type::I32, lget(val_local))));
                Ok(dst)
            }
            (ValType::F64, ValType::I32) => {
                let dst = fb.add_local(Type::I32);
                self.emit_f64_to_i32(fb, val_local, dst);
                Ok(dst)
            }
            (ValType::F64, ValType::U32) => {
                let i = fb.add_local(Type::I32);
                self.emit_f64_to_i32(fb, val_local, i);
                let dst = fb.add_local(Type::U32);
                fb.emit(lset(dst, conv(Type::I32, Type::U32, lget(i))));
                Ok(dst)
            }
            (ValType::I32, ValType::JsVal) => {
                let dst = fb.add_local(Type::U64);
                if is_bool_expr(src_expr) {
                    fb.emit(lset(dst, box_bool_expr(lget(val_local))));
                } else {
                    fb.emit(lset(dst, box_i32_expr(lget(val_local))));
                }
                Ok(dst)
            }
            (ValType::U32, ValType::JsVal) => {
                let dst = fb.add_local(Type::U64);
                fb.emit(lset(dst, box_u32_expr(lget(val_local))));
                Ok(dst)
            }
            (ValType::F64, ValType::JsVal) => {
                let dst = fb.add_local(Type::U64);
                fb.emit_box_f64_into(lget(val_local), dst);
                Ok(dst)
            }
            (ValType::Ptr, ValType::JsVal) => {
                let dst = fb.add_local(Type::U64);
                fb.emit(lset(dst, conv(Type::Ptr, Type::U64, lget(val_local))));
                Ok(dst)
            }
            (ValType::JsVal, ValType::Ptr) => {
                let dst = fb.add_local(Type::Ptr);
                fb.emit(lset(dst, conv(Type::U64, Type::Ptr, lget(val_local))));
                Ok(dst)
            }
            (ValType::JsVal, ValType::I32) => {
                let dst = fb.add_local(Type::I32);
                self.emit_unbox_i32_ctx(fb, ctx, val_local, dst);
                Ok(dst)
            }
            (ValType::JsVal, ValType::U32) => {
                let i = fb.add_local(Type::I32);
                self.emit_unbox_i32_ctx(fb, ctx, val_local, i);
                let dst = fb.add_local(Type::U32);
                fb.emit(lset(dst, conv(Type::I32, Type::U32, lget(i))));
                Ok(dst)
            }
            (ValType::JsVal, ValType::F64) => {
                let dst = fb.add_local(Type::F64);
                self.emit_unbox_f64_ctx(fb, ctx, val_local, dst);
                Ok(dst)
            }
            (ValType::Ptr, ValType::F64) => {
                let u = fb.add_local(Type::U64);
                fb.emit(lset(u, conv(Type::Ptr, Type::U64, lget(val_local))));
                let dst = fb.add_local(Type::F64);
                fb.emit(lset(dst, conv(Type::U64, Type::F64, lget(u))));
                Ok(dst)
            }
            (ValType::F64, ValType::Ptr) => {
                let u = fb.add_local(Type::U64);
                fb.emit(lset(u, conv(Type::F64, Type::U64, lget(val_local))));
                let dst = fb.add_local(Type::Ptr);
                fb.emit(lset(dst, conv(Type::U64, Type::Ptr, lget(u))));
                Ok(dst)
            }
            (ValType::I32 | ValType::U32, ValType::Ptr) => {
                let src_ty = if from == ValType::I32 {
                    Type::I32
                } else {
                    Type::U32
                };
                let dst = fb.add_local(Type::Ptr);
                fb.emit(lset(dst, conv(src_ty, Type::Ptr, lget(val_local))));
                Ok(dst)
            }
            (ValType::Ptr, ValType::I32 | ValType::U32) => {
                let dst_ty = if to == ValType::I32 {
                    Type::I32
                } else {
                    Type::U32
                };
                let dst = fb.add_local(dst_ty);
                fb.emit(lset(dst, conv(Type::Ptr, dst_ty, lget(val_local))));
                Ok(dst)
            }
            _ => Ok(val_local),
        }
    }

    pub(super) fn emit_truthy_local(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        val_local: u32,
        ty: ValType,
    ) -> u32 {
        let dst = fb.add_local(Type::I32);
        match ty {
            ValType::I32 => {
                fb.emit(lset(
                    dst,
                    bin(BinaryOp::Ne, lget(val_local), c_i32(0), Type::I32),
                ));
            }
            ValType::U32 => {
                fb.emit(lset(
                    dst,
                    bin(BinaryOp::Ne, lget(val_local), c_u32(0), Type::U32),
                ));
            }
            ValType::F64 => {
                let nz = bin(BinaryOp::Ne, lget(val_local), c_f64(0.0), Type::F64);
                let not_nan = bin(BinaryOp::Eq, lget(val_local), lget(val_local), Type::F64);
                fb.emit(lset(dst, bin(BinaryOp::And, nz, not_nan, Type::I32)));
            }
            ValType::Ptr => {
                fb.emit(lset(
                    dst,
                    bin(
                        BinaryOp::Ne,
                        conv(Type::Ptr, Type::U64, lget(val_local)),
                        c_u64(0),
                        Type::U64,
                    ),
                ));
            }
            ValType::JsVal => {
                self.emit_truthy_jsval(fb, ctx.cx_local, val_local, dst);
            }
            ValType::None => {
                fb.emit(lset(dst, c_i32(0)));
            }
        }
        dst
    }

    fn emit_binary(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        op: BinOp,
        lhs: &Expr,
        rhs: &Expr,
        res_ty: ValType,
    ) -> Result<u32, NjvmBackendError> {
        let lhs_needs_gc_root = lhs.ty == ValType::JsVal
            && !matches!(
                lhs.kind,
                ExprKind::Const(
                    ConstLit::Undefined
                        | ConstLit::Null
                        | ConstLit::Bool(_)
                        | ConstLit::I32(_)
                        | ConstLit::U32(_)
                        | ConstLit::F64(_)
                ) | ExprKind::Convert {
                    op: ConvertOp::BoxI32
                        | ConvertOp::BoxU32
                        | ConvertOp::BoxF64
                        | ConvertOp::BoxBool,
                    ..
                }
            );
        let l = self.emit_expr(fb, ctx, lhs)?;
        let saved_l = if lhs_needs_gc_root && super::expr_may_allocate(rhs) {
            Some(ctx.push_temp_roots(fb, &[lget(l)]))
        } else {
            None
        };
        let r = self.emit_expr(fb, ctx, rhs)?;
        if let Some(s) = saved_l {
            ctx.pop_temp_roots(fb, s);
        }

        match op {
            BinOp::JsAdd => self.emit_js_add(fb, ctx, l, lhs, r, rhs),
            BinOp::JsEq => self.emit_js_eq(fb, ctx, l, lhs, r, rhs),
            BinOp::JsStrictEq => Ok(self.emit_strict_eq_locals(fb, ctx, l, lhs.ty, r, rhs.ty)),
            BinOp::JsLt | BinOp::JsLe | BinOp::JsGt | BinOp::JsGe => {
                let cmp_op = match op {
                    BinOp::JsLt => 0,
                    BinOp::JsLe => 1,
                    BinOp::JsGt => 2,
                    BinOp::JsGe => 3,
                    _ => unreachable!(),
                };
                self.emit_js_cmp(fb, ctx, cmp_op, l, lhs, r, rhs)
            }
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => {
                let li = self.emit_coerce_local(fb, ctx, l, lhs.ty, ValType::I32, lhs)?;
                let ri = self.emit_coerce_local(fb, ctx, r, rhs.ty, ValType::I32, rhs)?;
                let dst = fb.add_local(Type::I32);
                let expr_val = match op {
                    BinOp::BitAnd => bin(BinaryOp::And, lget(li), lget(ri), Type::I32),
                    BinOp::BitOr => bin(BinaryOp::Or, lget(li), lget(ri), Type::I32),
                    BinOp::BitXor => bin(BinaryOp::Xor, lget(li), lget(ri), Type::I32),
                    BinOp::Shl => bin(
                        BinaryOp::Shl,
                        lget(li),
                        bin(BinaryOp::And, lget(ri), c_i32(31), Type::I32),
                        Type::I32,
                    ),
                    BinOp::Shr => bin(
                        BinaryOp::Shr,
                        lget(li),
                        bin(BinaryOp::And, lget(ri), c_i32(31), Type::I32),
                        Type::I32,
                    ),
                    _ => unreachable!(),
                };
                fb.emit(lset(dst, expr_val));
                Ok(dst)
            }
            BinOp::UShr => {
                let lu = self.emit_coerce_local(fb, ctx, l, lhs.ty, ValType::U32, lhs)?;
                let ru = self.emit_coerce_local(fb, ctx, r, rhs.ty, ValType::U32, rhs)?;
                let dst = fb.add_local(Type::U32);
                fb.emit(lset(
                    dst,
                    bin(
                        BinaryOp::Shr,
                        lget(lu),
                        bin(BinaryOp::And, lget(ru), c_u32(31), Type::U32),
                        Type::U32,
                    ),
                ));
                Ok(dst)
            }
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                let nop = match op {
                    BinOp::Eq => BinaryOp::Eq,
                    BinOp::Ne => BinaryOp::Ne,
                    BinOp::Lt => BinaryOp::Lt,
                    BinOp::Le => BinaryOp::Le,
                    BinOp::Gt => BinaryOp::Gt,
                    BinOp::Ge => BinaryOp::Ge,
                    _ => unreachable!(),
                };
                let dst = fb.add_local(Type::I32);
                if lhs.ty == ValType::I32 && rhs.ty == ValType::I32 {
                    fb.emit(lset(dst, bin(nop, lget(l), lget(r), Type::I32)));
                } else if lhs.ty == ValType::U32 && rhs.ty == ValType::U32 {
                    fb.emit(lset(dst, bin(nop, lget(l), lget(r), Type::U32)));
                } else {
                    let lf = self.emit_coerce_local(fb, ctx, l, lhs.ty, ValType::F64, lhs)?;
                    let rf = self.emit_coerce_local(fb, ctx, r, rhs.ty, ValType::F64, rhs)?;
                    fb.emit(lset(dst, bin(nop, lget(lf), lget(rf), Type::F64)));
                }
                Ok(dst)
            }
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem => {
                if res_ty == ValType::I32 {
                    let li = self.emit_coerce_local(fb, ctx, l, lhs.ty, ValType::I32, lhs)?;
                    let ri = self.emit_coerce_local(fb, ctx, r, rhs.ty, ValType::I32, rhs)?;
                    let dst = fb.add_local(Type::I32);
                    match op {
                        BinOp::Add => {
                            fb.emit(lset(dst, bin(BinaryOp::Add, lget(li), lget(ri), Type::I32)))
                        }
                        BinOp::Sub => {
                            fb.emit(lset(dst, bin(BinaryOp::Sub, lget(li), lget(ri), Type::I32)))
                        }
                        BinOp::Mul => {
                            fb.emit(lset(dst, bin(BinaryOp::Mul, lget(li), lget(ri), Type::I32)))
                        }
                        BinOp::Div => {
                            let df = fb.add_local(Type::F64);
                            fb.emit(lset(
                                df,
                                bin(
                                    BinaryOp::Div,
                                    conv(Type::I32, Type::F64, lget(li)),
                                    conv(Type::I32, Type::F64, lget(ri)),
                                    Type::F64,
                                ),
                            ));
                            self.emit_f64_to_i32(fb, df, dst);
                        }
                        BinOp::Rem => {
                            let slow = fb.fresh_label();
                            let done = fb.fresh_label();
                            fb.emit(Op::JmpIf {
                                cond: bin(BinaryOp::Le, lget(ri), c_i32(0), Type::I32),
                                target: slow,
                            });
                            fb.emit(lset(dst, bin(BinaryOp::Rem, lget(li), lget(ri), Type::I32)));
                            fb.emit(Op::Jmp { target: done });
                            fb.emit_label(slow);
                            let fn_fmod = self.mb.fn_fmod();
                            let df = fb.add_local(Type::F64);
                            fb.emit(call_c_op(
                                fn_fmod,
                                vec![
                                    conv(Type::I32, Type::F64, lget(li)),
                                    conv(Type::I32, Type::F64, lget(ri)),
                                ],
                                Some(df),
                            ));
                            self.emit_f64_to_i32(fb, df, dst);
                            fb.emit_label(done);
                        }
                        _ => unreachable!(),
                    }
                    Ok(dst)
                } else {
                    let lf = self.emit_coerce_local(fb, ctx, l, lhs.ty, ValType::F64, lhs)?;
                    let rf = self.emit_coerce_local(fb, ctx, r, rhs.ty, ValType::F64, rhs)?;
                    let dst = fb.add_local(Type::F64);
                    match op {
                        BinOp::Add => {
                            fb.emit(lset(dst, bin(BinaryOp::Add, lget(lf), lget(rf), Type::F64)))
                        }
                        BinOp::Sub => {
                            fb.emit(lset(dst, bin(BinaryOp::Sub, lget(lf), lget(rf), Type::F64)))
                        }
                        BinOp::Mul => {
                            fb.emit(lset(dst, bin(BinaryOp::Mul, lget(lf), lget(rf), Type::F64)))
                        }
                        BinOp::Div => {
                            fb.emit(lset(dst, bin(BinaryOp::Div, lget(lf), lget(rf), Type::F64)))
                        }
                        BinOp::Rem => {
                            let const_rhs_int: Option<i64> = match rhs.kind {
                                ExprKind::Const(ConstLit::F64(v))
                                    if v.is_finite()
                                        && (1.0..9_007_199_254_740_992.0).contains(&v)
                                        && (v as i64) as f64 == v =>
                                {
                                    Some(v as i64)
                                }
                                ExprKind::Const(ConstLit::I32(v)) if v >= 1 => Some(i64::from(v)),
                                ExprKind::Const(ConstLit::U32(v)) if v >= 1 => Some(i64::from(v)),
                                _ => None,
                            };
                            let lhs_i32_local: Option<u32> = if lhs.ty == ValType::I32 {
                                Some(l)
                            } else if let ExprKind::Convert {
                                op: ConvertOp::I32ToF64,
                                arg,
                            } = &lhs.kind
                            {
                                if let ExprKind::Local(lid) = arg.kind {
                                    ctx.scalar_locals.get(&lid).copied()
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            if let (Some(c), Some(li)) = (const_rhs_int, lhs_i32_local)
                                && c <= i64::from(i32::MAX)
                            {
                                let slow = fb.fresh_label();
                                let done = fb.fresh_label();
                                fb.emit(Op::JmpIf {
                                    cond: bin(BinaryOp::Lt, lget(li), c_i32(0), Type::I32),
                                    target: slow,
                                });
                                let c32 = c as i32;
                                let rem_i32 = if (c32 as u32).is_power_of_two() {
                                    bin(BinaryOp::And, lget(li), c_i32(c32 - 1), Type::I32)
                                } else {
                                    bin(BinaryOp::Rem, lget(li), c_i32(c32), Type::I32)
                                };
                                fb.emit(lset(dst, conv(Type::I32, Type::F64, rem_i32)));
                                fb.emit(Op::Jmp { target: done });
                                fb.emit_label(slow);
                                let fn_fmod = self.mb.fn_fmod();
                                fb.emit(call_c_op(fn_fmod, vec![lget(lf), lget(rf)], Some(dst)));
                                fb.emit_label(done);
                            } else if let Some(c) = const_rhs_int {
                                let slow = fb.fresh_label();
                                let done = fb.fresh_label();
                                fb.emit(Op::JmpIf {
                                    cond: bin(
                                        BinaryOp::Eq,
                                        bin(BinaryOp::Ge, lget(lf), c_f64(0.0), Type::F64),
                                        c_i32(0),
                                        Type::I32,
                                    ),
                                    target: slow,
                                });
                                fb.emit(Op::JmpIf {
                                    cond: bin(
                                        BinaryOp::Ge,
                                        lget(lf),
                                        c_f64(9_007_199_254_740_992.0),
                                        Type::F64,
                                    ),
                                    target: slow,
                                });
                                let ia = fb.add_local(Type::I64);
                                fb.emit(lset(ia, conv(Type::F64, Type::I64, lget(lf))));
                                fb.emit(Op::JmpIf {
                                    cond: bin(
                                        BinaryOp::Ne,
                                        conv(Type::I64, Type::F64, lget(ia)),
                                        lget(lf),
                                        Type::F64,
                                    ),
                                    target: slow,
                                });
                                let rem_i64 = if (c as u64).is_power_of_two() {
                                    bin(BinaryOp::And, lget(ia), c_i64(c - 1), Type::I64)
                                } else {
                                    bin(BinaryOp::Rem, lget(ia), c_i64(c), Type::I64)
                                };
                                fb.emit(lset(dst, conv(Type::I64, Type::F64, rem_i64)));
                                fb.emit(Op::Jmp { target: done });
                                fb.emit_label(slow);
                                let fn_fmod = self.mb.fn_fmod();
                                fb.emit(call_c_op(fn_fmod, vec![lget(lf), lget(rf)], Some(dst)));
                                fb.emit_label(done);
                            } else {
                                let slow = fb.fresh_label();
                                let done = fb.fresh_label();
                                let a_ge0 = bin(BinaryOp::Ge, lget(lf), c_f64(0.0), Type::F64);
                                let b_gt0 = bin(BinaryOp::Gt, lget(rf), c_f64(0.0), Type::F64);
                                let a_lt = bin(
                                    BinaryOp::Lt,
                                    lget(lf),
                                    c_f64(9_007_199_254_740_992.0),
                                    Type::F64,
                                );
                                let b_lt = bin(
                                    BinaryOp::Lt,
                                    lget(rf),
                                    c_f64(9_007_199_254_740_992.0),
                                    Type::F64,
                                );
                                let ok1 = bin(
                                    BinaryOp::And,
                                    bin(BinaryOp::And, a_ge0, b_gt0, Type::I32),
                                    bin(BinaryOp::And, a_lt, b_lt, Type::I32),
                                    Type::I32,
                                );
                                fb.emit(Op::JmpIf {
                                    cond: bin(BinaryOp::Eq, ok1, c_i32(0), Type::I32),
                                    target: slow,
                                });
                                let ia = fb.add_local(Type::I64);
                                let ib = fb.add_local(Type::I64);
                                fb.emit(lset(ia, conv(Type::F64, Type::I64, lget(lf))));
                                fb.emit(lset(ib, conv(Type::F64, Type::I64, lget(rf))));
                                let eq_a = bin(
                                    BinaryOp::Eq,
                                    conv(Type::I64, Type::F64, lget(ia)),
                                    lget(lf),
                                    Type::F64,
                                );
                                let eq_b = bin(
                                    BinaryOp::Eq,
                                    conv(Type::I64, Type::F64, lget(ib)),
                                    lget(rf),
                                    Type::F64,
                                );
                                fb.emit(Op::JmpIf {
                                    cond: bin(
                                        BinaryOp::Eq,
                                        bin(BinaryOp::And, eq_a, eq_b, Type::I32),
                                        c_i32(0),
                                        Type::I32,
                                    ),
                                    target: slow,
                                });
                                fb.emit(lset(
                                    dst,
                                    conv(
                                        Type::I64,
                                        Type::F64,
                                        bin(BinaryOp::Rem, lget(ia), lget(ib), Type::I64),
                                    ),
                                ));
                                fb.emit(Op::Jmp { target: done });
                                fb.emit_label(slow);
                                let fn_fmod = self.mb.fn_fmod();
                                fb.emit(call_c_op(fn_fmod, vec![lget(lf), lget(rf)], Some(dst)));
                                fb.emit_label(done);
                            }
                        }
                        _ => unreachable!(),
                    }
                    Ok(dst)
                }
            }
        }
    }

    fn emit_try_extract_num_jsval(
        &self,
        fb: &mut FnBuilder,
        val_u64: u32,
        out_f64: u32,
        fail: njvm_ir::LabelId,
    ) {
        let is_i32_lbl = fb.fresh_label();
        let ok_lbl = fb.fresh_label();
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(val_u64), c_u64(BOXED_MIN), Type::U64),
            target: is_i32_lbl,
        });
        fb.emit(lset(out_f64, raw_double_expr(lget(val_u64))));
        fb.emit(Op::Jmp { target: ok_lbl });
        fb.emit_label(is_i32_lbl);
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                bin(BinaryOp::Shr, lget(val_u64), c_u64(48), Type::U64),
                c_u64(TAG_INT32_HI),
                Type::U64,
            ),
            target: fail,
        });
        fb.emit(lset(
            out_f64,
            conv(
                Type::I32,
                Type::F64,
                conv(Type::U64, Type::I32, lget(val_u64)),
            ),
        ));
        fb.emit_label(ok_lbl);
    }

    fn emit_js_add(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        l: u32,
        lhs: &Expr,
        r: u32,
        rhs: &Expr,
    ) -> Result<u32, NjvmBackendError> {
        let dst = fb.add_local(Type::U64);
        let slow = fb.fresh_label();
        let done = fb.fresh_label();
        let a = fb.add_local(Type::F64);
        let b = fb.add_local(Type::F64);
        let const_boxed_f64 = |e: &Expr| -> Option<f64> {
            match &e.kind {
                ExprKind::Const(ConstLit::I32(v)) => Some(f64::from(*v)),
                ExprKind::Const(ConstLit::U32(v)) => Some(f64::from(*v)),
                ExprKind::Const(ConstLit::F64(v)) => Some(*v),
                ExprKind::Convert {
                    op: ConvertOp::BoxI32 | ConvertOp::BoxU32 | ConvertOp::BoxF64,
                    arg,
                } => match arg.kind {
                    ExprKind::Const(ConstLit::I32(v)) => Some(f64::from(v)),
                    ExprKind::Const(ConstLit::U32(v)) => Some(f64::from(v)),
                    ExprKind::Const(ConstLit::F64(v)) => Some(v),
                    _ => None,
                },
                _ => None,
            }
        };
        if let Some(cv) = const_boxed_f64(lhs) {
            fb.emit(lset(a, c_f64(cv)));
        } else {
            match lhs.ty {
                ValType::F64 => fb.emit(lset(a, lget(l))),
                ValType::I32 => fb.emit(lset(a, conv(Type::I32, Type::F64, lget(l)))),
                ValType::U32 => fb.emit(lset(a, conv(Type::U32, Type::F64, lget(l)))),
                ValType::JsVal => self.emit_try_extract_num_jsval(fb, l, a, slow),
                _ => fb.emit(Op::Jmp { target: slow }),
            }
        }
        if let Some(cv) = const_boxed_f64(rhs) {
            fb.emit(lset(b, c_f64(cv)));
        } else {
            match rhs.ty {
                ValType::F64 => fb.emit(lset(b, lget(r))),
                ValType::I32 => fb.emit(lset(b, conv(Type::I32, Type::F64, lget(r)))),
                ValType::U32 => fb.emit(lset(b, conv(Type::U32, Type::F64, lget(r)))),
                ValType::JsVal => self.emit_try_extract_num_jsval(fb, r, b, slow),
                _ => fb.emit(Op::Jmp { target: slow }),
            }
        }
        let sum_f = fb.add_local(Type::F64);
        fb.emit(lset(sum_f, bin(BinaryOp::Add, lget(a), lget(b), Type::F64)));
        fb.emit_box_f64_into(lget(sum_f), dst);
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(slow);
        let lb = self.emit_box_jsval(fb, ctx, l, lhs)?;
        let rb = self.emit_box_jsval(fb, ctx, r, rhs)?;
        let saved = ctx.push_temp_roots(fb, &[lget(lb), lget(rb)]);
        let fn_add = self.mb.fn_add();
        fb.emit(call_c_op(
            fn_add,
            vec![
                lget(ctx.cx_local),
                lget(lb),
                lget(rb),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        self.emit_refresh_fast_buffers(fb, ctx);
        fb.emit_label(done);
        Ok(dst)
    }

    fn emit_js_eq(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        l: u32,
        lhs: &Expr,
        r: u32,
        rhs: &Expr,
    ) -> Result<u32, NjvmBackendError> {
        let lb = self.emit_box_jsval(fb, ctx, l, lhs)?;
        let rb = self.emit_box_jsval(fb, ctx, r, rhs)?;
        let dst = fb.add_local(Type::I32);
        let slow = fb.fresh_label();
        let done = fb.fresh_label();
        let same_non_f64 = fb.fresh_label();
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::And,
                bin(BinaryOp::Eq, lget(lb), lget(rb), Type::U64),
                bin(BinaryOp::Ge, lget(lb), c_u64(BOXED_MIN), Type::U64),
                Type::I32,
            ),
            target: same_non_f64,
        });
        let a = fb.add_local(Type::F64);
        let b = fb.add_local(Type::F64);
        self.emit_try_extract_num_jsval(fb, lb, a, slow);
        self.emit_try_extract_num_jsval(fb, rb, b, slow);
        fb.emit(lset(dst, bin(BinaryOp::Eq, lget(a), lget(b), Type::F64)));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(same_non_f64);
        fb.emit(lset(dst, c_i32(1)));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(slow);
        let saved = ctx.push_temp_roots(fb, &[lget(lb), lget(rb)]);
        let fn_eq = self.mb.fn_eq();
        fb.emit(call_c_op(
            fn_eq,
            vec![
                lget(ctx.cx_local),
                lget(lb),
                lget(rb),
                fb.frame_ptr(ctx.scratch_u8_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit(lset(
            dst,
            bin(
                BinaryOp::Ne,
                conv(
                    Type::U8,
                    Type::I32,
                    load(MemType::U8, fb.frame_ptr(ctx.scratch_u8_off), 0, 1),
                ),
                c_i32(0),
                Type::I32,
            ),
        ));
        self.emit_refresh_fast_buffers(fb, ctx);
        fb.emit_label(done);
        Ok(dst)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_js_cmp(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        cmp_op: i32,
        l: u32,
        lhs: &Expr,
        r: u32,
        rhs: &Expr,
    ) -> Result<u32, NjvmBackendError> {
        let lb = self.emit_box_jsval(fb, ctx, l, lhs)?;
        let rb = self.emit_box_jsval(fb, ctx, r, rhs)?;
        let dst = fb.add_local(Type::I32);
        let slow = fb.fresh_label();
        let done = fb.fresh_label();
        let a = fb.add_local(Type::F64);
        let b = fb.add_local(Type::F64);
        self.emit_try_extract_num_jsval(fb, lb, a, slow);
        self.emit_try_extract_num_jsval(fb, rb, b, slow);
        let nop = match cmp_op {
            0 => BinaryOp::Lt,
            1 => BinaryOp::Le,
            2 => BinaryOp::Gt,
            _ => BinaryOp::Ge,
        };
        fb.emit(lset(dst, bin(nop, lget(a), lget(b), Type::F64)));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(slow);
        let saved = ctx.push_temp_roots(fb, &[lget(lb), lget(rb)]);
        let fn_cmp = self.mb.fn_cmp();
        fb.emit(call_c_op(
            fn_cmp,
            vec![
                lget(ctx.cx_local),
                c_i32(cmp_op),
                lget(lb),
                lget(rb),
                fb.frame_ptr(ctx.scratch_u8_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit(lset(
            dst,
            bin(
                BinaryOp::Ne,
                conv(
                    Type::U8,
                    Type::I32,
                    load(MemType::U8, fb.frame_ptr(ctx.scratch_u8_off), 0, 1),
                ),
                c_i32(0),
                Type::I32,
            ),
        ));
        self.emit_refresh_fast_buffers(fb, ctx);
        fb.emit_label(done);
        Ok(dst)
    }

    fn emit_unary(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        op: UnOp,
        arg: &Expr,
        res_ty: ValType,
    ) -> Result<u32, NjvmBackendError> {
        let a = self.emit_expr(fb, ctx, arg)?;
        match op {
            UnOp::Neg => {
                if res_ty == ValType::I32 {
                    let ai = self.emit_coerce_local(fb, ctx, a, arg.ty, ValType::I32, arg)?;
                    let dst = fb.add_local(Type::I32);
                    fb.emit(lset(dst, bin(BinaryOp::Sub, c_i32(0), lget(ai), Type::I32)));
                    Ok(dst)
                } else {
                    let af = self.emit_coerce_local(fb, ctx, a, arg.ty, ValType::F64, arg)?;
                    let dst = fb.add_local(Type::F64);
                    fb.emit(lset(dst, un(UnaryOp::Neg, lget(af), Type::F64)));
                    Ok(dst)
                }
            }
            UnOp::Not => {
                let b = self.emit_truthy_local(fb, ctx, a, arg.ty);
                let dst = fb.add_local(Type::I32);
                fb.emit(lset(dst, bin(BinaryOp::Eq, lget(b), c_i32(0), Type::I32)));
                Ok(dst)
            }
            UnOp::BitNot => {
                let ai = self.emit_coerce_local(fb, ctx, a, arg.ty, ValType::I32, arg)?;
                let dst = fb.add_local(Type::I32);
                fb.emit(lset(dst, un(UnaryOp::Not, lget(ai), Type::I32)));
                Ok(dst)
            }
            UnOp::Abs | UnOp::Floor | UnOp::Ceil | UnOp::Trunc | UnOp::Sqrt => {
                let af = self.emit_coerce_local(fb, ctx, a, arg.ty, ValType::F64, arg)?;
                let dst = fb.add_local(Type::F64);
                let nop = match op {
                    UnOp::Abs => UnaryOp::Abs,
                    UnOp::Floor => UnaryOp::Floor,
                    UnOp::Ceil => UnaryOp::Ceil,
                    UnOp::Trunc => UnaryOp::Trunc,
                    UnOp::Sqrt => UnaryOp::Sqrt,
                    _ => unreachable!(),
                };
                fb.emit(lset(dst, un(nop, lget(af), Type::F64)));
                Ok(dst)
            }
            UnOp::Round => {
                let af = self.emit_coerce_local(fb, ctx, a, arg.ty, ValType::F64, arg)?;
                let dst = fb.add_local(Type::F64);
                let fn_r = self.mb.fn_js_round();
                fb.emit(call_c_op(fn_r, vec![lget(af)], Some(dst)));
                Ok(dst)
            }
            UnOp::JsTruthy => Ok(self.emit_truthy_local(fb, ctx, a, arg.ty)),
            UnOp::JsTypeof => {
                let ab = self.emit_box_jsval(fb, ctx, a, arg)?;
                let dst = fb.add_local(Type::U64);
                let saved = ctx.push_temp_roots(fb, &[lget(ab)]);
                let fn_ty = self.mb.fn_typeof();
                fb.emit(call_c_op(
                    fn_ty,
                    vec![
                        lget(ctx.cx_local),
                        lget(ab),
                        fb.frame_ptr(ctx.scratch_u64_off),
                    ],
                    Some(ctx.st_local),
                ));
                ctx.pop_temp_roots(fb, saved);
                fb.emit_check_status(ctx.st_local, ctx.err_target());
                fb.emit(lset(dst, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
                Ok(dst)
            }
            UnOp::JsToNumber => {
                if arg.ty.is_numeric() {
                    self.emit_coerce_local(fb, ctx, a, arg.ty, ValType::F64, arg)
                } else {
                    let ab = self.emit_box_jsval(fb, ctx, a, arg)?;
                    let dst = fb.add_local(Type::F64);
                    let slow = fb.fresh_label();
                    let done = fb.fresh_label();
                    self.emit_try_extract_num_jsval(fb, ab, dst, slow);
                    fb.emit(Op::Jmp { target: done });
                    fb.emit_label(slow);
                    let saved = ctx.push_temp_roots(fb, &[lget(ab)]);
                    let fn_tn = self.mb.fn_to_number();
                    fb.emit(call_c_op(
                        fn_tn,
                        vec![
                            lget(ctx.cx_local),
                            lget(ab),
                            fb.frame_ptr(ctx.scratch_f64_off),
                        ],
                        Some(ctx.st_local),
                    ));
                    ctx.pop_temp_roots(fb, saved);
                    fb.emit_check_status(ctx.st_local, ctx.err_target());
                    fb.emit(lset(
                        dst,
                        load(MemType::F64, fb.frame_ptr(ctx.scratch_f64_off), 0, 8),
                    ));
                    self.emit_refresh_fast_buffers(fb, ctx);
                    fb.emit_label(done);
                    Ok(dst)
                }
            }
        }
    }

    fn emit_convert(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        op: ConvertOp,
        arg: &Expr,
    ) -> Result<u32, NjvmBackendError> {
        let a = self.emit_expr(fb, ctx, arg)?;
        match op {
            ConvertOp::I32ToF64 | ConvertOp::U32ToF64 => {
                self.emit_coerce_local(fb, ctx, a, arg.ty, ValType::F64, arg)
            }
            ConvertOp::F64ToI32 => self.emit_coerce_local(fb, ctx, a, arg.ty, ValType::I32, arg),
            ConvertOp::F64ToU32 => self.emit_coerce_local(fb, ctx, a, arg.ty, ValType::U32, arg),
            ConvertOp::I32ToU32 => self.emit_coerce_local(fb, ctx, a, arg.ty, ValType::U32, arg),
            ConvertOp::U32ToI32 => self.emit_coerce_local(fb, ctx, a, arg.ty, ValType::I32, arg),
            ConvertOp::BoxI32 => {
                let ai = self.emit_coerce_local(fb, ctx, a, arg.ty, ValType::I32, arg)?;
                let dst = fb.add_local(Type::U64);
                fb.emit(lset(dst, box_i32_expr(lget(ai))));
                Ok(dst)
            }
            ConvertOp::BoxU32 => {
                let au = self.emit_coerce_local(fb, ctx, a, arg.ty, ValType::U32, arg)?;
                let dst = fb.add_local(Type::U64);
                fb.emit(lset(dst, box_u32_expr(lget(au))));
                Ok(dst)
            }
            ConvertOp::BoxF64 => {
                let af = self.emit_coerce_local(fb, ctx, a, arg.ty, ValType::F64, arg)?;
                let dst = fb.add_local(Type::U64);
                fb.emit(lset(dst, box_f64_expr(lget(af))));
                Ok(dst)
            }
            ConvertOp::BoxBool => {
                let ab = self.emit_truthy_local(fb, ctx, a, arg.ty);
                let dst = fb.add_local(Type::U64);
                fb.emit(lset(dst, box_bool_expr(lget(ab))));
                Ok(dst)
            }
            ConvertOp::UnboxI32 => match arg.ty {
                ValType::I32 => Ok(a),
                ValType::U32 => {
                    let dst = fb.add_local(Type::I32);
                    fb.emit(lset(dst, conv(Type::U32, Type::I32, lget(a))));
                    Ok(dst)
                }
                ValType::F64 => {
                    let dst = fb.add_local(Type::I32);
                    self.emit_f64_to_i32(fb, a, dst);
                    Ok(dst)
                }
                _ => {
                    let dst = fb.add_local(Type::I32);
                    self.emit_unbox_i32_ctx(fb, ctx, a, dst);
                    Ok(dst)
                }
            },
            ConvertOp::UnboxF64 => match arg.ty {
                ValType::F64 => Ok(a),
                ValType::I32 => {
                    let dst = fb.add_local(Type::F64);
                    fb.emit(lset(dst, conv(Type::I32, Type::F64, lget(a))));
                    Ok(dst)
                }
                ValType::U32 => {
                    let dst = fb.add_local(Type::F64);
                    fb.emit(lset(dst, conv(Type::U32, Type::F64, lget(a))));
                    Ok(dst)
                }
                _ => {
                    let dst = fb.add_local(Type::F64);
                    self.emit_unbox_f64_ctx(fb, ctx, a, dst);
                    Ok(dst)
                }
            },
            ConvertOp::UnboxBool => Ok(self.emit_truthy_local(fb, ctx, a, arg.ty)),
        }
    }

    pub(super) fn emit_branch_if_falsy(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        cond: &Expr,
        false_target: njvm_ir::LabelId,
    ) -> Result<(), NjvmBackendError> {
        match &cond.kind {
            ExprKind::Logical {
                op: crate::ir::LogicalOp::And,
                lhs,
                rhs,
            } => {
                self.emit_branch_if_falsy(fb, ctx, lhs, false_target)?;
                self.emit_branch_if_falsy(fb, ctx, rhs, false_target)
            }
            ExprKind::Logical {
                op: crate::ir::LogicalOp::Or,
                lhs,
                rhs,
            } => {
                let true_lbl = fb.fresh_label();
                self.emit_branch_if_truthy(fb, ctx, lhs, true_lbl)?;
                self.emit_branch_if_falsy(fb, ctx, rhs, false_target)?;
                fb.emit_label(true_lbl);
                Ok(())
            }
            ExprKind::Unary {
                op: UnOp::JsTruthy,
                arg,
                ..
            } => self.emit_branch_if_falsy(fb, ctx, arg, false_target),
            ExprKind::Unary {
                op: UnOp::Not, arg, ..
            } => self.emit_branch_if_truthy(fb, ctx, arg, false_target),
            _ => {
                let cv = self.emit_expr(fb, ctx, cond)?;
                let cbool = self.emit_truthy_local(fb, ctx, cv, cond.ty);
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Eq, lget(cbool), c_i32(0), Type::I32),
                    target: false_target,
                });
                Ok(())
            }
        }
    }

    pub(super) fn emit_branch_if_truthy(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        cond: &Expr,
        true_target: njvm_ir::LabelId,
    ) -> Result<(), NjvmBackendError> {
        match &cond.kind {
            ExprKind::Logical {
                op: crate::ir::LogicalOp::Or,
                lhs,
                rhs,
            } => {
                self.emit_branch_if_truthy(fb, ctx, lhs, true_target)?;
                self.emit_branch_if_truthy(fb, ctx, rhs, true_target)
            }
            ExprKind::Logical {
                op: crate::ir::LogicalOp::And,
                lhs,
                rhs,
            } => {
                let false_lbl = fb.fresh_label();
                self.emit_branch_if_falsy(fb, ctx, lhs, false_lbl)?;
                self.emit_branch_if_truthy(fb, ctx, rhs, true_target)?;
                fb.emit_label(false_lbl);
                Ok(())
            }
            ExprKind::Unary {
                op: UnOp::JsTruthy,
                arg,
                ..
            } => self.emit_branch_if_truthy(fb, ctx, arg, true_target),
            ExprKind::Unary {
                op: UnOp::Not, arg, ..
            } => self.emit_branch_if_falsy(fb, ctx, arg, true_target),
            _ => {
                let cv = self.emit_expr(fb, ctx, cond)?;
                let cbool = self.emit_truthy_local(fb, ctx, cv, cond.ty);
                fb.emit(Op::JmpIf {
                    cond: bin(BinaryOp::Ne, lget(cbool), c_i32(0), Type::I32),
                    target: true_target,
                });
                Ok(())
            }
        }
    }

    fn emit_logical(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        op: crate::ir::LogicalOp,
        lhs: &Expr,
        rhs: &Expr,
        res_ty: ValType,
    ) -> Result<u32, NjvmBackendError> {
        let lv = self.emit_expr(fb, ctx, lhs)?;
        let lb = self.emit_truthy_local(fb, ctx, lv, lhs.ty);
        let njvm_ty = val_type_to_njvm(res_ty).unwrap_or(Type::I32);
        let dst = fb.add_local(njvm_ty);
        if res_ty != ValType::None {
            fb.emit(lset(dst, default_zero_expr(res_ty)));
        }
        let rhs_lbl = fb.fresh_label();
        let end_lbl = fb.fresh_label();
        let jump_cond = match op {
            crate::ir::LogicalOp::And => bin(BinaryOp::Ne, lget(lb), c_i32(0), Type::I32),
            crate::ir::LogicalOp::Or => bin(BinaryOp::Eq, lget(lb), c_i32(0), Type::I32),
        };
        fb.emit(Op::JmpIf {
            cond: jump_cond,
            target: rhs_lbl,
        });
        if res_ty != ValType::None {
            let lc = self.emit_coerce_local(fb, ctx, lv, lhs.ty, res_ty, lhs)?;
            fb.emit(lset(dst, lget(lc)));
        }
        fb.emit(Op::Jmp { target: end_lbl });
        fb.emit_label(rhs_lbl);
        let rv = self.emit_expr(fb, ctx, rhs)?;
        if res_ty != ValType::None {
            let rc = self.emit_coerce_local(fb, ctx, rv, rhs.ty, res_ty, rhs)?;
            fb.emit(lset(dst, lget(rc)));
        }
        fb.emit_label(end_lbl);
        Ok(dst)
    }

    fn emit_select(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        cond: &Expr,
        then_expr: &Expr,
        else_expr: &Expr,
        res_ty: ValType,
    ) -> Result<u32, NjvmBackendError> {
        let njvm_ty = val_type_to_njvm(res_ty).unwrap_or(Type::I32);
        let dst = fb.add_local(njvm_ty);
        if res_ty != ValType::None {
            fb.emit(lset(dst, default_zero_expr(res_ty)));
        }
        let else_lbl = fb.fresh_label();
        let end_lbl = fb.fresh_label();
        self.emit_branch_if_falsy(fb, ctx, cond, else_lbl)?;
        let tv = self.emit_expr(fb, ctx, then_expr)?;
        if res_ty != ValType::None {
            let tc = self.emit_coerce_local(fb, ctx, tv, then_expr.ty, res_ty, then_expr)?;
            fb.emit(lset(dst, lget(tc)));
        }
        fb.emit(Op::Jmp { target: end_lbl });
        fb.emit_label(else_lbl);
        let ev = self.emit_expr(fb, ctx, else_expr)?;
        if res_ty != ValType::None {
            let ec = self.emit_coerce_local(fb, ctx, ev, else_expr.ty, res_ty, else_expr)?;
            fb.emit(lset(dst, lget(ec)));
        }
        fb.emit_label(end_lbl);
        Ok(dst)
    }

    fn emit_raw_mem_load(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        ptr: &Expr,
        offset: &Expr,
        kind: RawScalarKind,
    ) -> Result<u32, NjvmBackendError> {
        let pv = self.emit_expr(fb, ctx, ptr)?;
        let pf = self.emit_coerce_local(fb, ctx, pv, ptr.ty, ValType::F64, ptr)?;
        let ov = self.emit_expr(fb, ctx, offset)?;
        let oi = self.emit_coerce_local(fb, ctx, ov, offset.ty, ValType::I32, offset)?;
        let base_u64 = conv(Type::F64, Type::U64, lget(pf));
        let off_u64 = conv(Type::I64, Type::U64, conv(Type::I32, Type::I64, lget(oi)));
        let addr = conv(
            Type::U64,
            Type::Ptr,
            bin(BinaryOp::Add, base_u64, off_u64, Type::U64),
        );
        match kind {
            RawScalarKind::I8 => {
                let dst = fb.add_local(Type::I32);
                fb.emit(lset(
                    dst,
                    conv(Type::I8, Type::I32, load(MemType::I8, addr, 0, 1)),
                ));
                Ok(dst)
            }
            RawScalarKind::U8 => {
                let dst = fb.add_local(Type::I32);
                fb.emit(lset(
                    dst,
                    conv(Type::U8, Type::I32, load(MemType::U8, addr, 0, 1)),
                ));
                Ok(dst)
            }
            RawScalarKind::I16 => {
                let dst = fb.add_local(Type::I32);
                fb.emit(lset(
                    dst,
                    conv(Type::I16, Type::I32, load(MemType::I16, addr, 0, 2)),
                ));
                Ok(dst)
            }
            RawScalarKind::U16 => {
                let dst = fb.add_local(Type::I32);
                fb.emit(lset(
                    dst,
                    conv(Type::U16, Type::I32, load(MemType::U16, addr, 0, 2)),
                ));
                Ok(dst)
            }
            RawScalarKind::I32 => {
                let dst = fb.add_local(Type::I32);
                fb.emit(lset(dst, load(MemType::I32, addr, 0, 4)));
                Ok(dst)
            }
            RawScalarKind::U32 => {
                let dst = fb.add_local(Type::U32);
                fb.emit(lset(dst, load_u32(addr, 0)));
                Ok(dst)
            }
            RawScalarKind::Bool => {
                let dst = fb.add_local(Type::I32);
                fb.emit(lset(
                    dst,
                    bin(
                        BinaryOp::Ne,
                        conv(Type::U8, Type::I32, load(MemType::U8, addr, 0, 1)),
                        c_i32(0),
                        Type::I32,
                    ),
                ));
                Ok(dst)
            }
            RawScalarKind::I64 => {
                let dst = fb.add_local(Type::F64);
                fb.emit(lset(
                    dst,
                    conv(Type::I64, Type::F64, load(MemType::I64, addr, 0, 8)),
                ));
                Ok(dst)
            }
            RawScalarKind::U64 => {
                let dst = fb.add_local(Type::F64);
                fb.emit(lset(dst, conv(Type::U64, Type::F64, load_u64(addr, 0))));
                Ok(dst)
            }
            RawScalarKind::F32 => {
                let dst = fb.add_local(Type::F64);
                fb.emit(lset(
                    dst,
                    conv(Type::F32, Type::F64, load(MemType::F32, addr, 0, 4)),
                ));
                Ok(dst)
            }
            RawScalarKind::F64 => {
                let dst = fb.add_local(Type::F64);
                fb.emit(lset(dst, load(MemType::F64, addr, 0, 8)));
                Ok(dst)
            }
            RawScalarKind::Ptr => {
                let dst = fb.add_local(Type::F64);
                fb.emit(lset(
                    dst,
                    conv(
                        Type::U64,
                        Type::F64,
                        conv(Type::Ptr, Type::U64, load(MemType::Ptr, addr, 0, 8)),
                    ),
                ));
                Ok(dst)
            }
        }
    }

    fn emit_raw_mem_store(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        ptr: &Expr,
        offset: &Expr,
        value: &Expr,
        kind: RawScalarKind,
    ) -> Result<u32, NjvmBackendError> {
        let pv = self.emit_expr(fb, ctx, ptr)?;
        let pf = self.emit_coerce_local(fb, ctx, pv, ptr.ty, ValType::F64, ptr)?;
        let ov = self.emit_expr(fb, ctx, offset)?;
        let oi = self.emit_coerce_local(fb, ctx, ov, offset.ty, ValType::I32, offset)?;
        let vv = self.emit_expr(fb, ctx, value)?;
        let base_u64 = conv(Type::F64, Type::U64, lget(pf));
        let off_u64 = conv(Type::I64, Type::U64, conv(Type::I32, Type::I64, lget(oi)));
        let addr = conv(
            Type::U64,
            Type::Ptr,
            bin(BinaryOp::Add, base_u64, off_u64, Type::U64),
        );
        if kind == RawScalarKind::Bool {
            let vb = self.emit_truthy_local(fb, ctx, vv, value.ty);
            fb.emit(store(
                MemType::U8,
                addr,
                conv(Type::I32, Type::U32, lget(vb)),
                0,
                1,
            ));
        } else {
            let vf = self.emit_coerce_local(fb, ctx, vv, value.ty, ValType::F64, value)?;
            match kind {
                RawScalarKind::I8 => {
                    let i = fb.add_local(Type::I32);
                    self.emit_f64_to_i32(fb, vf, i);
                    fb.emit(store(MemType::I8, addr, lget(i), 0, 1));
                }
                RawScalarKind::U8 => {
                    let i = fb.add_local(Type::I32);
                    self.emit_f64_to_i32(fb, vf, i);
                    fb.emit(store(
                        MemType::U8,
                        addr,
                        conv(Type::I32, Type::U32, lget(i)),
                        0,
                        1,
                    ));
                }
                RawScalarKind::I16 => {
                    let i = fb.add_local(Type::I32);
                    self.emit_f64_to_i32(fb, vf, i);
                    fb.emit(store(MemType::I16, addr, lget(i), 0, 2));
                }
                RawScalarKind::U16 => {
                    let i = fb.add_local(Type::I32);
                    self.emit_f64_to_i32(fb, vf, i);
                    fb.emit(store(
                        MemType::U16,
                        addr,
                        conv(Type::I32, Type::U32, lget(i)),
                        0,
                        2,
                    ));
                }
                RawScalarKind::I32 => {
                    let i = fb.add_local(Type::I32);
                    self.emit_f64_to_i32(fb, vf, i);
                    fb.emit(store(MemType::I32, addr, lget(i), 0, 4));
                }
                RawScalarKind::U32 => {
                    let i = fb.add_local(Type::I32);
                    self.emit_f64_to_i32(fb, vf, i);
                    fb.emit(store(
                        MemType::I32,
                        addr,
                        conv(Type::I32, Type::U32, lget(i)),
                        0,
                        4,
                    ));
                }
                RawScalarKind::I64 => {
                    fb.emit(store(
                        MemType::I64,
                        addr,
                        conv(Type::F64, Type::I64, lget(vf)),
                        0,
                        8,
                    ));
                }
                RawScalarKind::U64 => {
                    fb.emit(store(
                        MemType::I64,
                        addr,
                        conv(Type::F64, Type::U64, lget(vf)),
                        0,
                        8,
                    ));
                }
                RawScalarKind::F32 => {
                    fb.emit(store(
                        MemType::F32,
                        addr,
                        conv(Type::F64, Type::F32, lget(vf)),
                        0,
                        4,
                    ));
                }
                RawScalarKind::F64 => {
                    fb.emit(store(MemType::F64, addr, lget(vf), 0, 8));
                }
                RawScalarKind::Ptr => {
                    fb.emit(store(
                        MemType::Ptr,
                        addr,
                        conv(Type::U64, Type::Ptr, conv(Type::F64, Type::U64, lget(vf))),
                        0,
                        8,
                    ));
                }
                RawScalarKind::Bool => unreachable!(),
            }
        }
        let dst = fb.add_local(Type::U64);
        fb.emit(lset(dst, c_u64(VAL_UNDEFINED)));
        Ok(dst)
    }

    fn emit_soa_push(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        soa: crate::ir::SoaId,
        fields: &[Expr],
    ) -> Result<u32, NjvmBackendError> {
        let mut fvals = Vec::with_capacity(fields.len());
        for fexpr in fields {
            let fv = self.emit_expr(fb, ctx, fexpr)?;
            let ff = self.emit_coerce_local(fb, ctx, fv, fexpr.ty, ValType::F64, fexpr)?;
            fvals.push(ff);
        }
        let b = ctx.soa_bindings[&soa];
        let len_l = fb.add_local(Type::U32);
        let cap_l = fb.add_local(Type::U32);
        fb.emit(lset(len_l, load_u32(fb.frame_ptr(b.buf_off), SOA_LEN)));
        fb.emit(lset(cap_l, load_u32(fb.frame_ptr(b.buf_off), SOA_CAP)));
        let no_grow = fb.fresh_label();
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Lt, lget(len_l), lget(cap_l), Type::U32),
            target: no_grow,
        });
        let fn_grow = self.mb.fn_soa_grow();
        fb.emit(call_c_op(fn_grow, vec![fb.frame_ptr(b.buf_off)], None));
        fb.emit(lset(cap_l, load_u32(fb.frame_ptr(b.buf_off), SOA_CAP)));
        fb.emit_label(no_grow);

        let data_ptr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            data_ptr,
            load(MemType::Ptr, fb.frame_ptr(b.buf_off), SOA_DATA, 8),
        ));
        for (fi, &fl) in fvals.iter().enumerate() {
            let col_off = bin(
                BinaryOp::Mul,
                c_u64(fi as u64),
                conv(Type::U32, Type::U64, lget(cap_l)),
                Type::U64,
            );
            let elem_idx = bin(
                BinaryOp::Add,
                col_off,
                conv(Type::U32, Type::U64, lget(len_l)),
                Type::U64,
            );
            let elem_ptr = ptr_add_u64(
                lget(data_ptr),
                bin(BinaryOp::Mul, elem_idx, c_u64(8), Type::U64),
            );
            fb.emit(store(MemType::F64, elem_ptr, lget(fl), 0, 8));
        }
        let new_len = fb.add_local(Type::U32);
        fb.emit(lset(
            new_len,
            bin(BinaryOp::Add, lget(len_l), c_u32(1), Type::U32),
        ));
        fb.emit(store(
            MemType::I32,
            fb.frame_ptr(b.buf_off),
            lget(new_len),
            SOA_LEN,
            4,
        ));
        let dst = fb.add_local(Type::I32);
        fb.emit(lset(dst, conv(Type::U32, Type::I32, lget(new_len))));
        Ok(dst)
    }

    fn emit_soa_get(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        soa: crate::ir::SoaId,
        index: &Expr,
        field: u32,
    ) -> Result<u32, NjvmBackendError> {
        let iv = self.emit_expr(fb, ctx, index)?;
        let ii = self.emit_coerce_local(fb, ctx, iv, index.ty, ValType::I32, index)?;
        let dst = fb.add_local(Type::F64);
        let oob = fb.fresh_label();
        let done = fb.fresh_label();
        let idx_u32 = conv(Type::I32, Type::U32, lget(ii));
        let (data_ptr, len_u32, cap_u64) = if let Some(hs) = ctx.fast_soas.get(&soa).copied() {
            (
                lget(hs.data_local),
                lget(hs.len_local),
                lget(hs.cap_u64_local),
            )
        } else {
            let b = ctx.soa_bindings[&soa];
            (
                load(MemType::Ptr, fb.frame_ptr(b.buf_off), SOA_DATA, 8),
                load_u32(fb.frame_ptr(b.buf_off), SOA_LEN),
                conv(
                    Type::U32,
                    Type::U64,
                    load_u32(fb.frame_ptr(b.buf_off), SOA_CAP),
                ),
            )
        };
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, idx_u32.clone(), len_u32, Type::U32),
            target: oob,
        });
        let idx_u64 = conv(Type::U32, Type::U64, idx_u32);
        let elem_idx = if field == 0 {
            idx_u64
        } else {
            bin(
                BinaryOp::Add,
                bin(BinaryOp::Mul, c_u64(u64::from(field)), cap_u64, Type::U64),
                idx_u64,
                Type::U64,
            )
        };
        let elem_ptr = ptr_add_u64(data_ptr, bin(BinaryOp::Shl, elem_idx, c_u64(3), Type::U64));
        fb.emit(lset(dst, load(MemType::F64, elem_ptr, 0, 8)));
        fb.emit(Op::Jmp { target: done });
        fb.emit_label(oob);
        fb.emit(lset(dst, c_f64(f64::NAN)));
        fb.emit_label(done);
        Ok(dst)
    }

    fn emit_num_str_len(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        value: &Expr,
    ) -> Result<u32, NjvmBackendError> {
        let v = self.emit_expr(fb, ctx, value)?;
        let vf = self.emit_coerce_local(fb, ctx, v, value.ty, ValType::F64, value)?;
        let dst = fb.add_local(Type::F64);
        fb.emit(lset(dst, c_f64(0.0)));
        let slow = fb.fresh_label();
        let done = fb.fresh_label();
        // Inline fast path for exact i32 values (matches tachyon_i32_dec_len, zero FFI).
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                bin(BinaryOp::Ge, lget(vf), c_f64(-2_147_483_648.0), Type::F64),
                c_i32(0),
                Type::I32,
            ),
            target: slow,
        });
        fb.emit(Op::JmpIf {
            cond: bin(BinaryOp::Gt, lget(vf), c_f64(2_147_483_647.0), Type::F64),
            target: slow,
        });
        let iv = fb.add_local(Type::I32);
        fb.emit(lset(iv, conv(Type::F64, Type::I32, lget(vf))));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Ne,
                conv(Type::I32, Type::F64, lget(iv)),
                lget(vf),
                Type::F64,
            ),
            target: slow,
        });
        let iv64 = conv(Type::I32, Type::I64, lget(iv));
        let is_neg = bin(BinaryOp::Lt, lget(iv), c_i32(0), Type::I32);
        let abs64 = fb.add_local(Type::U64);
        fb.emit(lset(
            abs64,
            conv(
                Type::I64,
                Type::U64,
                super::ir_helpers::sel(
                    is_neg.clone(),
                    bin(BinaryOp::Sub, c_i64(0), iv64.clone(), Type::I64),
                    iv64,
                ),
            ),
        ));
        let u = fb.add_local(Type::U32);
        fb.emit(lset(u, conv(Type::U64, Type::U32, lget(abs64))));
        let digits = super::ir_helpers::sel(
            bin(BinaryOp::Lt, lget(u), c_u32(10), Type::U32),
            c_i32(1),
            super::ir_helpers::sel(
                bin(BinaryOp::Lt, lget(u), c_u32(100), Type::U32),
                c_i32(2),
                super::ir_helpers::sel(
                    bin(BinaryOp::Lt, lget(u), c_u32(1_000), Type::U32),
                    c_i32(3),
                    super::ir_helpers::sel(
                        bin(BinaryOp::Lt, lget(u), c_u32(10_000), Type::U32),
                        c_i32(4),
                        super::ir_helpers::sel(
                            bin(BinaryOp::Lt, lget(u), c_u32(100_000), Type::U32),
                            c_i32(5),
                            super::ir_helpers::sel(
                                bin(BinaryOp::Lt, lget(u), c_u32(1_000_000), Type::U32),
                                c_i32(6),
                                super::ir_helpers::sel(
                                    bin(BinaryOp::Lt, lget(u), c_u32(10_000_000), Type::U32),
                                    c_i32(7),
                                    super::ir_helpers::sel(
                                        bin(BinaryOp::Lt, lget(u), c_u32(100_000_000), Type::U32),
                                        c_i32(8),
                                        super::ir_helpers::sel(
                                            bin(
                                                BinaryOp::Lt,
                                                lget(u),
                                                c_u32(1_000_000_000),
                                                Type::U32,
                                            ),
                                            c_i32(9),
                                            c_i32(10),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        );
        let len_i32 = bin(BinaryOp::Add, digits, is_neg, Type::I32);
        fb.emit(lset(dst, conv(Type::I32, Type::F64, len_i32)));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(slow);
        let empty_s = fb.add_local(Type::U64);
        let fn_cs = self.mb.fn_const_string();
        let empty_gid = self.mb.add_rodata(
            format!("__tachyon_empty_{}", self.mb.module.extern_globals.len()),
            b"",
            1,
        );
        fb.emit(call_c_op(
            fn_cs,
            vec![
                lget(ctx.cx_local),
                NExpr::ExternGlobalAddr(empty_gid),
                c_u64(0),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit(lset(
            empty_s,
            load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0),
        ));
        let num_box = fb.add_local(Type::U64);
        fb.emit(lset(num_box, box_f64_expr(lget(vf))));
        let saved = ctx.push_temp_roots(fb, &[lget(empty_s)]);
        let fn_add = self.mb.fn_add();
        fb.emit(call_c_op(
            fn_add,
            vec![
                lget(ctx.cx_local),
                lget(num_box),
                lget(empty_s),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        let tmp_s = fb.add_local(Type::U64);
        fb.emit(lset(tmp_s, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        let saved2 = ctx.push_temp_roots(fb, &[lget(tmp_s)]);
        let fn_len = self.mb.fn_len_get();
        fb.emit(call_c_op(
            fn_len,
            vec![
                lget(ctx.cx_local),
                lget(tmp_s),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved2);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        let raw_len = fb.add_local(Type::U32);
        fb.emit(lset(
            raw_len,
            load_u32(fb.frame_ptr(ctx.scratch_u64_off), 0),
        ));
        fb.emit(lset(dst, conv(Type::U32, Type::F64, lget(raw_len))));
        self.emit_refresh_fast_buffers(fb, ctx);
        fb.emit_label(done);
        Ok(dst)
    }

    fn emit_num_str_char_code_at(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        value: &Expr,
        index: &Expr,
    ) -> Result<u32, NjvmBackendError> {
        let v = self.emit_expr(fb, ctx, value)?;
        let vf = self.emit_coerce_local(fb, ctx, v, value.ty, ValType::F64, value)?;
        let iv = self.emit_expr(fb, ctx, index)?;
        let if64 = self.emit_coerce_local(fb, ctx, iv, index.ty, ValType::F64, index)?;
        let dst = fb.add_local(Type::F64);
        fb.emit(lset(dst, c_f64(f64::NAN)));
        let slow = fb.fresh_label();
        let done = fb.fresh_label();
        let fn_cc = self.mb.fn_i32_dec_char_code_at();
        let ok = fb.add_local(Type::U8);
        fb.emit(call_c_op(
            fn_cc,
            vec![
                lget(ctx.cx_local),
                lget(vf),
                lget(if64),
                fb.frame_ptr(ctx.scratch_f64_off),
            ],
            Some(ok),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(
                BinaryOp::Eq,
                conv(Type::U8, Type::I32, lget(ok)),
                c_i32(0),
                Type::I32,
            ),
            target: slow,
        });
        fb.emit(lset(
            dst,
            load(MemType::F64, fb.frame_ptr(ctx.scratch_f64_off), 0, 8),
        ));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(slow);
        let empty_gid = self.mb.add_rodata(
            format!("__tachyon_empty_{}", self.mb.module.extern_globals.len()),
            b"",
            1,
        );
        let fn_cs = self.mb.fn_const_string();
        fb.emit(call_c_op(
            fn_cs,
            vec![
                lget(ctx.cx_local),
                NExpr::ExternGlobalAddr(empty_gid),
                c_u64(0),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        let empty_s = fb.add_local(Type::U64);
        fb.emit(lset(
            empty_s,
            load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0),
        ));
        let num_box = fb.add_local(Type::U64);
        fb.emit(lset(num_box, box_f64_expr(lget(vf))));
        let saved = ctx.push_temp_roots(fb, &[lget(empty_s)]);
        let fn_add = self.mb.fn_add();
        fb.emit(call_c_op(
            fn_add,
            vec![
                lget(ctx.cx_local),
                lget(num_box),
                lget(empty_s),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        let tmp_s = fb.add_local(Type::U64);
        fb.emit(lset(tmp_s, load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0)));
        let idx_box = fb.add_local(Type::U64);
        fb.emit(lset(idx_box, box_f64_expr(lget(if64))));
        let saved2 = ctx.push_temp_roots(fb, &[lget(tmp_s)]);
        let fn_cca = self.mb.fn_str_char_code_at();
        fb.emit(call_c_op(
            fn_cca,
            vec![
                lget(ctx.cx_local),
                lget(tmp_s),
                lget(idx_box),
                fb.frame_ptr(ctx.scratch_u64_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved2);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        let code_u64 = fb.add_local(Type::U64);
        fb.emit(lset(
            code_u64,
            load_u64(fb.frame_ptr(ctx.scratch_u64_off), 0),
        ));
        self.emit_unbox_f64_helper(
            fb,
            ctx.cx_local,
            code_u64,
            dst,
            ctx.st_local,
            ctx.scratch_f64_off,
            ctx.err_target(),
        );
        self.emit_refresh_fast_buffers(fb, ctx);
        fb.emit_label(done);
        Ok(dst)
    }
}
