//! Expression lowering for `FnLowerer`.

use tachyon_frontend::syntax::{
    Argument, ArrayExpressionElement, AssignmentTarget, BinaryOperator,
    Expression, LogicalOperator, ObjectPropertyKind, PropertyKey, PropertyKind,
    SimpleAssignmentTarget, UnaryOperator, UpdateOperator,
};

use crate::ir::{BinOp, Expr, PropKey, UnOp, ValType};
use crate::module::FallbackReason;

use super::helpers::{
    apply_compound_assign, as_bool_expr, coerce_expr, const_value_to_expr, is_exact_i32,
    to_f64_expr, typed_array_ctor,
};
use super::{FnLowerer, ModuleLowerer};

impl FnLowerer {
    pub(super) fn lower_expr(
        &mut self,
        m: &mut ModuleLowerer<'_>,
        expr: &Expression,
    ) -> Result<Expr, FallbackReason> {
        match expr {
            Expression::ParenthesizedExpression(p) => self.lower_expr(m, &p.expression),
            Expression::NumericLiteral(n) => {
                let v = n.value;
                if is_exact_i32(v) {
                    Ok(Expr::const_i32(v as i32))
                } else {
                    Ok(Expr::const_f64(v))
                }
            }
            Expression::BooleanLiteral(b) => Ok(Expr::const_bool(b.value)),
            Expression::NullLiteral(_) => Ok(Expr::const_null()),
            Expression::StringLiteral(s) => {
                let sid = m.module.intern_string(s.value.as_str());
                Ok(Expr::const_string(sid))
            }
            Expression::ThisExpression(_) => Ok(Expr::this_val()),
            Expression::Identifier(ident) => {
                let name = ident.name.as_str();
                if name == "undefined" && !self.local_by_name.contains_key(name) {
                    return Ok(Expr::const_undefined());
                }
                if let Some(cv) = self.const_values.get(name) {
                    return Ok(const_value_to_expr(m, cv));
                }
                if let Some(&lid) = self.local_by_name.get(name) {
                    let ty = self.locals[lid.0 as usize].ty;
                    return Ok(Expr::local(lid, ty));
                }
                if let Some((slot, ty)) = self.resolve_upvalue(name) {
                    return Ok(Expr::upvalue_get(slot, ty));
                }
                // The `arguments` object is not lowered yet; falling back keeps
                // the function interpreted instead of reading a global that is
                // always undefined.
                if name == "arguments" {
                    return Err(FallbackReason::UnsupportedSyntax(
                        "arguments object".to_owned(),
                    ));
                }
                if let Some(bm) = m.bindings.lookup(name, ident.span, None)
                    && !bm.mutated
                    && let Some(cv) = &bm.known_value
                {
                    return Ok(const_value_to_expr(m, cv));
                }
                let sid = m.module.intern_string(name);
                Ok(Expr::global_get(sid))
            }
            Expression::BinaryExpression(bin) => self.lower_binary(m, bin),
            Expression::LogicalExpression(log) => {
                let lhs = self.lower_expr(m, &log.left)?;
                let before_rhs = self.pending_stmts.len();
                let rhs = self.lower_expr(m, &log.right)?;
                if self.pending_stmts.len() > before_rhs {
                    return Err(FallbackReason::UnsupportedSyntax(
                        "await/yield in short-circuit rhs".to_owned(),
                    ));
                }
                match log.operator {
                    LogicalOperator::And => {
                        let cond = if lhs.ty == ValType::I32 {
                            lhs.clone()
                        } else {
                            Expr::unary(UnOp::JsTruthy, ValType::I32, lhs.clone())
                        };
                        Ok(Expr::select(cond, rhs, lhs))
                    }
                    LogicalOperator::Or => {
                        let cond = if lhs.ty == ValType::I32 {
                            lhs.clone()
                        } else {
                            Expr::unary(UnOp::JsTruthy, ValType::I32, lhs.clone())
                        };
                        Ok(Expr::select(cond, lhs, rhs))
                    }
                    LogicalOperator::Coalesce => Err(FallbackReason::UnsupportedExpression(
                        "nullish coalescing".to_owned(),
                    )),
                }
            }
            Expression::UnaryExpression(u) => self.lower_unary(m, u),
            Expression::UpdateExpression(u) => self.lower_update(m, u),
            Expression::AssignmentExpression(a) => self.lower_assign_expr(m, a),
            Expression::ConditionalExpression(c) => {
                let cond = self.lower_truthy(m, &c.test)?;
                let before_arms = self.pending_stmts.len();
                let then_expr = self.lower_expr(m, &c.consequent)?;
                let else_expr = self.lower_expr(m, &c.alternate)?;
                if self.pending_stmts.len() > before_arms {
                    return Err(FallbackReason::UnsupportedSyntax(
                        "await/yield in conditional branch".to_owned(),
                    ));
                }
                Ok(Expr::select(cond, then_expr, else_expr))
            }
            Expression::ObjectExpression(obj) => {
                let mut key_ids = Vec::with_capacity(obj.properties.len());
                let mut values = Vec::with_capacity(obj.properties.len());
                for prop in &obj.properties {
                    let ObjectPropertyKind::ObjectProperty(p) = prop else {
                        return Err(FallbackReason::UnsupportedExpression(
                            "object spread property".to_owned(),
                        ));
                    };
                    if p.computed || p.kind != PropertyKind::Init {
                        return Err(FallbackReason::UnsupportedExpression(
                            "computed or accessor object property".to_owned(),
                        ));
                    }
                    let key_str = match &p.key {
                        PropertyKey::StaticIdentifier(id) => id.name.to_string(),
                        PropertyKey::StringLiteral(s) => s.value.to_string(),
                        PropertyKey::NumericLiteral(n) => n.value.to_string(),
                        _ => {
                            return Err(FallbackReason::UnsupportedExpression(
                                "unsupported object literal key".to_owned(),
                            ));
                        }
                    };
                    let val = self.lower_expr(m, &p.value)?;
                    let boxed = coerce_expr(val, ValType::JsVal);
                    key_ids.push(m.module.intern_string(&key_str));
                    values.push(boxed);
                }
                let shape = m.module.intern_shape(key_ids);
                Ok(Expr::new_obj(shape, values))
            }
            Expression::ArrayExpression(arr) => {
                let mut elements = Vec::with_capacity(arr.elements.len());
                for elem in &arr.elements {
                    match elem {
                        ArrayExpressionElement::Elision(_) => {
                            elements.push(Expr::const_undefined());
                        }
                        ArrayExpressionElement::SpreadElement(_) => {
                            return Err(FallbackReason::UnsupportedExpression(
                                "array spread element".to_owned(),
                            ));
                        }
                        other => {
                            let Some(e) = other.as_expression() else {
                                return Err(FallbackReason::UnsupportedExpression(
                                    "array element".to_owned(),
                                ));
                            };
                            let lowered = self.lower_expr(m, e)?;
                            elements.push(coerce_expr(lowered, ValType::JsVal));
                        }
                    }
                }
                Ok(Expr::new_array(elements))
            }
            Expression::StaticMemberExpression(mem) => {
                let obj = self.lower_expr(m, &mem.object)?;
                let prop_name = mem.property.name.as_str();
                if prop_name == "length"
                    && let crate::ir::ExprKind::Local(lid) = obj.kind
                    && (self.typed_arrays.contains_key(&lid)
                        || self.known_arrays.contains_key(&lid))
                {
                    return Ok(Expr::len_get(obj));
                }
                let key_id = m.module.intern_string(prop_name);
                Ok(Expr::prop_get(
                    coerce_expr(obj, ValType::JsVal),
                    PropKey::Named(key_id),
                ))
            }
            Expression::ComputedMemberExpression(mem) => {
                let obj = self.lower_expr(m, &mem.object)?;
                let idx = self.lower_expr(m, &mem.expression)?;
                let typed = match obj.kind {
                    crate::ir::ExprKind::Local(lid) => self.typed_arrays.get(&lid).copied(),
                    _ => None,
                };
                if typed.is_some() || idx.ty.is_numeric() {
                    let idx_e = if idx.ty.is_numeric() {
                        idx
                    } else {
                        coerce_expr(idx, ValType::I32)
                    };
                    Ok(Expr::elem_get(
                        coerce_expr(obj, ValType::JsVal),
                        idx_e,
                        typed,
                    ))
                } else {
                    Ok(Expr::prop_get(
                        coerce_expr(obj, ValType::JsVal),
                        PropKey::Computed(Box::new(coerce_expr(idx, ValType::JsVal))),
                    ))
                }
            }
            Expression::CallExpression(call) => self.lower_call(m, call),
            Expression::NewExpression(new_expr) => self.lower_new(m, new_expr),
            Expression::FunctionExpression(func) => {
                let name = func.id.as_ref().map(|i| i.name.to_string());
                // Named FunctionExpression introduces an immutable inner binding for its own
                // name that can be shadowed by a body `var`/`let`/`const` of the same name.
                // If the body declares a variable matching the function's own name (or
                // conflicts with a shared global of that name), fall back to the interpreter
                // so the extra FunctionExpression lexical environment is preserved accurately.
                if let Some(ref fn_name) = name
                    && let Some(ref body_ast) = func.body
                    && body_ast.statements.iter().any(|s| {
                        matches!(s, tachyon_frontend::syntax::Statement::VariableDeclaration(vd)
                            if vd.declarations.iter().any(|d| {
                                matches!(&d.id.kind, tachyon_frontend::syntax::BindingPatternKind::BindingIdentifier(id)
                                    if id.name.as_str() == fn_name.as_str())
                            }))
                    })
                {
                    return Err(FallbackReason::UnsupportedSyntax(
                        "named function expression with shadowed binding".to_owned(),
                    ));
                }
                let ret_ty = m.infer_func_return_type(func.span);
                let fid = m.alloc_func_slot(name, ret_ty);
                let outer = self.child_outer_scopes();
                let captures = m.lower_function_into(fid, func, &outer);
                let cap_exprs = self.capture_exprs(m, captures);
                Ok(Expr::make_closure(fid, cap_exprs))
            }
            Expression::ArrowFunctionExpression(arrow) => {
                let ret_ty = m.infer_func_return_type(arrow.span);
                let fid = m.alloc_func_slot(None, ret_ty);
                let outer = self.child_outer_scopes();
                let captures = m.lower_arrow_into(fid, arrow, &outer);
                let cap_exprs = self.capture_exprs(m, captures);
                Ok(Expr::make_closure(fid, cap_exprs))
            }
            Expression::AwaitExpression(aw) => {
                if !matches!(
                    self.coroutine,
                    crate::module::CoroutineKind::Async
                        | crate::module::CoroutineKind::AsyncGenerator
                ) {
                    return Err(FallbackReason::AsyncFunction);
                }
                let val = self.lower_expr(m, &aw.argument)?;
                let boxed = coerce_expr(val, ValType::JsVal);
                let state_id = self.next_suspend_state;
                self.next_suspend_state += 1;
                let res_local = self.alloc_temp("await", ValType::JsVal);
                self.pending_stmts.push(crate::ir::Stmt::suspend(
                    crate::ir::SuspendKind::Await,
                    boxed,
                    res_local,
                    state_id,
                ));
                Ok(Expr::local(res_local, ValType::JsVal))
            }
            Expression::YieldExpression(y) => {
                if y.delegate {
                    return Err(FallbackReason::GeneratorFunction);
                }
                if !matches!(
                    self.coroutine,
                    crate::module::CoroutineKind::Generator
                        | crate::module::CoroutineKind::AsyncGenerator
                ) {
                    return Err(FallbackReason::GeneratorFunction);
                }
                let val = match &y.argument {
                    Some(arg) => coerce_expr(self.lower_expr(m, arg)?, ValType::JsVal),
                    None => Expr::const_undefined(),
                };
                // For AsyncGenerator, spec requires awaiting the yielded value before yielding.
                let yield_val = if self.coroutine == crate::module::CoroutineKind::AsyncGenerator {
                    let aw_state = self.next_suspend_state;
                    self.next_suspend_state += 1;
                    let aw_local = self.alloc_temp("ayield_aw", ValType::JsVal);
                    self.pending_stmts.push(crate::ir::Stmt::suspend(
                        crate::ir::SuspendKind::Await,
                        val,
                        aw_local,
                        aw_state,
                    ));
                    Expr::local(aw_local, ValType::JsVal)
                } else {
                    val
                };
                let state_id = self.next_suspend_state;
                self.next_suspend_state += 1;
                let res_local = self.alloc_temp("yield", ValType::JsVal);
                self.pending_stmts.push(crate::ir::Stmt::suspend(
                    crate::ir::SuspendKind::Yield,
                    yield_val,
                    res_local,
                    state_id,
                ));
                Ok(Expr::local(res_local, ValType::JsVal))
            }
            Expression::ImportExpression(imp) => {
                let spec = coerce_expr(self.lower_expr(m, &imp.source)?, ValType::JsVal);
                let opts = match &imp.options {
                    Some(o) => coerce_expr(self.lower_expr(m, o)?, ValType::JsVal),
                    None => Expr::const_undefined(),
                };
                let fx = crate::ir::Effects::CALL | crate::ir::Effects::WRITE_MEM;
                let sym = m.module.intern_abi_symbol(
                    "tachyon_dynamic_import_raw",
                    vec![ValType::JsVal, ValType::JsVal],
                    ValType::JsVal,
                    fx,
                    true,
                );
                Ok(Expr::call_abi(sym, vec![spec, opts], ValType::JsVal, fx))
            }
            other => Err(FallbackReason::UnsupportedExpression(format!(
                "{:?}",
                std::mem::discriminant(other)
            ))),
        }
    }

    fn lower_binary(
        &mut self,
        m: &mut ModuleLowerer<'_>,
        bin: &tachyon_frontend::syntax::BinaryExpression,
    ) -> Result<Expr, FallbackReason> {
        let lhs = self.lower_expr(m, &bin.left)?;
        let rhs = self.lower_expr(m, &bin.right)?;
        let both_i32 = lhs.ty == ValType::I32 && rhs.ty == ValType::I32;
        let both_num = lhs.ty.is_numeric() && rhs.ty.is_numeric();

        match bin.operator {
            BinaryOperator::BitwiseAnd
            | BinaryOperator::BitwiseOR
            | BinaryOperator::BitwiseXOR
            | BinaryOperator::ShiftLeft
            | BinaryOperator::ShiftRight
            | BinaryOperator::ShiftRightZeroFill => {
                let op = match bin.operator {
                    BinaryOperator::BitwiseAnd => BinOp::BitAnd,
                    BinaryOperator::BitwiseOR => BinOp::BitOr,
                    BinaryOperator::BitwiseXOR => BinOp::BitXor,
                    BinaryOperator::ShiftLeft => BinOp::Shl,
                    BinaryOperator::ShiftRight => BinOp::Shr,
                    BinaryOperator::ShiftRightZeroFill => BinOp::UShr,
                    _ => unreachable!(),
                };
                let l = coerce_expr(lhs, ValType::I32);
                let r = coerce_expr(rhs, ValType::I32);
                let ty = if op == BinOp::UShr {
                    ValType::U32
                } else {
                    ValType::I32
                };
                Ok(Expr::binary(op, ty, l, r))
            }
            BinaryOperator::Addition => {
                if both_num {
                    Ok(Expr::binary(
                        BinOp::Add,
                        ValType::F64,
                        coerce_expr(lhs, ValType::F64),
                        coerce_expr(rhs, ValType::F64),
                    ))
                } else {
                    Ok(Expr::binary(
                        BinOp::JsAdd,
                        ValType::JsVal,
                        coerce_expr(lhs, ValType::JsVal),
                        coerce_expr(rhs, ValType::JsVal),
                    ))
                }
            }
            BinaryOperator::Subtraction
            | BinaryOperator::Multiplication
            | BinaryOperator::Division
            | BinaryOperator::Remainder => {
                let op = match bin.operator {
                    BinaryOperator::Subtraction => BinOp::Sub,
                    BinaryOperator::Multiplication => BinOp::Mul,
                    BinaryOperator::Division => BinOp::Div,
                    BinaryOperator::Remainder => BinOp::Rem,
                    _ => unreachable!(),
                };
                let l = to_f64_expr(lhs);
                let r = to_f64_expr(rhs);
                Ok(Expr::binary(op, ValType::F64, l, r))
            }
            BinaryOperator::Equality
            | BinaryOperator::Inequality
            | BinaryOperator::StrictEquality
            | BinaryOperator::StrictInequality => {
                let negate = matches!(
                    bin.operator,
                    BinaryOperator::Inequality | BinaryOperator::StrictInequality
                );
                let cmp = if both_i32 {
                    Expr::binary(BinOp::Eq, ValType::I32, lhs, rhs)
                } else if both_num {
                    Expr::binary(
                        BinOp::Eq,
                        ValType::F64,
                        coerce_expr(lhs, ValType::F64),
                        coerce_expr(rhs, ValType::F64),
                    )
                } else {
                    let op = if matches!(
                        bin.operator,
                        BinaryOperator::StrictEquality | BinaryOperator::StrictInequality
                    ) {
                        BinOp::JsStrictEq
                    } else {
                        BinOp::JsEq
                    };
                    Expr::binary(
                        op,
                        ValType::JsVal,
                        coerce_expr(lhs, ValType::JsVal),
                        coerce_expr(rhs, ValType::JsVal),
                    )
                };
                if negate {
                    Ok(as_bool_expr(Expr::unary(UnOp::Not, ValType::I32, cmp)))
                } else {
                    Ok(as_bool_expr(cmp))
                }
            }
            BinaryOperator::LessThan
            | BinaryOperator::LessEqualThan
            | BinaryOperator::GreaterThan
            | BinaryOperator::GreaterEqualThan => {
                if both_i32 {
                    let op = match bin.operator {
                        BinaryOperator::LessThan => BinOp::Lt,
                        BinaryOperator::LessEqualThan => BinOp::Le,
                        BinaryOperator::GreaterThan => BinOp::Gt,
                        BinaryOperator::GreaterEqualThan => BinOp::Ge,
                        _ => unreachable!(),
                    };
                    Ok(as_bool_expr(Expr::binary(op, ValType::I32, lhs, rhs)))
                } else if both_num {
                    let op = match bin.operator {
                        BinaryOperator::LessThan => BinOp::Lt,
                        BinaryOperator::LessEqualThan => BinOp::Le,
                        BinaryOperator::GreaterThan => BinOp::Gt,
                        BinaryOperator::GreaterEqualThan => BinOp::Ge,
                        _ => unreachable!(),
                    };
                    Ok(as_bool_expr(Expr::binary(
                        op,
                        ValType::F64,
                        coerce_expr(lhs, ValType::F64),
                        coerce_expr(rhs, ValType::F64),
                    )))
                } else {
                    let op = match bin.operator {
                        BinaryOperator::LessThan => BinOp::JsLt,
                        BinaryOperator::LessEqualThan => BinOp::JsLe,
                        BinaryOperator::GreaterThan => BinOp::JsGt,
                        BinaryOperator::GreaterEqualThan => BinOp::JsGe,
                        _ => unreachable!(),
                    };
                    Ok(Expr::binary(
                        op,
                        ValType::JsVal,
                        coerce_expr(lhs, ValType::JsVal),
                        coerce_expr(rhs, ValType::JsVal),
                    ))
                }
            }
            other => Err(FallbackReason::UnsupportedExpression(format!(
                "binary operator {other:?}"
            ))),
        }
    }

    fn lower_unary(
        &mut self,
        m: &mut ModuleLowerer<'_>,
        u: &tachyon_frontend::syntax::UnaryExpression,
    ) -> Result<Expr, FallbackReason> {
        let arg = self.lower_expr(m, &u.argument)?;
        match u.operator {
            UnaryOperator::UnaryNegation => {
                let f = to_f64_expr(arg);
                Ok(Expr::unary(UnOp::Neg, ValType::F64, f))
            }
            UnaryOperator::UnaryPlus => Ok(to_f64_expr(arg)),
            UnaryOperator::LogicalNot => {
                Ok(as_bool_expr(Expr::unary(UnOp::Not, ValType::I32, arg)))
            }
            UnaryOperator::BitwiseNot => {
                let i = coerce_expr(arg, ValType::I32);
                Ok(Expr::unary(UnOp::BitNot, ValType::I32, i))
            }
            UnaryOperator::Typeof => Ok(Expr::unary(
                UnOp::JsTypeof,
                ValType::JsVal,
                coerce_expr(arg, ValType::JsVal),
            )),
            UnaryOperator::Void => Ok(Expr::const_undefined()),
            UnaryOperator::Delete => Err(FallbackReason::UnsupportedExpression(
                "delete operator".to_owned(),
            )),
        }
    }

    fn lower_update(
        &mut self,
        _m: &mut ModuleLowerer<'_>,
        u: &tachyon_frontend::syntax::UpdateExpression,
    ) -> Result<Expr, FallbackReason> {
        let SimpleAssignmentTarget::AssignmentTargetIdentifier(ident) = &u.argument else {
            return Err(FallbackReason::UnsupportedExpression(
                "member update expression".to_owned(),
            ));
        };
        let name = ident.name.as_str();
        let Some(&lid) = self.local_by_name.get(name) else {
            return Err(FallbackReason::UnsupportedExpression(
                "non-local update expression".to_owned(),
            ));
        };
        let ty = self.locals[lid.0 as usize].ty;
        let op = match u.operator {
            UpdateOperator::Increment => BinOp::Add,
            UpdateOperator::Decrement => BinOp::Sub,
        };
        let cur = Expr::local(lid, ty);
        let one = match ty {
            ValType::I32 => Expr::const_i32(1),
            ValType::U32 => Expr::const_u32(1),
            _ => Expr::const_f64(1.0),
        };
        let num_ty = if ty.is_numeric() { ty } else { ValType::F64 };
        Ok(Expr::binary(op, num_ty, coerce_expr(cur, num_ty), one))
    }

    fn lower_assign_expr(
        &mut self,
        m: &mut ModuleLowerer<'_>,
        a: &tachyon_frontend::syntax::AssignmentExpression,
    ) -> Result<Expr, FallbackReason> {
        let rhs = self.lower_expr(m, &a.right)?;
        match &a.left {
            AssignmentTarget::AssignmentTargetIdentifier(ident) => {
                let name = ident.name.as_str();
                let (cur, ty) = if let Some(&lid) = self.local_by_name.get(name) {
                    let ty = self.locals[lid.0 as usize].ty;
                    (Expr::local(lid, ty), ty)
                } else if let Some((slot, ty)) = self.resolve_upvalue(name) {
                    (Expr::upvalue_get(slot, ty), ty)
                } else {
                    let sid = m.module.intern_string(name);
                    (Expr::global_get(sid), ValType::JsVal)
                };
                let combined = apply_compound_assign(a.operator, cur, rhs)?;
                Ok(coerce_expr(combined, ty))
            }
            AssignmentTarget::StaticMemberExpression(_) => {
                Err(FallbackReason::UnsupportedExpression(
                    "member assignment in expression position".to_owned(),
                ))
            }
            _ => Err(FallbackReason::UnsupportedExpression(
                "destructured assignment".to_owned(),
            )),
        }
    }

    fn lower_call(
        &mut self,
        m: &mut ModuleLowerer<'_>,
        call: &tachyon_frontend::syntax::CallExpression,
    ) -> Result<Expr, FallbackReason> {
        if let Expression::Identifier(ident) = &call.callee
            && ident.name == "eval"
        {
            return Err(FallbackReason::DirectEval);
        }
        let mut args = Vec::with_capacity(call.arguments.len());
        for arg in &call.arguments {
            match arg {
                Argument::SpreadElement(_) => {
                    return Err(FallbackReason::UnsupportedExpression(
                        "spread call argument".to_owned(),
                    ));
                }
                other => {
                    let Some(e) = other.as_expression() else {
                        return Err(FallbackReason::UnsupportedExpression(
                            "call argument".to_owned(),
                        ));
                    };
                    args.push(self.lower_expr(m, e)?);
                }
            }
        }
        if let Expression::Identifier(ident) = &call.callee
            && !self.local_by_name.contains_key(ident.name.as_str())
            && let Some(&(fid, ret_ty)) = m.named_funcs.get(ident.name.as_str())
            && !matches!(
                m.module.functions[fid.0 as usize].coroutine,
                crate::module::CoroutineKind::Generator | crate::module::CoroutineKind::AsyncGenerator
            )
        {
            return Ok(Expr::call_direct(fid, args, ret_ty));
        }
        if let Expression::StaticMemberExpression(mem) = &call.callee
            && let Expression::Identifier(obj_id) = &mem.object
            && obj_id.name == "Math"
            && !self.local_by_name.contains_key("Math")
            && args.len() == 1
        {
            let unop = match mem.property.name.as_str() {
                "floor" => Some(UnOp::Floor),
                "ceil" => Some(UnOp::Ceil),
                "trunc" => Some(UnOp::Trunc),
                "round" => Some(UnOp::Round),
                "sqrt" => Some(UnOp::Sqrt),
                "abs" => Some(UnOp::Abs),
                _ => None,
            };
            if let Some(op) = unop {
                let arg = to_f64_expr(args.into_iter().next().unwrap());
                return Ok(Expr::unary(op, ValType::F64, arg));
            }
        }
        let (callee, this_arg) = match &call.callee {
            Expression::StaticMemberExpression(mem) => {
                let obj = coerce_expr(self.lower_expr(m, &mem.object)?, ValType::JsVal);
                let key = m.module.intern_string(mem.property.name.as_str());
                let callee = Expr::prop_get(obj.clone(), PropKey::Named(key));
                (callee, Some(obj))
            }
            Expression::ComputedMemberExpression(mem) => {
                let obj = self.lower_expr(m, &mem.object)?;
                let idx = self.lower_expr(m, &mem.expression)?;
                let obj_box = coerce_expr(obj, ValType::JsVal);
                let callee = if idx.ty.is_numeric() {
                    Expr::elem_get(obj_box.clone(), idx, None)
                } else {
                    Expr::prop_get(
                        obj_box.clone(),
                        PropKey::Computed(Box::new(coerce_expr(idx, ValType::JsVal))),
                    )
                };
                (callee, Some(obj_box))
            }
            other => (
                coerce_expr(self.lower_expr(m, other)?, ValType::JsVal),
                None,
            ),
        };
        let boxed_args = args
            .into_iter()
            .map(|a| coerce_expr(a, ValType::JsVal))
            .collect();
        Ok(Expr::call_dynamic(callee, this_arg, boxed_args, false))
    }

    fn lower_new(
        &mut self,
        m: &mut ModuleLowerer<'_>,
        new_expr: &tachyon_frontend::syntax::NewExpression,
    ) -> Result<Expr, FallbackReason> {
        let mut args = Vec::with_capacity(new_expr.arguments.len());
        for arg in &new_expr.arguments {
            let Some(e) = arg.as_expression() else {
                return Err(FallbackReason::UnsupportedExpression(
                    "spread new argument".to_owned(),
                ));
            };
            args.push(self.lower_expr(m, e)?);
        }
        if let Expression::Identifier(ident) = &new_expr.callee
            && let Some(ta_kind) = typed_array_ctor(ident.name.as_str())
        {
            let arg = args
                .into_iter()
                .next()
                .unwrap_or_else(|| Expr::const_i32(0));
            return Ok(Expr::new_typed_array(ta_kind, arg));
        }
        let callee = coerce_expr(self.lower_expr(m, &new_expr.callee)?, ValType::JsVal);
        let boxed_args = args
            .into_iter()
            .map(|a| coerce_expr(a, ValType::JsVal))
            .collect();
        Ok(Expr::call_dynamic(callee, None, boxed_args, true))
    }

}
