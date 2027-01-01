//! Statement lowering for `FnLowerer`.

use tachyon_frontend::syntax::{
    AssignmentOperator, AssignmentTarget, BindingPatternKind, Declaration,
    ExportDefaultDeclarationKind, Expression, ForStatementInit, ImportDeclarationSpecifier,
    ImportOrExportKind, ModuleExportName, SimpleAssignmentTarget, Statement, UpdateOperator,
    VariableDeclaration, VariableDeclarationKind,
};

use tachyon_frontend::{TsTypeHint, TypedArrayKind};

use crate::ir::{BinOp, Expr, LabelId, PropKey, Stmt, SwitchCase, UnOp, ValType};
use crate::module::FallbackReason;

use super::helpers::{apply_compound_assign, binding_val_type, coerce_expr, to_f64_expr};
use super::{FnLowerer, ModuleLowerer};

impl FnLowerer {
    pub(super) fn lower_stmt(
        &mut self,
        m: &mut ModuleLowerer<'_>,
        stmt: &Statement,
    ) -> Result<Vec<Stmt>, FallbackReason> {
        match stmt {
            Statement::EmptyStatement(_) => Ok(Vec::new()),
            Statement::BlockStatement(block) => {
                if block_has_tdz_closure_risk(&block.body) {
                    return Err(FallbackReason::UnsupportedSyntax(
                        "closure before lexical declaration (TDZ)".to_owned(),
                    ));
                }
                let mut body = Vec::new();
                for s in &block.body {
                    body.append(&mut self.lower_stmt(m, s)?);
                }
                Ok(vec![Stmt::block(None, body)])
            }
            Statement::VariableDeclaration(decl) => self.lower_var_decl(m, decl),
            Statement::ExpressionStatement(es) => {
                let mut out = Vec::new();
                let stmt = match &es.expression {
                    Expression::AssignmentExpression(a) => self.lower_assign_stmt(m, a)?,
                    Expression::UpdateExpression(u) => self.lower_update_stmt(m, u)?,
                    other => Stmt::expr(self.lower_expr(m, other)?),
                };
                self.drain_pending(&mut out);
                out.push(stmt);
                Ok(out)
            }
            Statement::IfStatement(if_stmt) => {
                let mut out = Vec::new();
                let cond = self.lower_truthy(m, &if_stmt.test)?;
                self.drain_pending(&mut out);
                let then_body = self.lower_stmt(m, &if_stmt.consequent)?;
                let else_body = match &if_stmt.alternate {
                    Some(alt) => Some(self.lower_stmt(m, alt)?),
                    None => None,
                };
                out.push(Stmt::if_stmt(cond, then_body, else_body));
                Ok(out)
            }
            Statement::WhileStatement(w) => {
                let cond = self.lower_truthy(m, &w.test)?;
                if !self.pending_stmts.is_empty() {
                    let mut cond_stmts = Vec::new();
                    self.drain_pending(&mut cond_stmts);
                    let neg = Expr::unary(UnOp::Not, ValType::I32, cond);
                    cond_stmts.push(Stmt::if_stmt(neg, vec![Stmt::break_stmt(None)], None));
                    let mut body = self.lower_stmt(m, &w.body)?;
                    cond_stmts.append(&mut body);
                    return Ok(vec![Stmt::loop_stmt(None, None, None, cond_stmts)]);
                }
                let body = self.lower_stmt(m, &w.body)?;
                Ok(vec![Stmt::loop_stmt(None, Some(cond), None, body)])
            }
            Statement::DoWhileStatement(dw) => {
                let mut body = self.lower_stmt(m, &dw.body)?;
                let cond = self.lower_truthy(m, &dw.test)?;
                self.drain_pending(&mut body);
                let neg = Expr::unary(UnOp::Not, ValType::I32, cond);
                body.push(Stmt::if_stmt(neg, vec![Stmt::break_stmt(None)], None));
                Ok(vec![Stmt::loop_stmt(None, None, None, body)])
            }
            Statement::ForStatement(f) => {
                let mut out = Vec::new();
                if let Some(init) = &f.init {
                    match init {
                        ForStatementInit::VariableDeclaration(vd) => {
                            out.append(&mut self.lower_var_decl(m, vd)?);
                        }
                        _ => {
                            if let Some(e) = init.as_expression() {
                                let lowered = self.lower_expr(m, e)?;
                                self.drain_pending(&mut out);
                                out.push(Stmt::expr(lowered));
                            }
                        }
                    }
                }
                let cond = match &f.test {
                    Some(t) => {
                        let c = self.lower_truthy(m, t)?;
                        if !self.pending_stmts.is_empty() {
                            return Err(FallbackReason::UnsupportedSyntax(
                                "await/yield in for-loop condition".to_owned(),
                            ));
                        }
                        Some(c)
                    }
                    None => None,
                };
                let update = match &f.update {
                    Some(Expression::AssignmentExpression(a)) => {
                        let mut u = Vec::new();
                        let s = self.lower_assign_stmt(m, a)?;
                        self.drain_pending(&mut u);
                        u.push(s);
                        Some(u)
                    }
                    Some(Expression::UpdateExpression(u)) => {
                        let mut up = Vec::new();
                        let s = self.lower_update_stmt(m, u)?;
                        self.drain_pending(&mut up);
                        up.push(s);
                        Some(up)
                    }
                    Some(u) => {
                        let mut up = Vec::new();
                        let e = self.lower_expr(m, u)?;
                        self.drain_pending(&mut up);
                        up.push(Stmt::expr(e));
                        Some(up)
                    }
                    None => None,
                };
                let body = self.lower_stmt(m, &f.body)?;
                out.push(Stmt::loop_stmt(None, cond, update, body));
                Ok(out)
            }
            Statement::SwitchStatement(sw) => {
                let mut out = Vec::new();
                let subject = self.lower_expr(m, &sw.discriminant)?;
                self.drain_pending(&mut out);
                let mut cases = Vec::new();
                let mut default_body = None;
                let mut default_index = None;
                for c in &sw.cases {
                    let mut body = Vec::new();
                    for s in &c.consequent {
                        body.append(&mut self.lower_stmt(m, s)?);
                    }
                    if let Some(test) = &c.test {
                        let test_expr = self.lower_expr(m, test)?;
                        if !self.pending_stmts.is_empty() {
                            return Err(FallbackReason::UnsupportedSyntax(
                                "await/yield in switch case test".to_owned(),
                            ));
                        }
                        cases.push(SwitchCase {
                            test: test_expr,
                            body,
                        });
                    } else {
                        default_index = Some(cases.len());
                        default_body = Some(body);
                    }
                }
                out.push(Stmt::switch_stmt(
                    None,
                    subject,
                    cases,
                    default_body,
                    default_index,
                ));
                Ok(out)
            }
            Statement::LabeledStatement(labeled) => {
                let label_id = LabelId(self.next_label);
                self.next_label += 1;
                let label_name = labeled.label.name.to_string();
                self.labels.insert(label_name.clone(), label_id);
                let mut inner = self.lower_stmt(m, &labeled.body)?;
                self.labels.remove(&label_name);
                if inner.len() == 1 {
                    match &mut inner[0].kind {
                        crate::ir::StmtKind::Loop { label, .. }
                        | crate::ir::StmtKind::Switch { label, .. }
                        | crate::ir::StmtKind::Block { label, .. } => {
                            *label = Some(label_id);
                            return Ok(inner);
                        }
                        _ => {}
                    }
                }
                Ok(vec![Stmt::block(Some(label_id), inner)])
            }
            Statement::BreakStatement(b) => {
                let label = b
                    .label
                    .as_ref()
                    .and_then(|l| self.labels.get(l.name.as_str()).copied());
                Ok(vec![Stmt::break_stmt(label)])
            }
            Statement::ContinueStatement(c) => {
                let label = c
                    .label
                    .as_ref()
                    .and_then(|l| self.labels.get(l.name.as_str()).copied());
                Ok(vec![Stmt::continue_stmt(label)])
            }
            Statement::ReturnStatement(r) => {
                let mut out = Vec::new();
                let val = match &r.argument {
                    Some(arg) => {
                        let e = self.lower_expr(m, arg)?;
                        self.drain_pending(&mut out);
                        Some(coerce_expr(e, self.return_type))
                    }
                    None => None,
                };
                // For AsyncGenerator, spec requires awaiting the returned value before completing.
                let final_val = if self.coroutine == crate::module::CoroutineKind::AsyncGenerator {
                    if let Some(v) = val {
                        let aw_state = self.next_suspend_state;
                        self.next_suspend_state += 1;
                        let aw_local = self.alloc_temp("aret_aw", ValType::JsVal);
                        out.push(Stmt::suspend(
                            crate::ir::SuspendKind::Await,
                            v,
                            aw_local,
                            aw_state,
                        ));
                        Some(Expr::local(aw_local, ValType::JsVal))
                    } else {
                        None
                    }
                } else {
                    val
                };
                out.push(Stmt::return_stmt(final_val));
                Ok(out)
            }
            Statement::TryStatement(t) => {
                let mut try_body = Vec::new();
                for s in &t.block.body {
                    try_body.append(&mut self.lower_stmt(m, s)?);
                }
                let (catch_local, catch_body) = if let Some(handler) = &t.handler {
                    let cl = if let Some(param) = &handler.param {
                        match &param.pattern.kind {
                            BindingPatternKind::BindingIdentifier(ident) => {
                                let sym = ident.symbol_id.get().map(|s| s.index() as u32);
                                Some(self.alloc_local(
                                    ident.name.to_string(),
                                    ValType::JsVal,
                                    false,
                                    sym,
                                ))
                            }
                            _ => {
                                return Err(FallbackReason::UnsupportedPattern(
                                    "destructured catch parameter".to_owned(),
                                ));
                            }
                        }
                    } else {
                        None
                    };
                    let mut cb = Vec::new();
                    for s in &handler.body.body {
                        cb.append(&mut self.lower_stmt(m, s)?);
                    }
                    (cl, Some(cb))
                } else {
                    (None, None)
                };
                let finally_body = if let Some(fin) = &t.finalizer {
                    let before_fin = self.next_suspend_state;
                    let mut fb = Vec::new();
                    for s in &fin.body {
                        fb.append(&mut self.lower_stmt(m, s)?);
                    }
                    if self.next_suspend_state > before_fin {
                        return Err(FallbackReason::UnsupportedSyntax(
                            "await/yield inside finally block".to_owned(),
                        ));
                    }
                    Some(fb)
                } else {
                    None
                };
                Ok(vec![Stmt::try_stmt(
                    try_body,
                    catch_local,
                    catch_body,
                    finally_body,
                )])
            }
            Statement::ThrowStatement(t) => {
                let mut out = Vec::new();
                let val = self.lower_expr(m, &t.argument)?;
                self.drain_pending(&mut out);
                let boxed = coerce_expr(val, ValType::JsVal);
                out.push(Stmt::throw_stmt(boxed));
                Ok(out)
            }
            Statement::FunctionDeclaration(func) => {
                let name = func.id.as_ref().map(|i| i.name.to_string());
                let ret_ty = m.infer_func_return_type(func.span);
                let fid = m.alloc_func_slot(name.clone(), ret_ty);
                let outer = self.child_outer_scopes();
                let captures = m.lower_function_into(fid, func, &outer);
                if let Some(n) = name {
                    let local = self.alloc_local(n, ValType::JsVal, false, None);
                    let cap_exprs: Vec<Expr> = self.capture_exprs(m, captures);
                    Ok(vec![Stmt::assign_local(
                        local,
                        Expr::make_closure(fid, cap_exprs),
                    )])
                } else {
                    Ok(Vec::new())
                }
            }
            Statement::WithStatement(_) => Err(FallbackReason::WithStatement),
            Statement::ForInStatement(_) => {
                Err(FallbackReason::UnsupportedSyntax("for..in loop".to_owned()))
            }
            Statement::ForOfStatement(_) => {
                Err(FallbackReason::UnsupportedSyntax("for..of loop".to_owned()))
            }
            Statement::ImportDeclaration(imp) => {
                if imp.import_kind == ImportOrExportKind::Type {
                    return Ok(Vec::new());
                }
                if m.is_static_import(imp.source.value.as_str()) {
                    return Ok(Vec::new());
                }
                let spec_sid = m.module.intern_string(imp.source.value.as_str());
                let fx = crate::ir::Effects::CALL | crate::ir::Effects::WRITE_MEM;
                let sym = m.module.intern_abi_symbol(
                    "tachyon_import_module_raw",
                    vec![ValType::JsVal],
                    ValType::JsVal,
                    fx,
                    true,
                );
                let ns_expr =
                    Expr::call_abi(sym, vec![Expr::const_string(spec_sid)], ValType::JsVal, fx);
                let Some(specifiers) = &imp.specifiers else {
                    return Ok(vec![Stmt::expr(ns_expr)]);
                };
                if specifiers.is_empty() {
                    return Ok(vec![Stmt::expr(ns_expr)]);
                }
                let mut out = Vec::new();
                let ns_local = self.alloc_temp("import_ns", ValType::JsVal);
                out.push(Stmt::assign_local(ns_local, ns_expr));
                for sp in specifiers {
                    let (local_name, sym_id, val_expr) = match sp {
                        ImportDeclarationSpecifier::ImportNamespaceSpecifier(ns) => (
                            ns.local.name.to_string(),
                            ns.local.symbol_id.get().map(|s| s.index() as u32),
                            Expr::local(ns_local, ValType::JsVal),
                        ),
                        ImportDeclarationSpecifier::ImportDefaultSpecifier(def) => {
                            let prop_sid = m.module.intern_string("default");
                            (
                                def.local.name.to_string(),
                                def.local.symbol_id.get().map(|s| s.index() as u32),
                                Expr::prop_get(
                                    Expr::local(ns_local, ValType::JsVal),
                                    PropKey::Named(prop_sid),
                                ),
                            )
                        }
                        ImportDeclarationSpecifier::ImportSpecifier(spec) => {
                            let imported_name = match &spec.imported {
                                ModuleExportName::IdentifierName(n) => n.name.as_str(),
                                ModuleExportName::IdentifierReference(n) => n.name.as_str(),
                                ModuleExportName::StringLiteral(s) => s.value.as_str(),
                            };
                            let prop_sid = m.module.intern_string(imported_name);
                            (
                                spec.local.name.to_string(),
                                spec.local.symbol_id.get().map(|s| s.index() as u32),
                                Expr::prop_get(
                                    Expr::local(ns_local, ValType::JsVal),
                                    PropKey::Named(prop_sid),
                                ),
                            )
                        }
                    };
                    if self.shared_globals.contains(&local_name) {
                        let sid = m.module.intern_string(&local_name);
                        out.push(Stmt::assign_global(sid, val_expr));
                    } else {
                        let lid = self.alloc_local(local_name, ValType::JsVal, false, sym_id);
                        out.push(Stmt::assign_local(lid, val_expr));
                    }
                }
                Ok(out)
            }
            Statement::ExportNamedDeclaration(exp) => {
                if exp.export_kind == ImportOrExportKind::Type {
                    return Ok(Vec::new());
                }
                if let Some(src) = &exp.source {
                    if m.is_static_import(src.value.as_str()) {
                        return Ok(Vec::new());
                    }
                    return Err(FallbackReason::UnsupportedSyntax(
                        "re-export declaration".to_owned(),
                    ));
                }
                match &exp.declaration {
                    Some(Declaration::VariableDeclaration(vd)) => self.lower_var_decl(m, vd),
                    Some(Declaration::FunctionDeclaration(func)) => {
                        let name = func.id.as_ref().map(|i| i.name.to_string());
                        if let Some(ref n) = name
                            && m.pre_hoisted_funcs.contains_key(n)
                        {
                            return Ok(Vec::new());
                        }
                        let ret_ty = m.infer_func_return_type(func.span);
                        let fid = m.alloc_func_slot(name.clone(), ret_ty);
                        let outer = self.child_outer_scopes();
                        let captures = m.lower_function_into(fid, func, &outer);
                        if let Some(n) = name {
                            let cap_exprs: Vec<Expr> = self.capture_exprs(m, captures);
                            let closure = Expr::make_closure(fid, cap_exprs);
                            if self.shared_globals.contains(&n) {
                                let sid = m.module.intern_string(&n);
                                Ok(vec![Stmt::assign_global(sid, closure)])
                            } else {
                                let local = self.alloc_local(n, ValType::JsVal, false, None);
                                Ok(vec![Stmt::assign_local(local, closure)])
                            }
                        } else {
                            Ok(Vec::new())
                        }
                    }
                    Some(Declaration::ClassDeclaration(_)) => Err(
                        FallbackReason::UnsupportedSyntax("exported class declaration".to_owned()),
                    ),
                    None => Ok(Vec::new()),
                }
            }
            Statement::ExportDefaultDeclaration(exp) => match &exp.declaration {
                ExportDefaultDeclarationKind::Expression(e) => {
                    let mut out = Vec::new();
                    let v = self.lower_expr(m, e)?;
                    self.drain_pending(&mut out);
                    if let Some(&sid) = m.module_slot_renames.get("default") {
                        out.push(Stmt::assign_global(sid, coerce_expr(v, ValType::JsVal)));
                    } else {
                        out.push(Stmt::expr(v));
                    }
                    Ok(out)
                }
                ExportDefaultDeclarationKind::FunctionDeclaration(func) => {
                    let name = func.id.as_ref().map(|i| i.name.to_string());
                    if let Some(ref n) = name
                        && m.pre_hoisted_funcs.contains_key(n)
                    {
                        return Ok(Vec::new());
                    }
                    let ret_ty = m.infer_func_return_type(func.span);
                    let fid = m.alloc_func_slot(name.clone(), ret_ty);
                    let outer = self.child_outer_scopes();
                    let captures = m.lower_function_into(fid, func, &outer);
                    if let Some(n) = name {
                        let cap_exprs: Vec<Expr> = self.capture_exprs(m, captures);
                        let local = self.alloc_local(n, ValType::JsVal, false, None);
                        Ok(vec![Stmt::assign_local(
                            local,
                            Expr::make_closure(fid, cap_exprs),
                        )])
                    } else {
                        Ok(Vec::new())
                    }
                }
                ExportDefaultDeclarationKind::ClassDeclaration(_) => Err(
                    FallbackReason::UnsupportedSyntax("exported default class".to_owned()),
                ),
            },
            Statement::ClassDeclaration(_) => Err(FallbackReason::UnsupportedSyntax(
                "class declaration".to_owned(),
            )),
            other => Err(FallbackReason::UnsupportedSyntax(format!(
                "{:?}",
                std::mem::discriminant(other)
            ))),
        }
    }

    fn lower_var_decl(
        &mut self,
        m: &mut ModuleLowerer<'_>,
        decl: &VariableDeclaration,
    ) -> Result<Vec<Stmt>, FallbackReason> {
        let mut out = Vec::new();
        for declarator in &decl.declarations {
            let BindingPatternKind::BindingIdentifier(ident) = &declarator.id.kind else {
                return Err(FallbackReason::UnsupportedPattern(
                    "destructured variable declaration".to_owned(),
                ));
            };
            let name = ident.name.to_string();
            let sym = ident.symbol_id.get().map(|s| s.index() as u32);
            let meta = m.bindings.lookup(&name, ident.span, sym);
            let mut ty = meta.map_or(ValType::JsVal, binding_val_type);

            let init_expr = match &declarator.init {
                Some(init) => {
                    let e = self.lower_expr(m, init)?;
                    self.drain_pending(&mut out);
                    Some(e)
                }
                None => None,
            };

            if meta.is_none()
                && let Some(ie) = &init_expr
                && decl.kind == VariableDeclarationKind::Const
                && ie.ty.is_numeric()
            {
                ty = ie.ty;
            }

            if self.shared_globals.contains(&name) {
                let sid = m.global_sid(&name);
                let val = match init_expr {
                    Some(ie) => coerce_expr(ie, ValType::JsVal),
                    None => Expr::const_undefined(),
                };
                out.push(Stmt::assign_global(sid, val));
                continue;
            }
            let local_id = match self.local_by_name.get(&name) {
                Some(&existing) => {
                    if self.locals[existing.0 as usize].ty == ValType::JsVal && ty != ValType::JsVal
                    {
                        self.locals[existing.0 as usize].ty = ty;
                    }
                    existing
                }
                None => self.alloc_local(name.clone(), ty, false, sym),
            };

            if let Some(bm) = meta {
                if !bm.mutated
                    && let Some(cv) = &bm.known_value
                {
                    self.const_values.insert(name.clone(), cv.clone());
                }
                if let Some(TsTypeHint::TypedArray(kind)) = &bm.ts_type {
                    self.typed_arrays.insert(local_id, *kind);
                } else if matches!(bm.ts_type, Some(TsTypeHint::Array(_))) {
                    self.known_arrays.insert(local_id, true);
                }
            }

            if let Some(ie) = init_expr {
                if let crate::ir::ExprKind::NewTypedArray { kind, .. } = ie.kind {
                    self.typed_arrays.insert(local_id, kind);
                } else if matches!(ie.kind, crate::ir::ExprKind::NewArray { .. }) {
                    self.known_arrays.insert(local_id, true);
                }
                let coerced = coerce_expr(ie, ty);
                out.push(Stmt::assign_local(local_id, coerced));
            } else {
                let default_val = match ty {
                    ValType::I32 => Expr::const_i32(0),
                    ValType::U32 => Expr::const_u32(0),
                    ValType::F64 => Expr::const_f64(f64::NAN),
                    _ => Expr::const_undefined(),
                };
                out.push(Stmt::assign_local(local_id, default_val));
            }
        }
        Ok(out)
    }

    pub(super) fn lower_truthy(
        &mut self,
        m: &mut ModuleLowerer<'_>,
        expr: &Expression,
    ) -> Result<Expr, FallbackReason> {
        let lowered = self.lower_expr(m, expr)?;
        Ok(match lowered.ty {
            ValType::I32 | ValType::U32 => lowered,
            ValType::F64 => Expr::unary(UnOp::JsTruthy, ValType::I32, lowered),
            _ => Expr::unary(UnOp::JsTruthy, ValType::I32, lowered),
        })
    }

    fn lower_assign_stmt(
        &mut self,
        m: &mut ModuleLowerer<'_>,
        a: &tachyon_frontend::syntax::AssignmentExpression,
    ) -> Result<Stmt, FallbackReason> {
        let rhs = self.lower_expr(m, &a.right)?;
        match &a.left {
            AssignmentTarget::AssignmentTargetIdentifier(ident) => {
                let name = ident.name.as_str();
                if let Some(&lid) = self.local_by_name.get(name) {
                    let ty = self.locals[lid.0 as usize].ty;
                    let val = apply_compound_assign(a.operator, Expr::local(lid, ty), rhs)?;
                    return Ok(Stmt::assign_local(lid, coerce_expr(val, ty)));
                }
                if let Some((slot, ty)) = self.resolve_upvalue(name) {
                    let val = apply_compound_assign(a.operator, Expr::upvalue_get(slot, ty), rhs)?;
                    return Ok(Stmt::assign_upvalue(slot, coerce_expr(val, ty)));
                }
                let sid = m.module.intern_string(name);
                let val = apply_compound_assign(a.operator, Expr::global_get(sid), rhs)?;
                Ok(Stmt::assign_global(sid, coerce_expr(val, ValType::JsVal)))
            }
            AssignmentTarget::StaticMemberExpression(mem) => {
                let obj = coerce_expr(self.lower_expr(m, &mem.object)?, ValType::JsVal);
                let key_id = m.module.intern_string(mem.property.name.as_str());
                let val = if a.operator == AssignmentOperator::Assign {
                    rhs
                } else {
                    let cur = Expr::prop_get(obj.clone(), PropKey::Named(key_id));
                    apply_compound_assign(a.operator, cur, rhs)?
                };
                Ok(Stmt::prop_set(
                    obj,
                    PropKey::Named(key_id),
                    coerce_expr(val, ValType::JsVal),
                ))
            }
            AssignmentTarget::ComputedMemberExpression(mem) => {
                let obj = coerce_expr(self.lower_expr(m, &mem.object)?, ValType::JsVal);
                let idx = self.lower_expr(m, &mem.expression)?;
                let typed = match obj.kind {
                    crate::ir::ExprKind::Local(lid) => self.typed_arrays.get(&lid).copied(),
                    _ => None,
                };
                if typed.is_some() || idx.ty.is_numeric() {
                    let idx_i32 = if idx.ty.is_numeric() {
                        idx
                    } else {
                        coerce_expr(idx, ValType::I32)
                    };
                    let val = if a.operator == AssignmentOperator::Assign {
                        rhs
                    } else {
                        let cur = Expr::elem_get(obj.clone(), idx_i32.clone(), typed);
                        apply_compound_assign(a.operator, cur, rhs)?
                    };
                    let val_coerced = match typed {
                        Some(TypedArrayKind::Float32 | TypedArrayKind::Float64) => {
                            coerce_expr(val, ValType::F64)
                        }
                        Some(TypedArrayKind::Uint32) => coerce_expr(val, ValType::U32),
                        Some(_) => coerce_expr(val, ValType::I32),
                        None => coerce_expr(val, ValType::JsVal),
                    };
                    Ok(Stmt::elem_set(obj, idx_i32, val_coerced, typed))
                } else {
                    let key = PropKey::Computed(Box::new(coerce_expr(idx, ValType::JsVal)));
                    let val = if a.operator == AssignmentOperator::Assign {
                        rhs
                    } else {
                        let cur = Expr::prop_get(obj.clone(), key.clone());
                        apply_compound_assign(a.operator, cur, rhs)?
                    };
                    Ok(Stmt::prop_set(obj, key, coerce_expr(val, ValType::JsVal)))
                }
            }
            _ => Err(FallbackReason::UnsupportedExpression(
                "destructured assignment target".to_owned(),
            )),
        }
    }

    fn lower_update_stmt(
        &mut self,
        m: &mut ModuleLowerer<'_>,
        u: &tachyon_frontend::syntax::UpdateExpression,
    ) -> Result<Stmt, FallbackReason> {
        let SimpleAssignmentTarget::AssignmentTargetIdentifier(ident) = &u.argument else {
            return Err(FallbackReason::UnsupportedExpression(
                "member update statement".to_owned(),
            ));
        };
        let name = ident.name.as_str();
        let op = match u.operator {
            UpdateOperator::Increment => BinOp::Add,
            UpdateOperator::Decrement => BinOp::Sub,
        };
        if let Some(&lid) = self.local_by_name.get(name) {
            let ty = self.locals[lid.0 as usize].ty;
            let num_ty = if ty.is_numeric() { ty } else { ValType::F64 };
            let one = match num_ty {
                ValType::I32 => Expr::const_i32(1),
                ValType::U32 => Expr::const_u32(1),
                _ => Expr::const_f64(1.0),
            };
            let updated = Expr::binary(op, num_ty, coerce_expr(Expr::local(lid, ty), num_ty), one);
            return Ok(Stmt::assign_local(lid, coerce_expr(updated, ty)));
        }
        if let Some((slot, ty)) = self.resolve_upvalue(name) {
            let num_ty = if ty.is_numeric() { ty } else { ValType::F64 };
            let one = match num_ty {
                ValType::I32 => Expr::const_i32(1),
                ValType::U32 => Expr::const_u32(1),
                _ => Expr::const_f64(1.0),
            };
            let updated = Expr::binary(
                op,
                num_ty,
                coerce_expr(Expr::upvalue_get(slot, ty), num_ty),
                one,
            );
            return Ok(Stmt::assign_upvalue(slot, coerce_expr(updated, ty)));
        }
        let sid = m.module.intern_string(name);
        let cur = to_f64_expr(Expr::global_get(sid));
        let updated = Expr::binary(op, ValType::F64, cur, Expr::const_f64(1.0));
        Ok(Stmt::assign_global(
            sid,
            coerce_expr(updated, ValType::JsVal),
        ))
    }
}

/// Returns true if `stmts` declares a `let`/`const` binding AFTER a nested
/// `FunctionDeclaration` in the same statement list. In that case the nested
/// function can observe the binding before initialization (TDZ) and must throw
/// `ReferenceError`, which requires dynamic lexical TDZ tracking.
pub(super) fn block_has_tdz_closure_risk(stmts: &[Statement]) -> bool {
    let mut saw_nested_fn = false;
    for stmt in stmts {
        match stmt {
            Statement::FunctionDeclaration(_) => {
                saw_nested_fn = true;
            }
            Statement::VariableDeclaration(vd)
                if saw_nested_fn
                    && matches!(
                        vd.kind,
                        VariableDeclarationKind::Let | VariableDeclarationKind::Const
                    ) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}
