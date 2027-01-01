//! Module-level immutable constant global folding (`const_globals`).

use std::collections::{HashMap, HashSet};

use crate::ir::{ConstLit, Effects, Expr, ExprKind, PropKey, Stmt, StmtKind, StringId, ValType};
use crate::module::{AotModule, FunctionLowering};

pub fn run(module: &mut AotModule) {
    if !module
        .functions
        .iter()
        .all(|f| matches!(f.lowering, FunctionLowering::Compiled { .. }))
    {
        return;
    }

    let mut write_counts: HashMap<StringId, usize> = HashMap::new();
    for func in &module.functions {
        if let FunctionLowering::Compiled { body, .. } = &func.lowering {
            count_global_writes(body, &mut write_counts);
        }
    }

    let Some(entry_id) = module.entry_function else { return; };
    let entry_idx = entry_id.0 as usize;
    let Some(entry_fn) = module.functions.get(entry_idx) else {
        return;
    };
    let FunctionLowering::Compiled { body, .. } = &entry_fn.lowering else {
        return;
    };

    let mut const_globals: HashMap<StringId, (ConstLit, ValType)> = HashMap::new();
    let mut poisoned: HashSet<StringId> = HashSet::new();

    for stmt in body {
        match &stmt.kind {
            StmtKind::AssignGlobal { name, value, .. } => {
                if write_counts.get(name).copied().unwrap_or(0) == 1 && !poisoned.contains(name) {
                    if let Some((lit, ty)) = extract_primitive_const(value) {
                        const_globals.insert(*name, (lit, ty));
                        continue;
                    }
                }
                poisoned.insert(*name);
            }
            StmtKind::AssignLocal { value, .. } => {
                if value.fx.contains(Effects::CALL) || value.fx.contains(Effects::WRITE_MEM) {
                    break;
                }
            }
            _ => break,
        }
    }

    if const_globals.is_empty() {
        return;
    }

    for func in &mut module.functions {
        if let FunctionLowering::Compiled { body, .. } = &mut func.lowering {
            rewrite_stmts(body, &const_globals);
        }
    }
}

fn extract_primitive_const(expr: &Expr) -> Option<(ConstLit, ValType)> {
    let inner = match &expr.kind {
        ExprKind::Convert { arg, .. } => arg.as_ref(),
        _ => expr,
    };
    match &inner.kind {
        ExprKind::Const(
            c @ (ConstLit::I32(_)
            | ConstLit::U32(_)
            | ConstLit::F64(_)
            | ConstLit::Bool(_)
            | ConstLit::Null
            | ConstLit::Undefined),
        ) => Some((*c, inner.ty)),
        _ => None,
    }
}

fn count_global_writes(stmts: &[Stmt], counts: &mut HashMap<StringId, usize>) {
    for stmt in stmts {
        match &stmt.kind {
            StmtKind::AssignGlobal { name, .. } => {
                *counts.entry(*name).or_insert(0) += 1;
            }
            StmtKind::Block { body, .. } => count_global_writes(body, counts),
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                count_global_writes(then_body, counts);
                if let Some(eb) = else_body {
                    count_global_writes(eb, counts);
                }
            }
            StmtKind::Loop { update, body, .. } => {
                if let Some(u) = update {
                    count_global_writes(u, counts);
                }
                count_global_writes(body, counts);
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    count_global_writes(&c.body, counts);
                }
                if let Some(d) = default_body {
                    count_global_writes(d, counts);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                count_global_writes(try_body, counts);
                if let Some(cb) = catch_body {
                    count_global_writes(cb, counts);
                }
                if let Some(fb) = finally_body {
                    count_global_writes(fb, counts);
                }
            }
            _ => {}
        }
    }
}

fn rewrite_stmts(stmts: &mut [Stmt], consts: &HashMap<StringId, (ConstLit, ValType)>) {
    for stmt in stmts {
        match &mut stmt.kind {
            StmtKind::Expr(e)
            | StmtKind::AssignLocal { value: e, .. }
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. }
            | StmtKind::Suspend { value: e, .. } => rewrite_expr(e, consts),
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                rewrite_expr(object, consts);
                if let PropKey::Computed(k) = key {
                    rewrite_expr(k, consts);
                }
                rewrite_expr(value, consts);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                rewrite_expr(container, consts);
                rewrite_expr(index, consts);
                rewrite_expr(value, consts);
            }
            StmtKind::SoaSet { index, value, .. } => {
                rewrite_expr(index, consts);
                rewrite_expr(value, consts);
            }
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    rewrite_expr(v, consts);
                }
            }
            StmtKind::Block { body, .. } => rewrite_stmts(body, consts),
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                rewrite_expr(cond, consts);
                rewrite_stmts(then_body, consts);
                if let Some(eb) = else_body {
                    rewrite_stmts(eb, consts);
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond {
                    rewrite_expr(c, consts);
                }
                if let Some(u) = update {
                    rewrite_stmts(u, consts);
                }
                rewrite_stmts(body, consts);
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                rewrite_expr(subject, consts);
                for c in cases {
                    rewrite_expr(&mut c.test, consts);
                    rewrite_stmts(&mut c.body, consts);
                }
                if let Some(d) = default_body {
                    rewrite_stmts(d, consts);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                rewrite_stmts(try_body, consts);
                if let Some(cb) = catch_body {
                    rewrite_stmts(cb, consts);
                }
                if let Some(fb) = finally_body {
                    rewrite_stmts(fb, consts);
                }
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
        }
    }
}

fn rewrite_expr(expr: &mut Expr, consts: &HashMap<StringId, (ConstLit, ValType)>) {
    if let ExprKind::GlobalGet { name } = expr.kind {
        if let Some(&(lit, ty)) = consts.get(&name) {
            if expr.ty == ty {
                expr.kind = ExprKind::Const(lit);
                expr.fx = Effects::NONE;
            } else if expr.ty == ValType::JsVal {
                let inner = Expr {
                    kind: ExprKind::Const(lit),
                    ty,
                    fx: Effects::NONE,
                };
                let conv_op = match ty {
                    ValType::I32 => Some(crate::ir::ConvertOp::BoxI32),
                    ValType::U32 => Some(crate::ir::ConvertOp::BoxU32),
                    ValType::F64 => Some(crate::ir::ConvertOp::BoxF64),
                    _ => None,
                };
                if let Some(op) = conv_op {
                    *expr = Expr::convert(op, inner);
                }
            }
            return;
        }
    }
    match &mut expr.kind {
        ExprKind::Const(_)
        | ExprKind::Local(_)
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::This => {}
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Logical { lhs, rhs, .. } => {
            rewrite_expr(lhs, consts);
            rewrite_expr(rhs, consts);
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. } => rewrite_expr(arg, consts),
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            rewrite_expr(cond, consts);
            rewrite_expr(then_expr, consts);
            rewrite_expr(else_expr, consts);
        }
        ExprKind::NewObj { values, .. } => {
            for v in values {
                rewrite_expr(v, consts);
            }
        }
        ExprKind::NewArray { elements, .. } => {
            for e in elements {
                rewrite_expr(e, consts);
            }
        }
        ExprKind::PropGet { object, key, .. } => {
            rewrite_expr(object, consts);
            if let PropKey::Computed(k) = key {
                rewrite_expr(k, consts);
            }
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            rewrite_expr(container, consts);
            rewrite_expr(index, consts);
        }
        ExprKind::LenGet { container } => rewrite_expr(container, consts),
        ExprKind::CallDirect { args, .. } | ExprKind::CallAbi { args, .. } => {
            for a in args {
                rewrite_expr(a, consts);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            rewrite_expr(callee, consts);
            if let Some(t) = this_arg {
                rewrite_expr(t, consts);
            }
            for a in args {
                rewrite_expr(a, consts);
            }
        }
        ExprKind::MakeClosure { captures, .. } => {
            for c in captures {
                rewrite_expr(c, consts);
            }
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            rewrite_expr(array, consts);
            for c in captures {
                rewrite_expr(c, consts);
            }
            if let Some(i) = init {
                rewrite_expr(i, consts);
            }
        }
        ExprKind::ArrayPush1 { array, value, .. } => {
            rewrite_expr(array, consts);
            rewrite_expr(value, consts);
        }
        ExprKind::SoaGet { index, .. } => rewrite_expr(index, consts),
        ExprKind::RawMemLoad { ptr, offset, .. } => {
            rewrite_expr(ptr, consts);
            rewrite_expr(offset, consts);
        }
        ExprKind::RawMemStore {
            ptr, offset, value, ..
        } => {
            rewrite_expr(ptr, consts);
            rewrite_expr(offset, consts);
            rewrite_expr(value, consts);
        }
        _ => {}
    }
}
