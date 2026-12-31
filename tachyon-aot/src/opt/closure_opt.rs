//! Closure mid-end optimizations:
//! 1. Upvalue mutability analysis (`UpvalueDecl::is_readonly`): marks captured slots
//!    that are never written inside the closure body (enabling value-capture lowering).
//! 2. Local closure devirtualization: when a local is assigned a single zero-capture
//!    `MakeClosure { func, captures: [] }` and never reassigned, rewrites calls
//!    `CallDynamic { callee: Local(lid), this_arg: None, is_new: false, .. }`
//!    directly to `CallDirect { func, .. }`.

use std::collections::{HashMap, HashSet};

use crate::ir::{Expr, ExprKind, FuncId, LocalId, PropKey, Stmt, StmtKind, ValType};
use crate::module::{AotModule, FunctionLowering};

pub fn run(module: &mut AotModule) {
    for func in &mut module.functions {
        if func.upvalues.is_empty() {
            continue;
        }
        let FunctionLowering::Compiled { body, .. } = &func.lowering else {
            continue;
        };
        let mut written = HashSet::new();
        collect_written_upvalues(body, &mut written);
        for uv in &mut func.upvalues {
            uv.is_readonly = !written.contains(&uv.slot);
        }
    }

    let fn_meta: Vec<(bool, ValType)> = module
        .functions
        .iter()
        .map(|f| {
            let can_devirt = f.is_compiled()
                && !matches!(
                    f.coroutine,
                    crate::module::CoroutineKind::Generator
                        | crate::module::CoroutineKind::AsyncGenerator
                );
            (can_devirt, f.return_type)
        })
        .collect();

    for func in &mut module.functions {
        let FunctionLowering::Compiled { body, .. } = &mut func.lowering else {
            continue;
        };
        let mut assign_count: HashMap<LocalId, u32> = HashMap::new();
        let mut single_target: HashMap<LocalId, FuncId> = HashMap::new();
        collect_local_closures(body, &mut assign_count, &mut single_target);
        let devirt: HashMap<LocalId, (FuncId, ValType)> = single_target
            .into_iter()
            .filter_map(|(lid, fid)| {
                if assign_count.get(&lid).copied() != Some(1) {
                    return None;
                }
                let (compiled, ret_ty) = fn_meta.get(fid.0 as usize).copied()?;
                compiled.then_some((lid, (fid, ret_ty)))
            })
            .collect();
        if !devirt.is_empty() {
            devirt_stmts(body, &devirt);
        }
    }
}

fn collect_written_upvalues(stmts: &[Stmt], out: &mut HashSet<u32>) {
    for s in stmts {
        match &s.kind {
            StmtKind::AssignUpvalue { slot, .. } => {
                out.insert(*slot);
            }
            StmtKind::Block { body, .. } => collect_written_upvalues(body, out),
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_written_upvalues(then_body, out);
                if let Some(eb) = else_body {
                    collect_written_upvalues(eb, out);
                }
            }
            StmtKind::Loop { body, update, .. } => {
                collect_written_upvalues(body, out);
                if let Some(u) = update {
                    collect_written_upvalues(u, out);
                }
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    collect_written_upvalues(&c.body, out);
                }
                if let Some(d) = default_body {
                    collect_written_upvalues(d, out);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                collect_written_upvalues(try_body, out);
                if let Some(cb) = catch_body {
                    collect_written_upvalues(cb, out);
                }
                if let Some(fb) = finally_body {
                    collect_written_upvalues(fb, out);
                }
            }
            _ => {}
        }
    }
}

fn collect_local_closures(
    stmts: &[Stmt],
    assign_count: &mut HashMap<LocalId, u32>,
    single_target: &mut HashMap<LocalId, FuncId>,
) {
    for s in stmts {
        match &s.kind {
            StmtKind::AssignLocal { local, value } => {
                *assign_count.entry(*local).or_insert(0) += 1;
                if let ExprKind::MakeClosure { func, captures, .. } = &value.kind
                    && captures.is_empty()
                {
                    single_target.insert(*local, *func);
                } else {
                    single_target.remove(local);
                }
            }
            StmtKind::Block { body, .. } => {
                collect_local_closures(body, assign_count, single_target);
            }
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_local_closures(then_body, assign_count, single_target);
                if let Some(eb) = else_body {
                    collect_local_closures(eb, assign_count, single_target);
                }
            }
            StmtKind::Loop { body, update, .. } => {
                collect_local_closures(body, assign_count, single_target);
                if let Some(u) = update {
                    collect_local_closures(u, assign_count, single_target);
                }
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    collect_local_closures(&c.body, assign_count, single_target);
                }
                if let Some(d) = default_body {
                    collect_local_closures(d, assign_count, single_target);
                }
            }
            StmtKind::Try {
                try_body,
                catch_local,
                catch_body,
                finally_body,
            } => {
                if let Some(cl) = catch_local {
                    *assign_count.entry(*cl).or_insert(0) += 2;
                }
                collect_local_closures(try_body, assign_count, single_target);
                if let Some(cb) = catch_body {
                    collect_local_closures(cb, assign_count, single_target);
                }
                if let Some(fb) = finally_body {
                    collect_local_closures(fb, assign_count, single_target);
                }
            }
            _ => {}
        }
    }
}

fn devirt_stmts(stmts: &mut [Stmt], devirt: &HashMap<LocalId, (FuncId, ValType)>) {
    for s in stmts {
        match &mut s.kind {
            StmtKind::Expr(e)
            | StmtKind::AssignLocal { value: e, .. }
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. }
            | StmtKind::Suspend { value: e, .. } => devirt_expr(e, devirt),
            StmtKind::SoaSet { index, value, .. } => {
                devirt_expr(index, devirt);
                devirt_expr(value, devirt);
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                devirt_expr(object, devirt);
                if let PropKey::Computed(k) = key {
                    devirt_expr(k, devirt);
                }
                devirt_expr(value, devirt);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                devirt_expr(container, devirt);
                devirt_expr(index, devirt);
                devirt_expr(value, devirt);
            }
            StmtKind::Block { body, .. } => devirt_stmts(body, devirt),
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                devirt_expr(cond, devirt);
                devirt_stmts(then_body, devirt);
                if let Some(eb) = else_body {
                    devirt_stmts(eb, devirt);
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond {
                    devirt_expr(c, devirt);
                }
                devirt_stmts(body, devirt);
                if let Some(u) = update {
                    devirt_stmts(u, devirt);
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                devirt_expr(subject, devirt);
                for c in cases {
                    devirt_expr(&mut c.test, devirt);
                    devirt_stmts(&mut c.body, devirt);
                }
                if let Some(d) = default_body {
                    devirt_stmts(d, devirt);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                devirt_stmts(try_body, devirt);
                if let Some(cb) = catch_body {
                    devirt_stmts(cb, devirt);
                }
                if let Some(fb) = finally_body {
                    devirt_stmts(fb, devirt);
                }
            }
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    devirt_expr(v, devirt);
                }
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
        }
    }
}

fn devirt_expr(expr: &mut Expr, devirt: &HashMap<LocalId, (FuncId, ValType)>) {
    match &mut expr.kind {
        ExprKind::Const(_)
        | ExprKind::Local(_)
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::This => return,
        ExprKind::Binary { lhs, rhs, .. } => {
            devirt_expr(lhs, devirt);
            devirt_expr(rhs, devirt);
            return;
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. }
        | ExprKind::LenGet { container: arg } => {
            devirt_expr(arg, devirt);
            return;
        }
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            devirt_expr(cond, devirt);
            devirt_expr(then_expr, devirt);
            devirt_expr(else_expr, devirt);
            return;
        }
        ExprKind::Logical { lhs, rhs, .. } => {
            devirt_expr(lhs, devirt);
            devirt_expr(rhs, devirt);
            return;
        }
        ExprKind::NewObj { values, .. } => {
            for v in values {
                devirt_expr(v, devirt);
            }
            return;
        }
        ExprKind::NewArray { elements, .. } => {
            for e in elements {
                devirt_expr(e, devirt);
            }
            return;
        }
        ExprKind::PropGet { object, key, .. } => {
            devirt_expr(object, devirt);
            if let PropKey::Computed(k) = key {
                devirt_expr(k, devirt);
            }
            return;
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            devirt_expr(container, devirt);
            devirt_expr(index, devirt);
            return;
        }
        ExprKind::CallDirect { args, .. }
        | ExprKind::CallAbi { args, .. }
        | ExprKind::MakeClosure { captures: args, .. } => {
            for a in args {
                devirt_expr(a, devirt);
            }
            return;
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            devirt_expr(array, devirt);
            for c in captures {
                devirt_expr(c, devirt);
            }
            if let Some(i) = init {
                devirt_expr(i, devirt);
            }
            return;
        }
        ExprKind::ArrayPush1 { array, value, .. } => {
            devirt_expr(array, devirt);
            devirt_expr(value, devirt);
            return;
        }
        ExprKind::StrCharCodeAt { string, index, .. } => {
            devirt_expr(string, devirt);
            devirt_expr(index, devirt);
            return;
        }
        ExprKind::ArrayFilterMapReduce {
            array,
            filter_caps,
            map_caps,
            reduce_caps,
            init,
            ..
        } => {
            devirt_expr(array, devirt);
            for c in filter_caps
                .iter_mut()
                .chain(map_caps.iter_mut())
                .chain(reduce_caps.iter_mut())
            {
                devirt_expr(c, devirt);
            }
            devirt_expr(init, devirt);
            return;
        }
        ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => {
            devirt_expr(array, devirt);
            for c in filter_caps {
                devirt_expr(c, devirt);
            }
            return;
        }
        ExprKind::RawMemLoad { ptr, offset, .. } => {
            devirt_expr(ptr, devirt);
            devirt_expr(offset, devirt);
            return;
        }
        ExprKind::RawMemStore {
            ptr, offset, value, ..
        } => {
            devirt_expr(ptr, devirt);
            devirt_expr(offset, devirt);
            devirt_expr(value, devirt);
            return;
        }
        ExprKind::NumStrLen { value, .. } => {
            devirt_expr(value, devirt);
            return;
        }
        ExprKind::NumStrCharCodeAt { value, index, .. } => {
            devirt_expr(value, devirt);
            devirt_expr(index, devirt);
            return;
        }
        ExprKind::SoaPush { fields, .. } => {
            for f in fields {
                devirt_expr(f, devirt);
            }
            return;
        }
        ExprKind::SoaGet { index, .. } => {
            devirt_expr(index, devirt);
            return;
        }
        ExprKind::SoaReset { .. } | ExprKind::SoaLen { .. } => return,
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            devirt_expr(callee, devirt);
            if let Some(t) = this_arg {
                devirt_expr(t, devirt);
            }
            for a in args {
                devirt_expr(a, devirt);
            }
        }
    }

    if let ExprKind::CallDynamic {
        callee,
        this_arg: None,
        args,
        is_new: false,
        safepoint,
        ..
    } = &mut expr.kind
        && let ExprKind::Local(lid) = callee.kind
        && let Some(&(target_fid, ret_ty)) = devirt.get(&lid)
    {
        let moved_args = std::mem::take(args);
        let sp = *safepoint;
        expr.kind = ExprKind::CallDirect {
            func: target_fid,
            args: moved_args,
            safepoint: sp,
        };
        expr.ty = ret_ty;
    }
}
