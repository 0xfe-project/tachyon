//! Whole-program `Scan -> Link` static summary fixpoint (inspired by Bun 1.5 AOT).
//!
//! Computes interprocedural closure sets across function returns, local variables,
//! and array containers (`NewArray` + `ArrayPush1` / `ElemSet`) so dynamic calls
//! such as `adders[i](r)` or `cb(x)` can be annotated with `known_callee: Some(fid)`
//! and emitted with a single `IsClosureOf` pointer guard + unboxed direct call.
//!
//! Also collects human-readable slow-path diagnostics for `tachyonc --explain`.

use std::collections::HashMap;

use crate::ir::{Expr, ExprKind, FuncId, LocalId, PropKey, Stmt, StmtKind};
use crate::module::{AotModule, FunctionLowering};

/// Lattice of possible closure targets flowing into a value/container.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum ClosureSet {
    #[default]
    Empty,
    Single(FuncId),
    Unknown,
}

impl ClosureSet {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Empty, x) | (x, Self::Empty) => x,
            (Self::Single(a), Self::Single(b)) if a == b => Self::Single(a),
            _ => Self::Unknown,
        }
    }
}

/// One slow-path diagnostic reported by `tachyonc --explain`.
#[derive(Clone, Debug)]
pub struct ExplainNote {
    pub func_name: String,
    pub severity: &'static str,
    pub reason: String,
}

pub fn run(module: &mut AotModule) {
    let n_funcs = module.functions.len();
    let mut fn_ret: Vec<ClosureSet> = vec![ClosureSet::Empty; n_funcs];
    let mut local_val: HashMap<(FuncId, LocalId), ClosureSet> = HashMap::new();
    let mut array_elem: HashMap<(FuncId, LocalId), ClosureSet> = HashMap::new();

    // Fixpoint propagation across all compiled functions (usually converges in 2-3 passes).
    for _ in 0..8 {
        let mut changed = false;
        for f in &module.functions {
            let FunctionLowering::Compiled { body, .. } = &f.lowering else {
                continue;
            };
            let fid = f.id;
            scan_stmts(
                fid,
                body,
                &mut fn_ret,
                &mut local_val,
                &mut array_elem,
                &mut changed,
            );
        }
        if !changed {
            break;
        }
    }

    // Annotate CallDynamic sites where the callee has a proven singleton ClosureSet.
    let compiled_flags: Vec<bool> = module.functions.iter().map(|f| f.is_compiled()).collect();
    for f in &mut module.functions {
        let FunctionLowering::Compiled { body, .. } = &mut f.lowering else {
            continue;
        };
        let fid = f.id;
        annotate_stmts(fid, body, &fn_ret, &local_val, &array_elem, &compiled_flags);
    }
}

/// Collects slow-path diagnostics for `tachyonc --explain`.
#[must_use]
pub fn explain_module(module: &AotModule) -> Vec<ExplainNote> {
    let mut notes = Vec::new();
    for f in &module.functions {
        let fname = f.name.clone().unwrap_or_else(|| format!("<fn#{}>", f.id.0));
        match &f.lowering {
            FunctionLowering::Fallback { reason } => {
                notes.push(ExplainNote {
                    func_name: fname,
                    severity: "HIGH",
                    reason: format!("function falls back to interpreter: {reason}"),
                });
            }
            FunctionLowering::Compiled { body, .. } => {
                let mut dyn_calls = 0usize;
                let mut guarded_calls = 0usize;
                let mut eval_or_globals = 0usize;
                collect_explain_stmts(
                    body,
                    &mut dyn_calls,
                    &mut guarded_calls,
                    &mut eval_or_globals,
                );
                if dyn_calls > 0 {
                    notes.push(ExplainNote {
                        func_name: fname.clone(),
                        severity: "MED",
                        reason: format!(
                            "{dyn_calls} dynamic call(s) with unknown callee target (using closure cache / generic dispatch)"
                        ),
                    });
                }
                if guarded_calls > 0 {
                    notes.push(ExplainNote {
                        func_name: fname,
                        severity: "INFO",
                        reason: format!(
                            "{guarded_calls} closure call(s) specialized via Scan->Link IsClosureOf fast path"
                        ),
                    });
                }
            }
        }
    }
    notes
}

fn collect_explain_stmts(
    stmts: &[Stmt],
    dyn_calls: &mut usize,
    guarded_calls: &mut usize,
    eval_or_globals: &mut usize,
) {
    for s in stmts {
        match &s.kind {
            StmtKind::Expr(e)
            | StmtKind::AssignLocal { value: e, .. }
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. }
            | StmtKind::Suspend { value: e, .. } => {
                collect_explain_expr(e, dyn_calls, guarded_calls, eval_or_globals);
            }
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    collect_explain_expr(v, dyn_calls, guarded_calls, eval_or_globals);
                }
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                collect_explain_expr(object, dyn_calls, guarded_calls, eval_or_globals);
                if let PropKey::Computed(k) = key {
                    collect_explain_expr(k, dyn_calls, guarded_calls, eval_or_globals);
                }
                collect_explain_expr(value, dyn_calls, guarded_calls, eval_or_globals);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                collect_explain_expr(container, dyn_calls, guarded_calls, eval_or_globals);
                collect_explain_expr(index, dyn_calls, guarded_calls, eval_or_globals);
                collect_explain_expr(value, dyn_calls, guarded_calls, eval_or_globals);
            }
            StmtKind::Block { body, .. } => {
                collect_explain_stmts(body, dyn_calls, guarded_calls, eval_or_globals);
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_explain_expr(cond, dyn_calls, guarded_calls, eval_or_globals);
                collect_explain_stmts(then_body, dyn_calls, guarded_calls, eval_or_globals);
                if let Some(eb) = else_body {
                    collect_explain_stmts(eb, dyn_calls, guarded_calls, eval_or_globals);
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond {
                    collect_explain_expr(c, dyn_calls, guarded_calls, eval_or_globals);
                }
                collect_explain_stmts(body, dyn_calls, guarded_calls, eval_or_globals);
                if let Some(u) = update {
                    collect_explain_stmts(u, dyn_calls, guarded_calls, eval_or_globals);
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                collect_explain_expr(subject, dyn_calls, guarded_calls, eval_or_globals);
                for c in cases {
                    collect_explain_expr(&c.test, dyn_calls, guarded_calls, eval_or_globals);
                    collect_explain_stmts(&c.body, dyn_calls, guarded_calls, eval_or_globals);
                }
                if let Some(d) = default_body {
                    collect_explain_stmts(d, dyn_calls, guarded_calls, eval_or_globals);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                collect_explain_stmts(try_body, dyn_calls, guarded_calls, eval_or_globals);
                if let Some(cb) = catch_body {
                    collect_explain_stmts(cb, dyn_calls, guarded_calls, eval_or_globals);
                }
                if let Some(fb) = finally_body {
                    collect_explain_stmts(fb, dyn_calls, guarded_calls, eval_or_globals);
                }
            }
            _ => {}
        }
    }
}

#[allow(clippy::only_used_in_recursion)]
fn collect_explain_expr(
    e: &Expr,
    dyn_calls: &mut usize,
    guarded_calls: &mut usize,
    eval_or_globals: &mut usize,
) {
    match &e.kind {
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            known_callee,
            ..
        } => {
            if known_callee.is_some() {
                *guarded_calls += 1;
            } else if !matches!(
                callee.kind,
                ExprKind::PropGet {
                    object: _,
                    key: PropKey::Named(_),
                    ..
                }
            ) {
                *dyn_calls += 1;
            }
            collect_explain_expr(callee, dyn_calls, guarded_calls, eval_or_globals);
            if let Some(t) = this_arg {
                collect_explain_expr(t, dyn_calls, guarded_calls, eval_or_globals);
            }
            for a in args {
                collect_explain_expr(a, dyn_calls, guarded_calls, eval_or_globals);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Logical { lhs, rhs, .. } => {
            collect_explain_expr(lhs, dyn_calls, guarded_calls, eval_or_globals);
            collect_explain_expr(rhs, dyn_calls, guarded_calls, eval_or_globals);
        }
        ExprKind::Unary { arg, .. } | ExprKind::Convert { arg, .. } => {
            collect_explain_expr(arg, dyn_calls, guarded_calls, eval_or_globals);
        }
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_explain_expr(cond, dyn_calls, guarded_calls, eval_or_globals);
            collect_explain_expr(then_expr, dyn_calls, guarded_calls, eval_or_globals);
            collect_explain_expr(else_expr, dyn_calls, guarded_calls, eval_or_globals);
        }
        ExprKind::CallDirect { args, .. } | ExprKind::CallAbi { args, .. } => {
            for a in args {
                collect_explain_expr(a, dyn_calls, guarded_calls, eval_or_globals);
            }
        }
        _ => {}
    }
}

fn eval_closure_set(
    fid: FuncId,
    e: &Expr,
    fn_ret: &[ClosureSet],
    local_val: &HashMap<(FuncId, LocalId), ClosureSet>,
    array_elem: &HashMap<(FuncId, LocalId), ClosureSet>,
) -> ClosureSet {
    match &e.kind {
        ExprKind::MakeClosure { func, .. } => ClosureSet::Single(*func),
        ExprKind::CallDirect { func, .. } => fn_ret
            .get(func.0 as usize)
            .copied()
            .unwrap_or(ClosureSet::Unknown),
        ExprKind::Local(lid) => local_val
            .get(&(fid, *lid))
            .copied()
            .unwrap_or(ClosureSet::Unknown),
        ExprKind::ElemGet { container, .. } => {
            if let ExprKind::Local(cid) = container.kind {
                array_elem
                    .get(&(fid, cid))
                    .copied()
                    .unwrap_or(ClosureSet::Unknown)
            } else {
                ClosureSet::Unknown
            }
        }
        _ => ClosureSet::Unknown,
    }
}

fn update_map(
    map: &mut HashMap<(FuncId, LocalId), ClosureSet>,
    key: (FuncId, LocalId),
    val: ClosureSet,
    changed: &mut bool,
) {
    let cur = map.get(&key).copied().unwrap_or(ClosureSet::Empty);
    let next = cur.join(val);
    if next != cur {
        map.insert(key, next);
        *changed = true;
    }
}

fn scan_stmts(
    fid: FuncId,
    stmts: &[Stmt],
    fn_ret: &mut [ClosureSet],
    local_val: &mut HashMap<(FuncId, LocalId), ClosureSet>,
    array_elem: &mut HashMap<(FuncId, LocalId), ClosureSet>,
    changed: &mut bool,
) {
    for s in stmts {
        match &s.kind {
            StmtKind::AssignLocal { local, value } => {
                if let ExprKind::NewArray { elements, .. } = &value.kind {
                    for el in elements {
                        let cs = eval_closure_set(fid, el, fn_ret, local_val, array_elem);
                        update_map(array_elem, (fid, *local), cs, changed);
                    }
                    update_map(local_val, (fid, *local), ClosureSet::Unknown, changed);
                } else {
                    let cs = eval_closure_set(fid, value, fn_ret, local_val, array_elem);
                    update_map(local_val, (fid, *local), cs, changed);
                }
                scan_expr(fid, value, fn_ret, local_val, array_elem, changed);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                if let ExprKind::Local(cid) = container.kind {
                    let cs = eval_closure_set(fid, value, fn_ret, local_val, array_elem);
                    update_map(array_elem, (fid, cid), cs, changed);
                }
                scan_expr(fid, container, fn_ret, local_val, array_elem, changed);
                scan_expr(fid, index, fn_ret, local_val, array_elem, changed);
                scan_expr(fid, value, fn_ret, local_val, array_elem, changed);
            }
            StmtKind::Return { value } => {
                let cs = match value {
                    Some(v) => {
                        scan_expr(fid, v, fn_ret, local_val, array_elem, changed);
                        eval_closure_set(fid, v, fn_ret, local_val, array_elem)
                    }
                    None => ClosureSet::Unknown,
                };
                let cur = fn_ret[fid.0 as usize];
                let next = cur.join(cs);
                if next != cur {
                    fn_ret[fid.0 as usize] = next;
                    *changed = true;
                }
            }
            StmtKind::Expr(e)
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. }
            | StmtKind::Suspend { value: e, .. } => {
                scan_expr(fid, e, fn_ret, local_val, array_elem, changed);
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                scan_expr(fid, object, fn_ret, local_val, array_elem, changed);
                if let PropKey::Computed(k) = key {
                    scan_expr(fid, k, fn_ret, local_val, array_elem, changed);
                }
                scan_expr(fid, value, fn_ret, local_val, array_elem, changed);
            }
            StmtKind::Block { body, .. } => {
                scan_stmts(fid, body, fn_ret, local_val, array_elem, changed);
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                scan_expr(fid, cond, fn_ret, local_val, array_elem, changed);
                scan_stmts(fid, then_body, fn_ret, local_val, array_elem, changed);
                if let Some(eb) = else_body {
                    scan_stmts(fid, eb, fn_ret, local_val, array_elem, changed);
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond {
                    scan_expr(fid, c, fn_ret, local_val, array_elem, changed);
                }
                scan_stmts(fid, body, fn_ret, local_val, array_elem, changed);
                if let Some(u) = update {
                    scan_stmts(fid, u, fn_ret, local_val, array_elem, changed);
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                scan_expr(fid, subject, fn_ret, local_val, array_elem, changed);
                for c in cases {
                    scan_expr(fid, &c.test, fn_ret, local_val, array_elem, changed);
                    scan_stmts(fid, &c.body, fn_ret, local_val, array_elem, changed);
                }
                if let Some(d) = default_body {
                    scan_stmts(fid, d, fn_ret, local_val, array_elem, changed);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                scan_stmts(fid, try_body, fn_ret, local_val, array_elem, changed);
                if let Some(cb) = catch_body {
                    scan_stmts(fid, cb, fn_ret, local_val, array_elem, changed);
                }
                if let Some(fb) = finally_body {
                    scan_stmts(fid, fb, fn_ret, local_val, array_elem, changed);
                }
            }
            _ => {}
        }
    }
}

fn scan_expr(
    fid: FuncId,
    e: &Expr,
    fn_ret: &[ClosureSet],
    local_val: &mut HashMap<(FuncId, LocalId), ClosureSet>,
    array_elem: &mut HashMap<(FuncId, LocalId), ClosureSet>,
    changed: &mut bool,
) {
    match &e.kind {
        ExprKind::ArrayPush1 { array, value, .. } => {
            if let ExprKind::Local(cid) = array.kind {
                let cs = eval_closure_set(fid, value, fn_ret, local_val, array_elem);
                update_map(array_elem, (fid, cid), cs, changed);
            }
            scan_expr(fid, array, fn_ret, local_val, array_elem, changed);
            scan_expr(fid, value, fn_ret, local_val, array_elem, changed);
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            scan_expr(fid, lhs, fn_ret, local_val, array_elem, changed);
            scan_expr(fid, rhs, fn_ret, local_val, array_elem, changed);
        }
        ExprKind::Unary { arg, .. } | ExprKind::Convert { arg, .. } => {
            scan_expr(fid, arg, fn_ret, local_val, array_elem, changed);
        }
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            scan_expr(fid, cond, fn_ret, local_val, array_elem, changed);
            scan_expr(fid, then_expr, fn_ret, local_val, array_elem, changed);
            scan_expr(fid, else_expr, fn_ret, local_val, array_elem, changed);
        }
        ExprKind::Logical { lhs, rhs, .. } => {
            scan_expr(fid, lhs, fn_ret, local_val, array_elem, changed);
            scan_expr(fid, rhs, fn_ret, local_val, array_elem, changed);
        }
        ExprKind::CallDirect { args, .. } | ExprKind::CallAbi { args, .. } => {
            for a in args {
                scan_expr(fid, a, fn_ret, local_val, array_elem, changed);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            scan_expr(fid, callee, fn_ret, local_val, array_elem, changed);
            if let Some(t) = this_arg {
                scan_expr(fid, t, fn_ret, local_val, array_elem, changed);
            }
            for a in args {
                scan_expr(fid, a, fn_ret, local_val, array_elem, changed);
            }
        }
        _ => {}
    }
}

fn annotate_stmts(
    fid: FuncId,
    stmts: &mut [Stmt],
    fn_ret: &[ClosureSet],
    local_val: &HashMap<(FuncId, LocalId), ClosureSet>,
    array_elem: &HashMap<(FuncId, LocalId), ClosureSet>,
    compiled_flags: &[bool],
) {
    for s in stmts {
        match &mut s.kind {
            StmtKind::Expr(e)
            | StmtKind::AssignLocal { value: e, .. }
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. } => {
                annotate_expr(fid, e, fn_ret, local_val, array_elem, compiled_flags);
            }
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    annotate_expr(fid, v, fn_ret, local_val, array_elem, compiled_flags);
                }
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                annotate_expr(fid, object, fn_ret, local_val, array_elem, compiled_flags);
                if let PropKey::Computed(k) = key {
                    annotate_expr(fid, k, fn_ret, local_val, array_elem, compiled_flags);
                }
                annotate_expr(fid, value, fn_ret, local_val, array_elem, compiled_flags);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                annotate_expr(
                    fid,
                    container,
                    fn_ret,
                    local_val,
                    array_elem,
                    compiled_flags,
                );
                annotate_expr(fid, index, fn_ret, local_val, array_elem, compiled_flags);
                annotate_expr(fid, value, fn_ret, local_val, array_elem, compiled_flags);
            }
            StmtKind::Block { body, .. } => {
                annotate_stmts(fid, body, fn_ret, local_val, array_elem, compiled_flags);
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                annotate_expr(fid, cond, fn_ret, local_val, array_elem, compiled_flags);
                annotate_stmts(
                    fid,
                    then_body,
                    fn_ret,
                    local_val,
                    array_elem,
                    compiled_flags,
                );
                if let Some(eb) = else_body {
                    annotate_stmts(fid, eb, fn_ret, local_val, array_elem, compiled_flags);
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond {
                    annotate_expr(fid, c, fn_ret, local_val, array_elem, compiled_flags);
                }
                annotate_stmts(fid, body, fn_ret, local_val, array_elem, compiled_flags);
                if let Some(u) = update {
                    annotate_stmts(fid, u, fn_ret, local_val, array_elem, compiled_flags);
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                annotate_expr(fid, subject, fn_ret, local_val, array_elem, compiled_flags);
                for c in cases {
                    annotate_expr(
                        fid,
                        &mut c.test,
                        fn_ret,
                        local_val,
                        array_elem,
                        compiled_flags,
                    );
                    annotate_stmts(
                        fid,
                        &mut c.body,
                        fn_ret,
                        local_val,
                        array_elem,
                        compiled_flags,
                    );
                }
                if let Some(d) = default_body {
                    annotate_stmts(fid, d, fn_ret, local_val, array_elem, compiled_flags);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                annotate_stmts(fid, try_body, fn_ret, local_val, array_elem, compiled_flags);
                if let Some(cb) = catch_body {
                    annotate_stmts(fid, cb, fn_ret, local_val, array_elem, compiled_flags);
                }
                if let Some(fb) = finally_body {
                    annotate_stmts(fid, fb, fn_ret, local_val, array_elem, compiled_flags);
                }
            }
            _ => {}
        }
    }
}

fn annotate_expr(
    fid: FuncId,
    e: &mut Expr,
    fn_ret: &[ClosureSet],
    local_val: &HashMap<(FuncId, LocalId), ClosureSet>,
    array_elem: &HashMap<(FuncId, LocalId), ClosureSet>,
    compiled_flags: &[bool],
) {
    match &mut e.kind {
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            is_new,
            known_callee,
            ..
        } => {
            annotate_expr(fid, callee, fn_ret, local_val, array_elem, compiled_flags);
            if let Some(t) = this_arg {
                annotate_expr(fid, t, fn_ret, local_val, array_elem, compiled_flags);
            }
            for a in args {
                annotate_expr(fid, a, fn_ret, local_val, array_elem, compiled_flags);
            }
            if !*is_new
                && known_callee.is_none()
                && let ClosureSet::Single(target) =
                    eval_closure_set(fid, callee, fn_ret, local_val, array_elem)
                && compiled_flags
                    .get(target.0 as usize)
                    .copied()
                    .unwrap_or(false)
            {
                *known_callee = Some(target);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            annotate_expr(fid, lhs, fn_ret, local_val, array_elem, compiled_flags);
            annotate_expr(fid, rhs, fn_ret, local_val, array_elem, compiled_flags);
        }
        ExprKind::Unary { arg, .. } | ExprKind::Convert { arg, .. } => {
            annotate_expr(fid, arg, fn_ret, local_val, array_elem, compiled_flags);
        }
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            annotate_expr(fid, cond, fn_ret, local_val, array_elem, compiled_flags);
            annotate_expr(
                fid,
                then_expr,
                fn_ret,
                local_val,
                array_elem,
                compiled_flags,
            );
            annotate_expr(
                fid,
                else_expr,
                fn_ret,
                local_val,
                array_elem,
                compiled_flags,
            );
        }
        ExprKind::Logical { lhs, rhs, .. } => {
            annotate_expr(fid, lhs, fn_ret, local_val, array_elem, compiled_flags);
            annotate_expr(fid, rhs, fn_ret, local_val, array_elem, compiled_flags);
        }
        ExprKind::CallDirect { args, .. } | ExprKind::CallAbi { args, .. } => {
            for a in args {
                annotate_expr(fid, a, fn_ret, local_val, array_elem, compiled_flags);
            }
        }
        ExprKind::ArrayPush1 { array, value, .. } => {
            annotate_expr(fid, array, fn_ret, local_val, array_elem, compiled_flags);
            annotate_expr(fid, value, fn_ret, local_val, array_elem, compiled_flags);
        }
        _ => {}
    }
}
