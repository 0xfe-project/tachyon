//! Multi-statement function and closure inliner with recursion guard and label remapping.
//!
//! Inlines:
//! 1. `CallDirect` to compiled functions with no upvalues, no `this` reference, no coroutines,
//!    no `try`/`catch`/`finally`, and no SoA buffers (both single-return expressions and
//!    multi-statement bodies up to `MAX_INLINE_STMTS` / `MAX_INLINE_NODES`).
//! 2. `CallDynamic` to direct `MakeClosure` literals or straight-line local closure bindings
//!    whose captured upvalues are all read-only (`UpvalueDecl::is_readonly`) and unmodified
//!    between closure creation and call.
//!
//! Iterated in rounds up to `MAX_ROUNDS` so higher-order helpers (e.g. `apply(x, cb)`)
//! expand first and their callback closures inline in the following round.

use std::collections::{HashMap, HashSet};

use crate::ir::{
    Expr, ExprKind, FuncId, LabelId, LocalId, PropKey, Stmt, StmtKind, SwitchCase, ValType,
};
use crate::module::{AotModule, FunctionLowering, LocalDecl, UpvalueDecl};

const MAX_INLINE_PARAMS: usize = 6;
const MAX_INLINE_UPVALUES: usize = 4;
const MAX_INLINE_STMTS: usize = 32;
const MAX_INLINE_NODES: usize = 96;
const MAX_ROUNDS: usize = 3;
const MAX_EXPANSIONS_PER_FUNC: usize = 32;

#[derive(Clone)]
struct InlineCandidate {
    params: Vec<LocalId>,
    locals: Vec<LocalDecl>,
    upvalues: Vec<UpvalueDecl>,
    return_type: ValType,
    body: Vec<Stmt>,
    single_ret: Option<Expr>,
    mutates_param: Vec<bool>,
}

pub fn run(module: &mut AotModule) {
    for _round in 0..MAX_ROUNDS {
        let candidates = collect_candidates(module);
        if candidates.is_empty() {
            break;
        }
        let mut changed = false;
        for func in &mut module.functions {
            if func.coroutine.is_coroutine() {
                continue;
            }
            let fid = func.id;
            let mut locals = std::mem::take(&mut func.locals);
            let FunctionLowering::Compiled { body, .. } = &mut func.lowering else {
                func.locals = locals;
                continue;
            };
            let mut next_label = max_label_stmts(body).map_or(0, |m| m + 1);
            let mut expansions = 0usize;
            let mut did_inline = false;
            let mut local_closures = HashMap::new();
            inline_in_stmts(
                body,
                fid,
                &candidates,
                &mut locals,
                &mut next_label,
                &mut expansions,
                &mut did_inline,
                &mut local_closures,
            );
            func.locals = locals;
            if did_inline {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

fn collect_candidates(module: &AotModule) -> HashMap<FuncId, InlineCandidate> {
    let mut candidates = HashMap::new();
    for func in &module.functions {
        if func.coroutine.is_coroutine()
            || !func.soa_arrays.is_empty()
            || func.params.len() > MAX_INLINE_PARAMS
            || func.upvalues.len() > MAX_INLINE_UPVALUES
            || func.upvalues.iter().any(|u| !u.is_readonly)
        {
            continue;
        }
        let FunctionLowering::Compiled { body, .. } = &func.lowering else {
            continue;
        };
        if body.is_empty() {
            continue;
        }
        let allow_upvalues = !func.upvalues.is_empty();
        if !allow_upvalues
            && body.len() == 1
            && let StmtKind::Return { value: Some(ret_e) } = &body[0].kind
            && expr_only_uses_params(ret_e, func.id, &func.params)
        {
            let nodes = expr_node_count(ret_e);
            if nodes <= MAX_INLINE_NODES {
                candidates.insert(
                    func.id,
                    InlineCandidate {
                        params: func.params.clone(),
                        locals: func.locals.clone(),
                        upvalues: Vec::new(),
                        return_type: func.return_type,
                        body: body.clone(),
                        single_ret: Some(ret_e.clone()),
                        mutates_param: vec![false; func.params.len()],
                    },
                );
                continue;
            }
        }

        let mut stmts_count = 0usize;
        let mut nodes_count = 0usize;
        if !stmts_inlineable(
            body,
            func.id,
            allow_upvalues,
            &mut stmts_count,
            &mut nodes_count,
        ) {
            continue;
        }
        if stmts_count > MAX_INLINE_STMTS || nodes_count > MAX_INLINE_NODES {
            continue;
        }
        let mutates_param = func
            .params
            .iter()
            .map(|pid| stmts_assign_local(body, *pid))
            .collect();
        candidates.insert(
            func.id,
            InlineCandidate {
                params: func.params.clone(),
                locals: func.locals.clone(),
                upvalues: func.upvalues.clone(),
                return_type: func.return_type,
                body: body.clone(),
                single_ret: None,
                mutates_param,
            },
        );
    }
    candidates
}

fn expr_only_uses_params(e: &Expr, self_id: FuncId, params: &[LocalId]) -> bool {
    match &e.kind {
        ExprKind::Const(_) => true,
        ExprKind::Local(lid) => params.contains(lid),
        ExprKind::This | ExprKind::UpvalueGet { .. } | ExprKind::GlobalGet { .. } => false,
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Logical { lhs, rhs, .. } => {
            expr_only_uses_params(lhs, self_id, params)
                && expr_only_uses_params(rhs, self_id, params)
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::LenGet { container: arg } => expr_only_uses_params(arg, self_id, params),
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_only_uses_params(cond, self_id, params)
                && expr_only_uses_params(then_expr, self_id, params)
                && expr_only_uses_params(else_expr, self_id, params)
        }
        ExprKind::NewObj { values, .. } => values
            .iter()
            .all(|v| expr_only_uses_params(v, self_id, params)),
        ExprKind::NewArray { elements, .. } => elements
            .iter()
            .all(|el| expr_only_uses_params(el, self_id, params)),
        ExprKind::PropGet { object, key, .. } => {
            expr_only_uses_params(object, self_id, params)
                && match key {
                    PropKey::Named(_) => true,
                    PropKey::Computed(k) => expr_only_uses_params(k, self_id, params),
                }
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            expr_only_uses_params(container, self_id, params)
                && expr_only_uses_params(index, self_id, params)
        }
        ExprKind::CallDirect { func, args, .. } => {
            *func != self_id
                && args
                    .iter()
                    .all(|a| expr_only_uses_params(a, self_id, params))
        }
        _ => false,
    }
}

fn stmts_inlineable(
    stmts: &[Stmt],
    self_id: FuncId,
    allow_upvalues: bool,
    stmt_count: &mut usize,
    node_count: &mut usize,
) -> bool {
    for s in stmts {
        *stmt_count += 1;
        if *stmt_count > MAX_INLINE_STMTS || *node_count > MAX_INLINE_NODES {
            return false;
        }
        match &s.kind {
            StmtKind::Expr(e)
            | StmtKind::AssignLocal { value: e, .. }
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::Throw { value: e, .. } => {
                if !expr_inlineable_multi(e, self_id, allow_upvalues, node_count) {
                    return false;
                }
            }
            StmtKind::AssignUpvalue { .. }
            | StmtKind::Suspend { .. }
            | StmtKind::Try { .. }
            | StmtKind::SoaSet { .. } => return false,
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                if !expr_inlineable_multi(object, self_id, allow_upvalues, node_count)
                    || !expr_inlineable_multi(value, self_id, allow_upvalues, node_count)
                {
                    return false;
                }
                if let PropKey::Computed(k) = key
                    && !expr_inlineable_multi(k, self_id, allow_upvalues, node_count)
                {
                    return false;
                }
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                if !expr_inlineable_multi(container, self_id, allow_upvalues, node_count)
                    || !expr_inlineable_multi(index, self_id, allow_upvalues, node_count)
                    || !expr_inlineable_multi(value, self_id, allow_upvalues, node_count)
                {
                    return false;
                }
            }
            StmtKind::Block { body, .. } => {
                if !stmts_inlineable(body, self_id, allow_upvalues, stmt_count, node_count) {
                    return false;
                }
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                if !expr_inlineable_multi(cond, self_id, allow_upvalues, node_count)
                    || !stmts_inlineable(then_body, self_id, allow_upvalues, stmt_count, node_count)
                {
                    return false;
                }
                if let Some(eb) = else_body
                    && !stmts_inlineable(eb, self_id, allow_upvalues, stmt_count, node_count)
                {
                    return false;
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond
                    && !expr_inlineable_multi(c, self_id, allow_upvalues, node_count)
                {
                    return false;
                }
                if !stmts_inlineable(body, self_id, allow_upvalues, stmt_count, node_count) {
                    return false;
                }
                if let Some(u) = update
                    && !stmts_inlineable(u, self_id, allow_upvalues, stmt_count, node_count)
                {
                    return false;
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                if !expr_inlineable_multi(subject, self_id, allow_upvalues, node_count) {
                    return false;
                }
                for c in cases {
                    if !expr_inlineable_multi(&c.test, self_id, allow_upvalues, node_count)
                        || !stmts_inlineable(
                            &c.body,
                            self_id,
                            allow_upvalues,
                            stmt_count,
                            node_count,
                        )
                    {
                        return false;
                    }
                }
                if let Some(d) = default_body
                    && !stmts_inlineable(d, self_id, allow_upvalues, stmt_count, node_count)
                {
                    return false;
                }
            }
            StmtKind::Return { value } => {
                if let Some(v) = value
                    && !expr_inlineable_multi(v, self_id, allow_upvalues, node_count)
                {
                    return false;
                }
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
        }
    }
    true
}

fn expr_inlineable_multi(
    e: &Expr,
    self_id: FuncId,
    allow_upvalues: bool,
    node_count: &mut usize,
) -> bool {
    *node_count += 1;
    if *node_count > MAX_INLINE_NODES {
        return false;
    }
    match &e.kind {
        ExprKind::Const(_) | ExprKind::Local(_) | ExprKind::GlobalGet { .. } => true,
        ExprKind::UpvalueGet { .. } => allow_upvalues,
        ExprKind::This
        | ExprKind::SoaPush { .. }
        | ExprKind::SoaGet { .. }
        | ExprKind::SoaReset { .. }
        | ExprKind::SoaLen { .. }
        | ExprKind::MakeClosure { .. }
        | ExprKind::ArrayHoCall { .. }
        | ExprKind::ArrayFilterMapReduce { .. }
        | ExprKind::ArrayFilterLen { .. } => false,
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Logical { lhs, rhs, .. } => {
            expr_inlineable_multi(lhs, self_id, allow_upvalues, node_count)
                && expr_inlineable_multi(rhs, self_id, allow_upvalues, node_count)
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. }
        | ExprKind::LenGet { container: arg }
        | ExprKind::NumStrLen { value: arg, .. } => {
            expr_inlineable_multi(arg, self_id, allow_upvalues, node_count)
        }
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        }
        | ExprKind::RawMemStore {
            ptr: cond,
            offset: then_expr,
            value: else_expr,
            ..
        } => {
            expr_inlineable_multi(cond, self_id, allow_upvalues, node_count)
                && expr_inlineable_multi(then_expr, self_id, allow_upvalues, node_count)
                && expr_inlineable_multi(else_expr, self_id, allow_upvalues, node_count)
        }
        ExprKind::NewObj { values, .. } => values
            .iter()
            .all(|v| expr_inlineable_multi(v, self_id, allow_upvalues, node_count)),
        ExprKind::NewArray { elements, .. } => elements
            .iter()
            .all(|el| expr_inlineable_multi(el, self_id, allow_upvalues, node_count)),
        ExprKind::PropGet { object, key, .. } => {
            expr_inlineable_multi(object, self_id, allow_upvalues, node_count)
                && match key {
                    PropKey::Named(_) => true,
                    PropKey::Computed(k) => {
                        expr_inlineable_multi(k, self_id, allow_upvalues, node_count)
                    }
                }
        }
        ExprKind::ElemGet {
            container, index, ..
        }
        | ExprKind::ArrayPush1 {
            array: container,
            value: index,
            ..
        }
        | ExprKind::StrCharCodeAt {
            string: container,
            index,
            ..
        }
        | ExprKind::RawMemLoad {
            ptr: container,
            offset: index,
            ..
        }
        | ExprKind::NumStrCharCodeAt {
            value: container,
            index,
            ..
        } => {
            expr_inlineable_multi(container, self_id, allow_upvalues, node_count)
                && expr_inlineable_multi(index, self_id, allow_upvalues, node_count)
        }
        ExprKind::CallDirect { func, args, .. } => {
            *func != self_id
                && args
                    .iter()
                    .all(|a| expr_inlineable_multi(a, self_id, allow_upvalues, node_count))
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            expr_inlineable_multi(callee, self_id, allow_upvalues, node_count)
                && this_arg
                    .as_deref()
                    .is_none_or(|t| expr_inlineable_multi(t, self_id, allow_upvalues, node_count))
                && args
                    .iter()
                    .all(|a| expr_inlineable_multi(a, self_id, allow_upvalues, node_count))
        }
        ExprKind::CallAbi { args, .. } => args
            .iter()
            .all(|a| expr_inlineable_multi(a, self_id, allow_upvalues, node_count)),
    }
}

fn expr_node_count(e: &Expr) -> usize {
    match &e.kind {
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Logical { lhs, rhs, .. } => {
            1 + expr_node_count(lhs) + expr_node_count(rhs)
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::LenGet { container: arg } => 1 + expr_node_count(arg),
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => 1 + expr_node_count(cond) + expr_node_count(then_expr) + expr_node_count(else_expr),
        ExprKind::NewObj { values, .. } => 1 + values.iter().map(expr_node_count).sum::<usize>(),
        ExprKind::NewArray { elements, .. } => {
            1 + elements.iter().map(expr_node_count).sum::<usize>()
        }
        ExprKind::PropGet { object, key, .. } => {
            1 + expr_node_count(object)
                + match key {
                    PropKey::Named(_) => 0,
                    PropKey::Computed(k) => expr_node_count(k),
                }
        }
        ExprKind::ElemGet {
            container, index, ..
        } => 1 + expr_node_count(container) + expr_node_count(index),
        ExprKind::CallDirect { args, .. } => 1 + args.iter().map(expr_node_count).sum::<usize>(),
        _ => 1,
    }
}

fn stmts_assign_local(stmts: &[Stmt], target: LocalId) -> bool {
    for s in stmts {
        match &s.kind {
            StmtKind::AssignLocal { local, .. } if *local == target => return true,
            StmtKind::Block { body, .. } => {
                if stmts_assign_local(body, target) {
                    return true;
                }
            }
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                if stmts_assign_local(then_body, target)
                    || else_body
                        .as_deref()
                        .is_some_and(|eb| stmts_assign_local(eb, target))
                {
                    return true;
                }
            }
            StmtKind::Loop { body, update, .. } => {
                if stmts_assign_local(body, target)
                    || update
                        .as_deref()
                        .is_some_and(|u| stmts_assign_local(u, target))
                {
                    return true;
                }
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                if cases.iter().any(|c| stmts_assign_local(&c.body, target))
                    || default_body
                        .as_deref()
                        .is_some_and(|d| stmts_assign_local(d, target))
                {
                    return true;
                }
            }
            StmtKind::Try {
                try_body,
                catch_local,
                catch_body,
                finally_body,
            } => {
                if *catch_local == Some(target)
                    || stmts_assign_local(try_body, target)
                    || catch_body
                        .as_deref()
                        .is_some_and(|cb| stmts_assign_local(cb, target))
                    || finally_body
                        .as_deref()
                        .is_some_and(|fb| stmts_assign_local(fb, target))
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn collect_modified_locals(stmts: &[Stmt], out: &mut HashSet<LocalId>) {
    for s in stmts {
        match &s.kind {
            StmtKind::AssignLocal { local, .. } => {
                out.insert(*local);
            }
            StmtKind::Block { body, .. } => collect_modified_locals(body, out),
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_modified_locals(then_body, out);
                if let Some(eb) = else_body {
                    collect_modified_locals(eb, out);
                }
            }
            StmtKind::Loop { body, update, .. } => {
                collect_modified_locals(body, out);
                if let Some(u) = update {
                    collect_modified_locals(u, out);
                }
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    collect_modified_locals(&c.body, out);
                }
                if let Some(d) = default_body {
                    collect_modified_locals(d, out);
                }
            }
            StmtKind::Try {
                try_body,
                catch_local,
                catch_body,
                finally_body,
            } => {
                if let Some(cl) = catch_local {
                    out.insert(*cl);
                }
                collect_modified_locals(try_body, out);
                if let Some(cb) = catch_body {
                    collect_modified_locals(cb, out);
                }
                if let Some(fb) = finally_body {
                    collect_modified_locals(fb, out);
                }
            }
            StmtKind::Suspend { result_local, .. } => {
                out.insert(*result_local);
            }
            _ => {}
        }
    }
}

fn max_label_stmts(stmts: &[Stmt]) -> Option<u32> {
    let mut max: Option<u32> = None;
    for s in stmts {
        match &s.kind {
            StmtKind::Block { label, body } => {
                if let Some(l) = label {
                    max = Some(max.map_or(l.0, |m| m.max(l.0)));
                }
                if let Some(sub) = max_label_stmts(body) {
                    max = Some(max.map_or(sub, |m| m.max(sub)));
                }
            }
            StmtKind::Loop {
                label,
                body,
                update,
                ..
            } => {
                if let Some(l) = label {
                    max = Some(max.map_or(l.0, |m| m.max(l.0)));
                }
                if let Some(sub) = max_label_stmts(body) {
                    max = Some(max.map_or(sub, |m| m.max(sub)));
                }
                if let Some(u) = update
                    && let Some(sub) = max_label_stmts(u)
                {
                    max = Some(max.map_or(sub, |m| m.max(sub)));
                }
            }
            StmtKind::Switch {
                label,
                cases,
                default_body,
                ..
            } => {
                if let Some(l) = label {
                    max = Some(max.map_or(l.0, |m| m.max(l.0)));
                }
                for c in cases {
                    if let Some(sub) = max_label_stmts(&c.body) {
                        max = Some(max.map_or(sub, |m| m.max(sub)));
                    }
                }
                if let Some(d) = default_body
                    && let Some(sub) = max_label_stmts(d)
                {
                    max = Some(max.map_or(sub, |m| m.max(sub)));
                }
            }
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                if let Some(sub) = max_label_stmts(then_body) {
                    max = Some(max.map_or(sub, |m| m.max(sub)));
                }
                if let Some(eb) = else_body
                    && let Some(sub) = max_label_stmts(eb)
                {
                    max = Some(max.map_or(sub, |m| m.max(sub)));
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                if let Some(sub) = max_label_stmts(try_body) {
                    max = Some(max.map_or(sub, |m| m.max(sub)));
                }
                if let Some(cb) = catch_body
                    && let Some(sub) = max_label_stmts(cb)
                {
                    max = Some(max.map_or(sub, |m| m.max(sub)));
                }
                if let Some(fb) = finally_body
                    && let Some(sub) = max_label_stmts(fb)
                {
                    max = Some(max.map_or(sub, |m| m.max(sub)));
                }
            }
            _ => {}
        }
    }
    max
}

fn is_trivially_duplicable(e: &Expr) -> bool {
    matches!(e.kind, ExprKind::Const(_) | ExprKind::Local(_))
}

fn fresh_local(locals: &mut Vec<LocalDecl>, ty: ValType, prefix: &str) -> LocalId {
    let id = LocalId(locals.len() as u32);
    locals.push(LocalDecl {
        id,
        name: format!("{prefix}_{}", id.0),
        ty,
        is_param: false,
        symbol_id: None,
    });
    id
}

fn subst_expr(
    e: &Expr,
    map: &HashMap<LocalId, Expr>,
    uv_map: &HashMap<u32, Expr>,
) -> Expr {
    let kind = match &e.kind {
        ExprKind::Local(lid) => {
            if let Some(repl) = map.get(lid) {
                return repl.clone();
            }
            ExprKind::Local(*lid)
        }
        ExprKind::UpvalueGet { slot } => {
            if let Some(repl) = uv_map.get(slot) {
                return repl.clone();
            }
            ExprKind::UpvalueGet { slot: *slot }
        }
        ExprKind::Const(c) => ExprKind::Const(*c),
        ExprKind::GlobalGet { name } => ExprKind::GlobalGet { name: *name },
        ExprKind::Binary {
            op,
            lhs,
            rhs,
            safepoint,
        } => ExprKind::Binary {
            op: *op,
            lhs: Box::new(subst_expr(lhs, map, uv_map)),
            rhs: Box::new(subst_expr(rhs, map, uv_map)),
            safepoint: *safepoint,
        },
        ExprKind::Unary { op, arg, safepoint } => ExprKind::Unary {
            op: *op,
            arg: Box::new(subst_expr(arg, map, uv_map)),
            safepoint: *safepoint,
        },
        ExprKind::Convert { op, arg } => ExprKind::Convert {
            op: *op,
            arg: Box::new(subst_expr(arg, map, uv_map)),
        },
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => ExprKind::Select {
            cond: Box::new(subst_expr(cond, map, uv_map)),
            then_expr: Box::new(subst_expr(then_expr, map, uv_map)),
            else_expr: Box::new(subst_expr(else_expr, map, uv_map)),
        },
        ExprKind::Logical { op, lhs, rhs } => ExprKind::Logical {
            op: *op,
            lhs: Box::new(subst_expr(lhs, map, uv_map)),
            rhs: Box::new(subst_expr(rhs, map, uv_map)),
        },
        ExprKind::NewObj {
            shape,
            values,
            safepoint,
        } => ExprKind::NewObj {
            shape: *shape,
            values: values.iter().map(|v| subst_expr(v, map, uv_map)).collect(),
            safepoint: *safepoint,
        },
        ExprKind::NewArray {
            elements,
            safepoint,
        } => ExprKind::NewArray {
            elements: elements
                .iter()
                .map(|el| subst_expr(el, map, uv_map))
                .collect(),
            safepoint: *safepoint,
        },
        ExprKind::NewTypedArray {
            kind,
            arg,
            safepoint,
        } => ExprKind::NewTypedArray {
            kind: *kind,
            arg: Box::new(subst_expr(arg, map, uv_map)),
            safepoint: *safepoint,
        },
        ExprKind::PropGet {
            object,
            key,
            shape_hint,
            safepoint,
        } => ExprKind::PropGet {
            object: Box::new(subst_expr(object, map, uv_map)),
            key: match key {
                PropKey::Named(s) => PropKey::Named(*s),
                PropKey::Computed(k) => PropKey::Computed(Box::new(subst_expr(k, map, uv_map))),
            },
            shape_hint: *shape_hint,
            safepoint: *safepoint,
        },
        ExprKind::ElemGet {
            container,
            index,
            typed,
            safepoint,
        } => ExprKind::ElemGet {
            container: Box::new(subst_expr(container, map, uv_map)),
            index: Box::new(subst_expr(index, map, uv_map)),
            typed: *typed,
            safepoint: *safepoint,
        },
        ExprKind::LenGet { container } => ExprKind::LenGet {
            container: Box::new(subst_expr(container, map, uv_map)),
        },
        ExprKind::CallDirect {
            func,
            args,
            safepoint,
        } => ExprKind::CallDirect {
            func: *func,
            args: args.iter().map(|a| subst_expr(a, map, uv_map)).collect(),
            safepoint: *safepoint,
        },
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            is_new,
            known_callee,
            safepoint,
        } => ExprKind::CallDynamic {
            callee: Box::new(subst_expr(callee, map, uv_map)),
            this_arg: this_arg
                .as_deref()
                .map(|t| Box::new(subst_expr(t, map, uv_map))),
            args: args.iter().map(|a| subst_expr(a, map, uv_map)).collect(),
            is_new: *is_new,
            known_callee: *known_callee,
            safepoint: *safepoint,
        },
        ExprKind::CallAbi {
            symbol,
            args,
            safepoint,
        } => ExprKind::CallAbi {
            symbol: *symbol,
            args: args.iter().map(|a| subst_expr(a, map, uv_map)).collect(),
            safepoint: *safepoint,
        },
        ExprKind::ArrayPush1 {
            array,
            value,
            safepoint,
        } => ExprKind::ArrayPush1 {
            array: Box::new(subst_expr(array, map, uv_map)),
            value: Box::new(subst_expr(value, map, uv_map)),
            safepoint: *safepoint,
        },
        ExprKind::StrCharCodeAt {
            string,
            index,
            safepoint,
        } => ExprKind::StrCharCodeAt {
            string: Box::new(subst_expr(string, map, uv_map)),
            index: Box::new(subst_expr(index, map, uv_map)),
            safepoint: *safepoint,
        },
        ExprKind::RawMemLoad {
            ptr,
            offset,
            kind,
        } => ExprKind::RawMemLoad {
            ptr: Box::new(subst_expr(ptr, map, uv_map)),
            offset: Box::new(subst_expr(offset, map, uv_map)),
            kind: *kind,
        },
        ExprKind::RawMemStore {
            ptr,
            offset,
            value,
            kind,
        } => ExprKind::RawMemStore {
            ptr: Box::new(subst_expr(ptr, map, uv_map)),
            offset: Box::new(subst_expr(offset, map, uv_map)),
            value: Box::new(subst_expr(value, map, uv_map)),
            kind: *kind,
        },
        ExprKind::NumStrLen { value, safepoint } => ExprKind::NumStrLen {
            value: Box::new(subst_expr(value, map, uv_map)),
            safepoint: *safepoint,
        },
        ExprKind::NumStrCharCodeAt {
            value,
            index,
            safepoint,
        } => ExprKind::NumStrCharCodeAt {
            value: Box::new(subst_expr(value, map, uv_map)),
            index: Box::new(subst_expr(index, map, uv_map)),
            safepoint: *safepoint,
        },
        other => other.clone(),
    };
    Expr {
        kind,
        ty: e.ty,
        fx: e.fx,
    }
}

#[allow(clippy::too_many_arguments)]
fn rewrite_callee_stmts(
    stmts: &[Stmt],
    local_map: &HashMap<LocalId, Expr>,
    uv_map: &HashMap<u32, Expr>,
    label_map: &mut HashMap<LabelId, LabelId>,
    next_label: &mut u32,
    ret_local: Option<LocalId>,
    ret_label: LabelId,
    has_non_tail_return: &mut bool,
    is_tail_position: bool,
) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for (idx, s) in stmts.iter().enumerate() {
        let at_tail = is_tail_position && idx + 1 == stmts.len();
        match &s.kind {
            StmtKind::Expr(e) => out.push(Stmt::expr(subst_expr(e, local_map, uv_map))),
            StmtKind::AssignLocal { local, value } => {
                let target = match local_map.get(local) {
                    Some(Expr {
                        kind: ExprKind::Local(id),
                        ..
                    }) => *id,
                    _ => *local,
                };
                out.push(Stmt::assign_local(
                    target,
                    subst_expr(value, local_map, uv_map),
                ));
            }
            StmtKind::AssignGlobal { name, value, .. } => {
                out.push(Stmt::assign_global(
                    *name,
                    subst_expr(value, local_map, uv_map),
                ));
            }
            StmtKind::Throw { value, .. } => {
                out.push(Stmt::throw_stmt(subst_expr(value, local_map, uv_map)));
            }
            StmtKind::PropSet {
                object,
                key,
                value,
                shape_hint,
                ..
            } => {
                let new_key = match key {
                    PropKey::Named(s) => PropKey::Named(*s),
                    PropKey::Computed(k) => {
                        PropKey::Computed(Box::new(subst_expr(k, local_map, uv_map)))
                    }
                };
                let mut st = Stmt::prop_set(
                    subst_expr(object, local_map, uv_map),
                    new_key,
                    subst_expr(value, local_map, uv_map),
                );
                if let StmtKind::PropSet { shape_hint: sh, .. } = &mut st.kind {
                    *sh = *shape_hint;
                }
                out.push(st);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                typed,
                ..
            } => {
                out.push(Stmt::elem_set(
                    subst_expr(container, local_map, uv_map),
                    subst_expr(index, local_map, uv_map),
                    subst_expr(value, local_map, uv_map),
                    *typed,
                ));
            }
            StmtKind::Block { label, body } => {
                let new_lbl = label.map(|l| {
                    let nl = LabelId(*next_label);
                    *next_label += 1;
                    label_map.insert(l, nl);
                    nl
                });
                let new_body = rewrite_callee_stmts(
                    body,
                    local_map,
                    uv_map,
                    label_map,
                    next_label,
                    ret_local,
                    ret_label,
                    has_non_tail_return,
                    at_tail,
                );
                out.push(Stmt::block(new_lbl, new_body));
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let new_then = rewrite_callee_stmts(
                    then_body,
                    local_map,
                    uv_map,
                    label_map,
                    next_label,
                    ret_local,
                    ret_label,
                    has_non_tail_return,
                    at_tail,
                );
                let new_else = else_body.as_deref().map(|eb| {
                    rewrite_callee_stmts(
                        eb,
                        local_map,
                        uv_map,
                        label_map,
                        next_label,
                        ret_local,
                        ret_label,
                        has_non_tail_return,
                        at_tail,
                    )
                });
                out.push(Stmt::if_stmt(
                    subst_expr(cond, local_map, uv_map),
                    new_then,
                    new_else,
                ));
            }
            StmtKind::Loop {
                label,
                cond,
                update,
                body,
                ..
            } => {
                let new_lbl = label.map(|l| {
                    let nl = LabelId(*next_label);
                    *next_label += 1;
                    label_map.insert(l, nl);
                    nl
                });
                let new_cond = cond.as_ref().map(|c| subst_expr(c, local_map, uv_map));
                let new_body = rewrite_callee_stmts(
                    body,
                    local_map,
                    uv_map,
                    label_map,
                    next_label,
                    ret_local,
                    ret_label,
                    has_non_tail_return,
                    false,
                );
                let new_update = update.as_deref().map(|u| {
                    rewrite_callee_stmts(
                        u,
                        local_map,
                        uv_map,
                        label_map,
                        next_label,
                        ret_local,
                        ret_label,
                        has_non_tail_return,
                        false,
                    )
                });
                out.push(Stmt::loop_stmt(new_lbl, new_cond, new_update, new_body));
            }
            StmtKind::Switch {
                label,
                subject,
                cases,
                default_body,
                default_index,
            } => {
                let new_lbl = label.map(|l| {
                    let nl = LabelId(*next_label);
                    *next_label += 1;
                    label_map.insert(l, nl);
                    nl
                });
                let new_cases = cases
                    .iter()
                    .map(|c| SwitchCase {
                        test: subst_expr(&c.test, local_map, uv_map),
                        body: rewrite_callee_stmts(
                            &c.body,
                            local_map,
                            uv_map,
                            label_map,
                            next_label,
                            ret_local,
                            ret_label,
                            has_non_tail_return,
                            false,
                        ),
                    })
                    .collect();
                let new_def = default_body.as_deref().map(|d| {
                    rewrite_callee_stmts(
                        d,
                        local_map,
                        uv_map,
                        label_map,
                        next_label,
                        ret_local,
                        ret_label,
                        has_non_tail_return,
                        false,
                    )
                });
                out.push(Stmt::switch_stmt(
                    new_lbl,
                    subst_expr(subject, local_map, uv_map),
                    new_cases,
                    new_def,
                    *default_index,
                ));
            }
            StmtKind::Break { label } => {
                let new_lbl = label.map(|l| label_map.get(&l).copied().unwrap_or(l));
                out.push(Stmt::break_stmt(new_lbl));
            }
            StmtKind::Continue { label } => {
                let new_lbl = label.map(|l| label_map.get(&l).copied().unwrap_or(l));
                out.push(Stmt::continue_stmt(new_lbl));
            }
            StmtKind::Return { value } => {
                if let Some(rl) = ret_local {
                    let val = value.as_ref().map_or_else(Expr::const_undefined, |v| {
                        subst_expr(v, local_map, uv_map)
                    });
                    out.push(Stmt::assign_local(rl, val));
                } else if let Some(v) = value {
                    let val = subst_expr(v, local_map, uv_map);
                    if !val.fx.is_pure() {
                        out.push(Stmt::expr(val));
                    }
                }
                if !at_tail {
                    *has_non_tail_return = true;
                    out.push(Stmt::break_stmt(Some(ret_label)));
                }
            }
            StmtKind::AssignUpvalue { .. }
            | StmtKind::Try { .. }
            | StmtKind::SoaSet { .. }
            | StmtKind::Suspend { .. } => {}
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn expand_multi_call(
    cand: &InlineCandidate,
    args: &[Expr],
    captures: &[Expr],
    result_ty: ValType,
    locals: &mut Vec<LocalDecl>,
    next_label: &mut u32,
    pre: &mut Vec<Stmt>,
    need_result: bool,
) -> Option<LocalId> {
    if args.len() != cand.params.len() || captures.len() != cand.upvalues.len() {
        return None;
    }
    let mut uv_map: HashMap<u32, Expr> = HashMap::new();
    let mut init_stmts: Vec<Stmt> = Vec::new();
    for (uv, cap) in cand.upvalues.iter().zip(captures.iter()) {
        if cap.ty != uv.ty {
            return None;
        }
        if is_trivially_duplicable(cap) {
            uv_map.insert(uv.slot, cap.clone());
        } else {
            let cid = fresh_local(locals, uv.ty, "_inl_c");
            init_stmts.push(Stmt::assign_local(cid, cap.clone()));
            uv_map.insert(uv.slot, Expr::local(cid, uv.ty));
        }
    }

    let mut local_map: HashMap<LocalId, Expr> = HashMap::new();
    for (idx, (&pid, arg)) in cand.params.iter().zip(args.iter()).enumerate() {
        let param_ty = cand.locals[pid.0 as usize].ty;
        let coerced = if arg.ty == param_ty {
            arg.clone()
        } else {
            match (arg.ty, param_ty) {
                (ValType::I32, ValType::F64) => Expr::convert(crate::ir::ConvertOp::I32ToF64, arg.clone()),
                (ValType::U32, ValType::F64) => Expr::convert(crate::ir::ConvertOp::U32ToF64, arg.clone()),
                (ValType::I32, ValType::JsVal) => Expr::convert(crate::ir::ConvertOp::BoxI32, arg.clone()),
                (ValType::U32, ValType::JsVal) => Expr::convert(crate::ir::ConvertOp::BoxU32, arg.clone()),
                (ValType::F64, ValType::JsVal) => Expr::convert(crate::ir::ConvertOp::BoxF64, arg.clone()),
                _ => return None,
            }
        };
        let mutated = cand.mutates_param.get(idx).copied().unwrap_or(false);
        if !mutated && is_trivially_duplicable(&coerced) {
            local_map.insert(pid, coerced);
        } else {
            let new_id = fresh_local(locals, param_ty, "_inl_p");
            init_stmts.push(Stmt::assign_local(new_id, coerced));
            local_map.insert(pid, Expr::local(new_id, param_ty));
        }
    }

    for decl in &cand.locals {
        if !cand.params.contains(&decl.id) {
            let new_id = fresh_local(locals, decl.ty, "_inl");
            local_map.insert(decl.id, Expr::local(new_id, decl.ty));
        }
    }

    let ret_ty = if result_ty != ValType::None {
        result_ty
    } else {
        cand.return_type
    };
    let ret_local = if need_result && ret_ty != ValType::None {
        Some(fresh_local(locals, ret_ty, "_inl_ret"))
    } else {
        None
    };

    let ret_label = LabelId(*next_label);
    *next_label += 1;
    let mut label_map = HashMap::new();
    let mut has_non_tail_return = false;
    let mut inlined_body = rewrite_callee_stmts(
        &cand.body,
        &local_map,
        &uv_map,
        &mut label_map,
        next_label,
        ret_local,
        ret_label,
        &mut has_non_tail_return,
        true,
    );

    if let Some(rl) = ret_local {
        if ret_ty == ValType::JsVal {
            pre.push(Stmt::assign_local(rl, Expr::const_undefined()));
        }
        pre.extend(init_stmts);
        if has_non_tail_return {
            pre.push(Stmt::block(Some(ret_label), inlined_body));
        } else {
            pre.append(&mut inlined_body);
        }
        Some(rl)
    } else {
        pre.extend(init_stmts);
        if has_non_tail_return {
            pre.push(Stmt::block(Some(ret_label), inlined_body));
        } else {
            pre.append(&mut inlined_body);
        }
        None
    }
}

fn invalidate_closures_touching(
    local_closures: &mut HashMap<LocalId, (FuncId, Vec<Expr>)>,
    modified: LocalId,
) {
    local_closures.remove(&modified);
    local_closures.retain(|_, (_, caps)| {
        !caps
            .iter()
            .any(|c| matches!(c.kind, ExprKind::Local(id) if id == modified))
    });
}

#[allow(clippy::too_many_arguments)]
fn inline_in_stmts(
    stmts: &mut Vec<Stmt>,
    caller_id: FuncId,
    candidates: &HashMap<FuncId, InlineCandidate>,
    locals: &mut Vec<LocalDecl>,
    next_label: &mut u32,
    expansions: &mut usize,
    changed: &mut bool,
    local_closures: &mut HashMap<LocalId, (FuncId, Vec<Expr>)>,
) {
    let mut out = Vec::with_capacity(stmts.len());
    for mut stmt in std::mem::take(stmts) {
        let mut pre = Vec::new();
        match &mut stmt.kind {
            StmtKind::Expr(e) => {
                if *expansions < MAX_EXPANSIONS_PER_FUNC
                    && let ExprKind::CallDirect { func, args, .. } = &mut e.kind
                    && *func != caller_id
                    && let Some(cand) = candidates.get(func)
                    && cand.upvalues.is_empty()
                    && cand.single_ret.is_none()
                    && args.len() == cand.params.len()
                {
                    let mut h = true;
                    for a in args.iter_mut() {
                        inline_in_expr(
                            a,
                            caller_id,
                            candidates,
                            locals,
                            next_label,
                            &mut pre,
                            expansions,
                            changed,
                            local_closures,
                            h,
                        );
                        h &= a.fx.is_pure();
                    }
                    let mut tmp = Vec::new();
                    expand_multi_call(
                        cand,
                        args,
                        &[],
                        ValType::None,
                        locals,
                        next_label,
                        &mut tmp,
                        false,
                    );
                    if !tmp.is_empty() {
                        pre.extend(tmp);
                        *expansions += 1;
                        *changed = true;
                        out.extend(pre);
                        continue;
                    }
                }
                inline_in_expr(
                    e,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    &mut pre,
                    expansions,
                    changed,
                    local_closures,
                    true,
                );
            }
            StmtKind::AssignLocal { local, value } => {
                inline_in_expr(
                    value,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    &mut pre,
                    expansions,
                    changed,
                    local_closures,
                    true,
                );
                let target = *local;
                invalidate_closures_touching(local_closures, target);
                if let ExprKind::MakeClosure { func, captures, .. } = &value.kind
                    && captures.iter().all(is_trivially_duplicable)
                {
                    local_closures.insert(target, (*func, captures.clone()));
                }
            }
            StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. } => {
                inline_in_expr(
                    e,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    &mut pre,
                    expansions,
                    changed,
                    local_closures,
                    true,
                );
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                inline_in_expr(
                    object,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    &mut pre,
                    expansions,
                    changed,
                    local_closures,
                    true,
                );
                let mut h = object.fx.is_pure();
                if let PropKey::Computed(k) = key {
                    inline_in_expr(
                        k,
                        caller_id,
                        candidates,
                        locals,
                        next_label,
                        &mut pre,
                        expansions,
                        changed,
                        local_closures,
                        h,
                    );
                    h &= k.fx.is_pure();
                }
                inline_in_expr(
                    value,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    &mut pre,
                    expansions,
                    changed,
                    local_closures,
                    h,
                );
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                inline_in_expr(
                    container,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    &mut pre,
                    expansions,
                    changed,
                    local_closures,
                    true,
                );
                let mut h = container.fx.is_pure();
                inline_in_expr(
                    index,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    &mut pre,
                    expansions,
                    changed,
                    local_closures,
                    h,
                );
                h &= index.fx.is_pure();
                inline_in_expr(
                    value,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    &mut pre,
                    expansions,
                    changed,
                    local_closures,
                    h,
                );
            }
            StmtKind::Block { body, .. } => {
                let mut nested = local_closures.clone();
                inline_in_stmts(
                    body,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    expansions,
                    changed,
                    &mut nested,
                );
                let mut mod_set = HashSet::new();
                collect_modified_locals(body, &mut mod_set);
                for m in mod_set {
                    invalidate_closures_touching(local_closures, m);
                }
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                inline_in_expr(
                    cond,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    &mut pre,
                    expansions,
                    changed,
                    local_closures,
                    true,
                );
                let mut then_closures = local_closures.clone();
                inline_in_stmts(
                    then_body,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    expansions,
                    changed,
                    &mut then_closures,
                );
                let mut mod_set = HashSet::new();
                collect_modified_locals(then_body, &mut mod_set);
                if let Some(eb) = else_body {
                    let mut else_closures = local_closures.clone();
                    inline_in_stmts(
                        eb,
                        caller_id,
                        candidates,
                        locals,
                        next_label,
                        expansions,
                        changed,
                        &mut else_closures,
                    );
                    collect_modified_locals(eb, &mut mod_set);
                }
                for m in mod_set {
                    invalidate_closures_touching(local_closures, m);
                }
            }
            StmtKind::Loop { update, body, .. } => {
                let mut mod_set = HashSet::new();
                collect_modified_locals(body, &mut mod_set);
                if let Some(u) = update {
                    collect_modified_locals(u, &mut mod_set);
                }
                for m in mod_set {
                    invalidate_closures_touching(local_closures, m);
                }
                let mut body_closures = local_closures.clone();
                inline_in_stmts(
                    body,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    expansions,
                    changed,
                    &mut body_closures,
                );
                if let Some(u) = update {
                    let mut upd_closures = local_closures.clone();
                    inline_in_stmts(
                        u,
                        caller_id,
                        candidates,
                        locals,
                        next_label,
                        expansions,
                        changed,
                        &mut upd_closures,
                    );
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                inline_in_expr(
                    subject,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    &mut pre,
                    expansions,
                    changed,
                    local_closures,
                    true,
                );
                let mut mod_set = HashSet::new();
                for c in cases {
                    collect_modified_locals(&c.body, &mut mod_set);
                    let mut case_closures = local_closures.clone();
                    inline_in_stmts(
                        &mut c.body,
                        caller_id,
                        candidates,
                        locals,
                        next_label,
                        expansions,
                        changed,
                        &mut case_closures,
                    );
                }
                if let Some(d) = default_body {
                    collect_modified_locals(d, &mut mod_set);
                    let mut def_closures = local_closures.clone();
                    inline_in_stmts(
                        d,
                        caller_id,
                        candidates,
                        locals,
                        next_label,
                        expansions,
                        changed,
                        &mut def_closures,
                    );
                }
                for m in mod_set {
                    invalidate_closures_touching(local_closures, m);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                local_closures.clear();
                let mut empty = HashMap::new();
                inline_in_stmts(
                    try_body,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    expansions,
                    changed,
                    &mut empty,
                );
                if let Some(cb) = catch_body {
                    let mut empty = HashMap::new();
                    inline_in_stmts(
                        cb,
                        caller_id,
                        candidates,
                        locals,
                        next_label,
                        expansions,
                        changed,
                        &mut empty,
                    );
                }
                if let Some(fb) = finally_body {
                    let mut empty = HashMap::new();
                    inline_in_stmts(
                        fb,
                        caller_id,
                        candidates,
                        locals,
                        next_label,
                        expansions,
                        changed,
                        &mut empty,
                    );
                }
            }
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    inline_in_expr(
                        v,
                        caller_id,
                        candidates,
                        locals,
                        next_label,
                        &mut pre,
                        expansions,
                        changed,
                        local_closures,
                        true,
                    );
                }
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
            StmtKind::SoaSet { index, value, .. } => {
                inline_in_expr(
                    index,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    &mut pre,
                    expansions,
                    changed,
                    local_closures,
                    true,
                );
                let h = index.fx.is_pure();
                inline_in_expr(
                    value,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    &mut pre,
                    expansions,
                    changed,
                    local_closures,
                    h,
                );
            }
            StmtKind::Suspend { value, .. } => {
                inline_in_expr(
                    value,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    &mut pre,
                    expansions,
                    changed,
                    local_closures,
                    true,
                );
            }
        }
        out.extend(pre);
        out.push(stmt);
    }
    *stmts = out;
}

#[allow(clippy::too_many_arguments)]
fn inline_in_expr(
    expr: &mut Expr,
    caller_id: FuncId,
    candidates: &HashMap<FuncId, InlineCandidate>,
    locals: &mut Vec<LocalDecl>,
    next_label: &mut u32,
    pre: &mut Vec<Stmt>,
    expansions: &mut usize,
    changed: &mut bool,
    local_closures: &HashMap<LocalId, (FuncId, Vec<Expr>)>,
    allow_hoist: bool,
) {
    match &mut expr.kind {
        ExprKind::ArrayPush1 { array, value, .. } => {
            inline_in_expr(
                array,
                caller_id,
                candidates,
                locals,
                next_label,
                pre,
                expansions,
                changed,
                local_closures,
                allow_hoist,
            );
            let h = allow_hoist && array.fx.is_pure();
            inline_in_expr(
                value,
                caller_id,
                candidates,
                locals,
                next_label,
                pre,
                expansions,
                changed,
                local_closures,
                h,
            );
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            inline_in_expr(
                lhs,
                caller_id,
                candidates,
                locals,
                next_label,
                pre,
                expansions,
                changed,
                local_closures,
                allow_hoist,
            );
            let h = allow_hoist && lhs.fx.is_pure();
            inline_in_expr(
                rhs,
                caller_id,
                candidates,
                locals,
                next_label,
                pre,
                expansions,
                changed,
                local_closures,
                h,
            );
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::LenGet { container: arg } => {
            inline_in_expr(
                arg,
                caller_id,
                candidates,
                locals,
                next_label,
                pre,
                expansions,
                changed,
                local_closures,
                allow_hoist,
            );
        }
        ExprKind::NewObj { values, .. } => {
            let mut h = allow_hoist;
            for v in values {
                inline_in_expr(
                    v,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    pre,
                    expansions,
                    changed,
                    local_closures,
                    h,
                );
                h &= v.fx.is_pure();
            }
        }
        ExprKind::NewArray { elements, .. } => {
            let mut h = allow_hoist;
            for el in elements {
                inline_in_expr(
                    el,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    pre,
                    expansions,
                    changed,
                    local_closures,
                    h,
                );
                h &= el.fx.is_pure();
            }
        }
        ExprKind::CallDirect { func, args, .. } => {
            let mut h = allow_hoist;
            for a in args.iter_mut() {
                inline_in_expr(
                    a,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    pre,
                    expansions,
                    changed,
                    local_closures,
                    h,
                );
                h &= a.fx.is_pure();
            }
            if *func != caller_id
                && *expansions < MAX_EXPANSIONS_PER_FUNC
                && let Some(cand) = candidates.get(func)
                && cand.upvalues.is_empty()
                && args.len() == cand.params.len()
            {
                if let Some(ret_expr) = &cand.single_ret {
                    if allow_hoist || args.iter().all(is_trivially_duplicable) {
                        let mut map = HashMap::new();
                        let empty_uv = HashMap::new();
                        for (pid, arg) in cand.params.iter().zip(args.iter()) {
                            if is_trivially_duplicable(arg) {
                                map.insert(*pid, arg.clone());
                            } else {
                                let new_id = fresh_local(locals, arg.ty, "_inl");
                                pre.push(Stmt::assign_local(new_id, arg.clone()));
                                map.insert(*pid, Expr::local(new_id, arg.ty));
                            }
                        }
                        *expr = subst_expr(ret_expr, &map, &empty_uv);
                        *expansions += 1;
                        *changed = true;
                    }
                } else if allow_hoist
                    && expr.ty == cand.return_type
                    && expr.ty != ValType::None
                    && let Some(rl) = expand_multi_call(
                        cand,
                        args,
                        &[],
                        expr.ty,
                        locals,
                        next_label,
                        pre,
                        true,
                    )
                {
                    *expr = Expr::local(rl, expr.ty);
                    *expansions += 1;
                    *changed = true;
                }
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            is_new,
            ..
        } => {
            let mut h = allow_hoist;
            inline_in_expr(
                callee,
                caller_id,
                candidates,
                locals,
                next_label,
                pre,
                expansions,
                changed,
                local_closures,
                h,
            );
            let callee_pure_for_hoist = callee.fx.is_pure()
                || matches!(&callee.kind, ExprKind::MakeClosure { captures, .. } if captures.iter().all(|c| c.fx.is_pure()));
            h &= callee_pure_for_hoist;
            if let Some(t) = this_arg {
                inline_in_expr(
                    t,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    pre,
                    expansions,
                    changed,
                    local_closures,
                    h,
                );
                h &= t.fx.is_pure();
            }
            for a in args.iter_mut() {
                inline_in_expr(
                    a,
                    caller_id,
                    candidates,
                    locals,
                    next_label,
                    pre,
                    expansions,
                    changed,
                    local_closures,
                    h,
                );
                h &= a.fx.is_pure();
            }
            if allow_hoist
                && !*is_new
                && this_arg.is_none()
                && *expansions < MAX_EXPANSIONS_PER_FUNC
                && expr.ty != ValType::None
            {
                let resolved: Option<(FuncId, Vec<Expr>)> = match &callee.kind {
                    ExprKind::MakeClosure { func, captures, .. } => {
                        Some((*func, captures.clone()))
                    }
                    ExprKind::Local(lid) => local_closures.get(lid).cloned(),
                    _ => None,
                };
                if let Some((target_fid, caps)) = resolved
                    && target_fid != caller_id
                    && let Some(cand) = candidates.get(&target_fid)
                    && expr.ty == cand.return_type
                    && args.len() == cand.params.len()
                    && caps.len() == cand.upvalues.len()
                    && let Some(rl) = expand_multi_call(
                        cand,
                        args,
                        &caps,
                        expr.ty,
                        locals,
                        next_label,
                        pre,
                        true,
                    )
                {
                    *expr = Expr::local(rl, expr.ty);
                    *expansions += 1;
                    *changed = true;
                }
            }
        }
        _ => {}
    }
}
