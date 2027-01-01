//! Escape analysis and fixed-point scalar replacement of aggregates (SRA).
//!
//! 1. **Fixed-point aggregate SRA** (iterated up to `MAX_SRA_ROUNDS` per function):
//!    - Non-escaping `NewObj` locals (uniform shape, distinct keys, no `__proto__`,
//!      definitely initialized before use, only accessed via named `PropGet` / `PropSet`
//!      on known shape keys) -> one scalar local per read/written field.
//!    - Non-escaping fixed-length `NewArray` locals (uniform constant length, definitely
//!      initialized before use, only accessed at in-bounds constant indices or `.length`)
//!      -> one scalar local per element.
//!    - Non-escaping dead `MakeClosure` / `NewObj` / `NewArray` locals with zero uses
//!      (e.g. left behind after closure inlining) -> eliminated while preserving any
//!      side-effecting subexpressions.
//! 2. **Non-escaping numeric-string scalar replacement**:
//!    When a non-param local `t` is only assigned `<num> + ""` (or `"" + <num>`)
//!    and every read of `t` is exclusively `t.length` or `t.charCodeAt(idx)`, `t`
//!    never escapes and is replaced with an unboxed `F64` local.

use std::collections::{HashMap, HashSet};

use crate::ir::{
    BinOp, ConstLit, ConvertOp, Effects, Expr, ExprKind, LocalId, PropKey, ShapeDescId, Stmt,
    StmtKind, StringId, ValType,
};
use crate::module::{AotFunction, AotModule, FunctionLowering, LocalDecl, ShapeDescriptor};

const MAX_SRA_ROUNDS: usize = 6;
const MAX_SRA_FIELDS: usize = 16;

pub fn run(module: &mut AotModule) {
    let strings = module.strings.clone();
    let shapes = module.shapes.clone();
    for func in &mut module.functions {
        scalar_replace_aggregates(func, &shapes, &strings);
        scalar_replace_num_strings(func, &strings);
    }
}

// ============================================================================
// Part 1: Fixed-point aggregate SRA (NewObj / fixed NewArray / dead MakeClosure)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
enum AggKind {
    Object(ShapeDescId),
    Array(usize),
    DeadClosure,
}

#[derive(Default)]
struct AggInfo {
    kind: Option<AggKind>,
    defs: usize,
    uses: usize,
    escaped: bool,
    read_slots: HashSet<usize>,
    written_slots: HashSet<usize>,
}

fn const_array_index(e: &Expr, len: usize) -> Option<usize> {
    match e.kind {
        ExprKind::Const(ConstLit::I32(v)) if v >= 0 && (v as usize) < len => Some(v as usize),
        ExprKind::Const(ConstLit::U32(v)) if (v as usize) < len => Some(v as usize),
        ExprKind::Const(ConstLit::F64(f))
            if f.is_finite() && f >= 0.0 && f.fract() == 0.0 && (f as usize) < len =>
        {
            Some(f as usize)
        }
        _ => None,
    }
}

fn shape_key_index(
    shapes: &[ShapeDescriptor],
    strings: &[String],
    shape: ShapeDescId,
    key: StringId,
) -> Option<usize> {
    let desc = shapes.get(shape.0 as usize)?;
    if desc.keys.len() > MAX_SRA_FIELDS {
        return None;
    }
    desc.keys.iter().position(|&k| k == key).filter(|_| {
        // Reject shapes with duplicate keys or __proto__
        let mut seen = HashSet::with_capacity(desc.keys.len());
        for &k in &desc.keys {
            if strings.get(k.0 as usize).map(String::as_str) == Some("__proto__") {
                return false;
            }
            if !seen.insert(k) {
                return false;
            }
        }
        true
    })
}

fn shape_is_sra_eligible(
    shapes: &[ShapeDescriptor],
    strings: &[String],
    shape: ShapeDescId,
    val_len: usize,
) -> bool {
    let Some(desc) = shapes.get(shape.0 as usize) else {
        return false;
    };
    if desc.keys.len() != val_len || desc.keys.len() > MAX_SRA_FIELDS {
        return false;
    }
    let mut seen = HashSet::with_capacity(desc.keys.len());
    for &k in &desc.keys {
        if strings.get(k.0 as usize).map(String::as_str) == Some("__proto__") {
            return false;
        }
        if !seen.insert(k) {
            return false;
        }
    }
    true
}

/// Pass 1: discover candidate locals based solely on their definitions.
fn discover_agg_defs(
    stmts: &[Stmt],
    shapes: &[ShapeDescriptor],
    strings: &[String],
    info: &mut HashMap<LocalId, AggInfo>,
) {
    for s in stmts {
        match &s.kind {
            StmtKind::AssignLocal { local, value } => {
                let entry = info.entry(*local).or_default();
                entry.defs += 1;
                let def_kind = match &value.kind {
                    ExprKind::NewObj { shape, values, .. }
                        if shape_is_sra_eligible(shapes, strings, *shape, values.len()) =>
                    {
                        Some(AggKind::Object(*shape))
                    }
                    ExprKind::NewArray { elements, .. }
                        if !elements.is_empty() && elements.len() <= MAX_SRA_FIELDS =>
                    {
                        Some(AggKind::Array(elements.len()))
                    }
                    ExprKind::MakeClosure { .. } => Some(AggKind::DeadClosure),
                    _ => None,
                };
                match (&entry.kind, def_kind) {
                    (None, Some(k)) if !entry.escaped => entry.kind = Some(k),
                    (Some(existing), Some(k)) if *existing == k && !entry.escaped => {}
                    _ => {
                        entry.escaped = true;
                        entry.kind = None;
                    }
                }
            }
            StmtKind::Block { body, .. } => discover_agg_defs(body, shapes, strings, info),
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                discover_agg_defs(then_body, shapes, strings, info);
                if let Some(eb) = else_body {
                    discover_agg_defs(eb, shapes, strings, info);
                }
            }
            StmtKind::Loop { body, update, .. } => {
                discover_agg_defs(body, shapes, strings, info);
                if let Some(u) = update {
                    discover_agg_defs(u, shapes, strings, info);
                }
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    discover_agg_defs(&c.body, shapes, strings, info);
                }
                if let Some(d) = default_body {
                    discover_agg_defs(d, shapes, strings, info);
                }
            }
            StmtKind::Try {
                try_body,
                catch_local,
                catch_body,
                finally_body,
            } => {
                if let Some(cl) = catch_local {
                    let entry = info.entry(*cl).or_default();
                    entry.escaped = true;
                    entry.kind = None;
                }
                discover_agg_defs(try_body, shapes, strings, info);
                if let Some(cb) = catch_body {
                    discover_agg_defs(cb, shapes, strings, info);
                }
                if let Some(fb) = finally_body {
                    discover_agg_defs(fb, shapes, strings, info);
                }
            }
            StmtKind::Suspend { result_local, .. } => {
                let entry = info.entry(*result_local).or_default();
                entry.escaped = true;
                entry.kind = None;
            }
            _ => {}
        }
    }
}

/// Pass 2: verify every use of candidate locals is non-escaping and definitely initialized.
fn analyze_agg_uses_stmts(
    stmts: &[Stmt],
    shapes: &[ShapeDescriptor],
    strings: &[String],
    info: &mut HashMap<LocalId, AggInfo>,
    must_init: &mut HashSet<LocalId>,
) {
    for s in stmts {
        match &s.kind {
            StmtKind::AssignLocal { local, value } => {
                analyze_agg_uses_expr(value, shapes, strings, info, must_init);
                must_init.insert(*local);
            }
            StmtKind::Expr(e)
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. }
            | StmtKind::Suspend { value: e, .. } => {
                analyze_agg_uses_expr(e, shapes, strings, info, must_init);
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                let mut handled_obj = false;
                if let ExprKind::Local(lid) = object.kind
                    && let PropKey::Named(k) = key
                    && let Some(entry) = info.get_mut(&lid)
                    && !entry.escaped
                    && let Some(AggKind::Object(shape)) = entry.kind
                {
                    if must_init.contains(&lid)
                        && let Some(slot) = shape_key_index(shapes, strings, shape, *k)
                    {
                        entry.uses += 1;
                        entry.written_slots.insert(slot);
                        handled_obj = true;
                    } else {
                        entry.escaped = true;
                    }
                }
                if !handled_obj {
                    analyze_agg_uses_expr(object, shapes, strings, info, must_init);
                }
                if let PropKey::Computed(k) = key {
                    analyze_agg_uses_expr(k, shapes, strings, info, must_init);
                }
                analyze_agg_uses_expr(value, shapes, strings, info, must_init);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                typed,
                ..
            } => {
                let mut handled_arr = false;
                if typed.is_none()
                    && let ExprKind::Local(lid) = container.kind
                    && let Some(entry) = info.get_mut(&lid)
                    && !entry.escaped
                    && let Some(AggKind::Array(len)) = entry.kind
                {
                    if must_init.contains(&lid)
                        && let Some(slot) = const_array_index(index, len)
                    {
                        entry.uses += 1;
                        entry.written_slots.insert(slot);
                        handled_arr = true;
                    } else {
                        entry.escaped = true;
                    }
                }
                if !handled_arr {
                    analyze_agg_uses_expr(container, shapes, strings, info, must_init);
                }
                analyze_agg_uses_expr(index, shapes, strings, info, must_init);
                analyze_agg_uses_expr(value, shapes, strings, info, must_init);
            }
            StmtKind::SoaSet { index, value, .. } => {
                analyze_agg_uses_expr(index, shapes, strings, info, must_init);
                analyze_agg_uses_expr(value, shapes, strings, info, must_init);
            }
            StmtKind::Block { body, .. } => {
                let mut sub_init = must_init.clone();
                analyze_agg_uses_stmts(body, shapes, strings, info, &mut sub_init);
                // Conservative: do not assume block completed without break
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                analyze_agg_uses_expr(cond, shapes, strings, info, must_init);
                let mut then_init = must_init.clone();
                analyze_agg_uses_stmts(then_body, shapes, strings, info, &mut then_init);
                if let Some(eb) = else_body {
                    let mut else_init = must_init.clone();
                    analyze_agg_uses_stmts(eb, shapes, strings, info, &mut else_init);
                    for &lid in &then_init {
                        if else_init.contains(&lid) {
                            must_init.insert(lid);
                        }
                    }
                }
            }
            StmtKind::Loop {
                cond, body, update, ..
            } => {
                if let Some(c) = cond {
                    analyze_agg_uses_expr(c, shapes, strings, info, must_init);
                }
                let mut body_init = must_init.clone();
                analyze_agg_uses_stmts(body, shapes, strings, info, &mut body_init);
                if let Some(u) = update {
                    let mut upd_init = must_init.clone();
                    analyze_agg_uses_stmts(u, shapes, strings, info, &mut upd_init);
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                analyze_agg_uses_expr(subject, shapes, strings, info, must_init);
                for c in cases {
                    analyze_agg_uses_expr(&c.test, shapes, strings, info, must_init);
                    let mut case_init = must_init.clone();
                    analyze_agg_uses_stmts(&c.body, shapes, strings, info, &mut case_init);
                }
                if let Some(d) = default_body {
                    let mut def_init = must_init.clone();
                    analyze_agg_uses_stmts(d, shapes, strings, info, &mut def_init);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                let mut try_init = must_init.clone();
                analyze_agg_uses_stmts(try_body, shapes, strings, info, &mut try_init);
                if let Some(cb) = catch_body {
                    let mut catch_init = must_init.clone();
                    analyze_agg_uses_stmts(cb, shapes, strings, info, &mut catch_init);
                }
                if let Some(fb) = finally_body {
                    let mut fin_init = must_init.clone();
                    analyze_agg_uses_stmts(fb, shapes, strings, info, &mut fin_init);
                }
            }
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    analyze_agg_uses_expr(v, shapes, strings, info, must_init);
                }
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
        }
    }
}

fn analyze_agg_uses_expr(
    expr: &Expr,
    shapes: &[ShapeDescriptor],
    strings: &[String],
    info: &mut HashMap<LocalId, AggInfo>,
    must_init: &HashSet<LocalId>,
) {
    match &expr.kind {
        ExprKind::PropGet { object, key, .. } => {
            if let ExprKind::Local(lid) = object.kind
                && let PropKey::Named(k) = key
                && let Some(entry) = info.get_mut(&lid)
                && !entry.escaped
            {
                match entry.kind {
                    Some(AggKind::Object(shape)) => {
                        if must_init.contains(&lid)
                            && let Some(slot) = shape_key_index(shapes, strings, shape, *k)
                        {
                            entry.uses += 1;
                            entry.read_slots.insert(slot);
                            return;
                        }
                        entry.escaped = true;
                        return;
                    }
                    Some(AggKind::Array(_))
                        if strings.get(k.0 as usize).map(String::as_str) == Some("length") =>
                    {
                        if must_init.contains(&lid) {
                            entry.uses += 1;
                            return;
                        }
                        entry.escaped = true;
                        return;
                    }
                    _ => {
                        entry.escaped = true;
                        return;
                    }
                }
            }
            analyze_agg_uses_expr(object, shapes, strings, info, must_init);
            if let PropKey::Computed(k) = key {
                analyze_agg_uses_expr(k, shapes, strings, info, must_init);
            }
        }
        ExprKind::ElemGet {
            container,
            index,
            typed,
            ..
        } => {
            if typed.is_none()
                && let ExprKind::Local(lid) = container.kind
                && let Some(entry) = info.get_mut(&lid)
                && !entry.escaped
                && let Some(AggKind::Array(len)) = entry.kind
            {
                if must_init.contains(&lid)
                    && let Some(slot) = const_array_index(index, len)
                {
                    entry.uses += 1;
                    entry.read_slots.insert(slot);
                    analyze_agg_uses_expr(index, shapes, strings, info, must_init);
                    return;
                }
                entry.escaped = true;
                analyze_agg_uses_expr(index, shapes, strings, info, must_init);
                return;
            }
            analyze_agg_uses_expr(container, shapes, strings, info, must_init);
            analyze_agg_uses_expr(index, shapes, strings, info, must_init);
        }
        ExprKind::LenGet { container } => {
            if let ExprKind::Local(lid) = container.kind
                && let Some(entry) = info.get_mut(&lid)
                && !entry.escaped
                && let Some(AggKind::Array(_)) = entry.kind
            {
                if must_init.contains(&lid) {
                    entry.uses += 1;
                    return;
                }
                entry.escaped = true;
                return;
            }
            analyze_agg_uses_expr(container, shapes, strings, info, must_init);
        }
        ExprKind::Local(lid) => {
            if let Some(entry) = info.get_mut(lid) {
                entry.escaped = true;
            }
        }
        ExprKind::Const(_)
        | ExprKind::This
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::SoaReset { .. }
        | ExprKind::SoaLen { .. } => {}
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. }
        | ExprKind::NumStrLen { value: arg, .. }
        | ExprKind::SoaGet { index: arg, .. } => {
            analyze_agg_uses_expr(arg, shapes, strings, info, must_init);
        }
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Logical { lhs, rhs, .. }
        | ExprKind::ArrayPush1 {
            array: lhs,
            value: rhs,
            ..
        }
        | ExprKind::StrCharCodeAt {
            string: lhs,
            index: rhs,
            ..
        }
        | ExprKind::RawMemLoad {
            ptr: lhs,
            offset: rhs,
            ..
        }
        | ExprKind::NumStrCharCodeAt {
            value: lhs,
            index: rhs,
            ..
        } => {
            analyze_agg_uses_expr(lhs, shapes, strings, info, must_init);
            analyze_agg_uses_expr(rhs, shapes, strings, info, must_init);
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
            analyze_agg_uses_expr(cond, shapes, strings, info, must_init);
            analyze_agg_uses_expr(then_expr, shapes, strings, info, must_init);
            analyze_agg_uses_expr(else_expr, shapes, strings, info, must_init);
        }
        ExprKind::CallDirect { args, .. }
        | ExprKind::CallAbi { args, .. }
        | ExprKind::NewObj { values: args, .. }
        | ExprKind::NewArray { elements: args, .. }
        | ExprKind::MakeClosure { captures: args, .. }
        | ExprKind::SoaPush { fields: args, .. } => {
            for a in args {
                analyze_agg_uses_expr(a, shapes, strings, info, must_init);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            analyze_agg_uses_expr(callee, shapes, strings, info, must_init);
            if let Some(t) = this_arg {
                analyze_agg_uses_expr(t, shapes, strings, info, must_init);
            }
            for a in args {
                analyze_agg_uses_expr(a, shapes, strings, info, must_init);
            }
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            analyze_agg_uses_expr(array, shapes, strings, info, must_init);
            for c in captures {
                analyze_agg_uses_expr(c, shapes, strings, info, must_init);
            }
            if let Some(i) = init {
                analyze_agg_uses_expr(i, shapes, strings, info, must_init);
            }
        }
        ExprKind::ArrayFilterMapReduce {
            array,
            filter_caps,
            map_caps,
            reduce_caps,
            init,
            ..
        } => {
            analyze_agg_uses_expr(array, shapes, strings, info, must_init);
            for c in filter_caps
                .iter()
                .chain(map_caps.iter())
                .chain(reduce_caps.iter())
            {
                analyze_agg_uses_expr(c, shapes, strings, info, must_init);
            }
            analyze_agg_uses_expr(init, shapes, strings, info, must_init);
        }
        ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => {
            analyze_agg_uses_expr(array, shapes, strings, info, must_init);
            for c in filter_caps {
                analyze_agg_uses_expr(c, shapes, strings, info, must_init);
            }
        }
    }
}

struct AggReplacement {
    kind: AggKind,
    /// Slot index -> scalar LocalId (only for slots that are read).
    slot_locals: HashMap<usize, LocalId>,
}

fn fresh_sra_local(locals: &mut Vec<LocalDecl>, ty: ValType, prefix: &str) -> LocalId {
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

fn expr_mentions_any_local(e: &Expr, set: &HashSet<LocalId>) -> bool {
    match &e.kind {
        ExprKind::Local(id) => set.contains(id),
        ExprKind::Const(_)
        | ExprKind::This
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::SoaReset { .. }
        | ExprKind::SoaLen { .. } => false,
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::LenGet { container: arg }
        | ExprKind::NewTypedArray { arg, .. }
        | ExprKind::NumStrLen { value: arg, .. }
        | ExprKind::SoaGet { index: arg, .. } => expr_mentions_any_local(arg, set),
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Logical { lhs, rhs, .. }
        | ExprKind::ElemGet {
            container: lhs,
            index: rhs,
            ..
        }
        | ExprKind::ArrayPush1 {
            array: lhs,
            value: rhs,
            ..
        }
        | ExprKind::StrCharCodeAt {
            string: lhs,
            index: rhs,
            ..
        }
        | ExprKind::RawMemLoad {
            ptr: lhs,
            offset: rhs,
            ..
        }
        | ExprKind::NumStrCharCodeAt {
            value: lhs,
            index: rhs,
            ..
        } => expr_mentions_any_local(lhs, set) || expr_mentions_any_local(rhs, set),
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
            expr_mentions_any_local(cond, set)
                || expr_mentions_any_local(then_expr, set)
                || expr_mentions_any_local(else_expr, set)
        }
        ExprKind::PropGet { object, key, .. } => {
            expr_mentions_any_local(object, set)
                || matches!(key, PropKey::Computed(k) if expr_mentions_any_local(k, set))
        }
        ExprKind::CallDirect { args, .. }
        | ExprKind::CallAbi { args, .. }
        | ExprKind::NewObj { values: args, .. }
        | ExprKind::NewArray { elements: args, .. }
        | ExprKind::MakeClosure { captures: args, .. }
        | ExprKind::SoaPush { fields: args, .. } => {
            args.iter().any(|a| expr_mentions_any_local(a, set))
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            expr_mentions_any_local(callee, set)
                || this_arg
                    .as_deref()
                    .is_some_and(|t| expr_mentions_any_local(t, set))
                || args.iter().any(|a| expr_mentions_any_local(a, set))
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            expr_mentions_any_local(array, set)
                || captures.iter().any(|c| expr_mentions_any_local(c, set))
                || init
                    .as_deref()
                    .is_some_and(|i| expr_mentions_any_local(i, set))
        }
        ExprKind::ArrayFilterMapReduce {
            array,
            filter_caps,
            map_caps,
            reduce_caps,
            init,
            ..
        } => {
            expr_mentions_any_local(array, set)
                || filter_caps
                    .iter()
                    .chain(map_caps.iter())
                    .chain(reduce_caps.iter())
                    .any(|c| expr_mentions_any_local(c, set))
                || expr_mentions_any_local(init, set)
        }
        ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => {
            expr_mentions_any_local(array, set)
                || filter_caps.iter().any(|c| expr_mentions_any_local(c, set))
        }
    }
}

fn rewrite_agg_stmts(
    stmts: &mut Vec<Stmt>,
    shapes: &[ShapeDescriptor],
    strings: &[String],
    repls: &HashMap<LocalId, AggReplacement>,
    locals: &mut Vec<LocalDecl>,
) {
    let mut out = Vec::with_capacity(stmts.len());
    for mut stmt in std::mem::take(stmts) {
        match &mut stmt.kind {
            StmtKind::AssignLocal { local, value } => {
                rewrite_agg_expr(value, shapes, strings, repls);
                if let Some(repl) = repls.get(local) {
                    match &mut value.kind {
                        ExprKind::NewObj { values, .. }
                        | ExprKind::NewArray {
                            elements: values, ..
                        } => {
                            let vals = std::mem::take(values);
                            let slot_set: HashSet<LocalId> =
                                repl.slot_locals.values().copied().collect();
                            let needs_staging = !slot_set.is_empty()
                                && vals.iter().any(|v| expr_mentions_any_local(v, &slot_set));
                            if needs_staging {
                                let mut staged: Vec<(LocalId, LocalId)> = Vec::new();
                                for (idx, v) in vals.into_iter().enumerate() {
                                    if let Some(&dst) = repl.slot_locals.get(&idx) {
                                        let tmp = fresh_sra_local(locals, ValType::JsVal, "_sra_t");
                                        out.push(Stmt::assign_local(tmp, v));
                                        staged.push((dst, tmp));
                                    } else if !v.fx.is_pure() {
                                        out.push(Stmt::expr(v));
                                    }
                                }
                                for (dst, tmp) in staged {
                                    out.push(Stmt::assign_local(
                                        dst,
                                        Expr::local(tmp, ValType::JsVal),
                                    ));
                                }
                            } else {
                                for (idx, v) in vals.into_iter().enumerate() {
                                    if let Some(&dst) = repl.slot_locals.get(&idx) {
                                        out.push(Stmt::assign_local(dst, v));
                                    } else if !v.fx.is_pure() {
                                        out.push(Stmt::expr(v));
                                    }
                                }
                            }
                            continue;
                        }
                        ExprKind::MakeClosure { captures, .. } => {
                            for cap in std::mem::take(captures) {
                                if !cap.fx.is_pure() {
                                    out.push(Stmt::expr(cap));
                                }
                            }
                            continue;
                        }
                        _ => {}
                    }
                }
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                rewrite_agg_expr(value, shapes, strings, repls);
                if let ExprKind::Local(lid) = object.kind
                    && let PropKey::Named(k) = key
                    && let Some(repl) = repls.get(&lid)
                    && let AggKind::Object(shape) = repl.kind
                    && let Some(slot) = shape_key_index(shapes, strings, shape, *k)
                {
                    let val = value.clone();
                    if let Some(&dst) = repl.slot_locals.get(&slot) {
                        out.push(Stmt::assign_local(dst, val));
                    } else if !val.fx.is_pure() {
                        out.push(Stmt::expr(val));
                    }
                    continue;
                }
                rewrite_agg_expr(object, shapes, strings, repls);
                if let PropKey::Computed(k) = key {
                    rewrite_agg_expr(k, shapes, strings, repls);
                }
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                typed,
                ..
            } => {
                rewrite_agg_expr(index, shapes, strings, repls);
                rewrite_agg_expr(value, shapes, strings, repls);
                if typed.is_none()
                    && let ExprKind::Local(lid) = container.kind
                    && let Some(repl) = repls.get(&lid)
                    && let AggKind::Array(len) = repl.kind
                    && let Some(slot) = const_array_index(index, len)
                {
                    let val = value.clone();
                    if let Some(&dst) = repl.slot_locals.get(&slot) {
                        out.push(Stmt::assign_local(dst, val));
                    } else if !val.fx.is_pure() {
                        out.push(Stmt::expr(val));
                    }
                    continue;
                }
                rewrite_agg_expr(container, shapes, strings, repls);
            }
            StmtKind::Expr(e)
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. }
            | StmtKind::Suspend { value: e, .. } => {
                rewrite_agg_expr(e, shapes, strings, repls);
            }
            StmtKind::SoaSet { index, value, .. } => {
                rewrite_agg_expr(index, shapes, strings, repls);
                rewrite_agg_expr(value, shapes, strings, repls);
            }
            StmtKind::Block { body, .. } => {
                rewrite_agg_stmts(body, shapes, strings, repls, locals);
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                rewrite_agg_expr(cond, shapes, strings, repls);
                rewrite_agg_stmts(then_body, shapes, strings, repls, locals);
                if let Some(eb) = else_body {
                    rewrite_agg_stmts(eb, shapes, strings, repls, locals);
                }
            }
            StmtKind::Loop {
                cond, body, update, ..
            } => {
                if let Some(c) = cond {
                    rewrite_agg_expr(c, shapes, strings, repls);
                }
                rewrite_agg_stmts(body, shapes, strings, repls, locals);
                if let Some(u) = update {
                    rewrite_agg_stmts(u, shapes, strings, repls, locals);
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                rewrite_agg_expr(subject, shapes, strings, repls);
                for c in cases {
                    rewrite_agg_expr(&mut c.test, shapes, strings, repls);
                    rewrite_agg_stmts(&mut c.body, shapes, strings, repls, locals);
                }
                if let Some(d) = default_body {
                    rewrite_agg_stmts(d, shapes, strings, repls, locals);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                rewrite_agg_stmts(try_body, shapes, strings, repls, locals);
                if let Some(cb) = catch_body {
                    rewrite_agg_stmts(cb, shapes, strings, repls, locals);
                }
                if let Some(fb) = finally_body {
                    rewrite_agg_stmts(fb, shapes, strings, repls, locals);
                }
            }
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    rewrite_agg_expr(v, shapes, strings, repls);
                }
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
        }
        out.push(stmt);
    }
    *stmts = out;
}

fn rewrite_agg_expr(
    expr: &mut Expr,
    shapes: &[ShapeDescriptor],
    strings: &[String],
    repls: &HashMap<LocalId, AggReplacement>,
) {
    match &mut expr.kind {
        ExprKind::PropGet { object, key, .. } => {
            if let ExprKind::Local(lid) = object.kind
                && let PropKey::Named(k) = key
                && let Some(repl) = repls.get(&lid)
            {
                match repl.kind {
                    AggKind::Object(shape) => {
                        if let Some(slot) = shape_key_index(shapes, strings, shape, *k)
                            && let Some(&dst) = repl.slot_locals.get(&slot)
                        {
                            *expr = Expr::local(dst, ValType::JsVal);
                            return;
                        }
                    }
                    AggKind::Array(len)
                        if strings.get(k.0 as usize).map(String::as_str) == Some("length") =>
                    {
                        *expr = Expr::convert(ConvertOp::BoxI32, Expr::const_i32(len as i32));
                        return;
                    }
                    _ => {}
                }
            }
            rewrite_agg_expr(object, shapes, strings, repls);
            if let PropKey::Computed(k) = key {
                rewrite_agg_expr(k, shapes, strings, repls);
            }
        }
        ExprKind::ElemGet {
            container,
            index,
            typed,
            ..
        } => {
            rewrite_agg_expr(index, shapes, strings, repls);
            if typed.is_none()
                && let ExprKind::Local(lid) = container.kind
                && let Some(repl) = repls.get(&lid)
                && let AggKind::Array(len) = repl.kind
                && let Some(slot) = const_array_index(index, len)
                && let Some(&dst) = repl.slot_locals.get(&slot)
            {
                *expr = Expr::local(dst, ValType::JsVal);
                return;
            }
            rewrite_agg_expr(container, shapes, strings, repls);
        }
        ExprKind::LenGet { container } => {
            if let ExprKind::Local(lid) = container.kind
                && let Some(repl) = repls.get(&lid)
                && let AggKind::Array(len) = repl.kind
            {
                *expr = Expr::const_i32(len as i32);
                return;
            }
            rewrite_agg_expr(container, shapes, strings, repls);
        }
        ExprKind::Const(_)
        | ExprKind::Local(_)
        | ExprKind::This
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::SoaReset { .. }
        | ExprKind::SoaLen { .. } => {}
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. }
        | ExprKind::NumStrLen { value: arg, .. }
        | ExprKind::SoaGet { index: arg, .. } => {
            rewrite_agg_expr(arg, shapes, strings, repls);
        }
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Logical { lhs, rhs, .. }
        | ExprKind::ArrayPush1 {
            array: lhs,
            value: rhs,
            ..
        }
        | ExprKind::StrCharCodeAt {
            string: lhs,
            index: rhs,
            ..
        }
        | ExprKind::RawMemLoad {
            ptr: lhs,
            offset: rhs,
            ..
        }
        | ExprKind::NumStrCharCodeAt {
            value: lhs,
            index: rhs,
            ..
        } => {
            rewrite_agg_expr(lhs, shapes, strings, repls);
            rewrite_agg_expr(rhs, shapes, strings, repls);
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
            rewrite_agg_expr(cond, shapes, strings, repls);
            rewrite_agg_expr(then_expr, shapes, strings, repls);
            rewrite_agg_expr(else_expr, shapes, strings, repls);
        }
        ExprKind::CallDirect { args, .. }
        | ExprKind::CallAbi { args, .. }
        | ExprKind::NewObj { values: args, .. }
        | ExprKind::NewArray { elements: args, .. }
        | ExprKind::MakeClosure { captures: args, .. }
        | ExprKind::SoaPush { fields: args, .. } => {
            for a in args {
                rewrite_agg_expr(a, shapes, strings, repls);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            rewrite_agg_expr(callee, shapes, strings, repls);
            if let Some(t) = this_arg {
                rewrite_agg_expr(t, shapes, strings, repls);
            }
            for a in args {
                rewrite_agg_expr(a, shapes, strings, repls);
            }
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            rewrite_agg_expr(array, shapes, strings, repls);
            for c in captures {
                rewrite_agg_expr(c, shapes, strings, repls);
            }
            if let Some(i) = init {
                rewrite_agg_expr(i, shapes, strings, repls);
            }
        }
        ExprKind::ArrayFilterMapReduce {
            array,
            filter_caps,
            map_caps,
            reduce_caps,
            init,
            ..
        } => {
            rewrite_agg_expr(array, shapes, strings, repls);
            for c in filter_caps
                .iter_mut()
                .chain(map_caps.iter_mut())
                .chain(reduce_caps.iter_mut())
            {
                rewrite_agg_expr(c, shapes, strings, repls);
            }
            rewrite_agg_expr(init, shapes, strings, repls);
        }
        ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => {
            rewrite_agg_expr(array, shapes, strings, repls);
            for c in filter_caps {
                rewrite_agg_expr(c, shapes, strings, repls);
            }
        }
    }
}

fn scalar_replace_aggregates(
    func: &mut AotFunction,
    shapes: &[ShapeDescriptor],
    strings: &[String],
) {
    if func.coroutine.is_coroutine() {
        return;
    }
    for _round in 0..MAX_SRA_ROUNDS {
        let mut locals = std::mem::take(&mut func.locals);
        let FunctionLowering::Compiled { body, .. } = &mut func.lowering else {
            func.locals = locals;
            return;
        };
        propagate_single_def_local_copies(body, &locals);
        let mut info: HashMap<LocalId, AggInfo> = HashMap::new();
        discover_agg_defs(body, shapes, strings, &mut info);
        if info.values().all(|v| v.escaped || v.kind.is_none()) {
            func.locals = locals;
            return;
        }
        let mut must_init = HashSet::new();
        analyze_agg_uses_stmts(body, shapes, strings, &mut info, &mut must_init);

        let mut repls: HashMap<LocalId, AggReplacement> = HashMap::new();
        let mut cand_ids: Vec<LocalId> = info.keys().copied().collect();
        cand_ids.sort_unstable();
        for lid in cand_ids {
            let Some(decl) = locals.get(lid.0 as usize) else {
                continue;
            };
            if decl.is_param {
                continue;
            }
            let entry = &info[&lid];
            if entry.escaped || entry.defs == 0 {
                continue;
            }
            let Some(kind) = entry.kind.clone() else {
                continue;
            };
            match kind {
                AggKind::DeadClosure => {
                    if entry.uses > 0 {
                        continue;
                    }
                }
                AggKind::Object(_) | AggKind::Array(_) => {
                    if entry.uses == 0 {
                        continue;
                    }
                }
            }
            let mut slot_locals = HashMap::new();
            let mut sorted_slots: Vec<usize> = entry.read_slots.iter().copied().collect();
            sorted_slots.sort_unstable();
            for slot in sorted_slots {
                let scalar = fresh_sra_local(&mut locals, ValType::JsVal, "_sra");
                slot_locals.insert(slot, scalar);
            }
            repls.insert(lid, AggReplacement { kind, slot_locals });
        }

        if repls.is_empty() {
            func.locals = locals;
            return;
        }
        rewrite_agg_stmts(body, shapes, strings, &repls, &mut locals);
        func.locals = locals;
    }
}

// ============================================================================
// Part 2: Non-escaping numeric-string scalar replacement
// ============================================================================

fn is_empty_string_expr(e: &Expr, strings: &[String]) -> bool {
    matches!(
        e.kind,
        ExprKind::Const(ConstLit::String(sid))
            if strings.get(sid.0 as usize).map(String::as_str) == Some("")
    )
}

fn extract_num_from_boxed(e: &Expr) -> Option<Expr> {
    if e.ty.is_numeric() {
        return Some(e.clone());
    }
    if let ExprKind::Convert {
        op: ConvertOp::BoxF64 | ConvertOp::BoxI32 | ConvertOp::BoxU32,
        arg,
    } = &e.kind
    {
        return Some((**arg).clone());
    }
    None
}

fn match_num_plus_empty(rhs: &Expr, strings: &[String]) -> Option<Expr> {
    let ExprKind::Binary {
        op: BinOp::JsAdd,
        lhs,
        rhs,
        ..
    } = &rhs.kind
    else {
        return None;
    };
    if is_empty_string_expr(rhs, strings) {
        return extract_num_from_boxed(lhs);
    }
    if is_empty_string_expr(lhs, strings) {
        return extract_num_from_boxed(rhs);
    }
    None
}

#[derive(Default)]
struct Usage {
    valid_defs: usize,
    invalid_defs: usize,
    valid_uses: usize,
    invalid_uses: usize,
}

fn analyze_stmts(stmts: &[Stmt], strings: &[String], usage: &mut HashMap<LocalId, Usage>) {
    for stmt in stmts {
        match &stmt.kind {
            StmtKind::AssignLocal { local, value } => {
                if let Some(num_expr) = match_num_plus_empty(value, strings) {
                    usage.entry(*local).or_default().valid_defs += 1;
                    analyze_expr(&num_expr, strings, usage);
                } else {
                    usage.entry(*local).or_default().invalid_defs += 1;
                    analyze_expr(value, strings, usage);
                }
            }
            StmtKind::Expr(e) | StmtKind::Throw { value: e, .. } => {
                analyze_expr(e, strings, usage);
            }
            StmtKind::Return { value } => {
                if let Some(e) = value {
                    analyze_expr(e, strings, usage);
                }
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
            StmtKind::Block { body, .. } => analyze_stmts(body, strings, usage),
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                analyze_expr(cond, strings, usage);
                analyze_stmts(then_body, strings, usage);
                if let Some(eb) = else_body {
                    analyze_stmts(eb, strings, usage);
                }
            }
            StmtKind::Loop {
                cond, body, update, ..
            } => {
                if let Some(c) = cond {
                    analyze_expr(c, strings, usage);
                }
                analyze_stmts(body, strings, usage);
                if let Some(u) = update {
                    analyze_stmts(u, strings, usage);
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                analyze_expr(subject, strings, usage);
                for c in cases {
                    analyze_expr(&c.test, strings, usage);
                    analyze_stmts(&c.body, strings, usage);
                }
                if let Some(def) = default_body {
                    analyze_stmts(def, strings, usage);
                }
            }
            StmtKind::Try {
                try_body,
                catch_local,
                catch_body,
                finally_body,
            } => {
                if let Some(p) = catch_local {
                    usage.entry(*p).or_default().invalid_defs += 1;
                }
                analyze_stmts(try_body, strings, usage);
                if let Some(cb) = catch_body {
                    analyze_stmts(cb, strings, usage);
                }
                if let Some(fb) = finally_body {
                    analyze_stmts(fb, strings, usage);
                }
            }
            StmtKind::AssignUpvalue { value, .. } | StmtKind::AssignGlobal { value, .. } => {
                analyze_expr(value, strings, usage);
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                analyze_expr(object, strings, usage);
                if let PropKey::Computed(k) = key {
                    analyze_expr(k, strings, usage);
                }
                analyze_expr(value, strings, usage);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                analyze_expr(container, strings, usage);
                analyze_expr(index, strings, usage);
                analyze_expr(value, strings, usage);
            }
            StmtKind::SoaSet { index, value, .. } => {
                analyze_expr(index, strings, usage);
                analyze_expr(value, strings, usage);
            }
            StmtKind::Suspend { value, .. } => {
                analyze_expr(value, strings, usage);
            }
        }
    }
}

fn analyze_expr(expr: &Expr, strings: &[String], usage: &mut HashMap<LocalId, Usage>) {
    match &expr.kind {
        ExprKind::PropGet {
            object,
            key: PropKey::Named(sid),
            ..
        } if strings.get(sid.0 as usize).map(String::as_str) == Some("length") => {
            if let ExprKind::Local(lid) = object.kind {
                usage.entry(lid).or_default().valid_uses += 1;
                return;
            }
            analyze_expr(object, strings, usage);
        }
        ExprKind::StrCharCodeAt { string, index, .. } => {
            if let ExprKind::Local(lid) = string.kind {
                usage.entry(lid).or_default().valid_uses += 1;
                analyze_expr(index, strings, usage);
                return;
            }
            analyze_expr(string, strings, usage);
            analyze_expr(index, strings, usage);
        }
        ExprKind::Local(lid) => {
            usage.entry(*lid).or_default().invalid_uses += 1;
        }
        ExprKind::Const(_)
        | ExprKind::This
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. } => {}
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::LenGet { container: arg }
        | ExprKind::NewTypedArray { arg, .. }
        | ExprKind::NumStrLen { value: arg, .. }
        | ExprKind::SoaGet { index: arg, .. } => analyze_expr(arg, strings, usage),
        ExprKind::SoaReset { .. } | ExprKind::SoaLen { .. } => {}
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::ElemGet {
            container: lhs,
            index: rhs,
            ..
        }
        | ExprKind::ArrayPush1 {
            array: lhs,
            value: rhs,
            ..
        }
        | ExprKind::RawMemLoad {
            ptr: lhs,
            offset: rhs,
            ..
        }
        | ExprKind::NumStrCharCodeAt {
            value: lhs,
            index: rhs,
            ..
        }
        | ExprKind::Logical { lhs, rhs, .. } => {
            analyze_expr(lhs, strings, usage);
            analyze_expr(rhs, strings, usage);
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
            analyze_expr(cond, strings, usage);
            analyze_expr(then_expr, strings, usage);
            analyze_expr(else_expr, strings, usage);
        }
        ExprKind::PropGet { object, key, .. } => {
            analyze_expr(object, strings, usage);
            if let PropKey::Computed(k) = key {
                analyze_expr(k, strings, usage);
            }
        }
        ExprKind::CallDirect { args, .. }
        | ExprKind::CallAbi { args, .. }
        | ExprKind::NewObj { values: args, .. }
        | ExprKind::NewArray { elements: args, .. }
        | ExprKind::MakeClosure { captures: args, .. }
        | ExprKind::SoaPush { fields: args, .. } => {
            for a in args {
                analyze_expr(a, strings, usage);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            analyze_expr(callee, strings, usage);
            if let Some(t) = this_arg {
                analyze_expr(t, strings, usage);
            }
            for a in args {
                analyze_expr(a, strings, usage);
            }
        }

        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            analyze_expr(array, strings, usage);
            for c in captures {
                analyze_expr(c, strings, usage);
            }
            if let Some(i) = init {
                analyze_expr(i, strings, usage);
            }
        }
        ExprKind::ArrayFilterMapReduce {
            array,
            filter_caps,
            map_caps,
            reduce_caps,
            init,
            ..
        } => {
            analyze_expr(array, strings, usage);
            for c in filter_caps
                .iter()
                .chain(map_caps.iter())
                .chain(reduce_caps.iter())
            {
                analyze_expr(c, strings, usage);
            }
            analyze_expr(init, strings, usage);
        }
        ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => {
            analyze_expr(array, strings, usage);
            for c in filter_caps {
                analyze_expr(c, strings, usage);
            }
        }
    }
}

fn rewrite_stmts(stmts: &mut [Stmt], strings: &[String], targets: &HashSet<LocalId>) {
    for stmt in stmts {
        match &mut stmt.kind {
            StmtKind::AssignLocal { local, value } => {
                if targets.contains(local)
                    && let Some(mut num_expr) = match_num_plus_empty(value, strings)
                {
                    rewrite_expr(&mut num_expr, strings, targets);
                    if num_expr.ty != ValType::F64 {
                        let op = match num_expr.ty {
                            ValType::I32 => ConvertOp::I32ToF64,
                            ValType::U32 => ConvertOp::U32ToF64,
                            _ => ConvertOp::UnboxF64,
                        };
                        num_expr = Expr {
                            ty: ValType::F64,
                            fx: num_expr.fx,
                            kind: ExprKind::Convert {
                                op,
                                arg: Box::new(num_expr),
                            },
                        };
                    }
                    *value = num_expr;
                    continue;
                }
                rewrite_expr(value, strings, targets);
            }
            StmtKind::Expr(e) | StmtKind::Throw { value: e, .. } => {
                rewrite_expr(e, strings, targets);
            }
            StmtKind::Return { value } => {
                if let Some(e) = value {
                    rewrite_expr(e, strings, targets);
                }
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
            StmtKind::Block { body, .. } => rewrite_stmts(body, strings, targets),
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                rewrite_expr(cond, strings, targets);
                rewrite_stmts(then_body, strings, targets);
                if let Some(eb) = else_body {
                    rewrite_stmts(eb, strings, targets);
                }
            }
            StmtKind::Loop {
                cond, body, update, ..
            } => {
                if let Some(c) = cond {
                    rewrite_expr(c, strings, targets);
                }
                rewrite_stmts(body, strings, targets);
                if let Some(u) = update {
                    rewrite_stmts(u, strings, targets);
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                rewrite_expr(subject, strings, targets);
                for c in cases {
                    rewrite_expr(&mut c.test, strings, targets);
                    rewrite_stmts(&mut c.body, strings, targets);
                }
                if let Some(def) = default_body {
                    rewrite_stmts(def, strings, targets);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                rewrite_stmts(try_body, strings, targets);
                if let Some(cb) = catch_body {
                    rewrite_stmts(cb, strings, targets);
                }
                if let Some(fb) = finally_body {
                    rewrite_stmts(fb, strings, targets);
                }
            }
            StmtKind::AssignUpvalue { value, .. } | StmtKind::AssignGlobal { value, .. } => {
                rewrite_expr(value, strings, targets);
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                rewrite_expr(object, strings, targets);
                if let PropKey::Computed(k) = key {
                    rewrite_expr(k, strings, targets);
                }
                rewrite_expr(value, strings, targets);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                rewrite_expr(container, strings, targets);
                rewrite_expr(index, strings, targets);
                rewrite_expr(value, strings, targets);
            }
            StmtKind::SoaSet { index, value, .. } => {
                rewrite_expr(index, strings, targets);
                rewrite_expr(value, strings, targets);
            }
            StmtKind::Suspend { value, .. } => {
                rewrite_expr(value, strings, targets);
            }
        }
    }
}

fn rewrite_expr(expr: &mut Expr, strings: &[String], targets: &HashSet<LocalId>) {
    if let ExprKind::PropGet {
        object,
        key: PropKey::Named(sid),
        ..
    } = &expr.kind
        && strings.get(sid.0 as usize).map(String::as_str) == Some("length")
        && let ExprKind::Local(lid) = object.kind
        && targets.contains(&lid)
    {
        expr.ty = ValType::F64;
        expr.fx = Effects::CALL | Effects::WRITE_MEM;
        expr.kind = ExprKind::NumStrLen {
            value: Box::new(Expr::local(lid, ValType::F64)),
            safepoint: None,
        };
        return;
    }

    if let ExprKind::StrCharCodeAt { string, index, .. } = &mut expr.kind
        && let ExprKind::Local(lid) = string.kind
        && targets.contains(&lid)
    {
        rewrite_expr(index, strings, targets);
        let idx = index.clone();
        expr.ty = ValType::F64;
        expr.fx = Effects::CALL | Effects::WRITE_MEM;
        expr.kind = ExprKind::NumStrCharCodeAt {
            value: Box::new(Expr::local(lid, ValType::F64)),
            index: idx,
            safepoint: None,
        };
        return;
    }

    match &mut expr.kind {
        ExprKind::Const(_)
        | ExprKind::Local(_)
        | ExprKind::This
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. } => {}
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::LenGet { container: arg }
        | ExprKind::NewTypedArray { arg, .. }
        | ExprKind::NumStrLen { value: arg, .. }
        | ExprKind::SoaGet { index: arg, .. } => rewrite_expr(arg, strings, targets),
        ExprKind::SoaReset { .. } | ExprKind::SoaLen { .. } => {}
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::ElemGet {
            container: lhs,
            index: rhs,
            ..
        }
        | ExprKind::StrCharCodeAt {
            string: lhs,
            index: rhs,
            ..
        }
        | ExprKind::ArrayPush1 {
            array: lhs,
            value: rhs,
            ..
        }
        | ExprKind::RawMemLoad {
            ptr: lhs,
            offset: rhs,
            ..
        }
        | ExprKind::NumStrCharCodeAt {
            value: lhs,
            index: rhs,
            ..
        }
        | ExprKind::Logical { lhs, rhs, .. } => {
            rewrite_expr(lhs, strings, targets);
            rewrite_expr(rhs, strings, targets);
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
            rewrite_expr(cond, strings, targets);
            rewrite_expr(then_expr, strings, targets);
            rewrite_expr(else_expr, strings, targets);
        }
        ExprKind::PropGet { object, key, .. } => {
            rewrite_expr(object, strings, targets);
            if let PropKey::Computed(k) = key {
                rewrite_expr(k, strings, targets);
            }
        }
        ExprKind::CallDirect { args, .. }
        | ExprKind::CallAbi { args, .. }
        | ExprKind::NewObj { values: args, .. }
        | ExprKind::NewArray { elements: args, .. }
        | ExprKind::MakeClosure { captures: args, .. }
        | ExprKind::SoaPush { fields: args, .. } => {
            for a in args {
                rewrite_expr(a, strings, targets);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            rewrite_expr(callee, strings, targets);
            if let Some(t) = this_arg {
                rewrite_expr(t, strings, targets);
            }
            for a in args {
                rewrite_expr(a, strings, targets);
            }
        }

        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            rewrite_expr(array, strings, targets);
            for c in captures {
                rewrite_expr(c, strings, targets);
            }
            if let Some(i) = init {
                rewrite_expr(i, strings, targets);
            }
        }
        ExprKind::ArrayFilterMapReduce {
            array,
            filter_caps,
            map_caps,
            reduce_caps,
            init,
            ..
        } => {
            rewrite_expr(array, strings, targets);
            for c in filter_caps
                .iter_mut()
                .chain(map_caps.iter_mut())
                .chain(reduce_caps.iter_mut())
            {
                rewrite_expr(c, strings, targets);
            }
            rewrite_expr(init, strings, targets);
        }
        ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => {
            rewrite_expr(array, strings, targets);
            for c in filter_caps {
                rewrite_expr(c, strings, targets);
            }
        }
    }
}

fn scalar_replace_num_strings(func: &mut AotFunction, strings: &[String]) {
    let FunctionLowering::Compiled { body, .. } = &mut func.lowering else {
        return;
    };
    let mut usage: HashMap<LocalId, Usage> = HashMap::new();
    analyze_stmts(body, strings, &mut usage);
    let mut targets: HashSet<LocalId> = HashSet::new();
    for (lid, u) in usage {
        let Some(decl) = func.locals.get(lid.0 as usize) else {
            continue;
        };
        if !decl.is_param
            && u.valid_defs > 0
            && u.invalid_defs == 0
            && u.valid_uses > 0
            && u.invalid_uses == 0
        {
            targets.insert(lid);
        }
    }
    if targets.is_empty() {
        return;
    }
    for &lid in &targets {
        if let Some(decl) = func.locals.get_mut(lid.0 as usize) {
            decl.ty = ValType::F64;
        }
    }
    rewrite_stmts(body, strings, &targets);
}

/// Propagates single-definition `dst = src` local copies where both `dst` and `src`
/// are defined at most once and have the same `ValType`. This lets subsequent SRA
/// rounds see through `_sra_k = inner` copies created when an outer aggregate is
/// scalar-replaced.
fn propagate_single_def_local_copies(body: &mut Vec<Stmt>, locals: &[LocalDecl]) {
    let mut def_counts: HashMap<LocalId, usize> = HashMap::new();
    let mut copy_defs: HashMap<LocalId, LocalId> = HashMap::new();
    count_local_defs_stmts(body, &mut def_counts, &mut copy_defs);

    let mut subst: HashMap<LocalId, LocalId> = HashMap::new();
    for (&dst, &src) in &copy_defs {
        if dst == src {
            continue;
        }
        if def_counts.get(&dst).copied().unwrap_or(0) != 1 {
            continue;
        }
        if def_counts.get(&src).copied().unwrap_or(0) > 1 {
            continue;
        }
        let Some(dst_decl) = locals.get(dst.0 as usize) else {
            continue;
        };
        let Some(src_decl) = locals.get(src.0 as usize) else {
            continue;
        };
        if dst_decl.is_param || dst_decl.ty != src_decl.ty {
            continue;
        }
        subst.insert(dst, src);
    }
    if subst.is_empty() {
        return;
    }
    // Resolve transitive chains (bounded).
    let keys: Vec<LocalId> = subst.keys().copied().collect();
    for k in keys {
        let mut cur = subst[&k];
        for _ in 0..8 {
            if let Some(&next) = subst.get(&cur) {
                if next == k {
                    break;
                }
                cur = next;
            } else {
                break;
            }
        }
        subst.insert(k, cur);
    }
    apply_copy_subst_stmts(body, &subst);
}

fn count_local_defs_stmts(
    stmts: &[Stmt],
    def_counts: &mut HashMap<LocalId, usize>,
    copy_defs: &mut HashMap<LocalId, LocalId>,
) {
    for stmt in stmts {
        match &stmt.kind {
            StmtKind::AssignLocal { local, value } => {
                *def_counts.entry(*local).or_insert(0) += 1;
                if let ExprKind::Local(src) = value.kind {
                    copy_defs.insert(*local, src);
                }
            }
            StmtKind::Block { body, .. } => count_local_defs_stmts(body, def_counts, copy_defs),
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                count_local_defs_stmts(then_body, def_counts, copy_defs);
                if let Some(eb) = else_body {
                    count_local_defs_stmts(eb, def_counts, copy_defs);
                }
            }
            StmtKind::Loop { update, body, .. } => {
                if let Some(u) = update {
                    count_local_defs_stmts(u, def_counts, copy_defs);
                }
                count_local_defs_stmts(body, def_counts, copy_defs);
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    count_local_defs_stmts(&c.body, def_counts, copy_defs);
                }
                if let Some(d) = default_body {
                    count_local_defs_stmts(d, def_counts, copy_defs);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                count_local_defs_stmts(try_body, def_counts, copy_defs);
                if let Some(cb) = catch_body {
                    count_local_defs_stmts(cb, def_counts, copy_defs);
                }
                if let Some(fb) = finally_body {
                    count_local_defs_stmts(fb, def_counts, copy_defs);
                }
            }
            _ => {}
        }
    }
}

fn apply_copy_subst_stmts(stmts: &mut Vec<Stmt>, subst: &HashMap<LocalId, LocalId>) {
    stmts.retain(|stmt| {
        !matches!(
            &stmt.kind,
            StmtKind::AssignLocal { local, value: Expr { kind: ExprKind::Local(_), .. } }
                if subst.contains_key(local)
        )
    });
    for stmt in stmts.iter_mut() {
        match &mut stmt.kind {
            StmtKind::Expr(e)
            | StmtKind::AssignLocal { value: e, .. }
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. }
            | StmtKind::Suspend { value: e, .. } => apply_copy_subst_expr(e, subst),
            StmtKind::Return { value: Some(e) } => apply_copy_subst_expr(e, subst),
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                apply_copy_subst_expr(object, subst);
                if let PropKey::Computed(k) = key {
                    apply_copy_subst_expr(k, subst);
                }
                apply_copy_subst_expr(value, subst);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                apply_copy_subst_expr(container, subst);
                apply_copy_subst_expr(index, subst);
                apply_copy_subst_expr(value, subst);
            }
            StmtKind::SoaSet { index, value, .. } => {
                apply_copy_subst_expr(index, subst);
                apply_copy_subst_expr(value, subst);
            }
            StmtKind::Block { body, .. } => apply_copy_subst_stmts(body, subst),
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                apply_copy_subst_expr(cond, subst);
                apply_copy_subst_stmts(then_body, subst);
                if let Some(eb) = else_body {
                    apply_copy_subst_stmts(eb, subst);
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond {
                    apply_copy_subst_expr(c, subst);
                }
                if let Some(u) = update {
                    apply_copy_subst_stmts(u, subst);
                }
                apply_copy_subst_stmts(body, subst);
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                apply_copy_subst_expr(subject, subst);
                for c in cases {
                    apply_copy_subst_expr(&mut c.test, subst);
                    apply_copy_subst_stmts(&mut c.body, subst);
                }
                if let Some(d) = default_body {
                    apply_copy_subst_stmts(d, subst);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                apply_copy_subst_stmts(try_body, subst);
                if let Some(cb) = catch_body {
                    apply_copy_subst_stmts(cb, subst);
                }
                if let Some(fb) = finally_body {
                    apply_copy_subst_stmts(fb, subst);
                }
            }
            _ => {}
        }
    }
}

fn apply_copy_subst_expr(expr: &mut Expr, subst: &HashMap<LocalId, LocalId>) {
    match &mut expr.kind {
        ExprKind::Local(lid) => {
            if let Some(&src) = subst.get(lid) {
                *lid = src;
            }
        }
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Logical { lhs, rhs, .. } => {
            apply_copy_subst_expr(lhs, subst);
            apply_copy_subst_expr(rhs, subst);
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. } => apply_copy_subst_expr(arg, subst),
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            apply_copy_subst_expr(cond, subst);
            apply_copy_subst_expr(then_expr, subst);
            apply_copy_subst_expr(else_expr, subst);
        }
        ExprKind::NewObj { values, .. } => {
            for v in values {
                apply_copy_subst_expr(v, subst);
            }
        }
        ExprKind::NewArray { elements, .. } => {
            for e in elements {
                apply_copy_subst_expr(e, subst);
            }
        }
        ExprKind::PropGet { object, key, .. } => {
            apply_copy_subst_expr(object, subst);
            if let PropKey::Computed(k) = key {
                apply_copy_subst_expr(k, subst);
            }
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            apply_copy_subst_expr(container, subst);
            apply_copy_subst_expr(index, subst);
        }
        ExprKind::LenGet { container } => apply_copy_subst_expr(container, subst),
        ExprKind::CallDirect { args, .. } | ExprKind::CallAbi { args, .. } => {
            for a in args {
                apply_copy_subst_expr(a, subst);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            apply_copy_subst_expr(callee, subst);
            if let Some(t) = this_arg {
                apply_copy_subst_expr(t, subst);
            }
            for a in args {
                apply_copy_subst_expr(a, subst);
            }
        }
        ExprKind::MakeClosure { captures, .. } => {
            for c in captures {
                apply_copy_subst_expr(c, subst);
            }
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            apply_copy_subst_expr(array, subst);
            for c in captures {
                apply_copy_subst_expr(c, subst);
            }
            if let Some(i) = init {
                apply_copy_subst_expr(i, subst);
            }
        }
        ExprKind::ArrayPush1 { array, value, .. } => {
            apply_copy_subst_expr(array, subst);
            apply_copy_subst_expr(value, subst);
        }
        ExprKind::SoaGet { index, .. } => apply_copy_subst_expr(index, subst),
        ExprKind::RawMemLoad { ptr, offset, .. } => {
            apply_copy_subst_expr(ptr, subst);
            apply_copy_subst_expr(offset, subst);
        }
        ExprKind::RawMemStore {
            ptr, offset, value, ..
        } => {
            apply_copy_subst_expr(ptr, subst);
            apply_copy_subst_expr(offset, subst);
            apply_copy_subst_expr(value, subst);
        }
        _ => {}
    }
}
