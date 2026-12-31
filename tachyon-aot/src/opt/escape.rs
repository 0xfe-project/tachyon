//! Escape analysis and scalar replacement pass (target-independent IR pass).
//!
//! 1. **Non-escaping numeric-string scalar replacement**:
//!    When a non-param local `t` is only assigned `<num> + ""` (or `"" + <num>`)
//!    and every read of `t` is exclusively `t.length` or `t.charCodeAt(idx)`, `t`
//!    never escapes. We replace `t` with a stack `F64` local holding `<num>` and
//!    rewrite its uses to `NumStrLen` / `NumStrCharCodeAt`, eliminating heap
//!    string allocations on the hot path while keeping full JS fallback.

use std::collections::{HashMap, HashSet};

use crate::ir::{
    BinOp, ConstLit, ConvertOp, Effects, Expr, ExprKind, LocalId, PropKey, Stmt, StmtKind, ValType,
};
use crate::module::{AotFunction, AotModule, FunctionLowering};

pub fn run(module: &mut AotModule) {
    let strings = module.strings.clone();
    for func in &mut module.functions {
        scalar_replace_num_strings(func, &strings);
    }
}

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
