//! Flow-sensitive local shape tracking and `ShapeSlotHint` attachment.
//!
//! Computes compile-time `ShapeSlotHint { shape, slot }` for `PropGet` and `PropSet`
//! on named keys, so all backends (C11, NJVM, etc.) can emit shape-guarded direct
//! slot loads/stores without duplicating shape-tracking logic.

use std::collections::HashMap;

use crate::ir::{
    Expr, ExprKind, LocalId, PropKey, ShapeDescId, ShapeSlotHint, Stmt, StmtKind, StringId,
};
use crate::module::{AotModule, FunctionLowering, ShapeDescriptor};

pub fn run(module: &mut AotModule) {
    let shapes = module.shapes.clone();

    let mut fn_return_shapes: HashMap<crate::ir::FuncId, ShapeDescId> = HashMap::new();
    for func in &module.functions {
        let FunctionLowering::Compiled { body, .. } = &func.lowering else {
            continue;
        };
        if let Some(s) = infer_function_return_shape(body) {
            fn_return_shapes.insert(func.id, s);
        }
    }

    let mut param_shapes: HashMap<(crate::ir::FuncId, usize), Option<ShapeDescId>> = HashMap::new();
    for func in &module.functions {
        let FunctionLowering::Compiled { body, .. } = &func.lowering else {
            continue;
        };
        let mut local_shapes = HashMap::new();
        collect_call_arg_shapes(
            body,
            &fn_return_shapes,
            &mut local_shapes,
            &mut param_shapes,
        );
    }

    for func in &mut module.functions {
        let fid = func.id;
        let params = func.params.clone();
        let FunctionLowering::Compiled { body, .. } = &mut func.lowering else {
            continue;
        };
        let mut known_shapes = HashMap::new();
        for (idx, pid) in params.iter().enumerate() {
            if let Some(Some(s)) = param_shapes.get(&(fid, idx)) {
                known_shapes.insert(*pid, *s);
            }
        }
        annotate_stmts(body, &shapes, &fn_return_shapes, &mut known_shapes);
    }
}

fn infer_function_return_shape(stmts: &[Stmt]) -> Option<ShapeDescId> {
    let mut found: Option<ShapeDescId> = None;
    let mut ok = true;
    fn walk(stmts: &[Stmt], found: &mut Option<ShapeDescId>, ok: &mut bool) {
        if !*ok {
            return;
        }
        for s in stmts {
            match &s.kind {
                StmtKind::Return { value: Some(e) } => {
                    if let ExprKind::NewObj { shape, .. } = &e.kind {
                        match *found {
                            None => *found = Some(*shape),
                            Some(prev) if prev == *shape => {}
                            Some(_) => *ok = false,
                        }
                    } else {
                        *ok = false;
                    }
                }
                StmtKind::Return { value: None } => *ok = false,
                StmtKind::Block { body, .. } => walk(body, found, ok),
                StmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    walk(then_body, found, ok);
                    if let Some(eb) = else_body {
                        walk(eb, found, ok);
                    }
                }
                StmtKind::Loop { body, .. } => walk(body, found, ok),
                StmtKind::Switch {
                    cases,
                    default_body,
                    ..
                } => {
                    for c in cases {
                        walk(&c.body, found, ok);
                    }
                    if let Some(d) = default_body {
                        walk(d, found, ok);
                    }
                }
                StmtKind::Try {
                    try_body,
                    catch_body,
                    finally_body,
                    ..
                } => {
                    walk(try_body, found, ok);
                    if let Some(cb) = catch_body {
                        walk(cb, found, ok);
                    }
                    if let Some(fb) = finally_body {
                        walk(fb, found, ok);
                    }
                }
                _ => {}
            }
        }
    }
    walk(stmts, &mut found, &mut ok);
    if ok { found } else { None }
}

fn expr_shape(
    e: &Expr,
    fn_ret: &HashMap<crate::ir::FuncId, ShapeDescId>,
    local_shapes: &HashMap<LocalId, ShapeDescId>,
) -> Option<ShapeDescId> {
    match &e.kind {
        ExprKind::NewObj { shape, .. } => Some(*shape),
        ExprKind::Local(lid) => local_shapes.get(lid).copied(),
        ExprKind::CallDirect { func, .. } => fn_ret.get(func).copied(),
        _ => None,
    }
}

fn collect_call_arg_shapes(
    stmts: &[Stmt],
    fn_ret: &HashMap<crate::ir::FuncId, ShapeDescId>,
    local_shapes: &mut HashMap<LocalId, ShapeDescId>,
    param_shapes: &mut HashMap<(crate::ir::FuncId, usize), Option<ShapeDescId>>,
) {
    fn walk_expr(
        e: &Expr,
        fn_ret: &HashMap<crate::ir::FuncId, ShapeDescId>,
        local_shapes: &HashMap<LocalId, ShapeDescId>,
        param_shapes: &mut HashMap<(crate::ir::FuncId, usize), Option<ShapeDescId>>,
    ) {
        match &e.kind {
            ExprKind::CallDirect { func, args, .. } => {
                for (i, a) in args.iter().enumerate() {
                    walk_expr(a, fn_ret, local_shapes, param_shapes);
                    let sh = expr_shape(a, fn_ret, local_shapes);
                    param_shapes
                        .entry((*func, i))
                        .and_modify(|cur| {
                            if *cur != sh {
                                *cur = None;
                            }
                        })
                        .or_insert(sh);
                }
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                walk_expr(lhs, fn_ret, local_shapes, param_shapes);
                walk_expr(rhs, fn_ret, local_shapes, param_shapes);
            }
            ExprKind::Unary { arg, .. }
            | ExprKind::Convert { arg, .. }
            | ExprKind::NewTypedArray { arg, .. }
            | ExprKind::LenGet { container: arg } => {
                walk_expr(arg, fn_ret, local_shapes, param_shapes);
            }
            ExprKind::Select {
                cond,
                then_expr,
                else_expr,
            } => {
                walk_expr(cond, fn_ret, local_shapes, param_shapes);
                walk_expr(then_expr, fn_ret, local_shapes, param_shapes);
                walk_expr(else_expr, fn_ret, local_shapes, param_shapes);
            }
            ExprKind::Logical { lhs, rhs, .. } => {
                walk_expr(lhs, fn_ret, local_shapes, param_shapes);
                walk_expr(rhs, fn_ret, local_shapes, param_shapes);
            }
            ExprKind::NewObj { values, .. } => {
                for v in values {
                    walk_expr(v, fn_ret, local_shapes, param_shapes);
                }
            }
            ExprKind::NewArray { elements, .. } => {
                for el in elements {
                    walk_expr(el, fn_ret, local_shapes, param_shapes);
                }
            }
            ExprKind::PropGet { object, key, .. } => {
                walk_expr(object, fn_ret, local_shapes, param_shapes);
                if let PropKey::Computed(k) = key {
                    walk_expr(k, fn_ret, local_shapes, param_shapes);
                }
            }
            ExprKind::ElemGet {
                container, index, ..
            } => {
                walk_expr(container, fn_ret, local_shapes, param_shapes);
                walk_expr(index, fn_ret, local_shapes, param_shapes);
            }
            ExprKind::CallDynamic {
                callee,
                this_arg,
                args,
                ..
            } => {
                walk_expr(callee, fn_ret, local_shapes, param_shapes);
                if let Some(t) = this_arg {
                    walk_expr(t, fn_ret, local_shapes, param_shapes);
                }
                for a in args {
                    walk_expr(a, fn_ret, local_shapes, param_shapes);
                }
            }
            ExprKind::CallAbi { args, .. } | ExprKind::MakeClosure { captures: args, .. } => {
                for a in args {
                    walk_expr(a, fn_ret, local_shapes, param_shapes);
                }
            }
            ExprKind::ArrayHoCall {
                array,
                captures,
                init,
                ..
            } => {
                walk_expr(array, fn_ret, local_shapes, param_shapes);
                for c in captures {
                    walk_expr(c, fn_ret, local_shapes, param_shapes);
                }
                if let Some(i) = init {
                    walk_expr(i, fn_ret, local_shapes, param_shapes);
                }
            }
            ExprKind::ArrayPush1 { array, value, .. } => {
                walk_expr(array, fn_ret, local_shapes, param_shapes);
                walk_expr(value, fn_ret, local_shapes, param_shapes);
            }
            ExprKind::StrCharCodeAt { string, index, .. } => {
                walk_expr(string, fn_ret, local_shapes, param_shapes);
                walk_expr(index, fn_ret, local_shapes, param_shapes);
            }
            _ => {}
        }
    }

    for s in stmts {
        match &s.kind {
            StmtKind::AssignLocal { local, value } => {
                walk_expr(value, fn_ret, local_shapes, param_shapes);
                if let Some(sh) = expr_shape(value, fn_ret, local_shapes) {
                    local_shapes.insert(*local, sh);
                } else {
                    local_shapes.remove(local);
                }
            }
            StmtKind::Expr(e)
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. } => {
                walk_expr(e, fn_ret, local_shapes, param_shapes);
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                walk_expr(object, fn_ret, local_shapes, param_shapes);
                if let PropKey::Computed(k) = key {
                    walk_expr(k, fn_ret, local_shapes, param_shapes);
                }
                walk_expr(value, fn_ret, local_shapes, param_shapes);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                walk_expr(container, fn_ret, local_shapes, param_shapes);
                walk_expr(index, fn_ret, local_shapes, param_shapes);
                walk_expr(value, fn_ret, local_shapes, param_shapes);
            }
            StmtKind::Block { body, .. } => {
                collect_call_arg_shapes(body, fn_ret, local_shapes, param_shapes);
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                walk_expr(cond, fn_ret, local_shapes, param_shapes);
                let mut t = local_shapes.clone();
                collect_call_arg_shapes(then_body, fn_ret, &mut t, param_shapes);
                if let Some(eb) = else_body {
                    let mut e = local_shapes.clone();
                    collect_call_arg_shapes(eb, fn_ret, &mut e, param_shapes);
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond {
                    walk_expr(c, fn_ret, local_shapes, param_shapes);
                }
                let mut b = local_shapes.clone();
                collect_call_arg_shapes(body, fn_ret, &mut b, param_shapes);
                if let Some(u) = update {
                    collect_call_arg_shapes(u, fn_ret, &mut b, param_shapes);
                }
            }
            StmtKind::Return { value: Some(v) } => {
                walk_expr(v, fn_ret, local_shapes, param_shapes);
            }
            _ => {}
        }
    }
}

fn find_shape_slot(
    shapes: &[ShapeDescriptor],
    shape_id: ShapeDescId,
    key: StringId,
) -> Option<u32> {
    let desc = shapes.get(shape_id.0 as usize)?;
    desc.keys.iter().position(|k| *k == key).map(|i| i as u32)
}

fn annotate_stmts(
    stmts: &mut [Stmt],
    shapes: &[ShapeDescriptor],
    fn_ret: &HashMap<crate::ir::FuncId, ShapeDescId>,
    known_shapes: &mut HashMap<LocalId, ShapeDescId>,
) {
    for stmt in stmts {
        annotate_stmt(stmt, shapes, fn_ret, known_shapes);
    }
}

fn annotate_stmt(
    stmt: &mut Stmt,
    shapes: &[ShapeDescriptor],
    fn_ret: &HashMap<crate::ir::FuncId, ShapeDescId>,
    known_shapes: &mut HashMap<LocalId, ShapeDescId>,
) {
    match &mut stmt.kind {
        StmtKind::Expr(e) => annotate_expr(e, shapes, known_shapes),
        StmtKind::AssignLocal { local, value } => {
            annotate_expr(value, shapes, known_shapes);
            if let Some(s) = expr_shape(value, fn_ret, known_shapes) {
                known_shapes.insert(*local, s);
            } else {
                known_shapes.remove(local);
            }
        }
        StmtKind::AssignGlobal { value, .. } | StmtKind::AssignUpvalue { value, .. } => {
            annotate_expr(value, shapes, known_shapes);
        }
        StmtKind::PropSet {
            object,
            key,
            value,
            shape_hint,
            ..
        } => {
            annotate_expr(object, shapes, known_shapes);
            if let PropKey::Computed(k) = key {
                annotate_expr(k, shapes, known_shapes);
            }
            annotate_expr(value, shapes, known_shapes);
            if let PropKey::Named(sid) = key
                && let ExprKind::Local(lid) = object.kind
                && let Some(shape_id) = known_shapes
                    .get(&lid)
                    .copied()
                    .or_else(|| (shapes.len() == 1).then_some(ShapeDescId(0)))
                && let Some(slot) = find_shape_slot(shapes, shape_id, *sid)
            {
                *shape_hint = Some(ShapeSlotHint {
                    shape: shape_id,
                    slot,
                });
            }
        }
        StmtKind::ElemSet {
            container,
            index,
            value,
            ..
        } => {
            annotate_expr(container, shapes, known_shapes);
            annotate_expr(index, shapes, known_shapes);
            annotate_expr(value, shapes, known_shapes);
        }
        StmtKind::Block { body, .. } => annotate_stmts(body, shapes, fn_ret, known_shapes),
        StmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            annotate_expr(cond, shapes, known_shapes);
            let mut then_map = known_shapes.clone();
            annotate_stmts(then_body, shapes, fn_ret, &mut then_map);
            let mut else_map = known_shapes.clone();
            if let Some(eb) = else_body {
                annotate_stmts(eb, shapes, fn_ret, &mut else_map);
            }
            known_shapes.retain(|k, v| then_map.get(k) == Some(v) && else_map.get(k) == Some(v));
        }
        StmtKind::Loop {
            cond, update, body, ..
        } => {
            // Conservatively drop locals that are reassigned inside the loop before analyzing body.
            let mut reassigned = Vec::new();
            collect_assigned_locals(body, &mut reassigned);
            if let Some(u) = update {
                collect_assigned_locals(u, &mut reassigned);
            }
            for lid in reassigned {
                known_shapes.remove(&lid);
            }
            if let Some(c) = cond {
                annotate_expr(c, shapes, known_shapes);
            }
            let mut body_map = known_shapes.clone();
            annotate_stmts(body, shapes, fn_ret, &mut body_map);
            if let Some(u) = update {
                annotate_stmts(u, shapes, fn_ret, &mut body_map);
            }
        }
        StmtKind::Switch {
            subject,
            cases,
            default_body,
            ..
        } => {
            annotate_expr(subject, shapes, known_shapes);
            let mut reassigned = Vec::new();
            for case in cases.iter() {
                collect_assigned_locals(&case.body, &mut reassigned);
            }
            if let Some(def) = default_body {
                collect_assigned_locals(def, &mut reassigned);
            }
            for case in cases {
                annotate_expr(&mut case.test, shapes, known_shapes);
                let mut m = known_shapes.clone();
                annotate_stmts(&mut case.body, shapes, fn_ret, &mut m);
            }
            if let Some(def) = default_body {
                let mut m = known_shapes.clone();
                annotate_stmts(def, shapes, fn_ret, &mut m);
            }
            for lid in reassigned {
                known_shapes.remove(&lid);
            }
        }
        StmtKind::Try {
            try_body,
            catch_local,
            catch_body,
            finally_body,
        } => {
            let mut try_map = known_shapes.clone();
            annotate_stmts(try_body, shapes, fn_ret, &mut try_map);
            if let Some(cb) = catch_body {
                let mut catch_map = known_shapes.clone();
                if let Some(cl) = catch_local {
                    catch_map.remove(cl);
                }
                annotate_stmts(cb, shapes, fn_ret, &mut catch_map);
            }
            let mut reassigned = Vec::new();
            collect_assigned_locals(try_body, &mut reassigned);
            if let Some(cb) = catch_body {
                collect_assigned_locals(cb, &mut reassigned);
            }
            for lid in reassigned {
                known_shapes.remove(&lid);
            }
            if let Some(fb) = finally_body {
                annotate_stmts(fb, shapes, fn_ret, known_shapes);
            }
        }
        StmtKind::Return { value } => {
            if let Some(v) = value {
                annotate_expr(v, shapes, known_shapes);
            }
        }
        StmtKind::Throw { value, .. } => annotate_expr(value, shapes, known_shapes),
        StmtKind::Suspend { value, .. } => {
            annotate_expr(value, shapes, known_shapes);
            known_shapes.clear();
        }
        StmtKind::SoaSet { index, value, .. } => {
            annotate_expr(index, shapes, known_shapes);
            annotate_expr(value, shapes, known_shapes);
        }
        StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
    }
}

fn annotate_expr(
    expr: &mut Expr,
    shapes: &[ShapeDescriptor],
    known_shapes: &HashMap<LocalId, ShapeDescId>,
) {
    match &mut expr.kind {
        ExprKind::Const(_)
        | ExprKind::Local(_)
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::This => {}
        ExprKind::Binary { lhs, rhs, .. } => {
            annotate_expr(lhs, shapes, known_shapes);
            annotate_expr(rhs, shapes, known_shapes);
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. } => annotate_expr(arg, shapes, known_shapes),
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            annotate_expr(cond, shapes, known_shapes);
            annotate_expr(then_expr, shapes, known_shapes);
            annotate_expr(else_expr, shapes, known_shapes);
        }
        ExprKind::Logical { lhs, rhs, .. } => {
            annotate_expr(lhs, shapes, known_shapes);
            annotate_expr(rhs, shapes, known_shapes);
        }
        ExprKind::NewObj { values, .. } => {
            for v in values {
                annotate_expr(v, shapes, known_shapes);
            }
        }
        ExprKind::NewArray { elements, .. } => {
            for e in elements {
                annotate_expr(e, shapes, known_shapes);
            }
        }
        ExprKind::PropGet {
            object,
            key,
            shape_hint,
            ..
        } => {
            annotate_expr(object, shapes, known_shapes);
            if let PropKey::Computed(k) = key {
                annotate_expr(k, shapes, known_shapes);
            }
            if let PropKey::Named(sid) = key
                && let ExprKind::Local(lid) = object.kind
                // Array loads lose their static shape; speculate when only one literal
                // layout exists in the module (runtime still checks shape + epoch).
                && let Some(shape_id) = known_shapes
                    .get(&lid)
                    .copied()
                    .or_else(|| (shapes.len() == 1).then_some(ShapeDescId(0)))
                && let Some(slot) = find_shape_slot(shapes, shape_id, *sid)
            {
                *shape_hint = Some(ShapeSlotHint {
                    shape: shape_id,
                    slot,
                });
            }
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            annotate_expr(container, shapes, known_shapes);
            annotate_expr(index, shapes, known_shapes);
        }
        ExprKind::LenGet { container } => annotate_expr(container, shapes, known_shapes),
        ExprKind::CallDirect { args, .. } | ExprKind::CallAbi { args, .. } => {
            for a in args {
                annotate_expr(a, shapes, known_shapes);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            annotate_expr(callee, shapes, known_shapes);
            if let Some(t) = this_arg {
                annotate_expr(t, shapes, known_shapes);
            }
            for a in args {
                annotate_expr(a, shapes, known_shapes);
            }
        }
        ExprKind::MakeClosure { captures, .. } => {
            for c in captures {
                annotate_expr(c, shapes, known_shapes);
            }
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            annotate_expr(array, shapes, known_shapes);
            for c in captures {
                annotate_expr(c, shapes, known_shapes);
            }
            if let Some(i) = init {
                annotate_expr(i, shapes, known_shapes);
            }
        }
        ExprKind::ArrayPush1 { array, value, .. } => {
            annotate_expr(array, shapes, known_shapes);
            annotate_expr(value, shapes, known_shapes);
        }
        ExprKind::StrCharCodeAt { string, index, .. } => {
            annotate_expr(string, shapes, known_shapes);
            annotate_expr(index, shapes, known_shapes);
        }
        ExprKind::ArrayFilterMapReduce {
            array,
            filter_caps,
            map_caps,
            reduce_caps,
            init,
            ..
        } => {
            annotate_expr(array, shapes, known_shapes);
            for c in filter_caps
                .iter_mut()
                .chain(map_caps.iter_mut())
                .chain(reduce_caps.iter_mut())
            {
                annotate_expr(c, shapes, known_shapes);
            }
            annotate_expr(init, shapes, known_shapes);
        }
        ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => {
            annotate_expr(array, shapes, known_shapes);
            for c in filter_caps {
                annotate_expr(c, shapes, known_shapes);
            }
        }
        ExprKind::RawMemLoad { ptr, offset, .. } => {
            annotate_expr(ptr, shapes, known_shapes);
            annotate_expr(offset, shapes, known_shapes);
        }
        ExprKind::RawMemStore {
            ptr, offset, value, ..
        } => {
            annotate_expr(ptr, shapes, known_shapes);
            annotate_expr(offset, shapes, known_shapes);
            annotate_expr(value, shapes, known_shapes);
        }
        ExprKind::NumStrLen { value, .. } => annotate_expr(value, shapes, known_shapes),
        ExprKind::NumStrCharCodeAt { value, index, .. } => {
            annotate_expr(value, shapes, known_shapes);
            annotate_expr(index, shapes, known_shapes);
        }
        ExprKind::SoaPush { fields, .. } => {
            for f in fields {
                annotate_expr(f, shapes, known_shapes);
            }
        }
        ExprKind::SoaGet { index, .. } => annotate_expr(index, shapes, known_shapes),
        ExprKind::SoaReset { .. } | ExprKind::SoaLen { .. } => {}
    }
}

fn collect_assigned_locals(stmts: &[Stmt], out: &mut Vec<LocalId>) {
    for stmt in stmts {
        match &stmt.kind {
            StmtKind::AssignLocal { local, .. } => out.push(*local),
            StmtKind::Block { body, .. } => collect_assigned_locals(body, out),
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_assigned_locals(then_body, out);
                if let Some(eb) = else_body {
                    collect_assigned_locals(eb, out);
                }
            }
            StmtKind::Loop { body, update, .. } => {
                collect_assigned_locals(body, out);
                if let Some(u) = update {
                    collect_assigned_locals(u, out);
                }
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    collect_assigned_locals(&c.body, out);
                }
                if let Some(d) = default_body {
                    collect_assigned_locals(d, out);
                }
            }
            StmtKind::Try {
                try_body,
                catch_local,
                catch_body,
                finally_body,
            } => {
                collect_assigned_locals(try_body, out);
                if let Some(cl) = catch_local {
                    out.push(*cl);
                }
                if let Some(cb) = catch_body {
                    collect_assigned_locals(cb, out);
                }
                if let Some(fb) = finally_body {
                    collect_assigned_locals(fb, out);
                }
            }
            _ => {}
        }
    }
}
