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
    for func in &mut module.functions {
        let FunctionLowering::Compiled { body, .. } = &mut func.lowering else {
            continue;
        };
        let mut known_shapes = HashMap::new();
        annotate_stmts(body, &shapes, &mut known_shapes);
    }
}

fn find_shape_slot(shapes: &[ShapeDescriptor], shape_id: ShapeDescId, key: StringId) -> Option<u32> {
    let desc = shapes.get(shape_id.0 as usize)?;
    desc.keys.iter().position(|k| *k == key).map(|i| i as u32)
}

fn annotate_stmts(
    stmts: &mut [Stmt],
    shapes: &[ShapeDescriptor],
    known_shapes: &mut HashMap<LocalId, ShapeDescId>,
) {
    for stmt in stmts {
        annotate_stmt(stmt, shapes, known_shapes);
    }
}

fn annotate_stmt(
    stmt: &mut Stmt,
    shapes: &[ShapeDescriptor],
    known_shapes: &mut HashMap<LocalId, ShapeDescId>,
) {
    match &mut stmt.kind {
        StmtKind::Expr(e) => annotate_expr(e, shapes, known_shapes),
        StmtKind::AssignLocal { local, value } => {
            annotate_expr(value, shapes, known_shapes);
            if let ExprKind::NewObj { shape, .. } = &value.kind {
                known_shapes.insert(*local, *shape);
            } else if let ExprKind::Local(src_lid) = value.kind
                && let Some(&s) = known_shapes.get(&src_lid)
            {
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
                && let Some(&shape_id) = known_shapes.get(&lid)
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
        StmtKind::Block { body, .. } => annotate_stmts(body, shapes, known_shapes),
        StmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            annotate_expr(cond, shapes, known_shapes);
            let mut then_map = known_shapes.clone();
            annotate_stmts(then_body, shapes, &mut then_map);
            let mut else_map = known_shapes.clone();
            if let Some(eb) = else_body {
                annotate_stmts(eb, shapes, &mut else_map);
            }
            known_shapes.retain(|k, v| then_map.get(k) == Some(v) && else_map.get(k) == Some(v));
        }
        StmtKind::Loop {
            cond,
            update,
            body,
            ..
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
            annotate_stmts(body, shapes, &mut body_map);
            if let Some(u) = update {
                annotate_stmts(u, shapes, &mut body_map);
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
                annotate_stmts(&mut case.body, shapes, &mut m);
            }
            if let Some(def) = default_body {
                let mut m = known_shapes.clone();
                annotate_stmts(def, shapes, &mut m);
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
            annotate_stmts(try_body, shapes, &mut try_map);
            if let Some(cb) = catch_body {
                let mut catch_map = known_shapes.clone();
                if let Some(cl) = catch_local {
                    catch_map.remove(cl);
                }
                annotate_stmts(cb, shapes, &mut catch_map);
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
                annotate_stmts(fb, shapes, known_shapes);
            }
        }
        StmtKind::Return { value } => {
            if let Some(v) = value {
                annotate_expr(v, shapes, known_shapes);
            }
        }
        StmtKind::Throw { value, .. } => annotate_expr(value, shapes, known_shapes),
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
