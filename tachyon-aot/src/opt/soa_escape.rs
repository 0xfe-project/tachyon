//! Non-escaping Object-Array & Numeric-Array SoA (Struct-of-Arrays) scalar replacement pass.
//!
//! Recognizes two categories of non-escaping local arrays initialized to empty array:
//! 1. Uniform Numeric Object Array:
//!    - Only pushed via ArrayPush1 with a uniform NewObj(shape) whose fields are numeric.
//!    - Only read via r = arr[idx] (non-escaping r with named field reads/writes) OR
//!      direct arr[idx].field reads, plus optional arr.length.
//!    - Replaced by a function-scoped SoaArrayDecl with field_count = shape.keys.len().
//! 2. Flat Numeric Array (1D packed double array):
//!    - Only pushed via ArrayPush1 with numeric values.
//!    - Only read/written via arr[idx], arr[idx] = num, and arr.length.
//!    - Replaced by a function-scoped SoaArrayDecl with field_count = 1.

use std::collections::{HashMap, HashSet};

use crate::ir::{
    BinOp, ConvertOp, Effects, Expr, ExprKind, LocalId, PropKey, ShapeDescId, SoaId, Stmt,
    StmtKind, StringId, ValType,
};
use crate::module::{AotFunction, AotModule, FunctionLowering, ShapeDescriptor, SoaArrayDecl};

pub fn run(module: &mut AotModule) {
    let shapes = module.shapes.clone();
    let strings = module.strings.clone();
    for func in &mut module.functions {
        replace_in_function(func, &shapes, &strings);
    }
}

#[derive(Clone)]
enum NumDep {
    AlwaysNum,
    NonNum,
    Local(LocalId),
    ArrElem(LocalId),
    Bin(Box<NumDep>, Box<NumDep>),
}

#[derive(Default)]
struct ArrInfo {
    init_empty_count: usize,
    invalid_defs: usize,
    push_shapes: Vec<ShapeDescId>,
    elem_locals: HashSet<LocalId>,
    direct_read_keys: Vec<StringId>,
    num_push_count: usize,
    direct_elem_reads: usize,
    direct_elem_writes: usize,
    write_deps: Vec<NumDep>,
    computed_idx_deps: Vec<NumDep>,
    len_reads: usize,
    invalid_pushes: usize,
    invalid_uses: usize,
}

fn classify_num_dep(e: &Expr) -> NumDep {
    if is_numeric_or_boxed_num(e) {
        return NumDep::AlwaysNum;
    }
    match &e.kind {
        ExprKind::Local(l) => NumDep::Local(*l),
        ExprKind::ElemGet { container, .. } => {
            if let ExprKind::Local(arr) = container.kind {
                NumDep::ArrElem(arr)
            } else {
                NumDep::NonNum
            }
        }
        ExprKind::PropGet {
            object,
            key: PropKey::Computed(_),
            ..
        } => {
            if let ExprKind::Local(arr) = object.kind {
                NumDep::ArrElem(arr)
            } else {
                NumDep::NonNum
            }
        }
        ExprKind::Binary { op, lhs, rhs, .. } => match op {
            BinOp::JsAdd => NumDep::Bin(
                Box::new(classify_num_dep(lhs)),
                Box::new(classify_num_dep(rhs)),
            ),
            _ => NumDep::NonNum,
        },
        ExprKind::Select {
            then_expr,
            else_expr,
            ..
        } => NumDep::Bin(
            Box::new(classify_num_dep(then_expr)),
            Box::new(classify_num_dep(else_expr)),
        ),
        ExprKind::Logical { lhs, rhs, .. } => NumDep::Bin(
            Box::new(classify_num_dep(lhs)),
            Box::new(classify_num_dep(rhs)),
        ),
        _ => NumDep::NonNum,
    }
}

fn dep_is_num(dep: &NumDep, num_locals: &HashSet<LocalId>, num_arrs: &HashSet<LocalId>) -> bool {
    match dep {
        NumDep::AlwaysNum => true,
        NumDep::NonNum => false,
        NumDep::Local(l) => num_locals.contains(l),
        NumDep::ArrElem(a) => num_arrs.contains(a),
        NumDep::Bin(a, b) => {
            dep_is_num(a, num_locals, num_arrs) && dep_is_num(b, num_locals, num_arrs)
        }
    }
}

#[derive(Default)]
struct ObjLocalInfo {
    valid_defs: usize,
    invalid_defs: usize,
    read_keys: Vec<StringId>,
    write_keys: Vec<StringId>,
    invalid_uses: usize,
}

fn is_numeric_or_boxed_num(e: &Expr) -> bool {
    if e.ty.is_numeric() {
        return true;
    }
    if let ExprKind::Convert {
        op: ConvertOp::BoxF64 | ConvertOp::BoxI32 | ConvertOp::BoxU32,
        ..
    } = e.kind
    {
        return true;
    }
    if let ExprKind::Binary {
        op: BinOp::JsAdd,
        lhs,
        rhs,
        ..
    } = &e.kind
    {
        return is_numeric_or_boxed_num(lhs) || is_numeric_or_boxed_num(rhs);
    }
    matches!(e.kind, ExprKind::SoaGet { .. })
}

fn unbox_to_f64_expr(mut e: Expr) -> Expr {
    if let ExprKind::Convert {
        op: ConvertOp::BoxF64 | ConvertOp::BoxI32 | ConvertOp::BoxU32,
        arg,
    } = e.kind
    {
        e = *arg;
    }
    match e.ty {
        ValType::F64 => e,
        ValType::I32 => Expr {
            ty: ValType::F64,
            fx: e.fx,
            kind: ExprKind::Convert {
                op: ConvertOp::I32ToF64,
                arg: Box::new(e),
            },
        },
        ValType::U32 => Expr {
            ty: ValType::F64,
            fx: e.fx,
            kind: ExprKind::Convert {
                op: ConvertOp::U32ToF64,
                arg: Box::new(e),
            },
        },
        _ => Expr {
            ty: ValType::F64,
            fx: e.fx | Effects::CALL,
            kind: ExprKind::Convert {
                op: ConvertOp::UnboxF64,
                arg: Box::new(e),
            },
        },
    }
}

fn to_i32_expr(e: Expr) -> Expr {
    match e.ty {
        ValType::I32 => e,
        ValType::U32 => Expr {
            ty: ValType::I32,
            fx: e.fx,
            kind: ExprKind::Convert {
                op: ConvertOp::U32ToI32,
                arg: Box::new(e),
            },
        },
        ValType::F64 => Expr {
            ty: ValType::I32,
            fx: e.fx,
            kind: ExprKind::Convert {
                op: ConvertOp::F64ToI32,
                arg: Box::new(e),
            },
        },
        _ => Expr {
            ty: ValType::I32,
            fx: e.fx | Effects::CALL,
            kind: ExprKind::Convert {
                op: ConvertOp::UnboxI32,
                arg: Box::new(e),
            },
        },
    }
}

fn collect_candidates(
    stmts: &[Stmt],
    strings: &[String],
    arrs: &mut HashMap<LocalId, ArrInfo>,
    objs: &mut HashMap<LocalId, ObjLocalInfo>,
    local_deps: &mut HashMap<LocalId, Vec<NumDep>>,
) {
    for stmt in stmts {
        match &stmt.kind {
            StmtKind::AssignLocal { local, value } => {
                local_deps
                    .entry(*local)
                    .or_default()
                    .push(classify_num_dep(value));
                if let ExprKind::NewArray { elements, .. } = &value.kind
                    && elements.is_empty()
                {
                    arrs.entry(*local).or_default().init_empty_count += 1;
                    objs.entry(*local).or_default().invalid_defs += 1;
                    continue;
                }
                if let ExprKind::ElemGet {
                    container, index, ..
                } = &value.kind
                    && let ExprKind::Local(arr_lid) = container.kind
                {
                    arrs.entry(*local).or_default().invalid_defs += 1;
                    let a = arrs.entry(arr_lid).or_default();
                    a.elem_locals.insert(*local);
                    a.direct_elem_reads += 1;
                    objs.entry(*local).or_default().valid_defs += 1;
                    scan_expr(index, strings, arrs, objs);
                    continue;
                }
                arrs.entry(*local).or_default().invalid_defs += 1;
                objs.entry(*local).or_default().invalid_defs += 1;
                scan_expr(value, strings, arrs, objs);
            }
            StmtKind::Expr(e) => {
                if let ExprKind::ArrayPush1 { array, value, .. } = &e.kind
                    && let ExprKind::Local(arr_lid) = array.kind
                {
                    if let ExprKind::NewObj { shape, values, .. } = &value.kind {
                        let a = arrs.entry(arr_lid).or_default();
                        if values.iter().all(is_numeric_or_boxed_num) {
                            a.push_shapes.push(*shape);
                        } else {
                            a.invalid_pushes += 1;
                        }
                        for v in values {
                            scan_expr(v, strings, arrs, objs);
                        }
                        continue;
                    }
                    if is_numeric_or_boxed_num(value) {
                        arrs.entry(arr_lid).or_default().num_push_count += 1;
                        scan_expr(value, strings, arrs, objs);
                        continue;
                    }
                    arrs.entry(arr_lid).or_default().invalid_pushes += 1;
                    scan_expr(value, strings, arrs, objs);
                    continue;
                }
                scan_expr(e, strings, arrs, objs);
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                if let (ExprKind::Local(obj_lid), PropKey::Named(sid)) = (&object.kind, key) {
                    objs.entry(*obj_lid).or_default().write_keys.push(*sid);
                    arrs.entry(*obj_lid).or_default().invalid_uses += 1;
                    scan_expr(value, strings, arrs, objs);
                    continue;
                }
                if let (ExprKind::Local(arr_lid), PropKey::Computed(k)) = (&object.kind, key) {
                    let a = arrs.entry(*arr_lid).or_default();
                    a.direct_elem_writes += 1;
                    a.write_deps.push(classify_num_dep(value));
                    a.computed_idx_deps.push(classify_num_dep(k));
                    objs.entry(*arr_lid).or_default().invalid_uses += 1;
                    scan_expr(k, strings, arrs, objs);
                    scan_expr(value, strings, arrs, objs);
                    continue;
                }
                scan_expr(object, strings, arrs, objs);
                if let PropKey::Computed(k) = key {
                    scan_expr(k, strings, arrs, objs);
                }
                scan_expr(value, strings, arrs, objs);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                if let ExprKind::Local(arr_lid) = container.kind {
                    let a = arrs.entry(arr_lid).or_default();
                    a.direct_elem_writes += 1;
                    a.write_deps.push(classify_num_dep(value));
                    scan_expr(index, strings, arrs, objs);
                    scan_expr(value, strings, arrs, objs);
                    continue;
                }
                scan_expr(container, strings, arrs, objs);
                scan_expr(index, strings, arrs, objs);
                scan_expr(value, strings, arrs, objs);
            }
            StmtKind::AssignGlobal { value, .. }
            | StmtKind::AssignUpvalue { value, .. }
            | StmtKind::Throw { value, .. } => scan_expr(value, strings, arrs, objs),
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    scan_expr(v, strings, arrs, objs);
                }
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
            StmtKind::Block { body, .. } => {
                collect_candidates(body, strings, arrs, objs, local_deps)
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                scan_expr(cond, strings, arrs, objs);
                collect_candidates(then_body, strings, arrs, objs, local_deps);
                if let Some(eb) = else_body {
                    collect_candidates(eb, strings, arrs, objs, local_deps);
                }
            }
            StmtKind::Loop {
                cond, body, update, ..
            } => {
                if let Some(c) = cond {
                    scan_expr(c, strings, arrs, objs);
                }
                collect_candidates(body, strings, arrs, objs, local_deps);
                if let Some(u) = update {
                    collect_candidates(u, strings, arrs, objs, local_deps);
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                scan_expr(subject, strings, arrs, objs);
                for c in cases {
                    scan_expr(&c.test, strings, arrs, objs);
                    collect_candidates(&c.body, strings, arrs, objs, local_deps);
                }
                if let Some(def) = default_body {
                    collect_candidates(def, strings, arrs, objs, local_deps);
                }
            }
            StmtKind::Try {
                try_body,
                catch_local,
                catch_body,
                finally_body,
            } => {
                if let Some(p) = catch_local {
                    arrs.entry(*p).or_default().invalid_defs += 1;
                    objs.entry(*p).or_default().invalid_defs += 1;
                }
                collect_candidates(try_body, strings, arrs, objs, local_deps);
                if let Some(cb) = catch_body {
                    collect_candidates(cb, strings, arrs, objs, local_deps);
                }
                if let Some(fb) = finally_body {
                    collect_candidates(fb, strings, arrs, objs, local_deps);
                }
            }
            StmtKind::SoaSet { index, value, .. } => {
                scan_expr(index, strings, arrs, objs);
                scan_expr(value, strings, arrs, objs);
            }
            StmtKind::Suspend { value, .. } => {
                scan_expr(value, strings, arrs, objs);
            }
        }
    }
}

fn scan_expr(
    expr: &Expr,
    strings: &[String],
    arrs: &mut HashMap<LocalId, ArrInfo>,
    objs: &mut HashMap<LocalId, ObjLocalInfo>,
) {
    match &expr.kind {
        ExprKind::PropGet {
            object,
            key: PropKey::Named(sid),
            ..
        } => {
            if let ExprKind::ElemGet {
                container, index, ..
            } = &object.kind
                && let ExprKind::Local(arr_lid) = container.kind
            {
                arrs.entry(arr_lid).or_default().direct_read_keys.push(*sid);
                scan_expr(index, strings, arrs, objs);
                return;
            }
            if let ExprKind::Local(lid) = object.kind {
                if strings.get(sid.0 as usize).map(String::as_str) == Some("length") {
                    arrs.entry(lid).or_default().len_reads += 1;
                } else {
                    arrs.entry(lid).or_default().invalid_uses += 1;
                }
                objs.entry(lid).or_default().read_keys.push(*sid);
                return;
            }
            scan_expr(object, strings, arrs, objs);
        }
        ExprKind::LenGet { container } => {
            if let ExprKind::Local(lid) = container.kind {
                arrs.entry(lid).or_default().len_reads += 1;
                objs.entry(lid).or_default().invalid_uses += 1;
                return;
            }
            scan_expr(container, strings, arrs, objs);
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            if let ExprKind::Local(arr_lid) = container.kind {
                arrs.entry(arr_lid).or_default().direct_elem_reads += 1;
                scan_expr(index, strings, arrs, objs);
                return;
            }
            scan_expr(container, strings, arrs, objs);
            scan_expr(index, strings, arrs, objs);
        }
        ExprKind::Local(lid) => {
            arrs.entry(*lid).or_default().invalid_uses += 1;
            objs.entry(*lid).or_default().invalid_uses += 1;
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
        | ExprKind::SoaGet { index: arg, .. } => scan_expr(arg, strings, arrs, objs),
        ExprKind::Binary { lhs, rhs, .. }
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
            scan_expr(lhs, strings, arrs, objs);
            scan_expr(rhs, strings, arrs, objs);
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
            scan_expr(cond, strings, arrs, objs);
            scan_expr(then_expr, strings, arrs, objs);
            scan_expr(else_expr, strings, arrs, objs);
        }
        ExprKind::PropGet {
            object,
            key: PropKey::Computed(k),
            ..
        } => {
            if let ExprKind::Local(arr_lid) = object.kind {
                let a = arrs.entry(arr_lid).or_default();
                a.direct_elem_reads += 1;
                a.computed_idx_deps.push(classify_num_dep(k));
                objs.entry(arr_lid).or_default().invalid_uses += 1;
                scan_expr(k, strings, arrs, objs);
                return;
            }
            scan_expr(object, strings, arrs, objs);
            scan_expr(k, strings, arrs, objs);
        }
        ExprKind::CallDirect { args, .. }
        | ExprKind::CallAbi { args, .. }
        | ExprKind::NewObj { values: args, .. }
        | ExprKind::NewArray { elements: args, .. }
        | ExprKind::MakeClosure { captures: args, .. }
        | ExprKind::SoaPush { fields: args, .. } => {
            for a in args {
                scan_expr(a, strings, arrs, objs);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            scan_expr(callee, strings, arrs, objs);
            if let Some(t) = this_arg {
                scan_expr(t, strings, arrs, objs);
            }
            for a in args {
                scan_expr(a, strings, arrs, objs);
            }
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            scan_expr(array, strings, arrs, objs);
            for c in captures {
                scan_expr(c, strings, arrs, objs);
            }
            if let Some(i) = init {
                scan_expr(i, strings, arrs, objs);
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
            scan_expr(array, strings, arrs, objs);
            for c in filter_caps
                .iter()
                .chain(map_caps.iter())
                .chain(reduce_caps.iter())
            {
                scan_expr(c, strings, arrs, objs);
            }
            scan_expr(init, strings, arrs, objs);
        }
        ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => {
            scan_expr(array, strings, arrs, objs);
            for c in filter_caps {
                scan_expr(c, strings, arrs, objs);
            }
        }
    }
}

struct SoaPlan {
    obj_arr_to_soa: HashMap<LocalId, (SoaId, HashMap<StringId, u32>)>,
    elem_to_soa: HashMap<LocalId, (SoaId, HashMap<StringId, u32>)>,
    num_arr_to_soa: HashMap<LocalId, SoaId>,
}

fn fuse_dead_temp_obj_pushes(stmts: &mut Vec<Stmt>, func_body_after_reads: &HashSet<LocalId>) {
    let mut i = 0;
    while i < stmts.len() {
        let mut live_after_stmt = func_body_after_reads.clone();
        collect_reads_before_def(&stmts[i + 1..], &mut live_after_stmt);
        match &mut stmts[i].kind {
            StmtKind::Block { body, .. } => {
                fuse_dead_temp_obj_pushes(body, &live_after_stmt);
            }
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                fuse_dead_temp_obj_pushes(then_body, &live_after_stmt);
                if let Some(eb) = else_body {
                    fuse_dead_temp_obj_pushes(eb, &live_after_stmt);
                }
            }
            StmtKind::Loop {
                cond, body, update, ..
            } => {
                if let Some(c) = cond {
                    collect_expr_locals(c, &mut live_after_stmt);
                }
                if let Some(u) = update {
                    collect_reads_before_def(u, &mut live_after_stmt);
                }
                collect_reads_before_def(body, &mut live_after_stmt);
                fuse_dead_temp_obj_pushes(body, &live_after_stmt);
            }
            _ => {}
        }

        if i + 1 < stmts.len() {
            let can_fuse = matches!(
                (&stmts[i].kind, &stmts[i + 1].kind),
                (
                    StmtKind::AssignLocal { local: l1, value: Expr { kind: ExprKind::NewObj { .. }, .. } },
                    StmtKind::Expr(Expr { kind: ExprKind::ArrayPush1 { value, .. }, .. })
                ) if matches!(value.kind, ExprKind::Local(l2) if l2 == *l1)
            );
            if can_fuse {
                let lid = match &stmts[i].kind {
                    StmtKind::AssignLocal { local, .. } => *local,
                    _ => unreachable!(),
                };
                let mut live_after = func_body_after_reads.clone();
                collect_reads_before_def(&stmts[i + 2..], &mut live_after);
                if !live_after.contains(&lid) {
                    let obj_expr =
                        match std::mem::replace(&mut stmts[i], Stmt::expr(Expr::const_i32(0))).kind
                        {
                            StmtKind::AssignLocal { value, .. } => value,
                            _ => unreachable!(),
                        };
                    if let StmtKind::Expr(Expr {
                        kind: ExprKind::ArrayPush1 { value, .. },
                        ..
                    }) = &mut stmts[i + 1].kind
                    {
                        **value = obj_expr;
                    }
                    stmts.remove(i);
                    continue;
                }
            }
        }
        i += 1;
    }
}

fn collect_reads_before_def(stmts: &[Stmt], out: &mut HashSet<LocalId>) {
    let mut defined = HashSet::new();
    for s in stmts {
        match &s.kind {
            StmtKind::AssignLocal { local, value } => {
                let mut r = HashSet::new();
                collect_expr_locals(value, &mut r);
                for lid in r {
                    if !defined.contains(&lid) {
                        out.insert(lid);
                    }
                }
                defined.insert(*local);
            }
            StmtKind::Expr(e) | StmtKind::Throw { value: e, .. } => {
                let mut r = HashSet::new();
                collect_expr_locals(e, &mut r);
                for lid in r {
                    if !defined.contains(&lid) {
                        out.insert(lid);
                    }
                }
            }
            StmtKind::Return { value } => {
                if let Some(e) = value {
                    let mut r = HashSet::new();
                    collect_expr_locals(e, &mut r);
                    for lid in r {
                        if !defined.contains(&lid) {
                            out.insert(lid);
                        }
                    }
                }
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                let mut r = HashSet::new();
                collect_expr_locals(object, &mut r);
                if let PropKey::Computed(k) = key {
                    collect_expr_locals(k, &mut r);
                }
                collect_expr_locals(value, &mut r);
                for lid in r {
                    if !defined.contains(&lid) {
                        out.insert(lid);
                    }
                }
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                let mut r = HashSet::new();
                collect_expr_locals(container, &mut r);
                collect_expr_locals(index, &mut r);
                collect_expr_locals(value, &mut r);
                for lid in r {
                    if !defined.contains(&lid) {
                        out.insert(lid);
                    }
                }
            }
            StmtKind::AssignGlobal { value, .. } | StmtKind::AssignUpvalue { value, .. } => {
                let mut r = HashSet::new();
                collect_expr_locals(value, &mut r);
                for lid in r {
                    if !defined.contains(&lid) {
                        out.insert(lid);
                    }
                }
            }
            StmtKind::Block { body, .. } => {
                let mut r = HashSet::new();
                collect_reads_before_def(body, &mut r);
                for lid in r {
                    if !defined.contains(&lid) {
                        out.insert(lid);
                    }
                }
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let mut r = HashSet::new();
                collect_expr_locals(cond, &mut r);
                collect_reads_before_def(then_body, &mut r);
                if let Some(eb) = else_body {
                    collect_reads_before_def(eb, &mut r);
                }
                for lid in r {
                    if !defined.contains(&lid) {
                        out.insert(lid);
                    }
                }
            }
            StmtKind::Loop {
                cond, body, update, ..
            } => {
                let mut r = HashSet::new();
                if let Some(c) = cond {
                    collect_expr_locals(c, &mut r);
                }
                collect_reads_before_def(body, &mut r);
                if let Some(u) = update {
                    collect_reads_before_def(u, &mut r);
                }
                for lid in r {
                    if !defined.contains(&lid) {
                        out.insert(lid);
                    }
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                let mut r = HashSet::new();
                collect_expr_locals(subject, &mut r);
                for c in cases {
                    collect_expr_locals(&c.test, &mut r);
                    collect_reads_before_def(&c.body, &mut r);
                }
                if let Some(d) = default_body {
                    collect_reads_before_def(d, &mut r);
                }
                for lid in r {
                    if !defined.contains(&lid) {
                        out.insert(lid);
                    }
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                let mut r = HashSet::new();
                collect_reads_before_def(try_body, &mut r);
                if let Some(c) = catch_body {
                    collect_reads_before_def(c, &mut r);
                }
                if let Some(f) = finally_body {
                    collect_reads_before_def(f, &mut r);
                }
                for lid in r {
                    if !defined.contains(&lid) {
                        out.insert(lid);
                    }
                }
            }
            StmtKind::SoaSet { index, value, .. } => {
                let mut r = HashSet::new();
                collect_expr_locals(index, &mut r);
                collect_expr_locals(value, &mut r);
                for lid in r {
                    if !defined.contains(&lid) {
                        out.insert(lid);
                    }
                }
            }
            StmtKind::Suspend {
                value,
                result_local,
                ..
            } => {
                let mut r = HashSet::new();
                collect_expr_locals(value, &mut r);
                for lid in r {
                    if !defined.contains(&lid) {
                        out.insert(lid);
                    }
                }
                defined.insert(*result_local);
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
        }
    }
}

fn collect_expr_locals(e: &Expr, out: &mut HashSet<LocalId>) {
    match &e.kind {
        ExprKind::Local(lid) => {
            out.insert(*lid);
        }
        ExprKind::Const(_)
        | ExprKind::This
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::SoaReset { .. }
        | ExprKind::SoaLen { .. } => {}
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::LenGet { container: arg }
        | ExprKind::NewTypedArray { arg, .. }
        | ExprKind::NumStrLen { value: arg, .. }
        | ExprKind::SoaGet { index: arg, .. } => {
            collect_expr_locals(arg, out);
        }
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
            collect_expr_locals(lhs, out);
            collect_expr_locals(rhs, out);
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
            collect_expr_locals(cond, out);
            collect_expr_locals(then_expr, out);
            collect_expr_locals(else_expr, out);
        }
        ExprKind::PropGet { object, key, .. } => {
            collect_expr_locals(object, out);
            if let PropKey::Computed(k) = key {
                collect_expr_locals(k, out);
            }
        }
        ExprKind::CallDirect { args, .. }
        | ExprKind::CallAbi { args, .. }
        | ExprKind::NewObj { values: args, .. }
        | ExprKind::NewArray { elements: args, .. }
        | ExprKind::MakeClosure { captures: args, .. }
        | ExprKind::SoaPush { fields: args, .. } => {
            for a in args {
                collect_expr_locals(a, out);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            collect_expr_locals(callee, out);
            if let Some(t) = this_arg {
                collect_expr_locals(t, out);
            }
            for a in args {
                collect_expr_locals(a, out);
            }
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            collect_expr_locals(array, out);
            for c in captures {
                collect_expr_locals(c, out);
            }
            if let Some(i) = init {
                collect_expr_locals(i, out);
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
            collect_expr_locals(array, out);
            for c in filter_caps
                .iter()
                .chain(map_caps.iter())
                .chain(reduce_caps.iter())
            {
                collect_expr_locals(c, out);
            }
            collect_expr_locals(init, out);
        }
        ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => {
            collect_expr_locals(array, out);
            for c in filter_caps {
                collect_expr_locals(c, out);
            }
        }
    }
}

fn replace_in_function(func: &mut AotFunction, shapes: &[ShapeDescriptor], strings: &[String]) {
    let FunctionLowering::Compiled { body, .. } = &mut func.lowering else {
        return;
    };
    fuse_dead_temp_obj_pushes(body, &HashSet::new());

    for _round in 0..2 {
        let mut arrs: HashMap<LocalId, ArrInfo> = HashMap::new();
        let mut objs: HashMap<LocalId, ObjLocalInfo> = HashMap::new();
        let mut local_deps: HashMap<LocalId, Vec<NumDep>> = HashMap::new();
        collect_candidates(body, strings, &mut arrs, &mut objs, &mut local_deps);

        let mut num_arrs: HashSet<LocalId> = HashSet::new();
        for (&arr_lid, info) in &arrs {
            let is_param = func
                .locals
                .get(arr_lid.0 as usize)
                .is_none_or(|d| d.is_param);
            if !is_param
                && info.init_empty_count > 0
                && info.invalid_defs == 0
                && info.invalid_pushes == 0
                && info.invalid_uses == 0
                && info.num_push_count > 0
                && info.push_shapes.is_empty()
                && info.direct_read_keys.is_empty()
                && (info.direct_elem_reads > 0 || info.direct_elem_writes > 0)
            {
                num_arrs.insert(arr_lid);
            }
        }
        let mut num_locals: HashSet<LocalId> = HashSet::new();
        for (&lid, deps) in &local_deps {
            let is_param = func.locals.get(lid.0 as usize).is_none_or(|d| d.is_param);
            if !is_param && !deps.is_empty() {
                num_locals.insert(lid);
            }
        }
        loop {
            let mut changed = false;
            let drop_locals: Vec<LocalId> = num_locals
                .iter()
                .copied()
                .filter(|lid| {
                    !local_deps[lid]
                        .iter()
                        .all(|d| dep_is_num(d, &num_locals, &num_arrs))
                })
                .collect();
            for lid in drop_locals {
                num_locals.remove(&lid);
                changed = true;
            }
            let drop_arrs: Vec<LocalId> = num_arrs
                .iter()
                .copied()
                .filter(|aid| {
                    !arrs[aid]
                        .write_deps
                        .iter()
                        .all(|d| dep_is_num(d, &num_locals, &num_arrs))
                        || !arrs[aid]
                            .computed_idx_deps
                            .iter()
                            .all(|d| dep_is_num(d, &num_locals, &num_arrs))
                })
                .collect();
            for aid in drop_arrs {
                num_arrs.remove(&aid);
                changed = true;
            }
            if !changed {
                break;
            }
        }

        let mut plan = SoaPlan {
            obj_arr_to_soa: HashMap::new(),
            elem_to_soa: HashMap::new(),
            num_arr_to_soa: HashMap::new(),
        };

        let mut arr_ids: Vec<LocalId> = arrs.keys().copied().collect();
        arr_ids.sort();

        for arr_lid in arr_ids {
            let Some(decl) = func.locals.get(arr_lid.0 as usize) else {
                continue;
            };
            if decl.is_param {
                continue;
            }
            let info = &arrs[&arr_lid];
            if info.init_empty_count == 0
                || info.invalid_defs > 0
                || info.invalid_pushes > 0
                || info.invalid_uses > 0
            {
                continue;
            }

            if !info.push_shapes.is_empty()
                && info.num_push_count == 0
                && info.direct_elem_writes == 0
                && (!info.elem_locals.is_empty() || !info.direct_read_keys.is_empty())
            {
                let first_shape = info.push_shapes[0];
                if !info.push_shapes.iter().all(|&s| s == first_shape) {
                    continue;
                }
                let Some(shape_desc) = shapes.get(first_shape.0 as usize) else {
                    continue;
                };
                let mut field_map: HashMap<StringId, u32> = HashMap::new();
                for (idx, &k) in shape_desc.keys.iter().enumerate() {
                    field_map.insert(k, idx as u32);
                }
                if !info
                    .direct_read_keys
                    .iter()
                    .all(|k| field_map.contains_key(k))
                {
                    continue;
                }
                let mut ok = true;
                let mut total_elem_local_defs = 0usize;
                for &el_lid in &info.elem_locals {
                    let Some(edecl) = func.locals.get(el_lid.0 as usize) else {
                        ok = false;
                        break;
                    };
                    let Some(einfo) = objs.get(&el_lid) else {
                        ok = false;
                        break;
                    };
                    if edecl.is_param
                        || einfo.valid_defs == 0
                        || einfo.invalid_defs > 0
                        || einfo.invalid_uses > 0
                        || plan.elem_to_soa.contains_key(&el_lid)
                    {
                        ok = false;
                        break;
                    }
                    total_elem_local_defs += einfo.valid_defs;
                    if !einfo
                        .read_keys
                        .iter()
                        .chain(einfo.write_keys.iter())
                        .all(|k| field_map.contains_key(k))
                    {
                        ok = false;
                        break;
                    }
                }
                if !ok || info.direct_elem_reads != total_elem_local_defs {
                    continue;
                }

                let soa_id = SoaId(func.soa_arrays.len() as u32);
                func.soa_arrays.push(SoaArrayDecl {
                    id: soa_id,
                    field_count: shape_desc.keys.len() as u32,
                });
                plan.obj_arr_to_soa
                    .insert(arr_lid, (soa_id, field_map.clone()));
                for &el_lid in &info.elem_locals {
                    plan.elem_to_soa.insert(el_lid, (soa_id, field_map.clone()));
                    func.locals[el_lid.0 as usize].ty = ValType::I32;
                }
                func.locals[arr_lid.0 as usize].ty = ValType::I32;
                continue;
            }

            if num_arrs.contains(&arr_lid) {
                let soa_id = SoaId(func.soa_arrays.len() as u32);
                func.soa_arrays.push(SoaArrayDecl {
                    id: soa_id,
                    field_count: 1,
                });
                plan.num_arr_to_soa.insert(arr_lid, soa_id);
                func.locals[arr_lid.0 as usize].ty = ValType::I32;
            }
        }

        if plan.obj_arr_to_soa.is_empty() && plan.num_arr_to_soa.is_empty() {
            break;
        }
        rewrite_stmts(body, strings, &plan);
    }
}

fn rewrite_stmts(stmts: &mut [Stmt], strings: &[String], plan: &SoaPlan) {
    for stmt in stmts.iter_mut() {
        match &mut stmt.kind {
            StmtKind::AssignLocal { local, value } => {
                if let Some(&(soa_id, _)) = plan.obj_arr_to_soa.get(local) {
                    *stmt = Stmt::expr(Expr {
                        ty: ValType::None,
                        fx: Effects::WRITE_MEM,
                        kind: ExprKind::SoaReset { soa: soa_id },
                    });
                    continue;
                }
                if let Some(&soa_id) = plan.num_arr_to_soa.get(local) {
                    *stmt = Stmt::expr(Expr {
                        ty: ValType::None,
                        fx: Effects::WRITE_MEM,
                        kind: ExprKind::SoaReset { soa: soa_id },
                    });
                    continue;
                }
                if plan.elem_to_soa.contains_key(local)
                    && let ExprKind::ElemGet { index, .. } = &mut value.kind
                {
                    rewrite_expr(index, strings, plan);
                    *value = to_i32_expr((**index).clone());
                    continue;
                }
                rewrite_expr(value, strings, plan);
            }
            StmtKind::Expr(e) => {
                if let ExprKind::ArrayPush1 { array, value, .. } = &mut e.kind
                    && let ExprKind::Local(arr_lid) = array.kind
                {
                    if let Some(&(soa_id, _)) = plan.obj_arr_to_soa.get(&arr_lid)
                        && let ExprKind::NewObj { values, .. } = &mut value.kind
                    {
                        let mut fields = Vec::with_capacity(values.len());
                        for mut v in std::mem::take(values) {
                            rewrite_expr(&mut v, strings, plan);
                            fields.push(unbox_to_f64_expr(v));
                        }
                        *e = Expr {
                            ty: ValType::I32,
                            fx: Effects::WRITE_MEM,
                            kind: ExprKind::SoaPush {
                                soa: soa_id,
                                fields,
                            },
                        };
                        continue;
                    }
                    if let Some(&soa_id) = plan.num_arr_to_soa.get(&arr_lid) {
                        let mut v = (**value).clone();
                        rewrite_expr(&mut v, strings, plan);
                        *e = Expr {
                            ty: ValType::I32,
                            fx: Effects::WRITE_MEM,
                            kind: ExprKind::SoaPush {
                                soa: soa_id,
                                fields: vec![unbox_to_f64_expr(v)],
                            },
                        };
                        continue;
                    }
                }
                rewrite_expr(e, strings, plan);
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                if let (ExprKind::Local(arr_lid), PropKey::Computed(k)) = (&object.kind, &mut *key)
                    && let Some(&soa_id) = plan.num_arr_to_soa.get(arr_lid)
                {
                    let mut idx = (**k).clone();
                    let mut val = value.clone();
                    rewrite_expr(&mut idx, strings, plan);
                    rewrite_expr(&mut val, strings, plan);
                    let fval = unbox_to_f64_expr(val);
                    *stmt = Stmt {
                        fx: Effects::WRITE_MEM | fval.fx,
                        kind: StmtKind::SoaSet {
                            soa: soa_id,
                            index: to_i32_expr(idx),
                            field: 0,
                            value: fval,
                        },
                    };
                    continue;
                }
                if let (ExprKind::Local(obj_lid), PropKey::Named(sid)) = (&object.kind, &*key)
                    && let Some((soa_id, fmap)) = plan.elem_to_soa.get(obj_lid)
                    && let Some(&field) = fmap.get(sid)
                {
                    let mut val = value.clone();
                    rewrite_expr(&mut val, strings, plan);
                    let fval = unbox_to_f64_expr(val);
                    *stmt = Stmt {
                        fx: Effects::WRITE_MEM | fval.fx,
                        kind: StmtKind::SoaSet {
                            soa: *soa_id,
                            index: Expr::local(*obj_lid, ValType::I32),
                            field,
                            value: fval,
                        },
                    };
                    continue;
                }
                rewrite_expr(object, strings, plan);
                if let PropKey::Computed(k) = key {
                    rewrite_expr(k, strings, plan);
                }
                rewrite_expr(value, strings, plan);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                if let ExprKind::Local(arr_lid) = container.kind
                    && let Some(&soa_id) = plan.num_arr_to_soa.get(&arr_lid)
                {
                    let mut idx = index.clone();
                    let mut val = value.clone();
                    rewrite_expr(&mut idx, strings, plan);
                    rewrite_expr(&mut val, strings, plan);
                    let fval = unbox_to_f64_expr(val);
                    *stmt = Stmt {
                        fx: Effects::WRITE_MEM | fval.fx,
                        kind: StmtKind::SoaSet {
                            soa: soa_id,
                            index: to_i32_expr(idx),
                            field: 0,
                            value: fval,
                        },
                    };
                    continue;
                }
                rewrite_expr(container, strings, plan);
                rewrite_expr(index, strings, plan);
                rewrite_expr(value, strings, plan);
            }
            StmtKind::AssignGlobal { value, .. }
            | StmtKind::AssignUpvalue { value, .. }
            | StmtKind::Throw { value, .. } => rewrite_expr(value, strings, plan),
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    rewrite_expr(v, strings, plan);
                }
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
            StmtKind::Block { body, .. } => rewrite_stmts(body, strings, plan),
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                rewrite_expr(cond, strings, plan);
                rewrite_stmts(then_body, strings, plan);
                if let Some(eb) = else_body {
                    rewrite_stmts(eb, strings, plan);
                }
            }
            StmtKind::Loop {
                cond, body, update, ..
            } => {
                if let Some(c) = cond {
                    rewrite_expr(c, strings, plan);
                }
                rewrite_stmts(body, strings, plan);
                if let Some(u) = update {
                    rewrite_stmts(u, strings, plan);
                }
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                rewrite_expr(subject, strings, plan);
                for c in cases {
                    rewrite_expr(&mut c.test, strings, plan);
                    rewrite_stmts(&mut c.body, strings, plan);
                }
                if let Some(def) = default_body {
                    rewrite_stmts(def, strings, plan);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                rewrite_stmts(try_body, strings, plan);
                if let Some(cb) = catch_body {
                    rewrite_stmts(cb, strings, plan);
                }
                if let Some(fb) = finally_body {
                    rewrite_stmts(fb, strings, plan);
                }
            }
            StmtKind::SoaSet { index, value, .. } => {
                rewrite_expr(index, strings, plan);
                rewrite_expr(value, strings, plan);
            }
            StmtKind::Suspend { value, .. } => {
                rewrite_expr(value, strings, plan);
            }
        }
    }
}

fn rewrite_expr(expr: &mut Expr, strings: &[String], plan: &SoaPlan) {
    if let ExprKind::PropGet {
        object,
        key: PropKey::Named(sid),
        ..
    } = &mut expr.kind
    {
        if let ExprKind::ElemGet {
            container, index, ..
        } = &mut object.kind
            && let ExprKind::Local(arr_lid) = container.kind
            && let Some((soa_id, fmap)) = plan.obj_arr_to_soa.get(&arr_lid)
            && let Some(&field) = fmap.get(sid)
        {
            rewrite_expr(index, strings, plan);
            let idx = to_i32_expr((**index).clone());
            expr.ty = ValType::F64;
            expr.fx = Effects::READ_MEM;
            expr.kind = ExprKind::SoaGet {
                soa: *soa_id,
                index: Box::new(idx),
                field,
            };
            return;
        }
        if let ExprKind::Local(lid) = object.kind {
            if let Some((soa_id, fmap)) = plan.elem_to_soa.get(&lid)
                && let Some(&field) = fmap.get(sid)
            {
                expr.ty = ValType::F64;
                expr.fx = Effects::READ_MEM;
                expr.kind = ExprKind::SoaGet {
                    soa: *soa_id,
                    index: Box::new(Expr::local(lid, ValType::I32)),
                    field,
                };
                return;
            }
            if strings.get(sid.0 as usize).map(String::as_str) == Some("length") {
                if let Some(&(soa_id, _)) = plan.obj_arr_to_soa.get(&lid) {
                    expr.ty = ValType::I32;
                    expr.fx = Effects::READ_MEM;
                    expr.kind = ExprKind::SoaLen { soa: soa_id };
                    return;
                }
                if let Some(&soa_id) = plan.num_arr_to_soa.get(&lid) {
                    expr.ty = ValType::I32;
                    expr.fx = Effects::READ_MEM;
                    expr.kind = ExprKind::SoaLen { soa: soa_id };
                    return;
                }
            }
        }
    }

    if let ExprKind::LenGet { container } = &expr.kind
        && let ExprKind::Local(lid) = container.kind
    {
        if let Some(&(soa_id, _)) = plan.obj_arr_to_soa.get(&lid) {
            expr.ty = ValType::I32;
            expr.fx = Effects::READ_MEM;
            expr.kind = ExprKind::SoaLen { soa: soa_id };
            return;
        }
        if let Some(&soa_id) = plan.num_arr_to_soa.get(&lid) {
            expr.ty = ValType::I32;
            expr.fx = Effects::READ_MEM;
            expr.kind = ExprKind::SoaLen { soa: soa_id };
            return;
        }
    }

    if let ExprKind::PropGet {
        object,
        key: PropKey::Computed(k),
        ..
    } = &mut expr.kind
        && let ExprKind::Local(arr_lid) = object.kind
        && let Some(&soa_id) = plan.num_arr_to_soa.get(&arr_lid)
    {
        rewrite_expr(k, strings, plan);
        let idx = to_i32_expr((**k).clone());
        expr.ty = ValType::F64;
        expr.fx = Effects::READ_MEM;
        expr.kind = ExprKind::SoaGet {
            soa: soa_id,
            index: Box::new(idx),
            field: 0,
        };
        return;
    }

    if let ExprKind::ElemGet {
        container, index, ..
    } = &mut expr.kind
        && let ExprKind::Local(arr_lid) = container.kind
        && let Some(&soa_id) = plan.num_arr_to_soa.get(&arr_lid)
    {
        rewrite_expr(index, strings, plan);
        let idx = to_i32_expr((**index).clone());
        expr.ty = ValType::F64;
        expr.fx = Effects::READ_MEM;
        expr.kind = ExprKind::SoaGet {
            soa: soa_id,
            index: Box::new(idx),
            field: 0,
        };
        return;
    }

    match &mut expr.kind {
        ExprKind::Const(_)
        | ExprKind::Local(_)
        | ExprKind::This
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::SoaReset { .. }
        | ExprKind::SoaLen { .. } => {}
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::LenGet { container: arg }
        | ExprKind::NewTypedArray { arg, .. }
        | ExprKind::NumStrLen { value: arg, .. }
        | ExprKind::SoaGet { index: arg, .. } => rewrite_expr(arg, strings, plan),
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
            rewrite_expr(lhs, strings, plan);
            rewrite_expr(rhs, strings, plan);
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
            rewrite_expr(cond, strings, plan);
            rewrite_expr(then_expr, strings, plan);
            rewrite_expr(else_expr, strings, plan);
        }
        ExprKind::PropGet { object, key, .. } => {
            rewrite_expr(object, strings, plan);
            if let PropKey::Computed(k) = key {
                rewrite_expr(k, strings, plan);
            }
        }
        ExprKind::CallDirect { args, .. }
        | ExprKind::CallAbi { args, .. }
        | ExprKind::NewObj { values: args, .. }
        | ExprKind::NewArray { elements: args, .. }
        | ExprKind::MakeClosure { captures: args, .. }
        | ExprKind::SoaPush { fields: args, .. } => {
            for a in args {
                rewrite_expr(a, strings, plan);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            rewrite_expr(callee, strings, plan);
            if let Some(t) = this_arg {
                rewrite_expr(t, strings, plan);
            }
            for a in args {
                rewrite_expr(a, strings, plan);
            }
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            rewrite_expr(array, strings, plan);
            for c in captures {
                rewrite_expr(c, strings, plan);
            }
            if let Some(i) = init {
                rewrite_expr(i, strings, plan);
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
            rewrite_expr(array, strings, plan);
            for c in filter_caps
                .iter_mut()
                .chain(map_caps.iter_mut())
                .chain(reduce_caps.iter_mut())
            {
                rewrite_expr(c, strings, plan);
            }
            rewrite_expr(init, strings, plan);
        }
        ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => {
            rewrite_expr(array, strings, plan);
            for c in filter_caps {
                rewrite_expr(c, strings, plan);
            }
        }
    }
}
