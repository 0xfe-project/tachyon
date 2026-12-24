//! Recognizes builtin method call fast paths in the mid-end:
//! - `str.charCodeAt(idx)` -> `ExprKind::StrCharCodeAt`
//! - `arr.push(val)` -> `ExprKind::ArrayPush1`
//! - `arr.filter/map/reduce/forEach(inline_closure[, init])` -> `ExprKind::ArrayHoCall`
//!
//! Keeping this recognition in `opt` ensures every backend (C11, NJVM, etc.)
//! receives explicit IR nodes instead of duplicating AST/method-name matching.

use crate::ir::{ArrayHoMethod, Expr, ExprKind, PropKey, RawScalarKind, Stmt, StmtKind};
use crate::module::{AotModule, FunctionLowering};

pub fn run(module: &mut AotModule) {
    let strings = module.strings.clone();
    let compiled_flags: Vec<bool> = module.functions.iter().map(|f| f.is_compiled()).collect();
    for func in &mut module.functions {
        let FunctionLowering::Compiled { body, .. } = &mut func.lowering else {
            continue;
        };
        rewrite_stmts(body, &strings, &compiled_flags);
    }
}

fn rewrite_stmts(stmts: &mut [Stmt], strings: &[String], compiled: &[bool]) {
    for stmt in stmts {
        rewrite_stmt(stmt, strings, compiled);
    }
}

fn rewrite_stmt(stmt: &mut Stmt, strings: &[String], compiled: &[bool]) {
    match &mut stmt.kind {
        StmtKind::Expr(e)
        | StmtKind::AssignLocal { value: e, .. }
        | StmtKind::AssignGlobal { value: e, .. }
        | StmtKind::AssignUpvalue { value: e, .. }
        | StmtKind::Throw { value: e, .. } => rewrite_expr(e, strings, compiled),
        StmtKind::SoaSet { index, value, .. } => {
            rewrite_expr(index, strings, compiled);
            rewrite_expr(value, strings, compiled);
        }
        StmtKind::PropSet {
            object, key, value, ..
        } => {
            rewrite_expr(object, strings, compiled);
            if let PropKey::Computed(k) = key {
                rewrite_expr(k, strings, compiled);
            }
            rewrite_expr(value, strings, compiled);
        }
        StmtKind::ElemSet {
            container,
            index,
            value,
            ..
        } => {
            rewrite_expr(container, strings, compiled);
            rewrite_expr(index, strings, compiled);
            rewrite_expr(value, strings, compiled);
        }
        StmtKind::Block { body, .. } => rewrite_stmts(body, strings, compiled),
        StmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            rewrite_expr(cond, strings, compiled);
            rewrite_stmts(then_body, strings, compiled);
            if let Some(eb) = else_body {
                rewrite_stmts(eb, strings, compiled);
            }
        }
        StmtKind::Loop {
            cond, update, body, ..
        } => {
            if let Some(c) = cond {
                rewrite_expr(c, strings, compiled);
            }
            rewrite_stmts(body, strings, compiled);
            if let Some(u) = update {
                rewrite_stmts(u, strings, compiled);
            }
        }
        StmtKind::Switch {
            subject,
            cases,
            default_body,
            ..
        } => {
            rewrite_expr(subject, strings, compiled);
            for c in cases {
                rewrite_expr(&mut c.test, strings, compiled);
                rewrite_stmts(&mut c.body, strings, compiled);
            }
            if let Some(def) = default_body {
                rewrite_stmts(def, strings, compiled);
            }
        }
        StmtKind::Try {
            try_body,
            catch_body,
            finally_body,
            ..
        } => {
            rewrite_stmts(try_body, strings, compiled);
            if let Some(cb) = catch_body {
                rewrite_stmts(cb, strings, compiled);
            }
            if let Some(fb) = finally_body {
                rewrite_stmts(fb, strings, compiled);
            }
        }
        StmtKind::Return { value } => {
            if let Some(v) = value {
                rewrite_expr(v, strings, compiled);
            }
        }
        StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
    }
}

fn rewrite_expr(expr: &mut Expr, strings: &[String], compiled: &[bool]) {
    // Bottom-up: rewrite children first so nested chains like arr.filter(...).map(...) match too.
    match &mut expr.kind {
        ExprKind::Const(_)
        | ExprKind::Local(_)
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::This => return,
        ExprKind::Binary { lhs, rhs, .. } => {
            rewrite_expr(lhs, strings, compiled);
            rewrite_expr(rhs, strings, compiled);
            return;
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. } => {
            rewrite_expr(arg, strings, compiled);
            return;
        }
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            rewrite_expr(cond, strings, compiled);
            rewrite_expr(then_expr, strings, compiled);
            rewrite_expr(else_expr, strings, compiled);
            return;
        }
        ExprKind::NewObj { values, .. } => {
            for v in values {
                rewrite_expr(v, strings, compiled);
            }
            return;
        }
        ExprKind::NewArray { elements, .. } => {
            for e in elements {
                rewrite_expr(e, strings, compiled);
            }
            return;
        }
        ExprKind::PropGet { object, key, .. } => {
            rewrite_expr(object, strings, compiled);
            if let PropKey::Computed(k) = key {
                rewrite_expr(k, strings, compiled);
            }
            // Fuse `arr.filter(cb).length` -> `ArrayFilterLen` (zero intermediate array) for 0-capture filter.
            if let PropKey::Named(sid) = key
                && strings.get(sid.0 as usize).map(String::as_str) == Some("length")
                && let ExprKind::ArrayHoCall {
                    array,
                    method: ArrayHoMethod::Filter,
                    callback,
                    captures,
                    safepoint,
                    ..
                } = &object.kind
                && captures.is_empty()
            {
                expr.kind = ExprKind::ArrayFilterLen {
                    array: array.clone(),
                    filter_cb: *callback,
                    filter_caps: captures.clone(),
                    safepoint: *safepoint,
                };
            }
            return;
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            rewrite_expr(container, strings, compiled);
            rewrite_expr(index, strings, compiled);
            return;
        }
        ExprKind::LenGet { container } => {
            rewrite_expr(container, strings, compiled);
            if let ExprKind::ArrayHoCall {
                array,
                method: ArrayHoMethod::Filter,
                callback,
                captures,
                safepoint,
                ..
            } = &container.kind
            {
                expr.kind = ExprKind::ArrayFilterLen {
                    array: array.clone(),
                    filter_cb: *callback,
                    filter_caps: captures.clone(),
                    safepoint: *safepoint,
                };
            }
            return;
        }
        ExprKind::CallDirect { args, .. } | ExprKind::CallAbi { args, .. } => {
            for a in args {
                rewrite_expr(a, strings, compiled);
            }
            return;
        }
        ExprKind::MakeClosure { captures, .. } => {
            for c in captures {
                rewrite_expr(c, strings, compiled);
            }
            return;
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            rewrite_expr(array, strings, compiled);
            for c in captures {
                rewrite_expr(c, strings, compiled);
            }
            if let Some(i) = init {
                rewrite_expr(i, strings, compiled);
            }
            return;
        }
        ExprKind::ArrayPush1 { array, value, .. } => {
            rewrite_expr(array, strings, compiled);
            rewrite_expr(value, strings, compiled);
            return;
        }
        ExprKind::StrCharCodeAt { string, index, .. } => {
            rewrite_expr(string, strings, compiled);
            rewrite_expr(index, strings, compiled);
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
            rewrite_expr(array, strings, compiled);
            for c in filter_caps {
                rewrite_expr(c, strings, compiled);
            }
            for c in map_caps {
                rewrite_expr(c, strings, compiled);
            }
            for c in reduce_caps {
                rewrite_expr(c, strings, compiled);
            }
            rewrite_expr(init, strings, compiled);
            return;
        }
        ExprKind::ArrayFilterLen {
            array, filter_caps, ..
        } => {
            rewrite_expr(array, strings, compiled);
            for c in filter_caps {
                rewrite_expr(c, strings, compiled);
            }
            return;
        }
        ExprKind::RawMemLoad { ptr, offset, .. } => {
            rewrite_expr(ptr, strings, compiled);
            rewrite_expr(offset, strings, compiled);
            return;
        }
        ExprKind::RawMemStore {
            ptr, offset, value, ..
        } => {
            rewrite_expr(ptr, strings, compiled);
            rewrite_expr(offset, strings, compiled);
            rewrite_expr(value, strings, compiled);
            return;
        }
        ExprKind::NumStrLen { value, .. } => {
            rewrite_expr(value, strings, compiled);
            return;
        }
        ExprKind::NumStrCharCodeAt { value, index, .. } => {
            rewrite_expr(value, strings, compiled);
            rewrite_expr(index, strings, compiled);
            return;
        }
        ExprKind::SoaPush { fields, .. } => {
            for f in fields {
                rewrite_expr(f, strings, compiled);
            }
            return;
        }
        ExprKind::SoaGet { index, .. } => {
            rewrite_expr(index, strings, compiled);
            return;
        }
        ExprKind::SoaReset { .. } | ExprKind::SoaLen { .. } => return,
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            rewrite_expr(callee, strings, compiled);
            if let Some(t) = this_arg {
                rewrite_expr(t, strings, compiled);
            }
            for a in args {
                rewrite_expr(a, strings, compiled);
            }
        }
    }

    // Match CallDynamic patterns.
    let new_kind = match &expr.kind {
        ExprKind::CallDynamic {
            callee,
            this_arg: Some(this_expr),
            args,
            is_new: false,
            safepoint,
        } => {
            if let ExprKind::PropGet {
                object,
                key: PropKey::Named(sid),
                ..
            } = &callee.kind
                && object.as_ref() == this_expr.as_ref()
                && let Some(method_name) = strings.get(sid.0 as usize).map(String::as_str)
            {
                if let ExprKind::GlobalGet { name: recv_sid } = object.kind
                    && strings.get(recv_sid.0 as usize).map(String::as_str) == Some("tachyonUnsafe")
                {
                    let read_kind = match method_name {
                        "readI8" => Some(RawScalarKind::I8),
                        "readU8" => Some(RawScalarKind::U8),
                        "readI16" => Some(RawScalarKind::I16),
                        "readU16" => Some(RawScalarKind::U16),
                        "readI32" => Some(RawScalarKind::I32),
                        "readU32" => Some(RawScalarKind::U32),
                        "readI64" => Some(RawScalarKind::I64),
                        "readU64" => Some(RawScalarKind::U64),
                        "readF32" => Some(RawScalarKind::F32),
                        "readF64" => Some(RawScalarKind::F64),
                        "readBool" => Some(RawScalarKind::Bool),
                        "readPtr" => Some(RawScalarKind::Ptr),
                        _ => None,
                    };
                    if let Some(kind) = read_kind && args.len() == 2 {
                        Some(ExprKind::RawMemLoad {
                            ptr: Box::new(args[0].clone()),
                            offset: Box::new(args[1].clone()),
                            kind,
                        })
                    } else {
                        let write_kind = match method_name {
                            "writeI8" => Some(RawScalarKind::I8),
                            "writeU8" => Some(RawScalarKind::U8),
                            "writeI16" => Some(RawScalarKind::I16),
                            "writeU16" => Some(RawScalarKind::U16),
                            "writeI32" => Some(RawScalarKind::I32),
                            "writeU32" => Some(RawScalarKind::U32),
                            "writeI64" => Some(RawScalarKind::I64),
                            "writeU64" => Some(RawScalarKind::U64),
                            "writeF32" => Some(RawScalarKind::F32),
                            "writeF64" => Some(RawScalarKind::F64),
                            "writeBool" => Some(RawScalarKind::Bool),
                            "writePtr" => Some(RawScalarKind::Ptr),
                            _ => None,
                        };
                        if let Some(kind) = write_kind && args.len() == 3 {
                            Some(ExprKind::RawMemStore {
                                ptr: Box::new(args[0].clone()),
                                offset: Box::new(args[1].clone()),
                                value: Box::new(args[2].clone()),
                                kind,
                            })
                        } else {
                            None
                        }
                    }
                } else if method_name == "charCodeAt" && args.len() == 1 {
                    Some(ExprKind::StrCharCodeAt {
                        string: this_expr.clone(),
                        index: Box::new(args[0].clone()),
                        safepoint: *safepoint,
                    })
                } else if method_name == "push" && args.len() == 1 {
                    Some(ExprKind::ArrayPush1 {
                        array: this_expr.clone(),
                        value: Box::new(args[0].clone()),
                        safepoint: *safepoint,
                    })
                } else if let Some(method) = match (method_name, args.len()) {
                    ("filter", 1) => Some(ArrayHoMethod::Filter),
                    ("map", 1) => Some(ArrayHoMethod::Map),
                    ("reduce", 2) => Some(ArrayHoMethod::Reduce),
                    ("forEach", 1) => Some(ArrayHoMethod::ForEach),
                    _ => None,
                } && (!method.is_reduce()
                    || matches!(&args[1].kind, ExprKind::Const(_) | ExprKind::Local(_))
                    || matches!(
                        &args[1].kind,
                        ExprKind::Convert { arg, .. } if matches!(arg.kind, ExprKind::Const(_))
                    ))
                    && let ExprKind::MakeClosure {
                        func: cb_fn_id,
                        captures,
                        ..
                    } = &args[0].kind
                    && compiled.get(cb_fn_id.0 as usize).copied().unwrap_or(false)
                {
                    Some(ExprKind::ArrayHoCall {
                        array: this_expr.clone(),
                        method,
                        method_name: *sid,
                        callback: *cb_fn_id,
                        captures: captures.clone(),
                        init: if method.is_reduce() {
                            Some(Box::new(args[1].clone()))
                        } else {
                            None
                        },
                        safepoint: *safepoint,
                    })
                } else {
                    None
                }
            } else {
                None
            }
        }
        _ => None,
    };

    if let Some(kind) = new_kind {
        match &kind {
            ExprKind::RawMemLoad { kind: rk, .. } => {
                expr.ty = rk.val_type();
                expr.fx = crate::ir::Effects::READ_MEM;
            }
            ExprKind::RawMemStore { .. } => {
                expr.ty = crate::ir::ValType::None;
                expr.fx = crate::ir::Effects::WRITE_MEM;
            }
            _ => {}
        }
        expr.kind = kind;
    }

    // Fuse `arr.filter(f).map(m).reduce(r, init)` -> `ArrayFilterMapReduce` (zero intermediate arrays).
    if let ExprKind::ArrayHoCall {
        array: map_call,
        method: ArrayHoMethod::Reduce,
        callback: reduce_cb,
        captures: reduce_caps,
        init: Some(init),
        safepoint,
        ..
    } = &expr.kind
        && let ExprKind::ArrayHoCall {
            array: filter_call,
            method: ArrayHoMethod::Map,
            callback: map_cb,
            captures: map_caps,
            ..
        } = &map_call.kind
        && let ExprKind::ArrayHoCall {
            array: root_arr,
            method: ArrayHoMethod::Filter,
            callback: filter_cb,
            captures: filter_caps,
            ..
        } = &filter_call.kind
        && filter_caps.is_empty()
        && map_caps.is_empty()
        && reduce_caps.is_empty()
    {
        expr.kind = ExprKind::ArrayFilterMapReduce {
            array: root_arr.clone(),
            filter_cb: *filter_cb,
            filter_caps: filter_caps.clone(),
            map_cb: *map_cb,
            map_caps: map_caps.clone(),
            reduce_cb: *reduce_cb,
            reduce_caps: reduce_caps.clone(),
            init: init.clone(),
            safepoint: *safepoint,
        };
    }
}
