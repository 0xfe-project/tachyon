//! General integer range analysis and `F64 -> I32` shadow arithmetic promotion (`int_arith`).
//!
//! Extends `int_loop` beyond simple `i++` counters by computing conservative
//! `[min, max]` integer intervals (in `i64`) across all assignments of each
//! non-parameter `ValType::F64` local. When every assignment to a local is
//! proven to produce an exact integer strictly within `[i32::MIN, i32::MAX]`
//! (with no `-0.0`, NaN, or fractional part) and the local is not modified in
//! an unbounded loop cycle, promotes the local from `ValType::F64` to
//! `ValType::I32` and rewrites its safe arithmetic and comparisons to `I32`.

use std::collections::{HashMap, HashSet};

use crate::ir::{
    BinOp, ConstLit, ConvertOp, Expr, ExprKind, LocalId, PropKey, Stmt, StmtKind, UnOp, ValType,
};
use crate::module::{AotFunction, AotModule, FunctionLowering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IntRange {
    min: i64,
    max: i64,
}

impl IntRange {
    const I32_FULL: Self = Self {
        min: i32::MIN as i64,
        max: i32::MAX as i64,
    };

    #[inline]
    fn point(v: i64) -> Self {
        Self { min: v, max: v }
    }

    #[inline]
    fn join(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[inline]
    fn fits_i32(self) -> bool {
        self.min >= i32::MIN as i64 && self.max <= i32::MAX as i64
    }

    #[inline]
    fn add(self, other: Self) -> Option<Self> {
        Some(Self {
            min: self.min.checked_add(other.min)?,
            max: self.max.checked_add(other.max)?,
        })
    }

    #[inline]
    fn sub(self, other: Self) -> Option<Self> {
        Some(Self {
            min: self.min.checked_sub(other.max)?,
            max: self.max.checked_sub(other.min)?,
        })
    }

    #[inline]
    fn mul(self, other: Self) -> Option<Self> {
        let products = [
            self.min.checked_mul(other.min)?,
            self.min.checked_mul(other.max)?,
            self.max.checked_mul(other.min)?,
            self.max.checked_mul(other.max)?,
        ];
        let min = *products.iter().min()?;
        let max = *products.iter().max()?;
        Some(Self { min, max })
    }
}

pub fn run(module: &mut AotModule) {
    for func in &mut module.functions {
        promote_in_function(func);
    }
}

fn promote_in_function(func: &mut AotFunction) {
    let FunctionLowering::Compiled { body, .. } = &mut func.lowering else {
        return;
    };

    // Collect locals assigned inside loops so we don't naively assume a
    // self-referential loop accumulator stays bounded without a loop bound.
    let mut loop_assigned: HashSet<LocalId> = HashSet::new();
    collect_loop_assigned(body, false, &mut loop_assigned);

    // Seed known ranges for existing I32 locals.
    let mut ranges: HashMap<LocalId, IntRange> = HashMap::new();
    for (idx, decl) in func.locals.iter().enumerate() {
        if decl.ty == ValType::I32 {
            ranges.insert(LocalId(idx as u32), IntRange::I32_FULL);
        }
    }

    // Fixed-point interval propagation for F64 locals.
    let mut promoted: HashSet<LocalId> = HashSet::new();
    for _ in 0..6 {
        let mut changed = false;
        let mut assign_ranges: HashMap<LocalId, Option<IntRange>> = HashMap::new();
        collect_assign_ranges(body, &ranges, &loop_assigned, &mut assign_ranges);

        for (lid, maybe_range) in assign_ranges {
            let decl = &func.locals[lid.0 as usize];
            if decl.is_param || decl.ty != ValType::F64 || promoted.contains(&lid) {
                continue;
            }
            if let Some(r) = maybe_range
                && r.fits_i32()
            {
                ranges.insert(lid, r);
                promoted.insert(lid);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    if promoted.is_empty() {
        return;
    }

    for &lid in &promoted {
        func.locals[lid.0 as usize].ty = ValType::I32;
    }
    rewrite_stmts(body, &promoted);
}

fn collect_loop_assigned(stmts: &[Stmt], in_loop: bool, out: &mut HashSet<LocalId>) {
    for stmt in stmts {
        match &stmt.kind {
            StmtKind::AssignLocal { local, .. } => {
                if in_loop {
                    out.insert(*local);
                }
            }
            StmtKind::Block { body: b, .. } => collect_loop_assigned(b, in_loop, out),
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_loop_assigned(then_body, in_loop, out);
                if let Some(eb) = else_body {
                    collect_loop_assigned(eb, in_loop, out);
                }
            }
            StmtKind::Loop { update, body, .. } => {
                if let Some(u) = update {
                    collect_loop_assigned(u, true, out);
                }
                collect_loop_assigned(body, true, out);
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    collect_loop_assigned(&c.body, in_loop, out);
                }
                if let Some(d) = default_body {
                    collect_loop_assigned(d, in_loop, out);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                collect_loop_assigned(try_body, in_loop, out);
                if let Some(cb) = catch_body {
                    collect_loop_assigned(cb, in_loop, out);
                }
                if let Some(fb) = finally_body {
                    collect_loop_assigned(fb, in_loop, out);
                }
            }
            _ => {}
        }
    }
}

fn collect_assign_ranges(
    stmts: &[Stmt],
    known: &HashMap<LocalId, IntRange>,
    loop_assigned: &HashSet<LocalId>,
    out: &mut HashMap<LocalId, Option<IntRange>>,
) {
    for stmt in stmts {
        match &stmt.kind {
            StmtKind::AssignLocal { local, value } => {
                // If assigned in a loop and depends on itself, skip unless it's a bitwise op
                // whose result is always i32 regardless of iteration count.
                let r = if loop_assigned.contains(local) && expr_uses_local(value, *local) {
                    eval_bitwise_only_range(value)
                } else {
                    eval_expr_range(value, known)
                };
                match out.get_mut(local) {
                    None => {
                        out.insert(*local, r);
                    }
                    Some(slot) => {
                        *slot = match (*slot, r) {
                            (Some(a), Some(b)) => Some(a.join(b)),
                            _ => None,
                        };
                    }
                }
            }
            StmtKind::Block { body: b, .. } => collect_assign_ranges(b, known, loop_assigned, out),
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_assign_ranges(then_body, known, loop_assigned, out);
                if let Some(eb) = else_body {
                    collect_assign_ranges(eb, known, loop_assigned, out);
                }
            }
            StmtKind::Loop { update, body, .. } => {
                if let Some(u) = update {
                    collect_assign_ranges(u, known, loop_assigned, out);
                }
                collect_assign_ranges(body, known, loop_assigned, out);
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    collect_assign_ranges(&c.body, known, loop_assigned, out);
                }
                if let Some(d) = default_body {
                    collect_assign_ranges(d, known, loop_assigned, out);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                collect_assign_ranges(try_body, known, loop_assigned, out);
                if let Some(cb) = catch_body {
                    collect_assign_ranges(cb, known, loop_assigned, out);
                }
                if let Some(fb) = finally_body {
                    collect_assign_ranges(fb, known, loop_assigned, out);
                }
            }
            _ => {}
        }
    }
}

fn eval_bitwise_only_range(expr: &Expr) -> Option<IntRange> {
    match &expr.kind {
        ExprKind::Convert {
            op: ConvertOp::I32ToF64 | ConvertOp::F64ToI32,
            arg,
        } => eval_bitwise_only_range(arg),
        ExprKind::Binary {
            op: BinOp::BitOr | BinOp::BitAnd | BinOp::BitXor | BinOp::Shl | BinOp::Shr,
            ..
        } => Some(IntRange::I32_FULL),
        ExprKind::Unary {
            op: UnOp::BitNot, ..
        } => Some(IntRange::I32_FULL),
        _ => None,
    }
}

fn eval_expr_range(expr: &Expr, known: &HashMap<LocalId, IntRange>) -> Option<IntRange> {
    match &expr.kind {
        ExprKind::Const(ConstLit::I32(v)) => Some(IntRange::point(*v as i64)),
        ExprKind::Const(ConstLit::U32(v)) if *v <= i32::MAX as u32 => {
            Some(IntRange::point(*v as i64))
        }
        ExprKind::Const(ConstLit::F64(f))
            if f.is_finite()
                && !(*f == 0.0 && f.is_sign_negative())
                && *f >= f64::from(i32::MIN)
                && *f <= f64::from(i32::MAX)
                && f64::from(*f as i32) == *f =>
        {
            Some(IntRange::point((*f as i32) as i64))
        }
        ExprKind::Local(lid) => known.get(lid).copied(),
        ExprKind::Convert {
            op: ConvertOp::I32ToF64,
            arg,
        } => eval_expr_range(arg, known).or(Some(IntRange::I32_FULL)),
        ExprKind::Convert {
            op: ConvertOp::F64ToI32,
            ..
        } => Some(IntRange::I32_FULL),
        ExprKind::Binary {
            op: BinOp::BitOr | BinOp::BitAnd | BinOp::BitXor | BinOp::Shl | BinOp::Shr,
            ..
        } => Some(IntRange::I32_FULL),
        ExprKind::Unary {
            op: UnOp::BitNot, ..
        } => Some(IntRange::I32_FULL),
        ExprKind::Binary { op, lhs, rhs, .. } => {
            let l = eval_expr_range(lhs, known)?;
            let r = eval_expr_range(rhs, known)?;
            match op {
                BinOp::Add => l.add(r).filter(|x| x.fits_i32()),
                BinOp::Sub => l.sub(r).filter(|x| x.fits_i32()),
                BinOp::Mul => {
                    // Avoid -0.0: if either operand can be negative and the other can be 0,
                    // JS multiplication can produce -0.0.
                    let may_neg_zero = (l.min < 0 && r.min <= 0 && r.max >= 0)
                        || (r.min < 0 && l.min <= 0 && l.max >= 0);
                    if may_neg_zero {
                        None
                    } else {
                        l.mul(r).filter(|x| x.fits_i32())
                    }
                }
                _ => None,
            }
        }
        ExprKind::Select {
            then_expr,
            else_expr,
            ..
        } => {
            let a = eval_expr_range(then_expr, known)?;
            let b = eval_expr_range(else_expr, known)?;
            let j = a.join(b);
            j.fits_i32().then_some(j)
        }
        _ => None,
    }
}

fn expr_uses_local(expr: &Expr, target: LocalId) -> bool {
    match &expr.kind {
        ExprKind::Local(l) => *l == target,
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Logical { lhs, rhs, .. } => {
            expr_uses_local(lhs, target) || expr_uses_local(rhs, target)
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. } => expr_uses_local(arg, target),
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_uses_local(cond, target)
                || expr_uses_local(then_expr, target)
                || expr_uses_local(else_expr, target)
        }
        _ => false,
    }
}

fn try_as_i32_expr(expr: &mut Expr, promoted: &HashSet<LocalId>) -> bool {
    match &mut expr.kind {
        ExprKind::Const(ConstLit::I32(_)) => {
            expr.ty = ValType::I32;
            true
        }
        ExprKind::Const(ConstLit::F64(f))
            if f.is_finite()
                && !(*f == 0.0 && f.is_sign_negative())
                && *f >= f64::from(i32::MIN)
                && *f <= f64::from(i32::MAX)
                && f64::from(*f as i32) == *f =>
        {
            expr.kind = ExprKind::Const(ConstLit::I32(*f as i32));
            expr.ty = ValType::I32;
            true
        }
        ExprKind::Local(lid) if promoted.contains(lid) || expr.ty == ValType::I32 => {
            expr.ty = ValType::I32;
            true
        }
        ExprKind::Convert {
            op: ConvertOp::I32ToF64,
            arg,
        } => {
            rewrite_expr(arg, promoted);
            if arg.ty == ValType::I32 {
                *expr = (**arg).clone();
                true
            } else {
                false
            }
        }
        ExprKind::Binary {
            op: BinOp::BitOr | BinOp::BitAnd | BinOp::BitXor | BinOp::Shl | BinOp::Shr,
            lhs,
            rhs,
            ..
        } => {
            rewrite_expr(lhs, promoted);
            rewrite_expr(rhs, promoted);
            expr.ty = ValType::I32;
            true
        }
        ExprKind::Binary {
            op: BinOp::Add | BinOp::Sub | BinOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            let mut l_clone = (**lhs).clone();
            let mut r_clone = (**rhs).clone();
            if try_as_i32_expr(&mut l_clone, promoted) && try_as_i32_expr(&mut r_clone, promoted) {
                **lhs = l_clone;
                **rhs = r_clone;
                expr.ty = ValType::I32;
                true
            } else {
                false
            }
        }
        _ => false,
    }
}

fn rewrite_stmts(stmts: &mut [Stmt], promoted: &HashSet<LocalId>) {
    for stmt in stmts {
        match &mut stmt.kind {
            StmtKind::AssignLocal { local, value } => {
                if promoted.contains(local) {
                    if !try_as_i32_expr(value, promoted) {
                        rewrite_expr(value, promoted);
                        if value.ty != ValType::I32 {
                            let inner = value.clone();
                            *value = Expr::convert(ConvertOp::F64ToI32, inner);
                        }
                    }
                } else {
                    rewrite_expr(value, promoted);
                }
            }
            StmtKind::Expr(e)
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. }
            | StmtKind::Suspend { value: e, .. } => rewrite_expr(e, promoted),
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                rewrite_expr(object, promoted);
                if let PropKey::Computed(k) = key {
                    rewrite_expr(k, promoted);
                }
                rewrite_expr(value, promoted);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                rewrite_expr(container, promoted);
                rewrite_expr(index, promoted);
                rewrite_expr(value, promoted);
            }
            StmtKind::SoaSet { index, value, .. } => {
                rewrite_expr(index, promoted);
                rewrite_expr(value, promoted);
            }
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    rewrite_expr(v, promoted);
                }
            }
            StmtKind::Block { body: b, .. } => rewrite_stmts(b, promoted),
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                rewrite_expr(cond, promoted);
                rewrite_stmts(then_body, promoted);
                if let Some(eb) = else_body {
                    rewrite_stmts(eb, promoted);
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond {
                    rewrite_expr(c, promoted);
                }
                if let Some(u) = update {
                    rewrite_stmts(u, promoted);
                }
                rewrite_stmts(body, promoted);
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                rewrite_expr(subject, promoted);
                for c in cases {
                    rewrite_expr(&mut c.test, promoted);
                    rewrite_stmts(&mut c.body, promoted);
                }
                if let Some(d) = default_body {
                    rewrite_stmts(d, promoted);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                rewrite_stmts(try_body, promoted);
                if let Some(cb) = catch_body {
                    rewrite_stmts(cb, promoted);
                }
                if let Some(fb) = finally_body {
                    rewrite_stmts(fb, promoted);
                }
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
        }
    }
}

fn rewrite_expr(expr: &mut Expr, promoted: &HashSet<LocalId>) {
    // If an expression is a promoted local currently expecting F64, wrap in I32ToF64.
    if let ExprKind::Local(lid) = expr.kind
        && promoted.contains(&lid)
        && expr.ty == ValType::F64
    {
        let inner = Expr::local(lid, ValType::I32);
        *expr = Expr::convert(ConvertOp::I32ToF64, inner);
        return;
    }
    match &mut expr.kind {
        ExprKind::Const(_)
        | ExprKind::Local(_)
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::This => {}
        ExprKind::Convert {
            op: ConvertOp::F64ToI32,
            arg,
        } => {
            if let ExprKind::Local(lid) = arg.kind
                && promoted.contains(&lid)
            {
                *expr = Expr::local(lid, ValType::I32);
                return;
            }
            rewrite_expr(arg, promoted);
        }
        ExprKind::Convert { arg, .. } => rewrite_expr(arg, promoted),
        ExprKind::Binary { op, lhs, rhs, .. } => {
            // If both sides of a comparison are promoted/I32, compare directly in I32.
            if matches!(
                op,
                BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
            ) {
                let mut l = (**lhs).clone();
                let mut r = (**rhs).clone();
                if try_as_i32_expr(&mut l, promoted) && try_as_i32_expr(&mut r, promoted) {
                    **lhs = l;
                    **rhs = r;
                    return;
                }
            }
            rewrite_expr(lhs, promoted);
            rewrite_expr(rhs, promoted);
        }
        ExprKind::Logical { lhs, rhs, .. } => {
            rewrite_expr(lhs, promoted);
            rewrite_expr(rhs, promoted);
        }
        ExprKind::Unary { arg, .. } | ExprKind::NewTypedArray { arg, .. } => {
            rewrite_expr(arg, promoted);
        }
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            rewrite_expr(cond, promoted);
            rewrite_expr(then_expr, promoted);
            rewrite_expr(else_expr, promoted);
        }
        ExprKind::NewObj { values, .. } => {
            for v in values {
                rewrite_expr(v, promoted);
            }
        }
        ExprKind::NewArray { elements, .. } => {
            for e in elements {
                rewrite_expr(e, promoted);
            }
        }
        ExprKind::PropGet { object, key, .. } => {
            rewrite_expr(object, promoted);
            if let PropKey::Computed(k) = key {
                rewrite_expr(k, promoted);
            }
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            rewrite_expr(container, promoted);
            if let ExprKind::Local(lid) = index.kind
                && promoted.contains(&lid)
            {
                index.ty = ValType::I32;
                return;
            }
            rewrite_expr(index, promoted);
        }
        ExprKind::LenGet { container } => rewrite_expr(container, promoted),
        ExprKind::CallDirect { args, .. } | ExprKind::CallAbi { args, .. } => {
            for a in args {
                rewrite_expr(a, promoted);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            rewrite_expr(callee, promoted);
            if let Some(t) = this_arg {
                rewrite_expr(t, promoted);
            }
            for a in args {
                rewrite_expr(a, promoted);
            }
        }
        ExprKind::MakeClosure { captures, .. } => {
            for c in captures {
                rewrite_expr(c, promoted);
            }
        }
        ExprKind::ArrayHoCall {
            array,
            captures,
            init,
            ..
        } => {
            rewrite_expr(array, promoted);
            for c in captures {
                rewrite_expr(c, promoted);
            }
            if let Some(i) = init {
                rewrite_expr(i, promoted);
            }
        }
        ExprKind::ArrayPush1 { array, value, .. } => {
            rewrite_expr(array, promoted);
            rewrite_expr(value, promoted);
        }
        ExprKind::SoaGet { index, .. } => rewrite_expr(index, promoted),
        ExprKind::RawMemLoad { ptr, offset, .. } => {
            rewrite_expr(ptr, promoted);
            rewrite_expr(offset, promoted);
        }
        ExprKind::RawMemStore {
            ptr, offset, value, ..
        } => {
            rewrite_expr(ptr, promoted);
            rewrite_expr(offset, promoted);
            rewrite_expr(value, promoted);
        }
        _ => {}
    }
}
