//! General LICM, straight-line Redundant Load Elimination (`reuse_reads`),
//! and structured dataflow Bounds Check Elimination (BCE).
//!
//! 1. **LICM**: Hoists loop-invariant pure expressions (`Binary`/`Unary`/`Convert` on
//!    unmodified numeric locals, plus `LenGet` on unmodified containers when the loop
//!    has no `WRITE_MEM`/`CALL`) into pre-header locals before `While`/`For`/`DoWhile`.
//! 2. **RLE (`reuse_reads`)**: Within straight-line blocks, reuses previously loaded
//!    `PropGet { object: Local(o), key: Named(k) }` and `LenGet { container: Local(c) }`
//!    until an intervening `WRITE_MEM`, `CALL`, or reassignment of the base/cached local.
//! 3. **Structured BCE**: Propagates loop/branch bounds (`0 <= i < len`) into dominated
//!    blocks and folds redundant `i >= 0` / `i < len` checks to constants.

use std::collections::{HashMap, HashSet};

use crate::ir::{
    BinOp, ConstLit, Effects, Expr, ExprKind, LocalId, PropKey, Stmt, StmtKind, StringId, ValType,
};
use crate::module::{AotFunction, AotModule, FunctionLowering, LocalDecl};

pub fn run(module: &mut AotModule) {
    for func in &mut module.functions {
        opt_function(func);
    }
}

fn opt_function(func: &mut AotFunction) {
    let FunctionLowering::Compiled { body, .. } = &mut func.lowering else {
        return;
    };
    let mut locals = std::mem::take(&mut func.locals);
    licm_stmts(body, &mut locals);
    rle_stmts(body);
    let mut bounds = BoundsEnv::default();
    bce_stmts(body, &mut bounds);
    func.locals = locals;
}

// ============================================================================
// 1. General LICM
// ============================================================================

fn licm_stmts(stmts: &mut Vec<Stmt>, locals: &mut Vec<LocalDecl>) {
    let mut i = 0;
    while i < stmts.len() {
        match &mut stmts[i].kind {
            StmtKind::Block { body: b, .. } => {
                licm_stmts(b, locals);
                i += 1;
            }
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                licm_stmts(then_body, locals);
                if let Some(eb) = else_body {
                    licm_stmts(eb, locals);
                }
                i += 1;
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    licm_stmts(&mut c.body, locals);
                }
                if let Some(d) = default_body {
                    licm_stmts(d, locals);
                }
                i += 1;
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                licm_stmts(try_body, locals);
                if let Some(cb) = catch_body {
                    licm_stmts(cb, locals);
                }
                if let Some(fb) = finally_body {
                    licm_stmts(fb, locals);
                }
                i += 1;
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                licm_stmts(body, locals);
                let mut modified = HashSet::new();
                let mut has_mem_or_call = false;
                if let Some(c) = cond {
                    collect_loop_effects_expr(c, &mut modified, &mut has_mem_or_call);
                }
                if let Some(u) = update {
                    collect_loop_effects(u, &mut modified, &mut has_mem_or_call);
                }
                collect_loop_effects(body, &mut modified, &mut has_mem_or_call);
                let mut hoisted = Vec::new();
                if let Some(c) = cond {
                    hoist_in_expr(c, &modified, has_mem_or_call, locals, &mut hoisted);
                }
                hoist_in_stmts(body, &modified, has_mem_or_call, locals, &mut hoisted);
                if !hoisted.is_empty() {
                    let count = hoisted.len();
                    stmts.splice(i..i, hoisted);
                    i += count + 1;
                } else {
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }
}

fn collect_loop_effects(
    stmts: &[Stmt],
    modified: &mut HashSet<LocalId>,
    has_mem_or_call: &mut bool,
) {
    for stmt in stmts {
        match &stmt.kind {
            StmtKind::AssignLocal { local, value } => {
                modified.insert(*local);
                collect_loop_effects_expr(value, modified, has_mem_or_call);
            }
            StmtKind::Expr(e)
            | StmtKind::AssignGlobal { value: e, .. }
            | StmtKind::AssignUpvalue { value: e, .. }
            | StmtKind::Throw { value: e, .. }
            | StmtKind::Suspend { value: e, .. } => {
                if !matches!(stmt.kind, StmtKind::Expr(_)) {
                    *has_mem_or_call = true;
                }
                collect_loop_effects_expr(e, modified, has_mem_or_call);
            }
            StmtKind::PropSet { .. } | StmtKind::ElemSet { .. } | StmtKind::SoaSet { .. } => {
                *has_mem_or_call = true;
            }
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    collect_loop_effects_expr(v, modified, has_mem_or_call);
                }
            }
            StmtKind::Block { body: b, .. } => collect_loop_effects(b, modified, has_mem_or_call),
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_loop_effects_expr(cond, modified, has_mem_or_call);
                collect_loop_effects(then_body, modified, has_mem_or_call);
                if let Some(eb) = else_body {
                    collect_loop_effects(eb, modified, has_mem_or_call);
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond {
                    collect_loop_effects_expr(c, modified, has_mem_or_call);
                }
                if let Some(u) = update {
                    collect_loop_effects(u, modified, has_mem_or_call);
                }
                collect_loop_effects(body, modified, has_mem_or_call);
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                collect_loop_effects_expr(subject, modified, has_mem_or_call);
                for c in cases {
                    collect_loop_effects_expr(&c.test, modified, has_mem_or_call);
                    collect_loop_effects(&c.body, modified, has_mem_or_call);
                }
                if let Some(d) = default_body {
                    collect_loop_effects(d, modified, has_mem_or_call);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                *has_mem_or_call = true;
                collect_loop_effects(try_body, modified, has_mem_or_call);
                if let Some(cb) = catch_body {
                    collect_loop_effects(cb, modified, has_mem_or_call);
                }
                if let Some(fb) = finally_body {
                    collect_loop_effects(fb, modified, has_mem_or_call);
                }
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
        }
    }
}

fn collect_loop_effects_expr(
    expr: &Expr,
    _modified: &mut HashSet<LocalId>,
    has_mem_or_call: &mut bool,
) {
    if expr.fx.contains(Effects::WRITE_MEM) || expr.fx.contains(Effects::CALL) {
        *has_mem_or_call = true;
    }
}

fn is_hoistable_pure(expr: &Expr, modified: &HashSet<LocalId>, has_mem_or_call: bool) -> bool {
    if expr.ty == ValType::None || expr.ty == ValType::Ptr {
        return false;
    }
    if expr.fx.contains(Effects::CALL)
        || expr.fx.contains(Effects::WRITE_MEM)
        || expr.fx.contains(Effects::WRITE_LOCAL)
        || expr.fx.contains(Effects::READ_GLOBAL)
    {
        return false;
    }
    match &expr.kind {
        ExprKind::Const(_) => false, // already cheap
        ExprKind::Local(_) => false, // already a local
        ExprKind::LenGet { container } => {
            !has_mem_or_call
                && matches!(container.kind, ExprKind::Local(l) if !modified.contains(&l))
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            expr.ty.is_numeric()
                && is_invariant_operand(lhs, modified)
                && is_invariant_operand(rhs, modified)
                && (matches!(lhs.kind, ExprKind::Local(_))
                    || matches!(rhs.kind, ExprKind::Local(_)))
        }
        ExprKind::Unary { arg, .. } | ExprKind::Convert { arg, .. } => {
            expr.ty.is_numeric()
                && is_invariant_operand(arg, modified)
                && matches!(arg.kind, ExprKind::Local(_))
        }
        _ => false,
    }
}

fn is_invariant_operand(expr: &Expr, modified: &HashSet<LocalId>) -> bool {
    if expr.fx.contains(Effects::CALL)
        || expr.fx.contains(Effects::WRITE_MEM)
        || expr.fx.contains(Effects::WRITE_LOCAL)
        || expr.fx.contains(Effects::READ_GLOBAL)
    {
        return false;
    }
    match &expr.kind {
        ExprKind::Const(_) => true,
        ExprKind::Local(l) => !modified.contains(l),
        ExprKind::Binary { lhs, rhs, .. } => {
            expr.ty.is_numeric()
                && is_invariant_operand(lhs, modified)
                && is_invariant_operand(rhs, modified)
        }
        ExprKind::Unary { arg, .. } | ExprKind::Convert { arg, .. } => {
            expr.ty.is_numeric() && is_invariant_operand(arg, modified)
        }
        _ => false,
    }
}

fn hoist_in_stmts(
    stmts: &mut [Stmt],
    modified: &HashSet<LocalId>,
    has_mem_or_call: bool,
    locals: &mut Vec<LocalDecl>,
    hoisted: &mut Vec<Stmt>,
) {
    for stmt in stmts {
        match &mut stmt.kind {
            StmtKind::AssignLocal { value, .. }
            | StmtKind::Expr(value)
            | StmtKind::AssignGlobal { value, .. }
            | StmtKind::AssignUpvalue { value, .. } => {
                hoist_in_expr(value, modified, has_mem_or_call, locals, hoisted);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                hoist_in_expr(container, modified, has_mem_or_call, locals, hoisted);
                hoist_in_expr(index, modified, has_mem_or_call, locals, hoisted);
                hoist_in_expr(value, modified, has_mem_or_call, locals, hoisted);
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                hoist_in_expr(object, modified, has_mem_or_call, locals, hoisted);
                if let PropKey::Computed(k) = key {
                    hoist_in_expr(k, modified, has_mem_or_call, locals, hoisted);
                }
                hoist_in_expr(value, modified, has_mem_or_call, locals, hoisted);
            }
            StmtKind::Block { body: b, .. } => {
                hoist_in_stmts(b, modified, has_mem_or_call, locals, hoisted)
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                hoist_in_expr(cond, modified, has_mem_or_call, locals, hoisted);
                // Only hoist side-effect-free numeric expressions from inside branches
                hoist_in_stmts(then_body, modified, true, locals, hoisted);
                if let Some(eb) = else_body {
                    hoist_in_stmts(eb, modified, true, locals, hoisted);
                }
            }
            _ => {}
        }
    }
}

fn hoist_in_expr(
    expr: &mut Expr,
    modified: &HashSet<LocalId>,
    has_mem_or_call: bool,
    locals: &mut Vec<LocalDecl>,
    hoisted: &mut Vec<Stmt>,
) {
    if is_hoistable_pure(expr, modified, has_mem_or_call) {
        let lid = LocalId(locals.len() as u32);
        let ty = expr.ty;
        locals.push(LocalDecl {
            id: lid,
            name: format!("__licm_{}", lid.0),
            ty,
            is_param: false,
            symbol_id: None,
        });
        let init_expr = std::mem::replace(expr, Expr::local(lid, ty));
        hoisted.push(Stmt::assign_local(lid, init_expr));
        return;
    }
    match &mut expr.kind {
        ExprKind::Binary { lhs, rhs, .. } => {
            hoist_in_expr(lhs, modified, has_mem_or_call, locals, hoisted);
            hoist_in_expr(rhs, modified, has_mem_or_call, locals, hoisted);
        }
        ExprKind::Unary { arg, .. } | ExprKind::Convert { arg, .. } => {
            hoist_in_expr(arg, modified, has_mem_or_call, locals, hoisted);
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            hoist_in_expr(container, modified, has_mem_or_call, locals, hoisted);
            hoist_in_expr(index, modified, has_mem_or_call, locals, hoisted);
        }
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            hoist_in_expr(cond, modified, has_mem_or_call, locals, hoisted);
            hoist_in_expr(then_expr, modified, true, locals, hoisted);
            hoist_in_expr(else_expr, modified, true, locals, hoisted);
        }
        _ => {}
    }
}

// ============================================================================
// 2. Straight-line RLE (reuse_reads)
// ============================================================================

#[derive(Default)]
struct LoadCache {
    props: HashMap<(LocalId, StringId), (LocalId, ValType)>,
    lens: HashMap<LocalId, (LocalId, ValType)>,
}

impl LoadCache {
    fn clear(&mut self) {
        self.props.clear();
        self.lens.clear();
    }

    fn invalidate_local(&mut self, lid: LocalId) {
        self.props
            .retain(|&(obj, _), &mut (dst, _)| obj != lid && dst != lid);
        self.lens
            .retain(|&obj, &mut (dst, _)| obj != lid && dst != lid);
    }
}

fn rle_stmts(stmts: &mut [Stmt]) {
    let mut cache = LoadCache::default();
    for stmt in stmts {
        match &mut stmt.kind {
            StmtKind::AssignLocal { local, value } => {
                rle_expr(value, &mut cache);
                cache.invalidate_local(*local);
                if !value.fx.contains(Effects::WRITE_MEM) && !value.fx.contains(Effects::CALL) {
                    match &value.kind {
                        ExprKind::PropGet {
                            object,
                            key: PropKey::Named(sid),
                            shape_hint: Some(_),
                            ..
                        } if matches!(object.kind, ExprKind::Local(o) if o != *local) => {
                            if let ExprKind::Local(o) = object.kind {
                                cache.props.insert((o, *sid), (*local, value.ty));
                            }
                        }
                        ExprKind::LenGet { container } if matches!(container.kind, ExprKind::Local(c) if c != *local) => {
                            if let ExprKind::Local(c) = container.kind {
                                cache.lens.insert(c, (*local, value.ty));
                            }
                        }
                        _ => {}
                    }
                }
            }
            StmtKind::Expr(e) => {
                rle_expr(e, &mut cache);
            }
            StmtKind::Return { value } => {
                if let Some(v) = value {
                    rle_expr(v, &mut cache);
                }
                cache.clear();
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                rle_expr(object, &mut cache);
                if let PropKey::Computed(k) = key {
                    rle_expr(k, &mut cache);
                }
                rle_expr(value, &mut cache);
                cache.clear();
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                rle_expr(container, &mut cache);
                rle_expr(index, &mut cache);
                rle_expr(value, &mut cache);
                cache.clear();
            }
            StmtKind::Block { body: b, .. } => {
                rle_stmts(b);
                cache.clear();
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                rle_expr(cond, &mut cache);
                rle_stmts(then_body);
                if let Some(eb) = else_body {
                    rle_stmts(eb);
                }
                cache.clear();
            }
            StmtKind::Loop { update, body, .. } => {
                rle_stmts(body);
                if let Some(u) = update {
                    rle_stmts(u);
                }
                cache.clear();
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    rle_stmts(&mut c.body);
                }
                if let Some(d) = default_body {
                    rle_stmts(d);
                }
                cache.clear();
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                rle_stmts(try_body);
                if let Some(cb) = catch_body {
                    rle_stmts(cb);
                }
                if let Some(fb) = finally_body {
                    rle_stmts(fb);
                }
                cache.clear();
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
            _ => cache.clear(),
        }
    }
}

fn rle_expr(expr: &mut Expr, cache: &mut LoadCache) {
    match &mut expr.kind {
        ExprKind::PropGet {
            object,
            key: PropKey::Named(sid),
            shape_hint: Some(_),
            ..
        } => {
            if let ExprKind::Local(o) = object.kind
                && let Some(&(cached, ty)) = cache.props.get(&(o, *sid))
                && ty == expr.ty
            {
                *expr = Expr::local(cached, ty);
            }
        }
        ExprKind::LenGet { container } => {
            if let ExprKind::Local(c) = container.kind
                && let Some(&(cached, ty)) = cache.lens.get(&c)
                && ty == expr.ty
            {
                *expr = Expr::local(cached, ty);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            rle_expr(lhs, cache);
            rle_expr(rhs, cache);
            if expr.fx.contains(Effects::WRITE_MEM) || expr.fx.contains(Effects::CALL) {
                cache.clear();
            }
        }
        ExprKind::Unary { arg, .. } | ExprKind::Convert { arg, .. } => {
            rle_expr(arg, cache);
            if expr.fx.contains(Effects::WRITE_MEM) || expr.fx.contains(Effects::CALL) {
                cache.clear();
            }
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            rle_expr(container, cache);
            rle_expr(index, cache);
        }
        ExprKind::NewObj { values, .. } => {
            for v in values {
                rle_expr(v, cache);
            }
            cache.clear();
        }
        ExprKind::NewArray { elements, .. } => {
            for e in elements {
                rle_expr(e, cache);
            }
            cache.clear();
        }
        ExprKind::CallDirect { args, .. } | ExprKind::CallAbi { args, .. } => {
            for a in args {
                rle_expr(a, cache);
            }
            cache.clear();
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            rle_expr(callee, cache);
            if let Some(t) = this_arg {
                rle_expr(t, cache);
            }
            for a in args {
                rle_expr(a, cache);
            }
            cache.clear();
        }
        _ => {
            if expr.fx.contains(Effects::WRITE_MEM) || expr.fx.contains(Effects::CALL) {
                cache.clear();
            }
        }
    }
}

// ============================================================================
// 3. Structured Dataflow BCE (redundant bounds-guard folding)
// ============================================================================

#[derive(Clone, Default)]
struct BoundsEnv {
    /// Locals proven >= 0.
    nonneg: HashSet<LocalId>,
    /// Pairs `(idx, upper_local)` proven `idx < upper_local`.
    lt_local: HashSet<(LocalId, LocalId)>,
    /// Pairs `(idx, container)` proven `idx < container.length`.
    lt_len: HashSet<(LocalId, LocalId)>,
}

impl BoundsEnv {
    fn invalidate_local(&mut self, lid: LocalId) {
        self.nonneg.remove(&lid);
        self.lt_local.retain(|&(a, b)| a != lid && b != lid);
        self.lt_len.retain(|&(a, b)| a != lid && b != lid);
    }

    fn invalidate_lengths(&mut self) {
        self.lt_len.clear();
    }

    fn learn_from_cond(&mut self, cond: &Expr) {
        match &cond.kind {
            ExprKind::Logical {
                op: crate::ir::LogicalOp::And,
                lhs,
                rhs,
            } => {
                self.learn_from_cond(lhs);
                self.learn_from_cond(rhs);
            }
            ExprKind::Binary { op, lhs, rhs, .. } => match op {
                BinOp::Ge => {
                    if let (ExprKind::Local(l), ExprKind::Const(ConstLit::I32(0))) =
                        (&lhs.kind, &rhs.kind)
                    {
                        self.nonneg.insert(*l);
                    }
                }
                BinOp::Lt => {
                    if let ExprKind::Local(l) = lhs.kind {
                        match &rhs.kind {
                            ExprKind::Local(u) => {
                                self.lt_local.insert((l, *u));
                            }
                            ExprKind::LenGet { container } => {
                                if let ExprKind::Local(c) = container.kind {
                                    self.lt_len.insert((l, c));
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }

    fn is_provably_true(&self, cond: &Expr) -> bool {
        match &cond.kind {
            ExprKind::Binary {
                op: BinOp::Ge,
                lhs,
                rhs,
                ..
            } => matches!(
                (&lhs.kind, &rhs.kind),
                (ExprKind::Local(l), ExprKind::Const(ConstLit::I32(0))) if self.nonneg.contains(l)
            ),
            ExprKind::Binary {
                op: BinOp::Lt,
                lhs,
                rhs,
                ..
            } => {
                if let ExprKind::Local(l) = lhs.kind {
                    match &rhs.kind {
                        ExprKind::Local(u) => self.lt_local.contains(&(l, *u)),
                        ExprKind::LenGet { container } => {
                            matches!(container.kind, ExprKind::Local(c) if self.lt_len.contains(&(l, c)))
                        }
                        _ => false,
                    }
                } else {
                    false
                }
            }
            _ => false,
        }
    }
}

fn bce_stmts(stmts: &mut [Stmt], env: &mut BoundsEnv) {
    for stmt in stmts {
        match &mut stmt.kind {
            StmtKind::AssignLocal { local, value } => {
                let is_nonneg_const = matches!(
                    value.kind,
                    ExprKind::Const(ConstLit::I32(v)) if v >= 0
                );
                env.invalidate_local(*local);
                if is_nonneg_const {
                    env.nonneg.insert(*local);
                }
                if value.fx.contains(Effects::WRITE_MEM) || value.fx.contains(Effects::CALL) {
                    env.invalidate_lengths();
                }
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                if env.is_provably_true(cond) && cond.ty == ValType::I32 {
                    *cond = Expr::const_i32(1);
                }
                let mut then_env = env.clone();
                then_env.learn_from_cond(cond);
                bce_stmts(then_body, &mut then_env);
                let mut else_env = env.clone();
                if let Some(eb) = else_body {
                    bce_stmts(eb, &mut else_env);
                }
                env.nonneg
                    .retain(|l| then_env.nonneg.contains(l) && else_env.nonneg.contains(l));
                env.lt_local
                    .retain(|p| then_env.lt_local.contains(p) && else_env.lt_local.contains(p));
                env.lt_len
                    .retain(|p| then_env.lt_len.contains(p) && else_env.lt_len.contains(p));
                env.invalidate_lengths();
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                let mut body_env = BoundsEnv::default();
                if let Some(c) = cond {
                    body_env.learn_from_cond(c);
                }
                bce_stmts(body, &mut body_env);
                if let Some(u) = update {
                    bce_stmts(u, &mut BoundsEnv::default());
                }
                *env = BoundsEnv::default();
            }
            StmtKind::Block { body: b, .. } => {
                let mut block_env = env.clone();
                bce_stmts(b, &mut block_env);
                *env = BoundsEnv::default();
            }
            _ => {
                *env = BoundsEnv::default();
            }
        }
    }
}
