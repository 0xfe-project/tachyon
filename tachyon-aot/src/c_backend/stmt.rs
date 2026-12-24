//! Statement and loop emission for `CEmitter`.

use std::fmt::Write;

use crate::ir::{BinOp, Expr, ExprKind, LabelId, PropKey, Stmt, StmtKind, ValType};

use super::helpers::{c_zero, find_target};
use super::{CBackendError, CEmitter, FastBufBinding, FastObjBinding, FnEmitCtx};

impl<'a> CEmitter<'a> {
    pub(super) fn emit_stmt(
        &mut self,
        ctx: &mut FnEmitCtx<'a>,
        stmt: &Stmt,
        indent: usize,
    ) -> Result<(), CBackendError> {
        let pad = "    ".repeat(indent);
        match &stmt.kind {
            StmtKind::Expr(expr) => {
                let v = self.emit_expr(ctx, expr, indent)?;
                if expr.ty != ValType::None {
                    writeln!(self.out, "{pad}(void){v};")?;
                }
            }
            StmtKind::AssignLocal { local, value } => {
                let v = self.emit_expr(ctx, value, indent)?;
                let dst_ty = ctx.func.locals[local.0 as usize].ty;
                let coerced = if dst_ty == ValType::JsVal {
                    self.emit_box_jsval(ctx, &v, value, indent)?
                } else {
                    self.emit_coerce(ctx, &v, value.ty, dst_ty, indent)?
                };
                let lexpr = ctx.local_expr(*local);
                writeln!(self.out, "{pad}{lexpr} = {coerced};")?;
            }
            StmtKind::AssignGlobal {
                name,
                value,
                safepoint,
            } => {
                let v = self.emit_expr(ctx, value, indent)?;
                let boxed = self.emit_box_jsval(ctx, &v, value, indent)?;
                let mark =
                    self.emit_root_enter(ctx, *safepoint, std::slice::from_ref(&boxed), indent)?;
                writeln!(
                    self.out,
                    "{pad}_st = tachyon_set_global(cx, tachyon_str_{}, {boxed});",
                    name.0
                )?;
                self.emit_root_exit(ctx, mark, indent)?;
                self.emit_err_jump(ctx, indent)?;
            }
            StmtKind::AssignUpvalue { slot, value } => {
                let v = self.emit_expr(ctx, value, indent)?;
                let boxed = self.emit_box_jsval(ctx, &v, value, indent)?;
                writeln!(
                    self.out,
                    "{pad}tachyon_upvalue_set_inline(cx, {slot}U, {boxed});"
                )?;
            }
            StmtKind::PropSet {
                object,
                key,
                value,
                shape_hint,
                safepoint,
            } => {
                let obj = self.emit_expr(ctx, object, indent)?;
                let obj_box = self.emit_coerce(ctx, &obj, object.ty, ValType::JsVal, indent)?;
                let mut extra_roots = vec![obj_box.clone()];
                match key {
                    PropKey::Named(sid) => {
                        let saved_t = ctx.active_temp_roots.len();
                        self.push_temp_root(ctx, &obj_box, indent)?;
                        let val = self.emit_expr(ctx, value, indent)?;
                        self.restore_temp_roots(ctx, saved_t, indent)?;
                        let val_box = self.emit_box_jsval(ctx, &val, value, indent)?;
                        extra_roots.push(val_box.clone());

                        // Mid-end verified shape guard fast path (or hoisted object slots pointer)
                        if let Some(hint) = shape_hint {
                            let shape_id = hint.shape;
                            let slot_idx = hint.slot;
                            if let ExprKind::Local(lid) = object.kind
                                && let Some(fo) = ctx.fast_objects.get(&lid).cloned()
                                && fo.shape == shape_id
                                && slot_idx < fo.min_slots
                            {
                                writeln!(self.out, "{pad}if (__builtin_expect({} != NULL, 1)) {{", fo.ptr_var)?;
                                writeln!(self.out, "{pad}    {}[{slot_idx}U] = {val_box};", fo.ptr_var)?;
                                writeln!(self.out, "{pad}}} else {{")?;
                                let ic_id = self.fresh_ic();
                                writeln!(self.out, "{pad}    static TachyonPropIC _ic_{ic_id} = TACHYON_PROP_IC_INIT;")?;
                                let mark = self.emit_root_enter(ctx, *safepoint, &extra_roots, indent + 1)?;
                                writeln!(self.out, "{pad}    _st = tachyon_prop_set_shared(cx, {obj_box}, tachyon_str_{}, {val_box}, &_ic_{ic_id});", sid.0)?;
                                self.emit_root_exit(ctx, mark, indent + 1)?;
                                self.emit_err_jump(ctx, indent + 1)?;
                                self.emit_refresh_fast_arrays(ctx, indent + 1)?;
                                writeln!(self.out, "{pad}}}")?;
                                return Ok(());
                            }
                            writeln!(
                                self.out,
                                "{pad}if (__builtin_expect(!tachyon_known_slot_set(cx, {obj_box}, tachyon_shape_cache_{0}, tachyon_shape_epoch_{0}, {slot_idx}U, {val_box}), 0)) {{",
                                shape_id.0
                            )?;
                            let ic_id = self.fresh_ic();
                            writeln!(
                                self.out,
                                "{pad}    static TachyonPropIC _ic_{ic_id} = TACHYON_PROP_IC_INIT;"
                            )?;
                            let mark =
                                self.emit_root_enter(ctx, *safepoint, &extra_roots, indent + 1)?;
                            writeln!(
                                self.out,
                                "{pad}    _st = tachyon_prop_set_shared(cx, {obj_box}, tachyon_str_{}, {val_box}, &_ic_{ic_id});",
                                sid.0
                            )?;
                            self.emit_root_exit(ctx, mark, indent + 1)?;
                            self.emit_err_jump(ctx, indent + 1)?;
                            writeln!(self.out, "{pad}}}")?;
                            return Ok(());
                        }

                        let ic_id = self.fresh_ic();
                        writeln!(
                            self.out,
                            "{pad}static TachyonPropIC _ic_{ic_id} = TACHYON_PROP_IC_INIT;"
                        )?;
                        let mark = self.emit_root_enter(ctx, *safepoint, &extra_roots, indent)?;
                        let helper = if ctx.loop_depth > 0 {
                            "tachyon_prop_set_inline"
                        } else {
                            "tachyon_prop_set_shared"
                        };
                        writeln!(
                            self.out,
                            "{pad}_st = {helper}(cx, {obj_box}, tachyon_str_{}, {val_box}, &_ic_{ic_id});",
                            sid.0
                        )?;
                        self.emit_root_exit(ctx, mark, indent)?;
                        self.emit_err_jump(ctx, indent)?;
                    }
                    PropKey::Computed(kexpr) => {
                        let saved_t = ctx.active_temp_roots.len();
                        self.push_temp_root(ctx, &obj_box, indent)?;
                        let k = self.emit_expr(ctx, kexpr, indent)?;
                        let k_box = self.emit_coerce(ctx, &k, kexpr.ty, ValType::JsVal, indent)?;
                        extra_roots.push(k_box.clone());
                        self.push_temp_root(ctx, &k_box, indent)?;
                        let val = self.emit_expr(ctx, value, indent)?;
                        self.restore_temp_roots(ctx, saved_t, indent)?;
                        let val_box = self.emit_box_jsval(ctx, &val, value, indent)?;
                        extra_roots.push(val_box.clone());
                        writeln!(
                            self.out,
                            "{pad}if (__builtin_expect(!tachyon_computed_set_fast(cx, {obj_box}, {k_box}, {val_box}), 0)) {{"
                        )?;
                        let mark =
                            self.emit_root_enter(ctx, *safepoint, &extra_roots, indent + 1)?;
                        writeln!(
                            self.out,
                            "{pad}    _st = tachyon_set_prop(cx, {obj_box}, {k_box}, {val_box});"
                        )?;
                        self.emit_root_exit(ctx, mark, indent + 1)?;
                        self.emit_err_jump(ctx, indent + 1)?;
                        writeln!(self.out, "{pad}}}")?;
                    }
                }
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                safepoint,
                ..
            } => {
                // Fast hoisted buffer path inside hot fast-loop
                if let ExprKind::Local(lid) = container.kind
                    && let Some(fb) = ctx.fast_arrays.get(&lid).cloned()
                {
                    let idx_v = self.emit_expr(ctx, index, indent)?;
                    let (idx_i, idx_cond) = if index.ty == ValType::F64 {
                        let tmp_i = self.fresh_tmp("fidx");
                        writeln!(
                            self.out,
                            "{pad}int32_t {tmp_i} = tachyon_index_or_neg({idx_v});"
                        )?;
                        (
                            tmp_i.clone(),
                            format!(
                                "{tmp_i} >= 0 && (double){tmp_i} == ({idx_v}) && (uint32_t){tmp_i} < {}",
                                fb.len_var
                            ),
                        )
                    } else {
                        let tmp_i =
                            self.emit_coerce(ctx, &idx_v, index.ty, ValType::I32, indent)?;
                        (tmp_i.clone(), format!("(uint32_t){tmp_i} < {}", fb.len_var))
                    };
                    let mut guards = vec![idx_cond.clone()];
                    let mut done = None;
                    if fb.typed.is_none()
                        && matches!(index.ty, ValType::F64 | ValType::I32)
                        && let ExprKind::Local(id) = index.kind
                        && let ExprKind::Binary {
                            op: BinOp::JsAdd, ..
                        } = value.kind
                        && let Some(result) =
                            Self::dense_number(ctx, value, id, &idx_i, &mut guards)
                    {
                        let label = self.fresh_lbl("dense_done");
                        writeln!(
                            self.out,
                            "{pad}if (__builtin_expect({}, 1)) {{",
                            guards.join(" && ")
                        )?;
                        writeln!(
                            self.out,
                            "{pad}    {}[(uint32_t){idx_i}] = tachyon_box_f64({result});",
                            fb.ptr_var
                        )?;
                        writeln!(self.out, "{pad}    goto {label};")?;
                        writeln!(self.out, "{pad}}}")?;
                        done = Some(label);
                    }
                    let val_v = self.emit_expr(ctx, value, indent)?;
                    let pad_inner = "    ".repeat(indent + 1);
                    writeln!(self.out, "{pad}if (__builtin_expect({idx_cond}, 1)) {{")?;
                    match fb.typed {
                        None => {
                            let val_box = self.emit_box_jsval(ctx, &val_v, value, indent + 1)?;
                            writeln!(
                                self.out,
                                "{pad_inner}{}[(uint32_t){idx_i}] = {val_box};",
                                fb.ptr_var
                            )?;
                        }
                        Some(tk) => {
                            self.emit_typed_array_store(
                                ctx,
                                &fb.ptr_var,
                                &idx_i,
                                &val_v,
                                value.ty,
                                tk,
                                indent + 1,
                            )?;
                        }
                    }
                    writeln!(self.out, "{pad}}} else {{")?;
                    let cont_box = ctx.local_expr(lid);
                    let idx_box =
                        self.emit_coerce(ctx, &idx_v, index.ty, ValType::JsVal, indent + 1)?;
                    let val_box = self.emit_box_jsval(ctx, &val_v, value, indent + 1)?;
                    let mark = self.emit_root_enter(
                        ctx,
                        *safepoint,
                        &[cont_box.clone(), idx_box.clone(), val_box.clone()],
                        indent + 1,
                    )?;
                    writeln!(
                        self.out,
                        "{pad_inner}_st = tachyon_set_elem(cx, {cont_box}, {idx_box}, {val_box});"
                    )?;
                    self.emit_root_exit(ctx, mark, indent + 1)?;
                    self.emit_err_jump(ctx, indent + 1)?;
                    self.emit_refresh_fast_arrays(ctx, indent + 1)?;
                    writeln!(self.out, "{pad}}}")?;
                    if let Some(label) = done {
                        writeln!(self.out, "{label}: ;")?;
                    }
                    return Ok(());
                }

                let cont = self.emit_expr(ctx, container, indent)?;
                let cont_box =
                    self.emit_coerce(ctx, &cont, container.ty, ValType::JsVal, indent)?;
                let saved_t = ctx.active_temp_roots.len();
                self.push_temp_root(ctx, &cont_box, indent)?;
                let idx = self.emit_expr(ctx, index, indent)?;
                let idx_box = self.emit_coerce(ctx, &idx, index.ty, ValType::JsVal, indent)?;
                self.push_temp_root(ctx, &idx_box, indent)?;
                let val = self.emit_expr(ctx, value, indent)?;
                self.restore_temp_roots(ctx, saved_t, indent)?;
                let val_box = self.emit_box_jsval(ctx, &val, value, indent)?;
                let fast_ok = if index.ty == ValType::I32 || index.ty == ValType::U32 {
                    format!(
                        "((uint32_t)({idx}) < 0x80000000U && tachyon_elem_set_fast(cx, {cont_box}, (uint32_t)({idx}), {val_box}))"
                    )
                } else if index.ty == ValType::F64 {
                    let fi = self.fresh_tmp("fidx");
                    writeln!(self.out, "{pad}int32_t {fi} = tachyon_index_or_neg({idx});")?;
                    format!(
                        "((double){fi} == ({idx}) && {fi} >= 0 && tachyon_elem_set_fast(cx, {cont_box}, (uint32_t){fi}, {val_box}))"
                    )
                } else {
                    let fi = self.fresh_tmp("fidx");
                    writeln!(
                        self.out,
                        "{pad}int32_t {fi} = ((({idx_box}) >> 48) == 0xFFF9ULL) ? (int32_t)(uint32_t)({idx_box}) : -1;"
                    )?;
                    format!(
                        "({fi} >= 0 && tachyon_elem_set_fast(cx, {cont_box}, (uint32_t){fi}, {val_box}))"
                    )
                };
                writeln!(self.out, "{pad}if (__builtin_expect(!{fast_ok}, 0)) {{")?;
                let mark = self.emit_root_enter(
                    ctx,
                    *safepoint,
                    &[cont_box.clone(), idx_box.clone(), val_box.clone()],
                    indent + 1,
                )?;
                writeln!(
                    self.out,
                    "{pad}    _st = tachyon_set_elem(cx, {cont_box}, {idx_box}, {val_box});"
                )?;
                self.emit_root_exit(ctx, mark, indent + 1)?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{pad}}}")?;
            }
            StmtKind::Block { label, body } => {
                let end_lbl = self.fresh_lbl("blk_end");
                if label.is_some() {
                    ctx.break_targets.push((*label, end_lbl.clone()));
                }
                writeln!(self.out, "{pad}{{")?;
                for s in body {
                    self.emit_stmt(ctx, s, indent + 1)?;
                }
                writeln!(self.out, "{pad}}}")?;
                if label.is_some() {
                    ctx.break_targets.pop();
                    writeln!(self.out, "{end_lbl}: ;")?;
                }
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let cv = self.emit_expr(ctx, cond, indent)?;
                let cbool = self.emit_truthy(ctx, &cv, cond.ty, indent)?;
                writeln!(self.out, "{pad}if ({cbool}) {{")?;
                for s in then_body {
                    self.emit_stmt(ctx, s, indent + 1)?;
                }
                if let Some(eb) = else_body {
                    writeln!(self.out, "{pad}}} else {{")?;
                    for s in eb {
                        self.emit_stmt(ctx, s, indent + 1)?;
                    }
                }
                writeln!(self.out, "{pad}}}")?;
            }
            StmtKind::Loop {
                label,
                cond,
                update,
                body,
                hoisted_containers,
                hoisted_objects,
                dense_axpy,
            } => {
                let candidates: Vec<_> = hoisted_containers
                    .iter()
                    .copied()
                    .filter(|c| !ctx.fast_arrays.contains_key(&c.local))
                    .collect();
                let obj_candidates: Vec<_> = hoisted_objects
                    .iter()
                    .copied()
                    .filter(|o| !ctx.fast_objects.contains_key(&o.local))
                    .collect();

                let mut bindings = Vec::new();
                for hc in &candidates {
                    let lid = &hc.local;
                    let typed = &hc.typed;
                    let ptr_var = self.fresh_tmp("fbuf");
                    let len_var = self.fresh_tmp("flen");
                    let lexpr = ctx.local_expr(*lid);
                    match typed {
                        None => {
                            writeln!(self.out, "{pad}uint64_t *{ptr_var} = NULL;")?;
                            writeln!(self.out, "{pad}uint32_t {len_var} = 0;")?;
                            writeln!(
                                self.out,
                                "{pad}if (!tachyon_array_fast_buf(cx, {lexpr}, &{ptr_var}, &{len_var})) {{ {ptr_var} = NULL; {len_var} = 0U; }}"
                            )?;
                        }
                        Some(_) => {
                            writeln!(self.out, "{pad}uint8_t *{ptr_var} = NULL;")?;
                            writeln!(self.out, "{pad}uint32_t {len_var} = 0;")?;
                            writeln!(
                                self.out,
                                "{pad}if (!tachyon_ta_fast_buf(cx, {lexpr}, &{ptr_var}, &{len_var})) {{ {ptr_var} = NULL; {len_var} = 0U; }}"
                            )?;
                        }
                    }
                    bindings.push((
                        *lid,
                        FastBufBinding {
                            ptr_var,
                            len_var,
                            typed: *typed,
                        },
                    ));
                }
                let mut obj_bindings = Vec::new();
                for ho in &obj_candidates {
                    let ptr_var = self.fresh_tmp("fobj");
                    let lexpr = ctx.local_expr(ho.local);
                    writeln!(
                        self.out,
                        "{pad}uint64_t *{ptr_var} = tachyon_hoist_obj_slots(cx, {lexpr}, tachyon_shape_cache_{sh}, tachyon_shape_epoch_{sh}, {ms}U);",
                        sh = ho.shape.0,
                        ms = ho.min_slots
                    )?;
                    obj_bindings.push((
                        ho.local,
                        FastObjBinding {
                            ptr_var,
                            shape: ho.shape,
                            min_slots: ho.min_slots,
                        },
                    ));
                }
                for (lid, fb) in &bindings {
                    ctx.fast_arrays.insert(*lid, fb.clone());
                }
                for (lid, fo) in &obj_bindings {
                    ctx.fast_objects.insert(*lid, fo.clone());
                }
                let mut axpy_done_lbl = None;
                if let Some(axpy) = dense_axpy
                    && let Some(dst_fb) = ctx.fast_arrays.get(&axpy.dst).cloned()
                    && let Some(src_fb) = ctx.fast_arrays.get(&axpy.src).cloned()
                    && dst_fb.typed.is_none()
                    && src_fb.typed.is_none()
                {
                    let lim_v = self.emit_expr(ctx, &axpy.limit, indent)?;
                    let lim_i = self.emit_coerce(ctx, &lim_v, axpy.limit.ty, ValType::I32, indent)?;
                    let idx_l = ctx.local_expr(axpy.idx);
                    let sc_l = ctx.local_expr(axpy.scalar);
                    let sc_ty = ctx.func.locals[axpy.scalar.0 as usize].ty;
                    let done_lbl = self.fresh_lbl("axpy_done");
                    let sc_tmp = self.fresh_tmp("axpy_s");
                    let ok_tmp = self.fresh_tmp("axpy_ok");
                    let k_tmp = self.fresh_tmp("axpy_k");
                    let mut sc_ok = String::new();
                    match sc_ty {
                        ValType::F64 => {
                            writeln!(self.out, "{pad}double {sc_tmp} = ({sc_l});")?;
                            sc_ok = format!("isfinite({sc_tmp})");
                        }
                        ValType::I32 | ValType::U32 => {
                            writeln!(self.out, "{pad}double {sc_tmp} = (double)({sc_l});")?;
                            sc_ok = "1".to_owned();
                        }
                        ValType::JsVal => {
                            writeln!(self.out, "{pad}double {sc_tmp} = ({sc_l} < TACHYON_BOXED_MIN) ? tachyon_raw_double({sc_l}) : NAN;")?;
                            sc_ok = format!("(({sc_l} & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL)");
                        }
                        _ => {
                            writeln!(self.out, "{pad}double {sc_tmp} = NAN;")?;
                            sc_ok = "0".to_owned();
                        }
                    }
                    writeln!(
                        self.out,
                        "{pad}if (__builtin_expect({idx_l} >= 0 && {lim_i} > {idx_l} && {dst_fb_ptr} != NULL && {src_fb_ptr} != NULL && {dst_fb_ptr} != {src_fb_ptr} && (uint32_t){lim_i} <= {dst_fb_len} && (uint32_t){lim_i} <= {src_fb_len} && {sc_ok}, 1)) {{",
                        dst_fb_ptr = dst_fb.ptr_var,
                        src_fb_ptr = src_fb.ptr_var,
                        dst_fb_len = dst_fb.len_var,
                        src_fb_len = src_fb.len_var,
                    )?;
                    writeln!(self.out, "{pad}    int {ok_tmp} = 1;")?;
                    writeln!(self.out, "{pad}    for (int32_t {k_tmp} = {idx_l}; {k_tmp} < {lim_i}; {k_tmp}++) {{")?;
                    writeln!(
                        self.out,
                        "{pad}        if (((({dp}[(uint32_t){k_tmp}] & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) | (({sp}[(uint32_t){k_tmp}] & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL))) {{ {ok_tmp} = 0; break; }}",
                        dp = dst_fb.ptr_var,
                        sp = src_fb.ptr_var,
                    )?;
                    writeln!(self.out, "{pad}    }}")?;
                    writeln!(self.out, "{pad}    if (__builtin_expect({ok_tmp}, 1)) {{")?;
                    writeln!(
                        self.out,
                        "{pad}        double *__restrict _ax_d = (double *){dp};",
                        dp = dst_fb.ptr_var,
                    )?;
                    writeln!(
                        self.out,
                        "{pad}        const double *__restrict _ax_b = (const double *){sp};",
                        sp = src_fb.ptr_var,
                    )?;
                    writeln!(self.out, "{pad}        for (int32_t {k_tmp} = {idx_l}; {k_tmp} < {lim_i}; {k_tmp}++) {{")?;
                    writeln!(self.out, "{pad}            _ax_d[(uint32_t){k_tmp}] = _ax_d[(uint32_t){k_tmp}] + {sc_tmp} * _ax_b[(uint32_t){k_tmp}];")?;
                    writeln!(self.out, "{pad}        }}")?;
                    writeln!(self.out, "{pad}        {idx_l} = {lim_i};")?;
                    writeln!(self.out, "{pad}        goto {done_lbl};")?;
                    writeln!(self.out, "{pad}    }}")?;
                    writeln!(self.out, "{pad}}}")?;
                    axpy_done_lbl = Some(done_lbl);
                }
                self.emit_loop_body(
                    ctx,
                    *label,
                    cond.as_ref(),
                    update.as_deref(),
                    body,
                    indent,
                )?;
                if let Some(done_lbl) = axpy_done_lbl {
                    writeln!(self.out, "{done_lbl}: ;")?;
                }
                for (lid, _) in &bindings {
                    ctx.fast_arrays.remove(lid);
                }
                for (lid, _) in &obj_bindings {
                    ctx.fast_objects.remove(lid);
                }
            }
            StmtKind::Switch {
                label,
                subject,
                cases,
                default_body,
            } => {
                let end_lbl = self.fresh_lbl("sw_end");
                let subj = self.emit_expr(ctx, subject, indent)?;
                ctx.break_targets.push((*label, end_lbl.clone()));
                let mut case_lbls = Vec::with_capacity(cases.len());
                for _ in cases {
                    case_lbls.push(self.fresh_lbl("sw_case"));
                }
                let def_lbl = if default_body.is_some() {
                    Some(self.fresh_lbl("sw_def"))
                } else {
                    None
                };
                for (i, c) in cases.iter().enumerate() {
                    let tv = self.emit_expr(ctx, &c.test, indent)?;
                    let eq = self.emit_strict_eq(ctx, &subj, subject.ty, &tv, c.test.ty, indent)?;
                    writeln!(self.out, "{pad}if ({eq}) goto {};", case_lbls[i])?;
                }
                if let Some(dl) = &def_lbl {
                    writeln!(self.out, "{pad}goto {dl};")?;
                } else {
                    writeln!(self.out, "{pad}goto {end_lbl};")?;
                }
                for (i, c) in cases.iter().enumerate() {
                    writeln!(self.out, "{}: ;", case_lbls[i])?;
                    for s in &c.body {
                        self.emit_stmt(ctx, s, indent + 1)?;
                    }
                }
                if let (Some(dl), Some(db)) = (&def_lbl, default_body) {
                    writeln!(self.out, "{dl}: ;")?;
                    for s in db {
                        self.emit_stmt(ctx, s, indent + 1)?;
                    }
                }
                ctx.break_targets.pop();
                writeln!(self.out, "{end_lbl}: ;")?;
            }
            StmtKind::Break { label } => {
                if let Some(target) = find_target(&ctx.break_targets, *label) {
                    writeln!(self.out, "{pad}goto {target};")?;
                }
            }
            StmtKind::Continue { label } => {
                if let Some(target) = find_target(&ctx.continue_targets, *label) {
                    writeln!(self.out, "{pad}goto {target};")?;
                }
            }
            StmtKind::Return { value } => {
                if let Some(vexpr) = value {
                    let v = self.emit_expr(ctx, vexpr, indent)?;
                    if ctx.func.return_type != ValType::None {
                        let c = if ctx.func.return_type == ValType::JsVal {
                            self.emit_box_jsval(ctx, &v, vexpr, indent)?
                        } else {
                            self.emit_coerce(ctx, &v, vexpr.ty, ctx.func.return_type, indent)?
                        };
                        writeln!(self.out, "{pad}_ret_val = {c};")?;
                    }
                } else if ctx.func.return_type != ValType::None {
                    writeln!(
                        self.out,
                        "{pad}_ret_val = {};",
                        c_zero(ctx.func.return_type)
                    )?;
                }
                writeln!(self.out, "{pad}goto L_fn_ret;")?;
            }
            StmtKind::Try {
                try_body,
                catch_local,
                catch_body,
                finally_body,
            } => {
                let catch_lbl = self.fresh_lbl("catch");
                let fin_lbl = self.fresh_lbl("finally");
                let end_lbl = self.fresh_lbl("try_end");
                let saved_st = self.fresh_tmp("try_st");
                writeln!(
                    self.out,
                    "{pad}TachyonAbiStatus_t {saved_st} = TACHYON_ABI_STATUS_OK;"
                )?;

                ctx.catch_targets.push(catch_lbl.clone());
                writeln!(self.out, "{pad}{{")?;
                for s in try_body {
                    self.emit_stmt(ctx, s, indent + 1)?;
                }
                writeln!(self.out, "{pad}}}")?;
                ctx.catch_targets.pop();
                writeln!(self.out, "{pad}goto {fin_lbl};")?;

                writeln!(self.out, "{catch_lbl}: ;")?;
                if let Some(cb) = catch_body {
                    let exc_var = self.fresh_tmp("exc");
                    writeln!(
                        self.out,
                        "{pad}uint64_t {exc_var} = tachyon_take_exception(cx);"
                    )?;
                    writeln!(self.out, "{pad}_st = TACHYON_ABI_STATUS_OK;")?;
                    if let Some(cl) = catch_local {
                        writeln!(self.out, "{pad}{} = {exc_var};", ctx.local_expr(*cl))?;
                    }
                    // If there is a finally block, an exception in catch must still run finally!
                    if finally_body.is_some() {
                        let catch_err_lbl = self.fresh_lbl("catch_err");
                        ctx.catch_targets.push(catch_err_lbl.clone());
                        for s in cb {
                            self.emit_stmt(ctx, s, indent + 1)?;
                        }
                        ctx.catch_targets.pop();
                        writeln!(self.out, "{pad}goto {fin_lbl};")?;
                        writeln!(self.out, "{catch_err_lbl}: ;")?;
                        writeln!(self.out, "{pad}{saved_st} = _st;")?;
                        writeln!(self.out, "{pad}_st = TACHYON_ABI_STATUS_OK;")?;
                    } else {
                        for s in cb {
                            self.emit_stmt(ctx, s, indent + 1)?;
                        }
                    }
                } else {
                    writeln!(self.out, "{pad}{saved_st} = _st;")?;
                    writeln!(self.out, "{pad}_st = TACHYON_ABI_STATUS_OK;")?;
                }

                writeln!(self.out, "{fin_lbl}: ;")?;
                if let Some(fb) = finally_body {
                    ctx.finally_depth += 1;
                    for s in fb {
                        self.emit_stmt(ctx, s, indent + 1)?;
                    }
                    ctx.finally_depth -= 1;
                }
                writeln!(self.out, "{pad}if ({saved_st} != TACHYON_ABI_STATUS_OK) {{")?;
                writeln!(self.out, "{pad}    _st = {saved_st};")?;
                self.emit_err_jump(ctx, indent + 1)?;
                writeln!(self.out, "{pad}}}")?;
                writeln!(self.out, "{end_lbl}: ;")?;
            }
            StmtKind::SoaSet {
                soa,
                index,
                field,
                value,
            } => {
                let iv = self.emit_expr(ctx, index, indent)?;
                let ii = self.emit_coerce(ctx, &iv, index.ty, ValType::I32, indent)?;
                let vv = self.emit_expr(ctx, value, indent)?;
                let vf = self.emit_coerce(ctx, &vv, value.ty, ValType::F64, indent)?;
                writeln!(
                    self.out,
                    "{pad}if (__builtin_expect((uint32_t)({ii}) < _soa_{0}.len, 1)) {{ _soa_{0}.data[(size_t){field}U * (size_t)_soa_{0}.cap + (uint32_t)({ii})] = {vf}; }}",
                    soa.0
                )?;
            }
            StmtKind::Throw { value, .. } => {
                let v = self.emit_expr(ctx, value, indent)?;
                let boxed = self.emit_box_jsval(ctx, &v, value, indent)?;
                writeln!(self.out, "{pad}_st = tachyon_throw(cx, {boxed});")?;
                self.emit_err_jump(ctx, indent)?;
            }
        }
        Ok(())
    }

    pub(super) fn emit_loop_body(
        &mut self,
        ctx: &mut FnEmitCtx<'a>,
        label: Option<LabelId>,
        cond: Option<&Expr>,
        update: Option<&[Stmt]>,
        body: &[Stmt],
        indent: usize,
    ) -> Result<(), CBackendError> {
        let pad = "    ".repeat(indent);
        let head_lbl = self.fresh_lbl("loop_head");
        let cont_lbl = self.fresh_lbl("loop_cont");
        let end_lbl = self.fresh_lbl("loop_end");

        ctx.loop_depth += 1;
        ctx.break_targets.push((label, end_lbl.clone()));
        ctx.continue_targets.push((label, cont_lbl.clone()));

        writeln!(self.out, "{head_lbl}: ;")?;
        if let Some(c) = cond {
            let cv = self.emit_expr(ctx, c, indent)?;
            let cb = self.emit_truthy(ctx, &cv, c.ty, indent)?;
            writeln!(self.out, "{pad}if (!({cb})) goto {end_lbl};")?;
        }
        for s in body {
            self.emit_stmt(ctx, s, indent)?;
        }
        writeln!(self.out, "{cont_lbl}: ;")?;
        if let Some(up) = update {
            for s in up {
                self.emit_stmt(ctx, s, indent)?;
            }
        }
        writeln!(self.out, "{pad}goto {head_lbl};")?;
        writeln!(self.out, "{end_lbl}: ;")?;

        ctx.continue_targets.pop();
        ctx.break_targets.pop();
        ctx.loop_depth -= 1;
        Ok(())
    }

}
