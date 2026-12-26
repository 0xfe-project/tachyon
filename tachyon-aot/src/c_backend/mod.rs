//! C11 AOT backend (`CBackend`) implementing `AotBackend`.
//!
//! Emits standalone, strict-IEEE-754 C11 code that links directly against
//! `tachyon-abi` (`tachyon_abi_v1.h` + `libtachyon_abi.a`).

mod expr;
pub(crate) mod helpers;
mod preamble;
mod stmt;

use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write};

use tachyon_frontend::TypedArrayKind;

use crate::backend::AotBackend;
use crate::ir::{
    BinOp, ConvertOp, Expr, ExprKind, LabelId, LocalId, SafepointId, UnOp,
    ValType,
};
use crate::module::{AotFunction, AotModule, FunctionLowering};

use helpers::{c_type, c_zero, escape_c_bytes, stmts_use_this};

#[derive(Clone, Debug)]
pub struct CBackendConfig {
    /// Emit a standalone `main()` driver invoking `tachyon_rt_new` / `tachyon_rt_run_main`.
    pub emit_main: bool,
    /// Original JS/TS source (already lowered to JS) embedded for hybrid interpreter fallback.
    pub fallback_js_source: Option<String>,
    /// Compile-time default for `TACHYON_GC_STRESS_INTERVAL` (0 = off).
    pub gc_stress_interval: u32,
}

impl Default for CBackendConfig {
    fn default() -> Self {
        Self {
            emit_main: true,
            fallback_js_source: None,
            gc_stress_interval: 0,
        }
    }
}

/// Output produced by `CBackend::emit`.
#[derive(Clone, Debug)]
pub struct CBackendOutput {
    /// Generated C11 translation unit.
    pub source: String,
    /// Mandatory C compiler flags (always includes `-std=c11` and `-ffp-contract=off`).
    pub required_cflags: Vec<String>,
    /// Number of AOT-compiled functions.
    pub compiled_functions: usize,
    /// Number of functions marked for interpreter fallback.
    pub fallback_functions: usize,
    /// Whether the module entry or any function requires hybrid interpreter fallback.
    pub uses_hybrid_fallback: bool,
}

/// Error returned by `CBackend`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CBackendError {
    pub message: String,
}

impl fmt::Display for CBackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CBackendError {}

impl From<fmt::Error> for CBackendError {
    fn from(e: fmt::Error) -> Self {
        Self {
            message: format!("formatting error: {e}"),
        }
    }
}

/// C11 backend implementing `AotBackend`.
#[derive(Clone, Debug, Default)]
pub struct CBackend {
    pub config: CBackendConfig,
}

impl CBackend {
    #[must_use]
    pub fn new(config: CBackendConfig) -> Self {
        Self { config }
    }
}

impl AotBackend for CBackend {
    type Output = CBackendOutput;
    type Error = CBackendError;

    fn name(&self) -> &'static str {
        "c11"
    }

    fn emit(&self, module: &AotModule) -> Result<Self::Output, Self::Error> {
        let mut emitter = CEmitter::new(module, &self.config);
        emitter.emit_module()
    }
}

pub(super) struct CEmitter<'a> {
    pub(super) module: &'a AotModule,
    pub(super) config: &'a CBackendConfig,
    pub(super) out: String,
    pub(super) next_tmp: u32,
    pub(super) next_ic: u32,
    pub(super) next_lbl: u32,
}

#[derive(Clone, Debug)]
pub(super) struct FnEmitCtx<'a> {
    pub(super) func: &'a AotFunction,
    pub(super) loop_depth: u32,
    /// Active hoisted dense-array or typed-array buffers in a fast-loop body.
    pub(super) fast_arrays: HashMap<LocalId, FastBufBinding>,
    /// Active hoisted shape-guarded object slot pointers in a fast-loop body.
    pub(super) fast_objects: HashMap<LocalId, FastObjBinding>,
    /// Stack of active catch labels (if inside a `try` block).
    pub(super) catch_targets: Vec<String>,
    /// Stack of active finally cleanup blocks.
    pub(super) finally_depth: u32,
    /// Stack of break/continue labels for loops/switches/blocks.
    pub(super) break_targets: Vec<(Option<LabelId>, String)>,
    pub(super) continue_targets: Vec<(Option<LabelId>, String)>,
    /// Live JsVal C temporaries currently stored in `_rslots[fixed_root_slots..]`.
    pub(super) active_temp_roots: Vec<String>,
    /// Mapping from each `ValType::JsVal` local to its fixed slot index in `_rslots`.
    pub(super) jsval_local_slots: HashMap<LocalId, usize>,
    /// Optional fixed slot in `_rslots` for `_this` when `ExprKind::This` is used.
    pub(super) this_root_slot: Option<usize>,
    /// Number of fixed shadow root slots (`_this` + all `JsVal` locals).
    pub(super) fixed_root_slots: usize,
    /// High-water mark of dynamic temporary root slots used in this function.
    pub(super) max_temp_slots: usize,
    /// C temporary variable names known to hold non-heap boxed values (i32/u32/f64/bool/undef).
    pub(super) non_heap_temps: HashSet<String>,
}

impl<'a> FnEmitCtx<'a> {
    pub(super) fn local_expr(&self, lid: LocalId) -> String {
        if let Some(&slot) = self.jsval_local_slots.get(&lid) {
            format!("_rslots[{slot}]")
        } else {
            format!("l{}", lid.0)
        }
    }

    pub(super) fn needs_temp_root(&self, val: &str) -> bool {
        if val.starts_with("_rslots[")
            || val == "TACHYON_VAL_UNDEFINED"
            || val == "TACHYON_VAL_NULL"
            || val == "TACHYON_VAL_TRUE"
            || val == "TACHYON_VAL_FALSE"
            || self.non_heap_temps.contains(val)
            || self.active_temp_roots.iter().any(|r| r == val)
        {
            return false;
        }
        true
    }
}

#[derive(Clone, Debug)]
pub(super) struct FastBufBinding {
    pub(super) ptr_var: String,
    pub(super) len_var: String,
    pub(super) typed: Option<TypedArrayKind>,
}

#[derive(Clone, Debug)]
pub(super) struct FastObjBinding {
    pub(super) ptr_var: String,
    pub(super) shape: crate::ir::ShapeDescId,
    pub(super) min_slots: u32,
}

impl<'a> CEmitter<'a> {
    fn new(module: &'a AotModule, config: &'a CBackendConfig) -> Self {
        Self {
            module,
            config,
            out: String::with_capacity(16 * 1024),
            next_tmp: 0,
            next_ic: 0,
            next_lbl: 0,
        }
    }

    pub(super) fn fresh_tmp(&mut self, prefix: &str) -> String {
        let id = self.next_tmp;
        self.next_tmp += 1;
        format!("_{prefix}_{id}")
    }

    pub(super) fn fresh_ic(&mut self) -> u32 {
        let id = self.next_ic;
        self.next_ic += 1;
        id
    }

    pub(super) fn fresh_lbl(&mut self, prefix: &str) -> String {
        let id = self.next_lbl;
        self.next_lbl += 1;
        format!("L_{prefix}_{id}")
    }

    fn emit_module(&mut self) -> Result<CBackendOutput, CBackendError> {
        let mut compiled_functions = 0usize;
        let mut fallback_functions = 0usize;
        for f in &self.module.functions {
            if f.is_compiled() {
                compiled_functions += 1;
            } else {
                fallback_functions += 1;
            }
        }
        let uses_hybrid_fallback = fallback_functions > 0
            || self
                .module
                .entry_function
                .and_then(|id| self.module.functions.get(id.0 as usize))
                .is_some_and(|f| !f.is_compiled());

        self.emit_preamble()?;
        self.emit_string_table()?;
        self.emit_shape_table()?;
        self.emit_forward_decls()?;

        for func in &self.module.functions {
            if func.is_compiled() {
                self.emit_function(func)?;
            }
        }

        if self.config.emit_main {
            self.emit_main_harness(uses_hybrid_fallback)?;
        }

        let mut required_cflags = vec![
            "-std=c11".to_owned(),
            "-ffp-contract=off".to_owned(),
            "-fno-math-errno".to_owned(),
        ];
        if self.config.gc_stress_interval > 0 {
            required_cflags.push(format!(
                "-DTACHYON_GC_STRESS_INTERVAL={}U",
                self.config.gc_stress_interval
            ));
        }

        Ok(CBackendOutput {
            source: std::mem::take(&mut self.out),
            required_cflags,
            compiled_functions,
            fallback_functions,
            uses_hybrid_fallback,
        })
    }


    fn emit_string_table(&mut self) -> Result<(), CBackendError> {
        writeln!(self.out, "\n/* Interned string table */")?;
        for (i, s) in self.module.strings.iter().enumerate() {
            let escaped = escape_c_bytes(s.as_bytes());
            writeln!(
                self.out,
                "static const uint8_t tachyon_str_bytes_{i}[] = \"{escaped}\";"
            )?;
            writeln!(
                self.out,
                "static const TachyonAbiStr_t tachyon_str_{i} = {{ tachyon_str_bytes_{i}, {}U }};",
                s.len()
            )?;
            writeln!(
                self.out,
                "static uint64_t tachyon_sval_{i} = TACHYON_VAL_UNDEFINED;"
            )?;
            writeln!(self.out, "static const void *tachyon_sval_hv_{i} = NULL;")?;
        }
        Ok(())
    }

    fn emit_shape_table(&mut self) -> Result<(), CBackendError> {
        if self.module.shapes.is_empty() {
            return Ok(());
        }
        writeln!(
            self.out,
            "\n/* Compile-time NewObj(keys) shape descriptors & cached runtime ShapeIds */"
        )?;
        for (i, shape) in self.module.shapes.iter().enumerate() {
            if shape.keys.is_empty() {
                writeln!(
                    self.out,
                    "static const TachyonAbiStr_t *tachyon_shape_keys_{i} = NULL;"
                )?;
            } else {
                write!(
                    self.out,
                    "static const TachyonAbiStr_t tachyon_shape_keys_{i}[{}] = {{ ",
                    shape.keys.len()
                )?;
                for (k_idx, sid) in shape.keys.iter().enumerate() {
                    if k_idx > 0 {
                        write!(self.out, ", ")?;
                    }
                    write!(self.out, "tachyon_str_{}", sid.0)?;
                }
                writeln!(self.out, " }};")?;
            }
            writeln!(
                self.out,
                "static uint32_t tachyon_shape_cache_{i} = TACHYON_SHAPE_NONE;"
            )?;
            writeln!(self.out, "static uint32_t tachyon_shape_epoch_{i} = 0U;")?;
        }
        Ok(())
    }

    fn emit_forward_decls(&mut self) -> Result<(), CBackendError> {
        writeln!(self.out, "\n/* Forward declarations */")?;
        for f in &self.module.functions {
            if !f.is_compiled() {
                continue;
            }
            // Direct C entry (unboxed params/return when typed)
            write!(
                self.out,
                "static TachyonAbiStatus_t tachyon_fn_{}(void *cx, uint64_t _this",
                f.id.0
            )?;
            for p in &f.params {
                let decl = &f.locals[p.0 as usize];
                write!(self.out, ", {} l{}", c_type(decl.ty), decl.id.0)?;
            }
            if f.return_type != ValType::None {
                write!(self.out, ", {} *_out", c_type(f.return_type))?;
            }
            writeln!(self.out, ");")?;
            // Unified ABI entry wrapper for hybrid interpreter <-> AOT dispatch & closures
            writeln!(
                self.out,
                "static TachyonAbiStatus_t tachyon_entry_{}(void *cx, uint64_t this_val, uint64_t const *args_ptr, size_t argc, uint64_t *out_val);",
                f.id.0
            )?;
        }
        Ok(())
    }

    fn emit_function(&mut self, func: &'a AotFunction) -> Result<(), CBackendError> {
        let FunctionLowering::Compiled { body, .. } = &func.lowering else {
            return Ok(());
        };

        // Assign fixed shadow-root slots to `_this` (if referenced) and all `ValType::JsVal` locals.
        let mut jsval_local_slots: HashMap<LocalId, usize> = HashMap::new();
        let mut fixed_root_slots = 0usize;
        let this_root_slot = if stmts_use_this(body) {
            let s = fixed_root_slots;
            fixed_root_slots += 1;
            Some(s)
        } else {
            None
        };
        for loc in &func.locals {
            if loc.ty == ValType::JsVal {
                jsval_local_slots.insert(loc.id, fixed_root_slots);
                fixed_root_slots += 1;
            }
        }

        writeln!(
            self.out,
            "\n/* Function fn{} ({}) */",
            func.id.0,
            func.name.as_deref().unwrap_or("<anon>")
        )?;
        write!(
            self.out,
            "static TachyonAbiStatus_t tachyon_fn_{}(void *cx, uint64_t _this",
            func.id.0
        )?;
        for p in &func.params {
            let decl = &func.locals[p.0 as usize];
            if decl.ty == ValType::JsVal {
                write!(self.out, ", {} _p_l{}", c_type(decl.ty), decl.id.0)?;
            } else {
                write!(self.out, ", {} l{}", c_type(decl.ty), decl.id.0)?;
            }
        }
        if func.return_type != ValType::None {
            write!(self.out, ", {} *_out", c_type(func.return_type))?;
        }
        writeln!(self.out, ") {{")?;
        writeln!(self.out, "    (void)cx; (void)_this;")?;
        writeln!(
            self.out,
            "    TachyonAbiStatus_t _st = TACHYON_ABI_STATUS_OK;"
        )?;

        // Declare escape-analyzed SoA buffers (stack-backed for <= 128 elements)
        for soa in &func.soa_arrays {
            writeln!(
                self.out,
                "    double _soa_inline_{}[{}U];",
                soa.id.0,
                128u32 * soa.field_count.max(1)
            )?;
            writeln!(
                self.out,
                "    TachyonSoaBuf _soa_{} = {{ _soa_inline_{}, 0U, TACHYON_SOA_INLINE_CAP, {}U, _soa_inline_{} }};",
                soa.id.0, soa.id.0, soa.field_count.max(1), soa.id.0
            )?;
        }
        // Declare non-param scalar locals with safe initial values (JsVal locals live in _rslots[])
        for loc in &func.locals {
            if !loc.is_param && loc.ty != ValType::JsVal {
                writeln!(
                    self.out,
                    "    {} l{} = {};",
                    c_type(loc.ty),
                    loc.id.0,
                    c_zero(loc.ty)
                )?;
            }
        }
        if func.return_type != ValType::None {
            writeln!(
                self.out,
                "    {} _ret_val = {};",
                c_type(func.return_type),
                c_zero(func.return_type)
            )?;
        }

        let mut ctx = FnEmitCtx {
            func,
            loop_depth: 0,
            fast_arrays: HashMap::new(),
            fast_objects: HashMap::new(),
            catch_targets: Vec::new(),
            finally_depth: 0,
            break_targets: Vec::new(),
            continue_targets: Vec::new(),
            active_temp_roots: Vec::new(),
            jsval_local_slots,
            this_root_slot,
            fixed_root_slots,
            max_temp_slots: 0,
            non_heap_temps: HashSet::new(),
        };

        // Buffer function body so we know exact `max_temp_slots` before emitting `_rslots[N]`.
        let saved_out = std::mem::replace(&mut self.out, String::with_capacity(2048));
        let body_res = (|| -> Result<(), CBackendError> {
            for stmt in body {
                self.emit_stmt(&mut ctx, stmt, 1)?;
            }
            Ok(())
        })();
        let body_buf = std::mem::replace(&mut self.out, saved_out);
        body_res?;

        let total_root_slots = ctx.fixed_root_slots + ctx.max_temp_slots;
        if total_root_slots > 0 {
            writeln!(self.out, "    uint64_t _rslots[{total_root_slots}];")?;
            writeln!(
                self.out,
                "    for (uint32_t _ri = 0U; _ri < {total_root_slots}U; _ri++) _rslots[_ri] = TACHYON_VAL_UNDEFINED;"
            )?;
            if let Some(tslot) = ctx.this_root_slot {
                writeln!(self.out, "    _rslots[{tslot}] = _this;")?;
            }
            for p in &func.params {
                if let Some(&slot) = ctx.jsval_local_slots.get(p) {
                    writeln!(self.out, "    _rslots[{slot}] = _p_l{};", p.0)?;
                }
            }
            writeln!(self.out, "    TachyonRootFrame _rframe;")?;
            writeln!(
                self.out,
                "    tachyon_shadow_push(cx, &_rframe, _rslots, {}U);",
                ctx.fixed_root_slots
            )?;
        }

        self.out.push_str(&body_buf);

        writeln!(self.out, "    goto L_fn_ret;")?;
        writeln!(self.out, "L_fn_ret:")?;
        for soa in &func.soa_arrays {
            writeln!(self.out, "    tachyon_soa_free(&_soa_{});", soa.id.0)?;
        }
        if total_root_slots > 0 {
            writeln!(self.out, "    tachyon_shadow_pop(cx, &_rframe);")?;
        }
        if func.return_type != ValType::None {
            writeln!(self.out, "    if (_out) *_out = _ret_val;")?;
        }
        writeln!(self.out, "    return TACHYON_ABI_STATUS_OK;")?;
        writeln!(self.out, "L_fn_err:")?;
        for soa in &func.soa_arrays {
            writeln!(self.out, "    tachyon_soa_free(&_soa_{});", soa.id.0)?;
        }
        if total_root_slots > 0 {
            writeln!(self.out, "    tachyon_shadow_pop(cx, &_rframe);")?;
        }
        writeln!(self.out, "    return _st;")?;
        writeln!(self.out, "}}")?;

        // Emit unified tachyon_aot_entry_fn wrapper
        writeln!(
            self.out,
            "static TachyonAbiStatus_t tachyon_entry_{}(void *cx, uint64_t this_val, uint64_t const *args_ptr, size_t argc, uint64_t *out_val) {{",
            func.id.0
        )?;
        writeln!(
            self.out,
            "    (void)cx; (void)this_val; (void)args_ptr; (void)argc;"
        )?;
        writeln!(
            self.out,
            "    TachyonAbiStatus_t _st = TACHYON_ABI_STATUS_OK;"
        )?;
        for (idx, p) in func.params.iter().enumerate() {
            let decl = &func.locals[p.0 as usize];
            writeln!(
                self.out,
                "    uint64_t _raw_p{idx} = ({idx}U < argc && args_ptr != NULL) ? args_ptr[{idx}U] : TACHYON_VAL_UNDEFINED;"
            )?;
            match decl.ty {
                ValType::JsVal => writeln!(self.out, "    uint64_t _p{idx} = _raw_p{idx};")?,
                ValType::I32 => {
                    writeln!(
                        self.out,
                        "    int32_t _p{idx} = tachyon_unbox_i32_fast(cx, _raw_p{idx}, &_st);"
                    )?;
                    writeln!(
                        self.out,
                        "    if (_st != TACHYON_ABI_STATUS_OK) return _st;"
                    )?;
                }
                ValType::U32 => {
                    writeln!(
                        self.out,
                        "    uint32_t _p{idx} = (uint32_t)tachyon_unbox_i32_fast(cx, _raw_p{idx}, &_st);"
                    )?;
                    writeln!(
                        self.out,
                        "    if (_st != TACHYON_ABI_STATUS_OK) return _st;"
                    )?;
                }
                ValType::F64 => {
                    writeln!(
                        self.out,
                        "    double _p{idx} = tachyon_unbox_f64_fast(cx, _raw_p{idx}, &_st);"
                    )?;
                    writeln!(
                        self.out,
                        "    if (_st != TACHYON_ABI_STATUS_OK) return _st;"
                    )?;
                }
                ValType::Ptr => writeln!(
                    self.out,
                    "    void *_p{idx} = (void *)(uintptr_t)_raw_p{idx};"
                )?,
                ValType::None => {}
            }
        }
        if func.return_type != ValType::None {
            writeln!(
                self.out,
                "    {} _res = {};",
                c_type(func.return_type),
                c_zero(func.return_type)
            )?;
        }
        write!(self.out, "    _st = tachyon_fn_{}(cx, this_val", func.id.0)?;
        for idx in 0..func.params.len() {
            write!(self.out, ", _p{idx}")?;
        }
        if func.return_type != ValType::None {
            write!(self.out, ", &_res")?;
        }
        writeln!(self.out, ");")?;
        writeln!(
            self.out,
            "    if (_st != TACHYON_ABI_STATUS_OK) return _st;"
        )?;
        writeln!(self.out, "    if (out_val) {{")?;
        match func.return_type {
            ValType::None => writeln!(self.out, "        *out_val = TACHYON_VAL_UNDEFINED;")?,
            ValType::I32 => writeln!(self.out, "        *out_val = tachyon_box_i32(_res);")?,
            ValType::U32 => writeln!(self.out, "        *out_val = tachyon_box_u32(_res);")?,
            ValType::F64 => writeln!(self.out, "        *out_val = tachyon_box_f64(_res);")?,
            ValType::JsVal => writeln!(self.out, "        *out_val = _res;")?,
            ValType::Ptr => writeln!(self.out, "        *out_val = (uint64_t)(uintptr_t)_res;")?,
        }
        writeln!(self.out, "    }}")?;
        writeln!(self.out, "    return TACHYON_ABI_STATUS_OK;")?;
        writeln!(self.out, "}}")?;
        Ok(())
    }

    pub(super) fn emit_refresh_fast_arrays(
        &mut self,
        ctx: &FnEmitCtx<'_>,
        indent: usize,
    ) -> Result<(), CBackendError> {
        if ctx.fast_arrays.is_empty() && ctx.fast_objects.is_empty() {
            return Ok(());
        }
        let pad = "    ".repeat(indent);
        for (lid, fo) in &ctx.fast_objects {
            let lexpr = ctx.local_expr(*lid);
            writeln!(
                self.out,
                "{pad}{ptr} = tachyon_hoist_obj_slots(cx, {lexpr}, tachyon_shape_cache_{sh}, tachyon_shape_epoch_{sh}, {ms}U);",
                ptr = fo.ptr_var,
                sh = fo.shape.0,
                ms = fo.min_slots
            )?;
        }
        for (lid, fb) in &ctx.fast_arrays {
            let lexpr = ctx.local_expr(*lid);
            match fb.typed {
                None => writeln!(
                    self.out,
                    "{pad}if (!tachyon_array_fast_buf(cx, {lexpr}, &{}, &{})) {{ {} = NULL; {} = 0U; }}",
                    fb.ptr_var, fb.len_var, fb.ptr_var, fb.len_var
                )?,
                Some(_) => writeln!(
                    self.out,
                    "{pad}if (!tachyon_ta_fast_buf(cx, {lexpr}, &{}, &{})) {{ {} = NULL; {} = 0U; }}",
                    fb.ptr_var, fb.len_var, fb.ptr_var, fb.len_var
                )?,
            }
        }
        Ok(())
    }

    pub(super) fn emit_err_jump(&mut self, ctx: &FnEmitCtx<'_>, indent: usize) -> Result<(), CBackendError> {
        let pad = "    ".repeat(indent);
        if let Some(target) = ctx.catch_targets.last() {
            writeln!(
                self.out,
                "{pad}if (_st != TACHYON_ABI_STATUS_OK) goto {target};"
            )?;
        } else {
            writeln!(
                self.out,
                "{pad}if (_st != TACHYON_ABI_STATUS_OK) goto L_fn_err;"
            )?;
        }
        Ok(())
    }

    pub(super) fn push_temp_root(
        &mut self,
        ctx: &mut FnEmitCtx<'_>,
        val: &str,
        indent: usize,
    ) -> Result<(), CBackendError> {
        if !ctx.needs_temp_root(val) {
            return Ok(());
        }
        let pad = "    ".repeat(indent);
        let slot = ctx.fixed_root_slots + ctx.active_temp_roots.len();
        ctx.active_temp_roots.push(val.to_owned());
        ctx.max_temp_slots = ctx.max_temp_slots.max(ctx.active_temp_roots.len());
        writeln!(self.out, "{pad}_rslots[{slot}] = {val};")?;
        writeln!(self.out, "{pad}_rframe.count = {}U;", slot + 1)?;
        Ok(())
    }

    pub(super) fn restore_temp_roots(
        &mut self,
        ctx: &mut FnEmitCtx<'_>,
        saved_len: usize,
        indent: usize,
    ) -> Result<(), CBackendError> {
        if ctx.active_temp_roots.len() > saved_len {
            ctx.active_temp_roots.truncate(saved_len);
            let pad = "    ".repeat(indent);
            writeln!(
                self.out,
                "{pad}_rframe.count = {}U;",
                ctx.fixed_root_slots + saved_len
            )?;
        }
        Ok(())
    }

    /// Ensures any non-local, potentially-heap temporary `JsVal`s in `extra_roots`
    /// are stored in the function's shadow root frame across the safepoint (zero FFI).
    pub(super) fn emit_root_enter(
        &mut self,
        ctx: &mut FnEmitCtx<'_>,
        _sp: Option<SafepointId>,
        extra_roots: &[String],
        indent: usize,
    ) -> Result<usize, CBackendError> {
        let saved = ctx.active_temp_roots.len();
        let pad = "    ".repeat(indent);
        for r in extra_roots {
            if !ctx.needs_temp_root(r) {
                continue;
            }
            let slot = ctx.fixed_root_slots + ctx.active_temp_roots.len();
            ctx.active_temp_roots.push(r.clone());
            ctx.max_temp_slots = ctx.max_temp_slots.max(ctx.active_temp_roots.len());
            writeln!(self.out, "{pad}_rslots[{slot}] = {r};")?;
        }
        if ctx.active_temp_roots.len() > saved {
            writeln!(
                self.out,
                "{pad}_rframe.count = {}U;",
                ctx.fixed_root_slots + ctx.active_temp_roots.len()
            )?;
        }
        Ok(saved)
    }

    pub(super) fn emit_root_exit(
        &mut self,
        ctx: &mut FnEmitCtx<'_>,
        saved: usize,
        indent: usize,
    ) -> Result<(), CBackendError> {
        self.restore_temp_roots(ctx, saved, indent)
    }

    // Only speculate on pure local loads and dense reads at the same index.
    // A failed guard has no observable effects; the full JS expression follows.
    pub(super) fn dense_number(
        ctx: &FnEmitCtx<'_>,
        expr: &Expr,
        index: LocalId,
        idx: &str,
        guards: &mut Vec<String>,
    ) -> Option<String> {
        let bits = match &expr.kind {
            ExprKind::Local(id) if expr.ty == ValType::JsVal => ctx.local_expr(*id),
            ExprKind::ElemGet {
                container,
                index: key,
                typed: None,
                ..
            } if matches!(key.kind, ExprKind::Local(id) if id == index) => {
                let ExprKind::Local(id) = container.kind else {
                    return None;
                };
                let buf = ctx.fast_arrays.get(&id)?;
                if buf.typed.is_some() {
                    return None;
                }
                guards.push(format!("(uint32_t){idx} < {}", buf.len_var));
                format!("{}[(uint32_t){idx}]", buf.ptr_var)
            }
            ExprKind::Unary {
                op: UnOp::JsToNumber,
                arg,
                ..
            }
            | ExprKind::Convert {
                op: ConvertOp::BoxF64,
                arg,
            } => {
                return Self::dense_number(ctx, arg, index, idx, guards);
            }
            ExprKind::Binary { op, lhs, rhs, .. } => {
                let symbol = match op {
                    BinOp::JsAdd | BinOp::Add => "+",
                    BinOp::Sub => "-",
                    BinOp::Mul => "*",
                    BinOp::Div => "/",
                    _ => return None,
                };
                let left = Self::dense_number(ctx, lhs, index, idx, guards)?;
                let right = Self::dense_number(ctx, rhs, index, idx, guards)?;
                return Some(format!("({left} {symbol} {right})"));
            }
            _ => return None,
        };
        guards.push(format!("{bits} < TACHYON_BOXED_MIN"));
        Some(format!("tachyon_raw_double({bits})"))
    }


    fn emit_main_harness(&mut self, uses_hybrid_fallback: bool) -> Result<(), CBackendError> {
        writeln!(self.out, "\n/* Standalone Linux native entry harness */")?;

        // Only a module with fallback functions carries the interpreter path:
        // the fallback source, the name bindings and the hybrid runner.
        let mut bindings = Vec::new();
        if uses_hybrid_fallback {
            let fallback_src = self.config.fallback_js_source.as_deref().unwrap_or("");
            let escaped = escape_c_bytes(fallback_src.as_bytes());
            writeln!(
                self.out,
                "static const uint8_t tachyon_fallback_src_bytes[] = \"{escaped}\";"
            )?;
            writeln!(
                self.out,
                "static const TachyonAbiStr_t tachyon_fallback_src = {{ tachyon_fallback_src_bytes, {}U }};",
                fallback_src.len()
            )?;

            // Emit named compiled function bindings for hybrid interpreter <-> AOT dispatch
            for f in &self.module.functions {
                if f.is_compiled()
                    && let Some(name) = &f.name
                    && name != "<entry>"
                {
                    bindings.push((f.id, name.as_str()));
                }
            }
            if bindings.is_empty() {
                writeln!(
                    self.out,
                    "static const TachyonAbiFuncBinding_t *tachyon_func_bindings = NULL;"
                )?;
            } else {
                writeln!(
                    self.out,
                    "static const TachyonAbiFuncBinding_t tachyon_func_bindings[{}] = {{",
                    bindings.len()
                )?;
                for (fid, name) in &bindings {
                    let esc = escape_c_bytes(name.as_bytes());
                    writeln!(
                        self.out,
                        "    {{ {{ (const uint8_t *)\"{esc}\", {}U }}, (const void *)(uintptr_t)tachyon_entry_{} }},",
                        name.len(),
                        fid.0
                    )?;
                }
                writeln!(self.out, "}};")?;
            }
        }

        let entry_ptr = match self.module.entry_function {
            Some(eid) if self.module.functions[eid.0 as usize].is_compiled() => {
                format!("(const void *)(uintptr_t)tachyon_entry_{}", eid.0)
            }
            _ => "NULL".to_owned(),
        };

        writeln!(self.out, "int main(void) {{")?;
        if uses_hybrid_fallback {
            writeln!(
                self.out,
                "    void *rt = tachyon_rt_new(TACHYON_GC_STRESS_INTERVAL);"
            )?;
        } else {
            writeln!(self.out, "    void *rt = tachyon_rt_new_aot(NULL);")?;
        }
        writeln!(self.out, "    if (!rt) return 1;")?;
        writeln!(self.out, "    uint64_t out_val = TACHYON_VAL_UNDEFINED;")?;
        if uses_hybrid_fallback {
            writeln!(
                self.out,
                "    int32_t rc = tachyon_rt_run_main(rt, {entry_ptr}, tachyon_fallback_src, tachyon_func_bindings, {}U, {}, &out_val);",
                bindings.len(),
                i32::from(uses_hybrid_fallback)
            )?;
            writeln!(self.out, "    tachyon_rt_free(rt);")?;
        } else {
            writeln!(
                self.out,
                "    int32_t rc = tachyon_rt_run_aot_entry(rt, {entry_ptr}, &out_val);"
            )?;
            writeln!(self.out, "    tachyon_rt_free_aot(rt);")?;
        }
        writeln!(self.out, "    return (int)rc;")?;
        writeln!(self.out, "}}")?;
        Ok(())
    }
}

