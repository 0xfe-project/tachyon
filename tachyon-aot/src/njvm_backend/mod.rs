//! Direct native AOT backend targeting NJVM-IR v2 + `aot-core` (no C compiler needed
//! to emit object code).
//!
//! Implements `AotBackend` and compiles a validated `AotModule` into a relocatable
//! object file (`.o`) ready to link against `libtachyon_abi.a`.

mod abi;
mod expr;
mod expr_access;
mod expr_calls;
mod ho_fast;
mod ir_helpers;
mod loop_versioning;
mod stmt;

use std::collections::{HashMap, HashSet};
use std::fmt;

use aot_core::emit_artifact_object;
use codegen_core::{OptimizationLevel, TargetSpec};
use njvm_ir::{Export, ExportKind, Expr as NExpr, MemType, Op, TargetLayout, Type};

use crate::backend::AotBackend;
use crate::helpers::stmts_use_this;
use crate::ir::{LabelId, LocalId, ShapeDescId, SoaId, StringId, ValType};
use crate::module::{AotFunction, AotModule, FunctionLowering};

use abi::{
    ModuleBuilder, PROP_IC_SIZE, ROOT_FRAME_COUNT, ROOT_FRAME_SIZE, SHAPE_NONE, SOA_BUF_SIZE,
    SOA_CAP, SOA_DATA, SOA_FIELDS, SOA_INLINE_CAP, SOA_INLINE_PTR, SOA_LEN, STATUS_OK,
    VAL_UNDEFINED, val_type_to_njvm,
};
use ir_helpers::{
    FnBuilder, bin, box_i32_expr, box_u32_expr, c_f64, c_i32, c_null, c_u32, c_u64, call_c_op,
    conv, lget, lset, ptr_add_const, store,
};

/// Precompiled single-platform GPU kernel payload embedded into an AOT image's
/// `.rodata.__njvm_gpu_<sym>` section (40-byte `njvm_gpu_desc_t` + inline shader blob).
#[derive(Clone, Debug)]
pub struct PrecompiledGpuKernel {
    pub name: String,
    /// `NJVM_GPU_FORMAT_SPIRV` (1) on Linux/Windows or `NJVM_GPU_FORMAT_MSL` (2) on macOS/iOS.
    pub format: u32,
    pub workgroup_size: [u32; 3],
    pub param_size: u32,
    /// Raw shader bytes (SPIR-V words in LE, or NUL-terminated UTF-8 MSL).
    pub blob: Vec<u8>,
    /// Shader byte length (excluding trailing NUL for MSL).
    pub blob_len: u64,
}

/// Configuration for `NjvmBackend`.
#[derive(Clone, Debug)]
pub struct NjvmBackendConfig {
    /// Emit a standalone C-ABI `main()` symbol that boots the Tachyon runtime.
    pub emit_main: bool,
    /// Original JavaScript source embedded when hybrid fallback is needed.
    pub fallback_js_source: Option<String>,
    /// Install the `tachyon:gpu` module on startup even when no kernels are precompiled.
    pub enable_gpu_runtime: bool,
    /// Precompiled single-platform GPU kernels embedded in `.rodata.__njvm_gpu_<sym>`.
    pub precompiled_gpu_kernels: Vec<PrecompiledGpuKernel>,
    /// GC stress collection interval passed to `tachyon_rt_new`.
    pub gc_stress_interval: u32,
    /// Target platform spec (defaults to host Linux x86_64/arm64).
    pub target: TargetSpec,
    /// NJVM optimization level.
    pub opt_level: OptimizationLevel,
}

impl Default for NjvmBackendConfig {
    fn default() -> Self {
        Self {
            emit_main: false,
            fallback_js_source: None,
            enable_gpu_runtime: false,
            precompiled_gpu_kernels: Vec::new(),
            gc_stress_interval: 0,
            target: host_target_spec(),
            opt_level: OptimizationLevel::O2,
        }
    }
}

/// Returns the default native `TargetSpec` for the current compilation host.
#[must_use]
pub fn host_target_spec() -> TargetSpec {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        TargetSpec::linux_x86_64_native()
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        TargetSpec::linux_arm64_native()
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        TargetSpec::darwin_arm64_aot()
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        TargetSpec::darwin_x86_64_aot()
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        TargetSpec::windows_x86_64_aot()
    }
    #[cfg(all(target_os = "windows", target_arch = "aarch64"))]
    {
        TargetSpec::windows_arm64_aot()
    }
    #[cfg(not(any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "aarch64"),
    )))]
    {
        TargetSpec::linux_x86_64_native()
    }
}

fn target_layout_for(spec: TargetSpec) -> TargetLayout {
    use codegen_core::target::{TargetArch, TargetOs};
    match (spec.os, spec.arch) {
        (TargetOs::Linux, TargetArch::X86_64) => TargetLayout::linux_x86_64(),
        (TargetOs::Linux, TargetArch::AArch64) => TargetLayout::linux_arm64(),
        (TargetOs::Darwin, TargetArch::X86_64) => TargetLayout::darwin_x86_64(),
        (TargetOs::Darwin, TargetArch::AArch64) => TargetLayout::darwin_arm64(),
        (TargetOs::Ios, TargetArch::AArch64) => TargetLayout::ios_arm64(),
        (TargetOs::Windows, TargetArch::X86_64) => TargetLayout::windows_x86_64(),
        (TargetOs::Windows, TargetArch::AArch64) => TargetLayout::windows_arm64(),
        _ => TargetLayout::linux_x86_64(),
    }
}

/// Output produced by `NjvmBackend::emit`.
#[derive(Clone, Debug)]
pub struct NjvmBackendOutput {
    /// Relocatable object file bytes (ELF64 / Mach-O 64 / PE-COFF 64).
    pub object_bytes: Vec<u8>,
    /// Linkerless `Tachyon Image v1` bytes (present when `emit_main` is true and arch is supported).
    pub image_bytes: Option<Vec<u8>>,
    pub compiled_functions: usize,
    pub fallback_functions: usize,
    pub uses_hybrid_fallback: bool,
}

/// Errors emitted by `NjvmBackend`.
#[derive(Clone, Debug)]
pub struct NjvmBackendError {
    pub message: String,
}

impl fmt::Display for NjvmBackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for NjvmBackendError {}

impl From<String> for NjvmBackendError {
    fn from(message: String) -> Self {
        Self { message }
    }
}

/// Native NJVM-IR AOT backend implementing `AotBackend`.
#[derive(Clone, Debug, Default)]
pub struct NjvmBackend {
    pub config: NjvmBackendConfig,
}

impl NjvmBackend {
    #[must_use]
    pub fn new(config: NjvmBackendConfig) -> Self {
        Self { config }
    }
}

impl AotBackend for NjvmBackend {
    type Output = NjvmBackendOutput;
    type Error = NjvmBackendError;

    fn name(&self) -> &'static str {
        "njvm"
    }

    fn emit(&self, module: &AotModule) -> Result<Self::Output, Self::Error> {
        let mut emitter = NjvmEmitter::new(module, &self.config);
        emitter.emit_module()
    }
}

/// Per-string static storage globals in the NJVM module.
#[derive(Clone, Copy, Debug)]
pub(in crate::njvm_backend) struct StringGlobals {
    pub(in crate::njvm_backend) bytes_gid: u32,
    pub(in crate::njvm_backend) len: u64,
    pub(in crate::njvm_backend) cached_val_gid: u32,
    pub(in crate::njvm_backend) cached_hv_gid: u32,
}

/// Per-shape static storage globals in the NJVM module.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(in crate::njvm_backend) struct ShapeGlobals {
    pub(in crate::njvm_backend) keys_count: usize,
    pub(in crate::njvm_backend) shape_cache_gid: u32,
    pub(in crate::njvm_backend) shape_epoch_gid: u32,
}

/// Hoisted dense array / typed-array buffer locals inside a loop.
#[derive(Clone, Debug)]
pub(in crate::njvm_backend) struct FastBufLocals {
    pub(in crate::njvm_backend) ptr_local: u32,
    pub(in crate::njvm_backend) len_local: u32,
    pub(in crate::njvm_backend) typed: Option<tachyon_frontend::TypedArrayKind>,
}

/// Hoisted shape-guarded object slots pointer inside a loop.
#[derive(Clone, Debug)]
pub(in crate::njvm_backend) struct FastObjLocals {
    pub(in crate::njvm_backend) ptr_local: u32,
    pub(in crate::njvm_backend) shape: ShapeDescId,
    pub(in crate::njvm_backend) min_slots: u32,
}

/// Stack-frame offsets for an escape-analyzed SoA buffer in a function.
#[derive(Clone, Copy, Debug)]
pub(in crate::njvm_backend) struct SoaFrameBinding {
    pub(in crate::njvm_backend) buf_off: u32,
    pub(in crate::njvm_backend) inline_off: u32,
    pub(in crate::njvm_backend) fields: u32,
}

/// Active `try ... finally` frame used to intercept abrupt completions (`return`, `break`, `continue`).
/// `pending_kind` values: 0 = normal, 1 = exception, 2 = return, 3.. = indexed break/continue exits.
#[derive(Clone, Debug)]
pub(in crate::njvm_backend) struct FinallyFrame {
    pub(in crate::njvm_backend) finally_lbl: njvm_ir::LabelId,
    pub(in crate::njvm_backend) pending_kind: u32,
    pub(in crate::njvm_backend) break_depth: usize,
    pub(in crate::njvm_backend) continue_depth: usize,
    pub(in crate::njvm_backend) exit_targets: Vec<njvm_ir::LabelId>,
}

/// Loop-hoisted SoA buffer metadata (data pointer, length, capacity) when the loop never resizes the SoA.
#[derive(Clone, Copy, Debug)]
pub(in crate::njvm_backend) struct HoistedSoaLocals {
    pub(in crate::njvm_backend) data_local: u32,
    pub(in crate::njvm_backend) len_local: u32,
    pub(in crate::njvm_backend) cap_u64_local: u32,
}

/// Scalar-replaced non-escaping iterator result `{ value, done }` for `r = g.next([arg])`.
#[derive(Clone, Copy, Debug)]
pub(in crate::njvm_backend) struct ScalarIterResult {
    /// Shadow root slot holding `r.value` (JsVal, GC-rooted).
    pub(in crate::njvm_backend) val_root_slot: u32,
    /// NJVM I32 local holding `r.done` (0 = false, 1 = true).
    pub(in crate::njvm_backend) done_local: u32,
    /// Generator local `g` this result comes from.
    pub(in crate::njvm_backend) gen_local: LocalId,
}

/// Inline cache locals for a devirtualized AOT generator local `g`.
#[derive(Clone, Copy, Debug)]
pub(in crate::njvm_backend) struct FastGenCache {
    pub(in crate::njvm_backend) resume_idx: u32,
    /// Cached direct pointer to `slots[FRAME_SLOTS..]` (null when unprimed/invalid).
    pub(in crate::njvm_backend) slots_ptr_local: u32,
    /// Cached generator object `ShapeId`.
    pub(in crate::njvm_backend) shape_local: u32,
    /// Cached `AotHeapView::proto_epoch`.
    pub(in crate::njvm_backend) epoch_local: u32,
}

/// Coroutine resume-function emission context (present only inside a coroutine's resume function).
pub(in crate::njvm_backend) struct CoroResumeCtx {
    /// Param 1: `slots_ptr: Ptr` (direct pointer to slots[FRAME_SLOTS..]; slot 0 = sm_state SMI, slot 1 = _this, slots 2.. = locals).
    pub(in crate::njvm_backend) slots_ptr_local: u32,
    /// Param 2: `input_val: U64` (resumption value: next/fulfilled/return/throw arg).
    pub(in crate::njvm_backend) input_val_local: u32,
    /// Param 3: `resume_mode: U32` (0=Start, 1=Next, 2=Return, 3=Throw).
    pub(in crate::njvm_backend) resume_mode_local: u32,

    /// Local holding the current `out_kind: u32` to write at `done_label`.
    pub(in crate::njvm_backend) out_kind_local: u32,
    /// Pre-allocated resume label per `state_id` (1..=N).
    pub(in crate::njvm_backend) resume_labels: HashMap<u32, njvm_ir::LabelId>,
    /// Slot index in AotSuspendFrame for each IR local (0-indexed after `_this` at slot 0).
    pub(in crate::njvm_backend) local_frame_slots: HashMap<LocalId, u32>,
    /// Locals live across each suspend point (state_id -> sorted live LocalIds).
    pub(in crate::njvm_backend) live_at_state: HashMap<u32, Vec<LocalId>>,
}

/// Per-function emission state.
#[allow(dead_code)]
pub(in crate::njvm_backend) struct FnCtx<'a> {
    pub(in crate::njvm_backend) func: &'a AotFunction,
    pub(in crate::njvm_backend) cx_local: u32,
    pub(in crate::njvm_backend) this_local: u32,
    /// Optional out-pointer param (for functions returning non-void).
    pub(in crate::njvm_backend) out_ptr_local: Option<u32>,
    /// Local holding the current `TachyonAbiStatus` (`i32`).
    pub(in crate::njvm_backend) st_local: u32,
    /// Local holding the return value before jumping to `done_label`.
    pub(in crate::njvm_backend) ret_val_local: Option<u32>,
    /// Jump target for normal return (cleans up SoA + pops shadow frame + writes `*_out`).
    pub(in crate::njvm_backend) done_label: njvm_ir::LabelId,
    /// Jump target for error propagation (cleans up SoA + pops shadow frame + returns `_st`).
    pub(in crate::njvm_backend) err_label: njvm_ir::LabelId,
    /// Non-JsVal IR locals mapped to NJVM local indices.
    pub(in crate::njvm_backend) scalar_locals: HashMap<LocalId, u32>,
    /// JsVal IR locals stored directly in `_rslots[slot]` in the stack frame.
    pub(in crate::njvm_backend) jsval_root_slots: HashMap<LocalId, u32>,
    /// Optional fixed slot in `_rslots` for `_this`.
    pub(in crate::njvm_backend) this_root_slot: Option<u32>,
    /// Frame byte offset of `TachyonRootFrame` (when `total_root_slots > 0`).
    pub(in crate::njvm_backend) root_frame_off: Option<u32>,
    /// Frame byte offset of `uint64_t _rslots[N]`.
    pub(in crate::njvm_backend) root_slots_off: Option<u32>,
    pub(in crate::njvm_backend) fixed_root_slots: u32,
    pub(in crate::njvm_backend) active_temp_roots: u32,
    pub(in crate::njvm_backend) max_temp_roots: u32,
    /// Total reserved root slots capacity in `_rslots`.
    pub(in crate::njvm_backend) total_root_capacity: u32,
    /// Reusable scratch stack slots for passing pointers to C runtime helpers.
    pub(in crate::njvm_backend) scratch_u64_off: u32,
    pub(in crate::njvm_backend) scratch_f64_off: u32,
    pub(in crate::njvm_backend) scratch_u32_off: u32,
    pub(in crate::njvm_backend) scratch_ptr_off: u32,
    pub(in crate::njvm_backend) scratch_u8_off: u32,
    /// Break / continue / catch label stacks.
    pub(in crate::njvm_backend) break_targets: Vec<(Option<LabelId>, njvm_ir::LabelId)>,
    pub(in crate::njvm_backend) continue_targets: Vec<(Option<LabelId>, njvm_ir::LabelId)>,
    pub(in crate::njvm_backend) catch_targets: Vec<njvm_ir::LabelId>,
    /// Active `try ... finally` frames for abrupt completion interception (return/break/continue).
    pub(in crate::njvm_backend) finally_stack: Vec<FinallyFrame>,
    /// Hoisted buffers active in the current loop nest.
    pub(in crate::njvm_backend) fast_arrays: HashMap<LocalId, FastBufLocals>,
    pub(in crate::njvm_backend) fast_objects: HashMap<LocalId, FastObjLocals>,
    /// Escape-analyzed SoA buffers in this function.
    pub(in crate::njvm_backend) soa_bindings: HashMap<SoaId, SoaFrameBinding>,
    /// Hoisted SoA metadata locals active in the current non-resizing loop nest.
    pub(in crate::njvm_backend) fast_soas: HashMap<SoaId, HoistedSoaLocals>,
    /// True if any Try catch handler wrote to the shadow root frame.
    pub(in crate::njvm_backend) root_frame_touched: bool,
    /// When true, the shadow root frame is NOT pushed in the function prologue/epilogue;
    /// instead, cold slow paths lazily push/pop it around GC-capable calls.
    pub(in crate::njvm_backend) lazy_shadow_frame: bool,
    /// Optional single read-only `JsVal` parameter kept in a register under `lazy_shadow_frame`,
    /// spilled to slot 0 only when a cold slow path pushes the lazy shadow frame.
    pub(in crate::njvm_backend) lazy_shadow_param: Option<u32>,
    /// Present when emitting the state-machine `resume` function of a coroutine.
    pub(in crate::njvm_backend) coro: Option<CoroResumeCtx>,
    /// Scalar-replaced non-escaping `{ value, done }` locals from `g.next([arg])`.
    pub(in crate::njvm_backend) scalar_iter_results: HashMap<LocalId, ScalarIterResult>,
    /// Devirtualized AOT generator caches keyed by generator local `g`.
    pub(in crate::njvm_backend) fast_gens: HashMap<LocalId, FastGenCache>,
}

impl<'a> FnCtx<'a> {
    pub(in crate::njvm_backend) fn err_target(&self) -> njvm_ir::LabelId {
        self.catch_targets.last().copied().unwrap_or(self.err_label)
    }

    #[allow(dead_code)]
    pub(in crate::njvm_backend) fn find_break(
        &self,
        label: Option<LabelId>,
    ) -> Option<njvm_ir::LabelId> {
        match label {
            None => self.break_targets.last().map(|(_, l)| *l),
            Some(target) => self
                .break_targets
                .iter()
                .rev()
                .find(|(lbl, _)| *lbl == Some(target))
                .map(|(_, l)| *l),
        }
    }

    #[allow(dead_code)]
    pub(in crate::njvm_backend) fn find_continue(
        &self,
        label: Option<LabelId>,
    ) -> Option<njvm_ir::LabelId> {
        match label {
            None => self.continue_targets.last().map(|(_, l)| *l),
            Some(target) => self
                .continue_targets
                .iter()
                .rev()
                .find(|(lbl, _)| *lbl == Some(target))
                .map(|(_, l)| *l),
        }
    }

    /// Reads an IR local as an NJVM `Expr`.
    pub(in crate::njvm_backend) fn read_local(&self, fb: &FnBuilder, lid: LocalId) -> NExpr {
        if let Some(&slot) = self.jsval_root_slots.get(&lid) {
            let slots_off = self.root_slots_off.expect("root_slots_off");
            ir_helpers::load_u64(fb.frame_ptr(slots_off + slot * 8), 0)
        } else {
            let idx = *self
                .scalar_locals
                .get(&lid)
                .unwrap_or_else(|| panic!("missing scalar local {:?}", lid));
            lget(idx)
        }
    }

    /// Writes an NJVM `Expr` into an IR local.
    pub(in crate::njvm_backend) fn write_local(
        &self,
        fb: &mut FnBuilder,
        lid: LocalId,
        val: NExpr,
    ) {
        if let Some(&slot) = self.jsval_root_slots.get(&lid) {
            let slots_off = self.root_slots_off.expect("root_slots_off");
            fb.emit(store(
                MemType::I64,
                fb.frame_ptr(slots_off + slot * 8),
                val,
                0,
                8,
            ));
        } else {
            let idx = *self
                .scalar_locals
                .get(&lid)
                .unwrap_or_else(|| panic!("missing scalar local {:?}", lid));
            fb.emit(lset(idx, val));
        }
    }

    /// Reads `_this` (from root slot if rooted, otherwise from param).
    pub(in crate::njvm_backend) fn read_this(&self, fb: &FnBuilder) -> NExpr {
        if let Some(slot) = self.this_root_slot {
            let slots_off = self.root_slots_off.expect("root_slots_off");
            ir_helpers::load_u64(fb.frame_ptr(slots_off + slot * 8), 0)
        } else {
            lget(self.this_local)
        }
    }

    /// Pushes temporary `JsVal` expressions into the shadow root frame across a safepoint.
    pub(in crate::njvm_backend) fn push_temp_roots(
        &mut self,
        fb: &mut FnBuilder,
        vals: &[NExpr],
    ) -> u32 {
        let saved = self.active_temp_roots;
        if vals.is_empty()
            && !(self.lazy_shadow_frame && saved == 0 && self.lazy_shadow_param.is_some())
        {
            return saved;
        }
        let Some(slots_off) = self.root_slots_off else {
            return saved;
        };
        let Some(frame_off) = self.root_frame_off else {
            return saved;
        };
        if self.lazy_shadow_frame
            && saved == 0
            && let Some(p_local) = self.lazy_shadow_param
        {
            fb.emit(store(
                MemType::I64,
                fb.frame_ptr(slots_off),
                lget(p_local),
                0,
                8,
            ));
        }
        for v in vals {
            let slot = self.fixed_root_slots + self.active_temp_roots;
            debug_assert!(
                slot < self.total_root_capacity,
                "temp root overflow: slot={slot} cap={}",
                self.total_root_capacity
            );
            fb.emit(store(
                MemType::I64,
                fb.frame_ptr(slots_off + slot * 8),
                v.clone(),
                0,
                8,
            ));
            self.active_temp_roots += 1;
            self.max_temp_roots = self.max_temp_roots.max(self.active_temp_roots);
        }
        let new_count = self.fixed_root_slots + self.active_temp_roots;
        if self.lazy_shadow_frame && saved == 0 {
            fb.emit_shadow_push(self.cx_local, frame_off, slots_off, new_count);
            // Ensure active_temp_roots > 0 if vals was empty (so pop_temp_roots pops the frame).
            if self.active_temp_roots == 0 {
                self.active_temp_roots = 1;
                self.max_temp_roots = self.max_temp_roots.max(1);
            }
        } else {
            fb.emit(store(
                MemType::I32,
                fb.frame_ptr(frame_off),
                c_u32(new_count),
                ROOT_FRAME_COUNT,
                4,
            ));
        }
        saved
    }

    /// Restores the shadow root frame count to `saved`.
    pub(in crate::njvm_backend) fn pop_temp_roots(&mut self, fb: &mut FnBuilder, saved: u32) {
        if self.active_temp_roots > saved {
            self.active_temp_roots = saved;
            if let Some(frame_off) = self.root_frame_off {
                if self.lazy_shadow_frame && saved == 0 {
                    fb.emit_shadow_pop(self.cx_local, frame_off);
                } else {
                    let new_count = self.fixed_root_slots + saved;
                    fb.emit(store(
                        MemType::I32,
                        fb.frame_ptr(frame_off),
                        c_u32(new_count),
                        ROOT_FRAME_COUNT,
                        4,
                    ));
                }
            }
        }
    }
}

#[allow(dead_code)]
pub(in crate::njvm_backend) struct NjvmEmitter<'a> {
    pub(in crate::njvm_backend) aot_module: &'a AotModule,
    pub(in crate::njvm_backend) config: &'a NjvmBackendConfig,
    pub(in crate::njvm_backend) mb: ModuleBuilder,
    pub(in crate::njvm_backend) strings: Vec<StringGlobals>,
    pub(in crate::njvm_backend) shapes: Vec<ShapeGlobals>,
    /// Maps `AotFunction::id` -> `(direct_njvm_func_idx, entry_wrapper_njvm_func_idx)`.
    pub(in crate::njvm_backend) func_indices: HashMap<crate::ir::FuncId, (u32, u32)>,
    /// Maps coroutine `AotFunction::id` -> `resume_njvm_func_idx`.
    pub(in crate::njvm_backend) coro_resume_indices: HashMap<crate::ir::FuncId, u32>,
    /// Compiled functions that are pure & infallible (no GC, no throw, no `this`, no upvalues, no SoA)
    /// and therefore use a direct value-returning calling convention:
    /// `(...typed_params) -> ret_val` (or void) without `cx`, `_this`, `_out`, or shadow root frames.
    pub(in crate::njvm_backend) pure_fast_funcs: HashSet<crate::ir::FuncId>,
    /// Counter for unique per-site property IC symbols in `.data`.
    pub(in crate::njvm_backend) next_ic: u32,
    /// Counter for unique closure-cache symbols in `.data`.
    pub(in crate::njvm_backend) next_closure_cache: u32,
}

impl<'a> NjvmEmitter<'a> {
    fn new(aot_module: &'a AotModule, config: &'a NjvmBackendConfig) -> Self {
        let layout = target_layout_for(config.target);
        Self {
            aot_module,
            config,
            mb: ModuleBuilder::new(layout),
            strings: Vec::new(),
            shapes: Vec::new(),
            func_indices: HashMap::new(),
            coro_resume_indices: HashMap::new(),
            pure_fast_funcs: HashSet::new(),
            next_ic: 0,
            next_closure_cache: 0,
        }
    }

    pub(in crate::njvm_backend) fn alloc_prop_ic(&mut self) -> u32 {
        let id = self.next_ic;
        self.next_ic += 1;
        // Initialize: epoch=0, _pad=0, shapes=[SHAPE_NONE; 4], slots=[0; 4] (40 bytes)
        let mut bytes = vec![0u8; PROP_IC_SIZE as usize];
        for i in 0..4 {
            let off = 8 + i * 4;
            bytes[off..off + 4].copy_from_slice(&SHAPE_NONE.to_le_bytes());
        }
        self.mb.add_data(format!("__tachyon_ic_{id}"), &bytes, 8)
    }

    #[allow(dead_code)]
    pub(in crate::njvm_backend) fn alloc_zero_closure_cache(&mut self) -> (u32, u32) {
        let id = self.next_closure_cache;
        self.next_closure_cache += 1;
        let val_gid = self.mb.add_data(
            format!("__tachyon_clv_{id}"),
            &VAL_UNDEFINED.to_le_bytes(),
            8,
        );
        let hv_gid = self.mb.add_bss(format!("__tachyon_clhv_{id}"), 8, 8);
        (val_gid, hv_gid)
    }

    fn emit_module(&mut self) -> Result<NjvmBackendOutput, NjvmBackendError> {
        let mut compiled_functions = 0usize;
        let mut fallback_functions = 0usize;
        for f in &self.aot_module.functions {
            if f.is_compiled() {
                compiled_functions += 1;
            } else {
                fallback_functions += 1;
            }
        }
        let uses_hybrid_fallback = fallback_functions > 0
            || self.config.enable_gpu_runtime
            || !self.config.precompiled_gpu_kernels.is_empty()
            || self
                .aot_module
                .entry_function
                .and_then(|id| self.aot_module.functions.get(id.0 as usize))
                .is_some_and(|f| !f.is_compiled());

        // 1. Allocate static tables for strings & shapes
        self.emit_string_table();
        self.emit_shape_table();

        // 1b. Compute pure-infallible functions eligible for direct value-return calling convention.
        self.pure_fast_funcs = compute_pure_fast_funcs(self.aot_module);

        // 2. Reserve NJVM function indices for all compiled functions:
        //    each compiled AotFunction gets two NJVM functions:
        //    - direct: tachyon_fn_<id>(cx: Ptr, _this: U64, ...typed_params, [_out: Ptr]) -> I32
        //    - entry:  tachyon_entry_<id>(cx: Ptr, this_val: U64, args_ptr: Ptr, argc: U64, out_val: Ptr) -> I32
        let mut ordered_compiled: Vec<&AotFunction> = Vec::new();
        for f in &self.aot_module.functions {
            if f.is_compiled() {
                let direct_idx = self.mb.module.functions.len() as u32;
                let entry_idx = direct_idx + 1;
                self.func_indices.insert(f.id, (direct_idx, entry_idx));
                ordered_compiled.push(f);
                // Placeholders replaced after lowering so recursive / mutual direct calls resolve cleanly.
                self.mb
                    .module
                    .functions
                    .push(self.build_direct_placeholder(f));
                self.mb
                    .module
                    .functions
                    .push(self.build_entry_placeholder());
                if f.coroutine.is_coroutine() {
                    let resume_idx = self.mb.module.functions.len() as u32;
                    self.coro_resume_indices.insert(f.id, resume_idx);
                    self.mb
                        .module
                        .functions
                        .push(self.build_coro_resume_placeholder());
                }
            }
        }

        // 3. Emit each compiled function body + its unified ABI entry wrapper
        for f in ordered_compiled {
            let (direct_idx, entry_idx) = self.func_indices[&f.id];
            let direct_fn = if f.coroutine.is_coroutine() {
                let resume_idx = self.coro_resume_indices[&f.id];
                let resume_fn = self.emit_coro_resume_function(f)?;
                self.mb.module.functions[resume_idx as usize] = resume_fn;
                self.emit_coro_direct_wrapper(f, resume_idx)
            } else {
                self.emit_direct_function(f)?
            };
            let entry_fn = self.emit_entry_wrapper(f, direct_idx);
            self.mb.module.functions[direct_idx as usize] = direct_fn;
            self.mb.module.functions[entry_idx as usize] = entry_fn;
        }

        // 4. Emit standalone `main()` harness if requested
        if self.config.emit_main {
            let main_idx = self.mb.module.functions.len() as u32;
            let main_fn = self.emit_main_function(uses_hybrid_fallback);
            self.mb.module.functions.push(main_fn);
            self.mb.module.exports.push(Export {
                name: "main".to_owned(),
                kind: ExportKind::Function,
                index: main_idx,
            });
        }

        // 5. Verify NJVM-IR before codegen for clear diagnostics
        njvm_ir::verify_module(&self.mb.module).map_err(|e| NjvmBackendError {
            message: format!("NJVM-IR verification failed: {e}"),
        })?;

        let sections = self.mb.build_static_sections();
        let artifact = njvm::compile_artifact_with_sections(
            self.config.target,
            &self.mb.module,
            self.config.opt_level,
            sections,
        )
        .map_err(|e| NjvmBackendError {
            message: format!("NJVM compilation failed: {e:?}"),
        })?;

        let object_bytes = emit_artifact_object(&artifact).map_err(|e| NjvmBackendError {
            message: format!("aot-core object emission failed: {e:?}"),
        })?;
        let image_bytes = if self.config.emit_main {
            crate::image::emit_tachyon_image(&artifact).ok()
        } else {
            None
        };

        Ok(NjvmBackendOutput {
            object_bytes,
            image_bytes,
            compiled_functions,
            fallback_functions,
            uses_hybrid_fallback,
        })
    }

    fn emit_string_table(&mut self) {
        for (i, s) in self.aot_module.strings.iter().enumerate() {
            let bytes_gid = self
                .mb
                .add_rodata(format!("__tachyon_str_{i}"), s.as_bytes(), 1);
            let cached_val_gid = self.mb.add_data(
                format!("__tachyon_sval_{i}"),
                &VAL_UNDEFINED.to_le_bytes(),
                8,
            );
            let cached_hv_gid = self.mb.add_bss(format!("__tachyon_sval_hv_{i}"), 8, 8);
            self.strings.push(StringGlobals {
                bytes_gid,
                len: s.len() as u64,
                cached_val_gid,
                cached_hv_gid,
            });
        }
    }

    fn emit_shape_table(&mut self) {
        for (i, shape) in self.aot_module.shapes.iter().enumerate() {
            let shape_cache_gid = self.mb.add_data(
                format!("__tachyon_shape_cache_{i}"),
                &SHAPE_NONE.to_le_bytes(),
                4,
            );
            let shape_epoch_gid = self.mb.add_bss(format!("__tachyon_shape_epoch_{i}"), 4, 4);
            self.shapes.push(ShapeGlobals {
                keys_count: shape.keys.len(),
                shape_cache_gid,
                shape_epoch_gid,
            });
        }
    }

    fn build_direct_placeholder(&self, f: &AotFunction) -> njvm_ir::Function {
        if self.pure_fast_funcs.contains(&f.id) {
            let mut params = Vec::new();
            for &p in &f.params {
                let decl = &f.locals[p.0 as usize];
                if let Some(t) = val_type_to_njvm(decl.ty) {
                    params.push(t);
                }
            }
            let (results, vals) = match val_type_to_njvm(f.return_type) {
                Some(rt) => (vec![rt], vec![default_zero_expr(f.return_type)]),
                None => (Vec::new(), Vec::new()),
            };
            return njvm_ir::Function {
                params,
                results,
                locals: Vec::new(),
                body: vec![Op::Return { vals }],
            };
        }
        let mut params = vec![Type::Ptr, Type::U64];
        for &p in &f.params {
            let decl = &f.locals[p.0 as usize];
            if let Some(t) = val_type_to_njvm(decl.ty) {
                params.push(t);
            }
        }
        if f.return_type != ValType::None {
            params.push(Type::Ptr);
        }
        njvm_ir::Function {
            params,
            results: vec![Type::I32],
            locals: Vec::new(),
            body: vec![Op::Return {
                vals: vec![c_i32(STATUS_OK)],
            }],
        }
    }

    fn build_entry_placeholder(&self) -> njvm_ir::Function {
        njvm_ir::Function {
            params: vec![Type::Ptr, Type::U64, Type::Ptr, Type::U64, Type::Ptr],
            results: vec![Type::I32],
            locals: Vec::new(),
            body: vec![Op::Return {
                vals: vec![c_i32(STATUS_OK)],
            }],
        }
    }

    fn build_coro_resume_placeholder(&self) -> njvm_ir::Function {
        njvm_ir::Function {
            params: vec![
                Type::Ptr,
                Type::Ptr,
                Type::U64,
                Type::U32,
                Type::Ptr,
                Type::Ptr,
            ],
            results: vec![Type::I32],
            locals: Vec::new(),
            body: vec![Op::Return {
                vals: vec![c_i32(STATUS_OK)],
            }],
        }
    }

    fn emit_coro_direct_wrapper(
        &mut self,
        func: &'a AotFunction,
        resume_idx: u32,
    ) -> njvm_ir::Function {
        let mut params = vec![Type::Ptr, Type::U64];
        let mut param_local_map: HashMap<LocalId, u32> = HashMap::new();
        for &p in &func.params {
            let decl = &func.locals[p.0 as usize];
            if let Some(t) = val_type_to_njvm(decl.ty) {
                let p_idx = params.len() as u32;
                params.push(t);
                param_local_map.insert(decl.id, p_idx);
            }
        }
        let out_ptr_local = if func.return_type != ValType::None {
            let idx = params.len() as u32;
            params.push(Type::Ptr);
            Some(idx)
        } else {
            None
        };

        let mut fb = FnBuilder::new(params, vec![Type::I32]);
        let st_local = fb.add_local(Type::I32);
        let init_count = 1 + func.params.len();
        let total_slots = (1 + func.locals.len()) as u32;
        let init_buf_off = fb.alloc_frame_slot((init_count * 8) as u32, 8);
        let scratch_out_off = fb.alloc_frame_slot(8, 8);

        fb.emit(store(
            MemType::I64,
            fb.frame_ptr(init_buf_off),
            lget(1),
            0,
            8,
        ));
        for (i, &pid) in func.params.iter().enumerate() {
            let decl = &func.locals[pid.0 as usize];
            let p_idx = param_local_map[&pid];
            let boxed_expr = match decl.ty {
                ValType::JsVal => lget(p_idx),
                ValType::I32 => box_i32_expr(lget(p_idx)),
                ValType::U32 => box_u32_expr(lget(p_idx)),
                ValType::F64 => {
                    let b = fb.add_local(Type::U64);
                    fb.emit_box_f64_into(lget(p_idx), b);
                    lget(b)
                }
                ValType::Ptr | ValType::None => c_u64(VAL_UNDEFINED),
            };
            fb.emit(store(
                MemType::I64,
                fb.frame_ptr(init_buf_off + ((i + 1) * 8) as u32),
                boxed_expr,
                0,
                8,
            ));
        }

        let out_ptr_expr = match out_ptr_local {
            Some(op) => lget(op),
            None => fb.frame_ptr(scratch_out_off),
        };
        let fn_create = self.mb.fn_coro_create();
        fb.emit(call_c_op(
            fn_create,
            vec![
                lget(0),
                c_u32(func.coroutine.abi_tag()),
                NExpr::FuncAddr(resume_idx),
                c_u32(total_slots),
                fb.frame_ptr(init_buf_off),
                c_u64(init_count as u64),
                out_ptr_expr,
            ],
            Some(st_local),
        ));
        fb.emit(Op::Return {
            vals: vec![lget(st_local)],
        });
        fb.finish(&mut self.mb)
    }

    fn emit_coro_resume_function(
        &mut self,
        func: &'a AotFunction,
    ) -> Result<njvm_ir::Function, NjvmBackendError> {
        let FunctionLowering::Compiled { body, .. } = &func.lowering else {
            return Ok(self.build_coro_resume_placeholder());
        };

        let params = vec![
            Type::Ptr,
            Type::Ptr,
            Type::U64,
            Type::U32,
            Type::Ptr,
            Type::Ptr,
        ];
        let mut fb = FnBuilder::new(params, vec![Type::I32]);
        let cx_local = 0u32;
        let slots_ptr_local = 1u32;
        let input_val_local = 2u32;
        let resume_mode_local = 3u32;
        let out_kind_ptr_local = 4u32;
        let out_val_ptr_local = 5u32;

        let st_local = fb.add_local(Type::I32);
        let ret_val_local = fb.add_local(Type::U64);
        let out_kind_local = fb.add_local(Type::U32);
        let done_label = fb.fresh_label();
        let err_label = fb.fresh_label();

        let mut jsval_root_slots = HashMap::new();
        let mut scalar_locals = HashMap::new();
        let mut local_frame_slots = HashMap::new();
        let mut next_root_slot = 0u32;
        let input_root_slot = next_root_slot;
        next_root_slot += 1;
        let this_root_slot_idx = next_root_slot;
        let this_root_slot = Some(this_root_slot_idx);
        next_root_slot += 1;

        for (i, decl) in func.locals.iter().enumerate() {
            local_frame_slots.insert(decl.id, (1 + i) as u32);
            if decl.ty == ValType::JsVal {
                jsval_root_slots.insert(decl.id, next_root_slot);
                next_root_slot += 1;
            } else if let Some(nt) = val_type_to_njvm(decl.ty) {
                let lidx = fb.add_local(nt);
                scalar_locals.insert(decl.id, lidx);
            }
        }
        let fixed_root_slots = next_root_slot;
        let total_root_capacity = fixed_root_slots + 32;
        let f_off = fb.alloc_frame_slot(ROOT_FRAME_SIZE, 8);
        let s_off = fb.alloc_frame_slot(total_root_capacity * 8, 8);
        let root_frame_off = Some(f_off);
        let root_slots_off = Some(s_off);

        let scratch_u64_off = fb.alloc_frame_slot(8, 8);
        let scratch_f64_off = fb.alloc_frame_slot(8, 8);
        let scratch_u32_off = fb.alloc_frame_slot(4, 4);
        let scratch_ptr_off = fb.alloc_frame_slot(8, 8);
        let scratch_u8_off = fb.alloc_frame_slot(4, 4);

        let mut state_ids = Vec::new();
        collect_suspend_states(body, &mut state_ids);
        let live_at_state = compute_coro_suspend_liveness(func, body);
        let mut resume_labels = HashMap::new();
        for &sid in &state_ids {
            resume_labels.insert(sid, fb.fresh_label());
        }

        fb.emit(lset(st_local, c_i32(STATUS_OK)));
        fb.emit(lset(ret_val_local, c_u64(VAL_UNDEFINED)));
        fb.emit(lset(out_kind_local, c_u32(0)));

        fb.emit(store(
            MemType::I64,
            fb.frame_ptr(s_off + input_root_slot * 8),
            lget(input_val_local),
            0,
            8,
        ));
        for slot in 1..fixed_root_slots {
            fb.emit(store(
                MemType::I64,
                fb.frame_ptr(s_off + slot * 8),
                c_u64(VAL_UNDEFINED),
                0,
                8,
            ));
        }
        fb.emit_shadow_push(cx_local, f_off, s_off, fixed_root_slots);

        let this_tmp = fb.add_local(Type::U64);
        fb.emit(lset(
            this_tmp,
            ir_helpers::load_u64(lget(slots_ptr_local), 16),
        ));
        fb.emit(store(
            MemType::I64,
            fb.frame_ptr(s_off + this_root_slot_idx * 8),
            lget(this_tmp),
            0,
            8,
        ));

        // Helper closure to reload one local from slots_ptr[1 + fslot]
        let reload_one_local = |this: &mut Self, fb: &mut FnBuilder, lid: LocalId| {
            let decl = &func.locals[lid.0 as usize];
            let fslot = local_frame_slots[&decl.id];
            let raw = fb.add_local(Type::U64);
            fb.emit(lset(
                raw,
                ir_helpers::load_u64(lget(slots_ptr_local), (2 + fslot) * 8),
            ));
            if decl.ty == ValType::JsVal {
                let rslot = jsval_root_slots[&decl.id];
                fb.emit(store(
                    MemType::I64,
                    fb.frame_ptr(s_off + rslot * 8),
                    lget(raw),
                    0,
                    8,
                ));
            } else if let Some(&lidx) = scalar_locals.get(&decl.id) {
                match decl.ty {
                    ValType::I32 | ValType::U32 => {
                        let not_undef = fb.fresh_label();
                        let not_smi = fb.fresh_label();
                        let done_slot = fb.fresh_label();
                        fb.emit(Op::JmpIf {
                            cond: bin(
                                njvm_ir::BinaryOp::Ne,
                                lget(raw),
                                c_u64(VAL_UNDEFINED),
                                Type::U64,
                            ),
                            target: not_undef,
                        });
                        fb.emit(lset(lidx, default_zero_expr(decl.ty)));
                        fb.emit(Op::Jmp { target: done_slot });

                        fb.emit_label(not_undef);
                        fb.emit(Op::JmpIf {
                            cond: bin(
                                njvm_ir::BinaryOp::Ne,
                                ir_helpers::val_hi16(lget(raw)),
                                c_u64(abi::TAG_INT32_HI),
                                Type::U64,
                            ),
                            target: not_smi,
                        });
                        let target_ty = if decl.ty == ValType::I32 {
                            Type::I32
                        } else {
                            Type::U32
                        };
                        fb.emit(lset(lidx, conv(Type::U64, target_ty, lget(raw))));
                        fb.emit(Op::Jmp { target: done_slot });

                        fb.emit_label(not_smi);
                        let ftmp = fb.add_local(Type::F64);
                        this.emit_unbox_f64_helper(
                            fb,
                            cx_local,
                            raw,
                            ftmp,
                            st_local,
                            scratch_f64_off,
                            err_label,
                        );
                        let slow_fn = this.mb.fn_to_i32_slow();
                        if decl.ty == ValType::I32 {
                            fb.emit(call_c_op(slow_fn, vec![lget(ftmp)], Some(lidx)));
                        } else {
                            let itmp = fb.add_local(Type::I32);
                            fb.emit(call_c_op(slow_fn, vec![lget(ftmp)], Some(itmp)));
                            fb.emit(lset(lidx, conv(Type::I32, Type::U32, lget(itmp))));
                        }
                        fb.emit_label(done_slot);
                    }
                    ValType::F64 => {
                        let not_undef = fb.fresh_label();
                        let done_slot = fb.fresh_label();
                        fb.emit(Op::JmpIf {
                            cond: bin(
                                njvm_ir::BinaryOp::Ne,
                                lget(raw),
                                c_u64(VAL_UNDEFINED),
                                Type::U64,
                            ),
                            target: not_undef,
                        });
                        fb.emit(lset(lidx, default_zero_expr(ValType::F64)));
                        fb.emit(Op::Jmp { target: done_slot });
                        fb.emit_label(not_undef);
                        this.emit_unbox_f64_helper(
                            fb,
                            cx_local,
                            raw,
                            lidx,
                            st_local,
                            scratch_f64_off,
                            err_label,
                        );
                        fb.emit_label(done_slot);
                    }
                    _ => {
                        fb.emit(lset(lidx, default_zero_expr(decl.ty)));
                    }
                }
            }
        };

        // Dispatch on sm_state BEFORE reloading locals so each path only loads live locals.
        let sm_state_local = fb.add_local(Type::U32);
        fb.emit(lset(
            sm_state_local,
            ir_helpers::load_u32(lget(slots_ptr_local), 0),
        ));
        let start_lbl = fb.fresh_label();
        let mut state_reload_lbls = Vec::with_capacity(state_ids.len());
        for &sid in &state_ids {
            let reload_lbl = fb.fresh_label();
            state_reload_lbls.push((sid, reload_lbl));
            fb.emit(Op::JmpIf {
                cond: bin(
                    njvm_ir::BinaryOp::Eq,
                    lget(sm_state_local),
                    c_u32(sid),
                    Type::U32,
                ),
                target: reload_lbl,
            });
        }
        fb.emit(Op::Jmp { target: start_lbl });

        for (sid, reload_lbl) in state_reload_lbls {
            fb.emit_label(reload_lbl);
            if let Some(live_list) = live_at_state.get(&sid) {
                for &lid in live_list {
                    reload_one_local(self, &mut fb, lid);
                }
            }
            fb.emit(Op::Jmp {
                target: resume_labels[&sid],
            });
        }

        fb.emit_label(start_lbl);
        for decl in &func.locals {
            if decl.is_param {
                reload_one_local(self, &mut fb, decl.id);
            } else if let Some(&lidx) = scalar_locals.get(&decl.id) {
                fb.emit(lset(lidx, default_zero_expr(decl.ty)));
            }
        }

        let mut ctx = FnCtx {
            func,
            cx_local,
            this_local: this_tmp,
            out_ptr_local: Some(out_val_ptr_local),
            st_local,
            ret_val_local: Some(ret_val_local),
            done_label,
            err_label,
            scalar_locals,
            jsval_root_slots,
            this_root_slot,
            root_frame_off,
            root_slots_off,
            fixed_root_slots,
            active_temp_roots: 0,
            max_temp_roots: 0,
            total_root_capacity,
            scratch_u64_off,
            scratch_f64_off,
            scratch_u32_off,
            scratch_ptr_off,
            scratch_u8_off,
            break_targets: Vec::new(),
            continue_targets: Vec::new(),
            catch_targets: Vec::new(),
            finally_stack: Vec::new(),
            fast_arrays: HashMap::new(),
            fast_objects: HashMap::new(),
            soa_bindings: HashMap::new(),
            fast_soas: HashMap::new(),
            root_frame_touched: false,
            lazy_shadow_frame: false,
            lazy_shadow_param: None,
            coro: Some(CoroResumeCtx {
                slots_ptr_local,
                input_val_local,
                resume_mode_local,
                out_kind_local,
                resume_labels,
                local_frame_slots,
                live_at_state,
            }),
            scalar_iter_results: HashMap::new(),
            fast_gens: HashMap::new(),
        };

        self.emit_stmts(&mut fb, &mut ctx, body)?;

        fb.emit_label(done_label);
        fb.emit_shadow_pop(cx_local, f_off);
        fb.emit(store(
            MemType::I32,
            lget(out_kind_ptr_local),
            lget(out_kind_local),
            0,
            4,
        ));
        fb.emit(store(
            MemType::I64,
            lget(out_val_ptr_local),
            lget(ret_val_local),
            0,
            8,
        ));
        fb.emit(Op::Return {
            vals: vec![c_i32(STATUS_OK)],
        });

        fb.emit_label(err_label);
        fb.emit_shadow_pop(cx_local, f_off);
        fb.emit(store(
            MemType::I32,
            lget(out_kind_ptr_local),
            c_u32(3),
            0,
            4,
        ));
        fb.emit(Op::Return {
            vals: vec![lget(st_local)],
        });

        Ok(fb.finish(&mut self.mb))
    }

    fn emit_direct_function(
        &mut self,
        func: &'a AotFunction,
    ) -> Result<njvm_ir::Function, NjvmBackendError> {
        let FunctionLowering::Compiled { body, safepoints } = &func.lowering else {
            return Ok(self.build_direct_placeholder(func));
        };

        if self.pure_fast_funcs.contains(&func.id) {
            return self.emit_pure_fast_function(func, body);
        }

        let mut params = vec![Type::Ptr, Type::U64]; // param 0: cx, param 1: _this
        let mut param_local_map: HashMap<LocalId, u32> = HashMap::new();
        for &p in &func.params {
            let decl = &func.locals[p.0 as usize];
            if let Some(t) = val_type_to_njvm(decl.ty) {
                let p_idx = params.len() as u32;
                params.push(t);
                param_local_map.insert(decl.id, p_idx);
            }
        }
        let out_ptr_local = if func.return_type != ValType::None {
            let idx = params.len() as u32;
            params.push(Type::Ptr);
            Some(idx)
        } else {
            None
        };

        let mut fb = FnBuilder::new(params, vec![Type::I32]);
        let st_local = fb.add_local(Type::I32);
        let ret_val_local = val_type_to_njvm(func.return_type).map(|t| fb.add_local(t));
        let done_label = fb.fresh_label();
        let err_label = fb.fresh_label();

        // Detect pure cold-GC-only small functions (0 or 1 read-only JsVal param, no hot calls/allocs)
        // that can keep their JsVal param in a register and push a shadow frame lazily ONLY inside cold fallbacks.
        let jsval_locals: Vec<&crate::module::LocalDecl> = func
            .locals
            .iter()
            .filter(|d| d.ty == ValType::JsVal)
            .collect();
        let uses_this = stmts_use_this(body);
        let lazy_candidate_param =
            if !uses_this && jsval_locals.len() <= 1 && func.soa_arrays.is_empty() {
                match jsval_locals.first() {
                    None => Some(None),
                    Some(d) if d.is_param && !stmts_assign_local(body, d.id) => param_local_map
                        .get(&d.id)
                        .copied()
                        .map(|p_idx| Some((d.id, p_idx))),
                    _ => None,
                }
            } else {
                None
            };
        let lazy_shadow_frame = lazy_candidate_param.is_some() && stmts_are_cold_gc_only(body);
        let lazy_shadow_param = if lazy_shadow_frame {
            lazy_candidate_param.flatten().map(|(_, p_idx)| p_idx)
        } else {
            None
        };

        // Assign shadow-root slots for _this (when used) and all ValType::JsVal locals.
        let mut jsval_root_slots: HashMap<LocalId, u32> = HashMap::new();
        let mut fixed_root_slots: u32 = 0;
        let this_root_slot = if uses_this {
            let s = fixed_root_slots;
            fixed_root_slots += 1;
            Some(s)
        } else {
            None
        };

        let mut scalar_locals: HashMap<LocalId, u32> = HashMap::new();
        for decl in &func.locals {
            if decl.ty == ValType::JsVal {
                if lazy_shadow_frame {
                    // Single read-only JsVal param stays in a register; reserve slot 0 for lazy cold push.
                    if let Some(&p_idx) = param_local_map.get(&decl.id) {
                        scalar_locals.insert(decl.id, p_idx);
                    }
                    fixed_root_slots += 1;
                } else {
                    let s = fixed_root_slots;
                    fixed_root_slots += 1;
                    jsval_root_slots.insert(decl.id, s);
                }
            } else if decl.is_param {
                if let Some(&p_idx) = param_local_map.get(&decl.id) {
                    scalar_locals.insert(decl.id, p_idx);
                }
            } else if let Some(nt) = val_type_to_njvm(decl.ty) {
                let l = fb.add_local(nt);
                scalar_locals.insert(decl.id, l);
            }
        }

        let temp_root_slack: u32 = if !safepoints.is_empty() || fixed_root_slots > 0 {
            if lazy_shadow_frame || (fixed_root_slots == 0 && safepoints.len() <= 2) {
                8
            } else {
                32
            }
        } else {
            0
        };
        let total_root_capacity = fixed_root_slots + temp_root_slack;

        let (root_frame_off, root_slots_off) = if total_root_capacity > 0 {
            let f_off = fb.alloc_frame_slot(ROOT_FRAME_SIZE, 8);
            let s_off = fb.alloc_frame_slot(total_root_capacity * 8, 8);
            (Some(f_off), Some(s_off))
        } else {
            (None, None)
        };

        // Scratch out-slots in the function frame for C ABI out-params
        let scratch_u64_off = fb.alloc_frame_slot(8, 8);
        let scratch_f64_off = fb.alloc_frame_slot(8, 8);
        let scratch_u32_off = fb.alloc_frame_slot(4, 4);
        let scratch_ptr_off = fb.alloc_frame_slot(8, 8);
        let scratch_u8_off = fb.alloc_frame_slot(4, 4);

        // Escape-analyzed SoA buffers in stack frame
        let mut soa_bindings = HashMap::new();
        for soa in &func.soa_arrays {
            let buf_off = fb.alloc_frame_slot(SOA_BUF_SIZE, 8);
            let inline_bytes = SOA_INLINE_CAP * soa.field_count.max(1) * 8;
            let inline_off = fb.alloc_frame_slot(inline_bytes, 8);
            soa_bindings.insert(
                soa.id,
                SoaFrameBinding {
                    buf_off,
                    inline_off,
                    fields: soa.field_count.max(1),
                },
            );
        }

        // Prologue: initialize status & return value
        fb.emit(lset(st_local, c_i32(STATUS_OK)));
        if let Some(rv) = ret_val_local {
            fb.emit(lset(rv, default_zero_expr(func.return_type)));
        }

        // Initialize scalar non-param locals to zero
        for decl in &func.locals {
            if !decl.is_param
                && decl.ty != ValType::JsVal
                && let Some(&lidx) = scalar_locals.get(&decl.id)
            {
                fb.emit(lset(lidx, default_zero_expr(decl.ty)));
            }
        }

        // Initialize shadow root slots and push shadow root frame (skipped under lazy_shadow_frame)
        let shadow_push_start = fb.body.len();
        if !lazy_shadow_frame && let (Some(f_off), Some(s_off)) = (root_frame_off, root_slots_off) {
            if let Some(ts) = this_root_slot {
                fb.emit(store(
                    MemType::I64,
                    fb.frame_ptr(s_off + ts * 8),
                    lget(1), // _this
                    0,
                    8,
                ));
            }
            for decl in &func.locals {
                if decl.ty == ValType::JsVal {
                    let slot = jsval_root_slots[&decl.id];
                    let init_v = if decl.is_param {
                        lget(param_local_map[&decl.id])
                    } else {
                        c_u64(VAL_UNDEFINED)
                    };
                    fb.emit(store(
                        MemType::I64,
                        fb.frame_ptr(s_off + slot * 8),
                        init_v,
                        0,
                        8,
                    ));
                }
            }
            fb.emit_shadow_push(0, f_off, s_off, fixed_root_slots);
        }
        let shadow_push_end = fb.body.len();

        // Analyze non-escaping `r = g.next([arg])` iterator result locals for scalar replacement.
        let (scalar_iter_results, fast_gens) = if !lazy_shadow_frame {
            let plan = analyze_scalar_iter_results(self.aot_module, func, body);
            let mut sir = HashMap::new();
            let mut fg = HashMap::new();
            for (gen_lid, target_fid) in plan.gen_targets {
                if let Some(&resume_idx) = self.coro_resume_indices.get(&target_fid) {
                    let slots_ptr_local = fb.add_local(Type::Ptr);
                    let shape_local = fb.add_local(Type::U32);
                    let epoch_local = fb.add_local(Type::U32);
                    fb.emit(lset(slots_ptr_local, c_null()));
                    fb.emit(lset(shape_local, c_u32(0)));
                    fb.emit(lset(epoch_local, c_u32(0)));
                    fg.insert(
                        gen_lid,
                        FastGenCache {
                            resume_idx,
                            slots_ptr_local,
                            shape_local,
                            epoch_local,
                        },
                    );
                }
            }
            for (res_lid, gen_lid) in plan.result_locals {
                if fg.contains_key(&gen_lid)
                    && let Some(&val_root_slot) = jsval_root_slots.get(&res_lid)
                {
                    let done_local = fb.add_local(Type::I32);
                    fb.emit(lset(done_local, c_i32(0)));
                    sir.insert(
                        res_lid,
                        ScalarIterResult {
                            val_root_slot,
                            done_local,
                            gen_local: gen_lid,
                        },
                    );
                }
            }
            (sir, fg)
        } else {
            (HashMap::new(), HashMap::new())
        };

        // Initialize SoA buffer structs on the stack frame
        for soa in &func.soa_arrays {
            let b = soa_bindings[&soa.id];
            let inline_ptr = fb.frame_ptr(b.inline_off);
            let buf_ptr = fb.frame_ptr(b.buf_off);
            fb.emit(store(
                MemType::Ptr,
                buf_ptr.clone(),
                inline_ptr.clone(),
                SOA_DATA,
                8,
            ));
            fb.emit(store(MemType::I32, buf_ptr.clone(), c_u32(0), SOA_LEN, 4));
            fb.emit(store(
                MemType::I32,
                buf_ptr.clone(),
                c_u32(SOA_INLINE_CAP),
                SOA_CAP,
                4,
            ));
            fb.emit(store(
                MemType::I32,
                buf_ptr.clone(),
                c_u32(b.fields),
                SOA_FIELDS,
                4,
            ));
            fb.emit(store(MemType::Ptr, buf_ptr, inline_ptr, SOA_INLINE_PTR, 8));
        }

        let mut ctx = FnCtx {
            func,
            cx_local: 0,
            this_local: 1,
            out_ptr_local,
            st_local,
            ret_val_local,
            done_label,
            err_label,
            scalar_locals,
            jsval_root_slots,
            this_root_slot,
            root_frame_off,
            root_slots_off,
            fixed_root_slots,
            active_temp_roots: 0,
            max_temp_roots: 0,
            total_root_capacity,
            scratch_u64_off,
            scratch_f64_off,
            scratch_u32_off,
            scratch_ptr_off,
            scratch_u8_off,
            break_targets: Vec::new(),
            continue_targets: Vec::new(),
            catch_targets: Vec::new(),
            finally_stack: Vec::new(),
            fast_arrays: HashMap::new(),
            fast_objects: HashMap::new(),
            soa_bindings,
            fast_soas: HashMap::new(),
            root_frame_touched: false,
            lazy_shadow_frame,
            lazy_shadow_param,
            coro: None,
            scalar_iter_results,
            fast_gens,
        };

        // Emit body statements
        self.emit_stmts(&mut fb, &mut ctx, body)?;

        let emit_shadow_frame = !lazy_shadow_frame
            && root_frame_off.is_some()
            && (fixed_root_slots > 0 || ctx.max_temp_roots > 0 || ctx.root_frame_touched);
        if !emit_shadow_frame && shadow_push_end > shadow_push_start {
            fb.body.drain(shadow_push_start..shadow_push_end);
        }

        // Normal epilogue (done_label)
        fb.emit_label(done_label);
        if !func.soa_arrays.is_empty() {
            let free_fn = self.mb.fn_soa_free();
            for soa in &func.soa_arrays {
                let b = ctx.soa_bindings[&soa.id];
                fb.emit(call_c_op(free_fn, vec![fb.frame_ptr(b.buf_off)], None));
            }
        }
        if emit_shadow_frame && let Some(f_off) = root_frame_off {
            fb.emit_shadow_pop(0, f_off);
        }
        if let (Some(out_p), Some(rv)) = (out_ptr_local, ret_val_local) {
            let skip_out = fb.fresh_label();
            fb.emit(Op::JmpIf {
                cond: bin(njvm_ir::BinaryOp::Eq, lget(out_p), c_null(), Type::Ptr),
                target: skip_out,
            });
            let mty = match func.return_type {
                ValType::I32 | ValType::U32 => MemType::I32,
                ValType::F64 => MemType::F64,
                ValType::JsVal => MemType::I64,
                ValType::Ptr => MemType::Ptr,
                ValType::None => unreachable!(),
            };
            let align = if matches!(mty, MemType::I32) { 4 } else { 8 };
            fb.emit(store(mty, lget(out_p), lget(rv), 0, align));
            fb.emit_label(skip_out);
        }
        fb.emit(Op::Return {
            vals: vec![c_i32(STATUS_OK)],
        });

        // Error epilogue (err_label)
        fb.emit_label(err_label);
        if !func.soa_arrays.is_empty() {
            let free_fn = self.mb.fn_soa_free();
            for soa in &func.soa_arrays {
                let b = ctx.soa_bindings[&soa.id];
                fb.emit(call_c_op(free_fn, vec![fb.frame_ptr(b.buf_off)], None));
            }
        }
        if emit_shadow_frame && let Some(f_off) = root_frame_off {
            fb.emit_shadow_pop(0, f_off);
        }
        fb.emit(Op::Return {
            vals: vec![lget(st_local)],
        });

        Ok(fb.finish(&mut self.mb))
    }

    /// Emits a pure, infallible direct function with zero GC/status/out-ptr overhead:
    /// `(...typed_params) -> ret_val` (or void).
    fn emit_pure_fast_function(
        &mut self,
        func: &'a AotFunction,
        body: &'a [crate::ir::Stmt],
    ) -> Result<njvm_ir::Function, NjvmBackendError> {
        let mut params = Vec::new();
        let mut param_local_map: HashMap<LocalId, u32> = HashMap::new();
        for &p in &func.params {
            let decl = &func.locals[p.0 as usize];
            if let Some(t) = val_type_to_njvm(decl.ty) {
                let p_idx = params.len() as u32;
                params.push(t);
                param_local_map.insert(decl.id, p_idx);
            }
        }
        let results = val_type_to_njvm(func.return_type)
            .into_iter()
            .collect::<Vec<_>>();
        let mut fb = FnBuilder::new(params, results);
        // Dummy locals never referenced on pure-fast paths (kept only to satisfy FnCtx fields).
        let dummy_cx = fb.add_local(Type::Ptr);
        let dummy_this = fb.add_local(Type::U64);
        let st_local = fb.add_local(Type::I32);
        let ret_val_local = val_type_to_njvm(func.return_type).map(|t| fb.add_local(t));
        let done_label = fb.fresh_label();
        let err_label = fb.fresh_label();

        let mut scalar_locals: HashMap<LocalId, u32> = HashMap::new();
        for decl in &func.locals {
            if decl.is_param {
                if let Some(&p_idx) = param_local_map.get(&decl.id) {
                    scalar_locals.insert(decl.id, p_idx);
                }
            } else if let Some(nt) = val_type_to_njvm(decl.ty) {
                let l = fb.add_local(nt);
                scalar_locals.insert(decl.id, l);
                fb.emit(lset(l, default_zero_expr(decl.ty)));
            }
        }
        if let Some(rv) = ret_val_local {
            fb.emit(lset(rv, default_zero_expr(func.return_type)));
        }

        let mut ctx = FnCtx {
            func,
            cx_local: dummy_cx,
            this_local: dummy_this,
            out_ptr_local: None,
            st_local,
            ret_val_local,
            done_label,
            err_label,
            scalar_locals,
            jsval_root_slots: HashMap::new(),
            this_root_slot: None,
            root_frame_off: None,
            root_slots_off: None,
            fixed_root_slots: 0,
            active_temp_roots: 0,
            max_temp_roots: 0,
            total_root_capacity: 0,
            scratch_u64_off: 0,
            scratch_f64_off: 0,
            scratch_u32_off: 0,
            scratch_ptr_off: 0,
            scratch_u8_off: 0,
            break_targets: Vec::new(),
            continue_targets: Vec::new(),
            catch_targets: Vec::new(),
            finally_stack: Vec::new(),
            fast_arrays: HashMap::new(),
            fast_objects: HashMap::new(),
            soa_bindings: HashMap::new(),
            fast_soas: HashMap::new(),
            root_frame_touched: false,
            lazy_shadow_frame: false,
            lazy_shadow_param: None,
            coro: None,
            scalar_iter_results: HashMap::new(),
            fast_gens: HashMap::new(),
        };

        self.emit_stmts(&mut fb, &mut ctx, body)?;

        fb.emit_label(done_label);
        let ret_vals = ret_val_local.map(|rv| vec![lget(rv)]).unwrap_or_default();
        fb.emit(Op::Return { vals: ret_vals });
        Ok(fb.finish(&mut self.mb))
    }

    /// Emits unified `tachyon_aot_entry_fn` wrapper:
    /// `(cx: Ptr, this_val: U64, args_ptr: Ptr, argc: U64, out_val: Ptr) -> I32`
    fn emit_entry_wrapper(&mut self, func: &AotFunction, direct_idx: u32) -> njvm_ir::Function {
        let mut fb = FnBuilder::new(
            vec![Type::Ptr, Type::U64, Type::Ptr, Type::U64, Type::Ptr],
            vec![Type::I32],
        );
        let st_local = fb.add_local(Type::I32);
        let err_lbl = fb.fresh_label();
        fb.emit(lset(st_local, c_i32(STATUS_OK)));

        let needs_unbox_scratch = func.params.iter().any(|p| {
            matches!(
                func.locals[p.0 as usize].ty,
                ValType::I32 | ValType::U32 | ValType::F64
            )
        });
        let scratch_f64_off = if needs_unbox_scratch {
            fb.alloc_frame_slot(8, 8)
        } else {
            0
        };
        let is_pure_fast = self.pure_fast_funcs.contains(&func.id);
        let mut call_args = if is_pure_fast {
            Vec::new()
        } else {
            vec![lget(0), lget(1)]
        };

        for (idx, &p) in func.params.iter().enumerate() {
            let decl = &func.locals[p.0 as usize];
            if decl.ty == ValType::None {
                continue;
            }
            // raw = (idx < argc && args_ptr != NULL) ? args_ptr[idx] : VAL_UNDEFINED
            let raw_local = fb.add_local(Type::U64);
            let has_arg = fb.fresh_label();
            let after_raw = fb.fresh_label();
            fb.emit(lset(raw_local, c_u64(VAL_UNDEFINED)));
            fb.emit(Op::JmpIf {
                cond: bin(njvm_ir::BinaryOp::Ge, c_u64(idx as u64), lget(3), Type::U64),
                target: after_raw,
            });
            fb.emit(Op::JmpIf {
                cond: bin(njvm_ir::BinaryOp::Eq, lget(2), c_null(), Type::Ptr),
                target: after_raw,
            });
            fb.emit_label(has_arg);
            let arg_ptr = ptr_add_const(lget(2), (idx as u32) * 8);
            fb.emit(lset(raw_local, ir_helpers::load_u64(arg_ptr, 0)));
            fb.emit_label(after_raw);

            match decl.ty {
                ValType::JsVal => call_args.push(lget(raw_local)),
                ValType::Ptr => call_args.push(conv(Type::U64, Type::Ptr, lget(raw_local))),
                ValType::I32 => {
                    let dst = fb.add_local(Type::I32);
                    self.emit_unbox_i32_helper(
                        &mut fb,
                        0,
                        raw_local,
                        dst,
                        st_local,
                        scratch_f64_off,
                        err_lbl,
                    );
                    call_args.push(lget(dst));
                }
                ValType::U32 => {
                    let dst_i = fb.add_local(Type::I32);
                    self.emit_unbox_i32_helper(
                        &mut fb,
                        0,
                        raw_local,
                        dst_i,
                        st_local,
                        scratch_f64_off,
                        err_lbl,
                    );
                    call_args.push(conv(Type::I32, Type::U32, lget(dst_i)));
                }
                ValType::F64 => {
                    let dst = fb.add_local(Type::F64);
                    self.emit_unbox_f64_helper(
                        &mut fb,
                        0,
                        raw_local,
                        dst,
                        st_local,
                        scratch_f64_off,
                        err_lbl,
                    );
                    call_args.push(lget(dst));
                }
                ValType::None => {}
            }
        }

        if is_pure_fast {
            let ret_local = val_type_to_njvm(func.return_type).map(|t| fb.add_local(t));
            let call_expr = NExpr::Call {
                func_idx: direct_idx,
                args: call_args,
            };
            if let Some(rl) = ret_local {
                fb.emit(lset(rl, call_expr));
            } else {
                fb.emit(Op::Drop { val: call_expr });
            }
            let skip_out = fb.fresh_label();
            fb.emit(Op::JmpIf {
                cond: bin(njvm_ir::BinaryOp::Eq, lget(4), c_null(), Type::Ptr),
                target: skip_out,
            });
            let boxed = match (func.return_type, ret_local) {
                (ValType::None, _) => c_u64(VAL_UNDEFINED),
                (ValType::I32, Some(rl)) => box_i32_expr(lget(rl)),
                (ValType::U32, Some(rl)) => box_u32_expr(lget(rl)),
                (ValType::F64, Some(rl)) => {
                    let b = fb.add_local(Type::U64);
                    fb.emit_box_f64_into(lget(rl), b);
                    lget(b)
                }
                (ValType::JsVal, Some(rl)) => lget(rl),
                (ValType::Ptr, Some(rl)) => conv(Type::Ptr, Type::U64, lget(rl)),
                _ => c_u64(VAL_UNDEFINED),
            };
            fb.emit(store(MemType::I64, lget(4), boxed, 0, 8));
            fb.emit_label(skip_out);
        } else if func.return_type == ValType::JsVal {
            // Direct function writes directly to caller's `out_val` (handles NULL safely).
            call_args.push(lget(4));
            fb.emit(lset(
                st_local,
                NExpr::Call {
                    func_idx: direct_idx,
                    args: call_args,
                },
            ));
            fb.emit_check_status(st_local, err_lbl);
        } else {
            let res_off = if func.return_type != ValType::None {
                let off = fb.alloc_frame_slot(8, 8);
                call_args.push(fb.frame_ptr(off));
                Some(off)
            } else {
                None
            };

            fb.emit(lset(
                st_local,
                NExpr::Call {
                    func_idx: direct_idx,
                    args: call_args,
                },
            ));
            fb.emit_check_status(st_local, err_lbl);

            // If out_val != NULL, box and write result
            let skip_out = fb.fresh_label();
            fb.emit(Op::JmpIf {
                cond: bin(njvm_ir::BinaryOp::Eq, lget(4), c_null(), Type::Ptr),
                target: skip_out,
            });
            let boxed = match (func.return_type, res_off) {
                (ValType::None, _) => c_u64(VAL_UNDEFINED),
                (ValType::I32, Some(off)) => {
                    let v = ir_helpers::load(MemType::I32, fb.frame_ptr(off), 0, 4);
                    box_i32_expr(v)
                }
                (ValType::U32, Some(off)) => {
                    let v = fb.add_local(Type::U32);
                    fb.emit(lset(v, ir_helpers::load_u32(fb.frame_ptr(off), 0)));
                    box_u32_expr(lget(v))
                }
                (ValType::F64, Some(off)) => {
                    let v = fb.add_local(Type::F64);
                    fb.emit(lset(
                        v,
                        ir_helpers::load(MemType::F64, fb.frame_ptr(off), 0, 8),
                    ));
                    let b = fb.add_local(Type::U64);
                    fb.emit_box_f64_into(lget(v), b);
                    lget(b)
                }
                (ValType::Ptr, Some(off)) => conv(
                    Type::Ptr,
                    Type::U64,
                    ir_helpers::load(MemType::Ptr, fb.frame_ptr(off), 0, 8),
                ),
                _ => c_u64(VAL_UNDEFINED),
            };
            fb.emit(store(MemType::I64, lget(4), boxed, 0, 8));
            fb.emit_label(skip_out);
        }
        fb.emit(Op::Return {
            vals: vec![c_i32(STATUS_OK)],
        });

        fb.emit_label(err_lbl);
        fb.emit(Op::Return {
            vals: vec![lget(st_local)],
        });

        fb.finish(&mut self.mb)
    }

    fn emit_main_function(&mut self, uses_hybrid_fallback: bool) -> njvm_ir::Function {
        let mut fb = FnBuilder::new(Vec::new(), vec![Type::I32]);
        let rt_local = fb.add_local(Type::Ptr);
        let rc_local = fb.add_local(Type::I32);
        let out_off = fb.alloc_frame_slot(8, 8);
        fb.emit(store(
            MemType::I64,
            fb.frame_ptr(out_off),
            c_u64(VAL_UNDEFINED),
            0,
            8,
        ));

        let entry_expr = match self.aot_module.entry_function {
            Some(eid) => match self.func_indices.get(&eid) {
                Some(&(_, entry_idx)) => NExpr::FuncAddr(entry_idx),
                None => c_null(),
            },
            None => c_null(),
        };

        let null_rt = fb.fresh_label();

        if uses_hybrid_fallback {
            let rt_new = self.mb.fn_rt_new();
            fb.emit(call_c_op(
                rt_new,
                vec![c_u32(self.config.gc_stress_interval)],
                Some(rt_local),
            ));
            fb.emit(Op::JmpIf {
                cond: bin(njvm_ir::BinaryOp::Eq, lget(rt_local), c_null(), Type::Ptr),
                target: null_rt,
            });

            // Embed and register single-platform GPU descriptors (.rodata.__njvm_gpu_<sym>).
            // Pure-CPU programs never emit these calls, allowing linkers to strip njvm-gpu-rt.
            let gpu_kernels = self.config.precompiled_gpu_kernels.clone();
            if gpu_kernels.is_empty() && self.config.enable_gpu_runtime {
                let install_gpu = self.mb.fn_gpu_install();
                fb.emit(call_c_op(install_gpu, vec![lget(rt_local)], None));
            }
            let mut used_gpu_syms: HashSet<String> = HashSet::new();
            for (gi, gk) in gpu_kernels.iter().enumerate() {
                let name_gid =
                    self.mb
                        .add_rodata(format!("__tachyon_gpu_name_{gi}"), gk.name.as_bytes(), 1);
                let base_sym: String = gk
                    .name
                    .chars()
                    .map(|c| {
                        if c.is_ascii_alphanumeric() || c == '_' {
                            c
                        } else {
                            '_'
                        }
                    })
                    .collect();
                let sym_name = if !base_sym.is_empty() && used_gpu_syms.insert(base_sym.clone()) {
                    base_sym
                } else {
                    let disambig = format!("{base_sym}_{gi}");
                    used_gpu_syms.insert(disambig.clone());
                    disambig
                };
                let desc_size = njvm::gpu_embed::NJVM_GPU_DESC_SIZE;
                let mut sec_bytes = Vec::with_capacity(desc_size + gk.blob.len());
                sec_bytes.extend_from_slice(&njvm::gpu_embed::NJVM_GPU_DESC_MAGIC.to_le_bytes());
                sec_bytes.extend_from_slice(&gk.format.to_le_bytes());
                sec_bytes.extend_from_slice(&gk.blob_len.to_le_bytes());
                sec_bytes.extend_from_slice(&(desc_size as i64).to_le_bytes());
                sec_bytes.extend_from_slice(&gk.workgroup_size[0].to_le_bytes());
                sec_bytes.extend_from_slice(&gk.workgroup_size[1].to_le_bytes());
                sec_bytes.extend_from_slice(&gk.workgroup_size[2].to_le_bytes());
                sec_bytes.extend_from_slice(&gk.param_size.to_le_bytes());
                debug_assert_eq!(sec_bytes.len(), desc_size);
                sec_bytes.extend_from_slice(&gk.blob);
                let desc_gid = self.mb.add_gpu_kernel_section(&sym_name, sec_bytes);
                let reg_desc = self.mb.fn_gpu_register_desc();
                fb.emit(call_c_op(
                    reg_desc,
                    vec![
                        lget(rt_local),
                        NExpr::ExternGlobalAddr(name_gid),
                        c_u64(gk.name.len() as u64),
                        NExpr::ExternGlobalAddr(desc_gid),
                    ],
                    None,
                ));
            }

            let fallback_src = self.config.fallback_js_source.as_deref().unwrap_or("");
            let fb_gid = self.mb.add_rodata(
                "__tachyon_fallback_src".to_owned(),
                fallback_src.as_bytes(),
                1,
            );
            let fb_len = fallback_src.len() as u64;

            // Collect named compiled function bindings and build them on main's stack frame
            // (so FuncAddr relocations work natively without static data-to-text relocations).
            let mut named_bindings: Vec<(u32, u64, u32)> = Vec::new();
            for f in &self.aot_module.functions {
                if f.is_compiled()
                    && let Some(name) = &f.name
                    && name != "<entry>"
                    && let Some(&(_, entry_idx)) = self.func_indices.get(&f.id)
                {
                    let name_gid = self.mb.add_rodata(
                        format!("__tachyon_bind_name_{}", f.id.0),
                        name.as_bytes(),
                        1,
                    );
                    named_bindings.push((name_gid, name.len() as u64, entry_idx));
                }
            }

            let bindings_ptr = if named_bindings.is_empty() {
                c_null()
            } else {
                // TachyonAbiFuncBinding = { ptr: *const u8 (0), len: usize (8), entry: *const c_void (16) } = 24 bytes
                let arr_off = fb.alloc_frame_slot((named_bindings.len() as u32) * 24, 8);
                for (i, &(name_gid, name_len, entry_idx)) in named_bindings.iter().enumerate() {
                    let base = fb.frame_ptr(arr_off + (i as u32) * 24);
                    fb.emit(store(
                        MemType::Ptr,
                        base.clone(),
                        NExpr::ExternGlobalAddr(name_gid),
                        0,
                        8,
                    ));
                    fb.emit(store(MemType::I64, base.clone(), c_u64(name_len), 8, 8));
                    fb.emit(store(MemType::Ptr, base, NExpr::FuncAddr(entry_idx), 16, 8));
                }
                fb.frame_ptr(arr_off)
            };

            let run_main = self.mb.fn_rt_run_main_raw();
            fb.emit(call_c_op(
                run_main,
                vec![
                    lget(rt_local),
                    entry_expr,
                    NExpr::ExternGlobalAddr(fb_gid),
                    c_u64(fb_len),
                    bindings_ptr,
                    c_u64(named_bindings.len() as u64),
                    c_i32(1),
                    fb.frame_ptr(out_off),
                ],
                Some(rc_local),
            ));
            let rt_free = self.mb.fn_rt_free();
            fb.emit(call_c_op(rt_free, vec![lget(rt_local)], None));
        } else {
            let rt_new_aot = self.mb.fn_rt_new_aot();
            fb.emit(call_c_op(rt_new_aot, vec![c_null()], Some(rt_local)));
            fb.emit(Op::JmpIf {
                cond: bin(njvm_ir::BinaryOp::Eq, lget(rt_local), c_null(), Type::Ptr),
                target: null_rt,
            });
            let run_aot = self.mb.fn_rt_run_aot_entry();
            fb.emit(call_c_op(
                run_aot,
                vec![lget(rt_local), entry_expr, fb.frame_ptr(out_off)],
                Some(rc_local),
            ));
            let rt_free_aot = self.mb.fn_rt_free_aot();
            fb.emit(call_c_op(rt_free_aot, vec![lget(rt_local)], None));
        }

        fb.emit(Op::Return {
            vals: vec![lget(rc_local)],
        });
        fb.emit_label(null_rt);
        fb.emit(Op::Return {
            vals: vec![c_i32(1)],
        });
        fb.finish(&mut self.mb)
    }

    /// Refreshes all active loop-hoisted array & object pointers after a safepoint / mutation.
    pub(in crate::njvm_backend) fn emit_refresh_fast_buffers(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &FnCtx<'_>,
    ) {
        if ctx.fast_arrays.is_empty() && ctx.fast_objects.is_empty() {
            return;
        }
        let fast_objs: Vec<_> = ctx
            .fast_objects
            .iter()
            .map(|(lid, fo)| (*lid, fo.clone()))
            .collect();
        for (lid, fo) in fast_objs {
            let val = ctx.read_local(fb, lid);
            self.emit_hoist_obj_slots(fb, ctx.cx_local, val, fo.shape, fo.min_slots, fo.ptr_local);
        }
        let fast_arrs: Vec<_> = ctx
            .fast_arrays
            .iter()
            .map(|(lid, fa)| (*lid, fa.clone()))
            .collect();
        for (lid, fa) in fast_arrs {
            let val = ctx.read_local(fb, lid);
            self.emit_fetch_fast_buf(fb, ctx, val, &fa);
        }
    }

    pub(in crate::njvm_backend) fn emit_fetch_fast_buf(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &FnCtx<'_>,
        container_u64: NExpr,
        fa: &FastBufLocals,
    ) {
        let helper = match fa.typed {
            None => self.mb.fn_array_fast_buf(),
            Some(_) => self.mb.fn_ta_fast_buf(),
        };
        let ok = fb.add_local(Type::U8);
        fb.emit(call_c_op(
            helper,
            vec![
                lget(ctx.cx_local),
                container_u64,
                fb.frame_ptr(ctx.scratch_ptr_off),
                fb.frame_ptr(ctx.scratch_u32_off),
            ],
            Some(ok),
        ));
        let fail_lbl = fb.fresh_label();
        let done_lbl = fb.fresh_label();
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Eq,
                lget(ok),
                njvm_ir::Expr::Const {
                    ty: Type::U8,
                    val: njvm_ir::ConstVal::I32(0),
                },
                Type::U8,
            ),
            target: fail_lbl,
        });
        fb.emit(lset(
            fa.ptr_local,
            ir_helpers::load(MemType::Ptr, fb.frame_ptr(ctx.scratch_ptr_off), 0, 8),
        ));
        fb.emit(lset(
            fa.len_local,
            ir_helpers::load_u32(fb.frame_ptr(ctx.scratch_u32_off), 0),
        ));
        fb.emit(Op::Jmp { target: done_lbl });
        fb.emit_label(fail_lbl);
        fb.emit(lset(fa.ptr_local, c_null()));
        fb.emit(lset(fa.len_local, c_u32(0)));
        fb.emit_label(done_lbl);
    }

    pub(in crate::njvm_backend) fn emit_hoist_obj_slots(
        &mut self,
        fb: &mut FnBuilder,
        cx_local: u32,
        obj_u64: NExpr,
        shape: ShapeDescId,
        min_slots: u32,
        dst_ptr: u32,
    ) {
        let sg = self.shapes[shape.0 as usize];
        let done = fb.fresh_label();
        let obj_l = fb.add_local(Type::U64);
        fb.emit(lset(obj_l, obj_u64));
        fb.emit(lset(dst_ptr, c_null()));
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Ne,
                ir_helpers::val_hi16(lget(obj_l)),
                c_u64(abi::TAG_OBJECT_HI),
                Type::U64,
            ),
            target: done,
        });
        let cached_epoch = fb.add_local(Type::U32);
        fb.emit(lset(
            cached_epoch,
            ir_helpers::load_u32(NExpr::ExternGlobalAddr(sg.shape_epoch_gid), 0),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Eq,
                lget(cached_epoch),
                c_u32(0),
                Type::U32,
            ),
            target: done,
        });
        let hv = fb.add_local(Type::Ptr);
        fb.emit(lset(hv, ir_helpers::load_heap_view(lget(cx_local))));
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Ne,
                lget(cached_epoch),
                ir_helpers::load_u32(lget(hv), abi::HV_SHAPE_EPOCH),
                Type::U32,
            ),
            target: done,
        });
        let oid = fb.add_local(Type::U32);
        fb.emit(lset(oid, conv(Type::U64, Type::U32, lget(obj_l))));
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Ge,
                lget(oid),
                ir_helpers::load_u32(lget(hv), abi::HV_OBJECTS_LEN),
                Type::U32,
            ),
            target: done,
        });
        let objs_ptr = ir_helpers::load(MemType::Ptr, lget(hv), abi::HV_OBJECTS_PTR, 8);
        let hdr = fb.add_local(Type::Ptr);
        fb.emit(lset(
            hdr,
            ir_helpers::ptr_elem_u32(objs_ptr, lget(oid), u64::from(abi::OBJ_HDR_SIZE)),
        ));
        let cached_shape = ir_helpers::load_u32(NExpr::ExternGlobalAddr(sg.shape_cache_gid), 0);
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Ne,
                ir_helpers::load_u32(lget(hdr), abi::OBJ_HDR_SHAPE),
                cached_shape,
                Type::U32,
            ),
            target: done,
        });
        let slog = fb.add_local(Type::U32);
        fb.emit(lset(
            slog,
            ir_helpers::load_u8_u32(lget(hdr), abi::OBJ_HDR_SLOTS_LOG),
        ));
        fb.emit(Op::JmpIf {
            cond: bin(njvm_ir::BinaryOp::Eq, lget(slog), c_u32(0xFF), Type::U32),
            target: done,
        });
        let cap = bin(njvm_ir::BinaryOp::Shl, c_u32(1), lget(slog), Type::U32);
        fb.emit(Op::JmpIf {
            cond: bin(njvm_ir::BinaryOp::Gt, c_u32(min_slots), cap, Type::U32),
            target: done,
        });
        let vals_ptr = ir_helpers::load(MemType::Ptr, lget(hv), abi::HV_VALUES_PTR, 8);
        let sstart = ir_helpers::load_u32(lget(hdr), abi::OBJ_HDR_SLOTS_START);
        fb.emit(lset(dst_ptr, ir_helpers::ptr_elem_u32(vals_ptr, sstart, 8)));
        fb.emit_label(done);
    }

    pub(in crate::njvm_backend) fn emit_intern_string(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'_>,
        sid: StringId,
        dst_u64: u32,
    ) {
        let sg = self.strings[sid.0 as usize];
        let hv = fb.add_local(Type::Ptr);
        fb.emit(lset(hv, ir_helpers::load_heap_view(lget(ctx.cx_local))));
        let cached_hv = ir_helpers::load(
            MemType::Ptr,
            NExpr::ExternGlobalAddr(sg.cached_hv_gid),
            0,
            8,
        );
        let hit_lbl = fb.fresh_label();
        let done_lbl = fb.fresh_label();
        fb.emit(Op::JmpIf {
            cond: bin(njvm_ir::BinaryOp::Eq, cached_hv, lget(hv), Type::Ptr),
            target: hit_lbl,
        });
        let fn_cs = self.mb.fn_const_string();
        fb.emit(call_c_op(
            fn_cs,
            vec![
                lget(ctx.cx_local),
                NExpr::ExternGlobalAddr(sg.bytes_gid),
                c_u64(sg.len),
                NExpr::ExternGlobalAddr(sg.cached_val_gid),
            ],
            Some(ctx.st_local),
        ));
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit(store(
            MemType::Ptr,
            NExpr::ExternGlobalAddr(sg.cached_hv_gid),
            lget(hv),
            0,
            8,
        ));
        fb.emit_label(hit_lbl);
        fb.emit(lset(
            dst_u64,
            ir_helpers::load_u64(NExpr::ExternGlobalAddr(sg.cached_val_gid), 0),
        ));
        fb.emit_label(done_lbl);
    }

    /// Emits JS `ToInt32(d)`: fast inline path for `[-2^31, 2^31-1]`, slow call otherwise.
    pub(in crate::njvm_backend) fn emit_f64_to_i32(
        &mut self,
        fb: &mut FnBuilder,
        d_local: u32,
        dst_i32: u32,
    ) {
        let slow = fb.fresh_label();
        let done = fb.fresh_label();
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Lt,
                lget(d_local),
                c_f64(-2_147_483_648.0),
                Type::F64,
            ),
            target: slow,
        });
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Gt,
                lget(d_local),
                c_f64(2_147_483_647.0),
                Type::F64,
            ),
            target: slow,
        });
        // Reject NaN: (d == d) is false for NaN
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Ne,
                lget(d_local),
                lget(d_local),
                Type::F64,
            ),
            target: slow,
        });
        fb.emit(lset(dst_i32, conv(Type::F64, Type::I32, lget(d_local))));
        fb.emit(Op::Jmp { target: done });
        fb.emit_label(slow);
        let slow_fn = self.mb.fn_to_i32_slow();
        fb.emit(call_c_op(slow_fn, vec![lget(d_local)], Some(dst_i32)));
        fb.emit_label(done);
    }

    /// Emits inline fast unboxing `JsVal -> i32` with `tachyon_to_number` slow fallback.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::njvm_backend) fn emit_unbox_i32_helper(
        &mut self,
        fb: &mut FnBuilder,
        cx_local: u32,
        val_u64: u32,
        dst_i32: u32,
        st_local: u32,
        scratch_f64_off: u32,
        err_lbl: njvm_ir::LabelId,
    ) {
        let not_smi = fb.fresh_label();
        let not_f64 = fb.fresh_label();
        let done = fb.fresh_label();

        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Ne,
                ir_helpers::val_hi16(lget(val_u64)),
                c_u64(abi::TAG_INT32_HI),
                Type::U64,
            ),
            target: not_smi,
        });
        fb.emit(lset(dst_i32, conv(Type::U64, Type::I32, lget(val_u64))));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(not_smi);
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Ge,
                lget(val_u64),
                c_u64(abi::BOXED_MIN),
                Type::U64,
            ),
            target: not_f64,
        });
        let d_local = fb.add_local(Type::F64);
        fb.emit(lset(d_local, ir_helpers::raw_double_expr(lget(val_u64))));
        self.emit_f64_to_i32(fb, d_local, dst_i32);
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(not_f64);
        let to_num = self.mb.fn_to_number();
        fb.emit(call_c_op(
            to_num,
            vec![lget(cx_local), lget(val_u64), fb.frame_ptr(scratch_f64_off)],
            Some(st_local),
        ));
        fb.emit_check_status(st_local, err_lbl);
        let d2 = fb.add_local(Type::F64);
        fb.emit(lset(
            d2,
            ir_helpers::load(MemType::F64, fb.frame_ptr(scratch_f64_off), 0, 8),
        ));
        self.emit_f64_to_i32(fb, d2, dst_i32);
        fb.emit_label(done);
    }

    /// Emits inline fast unboxing `JsVal -> f64` with `tachyon_to_number` slow fallback.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::njvm_backend) fn emit_unbox_f64_helper(
        &mut self,
        fb: &mut FnBuilder,
        cx_local: u32,
        val_u64: u32,
        dst_f64: u32,
        st_local: u32,
        scratch_f64_off: u32,
        err_lbl: njvm_ir::LabelId,
    ) {
        let not_f64 = fb.fresh_label();
        let not_smi = fb.fresh_label();
        let done = fb.fresh_label();

        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Ge,
                lget(val_u64),
                c_u64(abi::BOXED_MIN),
                Type::U64,
            ),
            target: not_f64,
        });
        fb.emit(lset(dst_f64, ir_helpers::raw_double_expr(lget(val_u64))));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(not_f64);
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Ne,
                ir_helpers::val_hi16(lget(val_u64)),
                c_u64(abi::TAG_INT32_HI),
                Type::U64,
            ),
            target: not_smi,
        });
        let iv = conv(Type::U64, Type::I32, lget(val_u64));
        fb.emit(lset(dst_f64, conv(Type::I32, Type::F64, iv)));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(not_smi);
        let to_num = self.mb.fn_to_number();
        fb.emit(call_c_op(
            to_num,
            vec![lget(cx_local), lget(val_u64), fb.frame_ptr(scratch_f64_off)],
            Some(st_local),
        ));
        fb.emit_check_status(st_local, err_lbl);
        fb.emit(lset(
            dst_f64,
            ir_helpers::load(MemType::F64, fb.frame_ptr(scratch_f64_off), 0, 8),
        ));
        fb.emit_label(done);
    }

    /// Context-aware `JsVal -> i32` unbox that roots `val_u64` (and any lazy shadow param)
    /// inside the cold `tachyon_to_number` slow path.
    pub(in crate::njvm_backend) fn emit_unbox_i32_ctx(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        val_u64: u32,
        dst_i32: u32,
    ) {
        if !ctx.lazy_shadow_frame {
            self.emit_unbox_i32_helper(
                fb,
                ctx.cx_local,
                val_u64,
                dst_i32,
                ctx.st_local,
                ctx.scratch_f64_off,
                ctx.err_target(),
            );
            return;
        }
        let not_smi = fb.fresh_label();
        let not_f64 = fb.fresh_label();
        let done = fb.fresh_label();
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Ne,
                ir_helpers::val_hi16(lget(val_u64)),
                c_u64(abi::TAG_INT32_HI),
                Type::U64,
            ),
            target: not_smi,
        });
        fb.emit(lset(dst_i32, conv(Type::U64, Type::I32, lget(val_u64))));
        fb.emit(Op::Jmp { target: done });
        fb.emit_label(not_smi);
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Ge,
                lget(val_u64),
                c_u64(abi::BOXED_MIN),
                Type::U64,
            ),
            target: not_f64,
        });
        let d_local = fb.add_local(Type::F64);
        fb.emit(lset(d_local, ir_helpers::raw_double_expr(lget(val_u64))));
        self.emit_f64_to_i32(fb, d_local, dst_i32);
        fb.emit(Op::Jmp { target: done });
        fb.emit_label(not_f64);
        let saved = ctx.push_temp_roots(fb, &[lget(val_u64)]);
        let to_num = self.mb.fn_to_number();
        fb.emit(call_c_op(
            to_num,
            vec![
                lget(ctx.cx_local),
                lget(val_u64),
                fb.frame_ptr(ctx.scratch_f64_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        let d2 = fb.add_local(Type::F64);
        fb.emit(lset(
            d2,
            ir_helpers::load(MemType::F64, fb.frame_ptr(ctx.scratch_f64_off), 0, 8),
        ));
        self.emit_f64_to_i32(fb, d2, dst_i32);
        fb.emit_label(done);
    }

    /// Context-aware `JsVal -> f64` unbox that roots `val_u64` (and any lazy shadow param)
    /// inside the cold `tachyon_to_number` slow path.
    pub(in crate::njvm_backend) fn emit_unbox_f64_ctx(
        &mut self,
        fb: &mut FnBuilder,
        ctx: &mut FnCtx<'a>,
        val_u64: u32,
        dst_f64: u32,
    ) {
        if !ctx.lazy_shadow_frame {
            self.emit_unbox_f64_helper(
                fb,
                ctx.cx_local,
                val_u64,
                dst_f64,
                ctx.st_local,
                ctx.scratch_f64_off,
                ctx.err_target(),
            );
            return;
        }
        let not_f64 = fb.fresh_label();
        let not_smi = fb.fresh_label();
        let done = fb.fresh_label();
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Ge,
                lget(val_u64),
                c_u64(abi::BOXED_MIN),
                Type::U64,
            ),
            target: not_f64,
        });
        fb.emit(lset(dst_f64, ir_helpers::raw_double_expr(lget(val_u64))));
        fb.emit(Op::Jmp { target: done });
        fb.emit_label(not_f64);
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Ne,
                ir_helpers::val_hi16(lget(val_u64)),
                c_u64(abi::TAG_INT32_HI),
                Type::U64,
            ),
            target: not_smi,
        });
        let iv = conv(Type::U64, Type::I32, lget(val_u64));
        fb.emit(lset(dst_f64, conv(Type::I32, Type::F64, iv)));
        fb.emit(Op::Jmp { target: done });
        fb.emit_label(not_smi);
        let saved = ctx.push_temp_roots(fb, &[lget(val_u64)]);
        let to_num = self.mb.fn_to_number();
        fb.emit(call_c_op(
            to_num,
            vec![
                lget(ctx.cx_local),
                lget(val_u64),
                fb.frame_ptr(ctx.scratch_f64_off),
            ],
            Some(ctx.st_local),
        ));
        ctx.pop_temp_roots(fb, saved);
        fb.emit_check_status(ctx.st_local, ctx.err_target());
        fb.emit(lset(
            dst_f64,
            ir_helpers::load(MemType::F64, fb.frame_ptr(ctx.scratch_f64_off), 0, 8),
        ));
        fb.emit_label(done);
    }

    /// Emits inline JS truthiness `JsVal -> i32 (0|1)` with `tachyon_to_boolean` slow fallback.
    pub(in crate::njvm_backend) fn emit_truthy_jsval(
        &mut self,
        fb: &mut FnBuilder,
        cx_local: u32,
        val_u64: u32,
        dst_i32: u32,
    ) {
        let check_true = fb.fresh_label();
        let check_smi = fb.fresh_label();
        let check_f64 = fb.fresh_label();
        let slow = fb.fresh_label();
        let done = fb.fresh_label();

        // false / undefined / null -> 0
        let is_falsy_imm = bin(
            njvm_ir::BinaryOp::Or,
            bin(
                njvm_ir::BinaryOp::Eq,
                lget(val_u64),
                c_u64(abi::VAL_FALSE),
                Type::U64,
            ),
            bin(
                njvm_ir::BinaryOp::Or,
                bin(
                    njvm_ir::BinaryOp::Eq,
                    lget(val_u64),
                    c_u64(abi::VAL_UNDEFINED),
                    Type::U64,
                ),
                bin(
                    njvm_ir::BinaryOp::Eq,
                    lget(val_u64),
                    c_u64(abi::VAL_NULL),
                    Type::U64,
                ),
                Type::I32,
            ),
            Type::I32,
        );
        fb.emit(Op::JmpIf {
            cond: bin(njvm_ir::BinaryOp::Eq, is_falsy_imm, c_i32(0), Type::I32),
            target: check_true,
        });
        fb.emit(lset(dst_i32, c_i32(0)));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(check_true);
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Ne,
                lget(val_u64),
                c_u64(abi::VAL_TRUE),
                Type::U64,
            ),
            target: check_smi,
        });
        fb.emit(lset(dst_i32, c_i32(1)));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(check_smi);
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Ne,
                ir_helpers::val_hi16(lget(val_u64)),
                c_u64(abi::TAG_INT32_HI),
                Type::U64,
            ),
            target: check_f64,
        });
        let lo = conv(Type::U64, Type::U32, lget(val_u64));
        fb.emit(lset(
            dst_i32,
            bin(njvm_ir::BinaryOp::Ne, lo, c_u32(0), Type::U32),
        ));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(check_f64);
        fb.emit(Op::JmpIf {
            cond: bin(
                njvm_ir::BinaryOp::Ge,
                lget(val_u64),
                c_u64(abi::BOXED_MIN),
                Type::U64,
            ),
            target: slow,
        });
        let d = fb.add_local(Type::F64);
        fb.emit(lset(d, ir_helpers::raw_double_expr(lget(val_u64))));
        // truthy iff d != 0.0 && d == d (not NaN)
        let nz = bin(njvm_ir::BinaryOp::Ne, lget(d), c_f64(0.0), Type::F64);
        let not_nan = bin(njvm_ir::BinaryOp::Eq, lget(d), lget(d), Type::F64);
        fb.emit(lset(
            dst_i32,
            bin(njvm_ir::BinaryOp::And, nz, not_nan, Type::I32),
        ));
        fb.emit(Op::Jmp { target: done });

        fb.emit_label(slow);
        let to_bool = self.mb.fn_to_boolean();
        let b8 = fb.add_local(Type::U8);
        fb.emit(call_c_op(
            to_bool,
            vec![lget(cx_local), lget(val_u64)],
            Some(b8),
        ));
        fb.emit(lset(
            dst_i32,
            bin(
                njvm_ir::BinaryOp::Ne,
                conv(Type::U8, Type::I32, lget(b8)),
                c_i32(0),
                Type::I32,
            ),
        ));
        fb.emit_label(done);
    }
}

/// True if evaluating expr may trigger GC (either via Effects::CALL or first-time
/// string literal interning via tachyon_const_string).
pub(in crate::njvm_backend) fn expr_may_allocate(expr: &crate::ir::Expr) -> bool {
    if expr.fx.may_gc() {
        return true;
    }
    match &expr.kind {
        crate::ir::ExprKind::Const(crate::ir::ConstLit::String(_)) => true,
        crate::ir::ExprKind::Binary { lhs, rhs, .. } => {
            expr_may_allocate(lhs) || expr_may_allocate(rhs)
        }
        crate::ir::ExprKind::Unary { arg, .. }
        | crate::ir::ExprKind::Convert { arg, .. }
        | crate::ir::ExprKind::NewTypedArray { arg, .. } => expr_may_allocate(arg),
        crate::ir::ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_may_allocate(cond) || expr_may_allocate(then_expr) || expr_may_allocate(else_expr)
        }
        crate::ir::ExprKind::Logical { lhs, rhs, .. } => {
            expr_may_allocate(lhs) || expr_may_allocate(rhs)
        }
        crate::ir::ExprKind::PropGet { object, key, .. } => {
            expr_may_allocate(object)
                || matches!(key, crate::ir::PropKey::Computed(k) if expr_may_allocate(k))
        }
        crate::ir::ExprKind::ElemGet {
            container, index, ..
        } => expr_may_allocate(container) || expr_may_allocate(index),
        crate::ir::ExprKind::LenGet { container } => expr_may_allocate(container),
        crate::ir::ExprKind::SoaGet { index, .. } => expr_may_allocate(index),
        crate::ir::ExprKind::RawMemLoad { ptr, offset, .. } => {
            expr_may_allocate(ptr) || expr_may_allocate(offset)
        }
        crate::ir::ExprKind::RawMemStore {
            ptr, offset, value, ..
        } => expr_may_allocate(ptr) || expr_may_allocate(offset) || expr_may_allocate(value),
        _ => false,
    }
}

fn stmts_assign_local(stmts: &[crate::ir::Stmt], target: LocalId) -> bool {
    use crate::ir::StmtKind;
    stmts.iter().any(|s| match &s.kind {
        StmtKind::AssignLocal { local, .. } => *local == target,
        StmtKind::Block { body, .. } => stmts_assign_local(body, target),
        StmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            stmts_assign_local(then_body, target)
                || else_body
                    .as_deref()
                    .is_some_and(|b| stmts_assign_local(b, target))
        }
        StmtKind::Loop { body, update, .. } => {
            stmts_assign_local(body, target)
                || update
                    .as_deref()
                    .is_some_and(|b| stmts_assign_local(b, target))
        }
        StmtKind::Switch {
            cases,
            default_body,
            ..
        } => {
            cases.iter().any(|c| stmts_assign_local(&c.body, target))
                || default_body
                    .as_deref()
                    .is_some_and(|b| stmts_assign_local(b, target))
        }
        StmtKind::Try {
            try_body,
            catch_local,
            catch_body,
            finally_body,
        } => {
            *catch_local == Some(target)
                || stmts_assign_local(try_body, target)
                || catch_body
                    .as_deref()
                    .is_some_and(|b| stmts_assign_local(b, target))
                || finally_body
                    .as_deref()
                    .is_some_and(|b| stmts_assign_local(b, target))
        }
        _ => false,
    })
}

/// Returns true when every possible GC safepoint in `stmts` sits strictly inside
/// cold fallback branches (never on the hot path), so the function can skip prologue/epilogue
/// shadow root frame setup and push/pop a frame lazily only if a cold fallback executes.
fn stmts_are_cold_gc_only(stmts: &[crate::ir::Stmt]) -> bool {
    use crate::ir::{BinOp, ConstLit, ConvertOp, Expr, ExprKind, PropKey, StmtKind, UnOp};
    fn expr_ok(e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Const(c) => !matches!(c, ConstLit::String(_)),
            ExprKind::Local(_) | ExprKind::UpvalueGet { .. } => true,
            ExprKind::Unary { op, arg, .. } => {
                (!op.may_call() || matches!(op, UnOp::JsToNumber | UnOp::JsTruthy)) && expr_ok(arg)
            }
            ExprKind::Binary { op, lhs, rhs, .. } => {
                let op_ok = !op.may_call()
                    || matches!(
                        op,
                        BinOp::JsAdd
                            | BinOp::JsEq
                            | BinOp::JsStrictEq
                            | BinOp::JsLt
                            | BinOp::JsLe
                            | BinOp::JsGt
                            | BinOp::JsGe
                    );
                // Avoid hot push_temp_roots(lhs) in emit_binary when lhs is a heap JsVal and rhs may cold-GC.
                let lhs_is_prim = lhs.ty != ValType::JsVal
                    || matches!(
                        lhs.kind,
                        ExprKind::Const(
                            ConstLit::Undefined
                                | ConstLit::Null
                                | ConstLit::Bool(_)
                                | ConstLit::I32(_)
                                | ConstLit::U32(_)
                                | ConstLit::F64(_)
                        ) | ExprKind::Convert {
                            op: ConvertOp::BoxI32
                                | ConvertOp::BoxU32
                                | ConvertOp::BoxF64
                                | ConvertOp::BoxBool,
                            ..
                        }
                    );
                let no_hot_root = lhs_is_prim || !expr_may_allocate(rhs);
                op_ok && no_hot_root && expr_ok(lhs) && expr_ok(rhs)
            }
            ExprKind::Convert { arg, .. } => expr_ok(arg),
            ExprKind::Select {
                cond,
                then_expr,
                else_expr,
            } => expr_ok(cond) && expr_ok(then_expr) && expr_ok(else_expr),
            ExprKind::Logical { lhs, rhs, .. } => expr_ok(lhs) && expr_ok(rhs),
            ExprKind::PropGet {
                object,
                key: PropKey::Named(_),
                ..
            } => expr_ok(object),
            _ => false,
        }
    }
    stmts.iter().all(|s| match &s.kind {
        StmtKind::AssignLocal { value, .. }
        | StmtKind::AssignUpvalue { value, .. }
        | StmtKind::Expr(value) => expr_ok(value),
        StmtKind::Return { value } => value.as_ref().is_none_or(expr_ok),
        StmtKind::Block { body, .. } => stmts_are_cold_gc_only(body),
        StmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_ok(cond)
                && stmts_are_cold_gc_only(then_body)
                && else_body.as_deref().is_none_or(stmts_are_cold_gc_only)
        }
        _ => false,
    })
}

/// Greatest-fixpoint analysis: finds compiled functions that never touch `cx`, `_this`,
/// upvalues, heap/GC, exceptions, or non-pure callees, so they can use a direct value-return
/// native calling convention without `cx`/`_this`/`_out`/status/shadow-frame overhead.
fn collect_suspend_states(stmts: &[crate::ir::Stmt], out: &mut Vec<u32>) {
    use crate::ir::StmtKind;
    for s in stmts {
        match &s.kind {
            StmtKind::Suspend { state_id, .. } => out.push(*state_id),
            StmtKind::Block { body, .. } => collect_suspend_states(body, out),
            StmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_suspend_states(then_body, out);
                if let Some(eb) = else_body {
                    collect_suspend_states(eb, out);
                }
            }
            StmtKind::Loop { body, update, .. } => {
                collect_suspend_states(body, out);
                if let Some(up) = update {
                    collect_suspend_states(up, out);
                }
            }
            StmtKind::Switch {
                cases,
                default_body,
                ..
            } => {
                for c in cases {
                    collect_suspend_states(&c.body, out);
                }
                if let Some(db) = default_body {
                    collect_suspend_states(db, out);
                }
            }
            StmtKind::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                collect_suspend_states(try_body, out);
                if let Some(cb) = catch_body {
                    collect_suspend_states(cb, out);
                }
                if let Some(fb) = finally_body {
                    collect_suspend_states(fb, out);
                }
            }
            _ => {}
        }
    }
}

/// Computes the set of locals live after each `StmtKind::Suspend` (conservatively
/// covering loops, switch fallthrough, break/continue, and try/catch/finally).
fn compute_coro_suspend_liveness(
    func: &AotFunction,
    body: &[crate::ir::Stmt],
) -> HashMap<u32, Vec<LocalId>> {
    use crate::ir::{Expr, ExprKind, PropKey, Stmt, StmtKind};
    use std::collections::BTreeSet;

    fn expr_uses(expr: &Expr, live: &mut BTreeSet<LocalId>) {
        match &expr.kind {
            ExprKind::Local(id) => {
                live.insert(*id);
            }
            ExprKind::Const(_)
            | ExprKind::GlobalGet { .. }
            | ExprKind::UpvalueGet { .. }
            | ExprKind::This => {}
            ExprKind::Binary { lhs, rhs, .. } => {
                expr_uses(rhs, live);
                expr_uses(lhs, live);
            }
            ExprKind::Unary { arg, .. }
            | ExprKind::Convert { arg, .. }
            | ExprKind::LenGet { container: arg }
            | ExprKind::NewTypedArray { arg, .. } => {
                expr_uses(arg, live);
            }
            ExprKind::Select {
                cond,
                then_expr,
                else_expr,
            } => {
                expr_uses(then_expr, live);
                expr_uses(else_expr, live);
                expr_uses(cond, live);
            }
            ExprKind::Logical { lhs, rhs, .. } => {
                expr_uses(rhs, live);
                expr_uses(lhs, live);
            }
            ExprKind::NewObj { values, .. } => {
                for v in values.iter().rev() {
                    expr_uses(v, live);
                }
            }
            ExprKind::NewArray { elements, .. } => {
                for e in elements.iter().rev() {
                    expr_uses(e, live);
                }
            }
            ExprKind::PropGet { object, key, .. } => {
                if let PropKey::Computed(k) = key {
                    expr_uses(k, live);
                }
                expr_uses(object, live);
            }
            ExprKind::ElemGet {
                container, index, ..
            } => {
                expr_uses(index, live);
                expr_uses(container, live);
            }
            ExprKind::CallDirect { args, .. } | ExprKind::CallAbi { args, .. } => {
                for a in args.iter().rev() {
                    expr_uses(a, live);
                }
            }
            ExprKind::CallDynamic {
                callee,
                this_arg,
                args,
                ..
            } => {
                for a in args.iter().rev() {
                    expr_uses(a, live);
                }
                if let Some(t) = this_arg {
                    expr_uses(t, live);
                }
                expr_uses(callee, live);
            }
            ExprKind::MakeClosure { captures, .. } => {
                for c in captures.iter().rev() {
                    expr_uses(c, live);
                }
            }
            ExprKind::ArrayHoCall {
                array,
                captures,
                init,
                ..
            } => {
                if let Some(i) = init {
                    expr_uses(i, live);
                }
                for c in captures.iter().rev() {
                    expr_uses(c, live);
                }
                expr_uses(array, live);
            }
            ExprKind::ArrayPush1 { array, value, .. } => {
                expr_uses(value, live);
                expr_uses(array, live);
            }
            _ => {}
        }
    }

    fn stmts_back(
        stmts: &[Stmt],
        live: &mut BTreeSet<LocalId>,
        out: &mut HashMap<u32, BTreeSet<LocalId>>,
        all_locals: &BTreeSet<LocalId>,
        has_unhandled_expr: &mut bool,
    ) {
        for stmt in stmts.iter().rev() {
            stmt_back(stmt, live, out, all_locals, has_unhandled_expr);
        }
    }

    fn check_expr(
        expr: &Expr,
        live: &mut BTreeSet<LocalId>,
        all_locals: &BTreeSet<LocalId>,
        has_unhandled: &mut bool,
    ) {
        match &expr.kind {
            ExprKind::Const(_)
            | ExprKind::Local(_)
            | ExprKind::GlobalGet { .. }
            | ExprKind::UpvalueGet { .. }
            | ExprKind::This
            | ExprKind::Binary { .. }
            | ExprKind::Unary { .. }
            | ExprKind::Convert { .. }
            | ExprKind::LenGet { .. }
            | ExprKind::NewTypedArray { .. }
            | ExprKind::Select { .. }
            | ExprKind::Logical { .. }
            | ExprKind::NewObj { .. }
            | ExprKind::NewArray { .. }
            | ExprKind::PropGet { .. }
            | ExprKind::ElemGet { .. }
            | ExprKind::CallDirect { .. }
            | ExprKind::CallAbi { .. }
            | ExprKind::CallDynamic { .. }
            | ExprKind::MakeClosure { .. }
            | ExprKind::ArrayHoCall { .. }
            | ExprKind::ArrayPush1 { .. } => {
                expr_uses(expr, live);
            }
            _ => {
                *has_unhandled = true;
                live.extend(all_locals.iter().copied());
            }
        }
    }

    fn stmt_back(
        stmt: &Stmt,
        live: &mut BTreeSet<LocalId>,
        out: &mut HashMap<u32, BTreeSet<LocalId>>,
        all_locals: &BTreeSet<LocalId>,
        has_unhandled: &mut bool,
    ) {
        match &stmt.kind {
            StmtKind::Expr(e) => check_expr(e, live, all_locals, has_unhandled),
            StmtKind::AssignLocal { local, value } => {
                live.remove(local);
                check_expr(value, live, all_locals, has_unhandled);
            }
            StmtKind::AssignGlobal { value, .. }
            | StmtKind::AssignUpvalue { value, .. }
            | StmtKind::Throw { value, .. } => {
                check_expr(value, live, all_locals, has_unhandled);
            }
            StmtKind::PropSet {
                object, key, value, ..
            } => {
                check_expr(value, live, all_locals, has_unhandled);
                if let PropKey::Computed(k) = key {
                    check_expr(k, live, all_locals, has_unhandled);
                }
                check_expr(object, live, all_locals, has_unhandled);
            }
            StmtKind::ElemSet {
                container,
                index,
                value,
                ..
            } => {
                check_expr(value, live, all_locals, has_unhandled);
                check_expr(index, live, all_locals, has_unhandled);
                check_expr(container, live, all_locals, has_unhandled);
            }
            StmtKind::SoaSet { index, value, .. } => {
                check_expr(value, live, all_locals, has_unhandled);
                check_expr(index, live, all_locals, has_unhandled);
            }
            StmtKind::Block { body, .. } => stmts_back(body, live, out, all_locals, has_unhandled),
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let mut tl = live.clone();
                stmts_back(then_body, &mut tl, out, all_locals, has_unhandled);
                let mut el = live.clone();
                if let Some(eb) = else_body {
                    stmts_back(eb, &mut el, out, all_locals, has_unhandled);
                }
                live.clear();
                live.extend(tl);
                live.extend(el);
                check_expr(cond, live, all_locals, has_unhandled);
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                let after_loop = live.clone();
                let mut header_live = after_loop.clone();
                loop {
                    let prev = header_live.clone();
                    let mut iter_live = header_live.clone();
                    iter_live.extend(after_loop.iter().copied());
                    if let Some(u) = update {
                        stmts_back(u, &mut iter_live, out, all_locals, has_unhandled);
                    }
                    stmts_back(body, &mut iter_live, out, all_locals, has_unhandled);
                    if let Some(c) = cond {
                        check_expr(c, &mut iter_live, all_locals, has_unhandled);
                    }
                    header_live.extend(iter_live);
                    if header_live == prev {
                        break;
                    }
                }
                *live = header_live;
            }
            StmtKind::Switch {
                subject,
                cases,
                default_body,
                ..
            } => {
                let after = live.clone();
                let mut merged = after.clone();
                if let Some(db) = default_body {
                    let mut dl = after.clone();
                    stmts_back(db, &mut dl, out, all_locals, has_unhandled);
                    merged.extend(dl);
                }
                let mut ft = after;
                for c in cases.iter().rev() {
                    let mut cl = ft.clone();
                    stmts_back(&c.body, &mut cl, out, all_locals, has_unhandled);
                    check_expr(&c.test, &mut cl, all_locals, has_unhandled);
                    merged.extend(cl.iter().copied());
                    ft = cl;
                }
                *live = merged;
                check_expr(subject, live, all_locals, has_unhandled);
            }
            StmtKind::Break { .. } | StmtKind::Continue { .. } => {
                // Conservatively keep all locals live across arbitrary break/continue
                live.extend(all_locals.iter().copied());
            }
            StmtKind::Return { value } => {
                live.clear();
                if let Some(v) = value {
                    check_expr(v, live, all_locals, has_unhandled);
                }
            }
            StmtKind::Try {
                try_body,
                catch_local,
                catch_body,
                finally_body,
            } => {
                if let Some(fb) = finally_body {
                    stmts_back(fb, live, out, all_locals, has_unhandled);
                }
                let mut catch_live = live.clone();
                if let Some(cb) = catch_body {
                    stmts_back(cb, &mut catch_live, out, all_locals, has_unhandled);
                }
                if let Some(cl) = catch_local {
                    catch_live.remove(cl);
                }
                let mut try_live = live.clone();
                try_live.extend(catch_live.iter().copied());
                stmts_back(try_body, &mut try_live, out, all_locals, has_unhandled);
                *live = try_live;
            }
            StmtKind::Suspend {
                value,
                result_local,
                state_id,
                ..
            } => {
                live.remove(result_local);
                out.entry(*state_id)
                    .or_default()
                    .extend(live.iter().copied());
                check_expr(value, live, all_locals, has_unhandled);
            }
        }
    }

    let all_locals: BTreeSet<LocalId> = func.locals.iter().map(|d| d.id).collect();
    let mut out: HashMap<u32, BTreeSet<LocalId>> = HashMap::new();
    let mut live: BTreeSet<LocalId> = BTreeSet::new();
    let mut has_unhandled = false;
    stmts_back(body, &mut live, &mut out, &all_locals, &mut has_unhandled);

    if has_unhandled {
        let all_vec: Vec<LocalId> = all_locals.into_iter().collect();
        let mut state_ids = Vec::new();
        collect_suspend_states(body, &mut state_ids);
        return state_ids
            .into_iter()
            .map(|sid| (sid, all_vec.clone()))
            .collect();
    }
    out.into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect()
}

struct ScalarIterPlan {
    gen_targets: HashMap<LocalId, crate::ir::FuncId>,
    result_locals: HashMap<LocalId, LocalId>,
}

/// Finds non-escaping iterator result locals `r` that are only assigned `g.next([arg])`
/// (where `g` is created from a known compiled AOT generator function) and only read
/// via `r.value` and `r.done`.
fn analyze_scalar_iter_results(
    module: &AotModule,
    func: &AotFunction,
    body: &[crate::ir::Stmt],
) -> ScalarIterPlan {
    use crate::ir::{Expr, ExprKind, PropKey, Stmt, StmtKind, StringId};
    use crate::module::CoroutineKind;

    // 1. Collect top-level global names bound to compiled Generator functions.
    let mut global_gens: HashMap<StringId, crate::ir::FuncId> = HashMap::new();
    if let Some(entry_id) = module.entry_function
        && let Some(entry_fn) = module.functions.get(entry_id.0 as usize)
        && let FunctionLowering::Compiled {
            body: entry_body, ..
        } = &entry_fn.lowering
    {
        for s in entry_body {
            if let StmtKind::AssignGlobal { name, value, .. } = &s.kind
                && let ExprKind::MakeClosure {
                    func: target_fid,
                    captures,
                    ..
                } = &value.kind
                && captures.is_empty()
                && let Some(tf) = module.functions.get(target_fid.0 as usize)
                && tf.is_compiled()
                && tf.coroutine == CoroutineKind::Generator
            {
                global_gens.insert(*name, *target_fid);
            }
        }
    }
    if global_gens.is_empty() {
        return ScalarIterPlan {
            gen_targets: HashMap::new(),
            result_locals: HashMap::new(),
        };
    }

    let next_sid = module
        .strings
        .iter()
        .position(|s| s == "next")
        .map(|i| StringId(i as u32));
    let val_sid = module
        .strings
        .iter()
        .position(|s| s == "value")
        .map(|i| StringId(i as u32));
    let done_sid = module
        .strings
        .iter()
        .position(|s| s == "done")
        .map(|i| StringId(i as u32));
    let Some(next_sid) = next_sid else {
        return ScalarIterPlan {
            gen_targets: HashMap::new(),
            result_locals: HashMap::new(),
        };
    };

    // 2. Find local variables assigned a call to a known generator function.
    let mut gen_targets: HashMap<LocalId, crate::ir::FuncId> = HashMap::new();
    fn collect_gen_locals(
        stmts: &[Stmt],
        global_gens: &HashMap<StringId, crate::ir::FuncId>,
        out: &mut HashMap<LocalId, crate::ir::FuncId>,
    ) {
        for s in stmts {
            match &s.kind {
                StmtKind::AssignLocal { local, value } => {
                    if let ExprKind::CallDynamic {
                        callee,
                        is_new: false,
                        ..
                    } = &value.kind
                        && let ExprKind::GlobalGet { name } = callee.kind
                        && let Some(&fid) = global_gens.get(&name)
                    {
                        out.insert(*local, fid);
                    }
                }
                StmtKind::Block { body, .. } => collect_gen_locals(body, global_gens, out),
                StmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    collect_gen_locals(then_body, global_gens, out);
                    if let Some(eb) = else_body {
                        collect_gen_locals(eb, global_gens, out);
                    }
                }
                StmtKind::Loop { body, update, .. } => {
                    collect_gen_locals(body, global_gens, out);
                    if let Some(u) = update {
                        collect_gen_locals(u, global_gens, out);
                    }
                }
                StmtKind::Switch {
                    cases,
                    default_body,
                    ..
                } => {
                    for c in cases {
                        collect_gen_locals(&c.body, global_gens, out);
                    }
                    if let Some(d) = default_body {
                        collect_gen_locals(d, global_gens, out);
                    }
                }
                StmtKind::Try {
                    try_body,
                    catch_body,
                    finally_body,
                    ..
                } => {
                    collect_gen_locals(try_body, global_gens, out);
                    if let Some(cb) = catch_body {
                        collect_gen_locals(cb, global_gens, out);
                    }
                    if let Some(fb) = finally_body {
                        collect_gen_locals(fb, global_gens, out);
                    }
                }
                _ => {}
            }
        }
    }
    collect_gen_locals(body, &global_gens, &mut gen_targets);
    if gen_targets.is_empty() {
        return ScalarIterPlan {
            gen_targets,
            result_locals: HashMap::new(),
        };
    }

    // 3. Check every local's defs and uses to find non-escaping iterator results.
    #[derive(Default)]
    struct ResUsage {
        gen_local: Option<LocalId>,
        valid_defs: usize,
        invalid_defs: usize,
        valid_uses: usize,
        invalid_uses: usize,
    }

    fn match_gen_next(
        e: &Expr,
        next_sid: StringId,
        gen_targets: &HashMap<LocalId, crate::ir::FuncId>,
    ) -> Option<LocalId> {
        let ExprKind::CallDynamic {
            callee,
            this_arg: Some(this_e),
            args,
            is_new: false,
            ..
        } = &e.kind
        else {
            return None;
        };
        if args.len() > 1 {
            return None;
        }
        let ExprKind::Local(this_lid) = this_e.kind else {
            return None;
        };
        if !gen_targets.contains_key(&this_lid) {
            return None;
        }
        if let ExprKind::PropGet {
            object,
            key: PropKey::Named(sid),
            ..
        } = &callee.kind
            && *sid == next_sid
            && matches!(object.kind, ExprKind::Local(obj_lid) if obj_lid == this_lid)
        {
            return Some(this_lid);
        }
        None
    }

    fn scan_expr(
        e: &Expr,
        val_sid: Option<StringId>,
        done_sid: Option<StringId>,
        usage: &mut HashMap<LocalId, ResUsage>,
    ) {
        match &e.kind {
            ExprKind::PropGet {
                object,
                key: PropKey::Named(sid),
                ..
            } if (Some(*sid) == val_sid || Some(*sid) == done_sid) => {
                if let ExprKind::Local(lid) = object.kind {
                    usage.entry(lid).or_default().valid_uses += 1;
                    return;
                }
                scan_expr(object, val_sid, done_sid, usage);
            }
            ExprKind::Local(lid) => {
                usage.entry(*lid).or_default().invalid_uses += 1;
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
            | ExprKind::SoaGet { index: arg, .. } => scan_expr(arg, val_sid, done_sid, usage),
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
            }
            | ExprKind::Logical { lhs, rhs, .. } => {
                scan_expr(lhs, val_sid, done_sid, usage);
                scan_expr(rhs, val_sid, done_sid, usage);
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
                scan_expr(cond, val_sid, done_sid, usage);
                scan_expr(then_expr, val_sid, done_sid, usage);
                scan_expr(else_expr, val_sid, done_sid, usage);
            }
            ExprKind::PropGet { object, key, .. } => {
                scan_expr(object, val_sid, done_sid, usage);
                if let PropKey::Computed(k) = key {
                    scan_expr(k, val_sid, done_sid, usage);
                }
            }
            ExprKind::CallDirect { args, .. }
            | ExprKind::CallAbi { args, .. }
            | ExprKind::NewObj { values: args, .. }
            | ExprKind::NewArray { elements: args, .. }
            | ExprKind::MakeClosure { captures: args, .. }
            | ExprKind::SoaPush { fields: args, .. } => {
                for a in args {
                    scan_expr(a, val_sid, done_sid, usage);
                }
            }
            ExprKind::CallDynamic {
                callee,
                this_arg,
                args,
                ..
            } => {
                scan_expr(callee, val_sid, done_sid, usage);
                if let Some(t) = this_arg {
                    scan_expr(t, val_sid, done_sid, usage);
                }
                for a in args {
                    scan_expr(a, val_sid, done_sid, usage);
                }
            }
            ExprKind::ArrayHoCall {
                array,
                captures,
                init,
                ..
            } => {
                scan_expr(array, val_sid, done_sid, usage);
                for c in captures {
                    scan_expr(c, val_sid, done_sid, usage);
                }
                if let Some(i) = init {
                    scan_expr(i, val_sid, done_sid, usage);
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
                scan_expr(array, val_sid, done_sid, usage);
                for c in filter_caps
                    .iter()
                    .chain(map_caps.iter())
                    .chain(reduce_caps.iter())
                {
                    scan_expr(c, val_sid, done_sid, usage);
                }
                scan_expr(init, val_sid, done_sid, usage);
            }
            ExprKind::ArrayFilterLen {
                array, filter_caps, ..
            } => {
                scan_expr(array, val_sid, done_sid, usage);
                for c in filter_caps {
                    scan_expr(c, val_sid, done_sid, usage);
                }
            }
        }
    }

    fn scan_stmts(
        stmts: &[Stmt],
        next_sid: StringId,
        val_sid: Option<StringId>,
        done_sid: Option<StringId>,
        gen_targets: &HashMap<LocalId, crate::ir::FuncId>,
        usage: &mut HashMap<LocalId, ResUsage>,
    ) {
        for s in stmts {
            match &s.kind {
                StmtKind::AssignLocal { local, value } => {
                    if let Some(glid) = match_gen_next(value, next_sid, gen_targets) {
                        let u = usage.entry(*local).or_default();
                        match u.gen_local {
                            None => {
                                u.gen_local = Some(glid);
                                u.valid_defs += 1;
                            }
                            Some(prev) if prev == glid => {
                                u.valid_defs += 1;
                            }
                            Some(_) => {
                                u.invalid_defs += 1;
                            }
                        }
                        // Still scan args of g.next(arg) for uses of other locals
                        if let ExprKind::CallDynamic { args, .. } = &value.kind {
                            for a in args {
                                scan_expr(a, val_sid, done_sid, usage);
                            }
                        }
                    } else {
                        usage.entry(*local).or_default().invalid_defs += 1;
                        scan_expr(value, val_sid, done_sid, usage);
                    }
                }
                StmtKind::Expr(e)
                | StmtKind::Throw { value: e, .. }
                | StmtKind::AssignUpvalue { value: e, .. }
                | StmtKind::AssignGlobal { value: e, .. } => {
                    scan_expr(e, val_sid, done_sid, usage);
                }
                StmtKind::Return { value } => {
                    if let Some(e) = value {
                        scan_expr(e, val_sid, done_sid, usage);
                    }
                }
                StmtKind::Break { .. } | StmtKind::Continue { .. } => {}
                StmtKind::Block { body, .. } => {
                    scan_stmts(body, next_sid, val_sid, done_sid, gen_targets, usage)
                }
                StmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    scan_expr(cond, val_sid, done_sid, usage);
                    scan_stmts(then_body, next_sid, val_sid, done_sid, gen_targets, usage);
                    if let Some(eb) = else_body {
                        scan_stmts(eb, next_sid, val_sid, done_sid, gen_targets, usage);
                    }
                }
                StmtKind::Loop {
                    cond, body, update, ..
                } => {
                    if let Some(c) = cond {
                        scan_expr(c, val_sid, done_sid, usage);
                    }
                    scan_stmts(body, next_sid, val_sid, done_sid, gen_targets, usage);
                    if let Some(u) = update {
                        scan_stmts(u, next_sid, val_sid, done_sid, gen_targets, usage);
                    }
                }
                StmtKind::Switch {
                    subject,
                    cases,
                    default_body,
                    ..
                } => {
                    scan_expr(subject, val_sid, done_sid, usage);
                    for c in cases {
                        scan_expr(&c.test, val_sid, done_sid, usage);
                        scan_stmts(&c.body, next_sid, val_sid, done_sid, gen_targets, usage);
                    }
                    if let Some(d) = default_body {
                        scan_stmts(d, next_sid, val_sid, done_sid, gen_targets, usage);
                    }
                }
                StmtKind::Try {
                    try_body,
                    catch_local,
                    catch_body,
                    finally_body,
                } => {
                    if let Some(cl) = catch_local {
                        usage.entry(*cl).or_default().invalid_defs += 1;
                    }
                    scan_stmts(try_body, next_sid, val_sid, done_sid, gen_targets, usage);
                    if let Some(cb) = catch_body {
                        scan_stmts(cb, next_sid, val_sid, done_sid, gen_targets, usage);
                    }
                    if let Some(fb) = finally_body {
                        scan_stmts(fb, next_sid, val_sid, done_sid, gen_targets, usage);
                    }
                }
                StmtKind::PropSet {
                    object, key, value, ..
                } => {
                    scan_expr(object, val_sid, done_sid, usage);
                    if let PropKey::Computed(k) = key {
                        scan_expr(k, val_sid, done_sid, usage);
                    }
                    scan_expr(value, val_sid, done_sid, usage);
                }
                StmtKind::ElemSet {
                    container,
                    index,
                    value,
                    ..
                } => {
                    scan_expr(container, val_sid, done_sid, usage);
                    scan_expr(index, val_sid, done_sid, usage);
                    scan_expr(value, val_sid, done_sid, usage);
                }
                StmtKind::SoaSet { index, value, .. } => {
                    scan_expr(index, val_sid, done_sid, usage);
                    scan_expr(value, val_sid, done_sid, usage);
                }
                StmtKind::Suspend {
                    value,
                    result_local,
                    ..
                } => {
                    usage.entry(*result_local).or_default().invalid_defs += 1;
                    scan_expr(value, val_sid, done_sid, usage);
                }
            }
        }
    }

    let mut usage: HashMap<LocalId, ResUsage> = HashMap::new();
    scan_stmts(body, next_sid, val_sid, done_sid, &gen_targets, &mut usage);

    let mut result_locals = HashMap::new();
    for decl in &func.locals {
        if decl.is_param || decl.ty != ValType::JsVal {
            continue;
        }
        if let Some(u) = usage.get(&decl.id)
            && u.valid_defs > 0
            && u.invalid_defs == 0
            && u.valid_uses > 0
            && u.invalid_uses == 0
            && let Some(glid) = u.gen_local
        {
            result_locals.insert(decl.id, glid);
        }
    }
    ScalarIterPlan {
        gen_targets,
        result_locals,
    }
}

fn compute_pure_fast_funcs(module: &AotModule) -> HashSet<crate::ir::FuncId> {
    let mut candidates: HashSet<crate::ir::FuncId> = HashSet::new();
    for f in &module.functions {
        if f.coroutine.is_coroutine() || Some(f.id) == module.entry_function {
            continue;
        }
        let FunctionLowering::Compiled { body, .. } = &f.lowering else {
            continue;
        };
        if !f.upvalues.is_empty() || !f.soa_arrays.is_empty() {
            continue;
        }
        if stmts_use_this(body) {
            continue;
        }
        // Only allow primitive / non-GC-rooted params and locals (or pure bool/primitive JsVal constants)
        let has_jsval_local = f.locals.iter().any(|l| l.ty == ValType::JsVal);
        if has_jsval_local {
            continue;
        }
        candidates.insert(f.id);
    }
    if candidates.is_empty() {
        return candidates;
    }

    loop {
        let mut removed = Vec::new();
        for &fid in &candidates {
            let FunctionLowering::Compiled { body, .. } =
                &module.functions[fid.0 as usize].lowering
            else {
                removed.push(fid);
                continue;
            };
            if !stmts_are_pure_fast(body, &candidates) {
                removed.push(fid);
            }
        }
        if removed.is_empty() {
            break;
        }
        for fid in removed {
            candidates.remove(&fid);
        }
    }
    candidates
}

fn stmts_are_pure_fast(stmts: &[crate::ir::Stmt], pure_fns: &HashSet<crate::ir::FuncId>) -> bool {
    use crate::ir::{BinOp, ConstLit, ConvertOp, Expr, ExprKind, StmtKind, UnOp};
    fn expr_ok(e: &Expr, pure_fns: &HashSet<crate::ir::FuncId>) -> bool {
        match &e.kind {
            ExprKind::Const(c) => !matches!(c, ConstLit::String(_)),
            ExprKind::Local(_) => e.ty != ValType::JsVal,
            ExprKind::Unary { op, arg, .. } => {
                !op.may_call()
                    && !matches!(op, UnOp::JsToNumber | UnOp::JsTruthy | UnOp::JsTypeof)
                    && arg.ty != ValType::JsVal
                    && expr_ok(arg, pure_fns)
            }
            ExprKind::Binary { op, lhs, rhs, .. } => {
                !op.may_call()
                    && !matches!(
                        op,
                        BinOp::JsAdd
                            | BinOp::JsEq
                            | BinOp::JsStrictEq
                            | BinOp::JsLt
                            | BinOp::JsLe
                            | BinOp::JsGt
                            | BinOp::JsGe
                            | BinOp::Rem
                    )
                    && lhs.ty != ValType::JsVal
                    && rhs.ty != ValType::JsVal
                    && expr_ok(lhs, pure_fns)
                    && expr_ok(rhs, pure_fns)
            }
            ExprKind::Convert { op, arg } => {
                matches!(
                    op,
                    ConvertOp::I32ToF64
                        | ConvertOp::U32ToF64
                        | ConvertOp::F64ToI32
                        | ConvertOp::F64ToU32
                        | ConvertOp::I32ToU32
                        | ConvertOp::U32ToI32
                        | ConvertOp::BoxI32
                        | ConvertOp::BoxU32
                        | ConvertOp::BoxF64
                        | ConvertOp::BoxBool
                ) && arg.ty != ValType::JsVal
                    && expr_ok(arg, pure_fns)
            }
            ExprKind::Select {
                cond,
                then_expr,
                else_expr,
            } => {
                cond.ty != ValType::JsVal
                    && expr_ok(cond, pure_fns)
                    && expr_ok(then_expr, pure_fns)
                    && expr_ok(else_expr, pure_fns)
            }
            ExprKind::Logical { lhs, rhs, .. } => {
                lhs.ty != ValType::JsVal && expr_ok(lhs, pure_fns) && expr_ok(rhs, pure_fns)
            }
            ExprKind::CallDirect { func, args, .. } => {
                pure_fns.contains(func)
                    && args
                        .iter()
                        .all(|a| a.ty != ValType::JsVal && expr_ok(a, pure_fns))
            }
            _ => false,
        }
    }
    stmts.iter().all(|s| match &s.kind {
        StmtKind::AssignLocal { value, .. } | StmtKind::Expr(value) => expr_ok(value, pure_fns),
        StmtKind::Return { value } => value.as_ref().is_none_or(|v| expr_ok(v, pure_fns)),
        StmtKind::Block { body, .. } => stmts_are_pure_fast(body, pure_fns),
        StmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            cond.ty != ValType::JsVal
                && expr_ok(cond, pure_fns)
                && stmts_are_pure_fast(then_body, pure_fns)
                && else_body
                    .as_deref()
                    .is_none_or(|eb| stmts_are_pure_fast(eb, pure_fns))
        }
        StmtKind::Loop {
            cond,
            update,
            body,
            hoisted_containers,
            hoisted_objects,
            dense_axpy,
            ..
        } => {
            hoisted_containers.is_empty()
                && hoisted_objects.is_empty()
                && dense_axpy.is_none()
                && cond
                    .as_ref()
                    .is_none_or(|c| c.ty != ValType::JsVal && expr_ok(c, pure_fns))
                && stmts_are_pure_fast(body, pure_fns)
                && update
                    .as_deref()
                    .is_none_or(|u| stmts_are_pure_fast(u, pure_fns))
        }
        StmtKind::Break { .. } | StmtKind::Continue { .. } => true,
        _ => false,
    })
}

pub(in crate::njvm_backend) fn default_zero_expr(ty: ValType) -> NExpr {
    match ty {
        ValType::None | ValType::I32 => c_i32(0),
        ValType::U32 => c_u32(0),
        ValType::F64 => c_f64(0.0),
        ValType::JsVal => c_u64(VAL_UNDEFINED),
        ValType::Ptr => c_null(),
    }
}
