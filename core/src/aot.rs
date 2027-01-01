//! Internal AOT execution boundary: `AotStatus`, `AotCx`, `AotEntry` and the
//! interpreter <-> AOT dispatch bridge.
//!
//! This module is the one AOT-boundary module in `tachyon-core` that allows
//! `unsafe_code` (like `heap::region`), strictly for invoking C-ABI AOT
//! function pointers with raw `Value` bit patterns.

#![allow(unsafe_code)]

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::fmt;
use core::ptr;

use crate::embed::NativeCx;
use crate::heap::gc::{Handle, RootMark};
use crate::heap::object::ObjectHeader;
use crate::value::Value;
use crate::vm::{Cx, Throw, error};

/// Result code returned by an AOT function entry or an internal ABI helper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum AotStatus {
    /// Completed normally; when applicable, the result was written to `out_val`.
    Ok = 0,
    /// A JavaScript exception was thrown and recorded on `AotCx`.
    Threw = 1,
    /// The AOT entry declined this call; the interpreter must fall back to
    /// executing the function bytecode from the start.
    Fallback = 2,
}

/// Relational comparison operator for `NativeCx::relation` / `tachyon_cmp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum CmpOp {
    Lt = 0,
    Lte = 1,
    Gt = 2,
    Gte = 3,
}

/// C-visible shadow root frame linked on the C call stack.
///
/// Generated C functions push one frame at function entry and pop it at
/// function exit with direct pointer stores (zero FFI at safepoints).
#[repr(C)]
pub struct AotRootFrame {
    pub prev: *mut AotRootFrame,
    pub slots: *mut u64,
    pub count: u32,
    pub _pad: u32,
}

/// Heap-owned stable head slot for the AOT shadow root frame linked list.
///
/// Boxed behind `UnsafeCell` so C code can update `*head` inline across
/// nested AOT <-> Rust <-> AOT calls without moving the address or aliasing
/// `&mut Heap`.
pub struct ShadowRootHead {
    head: Box<UnsafeCell<*mut AotRootFrame>>,
}

impl Default for ShadowRootHead {
    fn default() -> Self {
        ShadowRootHead {
            head: Box::new(UnsafeCell::new(ptr::null_mut())),
        }
    }
}

impl ShadowRootHead {
    #[inline]
    pub(crate) fn head_ptr(&self) -> *mut *mut AotRootFrame {
        self.head.get()
    }

    /// Pushes all heap-allocated `Value`s from active AOT shadow frames onto `stack`.
    pub(crate) fn push_roots_to(&self, stack: &mut Vec<Value>) {
        unsafe {
            let mut frame = *self.head.get();
            while !frame.is_null() {
                let f = &*frame;
                if !f.slots.is_null() && f.count > 0 {
                    let slice = core::slice::from_raw_parts(f.slots, f.count as usize);
                    for &bits in slice {
                        let v = Value::from_bits(bits);
                        if v.is_heap() {
                            stack.push(v);
                        }
                    }
                }
                frame = f.prev;
            }
        }
    }

    /// Visits every `Value` stored in active AOT shadow frames (used by GC verifier).
    pub(crate) fn for_each_root(&self, mut f: impl FnMut(Value)) {
        unsafe {
            let mut frame = *self.head.get();
            while !frame.is_null() {
                let fr = &*frame;
                if !fr.slots.is_null() && fr.count > 0 {
                    let slice = core::slice::from_raw_parts(fr.slots, fr.count as usize);
                    for &bits in slice {
                        f(Value::from_bits(bits));
                    }
                }
                frame = fr.prev;
            }
        }
    }
}

/// C-visible live view of the heap's object header arena and value slot array.
///
/// Enables zero-FFI inline shape guards and direct property slot loads/stores
/// in AOT-generated C code. `shape_epoch` increments whenever shapes are swept
/// so cached ShapeIds never alias recycled shape slots.
/// Compact C-visible fast view for a string record (indexed by StringId).
/// `bytes_ptr` is non-null only when the string is flat OneByte (ASCII/Latin-1).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AotStringEntry {
    pub bytes_ptr: *const u8,
    pub len: u32,
    pub is_inline: u8,
    pub inline_bytes: [u8; 15],
    pub _pad: [u8; 4],
}

#[repr(C)]
pub struct AotHeapView {
    pub objects_ptr: *mut ObjectHeader,
    pub objects_len: u32,
    pub shape_epoch: u32,
    pub values_ptr: *mut u64,
    pub values_len: u32,
    pub default_array_shape: u32,
    pub array_proto_id: u32,
    pub array_push_slot: u32,
    pub array_push_fn: u64,
    closures: *const ClosureSlot,
    pub strings_ptr: *const AotStringEntry,
    pub strings_len: u32,
    pub str_proto_id: u32,
    pub str_char_code_at_slot: u32,
    pub _str_pad: u32,
    pub str_char_code_at_fn: u64,
    pub proto_epoch: u32,
    pub _proto_pad: u32,
    pub bump_obj_base: u32,
    pub bump_obj_cur: u32,
    pub bump_obj_end: u32,
    pub bump_val_base: u32,
    pub bump_val_cur: u32,
    pub bump_val_end: u32,
    pub objects_live_ptr: *mut u64,
}

// Weak, direct-mapped cache. A sweep clears it before any object ID can be reused.
#[repr(C)]
#[derive(Clone, Copy)]
struct ClosureSlot {
    id: u32,
    env: u32,
    entry: Option<AotEntryFn>,
    env_slots_start: u32,
    env_slots_cap: u32,
    _pad: u64,
}

const EMPTY_SLOT: ClosureSlot = ClosureSlot {
    id: u32::MAX,
    env: u32::MAX,
    entry: None,
    env_slots_start: 0,
    env_slots_cap: 0,
    _pad: 0,
};

/// Heap-owned stable storage for `AotHeapView`.
pub struct AotHeapViewCell {
    view: Box<UnsafeCell<AotHeapView>>,
    cache: Option<Box<[ClosureSlot; 2048]>>,
    strings: Vec<AotStringEntry>,
}

impl Default for AotHeapViewCell {
    fn default() -> Self {
        AotHeapViewCell {
            cache: None,
            strings: Vec::new(),
            view: Box::new(UnsafeCell::new(AotHeapView {
                objects_ptr: ptr::null_mut(),
                objects_len: 0,
                shape_epoch: 1,
                values_ptr: ptr::null_mut(),
                values_len: 0,
                default_array_shape: u32::MAX,
                array_proto_id: u32::MAX,
                array_push_slot: 0,
                array_push_fn: 0,
                closures: ptr::null(),
                strings_ptr: ptr::null(),
                strings_len: 0,
                str_proto_id: u32::MAX,
                str_char_code_at_slot: 0,
                _str_pad: 0,
                str_char_code_at_fn: 0,
                proto_epoch: 1,
                _proto_pad: 0,
                bump_obj_base: 0,
                bump_obj_cur: 0,
                bump_obj_end: 0,
                bump_val_base: 0,
                bump_val_cur: 0,
                bump_val_end: 0,
                objects_live_ptr: ptr::null_mut(),
            })),
        }
    }
}

impl AotHeapViewCell {
    pub(crate) fn cache_closure(
        &mut self,
        id: u32,
        env: u32,
        entry: AotEntryFn,
        env_slots_start: u32,
        env_slots_cap: u32,
    ) {
        let cache = self
            .cache
            .get_or_insert_with(|| Box::new([EMPTY_SLOT; 2048]));
        cache[id as usize & 2047] = ClosureSlot {
            id,
            env,
            entry: Some(entry),
            env_slots_start,
            env_slots_cap,
            _pad: 0,
        };
        unsafe { (*self.view.get()).closures = cache.as_ptr() };
    }

    pub(crate) fn clear_closures(&mut self) {
        if let Some(cache) = &mut self.cache {
            cache.fill(EMPTY_SLOT);
            unsafe { (*self.view.get()).closures = cache.as_ptr() };
        }
    }

    #[inline]
    pub(crate) fn ptr(&self) -> *const AotHeapView {
        self.view.get().cast_const()
    }

    #[inline]
    pub(crate) fn shape_epoch(&self) -> u32 {
        unsafe { (*self.view.get()).shape_epoch }
    }

    #[inline]
    pub(crate) fn update(
        &self,
        objects_ptr: *mut ObjectHeader,
        objects_len: u32,
        objects_live_ptr: *mut u64,
        values_ptr: *mut u64,
        values_len: u32,
    ) {
        unsafe {
            let v = &mut *self.view.get();
            v.objects_ptr = objects_ptr;
            v.objects_len = objects_len;
            v.objects_live_ptr = objects_live_ptr;
            v.values_ptr = values_ptr;
            v.values_len = values_len;
        }
    }

    #[inline]
    pub(crate) fn bump_slab(&self) -> (u32, u32, u32, u32, u32, u32) {
        unsafe {
            let v = &*self.view.get();
            (
                v.bump_obj_base,
                v.bump_obj_cur,
                v.bump_obj_end,
                v.bump_val_base,
                v.bump_val_cur,
                v.bump_val_end,
            )
        }
    }

    #[inline]
    pub(crate) fn has_bump_slab(&self) -> bool {
        unsafe {
            let v = &*self.view.get();
            v.bump_obj_base < v.bump_obj_end || v.bump_val_base < v.bump_val_end
        }
    }

    #[inline]
    pub(crate) fn set_bump_slab(
        &self,
        obj_base: u32,
        obj_cur: u32,
        obj_end: u32,
        val_base: u32,
        val_cur: u32,
        val_end: u32,
    ) {
        unsafe {
            let v = &mut *self.view.get();
            v.bump_obj_base = obj_base;
            v.bump_obj_cur = obj_cur;
            v.bump_obj_end = obj_end;
            v.bump_val_base = val_base;
            v.bump_val_cur = val_cur;
            v.bump_val_end = val_end;
        }
    }

    #[inline]
    pub(crate) fn clear_bump_slab(&self) {
        self.set_bump_slab(0, 0, 0, 0, 0, 0);
    }

    #[inline]
    pub(crate) fn set_string_entry(
        &mut self,
        id: u32,
        len: u32,
        bytes_ptr: *const u8,
        inline: Option<[u8; 15]>,
    ) {
        let idx = id as usize;
        if idx >= self.strings.len() {
            self.strings.resize(
                idx + 1,
                AotStringEntry {
                    bytes_ptr: ptr::null(),
                    len: 0,
                    is_inline: 0,
                    inline_bytes: [0; 15],
                    _pad: [0; 4],
                },
            );
            unsafe {
                let v = &mut *self.view.get();
                v.strings_ptr = self.strings.as_ptr();
                v.strings_len = self.strings.len() as u32;
            }
        }
        self.strings[idx] = AotStringEntry {
            bytes_ptr,
            len,
            is_inline: u8::from(inline.is_some()),
            inline_bytes: inline.unwrap_or([0; 15]),
            _pad: [0; 4],
        };
    }

    #[inline]
    pub(crate) fn set_str_char_code_at_cache(&self, str_proto_id: u32, slot: u32, fn_bits: u64) {
        unsafe {
            let v = &mut *self.view.get();
            v.str_proto_id = str_proto_id;
            v.str_char_code_at_slot = slot;
            v.str_char_code_at_fn = fn_bits;
        }
    }

    #[inline]
    pub(crate) fn set_array_push_cache(
        &self,
        default_array_shape: u32,
        array_proto_id: u32,
        array_push_slot: u32,
        array_push_fn: u64,
    ) {
        unsafe {
            let v = &mut *self.view.get();
            v.default_array_shape = default_array_shape;
            v.array_proto_id = array_proto_id;
            v.array_push_slot = array_push_slot;
            v.array_push_fn = array_push_fn;
        }
    }

    #[inline]
    pub(crate) fn invalidate_array_push_cache(&self) {
        unsafe {
            (*self.view.get()).default_array_shape = u32::MAX;
        }
    }

    #[inline]
    pub(crate) fn bump_proto_epoch(&self) {
        unsafe {
            let v = &mut *self.view.get();
            v.proto_epoch = v.proto_epoch.wrapping_add(1);
            if v.proto_epoch == 0 {
                v.proto_epoch = 1;
            }
        }
    }

    #[inline]
    pub(crate) fn proto_epoch(&self) -> u32 {
        unsafe { (*self.view.get()).proto_epoch }
    }

    #[inline]
    pub(crate) fn bump_shape_epoch(&self) {
        unsafe {
            let v = &mut *self.view.get();
            v.shape_epoch = v.shape_epoch.wrapping_add(1);
            if v.shape_epoch == 0 {
                v.shape_epoch = 1;
            }
            v.proto_epoch = v.proto_epoch.wrapping_add(1);
            if v.proto_epoch == 0 {
                v.proto_epoch = 1;
            }
            v.default_array_shape = u32::MAX;
            v.str_proto_id = u32::MAX;
        }
    }
}

/// Internal execution context passed as an opaque pointer (`*mut AotCx`) to
/// AOT-compiled C functions and `tachyon_abi_v1` helpers.
///
/// Field 0 (`shadow_head`) and Field 1 (`heap_view`) are `#[repr(C)]` stable so
/// generated C code can link shadow frames and read/write cached object slots
/// inline with zero FFI calls.
#[repr(C)]
pub struct AotCx<'a> {
    shadow_head: *mut *mut AotRootFrame,
    heap_view: *const AotHeapView,
    env_obj: u32,
    callee_obj: u32,
    saved_shadow: *mut AotRootFrame,
    cx: NativeCx<'a>,
    exception: Option<Handle>,
}

impl<'a> AotCx<'a> {
    #[inline]
    pub fn new(mut cx: NativeCx<'a>) -> Self {
        cx.heap_mut().sync_aot_view();
        let shadow_head = cx.heap().shadow_roots_head_ptr();
        let heap_view = cx.heap().aot_view_ptr();
        let saved_shadow = unsafe { *shadow_head };
        cx.heap_mut().enter_aot_gc();
        AotCx {
            shadow_head,
            heap_view,
            env_obj: u32::MAX,
            callee_obj: u32::MAX,
            saved_shadow,
            cx,
            exception: None,
        }
    }

    #[inline]
    pub fn with_env(mut cx: NativeCx<'a>, env: Option<crate::value::ObjectId>) -> Self {
        cx.heap_mut().sync_aot_view();
        let shadow_head = cx.heap().shadow_roots_head_ptr();
        let heap_view = cx.heap().aot_view_ptr();
        let saved_shadow = unsafe { *shadow_head };
        cx.heap_mut().enter_aot_gc();
        AotCx {
            shadow_head,
            heap_view,
            env_obj: env.map_or(u32::MAX, |id| id.index()),
            callee_obj: u32::MAX,
            saved_shadow,
            cx,
            exception: None,
        }
    }

    #[inline]
    pub fn env(&self) -> Option<crate::value::ObjectId> {
        if self.env_obj == u32::MAX {
            None
        } else {
            Some(crate::value::ObjectId::from_index(self.env_obj))
        }
    }

    #[inline]
    pub fn set_env(
        &mut self,
        env: Option<crate::value::ObjectId>,
    ) -> Option<crate::value::ObjectId> {
        let prev = self.env();
        self.env_obj = env.map_or(u32::MAX, |id| id.index());
        prev
    }

    #[inline]
    pub fn callee(&self) -> Option<crate::value::ObjectId> {
        if self.callee_obj == u32::MAX {
            None
        } else {
            Some(crate::value::ObjectId::from_index(self.callee_obj))
        }
    }

    #[inline]
    pub fn set_callee(
        &mut self,
        callee: Option<crate::value::ObjectId>,
    ) -> Option<crate::value::ObjectId> {
        let prev = self.callee();
        self.callee_obj = callee.map_or(u32::MAX, |id| id.index());
        prev
    }

    #[inline]
    pub fn native(&self) -> &NativeCx<'a> {
        &self.cx
    }

    #[inline]
    pub fn native_mut(&mut self) -> &mut NativeCx<'a> {
        &mut self.cx
    }

    #[inline]
    pub fn root_mark(&self) -> RootMark {
        self.cx.heap().roots_ref().mark()
    }

    #[inline]
    pub fn root_push(&mut self, value: Value) {
        self.cx.heap_mut().roots().push(value);
    }

    #[inline]
    pub fn root_truncate(&mut self, mark: RootMark) {
        self.cx.heap_mut().roots().truncate(mark);
    }

    /// Records `value` as the pending exception (rooted in `Handles`).
    pub fn set_exception(&mut self, value: Value) {
        let value = if value.is_empty() {
            Value::UNDEFINED
        } else {
            value
        };
        if let Some(handle) = self.exception {
            self.cx.heap_mut().handles().set(handle, value);
        } else {
            let handle = self.cx.heap_mut().handles().create(value);
            self.exception = Some(handle);
        }
    }

    #[inline]
    pub fn heap_view_ptr(&self) -> *const AotHeapView {
        self.heap_view
    }

    #[inline]
    pub fn heap_view_epoch(&self) -> u32 {
        unsafe { (*self.heap_view).shape_epoch }
    }

    #[inline]
    pub fn has_exception(&self) -> bool {
        self.exception.is_some()
    }

    /// Removes and returns the pending exception, if any.
    pub fn take_exception(&mut self) -> Option<Value> {
        let handle = self.exception.take()?;
        let value = self.cx.heap().handles_ref().get(handle);
        self.cx.heap_mut().handles().release(handle);
        Some(value)
    }
}

/// Compile-time ABI layout assertions for 64-bit native AOT backend (`NjvmBackend`).
#[cfg(target_pointer_width = "64")]
const _: () = {
    use core::mem::{offset_of, size_of};

    assert!(size_of::<AotRootFrame>() == 24);
    assert!(offset_of!(AotRootFrame, prev) == 0);
    assert!(offset_of!(AotRootFrame, slots) == 8);
    assert!(offset_of!(AotRootFrame, count) == 16);

    assert!(offset_of!(AotCx<'static>, shadow_head) == 0);
    assert!(offset_of!(AotCx<'static>, heap_view) == 8);
    assert!(offset_of!(AotCx<'static>, env_obj) == 16);
    assert!(offset_of!(AotCx<'static>, callee_obj) == 20);

    assert!(size_of::<ObjectHeader>() == 20);
    assert!(offset_of!(ObjectHeader, shape) == 0);
    assert!(offset_of!(ObjectHeader, slots_start) == 4);
    assert!(offset_of!(ObjectHeader, elements_start) == 8);
    assert!(offset_of!(ObjectHeader, payload) == 12);
    assert!(offset_of!(ObjectHeader, slots_log) == 16);
    assert!(offset_of!(ObjectHeader, elements_log) == 17);
    assert!(offset_of!(ObjectHeader, kind) == 18);
    assert!(offset_of!(ObjectHeader, flags) == 19);

    assert!(size_of::<ClosureSlot>() == 32);
    assert!(offset_of!(ClosureSlot, id) == 0);
    assert!(offset_of!(ClosureSlot, env) == 4);
    assert!(offset_of!(ClosureSlot, entry) == 8);
    assert!(offset_of!(ClosureSlot, env_slots_start) == 16);
    assert!(offset_of!(ClosureSlot, env_slots_cap) == 20);

    assert!(size_of::<AotStringEntry>() == 32);
    assert!(offset_of!(AotStringEntry, bytes_ptr) == 0);
    assert!(offset_of!(AotStringEntry, len) == 8);
    assert!(offset_of!(AotStringEntry, is_inline) == 12);
    assert!(offset_of!(AotStringEntry, inline_bytes) == 13);

    assert!(offset_of!(AotHeapView, objects_ptr) == 0);
    assert!(offset_of!(AotHeapView, objects_len) == 8);
    assert!(offset_of!(AotHeapView, shape_epoch) == 12);
    assert!(offset_of!(AotHeapView, values_ptr) == 16);
    assert!(offset_of!(AotHeapView, values_len) == 24);
    assert!(offset_of!(AotHeapView, default_array_shape) == 28);
    assert!(offset_of!(AotHeapView, array_proto_id) == 32);
    assert!(offset_of!(AotHeapView, array_push_slot) == 36);
    assert!(offset_of!(AotHeapView, array_push_fn) == 40);
    assert!(offset_of!(AotHeapView, closures) == 48);
    assert!(offset_of!(AotHeapView, strings_ptr) == 56);
    assert!(offset_of!(AotHeapView, strings_len) == 64);
    assert!(offset_of!(AotHeapView, str_proto_id) == 68);
    assert!(offset_of!(AotHeapView, str_char_code_at_slot) == 72);
    assert!(offset_of!(AotHeapView, str_char_code_at_fn) == 80);
    assert!(offset_of!(AotHeapView, proto_epoch) == 88);
    assert!(offset_of!(AotHeapView, bump_obj_base) == 96);
    assert!(offset_of!(AotHeapView, bump_obj_cur) == 100);
    assert!(offset_of!(AotHeapView, bump_obj_end) == 104);
    assert!(offset_of!(AotHeapView, bump_val_base) == 108);
    assert!(offset_of!(AotHeapView, bump_val_cur) == 112);
    assert!(offset_of!(AotHeapView, bump_val_end) == 116);
    assert!(offset_of!(AotHeapView, objects_live_ptr) == 120);
};

impl Drop for AotCx<'_> {
    fn drop(&mut self) {
        self.cx.heap_mut().absorb_aot_bump_slab();
        self.cx.heap_mut().leave_aot_gc();
        // Restore shadow root head in case an AOT entry returned early.
        unsafe {
            *self.shadow_head = self.saved_shadow;
        }
        if let Some(handle) = self.exception.take() {
            self.cx.heap_mut().handles().release(handle);
        }
    }
}

/// Raw C-ABI signature of an AOT-compiled function entry.
/// Result kind written to `out_kind` by an AOT suspendable resume function.
pub const AOT_SUSPEND_COMPLETED: u32 = 0;
pub const AOT_SUSPEND_YIELD: u32 = 1;
pub const AOT_SUSPEND_AWAIT: u32 = 2;
pub const AOT_SUSPEND_THREW: u32 = 3;

/// Resumption mode passed to an AOT suspendable resume function.
pub const AOT_RESUME_START: u32 = 0;
pub const AOT_RESUME_NEXT: u32 = 1;
pub const AOT_RESUME_RETURN: u32 = 2;
pub const AOT_RESUME_THROW: u32 = 3;

/// C-ABI entry point for a compiled AOT coroutine (generator / async / async-generator)
/// state machine resume function.
pub type AotSuspendResumeFn = unsafe extern "C" fn(
    cx: *mut core::ffi::c_void,
    slots_ptr: *mut u64,
    input_val: u64,
    resume_mode: u32,
    out_kind: *mut u32,
    out_val: *mut u64,
) -> i32;

pub type AotEntryFn = unsafe extern "C" fn(
    cx: *mut AotCx<'_>,
    this_val: u64,
    args_ptr: *const u64,
    argc: usize,
    out_val: *mut u64,
) -> AotStatus;

/// An optional native AOT entry point attached to a `CodeUnit`.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct AotEntry(pub AotEntryFn);

impl AotEntry {
    #[inline]
    pub const fn new(func: AotEntryFn) -> Self {
        AotEntry(func)
    }

    #[inline]
    pub fn as_ptr(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Debug for AotEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AotEntry({:#x})", self.0 as usize)
    }
}

impl PartialEq for AotEntry {
    fn eq(&self, other: &Self) -> bool {
        self.0 as usize == other.0 as usize
    }
}

impl Eq for AotEntry {}

/// Outcome of dispatching a call to an `AotEntry`.
pub(crate) enum AotOutcome {
    Ok(Value),
    Threw(Throw),
    Fallback,
}

/// Invokes `entry` with `this` and `argc` arguments from `vm.registers[args_start..]`.
pub(crate) fn invoke_entry_from_registers(
    cx: &mut Cx<'_>,
    entry: AotEntry,
    callee: Option<crate::value::ObjectId>,
    this: Value,
    args_start: usize,
    argc: usize,
) -> AotOutcome {
    if !cx.heap.vm.enter_native() {
        return AotOutcome::Threw(error::stack_overflow(cx));
    }
    let root_mark = cx.heap.roots().mark();

    // Copy argument bit patterns into a stable buffer so `args_ptr` cannot
    // dangle if `cx.heap.vm.registers` reallocates during a re-entrant call.
    let mut stack_buf = [0u64; 8];
    let heap_buf: Vec<u64>;
    let args_ptr: *const u64 = if argc == 0 {
        core::ptr::null()
    } else {
        let args = &cx.heap.vm.registers[args_start..args_start + argc];
        if argc <= stack_buf.len() {
            for (dst, &val) in stack_buf.iter_mut().zip(args.iter()) {
                *dst = val.bits();
            }
            stack_buf.as_ptr()
        } else {
            heap_buf = args.iter().map(|v| v.bits()).collect();
            heap_buf.as_ptr()
        }
    };

    let mut out_bits = Value::UNDEFINED.bits();
    let (status, pending_exception) = {
        let mut aot_cx = AotCx::new(NativeCx::from_cx(cx));
        aot_cx.set_callee(callee);
        let status = unsafe {
            (entry.0)(
                (&mut aot_cx as *mut AotCx<'_>).cast(),
                this.bits(),
                args_ptr,
                argc,
                &mut out_bits,
            )
        };
        let exc = aot_cx.take_exception();
        (status, exc)
    };

    cx.heap.roots().truncate(root_mark);
    cx.heap.vm.leave_native();

    match status {
        AotStatus::Ok => AotOutcome::Ok(Value::from_bits(out_bits)),
        AotStatus::Threw => AotOutcome::Threw(Throw(pending_exception.unwrap_or(Value::UNDEFINED))),
        AotStatus::Fallback => AotOutcome::Fallback,
    }
}

/// Invokes an `InternalData::AotClosure` from the VM host-call path.
pub(crate) fn call_aot_closure_from_vm(
    cx: &mut Cx<'_>,
    entry_fn: AotEntryFn,
    env: Option<crate::value::ObjectId>,
    site: crate::vm::native::CallSite,
) -> Result<Value, Throw> {
    let this_bits = site.this(cx).bits();
    let args = site.args(cx);
    let argc = args.len();
    let mut stack_buf = [0u64; 8];
    let heap_buf: Vec<u64>;
    let args_ptr: *const u64 = if argc == 0 {
        core::ptr::null()
    } else if argc <= stack_buf.len() {
        for (dst, &val) in stack_buf.iter_mut().zip(args.iter()) {
            *dst = val.bits();
        }
        stack_buf.as_ptr()
    } else {
        heap_buf = args.iter().map(|v| v.bits()).collect();
        heap_buf.as_ptr()
    };
    let mut out_bits = Value::UNDEFINED.bits();
    let (status, exc) = {
        let mut aot_cx = AotCx::with_env(NativeCx::from_cx(cx), env);
        aot_cx.set_callee(site.function.as_object());
        let st = unsafe {
            entry_fn(
                (&mut aot_cx as *mut AotCx<'_>).cast(),
                this_bits,
                args_ptr,
                argc,
                &mut out_bits,
            )
        };
        (st, aot_cx.take_exception())
    };
    match status {
        AotStatus::Ok => Ok(Value::from_bits(out_bits)),
        AotStatus::Threw => Err(Throw(exc.unwrap_or(Value::UNDEFINED))),
        AotStatus::Fallback => Err(Throw(Value::UNDEFINED)),
    }
}

/// Invokes an `AotSuspendResumeFn` from `vm::suspend::resume`.
/// Returns `(out_kind, Result<Value, Throw>)`.
pub(crate) fn call_aot_suspend_resume(
    cx: &mut Cx<'_>,
    resume_fn: AotSuspendResumeFn,
    record: crate::value::ObjectId,
    input: Value,
    resume_mode: u32,
) -> (u32, Result<Value, Throw>) {
    let mut out_kind: u32 = AOT_SUSPEND_COMPLETED;
    let mut out_bits: u64 = Value::UNDEFINED.bits();
    // Root the coroutine activation record for the duration of the native resume call
    // so its internal slots buffer stays live and unmoved across any GC.
    let root_mark = cx.heap.roots().mark();
    cx.heap.roots().push(Value::object(record));
    let slots_ptr = unsafe {
        cx.heap
            .internal_mut(record)
            .slots
            .as_mut_ptr()
            .add(crate::heap::object::FRAME_SLOTS) as *mut u64
    };
    let (status, exc) = {
        let mut aot_cx = AotCx::new(NativeCx::from_cx(cx));
        let st = unsafe {
            resume_fn(
                (&mut aot_cx as *mut AotCx<'_>).cast(),
                slots_ptr,
                input.bits(),
                resume_mode,
                &mut out_kind,
                &mut out_bits,
            )
        };
        (st, aot_cx.take_exception())
    };
    cx.heap.roots().truncate(root_mark);
    if status == AotStatus::Threw as i32 || out_kind == AOT_SUSPEND_THREW {
        let err = exc.unwrap_or_else(|| Value::from_bits(out_bits));
        (AOT_SUSPEND_THREW, Err(Throw(err)))
    } else {
        (out_kind, Ok(Value::from_bits(out_bits)))
    }
}
