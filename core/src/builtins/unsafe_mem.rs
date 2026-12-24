#![allow(unsafe_code)]

//! Go-style `tachyonUnsafe` builtin for raw pointer allocation, pointer arithmetic,
//! typed scalar reads/writes, and C-ABI struct casting.
//!
//! Shared identically by both interpreter and AOT execution modes.
//! All pointers are represented as exact 53-bit integer `uintptr` numbers (on 64-bit
//! Linux user-space virtual addresses fit in 48 bits, well within IEEE-754 exact integer
//! range `0 ..= 2^53 - 1`).

use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use core::ptr;

use super::{Native, define, methods, plain_object, to_string_tag};
use crate::heap::HeapError;
use crate::runtime::Intrinsic;
use crate::shape::PropertyFlags;
use crate::value::Value;
use crate::vm::native::CallSite;
use crate::vm::{Cx, Throw, error, ops};

pub(super) fn install(cx: &mut Cx<'_>) -> Result<(), HeapError> {
    let prototype = cx.realm.intrinsic(Intrinsic::ObjectPrototype);
    let obj = plain_object(cx, Some(prototype), 32)?;
    methods(
        cx,
        obj,
        &[
            Native::UnsafeAlloc,
            Native::UnsafeFree,
            Native::UnsafeAdd,
            Native::UnsafeReadI8,
            Native::UnsafeReadU8,
            Native::UnsafeReadI16,
            Native::UnsafeReadU16,
            Native::UnsafeReadI32,
            Native::UnsafeReadU32,
            Native::UnsafeReadI64,
            Native::UnsafeReadU64,
            Native::UnsafeReadF32,
            Native::UnsafeReadF64,
            Native::UnsafeReadBool,
            Native::UnsafeReadPtr,
            Native::UnsafeWriteI8,
            Native::UnsafeWriteU8,
            Native::UnsafeWriteI16,
            Native::UnsafeWriteU16,
            Native::UnsafeWriteI32,
            Native::UnsafeWriteU32,
            Native::UnsafeWriteI64,
            Native::UnsafeWriteU64,
            Native::UnsafeWriteF32,
            Native::UnsafeWriteF64,
            Native::UnsafeWriteBool,
            Native::UnsafeWritePtr,
            Native::UnsafeCopy,
            Native::UnsafeZero,
            Native::UnsafeCast,
        ],
    )?;
    to_string_tag(cx, obj, "TachyonUnsafe")?;
    let global = cx.realm.global();
    let flags = PropertyFlags::data(true, false, true);
    define(cx, global, "tachyonUnsafe", Value::object(obj), flags)
}

fn arg_num(cx: &mut Cx<'_>, site: &CallSite, idx: usize) -> Result<f64, Throw> {
    let v = site.arg(cx, idx);
    match v.as_f64() {
        Some(n) => Ok(n),
        None => ops::to_number(cx, v),
    }
}

fn arg_ptr(cx: &mut Cx<'_>, site: &CallSite, idx: usize) -> Result<usize, Throw> {
    let n = arg_num(cx, site, idx)?;
    if !n.is_finite() || n < 0.0 {
        return Err(error::range_error(cx, "unsafe: invalid pointer address"));
    }
    Ok(n as u64 as usize)
}

fn arg_offset(cx: &mut Cx<'_>, site: &CallSite, idx: usize) -> Result<isize, Throw> {
    let n = arg_num(cx, site, idx)?;
    if !n.is_finite() {
        return Err(error::range_error(cx, "unsafe: invalid offset"));
    }
    Ok(n as i64 as isize)
}

fn ptr_at(cx: &mut Cx<'_>, site: &CallSite) -> Result<*mut u8, Throw> {
    let base = arg_ptr(cx, site, 0)?;
    if base == 0 {
        return Err(error::range_error(cx, "unsafe: null pointer dereference"));
    }
    let off = if site.argc > 1 {
        arg_offset(cx, site, 1)?
    } else {
        0
    };
    let addr = base.wrapping_add_signed(off);
    Ok(addr as *mut u8)
}

pub(super) fn alloc(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let size = arg_ptr(cx, &site, 0)?;
    let align = if site.argc > 1 {
        arg_ptr(cx, &site, 1)?
    } else {
        8
    };
    if size == 0 || !align.is_power_of_two() {
        return Err(error::range_error(cx, "unsafe.alloc: invalid size or alignment"));
    }
    let layout = Layout::from_size_align(size, align)
        .map_err(|_| error::range_error(cx, "unsafe.alloc: layout overflow"))?;
    let raw = unsafe { alloc_zeroed(layout) };
    if raw.is_null() {
        return Err(error::range_error(cx, "unsafe.alloc: out of memory"));
    }
    Ok(Value::number(raw as usize as u64 as f64))
}

pub(super) fn free(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let addr = arg_ptr(cx, &site, 0)?;
    if addr == 0 {
        return Ok(Value::UNDEFINED);
    }
    let size = arg_ptr(cx, &site, 1)?;
    let align = if site.argc > 2 {
        arg_ptr(cx, &site, 2)?
    } else {
        8
    };
    if size == 0 || !align.is_power_of_two() {
        return Err(error::range_error(cx, "unsafe.free: invalid size or alignment"));
    }
    let layout = Layout::from_size_align(size, align)
        .map_err(|_| error::range_error(cx, "unsafe.free: layout overflow"))?;
    unsafe { dealloc(addr as *mut u8, layout) };
    Ok(Value::UNDEFINED)
}

pub(super) fn add(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let base = arg_ptr(cx, &site, 0)?;
    let delta = arg_offset(cx, &site, 1)?;
    Ok(Value::number(base.wrapping_add_signed(delta) as u64 as f64))
}

pub(super) fn copy(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let dst = arg_ptr(cx, &site, 0)?;
    let src = arg_ptr(cx, &site, 1)?;
    let len = arg_ptr(cx, &site, 2)?;
    if len > 0 && (dst == 0 || src == 0) {
        return Err(error::range_error(cx, "unsafe.copy: null pointer"));
    }
    if len > 0 {
        unsafe { ptr::copy(src as *const u8, dst as *mut u8, len) };
    }
    Ok(Value::UNDEFINED)
}

pub(super) fn zero(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let dst = arg_ptr(cx, &site, 0)?;
    let len = arg_ptr(cx, &site, 1)?;
    if len > 0 && dst == 0 {
        return Err(error::range_error(cx, "unsafe.zero: null pointer"));
    }
    if len > 0 {
        unsafe { ptr::write_bytes(dst as *mut u8, 0, len) };
    }
    Ok(Value::UNDEFINED)
}

pub(super) fn cast(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    // Returns a lightweight view object `{ ptr, layout }` carrying the raw address
    // and layout descriptor lowered by the frontend.
    let ptr_val = arg_ptr(cx, &site, 0)?;
    let desc = site.arg(cx, 1);
    let proto = cx.realm.intrinsic(Intrinsic::ObjectPrototype);
    let view = plain_object(cx, Some(proto), 2).map_err(|e| error::heap_error(cx, e))?;
    let flags = PropertyFlags::data(true, true, true);
    define(cx, view, "ptr", Value::number(ptr_val as u64 as f64), flags)
        .map_err(|e| error::heap_error(cx, e))?;
    define(cx, view, "layout", desc, flags).map_err(|e| error::heap_error(cx, e))?;
    Ok(Value::object(view))
}

pub(super) fn read_i8(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *const i8;
    Ok(Value::int32(i32::from(unsafe { ptr::read_unaligned(p) })))
}
pub(super) fn read_u8(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *const u8;
    Ok(Value::int32(i32::from(unsafe { ptr::read_unaligned(p) })))
}
pub(super) fn read_i16(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *const i16;
    Ok(Value::int32(i32::from(unsafe { ptr::read_unaligned(p) })))
}
pub(super) fn read_u16(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *const u16;
    Ok(Value::int32(i32::from(unsafe { ptr::read_unaligned(p) })))
}
pub(super) fn read_i32(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *const i32;
    Ok(Value::int32(unsafe { ptr::read_unaligned(p) }))
}
pub(super) fn read_u32(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *const u32;
    Ok(Value::number(f64::from(unsafe { ptr::read_unaligned(p) })))
}
pub(super) fn read_i64(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *const i64;
    Ok(Value::number(unsafe { ptr::read_unaligned(p) } as f64))
}
pub(super) fn read_u64(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *const u64;
    Ok(Value::number(unsafe { ptr::read_unaligned(p) } as f64))
}
pub(super) fn read_f32(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *const f32;
    Ok(Value::number(f64::from(unsafe { ptr::read_unaligned(p) })))
}
pub(super) fn read_f64(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *const f64;
    Ok(Value::number(unsafe { ptr::read_unaligned(p) }))
}
pub(super) fn read_bool(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *const u8;
    Ok(Value::bool(unsafe { ptr::read_unaligned(p) } != 0))
}
pub(super) fn read_ptr(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *const usize;
    Ok(Value::number(unsafe { ptr::read_unaligned(p) } as u64 as f64))
}

pub(super) fn write_i8(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *mut i8;
    let v = arg_num(cx, &site, 2)? as i32 as i8;
    unsafe { ptr::write_unaligned(p, v) };
    Ok(Value::UNDEFINED)
}
pub(super) fn write_u8(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *mut u8;
    let v = arg_num(cx, &site, 2)? as u32 as u8;
    unsafe { ptr::write_unaligned(p, v) };
    Ok(Value::UNDEFINED)
}
pub(super) fn write_i16(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *mut i16;
    let v = arg_num(cx, &site, 2)? as i32 as i16;
    unsafe { ptr::write_unaligned(p, v) };
    Ok(Value::UNDEFINED)
}
pub(super) fn write_u16(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *mut u16;
    let v = arg_num(cx, &site, 2)? as u32 as u16;
    unsafe { ptr::write_unaligned(p, v) };
    Ok(Value::UNDEFINED)
}
pub(super) fn write_i32(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *mut i32;
    let v = arg_num(cx, &site, 2)? as i32;
    unsafe { ptr::write_unaligned(p, v) };
    Ok(Value::UNDEFINED)
}
pub(super) fn write_u32(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *mut u32;
    let v = arg_num(cx, &site, 2)? as i64 as u32;
    unsafe { ptr::write_unaligned(p, v) };
    Ok(Value::UNDEFINED)
}
pub(super) fn write_i64(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *mut i64;
    let v = arg_num(cx, &site, 2)? as i64;
    unsafe { ptr::write_unaligned(p, v) };
    Ok(Value::UNDEFINED)
}
pub(super) fn write_u64(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *mut u64;
    let v = arg_num(cx, &site, 2)? as u64;
    unsafe { ptr::write_unaligned(p, v) };
    Ok(Value::UNDEFINED)
}
pub(super) fn write_f32(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *mut f32;
    let v = arg_num(cx, &site, 2)? as f32;
    unsafe { ptr::write_unaligned(p, v) };
    Ok(Value::UNDEFINED)
}
pub(super) fn write_f64(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *mut f64;
    let v = arg_num(cx, &site, 2)?;
    unsafe { ptr::write_unaligned(p, v) };
    Ok(Value::UNDEFINED)
}
pub(super) fn write_bool(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *mut u8;
    let v = u8::from(ops::to_boolean(cx.heap, site.arg(cx, 2)));
    unsafe { ptr::write_unaligned(p, v) };
    Ok(Value::UNDEFINED)
}
pub(super) fn write_ptr(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *mut usize;
    let v = arg_ptr(cx, &site, 2)?;
    unsafe { ptr::write_unaligned(p, v) };
    Ok(Value::UNDEFINED)
}
