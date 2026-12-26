#![allow(unsafe_code)]

//! Runtime representation and exotic object operations for:
//! - `ObjectKind::Struct` (`//@tachyon-struct` instances and `unsafe.cast<T>(ptr)` views)
//! - `ObjectKind::StructArray` (`unsafe.allocArray<T>(n)`, `castArray`, fixed-array fields)
//! - `ObjectKind::Ref` (`unsafe.ref(type, init?)` GC-managed single-value `&T` box)
//!
//! All backing allocations use aligned `alloc_zeroed`/`dealloc` and are freed automatically
//! when the owning `InternalData` is dropped during GC sweep. Views (`owned == false`)
//! never free memory; when created from a managed parent (nested struct, fixed-array field,
//! or `StructArray` element), `Internal::slots[0]` holds a strong GC reference to the root
//! owner so the backing memory remains live for as long as the view is reachable.

use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use alloc::boxed::Box;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cell::Cell;
use core::ptr;

use crate::heap::atom::{KeyKind, PropertyKey};
use crate::heap::object::{InternalData, InternalTag, ObjectKind, flags};
use crate::runtime::Intrinsic;
use crate::value::{ObjectId, Value};
use crate::vm::object::{Descriptor, root};
use crate::vm::{Cx, Throw, error, ops};

/// Scalar / pointer / composite C-ABI type descriptor used at runtime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CFieldType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
    Bool,
    Ptr,
    TypedPtr(String),
    FnPtr,
    TypedFnPtr(String),
    Struct(Rc<CStructLayout>),
    FixedArray(Box<CFieldType>, u32),
}

impl CFieldType {
    #[must_use]
    pub fn parse_scalar(tag: &str) -> Option<Self> {
        match tag.trim() {
            "i8" => Some(Self::I8),
            "u8" => Some(Self::U8),
            "i16" => Some(Self::I16),
            "u16" => Some(Self::U16),
            "i32" => Some(Self::I32),
            "u32" => Some(Self::U32),
            "i64" => Some(Self::I64),
            "u64" => Some(Self::U64),
            "f32" => Some(Self::F32),
            "f64" => Some(Self::F64),
            "bool" => Some(Self::Bool),
            "ptr" | "uintptr" | "Pointer" => Some(Self::Ptr),
            "fnptr" => Some(Self::FnPtr),
            _ => None,
        }
    }

    #[must_use]
    pub fn size_align(&self) -> (u32, u32) {
        match self {
            Self::I8 | Self::U8 | Self::Bool => (1, 1),
            Self::I16 | Self::U16 => (2, 2),
            Self::I32 | Self::U32 | Self::F32 => (4, 4),
            Self::I64
            | Self::U64
            | Self::F64
            | Self::Ptr
            | Self::TypedPtr(_)
            | Self::FnPtr
            | Self::TypedFnPtr(_) => (8, 8),
            Self::Struct(layout) => (layout.size, layout.align),
            Self::FixedArray(elem, len) => {
                let (es, ea) = elem.size_align();
                (es.saturating_mul(*len), ea)
            }
        }
    }

    #[must_use]
    pub fn type_name(&self) -> String {
        match self {
            Self::I8 => "i8".to_string(),
            Self::U8 => "u8".to_string(),
            Self::I16 => "i16".to_string(),
            Self::U16 => "u16".to_string(),
            Self::I32 => "i32".to_string(),
            Self::U32 => "u32".to_string(),
            Self::I64 => "i64".to_string(),
            Self::U64 => "u64".to_string(),
            Self::F32 => "f32".to_string(),
            Self::F64 => "f64".to_string(),
            Self::Bool => "bool".to_string(),
            Self::Ptr => "ptr".to_string(),
            Self::TypedPtr(t) => format!("*{t}"),
            Self::FnPtr => "fnptr".to_string(),
            Self::TypedFnPtr(sig) => sig.clone(),
            Self::Struct(l) => l.name.clone(),
            Self::FixedArray(e, n) => format!("{}[{n}]", e.type_name()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CStructField {
    pub name: String,
    pub ty: CFieldType,
    pub offset: u32,
    pub size: u32,
    pub align: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CStructLayout {
    pub name: String,
    pub size: u32,
    pub align: u32,
    pub packed: bool,
    pub fields: Vec<CStructField>,
}

impl CStructLayout {
    #[must_use]
    pub fn field(&self, name: &str) -> Option<&CStructField> {
        self.fields.iter().find(|f| f.name == name)
    }
}

/// Owned aligned raw buffer freed automatically on Drop (during GC sweep).
#[derive(Debug)]
pub struct OwnedCBuffer {
    pub ptr: *mut u8,
    pub size: usize,
    pub align: usize,
}

impl OwnedCBuffer {
    pub fn alloc_zeroed(size: usize, align: usize) -> Result<Self, &'static str> {
        let eff_align = align.max(1);
        if !eff_align.is_power_of_two() {
            return Err("invalid alignment");
        }
        if size == 0 {
            return Ok(Self {
                ptr: eff_align as *mut u8,
                size: 0,
                align: eff_align,
            });
        }
        let layout = Layout::from_size_align(size, eff_align).map_err(|_| "layout overflow")?;
        let raw = unsafe { alloc_zeroed(layout) };
        if raw.is_null() {
            return Err("out of memory");
        }
        Ok(Self {
            ptr: raw,
            size,
            align: eff_align,
        })
    }
}

impl Drop for OwnedCBuffer {
    fn drop(&mut self) {
        if self.size > 0 && !self.ptr.is_null() {
            if let Ok(layout) = Layout::from_size_align(self.size, self.align) {
                unsafe { dealloc(self.ptr, layout) };
            }
        }
    }
}

/// Backing data for `ObjectKind::Struct`.
#[derive(Debug)]
pub struct StructData {
    pub layout: Rc<CStructLayout>,
    pub ptr: *mut u8,
    pub owned: Option<OwnedCBuffer>,
    pub frozen: Cell<bool>,
}

/// Backing data for `ObjectKind::StructArray`.
#[derive(Debug)]
pub struct StructArrayData {
    pub elem: CFieldType,
    pub elem_size: usize,
    pub length: usize,
    pub ptr: *mut u8,
    pub owned: Option<OwnedCBuffer>,
    pub frozen: Cell<bool>,
}

/// Backing data for `ObjectKind::Ref`.
#[derive(Debug)]
pub struct RefData {
    pub ty: CFieldType,
    pub buf: OwnedCBuffer,
}

/// Runtime backing for `unsafe.layout<T>()` descriptor objects.
#[derive(Debug)]
pub struct LayoutHolder {
    pub layout: Rc<CStructLayout>,
}

// ---- Reading & Writing raw C-ABI values ----

pub(crate) fn read_c_value(
    cx: &mut Cx<'_>,
    ty: &CFieldType,
    addr: *mut u8,
    owner: Option<ObjectId>,
) -> Result<Value, Throw> {
    if addr.is_null() {
        return Err(error::range_error(cx, "unsafe: null pointer dereference"));
    }
    match ty {
        CFieldType::I8 => Ok(Value::int32(i32::from(unsafe {
            ptr::read_unaligned(addr as *const i8)
        }))),
        CFieldType::U8 => Ok(Value::int32(i32::from(unsafe {
            ptr::read_unaligned(addr as *const u8)
        }))),
        CFieldType::I16 => Ok(Value::int32(i32::from(unsafe {
            ptr::read_unaligned(addr as *const i16)
        }))),
        CFieldType::U16 => Ok(Value::int32(i32::from(unsafe {
            ptr::read_unaligned(addr as *const u16)
        }))),
        CFieldType::I32 => Ok(Value::int32(unsafe {
            ptr::read_unaligned(addr as *const i32)
        })),
        CFieldType::U32 => Ok(Value::number(f64::from(unsafe {
            ptr::read_unaligned(addr as *const u32)
        }))),
        CFieldType::I64 => Ok(Value::number(
            unsafe { ptr::read_unaligned(addr as *const i64) } as f64,
        )),
        CFieldType::U64 => Ok(Value::number(
            unsafe { ptr::read_unaligned(addr as *const u64) } as f64,
        )),
        CFieldType::F32 => Ok(Value::number(f64::from(unsafe {
            ptr::read_unaligned(addr as *const f32)
        }))),
        CFieldType::F64 => Ok(Value::number(unsafe {
            ptr::read_unaligned(addr as *const f64)
        })),
        CFieldType::Bool => Ok(Value::bool(unsafe { ptr::read_unaligned(addr) } != 0)),
        CFieldType::Ptr | CFieldType::TypedPtr(_) | CFieldType::FnPtr => Ok(Value::number(
            unsafe { ptr::read_unaligned(addr as *const usize) } as u64 as f64,
        )),
        CFieldType::TypedFnPtr(sig_dsl) => {
            let fn_addr = unsafe { ptr::read_unaligned(addr as *const usize) };
            crate::builtins::unsafe_mem::make_bound_fn(cx, fn_addr, sig_dsl)
        }
        CFieldType::Struct(sub_layout) => {
            let proto = cx.realm.intrinsic(Intrinsic::ObjectPrototype);
            let obj = alloc_struct_view(cx, Rc::clone(sub_layout), addr, Some(proto), owner)?;
            Ok(Value::object(obj))
        }
        CFieldType::FixedArray(elem, len) => {
            let obj = alloc_struct_array_view(cx, (**elem).clone(), *len as usize, addr, owner)?;
            Ok(Value::object(obj))
        }
    }
}

pub(crate) fn write_c_value(
    cx: &mut Cx<'_>,
    ty: &CFieldType,
    addr: *mut u8,
    val: Value,
) -> Result<(), Throw> {
    if addr.is_null() {
        return Err(error::range_error(cx, "unsafe: null pointer dereference"));
    }
    match ty {
        CFieldType::I8 => {
            let n = to_num(cx, val)?;
            unsafe { ptr::write_unaligned(addr as *mut i8, n as i32 as i8) };
        }
        CFieldType::U8 => {
            let n = to_num(cx, val)?;
            unsafe { ptr::write_unaligned(addr as *mut u8, n as u32 as u8) };
        }
        CFieldType::I16 => {
            let n = to_num(cx, val)?;
            unsafe { ptr::write_unaligned(addr as *mut i16, n as i32 as i16) };
        }
        CFieldType::U16 => {
            let n = to_num(cx, val)?;
            unsafe { ptr::write_unaligned(addr as *mut u16, n as u32 as u16) };
        }
        CFieldType::I32 => {
            let n = to_num(cx, val)?;
            unsafe { ptr::write_unaligned(addr as *mut i32, n as i32) };
        }
        CFieldType::U32 => {
            let n = to_num(cx, val)?;
            unsafe { ptr::write_unaligned(addr as *mut u32, n as i64 as u32) };
        }
        CFieldType::I64 => {
            let n = to_num(cx, val)?;
            unsafe { ptr::write_unaligned(addr as *mut i64, n as i64) };
        }
        CFieldType::U64 => {
            let n = to_num(cx, val)?;
            unsafe { ptr::write_unaligned(addr as *mut u64, n as u64) };
        }
        CFieldType::F32 => {
            let n = to_num(cx, val)?;
            unsafe { ptr::write_unaligned(addr as *mut f32, n as f32) };
        }
        CFieldType::F64 => {
            let n = to_num(cx, val)?;
            unsafe { ptr::write_unaligned(addr as *mut f64, n) };
        }
        CFieldType::Bool => {
            let b = u8::from(ops::to_boolean(cx.heap, val));
            unsafe { ptr::write_unaligned(addr, b) };
        }
        CFieldType::Ptr | CFieldType::TypedPtr(_) => {
            let p = coerce_pointer_value(cx, val, None)?;
            unsafe { ptr::write_unaligned(addr as *mut usize, p) };
        }
        CFieldType::FnPtr | CFieldType::TypedFnPtr(_) => {
            let p = coerce_fn_pointer_value(cx, val)?;
            unsafe { ptr::write_unaligned(addr as *mut usize, p) };
        }
        CFieldType::Struct(sub_layout) => {
            if let Some(src_obj) = val.as_object() {
                if cx.heap.object_kind(src_obj) == ObjectKind::Struct {
                    let (src_ptr, src_size, same_layout) = {
                        let InternalData::Struct(sd) = &cx.heap.internal(src_obj).data else {
                            return Err(error::type_error(cx, "invalid struct"));
                        };
                        (
                            sd.ptr,
                            sd.layout.size as usize,
                            sd.layout.size == sub_layout.size
                                && sd.layout.name == sub_layout.name,
                        )
                    };
                    if !same_layout {
                        return Err(error::type_error(
                            cx,
                            "struct assignment layout mismatch",
                        ));
                    }
                    if src_size > 0 {
                        unsafe { ptr::copy(src_ptr, addr, src_size) };
                    }
                    return Ok(());
                }
                // Plain object assignment into nested struct field.
                let mark = cx.heap.roots().mark();
                root(cx, val);
                let res = (|| {
                    let keys = crate::vm::object::enumerable_own_keys(cx, src_obj)?;
                    for k in keys {
                        let Some(name_str) = key_to_string(cx, k) else {
                            return Err(error::type_error(
                                cx,
                                "cannot assign non-string key to struct",
                            ));
                        };
                        let Some(field) = sub_layout.field(&name_str) else {
                            return Err(error::type_error(
                                cx,
                                "cannot assign unknown property to struct",
                            ));
                        };
                        let fv = crate::vm::object::get(cx, src_obj, k, val)?;
                        let faddr = unsafe { addr.add(field.offset as usize) };
                        write_c_value(cx, &field.ty, faddr, fv)?;
                    }
                    Ok(())
                })();
                cx.heap.roots().truncate(mark);
                return res;
            }
            return Err(error::type_error(
                cx,
                "cannot assign primitive value to nested struct field",
            ));
        }
        CFieldType::FixedArray(elem, len) => {
            let Some(src_obj) = val.as_object() else {
                return Err(error::type_error(
                    cx,
                    "cannot assign non-object to fixed array field",
                ));
            };
            let (esize, _) = elem.size_align();
            let mark = cx.heap.roots().mark();
            root(cx, val);
            let res = (|| {
                for i in 0..*len {
                    let key = PropertyKey::index(i).unwrap();
                    let ev = crate::vm::object::get(cx, src_obj, key, val)?;
                    let eaddr = unsafe { addr.add((i * esize) as usize) };
                    write_c_value(cx, elem, eaddr, ev)?;
                }
                Ok(())
            })();
            cx.heap.roots().truncate(mark);
            return res;
        }
    }
    Ok(())
}

fn to_num(cx: &mut Cx<'_>, val: Value) -> Result<f64, Throw> {
    match val.as_f64() {
        Some(n) => Ok(n),
        None => ops::to_number(cx, val),
    }
}

/// Coerces JS values accepted at `ptr` / `*T` / `&T` / `Ptr<T>` positions.
pub(crate) fn coerce_pointer_value(
    cx: &mut Cx<'_>,
    val: Value,
    expected_struct_name: Option<&str>,
) -> Result<usize, Throw> {
    if val.is_null() || val.is_undefined() {
        return Ok(0);
    }
    if let Some(n) = val.as_f64() {
        if !n.is_finite() || n < 0.0 {
            return Err(error::range_error(cx, "unsafe: invalid pointer address"));
        }
        return Ok(n as u64 as usize);
    }
    if let Some(obj) = val.as_object() {
        match cx.heap.object_kind(obj) {
            ObjectKind::Struct => {
                let InternalData::Struct(sd) = &cx.heap.internal(obj).data else {
                    return Err(error::type_error(cx, "invalid struct"));
                };
                if let Some(expected) = expected_struct_name
                    && sd.layout.name != expected
                {
                    return Err(error::type_error(
                        cx,
                        "unsafe: struct pointer layout mismatch",
                    ));
                }
                return Ok(sd.ptr as usize);
            }
            ObjectKind::StructArray => {
                let InternalData::StructArray(sa) = &cx.heap.internal(obj).data else {
                    return Err(error::type_error(cx, "invalid struct array"));
                };
                return Ok(sa.ptr as usize);
            }
            ObjectKind::Ref => {
                let InternalData::Ref(rd) = &cx.heap.internal(obj).data else {
                    return Err(error::type_error(cx, "invalid ref"));
                };
                return Ok(rd.buf.ptr as usize);
            }
            ObjectKind::TypedArray => {
                let (view, buf_obj) = crate::vm::typed::view(cx.heap, obj);
                let byte_offset = view.byte_offset;
                let InternalData::Buffer(buf) = &cx.heap.internal(buf_obj).data else {
                    return Err(error::type_error(cx, "detached TypedArray buffer"));
                };
                if buf.detached {
                    return Err(error::type_error(cx, "detached TypedArray buffer"));
                }
                let base = buf.store.region().base_ptr();
                return Ok(unsafe { base.add(byte_offset) } as usize);
            }
            ObjectKind::Builtin if cx.heap.internal_tag(obj) == InternalTag::ArrayBuffer => {
                let InternalData::Buffer(buf) = &cx.heap.internal(obj).data else {
                    return Err(error::type_error(cx, "detached ArrayBuffer"));
                };
                if buf.detached {
                    return Err(error::type_error(cx, "detached ArrayBuffer"));
                }
                return Ok(buf.store.region().base_ptr() as usize);
            }
            _ => {}
        }
    }
    Err(error::type_error(
        cx,
        "unsafe: expected pointer, null, Struct, StructArray, Ref, TypedArray, or ArrayBuffer",
    ))
}

pub(crate) fn coerce_fn_pointer_value(cx: &mut Cx<'_>, val: Value) -> Result<usize, Throw> {
    if val.is_null() || val.is_undefined() {
        return Ok(0);
    }
    if let Some(n) = val.as_f64() {
        if !n.is_finite() || n < 0.0 {
            return Err(error::range_error(cx, "unsafe: invalid function pointer"));
        }
        return Ok(n as u64 as usize);
    }
    if let Some(obj) = val.as_object() {
        if let Some(addr) = crate::builtins::unsafe_mem::extract_bound_fn_ptr(cx, obj) {
            return Ok(addr);
        }
    }
    Err(error::type_error(
        cx,
        "unsafe: expected function pointer address, null, or bound unsafe function",
    ))
}

// ---- Allocation helpers ----

pub(crate) fn alloc_struct_owned(
    cx: &mut Cx<'_>,
    layout: Rc<CStructLayout>,
    prototype: Option<ObjectId>,
) -> Result<ObjectId, Throw> {
    let buf = OwnedCBuffer::alloc_zeroed(layout.size as usize, layout.align as usize)
        .map_err(|msg| error::range_error(cx, msg))?;
    let ptr = buf.ptr;
    let data = StructData {
        layout,
        ptr,
        owned: Some(buf),
        frozen: Cell::new(false),
    };
    let obj = cx
        .heap
        .alloc_internal(
            ObjectKind::Struct,
            InternalTag::None,
            prototype,
            0,
            &[],
            InternalData::Struct(Box::new(data)),
            0,
        )
        .map_err(|e| error::heap_error(cx, e))?;
    cx.heap.clear_object_flag(obj, flags::EXTENSIBLE);
    Ok(obj)
}

pub(crate) fn alloc_struct_view(
    cx: &mut Cx<'_>,
    layout: Rc<CStructLayout>,
    ptr: *mut u8,
    prototype: Option<ObjectId>,
    owner: Option<ObjectId>,
) -> Result<ObjectId, Throw> {
    if ptr.is_null() {
        return Err(error::range_error(cx, "unsafe.cast: null pointer"));
    }
    let slots = owner.map_or_else(Vec::new, |o| alloc::vec![Value::object(o)]);
    let data = StructData {
        layout,
        ptr,
        owned: None,
        frozen: Cell::new(false),
    };
    let obj = cx
        .heap
        .alloc_internal(
            ObjectKind::Struct,
            InternalTag::None,
            prototype,
            0,
            &slots,
            InternalData::Struct(Box::new(data)),
            0,
        )
        .map_err(|e| error::heap_error(cx, e))?;
    cx.heap.clear_object_flag(obj, flags::EXTENSIBLE);
    Ok(obj)
}

pub(crate) fn alloc_struct_array_owned(
    cx: &mut Cx<'_>,
    elem: CFieldType,
    length: usize,
) -> Result<ObjectId, Throw> {
    let (esize, ealign) = elem.size_align();
    let total = (esize as usize)
        .checked_mul(length)
        .ok_or_else(|| error::range_error(cx, "unsafe.allocArray: byte length overflow"))?;
    let buf = OwnedCBuffer::alloc_zeroed(total, ealign as usize)
        .map_err(|msg| error::range_error(cx, msg))?;
    let ptr = buf.ptr;
    let proto = cx.realm.intrinsic(Intrinsic::StructArrayPrototype);
    let data = StructArrayData {
        elem,
        elem_size: esize as usize,
        length,
        ptr,
        owned: Some(buf),
        frozen: Cell::new(false),
    };
    let obj = cx
        .heap
        .alloc_internal(
            ObjectKind::StructArray,
            InternalTag::None,
            Some(proto),
            0,
            &[],
            InternalData::StructArray(Box::new(data)),
            0,
        )
        .map_err(|e| error::heap_error(cx, e))?;
    cx.heap.clear_object_flag(obj, flags::EXTENSIBLE);
    Ok(obj)
}

pub(crate) fn alloc_struct_array_view(
    cx: &mut Cx<'_>,
    elem: CFieldType,
    length: usize,
    ptr: *mut u8,
    owner: Option<ObjectId>,
) -> Result<ObjectId, Throw> {
    if ptr.is_null() && length > 0 {
        return Err(error::range_error(cx, "unsafe.castArray: null pointer"));
    }
    let (esize, _) = elem.size_align();
    let proto = cx.realm.intrinsic(Intrinsic::StructArrayPrototype);
    let slots = owner.map_or_else(Vec::new, |o| alloc::vec![Value::object(o)]);
    let data = StructArrayData {
        elem,
        elem_size: esize as usize,
        length,
        ptr,
        owned: None,
        frozen: Cell::new(false),
    };
    let obj = cx
        .heap
        .alloc_internal(
            ObjectKind::StructArray,
            InternalTag::None,
            Some(proto),
            0,
            &slots,
            InternalData::StructArray(Box::new(data)),
            0,
        )
        .map_err(|e| error::heap_error(cx, e))?;
    cx.heap.clear_object_flag(obj, flags::EXTENSIBLE);
    Ok(obj)
}

pub(crate) fn alloc_ref(
    cx: &mut Cx<'_>,
    ty: CFieldType,
    init: Option<Value>,
) -> Result<ObjectId, Throw> {
    let (size, align) = ty.size_align();
    let buf = OwnedCBuffer::alloc_zeroed(size as usize, align as usize)
        .map_err(|msg| error::range_error(cx, msg))?;
    let raw_ptr = buf.ptr;
    let proto = cx.realm.intrinsic(Intrinsic::ObjectPrototype);
    let data = RefData {
        ty: ty.clone(),
        buf,
    };
    let obj = cx
        .heap
        .alloc_internal(
            ObjectKind::Ref,
            InternalTag::None,
            Some(proto),
            0,
            &[],
            InternalData::Ref(Box::new(data)),
            0,
        )
        .map_err(|e| error::heap_error(cx, e))?;
    cx.heap.clear_object_flag(obj, flags::EXTENSIBLE);
    if let Some(v) = init
        && !v.is_undefined()
    {
        let mark = cx.heap.roots().mark();
        root(cx, Value::object(obj));
        let res = write_c_value(cx, &ty, raw_ptr, v);
        cx.heap.roots().truncate(mark);
        res?;
    }
    Ok(obj)
}

fn root_owner_of(cx: &Cx<'_>, obj: ObjectId) -> ObjectId {
    let internal = cx.heap.internal(obj);
    if let Some(first) = internal.slots.first()
        && let Some(parent) = first.as_object()
    {
        parent
    } else {
        obj
    }
}

fn key_to_string(cx: &Cx<'_>, key: PropertyKey) -> Option<String> {
    match key.kind() {
        KeyKind::String(id) => Some(cx.heap.string(id).repr().to_rust_string()),
        KeyKind::Index(idx) => Some(idx.to_string()),
        KeyKind::Symbol(_) => None,
    }
}

// ---- Exotic [[GetOwnProperty]], [[Get]], [[Set]], [[DefineOwnProperty]], [[Delete]], [[OwnPropertyKeys]] ----

pub(crate) fn struct_get_own(
    cx: &mut Cx<'_>,
    object: ObjectId,
    key: PropertyKey,
) -> Result<Option<Descriptor>, Throw> {
    let Some(name) = key_to_string(cx, key) else {
        return Ok(None);
    };
    let (field_opt, ptr, frozen, owner) = {
        let InternalData::Struct(sd) = &cx.heap.internal(object).data else {
            return Ok(None);
        };
        (
            sd.layout.field(&name).cloned(),
            sd.ptr,
            sd.frozen.get(),
            root_owner_of(cx, object),
        )
    };
    let Some(field) = field_opt else {
        return Ok(None);
    };
    let faddr = unsafe { ptr.add(field.offset as usize) };
    let val = read_c_value(cx, &field.ty, faddr, Some(owner))?;
    Ok(Some(Descriptor::data(val, !frozen, true, false)))
}

pub(crate) fn struct_has_own(cx: &Cx<'_>, object: ObjectId, key: PropertyKey) -> bool {
    let Some(name) = key_to_string(cx, key) else {
        return false;
    };
    let InternalData::Struct(sd) = &cx.heap.internal(object).data else {
        return false;
    };
    sd.layout.field(&name).is_some()
}

pub(crate) fn struct_set(
    cx: &mut Cx<'_>,
    object: ObjectId,
    key: PropertyKey,
    value: Value,
) -> Result<bool, Throw> {
    let Some(name) = key_to_string(cx, key) else {
        return Ok(false);
    };
    let (field_opt, ptr, frozen) = {
        let InternalData::Struct(sd) = &cx.heap.internal(object).data else {
            return Ok(false);
        };
        (sd.layout.field(&name).cloned(), sd.ptr, sd.frozen.get())
    };
    let Some(field) = field_opt else {
        return Ok(false);
    };
    if frozen {
        return Ok(false);
    }
    let faddr = unsafe { ptr.add(field.offset as usize) };
    write_c_value(cx, &field.ty, faddr, value)?;
    Ok(true)
}

pub(crate) fn struct_define(
    cx: &mut Cx<'_>,
    object: ObjectId,
    key: PropertyKey,
    desc: &Descriptor,
) -> Result<bool, Throw> {
    let Some(name) = key_to_string(cx, key) else {
        return Ok(false);
    };
    let (field_opt, ptr, frozen) = {
        let InternalData::Struct(sd) = &cx.heap.internal(object).data else {
            return Ok(false);
        };
        (sd.layout.field(&name).cloned(), sd.ptr, sd.frozen.get())
    };
    let Some(field) = field_opt else {
        return Ok(false);
    };
    if desc.is_accessor() || desc.configurable == Some(true) || desc.enumerable == Some(false) {
        return Ok(false);
    }
    if frozen {
        if desc.writable == Some(true) {
            return Ok(false);
        }
        if let Some(v) = desc.value {
            let faddr = unsafe { ptr.add(field.offset as usize) };
            let cur = read_c_value(cx, &field.ty, faddr, Some(root_owner_of(cx, object)))?;
            return Ok(crate::vm::object::same_value(cx, v, cur));
        }
        return Ok(true);
    }
    if let Some(v) = desc.value {
        let faddr = unsafe { ptr.add(field.offset as usize) };
        write_c_value(cx, &field.ty, faddr, v)?;
    }
    if desc.writable == Some(false) {
        if let InternalData::Struct(sd) = &cx.heap.internal(object).data {
            sd.frozen.set(true);
        }
    }
    Ok(true)
}

pub(crate) fn struct_own_keys(
    cx: &mut Cx<'_>,
    object: ObjectId,
) -> Result<Vec<PropertyKey>, Throw> {
    let names: Vec<String> = {
        let InternalData::Struct(sd) = &cx.heap.internal(object).data else {
            return Ok(Vec::new());
        };
        sd.layout.fields.iter().map(|f| f.name.clone()).collect()
    };
    let mut keys = Vec::with_capacity(names.len());
    for n in names {
        let sid = cx
            .heap
            .intern(&n)
            .map_err(|e| error::heap_error(cx, e))?;
        keys.push(PropertyKey::atom(sid));
    }
    Ok(keys)
}

pub(crate) fn struct_freeze(cx: &Cx<'_>, object: ObjectId) {
    if let InternalData::Struct(sd) = &cx.heap.internal(object).data {
        sd.frozen.set(true);
    }
}

// ---- StructArray exotic operations ----

pub(crate) fn array_get_own(
    cx: &mut Cx<'_>,
    object: ObjectId,
    key: PropertyKey,
) -> Result<Option<Descriptor>, Throw> {
    match key.kind() {
        KeyKind::Index(idx) => {
            let (elem, esize, len, ptr, frozen, owner) = {
                let InternalData::StructArray(sa) = &cx.heap.internal(object).data else {
                    return Ok(None);
                };
                (
                    sa.elem.clone(),
                    sa.elem_size,
                    sa.length,
                    sa.ptr,
                    sa.frozen.get(),
                    root_owner_of(cx, object),
                )
            };
            if (idx as usize) >= len {
                return Ok(None);
            }
            let eaddr = unsafe { ptr.add((idx as usize) * esize) };
            let val = read_c_value(cx, &elem, eaddr, Some(owner))?;
            Ok(Some(Descriptor::data(val, !frozen, true, false)))
        }
        KeyKind::String(sid) => {
            let name = cx.heap.string(sid).repr().to_rust_string();
            let InternalData::StructArray(sa) = &cx.heap.internal(object).data else {
                return Ok(None);
            };
            match name.as_str() {
                "length" => Ok(Some(Descriptor::data(
                    Value::number(sa.length as f64),
                    false,
                    false,
                    false,
                ))),
                "byteLength" => Ok(Some(Descriptor::data(
                    Value::number((sa.length * sa.elem_size) as f64),
                    false,
                    false,
                    false,
                ))),
                "ptr" => Ok(Some(Descriptor::data(
                    Value::number(sa.ptr as usize as u64 as f64),
                    false,
                    false,
                    false,
                ))),
                _ => Ok(None),
            }
        }
        KeyKind::Symbol(_) => Ok(None),
    }
}

pub(crate) fn array_has_own(cx: &Cx<'_>, object: ObjectId, key: PropertyKey) -> bool {
    let InternalData::StructArray(sa) = &cx.heap.internal(object).data else {
        return false;
    };
    match key.kind() {
        KeyKind::Index(idx) => (idx as usize) < sa.length,
        KeyKind::String(sid) => {
            let name = cx.heap.string(sid).repr().to_rust_string();
            matches!(name.as_str(), "length" | "byteLength" | "ptr")
        }
        KeyKind::Symbol(_) => false,
    }
}

pub(crate) fn array_set(
    cx: &mut Cx<'_>,
    object: ObjectId,
    key: PropertyKey,
    value: Value,
) -> Result<bool, Throw> {
    match key.kind() {
        KeyKind::Index(idx) => {
            let (elem, esize, len, ptr, frozen) = {
                let InternalData::StructArray(sa) = &cx.heap.internal(object).data else {
                    return Ok(false);
                };
                (sa.elem.clone(), sa.elem_size, sa.length, sa.ptr, sa.frozen.get())
            };
            if frozen {
                return Ok(false);
            }
            if (idx as usize) >= len {
                return Err(error::range_error(
                    cx,
                    "StructArray: index out of bounds",
                ));
            }
            let eaddr = unsafe { ptr.add((idx as usize) * esize) };
            write_c_value(cx, &elem, eaddr, value)?;
            Ok(true)
        }
        KeyKind::String(sid) => {
            // Check negative integer string index like "-1" -> RangeError
            let s = cx.heap.string(sid).repr().to_rust_string();
            if let Ok(n) = s.parse::<i64>()
                && n < 0
            {
                return Err(error::range_error(
                    cx,
                    "StructArray: index out of bounds",
                ));
            }
            Ok(false)
        }
        KeyKind::Symbol(_) => Ok(false),
    }
}

pub(crate) fn array_own_keys(
    cx: &mut Cx<'_>,
    object: ObjectId,
) -> Result<Vec<PropertyKey>, Throw> {
    let len = {
        let InternalData::StructArray(sa) = &cx.heap.internal(object).data else {
            return Ok(Vec::new());
        };
        sa.length
    };
    let mut keys = Vec::with_capacity(len);
    for i in 0..len {
        if let Some(k) = PropertyKey::index(i as u32) {
            keys.push(k);
        }
    }
    Ok(keys)
}

// ---- Ref exotic operations ----

pub(crate) fn ref_get_own(
    cx: &mut Cx<'_>,
    object: ObjectId,
    key: PropertyKey,
) -> Result<Option<Descriptor>, Throw> {
    let KeyKind::String(sid) = key.kind() else {
        return Ok(None);
    };
    let name = cx.heap.string(sid).repr().to_rust_string();
    let (ty, ptr) = {
        let InternalData::Ref(rd) = &cx.heap.internal(object).data else {
            return Ok(None);
        };
        (rd.ty.clone(), rd.buf.ptr)
    };
    match name.as_str() {
        "value" => {
            let v = read_c_value(cx, &ty, ptr, Some(object))?;
            Ok(Some(Descriptor::data(v, true, true, false)))
        }
        "ptr" => Ok(Some(Descriptor::data(
            Value::number(ptr as usize as u64 as f64),
            false,
            true,
            false,
        ))),
        "type" => {
            let tname = ty.type_name();
            let s = cx
                .heap
                .intern(&tname)
                .map_err(|e| error::heap_error(cx, e))?;
            Ok(Some(Descriptor::data(Value::string(s), false, true, false)))
        }
        _ => Ok(None),
    }
}

pub(crate) fn ref_set(
    cx: &mut Cx<'_>,
    object: ObjectId,
    key: PropertyKey,
    value: Value,
) -> Result<bool, Throw> {
    let KeyKind::String(sid) = key.kind() else {
        return Ok(false);
    };
    let name = cx.heap.string(sid).repr().to_rust_string();
    if name != "value" {
        return Ok(false);
    }
    let (ty, ptr) = {
        let InternalData::Ref(rd) = &cx.heap.internal(object).data else {
            return Ok(false);
        };
        (rd.ty.clone(), rd.buf.ptr)
    };
    write_c_value(cx, &ty, ptr, value)?;
    Ok(true)
}

pub(crate) fn ref_own_keys(cx: &mut Cx<'_>) -> Result<Vec<PropertyKey>, Throw> {
    let mut keys = Vec::with_capacity(3);
    for n in ["value", "ptr", "type"] {
        let sid = cx.heap.intern(n).map_err(|e| error::heap_error(cx, e))?;
        keys.push(PropertyKey::atom(sid));
    }
    Ok(keys)
}
