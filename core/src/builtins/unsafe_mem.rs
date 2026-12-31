#![allow(unsafe_code)]

//! `"tachyon:unsafe"` (and global `tachyonUnsafe` alias) builtin for:
//! - Raw pointer allocation, pointer arithmetic, typed scalar reads/writes;
//! - `//@tachyon-struct` runtime descriptors, `new` struct construction, `cast<T>`,
//!   `allocArray<T>`, `castArray<T>`, `ref`, `addrOf`, `keepAlive`, `ptrOf`, `registerStruct`;
//! - Dynamic C-ABI function signatures (`sig`, `call`, `bind`, `fnPtrOf`).
//!
//! Shared identically by both interpreter and AOT execution modes.

use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::ptr;

use super::{
    Native, define, methods, native_closure, native_data, plain_object, symbol_method,
    to_string_tag,
};
use crate::heap::HeapError;
use crate::heap::atom::PropertyKey;
use crate::heap::object::{InternalData, InternalTag, ObjectKind};
use crate::runtime::Intrinsic;
use crate::shape::PropertyFlags;
use crate::value::{ObjectId, Value};
use crate::vm::native::CallSite;
use crate::vm::object::{get as vm_get, root, to_integer_or_infinity};
use crate::vm::unsafe_struct::{
    CFieldType, CStructField, CStructLayout, alloc_ref, alloc_struct_array_owned,
    alloc_struct_array_view, alloc_struct_owned, alloc_struct_view, coerce_pointer_value,
};
use crate::vm::{Cx, Throw, error, ops};

pub(super) fn install(cx: &mut Cx<'_>) -> Result<(), HeapError> {
    let obj_proto = cx.realm.intrinsic(Intrinsic::ObjectPrototype);

    // Install %StructArrayPrototype% with .at(i) and [Symbol.iterator]()
    let sa_proto = plain_object(cx, Some(obj_proto), 4)?;
    cx.set_intrinsic(Intrinsic::StructArrayPrototype, sa_proto);
    methods(cx, sa_proto, &[Native::StructArrayAt])?;
    let iter_sym = cx.realm.symbols.iterator;
    symbol_method(
        cx,
        sa_proto,
        iter_sym,
        Native::ArrayValues,
        PropertyFlags::data(true, false, true),
    )?;
    to_string_tag(cx, sa_proto, "StructArray")?;

    let obj = plain_object(cx, Some(obj_proto), 48)?;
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
            Native::UnsafeCastArray,
            Native::UnsafeAllocArray,
            Native::UnsafeNewStruct,
            Native::UnsafeLayout,
            Native::UnsafeRegisterStruct,
            Native::UnsafeRef,
            Native::UnsafeAddrOf,
            Native::UnsafeKeepAlive,
            Native::UnsafePtrOf,
            Native::UnsafeSig,
            Native::UnsafeCall,
            Native::UnsafeBind,
            Native::UnsafeFnPtrOf,
            Native::UnsafeResolveSymbol,
        ],
    )?;
    let ro = PropertyFlags::data(false, true, false);
    define(cx, obj, "NULL", Value::int32(0), ro)?;
    to_string_tag(cx, obj, "TachyonUnsafe")?;
    let global = cx.realm.global();
    let flags = PropertyFlags::data(true, false, true);
    define(cx, global, "tachyonUnsafe", Value::object(obj), flags)
}

/// Returns all named + default exports for the built-in `"tachyon:unsafe"` ES module.
pub(crate) fn module_exports(cx: &mut Cx<'_>) -> Result<Vec<(String, Value)>, Throw> {
    let global = cx.realm.global();
    let uval = get_prop_str(cx, global, "tachyonUnsafe")?;
    let Some(uobj) = uval.as_object() else {
        return Err(error::type_error(cx, "tachyon:unsafe not initialized"));
    };
    let mut exports = Vec::new();
    exports.push((String::from("default"), uval));
    let keys = crate::vm::object::own_property_keys(cx, uobj)?;
    for k in keys {
        if let crate::heap::atom::KeyKind::String(sid) = k.kind() {
            let name = cx.heap.string(sid).repr().to_rust_string();
            let val = vm_get(cx, uobj, k, uval)?;
            exports.push((name, val));
        }
    }
    Ok(exports)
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

fn val_to_utf8(cx: &mut Cx<'_>, val: Value) -> Result<String, Throw> {
    let s = ops::to_string(cx, val)?;
    let sid = s.as_string().expect("to_string returns string");
    Ok(cx.heap.string(sid).repr().to_rust_string())
}

fn get_prop_str(cx: &mut Cx<'_>, obj: ObjectId, name: &str) -> Result<Value, Throw> {
    let sid = cx.heap.intern(name).map_err(|e| error::heap_error(cx, e))?;
    vm_get(cx, obj, PropertyKey::atom(sid), Value::object(obj))
}

/// Parses a frontend-emitted JS layout descriptor object (or unwraps an existing
/// `InternalTag::UnsafeLayout` object) into an `Rc<CStructLayout>`.
pub(crate) fn decode_layout(cx: &mut Cx<'_>, val: Value) -> Result<Rc<CStructLayout>, Throw> {
    let Some(obj) = val.as_object() else {
        return Err(error::type_error(
            cx,
            "unsafe: expected struct layout descriptor",
        ));
    };
    if cx.heap.object_kind(obj) == ObjectKind::Builtin
        && cx.heap.internal_tag(obj) == InternalTag::UnsafeLayout
        && let InternalData::UnsafeLayout(l) = &cx.heap.internal(obj).data
    {
        return Ok(Rc::clone(l));
    }
    // Also accept a class constructor with `.__layout`
    let maybe_ctor_layout = get_prop_str(cx, obj, "__layout")?;
    if let Some(lo) = maybe_ctor_layout.as_object()
        && cx.heap.object_kind(lo) == ObjectKind::Builtin
        && cx.heap.internal_tag(lo) == InternalTag::UnsafeLayout
        && let InternalData::UnsafeLayout(l) = &cx.heap.internal(lo).data
    {
        return Ok(Rc::clone(l));
    }

    let mark = cx.heap.roots().mark();
    root(cx, val);
    let res = (|| -> Result<Rc<CStructLayout>, Throw> {
        let name_v = get_prop_str(cx, obj, "name")?;
        let name = val_to_utf8(cx, name_v)?;
        let size_v = get_prop_str(cx, obj, "size")?;
        let size = ops::to_number(cx, size_v)? as u32;
        let align_v = get_prop_str(cx, obj, "align")?;
        let align = (ops::to_number(cx, align_v)? as u32).max(1);
        let packed_v = get_prop_str(cx, obj, "packed")?;
        let packed = ops::to_boolean(cx.heap, packed_v);
        let fields_v = get_prop_str(cx, obj, "fields")?;
        let mut fields = Vec::new();
        if let Some(farr) = fields_v.as_object() {
            let flen_v = get_prop_str(cx, farr, "length")?;
            let flen = ops::to_number(cx, flen_v)? as u32;
            for i in 0..flen {
                let fv = vm_get(cx, farr, PropertyKey::index(i).unwrap(), fields_v)?;
                let Some(fobj) = fv.as_object() else {
                    continue;
                };
                let fname_v = get_prop_str(cx, fobj, "name")?;
                let fname = val_to_utf8(cx, fname_v)?;
                let foff_v = get_prop_str(cx, fobj, "offset")?;
                let foff = ops::to_number(cx, foff_v)? as u32;
                let fsize_v = get_prop_str(cx, fobj, "size")?;
                let fsize = ops::to_number(cx, fsize_v)? as u32;
                let falign_v = get_prop_str(cx, fobj, "align")?;
                let falign = (ops::to_number(cx, falign_v)? as u32).max(1);
                let spec_v = get_prop_str(cx, fobj, "spec")?;
                let fty = decode_field_spec(cx, spec_v)?;
                fields.push(CStructField {
                    name: fname,
                    ty: fty,
                    offset: foff,
                    size: fsize,
                    align: falign,
                });
            }
        }
        Ok(Rc::new(CStructLayout {
            name,
            size,
            align,
            packed,
            fields,
        }))
    })();
    cx.heap.roots().truncate(mark);
    res
}

fn decode_field_spec(cx: &mut Cx<'_>, val: Value) -> Result<CFieldType, Throw> {
    let Some(obj) = val.as_object() else {
        return Err(error::type_error(cx, "unsafe: invalid field type spec"));
    };
    let kind_v = get_prop_str(cx, obj, "kind")?;
    let kind = val_to_utf8(cx, kind_v)?;
    match kind.as_str() {
        "scalar" => {
            let tag_v = get_prop_str(cx, obj, "tag")?;
            let tag = val_to_utf8(cx, tag_v)?;
            CFieldType::parse_scalar(&tag)
                .ok_or_else(|| error::range_error(cx, "unsafe: unknown scalar tag"))
        }
        "ptr" => {
            let target_v = get_prop_str(cx, obj, "target")?;
            let target = val_to_utf8(cx, target_v)?;
            Ok(CFieldType::TypedPtr(target))
        }
        "fnptr" => {
            let sig_v = get_prop_str(cx, obj, "sig")?;
            let sig = val_to_utf8(cx, sig_v)?;
            Ok(CFieldType::TypedFnPtr(sig))
        }
        "struct" => {
            let sub_v = get_prop_str(cx, obj, "layout")?;
            let sub = decode_layout(cx, sub_v)?;
            Ok(CFieldType::Struct(sub))
        }
        "array" => {
            let len_v = get_prop_str(cx, obj, "len")?;
            let len = ops::to_number(cx, len_v)? as u32;
            let elem_v = get_prop_str(cx, obj, "elem")?;
            let elem = decode_field_spec(cx, elem_v)?;
            Ok(CFieldType::FixedArray(Box::new(elem), len))
        }
        _ => Err(error::range_error(cx, "unsafe: unknown field spec kind")),
    }
}

fn make_layout_object(cx: &mut Cx<'_>, layout: Rc<CStructLayout>) -> Result<Value, Throw> {
    let proto = cx.realm.intrinsic(Intrinsic::ObjectPrototype);
    let obj = cx
        .heap
        .alloc_internal(
            ObjectKind::Builtin,
            InternalTag::UnsafeLayout,
            Some(proto),
            5,
            &[],
            InternalData::UnsafeLayout(Rc::clone(&layout)),
            0,
        )
        .map_err(|e| error::heap_error(cx, e))?;
    let mark = cx.heap.roots().mark();
    root(cx, Value::object(obj));
    let res = (|| -> Result<Value, Throw> {
        let ro = PropertyFlags::data(false, true, false);
        let name_s = cx
            .heap
            .intern(&layout.name)
            .map_err(|e| error::heap_error(cx, e))?;
        define(cx, obj, "name", Value::string(name_s), ro).map_err(|e| error::heap_error(cx, e))?;
        define(cx, obj, "size", Value::number(f64::from(layout.size)), ro)
            .map_err(|e| error::heap_error(cx, e))?;
        define(cx, obj, "align", Value::number(f64::from(layout.align)), ro)
            .map_err(|e| error::heap_error(cx, e))?;
        define(cx, obj, "packed", Value::bool(layout.packed), ro)
            .map_err(|e| error::heap_error(cx, e))?;
        // Build readonly fields array
        let arr_proto = cx.realm.intrinsic(Intrinsic::ArrayPrototype);
        let arr = cx
            .heap
            .alloc_array(Some(arr_proto), layout.fields.len() as u32)
            .map_err(|e| error::heap_error(cx, e))?;
        root(cx, Value::object(arr));
        for (i, f) in layout.fields.iter().enumerate() {
            let fobj = plain_object(cx, Some(proto), 5).map_err(|e| error::heap_error(cx, e))?;
            root(cx, Value::object(fobj));
            let fn_s = cx
                .heap
                .intern(&f.name)
                .map_err(|e| error::heap_error(cx, e))?;
            let ft_s = cx
                .heap
                .intern(&f.ty.type_name())
                .map_err(|e| error::heap_error(cx, e))?;
            define(cx, fobj, "name", Value::string(fn_s), ro)
                .map_err(|e| error::heap_error(cx, e))?;
            define(cx, fobj, "type", Value::string(ft_s), ro)
                .map_err(|e| error::heap_error(cx, e))?;
            define(cx, fobj, "offset", Value::number(f64::from(f.offset)), ro)
                .map_err(|e| error::heap_error(cx, e))?;
            define(cx, fobj, "size", Value::number(f64::from(f.size)), ro)
                .map_err(|e| error::heap_error(cx, e))?;
            define(cx, fobj, "align", Value::number(f64::from(f.align)), ro)
                .map_err(|e| error::heap_error(cx, e))?;
            cx.heap
                .set_element(arr, i as u32, Value::object(fobj))
                .map_err(|e| error::heap_error(cx, e))?;
        }
        define(cx, obj, "fields", Value::object(arr), ro).map_err(|e| error::heap_error(cx, e))?;
        Ok(Value::object(obj))
    })();
    cx.heap.roots().truncate(mark);
    res
}

// ---- StructArray.prototype.at ----

pub(super) fn struct_array_at(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let this = site.this(cx);
    let Some(obj) = this.as_object() else {
        return Err(error::type_error(
            cx,
            "StructArray.prototype.at requires a StructArray",
        ));
    };
    if cx.heap.object_kind(obj) != ObjectKind::StructArray {
        return Err(error::type_error(
            cx,
            "StructArray.prototype.at requires a StructArray",
        ));
    }
    let len = {
        let InternalData::StructArray(sa) = &cx.heap.internal(obj).data else {
            return Ok(Value::UNDEFINED);
        };
        sa.length as i64
    };
    let rel = to_integer_or_infinity(cx, site.arg(cx, 0))? as i64;
    let k = if rel >= 0 { rel } else { len + rel };
    if k < 0 || k >= len {
        return Ok(Value::UNDEFINED);
    }
    vm_get(cx, obj, PropertyKey::index(k as u32).unwrap(), this)
}

// ---- Struct / StructArray / Ref / Layout / AddrOf builtins ----

pub(super) fn layout(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let l = decode_layout(cx, site.arg(cx, 0))?;
    make_layout_object(cx, l)
}

pub(super) fn register_struct(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let l = decode_layout(cx, site.arg(cx, 0))?;
    cx.realm
        .struct_registry
        .borrow_mut()
        .insert(l.name.clone(), l);
    Ok(Value::UNDEFINED)
}

pub(super) fn new_struct(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let l = decode_layout(cx, site.arg(cx, 0))?;
    let proto = site
        .arg(cx, 1)
        .as_object()
        .or_else(|| Some(cx.realm.intrinsic(Intrinsic::ObjectPrototype)));
    let obj = alloc_struct_owned(cx, l, proto)?;
    Ok(Value::object(obj))
}

pub(super) fn cast(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let ptr_val = arg_ptr(cx, &site, 0)?;
    let l = decode_layout(cx, site.arg(cx, 1))?;
    let proto = cx.realm.intrinsic(Intrinsic::ObjectPrototype);
    let obj = alloc_struct_view(cx, l, ptr_val as *mut u8, Some(proto), None)?;
    Ok(Value::object(obj))
}

pub(super) fn alloc_array(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let l = decode_layout(cx, site.arg(cx, 0))?;
    let len_f = arg_num(cx, &site, 1)?;
    if !len_f.is_finite() || len_f < 0.0 {
        return Err(error::range_error(cx, "unsafe.allocArray: invalid length"));
    }
    let obj = alloc_struct_array_owned(cx, CFieldType::Struct(l), len_f as usize)?;
    Ok(Value::object(obj))
}

pub(super) fn cast_array(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let ptr_val = arg_ptr(cx, &site, 0)?;
    let l = decode_layout(cx, site.arg(cx, 1))?;
    let len_f = arg_num(cx, &site, 2)?;
    if !len_f.is_finite() || len_f < 0.0 {
        return Err(error::range_error(cx, "unsafe.castArray: invalid length"));
    }
    let obj = alloc_struct_array_view(
        cx,
        CFieldType::Struct(l),
        len_f as usize,
        ptr_val as *mut u8,
        None,
    )?;
    Ok(Value::object(obj))
}

pub(super) fn make_ref(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let ty_val = site.arg(cx, 0);
    let ty = if ty_val.as_string().is_some() {
        let s = val_to_utf8(cx, ty_val)?;
        if let Some(sc) = CFieldType::parse_scalar(&s) {
            sc
        } else if let Some(reg) = cx.realm.struct_registry.borrow().get(&s).cloned() {
            CFieldType::Struct(reg)
        } else {
            return Err(error::range_error(cx, "unsafe.ref: unknown type"));
        }
    } else {
        let l = decode_layout(cx, ty_val)?;
        CFieldType::Struct(l)
    };
    let init = if site.argc > 1 {
        Some(site.arg(cx, 1))
    } else {
        None
    };
    let obj = alloc_ref(cx, ty, init)?;
    Ok(Value::object(obj))
}

pub(super) fn addr_of(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let target = site.arg(cx, 0);
    let Some(obj) = target.as_object() else {
        return Err(error::type_error(
            cx,
            "unsafe.addrOf: expected Struct, StructArray, Ref, TypedArray, or ArrayBuffer",
        ));
    };
    let has_field = site.argc > 1 && !site.arg(cx, 1).is_undefined();
    if has_field {
        if cx.heap.object_kind(obj) != ObjectKind::Struct {
            return Err(error::type_error(
                cx,
                "unsafe.addrOf(target, field) requires a Struct target",
            ));
        }
        let fname = val_to_utf8(cx, site.arg(cx, 1))?;
        let InternalData::Struct(sd) = &cx.heap.internal(obj).data else {
            return Err(error::type_error(cx, "invalid struct"));
        };
        let Some(f) = sd.layout.field(&fname) else {
            return Err(error::range_error(
                cx,
                "unsafe.addrOf: unknown struct field",
            ));
        };
        let addr = unsafe { sd.ptr.add(f.offset as usize) } as usize;
        return Ok(Value::number(addr as u64 as f64));
    }
    let addr = coerce_pointer_value(cx, target, None)?;
    Ok(Value::number(addr as u64 as f64))
}

pub(super) fn keep_alive(_cx: &mut Cx<'_>, _site: CallSite) -> Result<Value, Throw> {
    // Argument is already rooted on the VM register stack during this call.
    Ok(Value::UNDEFINED)
}

pub(super) fn ptr_of(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let l = decode_layout(cx, site.arg(cx, 0))?;
    let proto = cx.realm.intrinsic(Intrinsic::ObjectPrototype);
    let obj = cx
        .heap
        .alloc_internal(
            ObjectKind::Builtin,
            InternalTag::UnsafePtrDesc,
            Some(proto),
            2,
            &[],
            InternalData::UnsafeLayout(Rc::clone(&l)),
            0,
        )
        .map_err(|e| error::heap_error(cx, e))?;
    let mark = cx.heap.roots().mark();
    root(cx, Value::object(obj));
    let res = (|| -> Result<Value, Throw> {
        let ro = PropertyFlags::data(false, true, false);
        let ptr_s = cx
            .heap
            .intern("ptr")
            .map_err(|e| error::heap_error(cx, e))?;
        define(cx, obj, "kind", Value::string(ptr_s), ro).map_err(|e| error::heap_error(cx, e))?;
        let lobj = make_layout_object(cx, l)?;
        define(cx, obj, "target", lobj, ro).map_err(|e| error::heap_error(cx, e))?;
        Ok(Value::object(obj))
    })();
    cx.heap.roots().truncate(mark);
    res
}

// ---- Dynamic FFI stubs (implemented fully in Step t38) ----

pub(crate) fn make_bound_fn(
    cx: &mut Cx<'_>,
    fn_addr: usize,
    sig_dsl: &str,
) -> Result<Value, Throw> {
    let sig_s = cx
        .heap
        .intern(sig_dsl)
        .map_err(|e| error::heap_error(cx, e))?;
    let data = native_data(
        cx,
        &[Value::number(fn_addr as u64 as f64), Value::string(sig_s)],
    )?;
    let func = native_closure(cx, Native::UnsafeBoundCall, data)?;
    Ok(Value::object(func))
}

pub(crate) fn extract_bound_fn_ptr(cx: &Cx<'_>, obj: ObjectId) -> Option<usize> {
    if cx.heap.object_kind(obj) != ObjectKind::Function {
        return None;
    }
    let rec = cx.heap.function_record(obj);
    if rec.native != Native::UnsafeBoundCall.index() || rec.scope == crate::heap::object::NONE {
        return None;
    }
    let data_obj = ObjectId(rec.scope);
    let addr = cx.heap.internal_slot(data_obj, 0).as_f64()?;
    Some(addr as u64 as usize)
}

fn decode_abi_type_val(
    cx: &mut Cx<'_>,
    val: Value,
) -> Result<crate::vm::unsafe_ffi::AbiType, Throw> {
    use crate::vm::unsafe_ffi::{AbiType, parse_abi_type};
    if val.as_string().is_some() {
        let s = val_to_utf8(cx, val)?;
        return parse_abi_type(cx, &s).map_err(|msg| error::range_error(cx, &msg));
    }
    if let Some(obj) = val.as_object() {
        if cx.heap.object_kind(obj) == ObjectKind::Builtin {
            let tag = cx.heap.internal_tag(obj);
            if tag == InternalTag::UnsafePtrDesc
                && let InternalData::UnsafeLayout(l) = &cx.heap.internal(obj).data
            {
                return Ok(AbiType::Ptr {
                    expected_struct: Some(l.name.clone()),
                });
            }
            if tag == InternalTag::UnsafeLayout
                && let InternalData::UnsafeLayout(l) = &cx.heap.internal(obj).data
            {
                return Ok(AbiType::Struct(Rc::clone(l)));
            }
        }
        // Class constructor with .__layout or plain layout object
        let l = decode_layout(cx, val)?;
        return Ok(AbiType::Struct(l));
    }
    Err(error::range_error(
        cx,
        "unsafe.sig: invalid type descriptor",
    ))
}

fn compile_sig_descriptor(
    cx: &mut Cx<'_>,
    val: Value,
) -> Result<Rc<crate::vm::unsafe_ffi::CompiledFnSig>, Throw> {
    use crate::vm::unsafe_ffi::{CompiledFnSig, parse_fn_sig_dsl};
    if val.as_string().is_some() {
        let s = val_to_utf8(cx, val)?;
        let parsed = parse_fn_sig_dsl(cx, &s).map_err(|msg| error::range_error(cx, &msg))?;
        return Ok(Rc::new(parsed));
    }
    let Some(obj) = val.as_object() else {
        return Err(error::range_error(
            cx,
            "unsafe.sig: expected signature string, FnSig, or descriptor object",
        ));
    };
    if cx.heap.object_kind(obj) == ObjectKind::Builtin
        && cx.heap.internal_tag(obj) == InternalTag::UnsafeSig
        && let InternalData::UnsafeSig(compiled) = &cx.heap.internal(obj).data
    {
        return Ok(Rc::clone(compiled));
    }
    // Structured descriptor: { ret, args, variadic? }
    let mark = cx.heap.roots().mark();
    root(cx, val);
    let res = (|| -> Result<Rc<CompiledFnSig>, Throw> {
        let ret_v = get_prop_str(cx, obj, "ret")?;
        let ret = decode_abi_type_val(cx, ret_v)?;
        let args_v = get_prop_str(cx, obj, "args")?;
        let mut args = Vec::new();
        if let Some(aobj) = args_v.as_object() {
            let alen_v = get_prop_str(cx, aobj, "length")?;
            let alen = ops::to_number(cx, alen_v)? as u32;
            for i in 0..alen {
                let av = vm_get(cx, aobj, PropertyKey::index(i).unwrap(), args_v)?;
                args.push(decode_abi_type_val(cx, av)?);
            }
        }
        let var_v = get_prop_str(cx, obj, "variadic")?;
        let mut variadic = false;
        let mut variadic_types = Vec::new();
        if !var_v.is_undefined() && !var_v.is_null() {
            variadic = true;
            if let Some(vobj) = var_v.as_object() {
                let vlen_v = get_prop_str(cx, vobj, "length")?;
                let vlen = ops::to_number(cx, vlen_v)? as u32;
                for i in 0..vlen {
                    let vv = vm_get(cx, vobj, PropertyKey::index(i).unwrap(), var_v)?;
                    variadic_types.push(decode_abi_type_val(cx, vv)?);
                }
            }
        }
        Ok(Rc::new(CompiledFnSig {
            repr: "<dynamic>".into(),
            ret,
            args,
            variadic,
            variadic_types,
        }))
    })();
    cx.heap.roots().truncate(mark);
    res
}

fn is_sig_descriptor(cx: &mut Cx<'_>, val: Value) -> Result<bool, Throw> {
    if val.as_string().is_some() {
        return Ok(true);
    }
    let Some(obj) = val.as_object() else {
        return Ok(false);
    };
    if cx.heap.object_kind(obj) == ObjectKind::Builtin
        && cx.heap.internal_tag(obj) == InternalTag::UnsafeSig
    {
        return Ok(true);
    }
    // Plain object with a "ret" property (not Struct/StructArray/Ref/TypedArray/ArrayBuffer)
    if cx.heap.object_kind(obj) == ObjectKind::Ordinary {
        let ret_v = get_prop_str(cx, obj, "ret")?;
        if !ret_v.is_undefined() {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(super) fn bound_call(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let fn_addr = site.data(cx, 0).as_f64().unwrap_or(0.0) as u64 as usize;
    let sig_val = site.data(cx, 1);
    let compiled = compile_sig_descriptor(cx, sig_val)?;
    let js_args = site.arg_list(cx);
    crate::vm::unsafe_ffi::invoke_dynamic(cx, fn_addr, &compiled, &js_args)
}

pub(super) fn sig(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let compiled = compile_sig_descriptor(cx, site.arg(cx, 0))?;
    let proto = cx.realm.intrinsic(Intrinsic::ObjectPrototype);
    let obj = cx
        .heap
        .alloc_internal(
            ObjectKind::Builtin,
            InternalTag::UnsafeSig,
            Some(proto),
            1,
            &[],
            InternalData::UnsafeSig(Rc::clone(&compiled)),
            0,
        )
        .map_err(|e| error::heap_error(cx, e))?;
    let mark = cx.heap.roots().mark();
    root(cx, Value::object(obj));
    let res = (|| -> Result<Value, Throw> {
        let ro = PropertyFlags::data(false, true, false);
        let rs = cx
            .heap
            .intern(&compiled.repr)
            .map_err(|e| error::heap_error(cx, e))?;
        define(cx, obj, "repr", Value::string(rs), ro).map_err(|e| error::heap_error(cx, e))?;
        Ok(Value::object(obj))
    })();
    cx.heap.roots().truncate(mark);
    res
}

pub(super) fn call(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let fn_addr = arg_ptr(cx, &site, 0)?;
    if site.argc >= 2 && is_sig_descriptor(cx, site.arg(cx, 1))? {
        let compiled = compile_sig_descriptor(cx, site.arg(cx, 1))?;
        let all = site.arg_list(cx);
        let call_args = &all[2..];
        crate::vm::unsafe_ffi::invoke_dynamic(cx, fn_addr, &compiled, call_args)
    } else {
        let all = site.arg_list(cx);
        let call_args = if all.len() > 1 { &all[1..] } else { &[] };
        crate::vm::unsafe_ffi::invoke_shortcut(cx, fn_addr, call_args)
    }
}

pub(super) fn bind(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let fn_addr = arg_ptr(cx, &site, 0)?;
    let sig_obj = sig(
        cx,
        CallSite {
            this: site.this,
            args: site.args + 1,
            argc: site.argc.saturating_sub(1),
            construct: false,
            function: site.function,
            new_target: Value::UNDEFINED,
        },
    )?;
    let data = native_data(cx, &[Value::number(fn_addr as u64 as f64), sig_obj])?;
    let func = native_closure(cx, Native::UnsafeBoundCall, data)?;
    Ok(Value::object(func))
}

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(
        filename: *const core::ffi::c_char,
        flags: core::ffi::c_int,
    ) -> *mut core::ffi::c_void;
    fn dlsym(
        handle: *mut core::ffi::c_void,
        symbol: *const core::ffi::c_char,
    ) -> *mut core::ffi::c_void;
}

pub(super) fn resolve_symbol(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    #[cfg(unix)]
    {
        let lib_val = site.arg(cx, 0);
        let sym_name = val_to_utf8(cx, site.arg(cx, 1))?;
        let mut sym_bytes = sym_name.into_bytes();
        sym_bytes.push(0);
        let handle = if lib_val.is_null() || lib_val.is_undefined() {
            core::ptr::null_mut()
        } else {
            let lib_path = val_to_utf8(cx, lib_val)?;
            let mut lib_bytes = lib_path.into_bytes();
            lib_bytes.push(0);
            let h = unsafe { dlopen(lib_bytes.as_ptr() as *const core::ffi::c_char, 2 | 0x100) };
            if h.is_null() {
                return Err(error::range_error(cx, "unsafe._dlsym: dlopen failed"));
            }
            h
        };
        let addr =
            unsafe { dlsym(handle, sym_bytes.as_ptr() as *const core::ffi::c_char) } as usize;
        Ok(Value::number(addr as u64 as f64))
    }
    #[cfg(not(unix))]
    {
        let _ = site;
        Err(error::range_error(
            cx,
            "unsafe._dlsym: unsupported platform",
        ))
    }
}

pub(super) fn fn_ptr_of(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let Some(obj) = site.arg(cx, 0).as_object() else {
        return Err(error::type_error(
            cx,
            "unsafe.fnPtrOf: expected bound unsafe function",
        ));
    };
    let Some(addr) = extract_bound_fn_ptr(cx, obj) else {
        return Err(error::type_error(
            cx,
            "unsafe.fnPtrOf: function is not a bound unsafe function",
        ));
    };
    Ok(Value::number(addr as u64 as f64))
}

// ---- Raw pointer allocation / arithmetic / scalar reads & writes ----

pub(super) fn alloc(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let size = arg_ptr(cx, &site, 0)?;
    let align = if site.argc > 1 {
        arg_ptr(cx, &site, 1)?
    } else {
        8
    };
    if size == 0 || !align.is_power_of_two() {
        return Err(error::range_error(
            cx,
            "unsafe.alloc: invalid size or alignment",
        ));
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
        return Err(error::range_error(
            cx,
            "unsafe.free: invalid size or alignment",
        ));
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
    Ok(Value::number(
        unsafe { ptr::read_unaligned(p) } as u64 as f64
    ))
}

pub(super) fn write_i8(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)? as *mut i8;
    let v = arg_num(cx, &site, 2)? as i32 as i8;
    unsafe { ptr::write_unaligned(p, v) };
    Ok(Value::UNDEFINED)
}
pub(super) fn write_u8(cx: &mut Cx<'_>, site: CallSite) -> Result<Value, Throw> {
    let p = ptr_at(cx, &site)?;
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
    let p = ptr_at(cx, &site)?;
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
