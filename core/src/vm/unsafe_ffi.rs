#![allow(unsafe_code)]

//! Zero-dependency dynamic C-ABI function signature parser and calling trampoline
//! for `"tachyon:unsafe"` (`unsafe.sig`, `unsafe.call`, `unsafe.bind`, struct fn-ptr fields).
//!
//! Supports:
//! - Full scalar types (`void`, `i8..i64`, `u8..u64`, `f32`, `f64`, `bool`);
//! - Pointers & references (`ptr`, `*T`, `&T`, `Ptr<T>`, `fnptr`) with automatic
//!   unwrapping of `Struct`, `StructArray`, `Ref`, `TypedArray`, `ArrayBuffer`, and `null`;
//! - Variadic functions (`...` + SysV AMD64 `al` XMM count);
//! - By-value structs reusing `repr(C|packed|align(N))` and field `align(N)` syntax:
//!   - SysV AMD64 §3.2.3 eightbyte `INTEGER`/`SSE`/`MEMORY` classification,
//!   - `<= 16` byte register pass/return (`rax/rdx` + `xmm0/xmm1`),
//!   - `> 16` byte stack pass & hidden `sret` return pointer in `rdi`.

use alloc::boxed::Box;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::ptr;

use crate::heap::object::{InternalData, ObjectKind};
use crate::runtime::Intrinsic;
use crate::value::Value;
use crate::vm::unsafe_struct::{
    CFieldType, CStructField, CStructLayout, alloc_struct_owned, coerce_pointer_value,
    read_c_value, write_c_value,
};
use crate::vm::{Cx, Throw, error, ops};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AbiType {
    Void,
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
    Ptr {
        /// Optional expected struct name for layout validation (`*Body`, `ptrOf(Body)`).
        expected_struct: Option<String>,
    },
    Struct(Rc<CStructLayout>),
}

#[derive(Clone, Debug)]
pub struct CompiledFnSig {
    pub repr: String,
    pub ret: AbiType,
    pub args: Vec<AbiType>,
    pub variadic: bool,
    pub variadic_types: Vec<AbiType>,
}

// ---- Signature DSL Parser (shared repr(...)/align(N) syntax) ----

fn split_top_level(input: &str, sep: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut dp = 0usize;
    let mut db = 0usize;
    let mut da = 0usize;
    let mut dk = 0usize;
    let mut start = 0usize;
    for (i, ch) in input.char_indices() {
        match ch {
            '(' => dp += 1,
            ')' => dp = dp.saturating_sub(1),
            '{' => db += 1,
            '}' => db = db.saturating_sub(1),
            '<' => da += 1,
            '>' => da = da.saturating_sub(1),
            '[' => dk += 1,
            ']' => dk = dk.saturating_sub(1),
            c if c == sep && dp == 0 && db == 0 && da == 0 && dk == 0 => {
                parts.push(&input[start..i]);
                start = i + ch.len_utf8();
            }
            _ => {}
        }
    }
    parts.push(&input[start..]);
    parts
}

fn align_up(offset: u32, align: u32) -> u32 {
    if align <= 1 {
        return offset;
    }
    let rem = offset % align;
    if rem == 0 {
        offset
    } else {
        offset + (align - rem)
    }
}

fn parse_repr_clause(input: &str) -> Result<((bool, Option<u32>), &str), String> {
    let s = input.trim_start();
    let Some(after) = s.strip_prefix("repr(") else {
        return Err("expected repr(...)".to_string());
    };
    let mut depth = 1usize;
    let mut end_idx = None;
    for (i, ch) in after.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    end_idx = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(end_idx) = end_idx else {
        return Err("unterminated repr(...)".to_string());
    };
    let inner = &after[..end_idx];
    let rest = &after[end_idx + 1..];
    let mut packed = false;
    let mut explicit_align = None;
    for part in split_top_level(inner, ',') {
        let p = part.trim();
        if p.is_empty() || p == "C" {
            continue;
        } else if p == "packed" {
            packed = true;
        } else if let Some(a) = p.strip_prefix("align(").and_then(|x| x.strip_suffix(')')) {
            let n = a
                .trim()
                .parse::<u32>()
                .map_err(|_| format!("invalid align({a})"))?;
            if !n.is_power_of_two() {
                return Err(format!("align({n}) must be power of two"));
            }
            explicit_align = Some(n);
        } else {
            return Err(format!("unknown repr option: {p}"));
        }
    }
    Ok(((packed, explicit_align), rest))
}

fn strip_trailing_align(input: &str) -> Result<(&str, Option<u32>), String> {
    let trimmed = input.trim();
    if let Some(idx) = trimmed.rfind("align(") {
        let candidate = &trimmed[idx..];
        if let Some(inner) = candidate
            .strip_prefix("align(")
            .and_then(|s| s.strip_suffix(')'))
        {
            let prefix = trimmed[..idx].trim_end();
            let prefix_clean = prefix.strip_suffix(',').unwrap_or(prefix).trim_end();
            if !prefix_clean.ends_with('(') {
                let n = inner
                    .trim()
                    .parse::<u32>()
                    .map_err(|_| format!("invalid align({inner})"))?;
                if !n.is_power_of_two() {
                    return Err(format!("align({n}) must be power of two"));
                }
                return Ok((prefix_clean, Some(n)));
            }
        }
    }
    Ok((trimmed, None))
}

fn parse_anon_field_type(cx: &Cx<'_>, input: &str) -> Result<CFieldType, String> {
    let mut s = input.trim();
    let mut dims = Vec::new();
    while s.ends_with(']') {
        let Some(open) = s.rfind('[') else {
            return Err(format!("unmatched ']' in '{input}'"));
        };
        let before = &s[..open];
        if before.matches('{').count() != before.matches('}').count() {
            break;
        }
        let dim = s[open + 1..s.len() - 1]
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("invalid array dim in '{input}'"))?;
        if dim == 0 {
            return Err("array dim must be > 0".to_string());
        }
        dims.push(dim);
        s = before.trim_end();
    }
    let mut base = if let Some(sc) = CFieldType::parse_scalar(s) {
        sc
    } else if s.starts_with('*')
        || s.starts_with('&')
        || s.starts_with("Ptr<")
        || s.starts_with("unsafe.Ptr<")
    {
        CFieldType::Ptr
    } else if s.starts_with("repr(") || s.starts_with('{') {
        CFieldType::Struct(parse_anon_struct(cx, s)?)
    } else if let Some(reg) = cx.realm.struct_registry.borrow().get(s).cloned() {
        CFieldType::Struct(reg)
    } else {
        return Err(format!("unknown anonymous struct field type: '{s}'"));
    };
    for d in dims {
        base = CFieldType::FixedArray(Box::new(base), d);
    }
    Ok(base)
}

fn parse_anon_struct(cx: &Cx<'_>, s: &str) -> Result<Rc<CStructLayout>, String> {
    let ((packed, explicit_align), rest) = if s.starts_with("repr(") {
        parse_repr_clause(s)?
    } else {
        ((false, None), s)
    };
    let rest = rest.trim();
    let Some(inner) = rest.strip_prefix('{').and_then(|r| r.strip_suffix('}')) else {
        return Err(format!("expected '{{...}}' in anonymous struct: '{s}'"));
    };
    let mut fields = Vec::new();
    let mut cur_off = 0u32;
    let mut max_align = 1u32;
    for (idx, part) in split_top_level(inner, ',').into_iter().enumerate() {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let (ty_part, align_opt) = strip_trailing_align(p)?;
        let fty = parse_anon_field_type(cx, ty_part)?;
        let (fsize, nat_align) = fty.size_align();
        let eff_align = if packed {
            1
        } else {
            nat_align.max(align_opt.unwrap_or(1))
        };
        cur_off = align_up(cur_off, eff_align);
        max_align = max_align.max(eff_align);
        fields.push(CStructField {
            name: format!("_{idx}"),
            ty: fty,
            offset: cur_off,
            size: fsize,
            align: eff_align,
        });
        cur_off += fsize;
    }
    let s_align = if packed {
        explicit_align.unwrap_or(1)
    } else {
        max_align.max(explicit_align.unwrap_or(1))
    };
    let s_size = align_up(cur_off, s_align);
    Ok(Rc::new(CStructLayout {
        name: s.to_string(),
        size: s_size,
        align: s_align,
        packed,
        fields,
    }))
}

pub(crate) fn parse_abi_type(cx: &Cx<'_>, input: &str) -> Result<AbiType, String> {
    let s = input.trim();
    match s {
        "void" => return Ok(AbiType::Void),
        "i8" => return Ok(AbiType::I8),
        "u8" => return Ok(AbiType::U8),
        "i16" => return Ok(AbiType::I16),
        "u16" => return Ok(AbiType::U16),
        "i32" => return Ok(AbiType::I32),
        "u32" => return Ok(AbiType::U32),
        "i64" => return Ok(AbiType::I64),
        "u64" => return Ok(AbiType::U64),
        "f32" => return Ok(AbiType::F32),
        "f64" => return Ok(AbiType::F64),
        "bool" => return Ok(AbiType::Bool),
        "ptr" | "uintptr" | "Pointer" | "fnptr" => {
            return Ok(AbiType::Ptr {
                expected_struct: None,
            });
        }
        _ => {}
    }

    if let Some(rest) = s.strip_prefix("const").and_then(|r| {
        if r.starts_with(|c: char| c.is_whitespace() || c == '*' || c == '&') {
            Some(r.trim_start())
        } else {
            None
        }
    }) {
        if rest.starts_with('*') || rest.starts_with('&') {
            return parse_abi_type(cx, rest);
        }
    }
    if let Some(rest) = s.strip_prefix('*').or_else(|| s.strip_prefix('&')) {
        let mut inner = rest.trim_start();
        if let Some(after_const) = inner.strip_prefix("const")
            && after_const.starts_with(|c: char| c.is_whitespace())
        {
            inner = after_const.trim_start();
        }
        let expected = if cx.realm.struct_registry.borrow().contains_key(inner) {
            Some(inner.to_string())
        } else {
            None
        };
        return Ok(AbiType::Ptr {
            expected_struct: expected,
        });
    }
    if let Some(inner) = s
        .strip_prefix("unsafe.Ptr<")
        .or_else(|| s.strip_prefix("Ptr<"))
        .and_then(|r| r.strip_suffix('>'))
    {
        let inner = inner.trim();
        let expected = if cx.realm.struct_registry.borrow().contains_key(inner) {
            Some(inner.to_string())
        } else {
            None
        };
        return Ok(AbiType::Ptr {
            expected_struct: expected,
        });
    }

    if s.starts_with("repr(") || s.starts_with('{') {
        return Ok(AbiType::Struct(parse_anon_struct(cx, s)?));
    }

    if let Some(reg) = cx.realm.struct_registry.borrow().get(s).cloned() {
        return Ok(AbiType::Struct(reg));
    }

    Err(format!("unknown C-ABI type: '{s}'"))
}

pub(crate) fn parse_fn_sig_dsl(cx: &Cx<'_>, input: &str) -> Result<CompiledFnSig, String> {
    let s = input.trim();
    let (ret_str, params_str) = if let Some(after_fn) = s.strip_prefix("fn(") {
        let mut depth = 1usize;
        let mut close_idx = None;
        for (i, ch) in after_fn.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        close_idx = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(ci) = close_idx else {
            return Err(format!("unterminated '(' in '{input}'"));
        };
        let p = &after_fn[..ci];
        let r = after_fn[ci + 1..]
            .trim_start()
            .strip_prefix("->")
            .ok_or_else(|| format!("expected '-> ret' in '{input}'"))?
            .trim();
        (r, p)
    } else if s.ends_with(')') {
        let mut depth = 0usize;
        let mut open_idx = None;
        for (i, ch) in s.char_indices().rev() {
            match ch {
                ')' => depth += 1,
                '(' => {
                    depth -= 1;
                    if depth == 0 {
                        open_idx = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(oi) = open_idx else {
            return Err(format!("invalid function signature: '{input}'"));
        };
        (s[..oi].trim(), &s[oi + 1..s.len() - 1])
    } else {
        return Err(format!("invalid function signature: '{input}'"));
    };

    let ret = parse_abi_type(cx, ret_str)?;
    let mut args = Vec::new();
    let mut variadic = false;
    let pt = params_str.trim();
    if !pt.is_empty() && pt != "void" {
        let parts = split_top_level(pt, ',');
        for (i, part) in parts.iter().enumerate() {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            if p == "..." {
                if i + 1 != parts.len() {
                    return Err("'...' must be the last parameter".to_string());
                }
                variadic = true;
                continue;
            }
            let at = parse_abi_type(cx, p)?;
            if matches!(at, AbiType::Void) {
                return Err("void is not allowed as a parameter".to_string());
            }
            args.push(at);
        }
    }
    Ok(CompiledFnSig {
        repr: s.to_string(),
        ret,
        args,
        variadic,
        variadic_types: Vec::new(),
    })
}

// ---- SysV AMD64 Eightbyte Struct Classification (§3.2.3) ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EightbyteClass {
    NoClass,
    Sse,
    Integer,
}

impl EightbyteClass {
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::NoClass, x) | (x, Self::NoClass) => x,
            (Self::Integer, _) | (_, Self::Integer) => Self::Integer,
            (Self::Sse, Self::Sse) => Self::Sse,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StructAbiClass {
    Memory,
    Regs {
        count: usize,
        classes: [EightbyteClass; 2],
    },
}

fn classify_field_into_eightbytes(
    ty: &CFieldType,
    base_off: u32,
    packed_ancestor: bool,
    classes: &mut [EightbyteClass; 2],
) -> bool {
    match ty {
        CFieldType::F32 | CFieldType::F64 => {
            let (_, nat_align) = ty.size_align();
            if packed_ancestor && (base_off % nat_align != 0) {
                return false;
            }
            let eb = (base_off / 8) as usize;
            if eb < 2 {
                classes[eb] = classes[eb].merge(EightbyteClass::Sse);
            }
            true
        }
        CFieldType::I8
        | CFieldType::U8
        | CFieldType::I16
        | CFieldType::U16
        | CFieldType::I32
        | CFieldType::U32
        | CFieldType::I64
        | CFieldType::U64
        | CFieldType::Bool
        | CFieldType::Ptr
        | CFieldType::TypedPtr(_)
        | CFieldType::FnPtr
        | CFieldType::TypedFnPtr(_) => {
            let (_, nat_align) = ty.size_align();
            if packed_ancestor && (base_off % nat_align != 0) {
                return false;
            }
            let eb = (base_off / 8) as usize;
            if eb < 2 {
                classes[eb] = classes[eb].merge(EightbyteClass::Integer);
            }
            true
        }
        CFieldType::Struct(sub) => {
            for f in &sub.fields {
                if !classify_field_into_eightbytes(
                    &f.ty,
                    base_off + f.offset,
                    packed_ancestor || sub.packed,
                    classes,
                ) {
                    return false;
                }
            }
            true
        }
        CFieldType::FixedArray(elem, len) => {
            let (esize, _) = elem.size_align();
            for i in 0..*len {
                if !classify_field_into_eightbytes(
                    elem,
                    base_off + i * esize,
                    packed_ancestor,
                    classes,
                ) {
                    return false;
                }
            }
            true
        }
    }
}

fn classify_struct_sysv(layout: &CStructLayout) -> StructAbiClass {
    if layout.size == 0 || layout.size > 16 {
        return StructAbiClass::Memory;
    }
    let mut classes = [EightbyteClass::NoClass; 2];
    for f in &layout.fields {
        if !classify_field_into_eightbytes(&f.ty, f.offset, layout.packed, &mut classes) {
            return StructAbiClass::Memory;
        }
    }
    let count = if layout.size > 8 { 2 } else { 1 };
    for c in classes.iter_mut().take(count) {
        if *c == EightbyteClass::NoClass {
            *c = EightbyteClass::Integer;
        }
    }
    StructAbiClass::Regs { count, classes }
}

// ---- x86-64 System V ABI Trampoline ----

#[repr(C)]
struct SysVCallFrame {
    gprs: [u64; 6],      // offset 0:  rdi, rsi, rdx, rcx, r8, r9
    xmms: [u64; 8],      // offset 48: xmm0..xmm7 (raw f64/f32 bits)
    stack_ptr: *const u64, // offset 112: pointer to overflow qwords
    stack_len: usize,    // offset 120: number of overflow qwords
    fn_ptr: usize,       // offset 128: target C function pointer
    al_xmm_count: u64,   // offset 136: value for al (0..8)
    ret_rax: u64,        // offset 144: return rax
    ret_rdx: u64,        // offset 152: return rdx
    ret_xmm0: u64,       // offset 160: return xmm0
    ret_xmm1: u64,       // offset 168: return xmm1
}

#[cfg(target_arch = "x86_64")]
core::arch::global_asm!(
    ".globl tachyon_sysv_trampoline",
    ".type tachyon_sysv_trampoline, @function",
    "tachyon_sysv_trampoline:",
    "push rbp",
    "mov rbp, rsp",
    "push rbx",
    "push r12",
    "push r13",
    // Keep rbx = frame pointer; stack is now 16-byte aligned (ret + rbp + rbx + r12 + r13 = 40 -> +8 padding needed? Wait: at entry rsp % 16 == 8; push rbp -> 0; push rbx -> 8; push r12 -> 0; push r13 -> 8; sub rsp, 8 -> 0)
    "sub rsp, 8",
    "mov rbx, rdi",
    // Copy stack overflow qwords if stack_len > 0, maintaining 16-byte stack alignment
    "mov r12, [rbx + 120]",      // r12 = stack_len
    "test r12, r12",
    "jz 2f",
    // If stack_len is odd, push 8 bytes padding so final rsp % 16 == 0
    "mov r13, r12",
    "and r13, 1",
    "jz 1f",
    "sub rsp, 8",
    "1:",
    "mov rcx, r12",
    "shl rcx, 3",                // bytes = stack_len * 8
    "sub rsp, rcx",
    // Copy stack_ptr[0..stack_len] to [rsp..rsp+bytes]
    "mov rsi, [rbx + 112]",      // src = stack_ptr
    "mov rdi, rsp",              // dst = rsp
    "mov rcx, r12",
    "rep movsq",
    "2:",
    // Load xmm0..xmm7
    "movsd xmm0, [rbx + 48]",
    "movsd xmm1, [rbx + 56]",
    "movsd xmm2, [rbx + 64]",
    "movsd xmm3, [rbx + 72]",
    "movsd xmm4, [rbx + 80]",
    "movsd xmm5, [rbx + 88]",
    "movsd xmm6, [rbx + 96]",
    "movsd xmm7, [rbx + 104]",
    // Load al = al_xmm_count
    "mov rax, [rbx + 136]",
    // Load target fn_ptr into r11
    "mov r11, [rbx + 128]",
    // Load GPRs rdi, rsi, rdx, rcx, r8, r9
    "mov rdi, [rbx + 0]",
    "mov rsi, [rbx + 8]",
    "mov rdx, [rbx + 16]",
    "mov rcx, [rbx + 24]",
    "mov r8,  [rbx + 32]",
    "mov r9,  [rbx + 40]",
    // Call target C function
    "call r11",
    // Save return registers
    "mov [rbx + 144], rax",
    "mov [rbx + 152], rdx",
    "movsd [rbx + 160], xmm0",
    "movsd [rbx + 168], xmm1",
    // Restore rsp from rbp - 32 (after rbx, r12, r13, pad)
    "lea rsp, [rbp - 24]",
    "pop r13",
    "pop r12",
    "pop rbx",
    "pop rbp",
    "ret",
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn tachyon_sysv_trampoline(frame: *mut SysVCallFrame);
}

fn to_num(cx: &mut Cx<'_>, val: Value) -> Result<f64, Throw> {
    match val.as_f64() {
        Some(n) => Ok(n),
        None => ops::to_number(cx, val),
    }
}

/// Copies a JS value (Struct or plain object) into a raw byte buffer for by-value struct argument passing.
fn marshal_struct_arg(
    cx: &mut Cx<'_>,
    layout: &Rc<CStructLayout>,
    val: Value,
) -> Result<Vec<u8>, Throw> {
    let mut buf = vec![0u8; layout.size as usize];
    if layout.size == 0 {
        return Ok(buf);
    }
    if let Some(obj) = val.as_object()
        && cx.heap.object_kind(obj) == ObjectKind::Struct
    {
        let (src_ptr, src_size) = {
            let InternalData::Struct(sd) = &cx.heap.internal(obj).data else {
                return Err(error::type_error(cx, "invalid struct"));
            };
            if sd.layout.size != layout.size {
                return Err(error::type_error(
                    cx,
                    "unsafe.call: by-value struct size mismatch",
                ));
            }
            (sd.ptr, sd.layout.size as usize)
        };
        unsafe { ptr::copy_nonoverlapping(src_ptr, buf.as_mut_ptr(), src_size) };
        return Ok(buf);
    }
    // Otherwise write field-by-field from a JS object (or array for anonymous structs).
    let ty = CFieldType::Struct(Rc::clone(layout));
    write_c_value(cx, &ty, buf.as_mut_ptr(), val)?;
    Ok(buf)
}

/// Executes a dynamic C-ABI call with `CompiledFnSig` on x86-64 System V ABI.
#[cfg(target_arch = "x86_64")]
pub(crate) fn invoke_dynamic(
    cx: &mut Cx<'_>,
    fn_ptr: usize,
    sig: &CompiledFnSig,
    js_args: &[Value],
) -> Result<Value, Throw> {
    if fn_ptr == 0 {
        return Err(error::range_error(
            cx,
            "unsafe: null function pointer call",
        ));
    }
    if !sig.variadic && js_args.len() < sig.args.len() {
        return Err(error::type_error(
            cx,
            "unsafe.call: too few arguments for signature",
        ));
    }

    let mut frame = SysVCallFrame {
        gprs: [0; 6],
        xmms: [0; 8],
        stack_ptr: ptr::null(),
        stack_len: 0,
        fn_ptr,
        al_xmm_count: 0,
        ret_rax: 0,
        ret_rdx: 0,
        ret_xmm0: 0,
        ret_xmm1: 0,
    };

    let mut gpr_idx = 0usize;
    let mut xmm_idx = 0usize;
    let mut stack_qwords: Vec<u64> = Vec::new();

    // Check if return value requires hidden sret pointer in rdi.
    let mut sret_obj: Option<crate::value::ObjectId> = None;
    let mut sret_ptr: *mut u8 = ptr::null_mut();
    if let AbiType::Struct(ret_layout) = &sig.ret {
        if matches!(classify_struct_sysv(ret_layout), StructAbiClass::Memory) {
            let proto = cx.realm.intrinsic(Intrinsic::ObjectPrototype);
            let obj = alloc_struct_owned(cx, Rc::clone(ret_layout), Some(proto))?;
            cx.heap.roots().push(Value::object(obj));
            let InternalData::Struct(sd) = &cx.heap.internal(obj).data else {
                unreachable!();
            };
            sret_ptr = sd.ptr;
            sret_obj = Some(obj);
            frame.gprs[0] = sret_ptr as usize as u64;
            gpr_idx = 1;
        }
    }

    // Build effective argument type list (fixed + variadic).
    let total_args = if sig.variadic {
        js_args.len()
    } else {
        sig.args.len()
    };

    for i in 0..total_args {
        let arg_val = js_args.get(i).copied().unwrap_or(Value::UNDEFINED);
        let arg_ty = if i < sig.args.len() {
            sig.args[i].clone()
        } else {
            let vi = i - sig.args.len();
            if let Some(vt) = sig.variadic_types.get(vi) {
                vt.clone()
            } else {
                // Default C variadic promotion: int32 -> i32, f64 -> f64, object/null -> ptr
                if arg_val.as_int32().is_some() {
                    AbiType::I32
                } else if arg_val.as_f64().is_some() {
                    AbiType::F64
                } else {
                    AbiType::Ptr {
                        expected_struct: None,
                    }
                }
            }
        };

        match arg_ty {
            AbiType::Void => {}
            AbiType::I8 => {
                let v = (to_num(cx, arg_val)? as i32 as i8) as i64 as u64;
                push_gpr(&mut frame, &mut gpr_idx, &mut stack_qwords, v);
            }
            AbiType::U8 => {
                let v = u64::from(to_num(cx, arg_val)? as u32 as u8);
                push_gpr(&mut frame, &mut gpr_idx, &mut stack_qwords, v);
            }
            AbiType::I16 => {
                let v = (to_num(cx, arg_val)? as i32 as i16) as i64 as u64;
                push_gpr(&mut frame, &mut gpr_idx, &mut stack_qwords, v);
            }
            AbiType::U16 => {
                let v = u64::from(to_num(cx, arg_val)? as u32 as u16);
                push_gpr(&mut frame, &mut gpr_idx, &mut stack_qwords, v);
            }
            AbiType::I32 => {
                let v = (to_num(cx, arg_val)? as i32) as i64 as u64;
                push_gpr(&mut frame, &mut gpr_idx, &mut stack_qwords, v);
            }
            AbiType::U32 => {
                let v = u64::from(to_num(cx, arg_val)? as i64 as u32);
                push_gpr(&mut frame, &mut gpr_idx, &mut stack_qwords, v);
            }
            AbiType::I64 => {
                let v = (to_num(cx, arg_val)? as i64) as u64;
                push_gpr(&mut frame, &mut gpr_idx, &mut stack_qwords, v);
            }
            AbiType::U64 => {
                let v = to_num(cx, arg_val)? as u64;
                push_gpr(&mut frame, &mut gpr_idx, &mut stack_qwords, v);
            }
            AbiType::Bool => {
                let v = u64::from(ops::to_boolean(cx.heap, arg_val));
                push_gpr(&mut frame, &mut gpr_idx, &mut stack_qwords, v);
            }
            AbiType::Ptr { expected_struct } => {
                let p = coerce_pointer_value(cx, arg_val, expected_struct.as_deref())? as u64;
                push_gpr(&mut frame, &mut gpr_idx, &mut stack_qwords, p);
            }
            AbiType::F32 => {
                let f = to_num(cx, arg_val)? as f32;
                let bits = u64::from(f.to_bits());
                push_xmm(&mut frame, &mut xmm_idx, &mut stack_qwords, bits);
            }
            AbiType::F64 => {
                let f = to_num(cx, arg_val)?;
                let bits = f.to_bits();
                push_xmm(&mut frame, &mut xmm_idx, &mut stack_qwords, bits);
            }
            AbiType::Struct(layout) => {
                let bytes = marshal_struct_arg(cx, &layout, arg_val)?;
                match classify_struct_sysv(&layout) {
                    StructAbiClass::Memory => {
                        let qwords = bytes.len().div_ceil(8);
                        for q in 0..qwords {
                            let mut word = [0u8; 8];
                            let start = q * 8;
                            let end = (start + 8).min(bytes.len());
                            word[..end - start].copy_from_slice(&bytes[start..end]);
                            stack_qwords.push(u64::from_le_bytes(word));
                        }
                    }
                    StructAbiClass::Regs { count, classes } => {
                        let need_gpr = classes[..count]
                            .iter()
                            .filter(|&&c| c == EightbyteClass::Integer)
                            .count();
                        let need_xmm = classes[..count]
                            .iter()
                            .filter(|&&c| c == EightbyteClass::Sse)
                            .count();
                        let mut words = [0u64; 2];
                        for q in 0..count {
                            let mut w = [0u8; 8];
                            let start = q * 8;
                            let end = (start + 8).min(bytes.len());
                            w[..end - start].copy_from_slice(&bytes[start..end]);
                            words[q] = u64::from_le_bytes(w);
                        }
                        if gpr_idx + need_gpr <= 6 && xmm_idx + need_xmm <= 8 {
                            for q in 0..count {
                                match classes[q] {
                                    EightbyteClass::Integer | EightbyteClass::NoClass => {
                                        frame.gprs[gpr_idx] = words[q];
                                        gpr_idx += 1;
                                    }
                                    EightbyteClass::Sse => {
                                        frame.xmms[xmm_idx] = words[q];
                                        xmm_idx += 1;
                                    }
                                }
                            }
                        } else {
                            for q in 0..count {
                                stack_qwords.push(words[q]);
                            }
                        }
                    }
                }
            }
        }
    }

    frame.stack_ptr = stack_qwords.as_ptr();
    frame.stack_len = stack_qwords.len();
    frame.al_xmm_count = xmm_idx.min(8) as u64;

    unsafe {
        tachyon_sysv_trampoline(&mut frame as *mut SysVCallFrame);
    }

    // Decode return value
    match &sig.ret {
        AbiType::Void => Ok(Value::UNDEFINED),
        AbiType::I8 => Ok(Value::int32(i32::from(frame.ret_rax as i8))),
        AbiType::U8 => Ok(Value::int32(i32::from(frame.ret_rax as u8))),
        AbiType::I16 => Ok(Value::int32(i32::from(frame.ret_rax as i16))),
        AbiType::U16 => Ok(Value::int32(i32::from(frame.ret_rax as u16))),
        AbiType::I32 => Ok(Value::int32(frame.ret_rax as i32)),
        AbiType::U32 => Ok(Value::number(f64::from(frame.ret_rax as u32))),
        AbiType::I64 => Ok(Value::number((frame.ret_rax as i64) as f64)),
        AbiType::U64 => Ok(Value::number(frame.ret_rax as f64)),
        AbiType::Bool => Ok(Value::bool((frame.ret_rax as u8) != 0)),
        AbiType::Ptr { .. } => Ok(Value::number(frame.ret_rax as f64)),
        AbiType::F32 => Ok(Value::number(f64::from(f32::from_bits(
            frame.ret_xmm0 as u32,
        )))),
        AbiType::F64 => Ok(Value::number(f64::from_bits(frame.ret_xmm0))),
        AbiType::Struct(ret_layout) => {
            if let Some(obj) = sret_obj {
                let _ = sret_ptr;
                return Ok(Value::object(obj));
            }
            let proto = cx.realm.intrinsic(Intrinsic::ObjectPrototype);
            let obj = alloc_struct_owned(cx, Rc::clone(ret_layout), Some(proto))?;
            let dst_ptr = {
                let InternalData::Struct(sd) = &cx.heap.internal(obj).data else {
                    unreachable!();
                };
                sd.ptr
            };
            if let StructAbiClass::Regs { count, classes } = classify_struct_sysv(ret_layout) {
                let mut int_i = 0usize;
                let mut sse_i = 0usize;
                let mut buf = [0u8; 16];
                for q in 0..count {
                    let word = match classes[q] {
                        EightbyteClass::Integer | EightbyteClass::NoClass => {
                            let w = if int_i == 0 {
                                frame.ret_rax
                            } else {
                                frame.ret_rdx
                            };
                            int_i += 1;
                            w
                        }
                        EightbyteClass::Sse => {
                            let w = if sse_i == 0 {
                                frame.ret_xmm0
                            } else {
                                frame.ret_xmm1
                            };
                            sse_i += 1;
                            w
                        }
                    };
                    buf[q * 8..(q + 1) * 8].copy_from_slice(&word.to_le_bytes());
                }
                unsafe {
                    ptr::copy_nonoverlapping(buf.as_ptr(), dst_ptr, ret_layout.size as usize);
                }
            }
            Ok(Value::object(obj))
        }
    }
}

#[inline]
fn push_gpr(frame: &mut SysVCallFrame, gpr_idx: &mut usize, stack: &mut Vec<u64>, val: u64) {
    if *gpr_idx < 6 {
        frame.gprs[*gpr_idx] = val;
        *gpr_idx += 1;
    } else {
        stack.push(val);
    }
}

#[inline]
fn push_xmm(frame: &mut SysVCallFrame, xmm_idx: &mut usize, stack: &mut Vec<u64>, bits: u64) {
    if *xmm_idx < 8 {
        frame.xmms[*xmm_idx] = bits;
        *xmm_idx += 1;
    } else {
        stack.push(bits);
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn invoke_dynamic(
    cx: &mut Cx<'_>,
    _fn_ptr: usize,
    _sig: &CompiledFnSig,
    _js_args: &[Value],
) -> Result<Value, Throw> {
    Err(error::range_error(
        cx,
        "unsafe.call: dynamic trampoline is currently implemented for x86_64",
    ))
}

/// Shortcut call (no explicit signature): all args passed as 64-bit int/ptr, returns i64/ptr.
pub(crate) fn invoke_shortcut(
    cx: &mut Cx<'_>,
    fn_ptr: usize,
    js_args: &[Value],
) -> Result<Value, Throw> {
    let mut arg_types = Vec::with_capacity(js_args.len());
    for &v in js_args {
        if v.as_object().is_some() || v.is_null() || v.is_undefined() {
            arg_types.push(AbiType::Ptr {
                expected_struct: None,
            });
        } else {
            arg_types.push(AbiType::I64);
        }
    }
    let sig = CompiledFnSig {
        repr: "shortcut".to_string(),
        ret: AbiType::I64,
        args: arg_types,
        variadic: false,
        variadic_types: Vec::new(),
    };
    invoke_dynamic(cx, fn_ptr, &sig, js_args)
}
