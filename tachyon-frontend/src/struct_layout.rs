//! `//@tachyon-struct` and `//@tachyon-field` C-ABI POD struct layout parser,
//! plus the shared `repr(...)` / `align(N)` function-signature DSL parser.
//!
//! Parses leading comment directives attached to TypeScript `interface` and `class`
//! declarations and their property members, computing deterministic LP64 C-ABI
//! `size`, `align`, and per-field `offset` values shared identically between
//! the interpreter (`"tachyon:unsafe"`) and the AOT backend.

use std::collections::{HashMap, HashSet};

use tsrs_ast::{Kind as K, SourceFile};
use tsrs_core::P;

/// POD scalar, pointer, function pointer, fixed-length array, or nested-struct
/// field type allowed inside a `//@tachyon-struct`.
///
/// Managed JS values (`JsVal`, strings, ordinary JS objects) are intentionally
/// disallowed so non-moving precise GC never has to scan raw-pointer-casted structs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StructFieldType {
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
    /// Pointer with an optional target struct/type name (e.g. `*Body`, `&u32`, `Ptr<Node>`).
    TypedPtr(String),
    /// Untyped C function pointer (`fnptr`, 8 bytes, align 8).
    FnPtr,
    /// Typed C function pointer (`fn(args) -> ret` or `ret(args)`, 8 bytes, align 8).
    TypedFnPtr(Box<FnSigSpec>),
    /// Inline nested `//@tachyon-struct` value.
    Struct(String),
    /// Fixed-length contiguous inline array `T[N]` (row-major for `T[N][M]`).
    FixedArray(Box<StructFieldType>, u32),
}

/// Representation options from `//@tachyon-struct repr(...)` or `repr(...){...}`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StructRepr {
    pub packed: bool,
    pub explicit_align: Option<u32>,
}

/// A parsed C-ABI type inside a dynamic or static function signature.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SigType {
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
    Ptr,
    /// Pointer to a named or anonymous type (`*Body`, `&u32`, `Ptr<Node>`).
    TypedPtr(Box<SigType>),
    FnPtr,
    NamedStruct(String),
    AnonStruct {
        repr: StructRepr,
        fields: Vec<(SigType, Option<u32>)>,
    },
    FixedArray(Box<SigType>, u32),
}

/// Parsed C-ABI function signature (`ret(args...)` or `fn(args...) -> ret`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FnSigSpec {
    pub ret: SigType,
    pub args: Vec<SigType>,
    pub variadic: bool,
}

impl SigType {
    /// Formats back into canonical signature DSL text.
    #[must_use]
    pub fn to_dsl(&self) -> String {
        match self {
            Self::Void => "void".to_owned(),
            Self::I8 => "i8".to_owned(),
            Self::U8 => "u8".to_owned(),
            Self::I16 => "i16".to_owned(),
            Self::U16 => "u16".to_owned(),
            Self::I32 => "i32".to_owned(),
            Self::U32 => "u32".to_owned(),
            Self::I64 => "i64".to_owned(),
            Self::U64 => "u64".to_owned(),
            Self::F32 => "f32".to_owned(),
            Self::F64 => "f64".to_owned(),
            Self::Bool => "bool".to_owned(),
            Self::Ptr => "ptr".to_owned(),
            Self::TypedPtr(inner) => format!("*{}", inner.to_dsl()),
            Self::FnPtr => "fnptr".to_owned(),
            Self::NamedStruct(name) => name.clone(),
            Self::AnonStruct { repr, fields } => {
                let mut out = String::new();
                if repr.packed || repr.explicit_align.is_some() {
                    out.push_str("repr(");
                    let mut first = true;
                    if repr.packed {
                        out.push_str("packed");
                        first = false;
                    }
                    if let Some(a) = repr.explicit_align {
                        if !first {
                            out.push_str(", ");
                        }
                        out.push_str(&format!("align({a})"));
                    }
                    out.push(')');
                }
                out.push('{');
                for (i, (ft, fa)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&ft.to_dsl());
                    if let Some(a) = fa {
                        out.push_str(&format!(" align({a})"));
                    }
                }
                out.push('}');
                out
            }
            Self::FixedArray(elem, len) => format!("{}[{len}]", elem.to_dsl()),
        }
    }
}

impl FnSigSpec {
    #[must_use]
    pub fn to_dsl(&self) -> String {
        let mut out = String::from("fn(");
        for (i, a) in self.args.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&a.to_dsl());
        }
        if self.variadic {
            if !self.args.is_empty() {
                out.push_str(", ");
            }
            out.push_str("...");
        }
        out.push_str(") -> ");
        out.push_str(&self.ret.to_dsl());
        out
    }
}

impl StructFieldType {
    #[must_use]
    pub fn parse_scalar_tag(tag: &str) -> Option<Self> {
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

    /// Backwards-compatible alias for `parse_scalar_tag`.
    #[must_use]
    pub fn parse_tag(tag: &str) -> Option<Self> {
        Self::parse_scalar_tag(tag)
    }

    #[must_use]
    pub fn tag_name(&self) -> String {
        match self {
            Self::I8 => "i8".to_owned(),
            Self::U8 => "u8".to_owned(),
            Self::I16 => "i16".to_owned(),
            Self::U16 => "u16".to_owned(),
            Self::I32 => "i32".to_owned(),
            Self::U32 => "u32".to_owned(),
            Self::I64 => "i64".to_owned(),
            Self::U64 => "u64".to_owned(),
            Self::F32 => "f32".to_owned(),
            Self::F64 => "f64".to_owned(),
            Self::Bool => "bool".to_owned(),
            Self::Ptr => "ptr".to_owned(),
            Self::TypedPtr(target) => format!("*{target}"),
            Self::FnPtr => "fnptr".to_owned(),
            Self::TypedFnPtr(sig) => sig.to_dsl(),
            Self::Struct(name) => name.clone(),
            Self::FixedArray(elem, len) => format!("{}[{len}]", elem.tag_name()),
        }
    }

    /// True if this field is a scalar/pointer directly readable via `read*/write*`.
    #[must_use]
    pub fn is_scalar_or_ptr(&self) -> bool {
        matches!(
            self,
            Self::I8
                | Self::U8
                | Self::I16
                | Self::U16
                | Self::I32
                | Self::U32
                | Self::I64
                | Self::U64
                | Self::F32
                | Self::F64
                | Self::Bool
                | Self::Ptr
                | Self::TypedPtr(_)
                | Self::FnPtr
                | Self::TypedFnPtr(_)
        )
    }

    /// Size and natural alignment on LP64 / 64-bit C ABI targets (pointer = 8 bytes).
    #[must_use]
    pub fn size_align(&self, resolved: &HashMap<String, StructLayout>) -> Option<(u32, u32)> {
        match self {
            Self::I8 | Self::U8 | Self::Bool => Some((1, 1)),
            Self::I16 | Self::U16 => Some((2, 2)),
            Self::I32 | Self::U32 | Self::F32 => Some((4, 4)),
            Self::I64
            | Self::U64
            | Self::F64
            | Self::Ptr
            | Self::TypedPtr(_)
            | Self::FnPtr
            | Self::TypedFnPtr(_) => Some((8, 8)),
            Self::Struct(name) => resolved.get(name).map(|l| (l.size, l.align)),
            Self::FixedArray(elem, len) => {
                if *len == 0 {
                    return None;
                }
                let (esize, ealign) = elem.size_align(resolved)?;
                let total = esize.checked_mul(*len)?;
                Some((total, ealign))
            }
        }
    }

    /// Collects all direct value-embedded struct names referenced by this type
    /// (does not follow pointers, since `*S` / `Ptr<S>` / `fn(*S)` do not embed `S`).
    fn collect_embedded_structs(&self, out: &mut Vec<String>) {
        match self {
            Self::Struct(name) => out.push(name.clone()),
            Self::FixedArray(elem, _) => elem.collect_embedded_structs(out),
            _ => {}
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StructFieldLayout {
    pub name: String,
    pub ty: StructFieldType,
    pub offset: u32,
    pub size: u32,
    pub align: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StructLayout {
    pub name: String,
    /// True when declared on a `class` (emits runtime constructor & auto-registers).
    pub is_class: bool,
    pub repr: StructRepr,
    pub size: u32,
    pub align: u32,
    pub fields: Vec<StructFieldLayout>,
}

impl StructLayout {
    #[must_use]
    pub fn field(&self, name: &str) -> Option<&StructFieldLayout> {
        self.fields.iter().find(|f| f.name == name)
    }
}

/// Diagnostic error produced when a `//@tachyon-struct` declaration is invalid.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StructLayoutError {
    pub message: String,
    pub offset: usize,
}

fn align_up(offset: u32, align: u32) -> Option<u32> {
    if align <= 1 {
        return Some(offset);
    }
    let rem = offset % align;
    if rem == 0 {
        Some(offset)
    } else {
        offset.checked_add(align - rem)
    }
}

/// Parses `repr(C)`, `repr(packed)`, `repr(align(N))`, `repr(C, align(N))`.
pub fn parse_repr_clause(input: &str) -> Result<(StructRepr, &str), String> {
    let s = input.trim_start();
    let Some(after_repr) = s.strip_prefix("repr(") else {
        return Err("expected repr(...)".to_owned());
    };
    let mut depth = 1usize;
    let mut end_idx = None;
    for (i, ch) in after_repr.char_indices() {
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
        return Err("unterminated repr(...)".to_owned());
    };
    let inner = &after_repr[..end_idx];
    let rest = &after_repr[end_idx + 1..];
    let mut repr = StructRepr::default();
    for part in split_top_level(inner, ',') {
        let p = part.trim();
        if p.is_empty() || p == "C" {
            continue;
        } else if p == "packed" {
            repr.packed = true;
        } else if let Some(a) = p.strip_prefix("align(").and_then(|x| x.strip_suffix(')')) {
            let n = a
                .trim()
                .parse::<u32>()
                .map_err(|_| format!("invalid align value: {a}"))?;
            if !n.is_power_of_two() {
                return Err(format!("align({n}) must be a power of two"));
            }
            repr.explicit_align = Some(n);
        } else {
            return Err(format!("unknown repr option: {p}"));
        }
    }
    Ok((repr, rest))
}

/// Parses a trailing `align(N)` clause if present.
fn strip_trailing_align(input: &str) -> Result<(&str, Option<u32>), String> {
    let trimmed = input.trim();
    if let Some(idx) = trimmed.rfind("align(") {
        let candidate = &trimmed[idx..];
        if let Some(inner) = candidate
            .strip_prefix("align(")
            .and_then(|s| s.strip_suffix(')'))
        {
            // Ensure `align(` is separated by whitespace or comma (not inside `repr(...)`).
            let prefix = trimmed[..idx].trim_end();
            let prefix_clean = prefix.strip_suffix(',').unwrap_or(prefix).trim_end();
            if !prefix_clean.ends_with('(') {
                let n = inner
                    .trim()
                    .parse::<u32>()
                    .map_err(|_| format!("invalid align value: {inner}"))?;
                if !n.is_power_of_two() {
                    return Err(format!("align({n}) must be a power of two"));
                }
                return Ok((prefix_clean, Some(n)));
            }
        }
    }
    Ok((trimmed, None))
}

fn split_top_level(input: &str, sep: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth_paren = 0usize;
    let mut depth_brace = 0usize;
    let mut depth_angle = 0usize;
    let mut depth_bracket = 0usize;
    let mut start = 0usize;
    for (i, ch) in input.char_indices() {
        match ch {
            '(' => depth_paren += 1,
            ')' => depth_paren = depth_paren.saturating_sub(1),
            '{' => depth_brace += 1,
            '}' => depth_brace = depth_brace.saturating_sub(1),
            '<' => depth_angle += 1,
            '>' => depth_angle = depth_angle.saturating_sub(1),
            '[' => depth_bracket += 1,
            ']' => depth_bracket = depth_bracket.saturating_sub(1),
            c if c == sep
                && depth_paren == 0
                && depth_brace == 0
                && depth_angle == 0
                && depth_bracket == 0 =>
            {
                parts.push(&input[start..i]);
                start = i + ch.len_utf8();
            }
            _ => {}
        }
    }
    parts.push(&input[start..]);
    parts
}

/// Parses a single signature type (scalars, pointers, anonymous structs, named structs, fixed arrays).
pub fn parse_sig_type(input: &str) -> Result<SigType, String> {
    let mut s = input.trim();
    if s.is_empty() {
        return Err("empty signature type".to_owned());
    }

    // Peel trailing [N] dimensions from right to left so T[N][M] becomes
    // FixedArray(FixedArray(T, M), N) — row-major C layout.
    let mut dims: Vec<u32> = Vec::new();
    while s.ends_with(']') {
        let Some(open) = s.rfind('[') else {
            return Err(format!("unmatched ']' in type: {input}"));
        };
        // Make sure '[' is not inside braces/parens.
        let before = &s[..open];
        if before.matches('{').count() != before.matches('}').count()
            || before.matches('(').count() != before.matches(')').count()
        {
            break;
        }
        let dim_str = s[open + 1..s.len() - 1].trim();
        let n = dim_str
            .parse::<u32>()
            .map_err(|_| format!("invalid array dimension '[{dim_str}]' in '{input}'"))?;
        if n == 0 {
            return Err(format!("array dimension must be > 0 in '{input}'"));
        }
        dims.push(n);
        s = before.trim_end();
    }

    let base = parse_sig_base_type(s)?;
    // dims were peeled right-to-left: for `i32[N][M]`, dims = [M, N].
    // Inner array is FixedArray(I32, M), outer is FixedArray(FixedArray(I32, M), N).
    let mut ty = base;
    for dim in dims {
        ty = SigType::FixedArray(Box::new(ty), dim);
    }
    Ok(ty)
}

fn parse_sig_base_type(s: &str) -> Result<SigType, String> {
    let s = s.trim();
    match s {
        "void" => return Ok(SigType::Void),
        "i8" => return Ok(SigType::I8),
        "u8" => return Ok(SigType::U8),
        "i16" => return Ok(SigType::I16),
        "u16" => return Ok(SigType::U16),
        "i32" => return Ok(SigType::I32),
        "u32" => return Ok(SigType::U32),
        "i64" => return Ok(SigType::I64),
        "u64" => return Ok(SigType::U64),
        "f32" => return Ok(SigType::F32),
        "f64" => return Ok(SigType::F64),
        "bool" => return Ok(SigType::Bool),
        "ptr" | "uintptr" | "Pointer" => return Ok(SigType::Ptr),
        "fnptr" => return Ok(SigType::FnPtr),
        _ => {}
    }

    // const *T / *const T / *T / &T / &const T / Ptr<T> / unsafe.Ptr<T>
    if let Some(rest) = s.strip_prefix("const").and_then(|r| {
        if r.starts_with(|c: char| c.is_whitespace() || c == '*' || c == '&') {
            Some(r.trim_start())
        } else {
            None
        }
    }) && (rest.starts_with('*') || rest.starts_with('&'))
    {
        return parse_sig_base_type(rest);
    }
    if let Some(rest) = s.strip_prefix('*').or_else(|| s.strip_prefix('&')) {
        let mut inner = rest.trim_start();
        if let Some(after_const) = inner.strip_prefix("const")
            && after_const.starts_with(|c: char| c.is_whitespace())
        {
            inner = after_const.trim_start();
        }
        if inner == "void" {
            return Ok(SigType::Ptr);
        }
        let target = parse_sig_type(inner)?;
        return Ok(SigType::TypedPtr(Box::new(target)));
    }
    if let Some(inner) = s
        .strip_prefix("unsafe.Ptr<")
        .or_else(|| s.strip_prefix("Ptr<"))
        .and_then(|r| r.strip_suffix('>'))
    {
        let inner = inner.trim();
        if inner.is_empty() || inner == "void" {
            return Ok(SigType::Ptr);
        }
        let target = parse_sig_type(inner)?;
        return Ok(SigType::TypedPtr(Box::new(target)));
    }

    // Anonymous struct: optional `repr(...)` followed by `{ field1, field2 align(8) }`
    if s.starts_with("repr(") || s.starts_with('{') {
        let (repr, rest) = if s.starts_with("repr(") {
            parse_repr_clause(s)?
        } else {
            (StructRepr::default(), s)
        };
        let rest = rest.trim();
        let Some(inner) = rest.strip_prefix('{').and_then(|r| r.strip_suffix('}')) else {
            return Err(format!("expected '{{...}}' in anonymous struct type: {s}"));
        };
        let mut fields = Vec::new();
        for part in split_top_level(inner, ',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let (ty_part, align_opt) = strip_trailing_align(p)?;
            let ft = parse_sig_type(ty_part)?;
            if matches!(ft, SigType::Void) {
                return Err("void is not allowed as a struct field".to_owned());
            }
            fields.push((ft, align_opt));
        }
        return Ok(SigType::AnonStruct { repr, fields });
    }

    // Named struct identifier
    if is_valid_ident(s) {
        return Ok(SigType::NamedStruct(s.to_owned()));
    }

    Err(format!("unrecognized signature type: '{s}'"))
}

fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_' || first == '$')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
}

/// Parses a function signature in either `fn(a, b) -> ret` or `ret(a, b)` form.
pub fn parse_fn_sig(input: &str) -> Result<FnSigSpec, String> {
    let s = input.trim();
    if let Some(after_fn) = s.strip_prefix("fn(") {
        let (params_str, rest) = extract_paren_group(after_fn)?;
        let ret_str = rest
            .trim_start()
            .strip_prefix("->")
            .ok_or_else(|| format!("expected '-> ret' in function signature: '{input}'"))?
            .trim();
        let ret = parse_sig_type(ret_str)?;
        let (args, variadic) = parse_param_list(params_str)?;
        return Ok(FnSigSpec {
            ret,
            args,
            variadic,
        });
    }

    // C-style `ret(a, b)` — find the last top-level `(...)` at the end of `s`.
    if s.ends_with(')') {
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
        if let Some(open) = open_idx {
            let ret_str = s[..open].trim();
            let params_str = &s[open + 1..s.len() - 1];
            if !ret_str.is_empty() {
                let ret = parse_sig_type(ret_str)?;
                let (args, variadic) = parse_param_list(params_str)?;
                return Ok(FnSigSpec {
                    ret,
                    args,
                    variadic,
                });
            }
        }
    }

    Err(format!("invalid function signature: '{input}'"))
}

fn extract_paren_group(after_open: &str) -> Result<(&str, &str), String> {
    let mut depth = 1usize;
    for (i, ch) in after_open.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Ok((&after_open[..i], &after_open[i + 1..]));
                }
            }
            _ => {}
        }
    }
    Err("unterminated '(' in function signature".to_owned())
}

fn parse_param_list(params_str: &str) -> Result<(Vec<SigType>, bool), String> {
    let trimmed = params_str.trim();
    if trimmed.is_empty() || trimmed == "void" {
        return Ok((Vec::new(), false));
    }
    let mut args = Vec::new();
    let mut variadic = false;
    let parts = split_top_level(trimmed, ',');
    for (idx, part) in parts.iter().enumerate() {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if p == "..." {
            if idx + 1 != parts.len() {
                return Err("'...' must be the last parameter in a signature".to_owned());
            }
            variadic = true;
            continue;
        }
        let ty = parse_sig_type(p)?;
        if matches!(ty, SigType::Void) {
            return Err("void is not allowed as a parameter type".to_owned());
        }
        args.push(ty);
    }
    Ok((args, variadic))
}

/// Parses a `//@tachyon-field` type expression into a `StructFieldType`.
pub fn parse_field_type_expr(input: &str) -> Result<StructFieldType, String> {
    let mut s = input.trim();
    if s.is_empty() {
        return Err("empty //@tachyon-field type".to_owned());
    }

    // Peel trailing [N] dimensions right-to-left -> row-major FixedArray.
    let mut dims: Vec<u32> = Vec::new();
    while s.ends_with(']') {
        let Some(open) = s.rfind('[') else {
            return Err(format!("unmatched ']' in field type: '{input}'"));
        };
        let before = &s[..open];
        if before.matches('(').count() != before.matches(')').count()
            || before.matches('{').count() != before.matches('}').count()
        {
            break;
        }
        let dim_str = s[open + 1..s.len() - 1].trim();
        let n = dim_str
            .parse::<u32>()
            .map_err(|_| format!("invalid array dimension '[{dim_str}]' in '{input}'"))?;
        if n == 0 {
            return Err(format!("array dimension must be > 0 in '{input}'"));
        }
        dims.push(n);
        s = before.trim_end();
    }

    let base = parse_field_base_type(s)?;
    let mut ty = base;
    for dim in dims {
        ty = StructFieldType::FixedArray(Box::new(ty), dim);
    }
    Ok(ty)
}

fn parse_field_base_type(s: &str) -> Result<StructFieldType, String> {
    let s = s.trim();
    if let Some(scalar) = StructFieldType::parse_scalar_tag(s) {
        return Ok(scalar);
    }
    // Function pointer signature: `fn(...) -> ...` or `ret(...)`
    if s.starts_with("fn(") || (s.contains('(') && s.ends_with(')')) {
        let sig = parse_fn_sig(s)?;
        return Ok(StructFieldType::TypedFnPtr(Box::new(sig)));
    }
    // Typed pointer: `*T`, `&T`, `Ptr<T>`, `unsafe.Ptr<T>`
    if let Some(rest) = s.strip_prefix('*').or_else(|| s.strip_prefix('&')) {
        let inner = rest
            .trim()
            .strip_prefix("const")
            .map_or(rest.trim(), |r| r.trim());
        if inner == "void" || inner.is_empty() {
            return Ok(StructFieldType::Ptr);
        }
        return Ok(StructFieldType::TypedPtr(inner.to_owned()));
    }
    if let Some(inner) = s
        .strip_prefix("unsafe.Ptr<")
        .or_else(|| s.strip_prefix("Ptr<"))
        .and_then(|r| r.strip_suffix('>'))
    {
        let inner = inner.trim();
        if inner == "void" || inner.is_empty() {
            return Ok(StructFieldType::Ptr);
        }
        return Ok(StructFieldType::TypedPtr(inner.to_owned()));
    }
    if is_valid_ident(s) {
        return Ok(StructFieldType::Struct(s.to_owned()));
    }
    Err(format!("invalid //@tachyon-field type: '{s}'"))
}

/// Matches `//@tachyon <subcommand> ...` (preferred) or legacy `//@tachyon-<subcommand> ...`
/// (with optional space after `//`), returning the trimmed argument tail.
pub(crate) fn strip_tachyon_directive<'a>(line: &'a str, subcommand: &str) -> Option<&'a str> {
    let trimmed = line.trim();
    let after_slashes = trimmed.strip_prefix("//")?.trim_start();
    let after_at = after_slashes.strip_prefix("@tachyon")?;
    let rest = if let Some(r) = after_at.strip_prefix('-') {
        r.strip_prefix(subcommand)?
    } else if after_at.starts_with(char::is_whitespace) {
        after_at.trim_start().strip_prefix(subcommand)?
    } else {
        return None;
    };
    if rest.is_empty() || rest.starts_with(char::is_whitespace) {
        Some(rest.trim())
    } else {
        None
    }
}

fn parse_struct_directive(trivia: &str) -> Result<Option<StructRepr>, String> {
    let mut found = None;
    for line in trivia.lines() {
        let Some(rest) = strip_tachyon_directive(line, "struct") else {
            continue;
        };
        let repr = if rest.is_empty() {
            StructRepr::default()
        } else if rest.starts_with("repr(") {
            let (r, tail) = parse_repr_clause(rest)?;
            if !tail.trim().is_empty() {
                return Err(format!(
                    "unexpected trailing tokens in //@tachyon struct: '{tail}'"
                ));
            }
            r
        } else {
            return Err(format!("invalid //@tachyon struct option: '{rest}'"));
        };
        found = Some(repr);
    }
    Ok(found)
}

fn parse_field_directive(trivia: &str) -> Result<Option<(StructFieldType, Option<u32>)>, String> {
    for line in trivia.lines() {
        let Some(rest) = strip_tachyon_directive(line, "field") else {
            continue;
        };
        let (ty_part, explicit_align) = strip_trailing_align(rest)?;
        let fty = parse_field_type_expr(ty_part)?;
        return Ok(Some((fty, explicit_align)));
    }
    Ok(None)
}

fn infer_default_field_type(
    type_text: &str,
    known_structs: &HashSet<String>,
) -> Option<StructFieldType> {
    let t = type_text.trim();
    match t {
        "number" => Some(StructFieldType::F64),
        "boolean" => Some(StructFieldType::Bool),
        "bigint" => Some(StructFieldType::I64),
        _ => {
            if let Some(ft) = StructFieldType::parse_scalar_tag(t) {
                return Some(ft);
            }
            if let Some(inner) = t
                .strip_prefix("unsafe.Ptr<")
                .or_else(|| t.strip_prefix("Ptr<"))
                .and_then(|r| r.strip_suffix('>'))
            {
                let inner = inner.trim();
                return if inner.is_empty() || inner == "void" {
                    Some(StructFieldType::Ptr)
                } else {
                    Some(StructFieldType::TypedPtr(inner.to_owned()))
                };
            }
            if t.starts_with("unsafe.FnPtr<") || t.starts_with("FnPtr<") {
                return Some(StructFieldType::FnPtr);
            }
            if known_structs.contains(t) {
                return Some(StructFieldType::Struct(t.to_owned()));
            }
            // Function type annotation: `(a: number, b: boolean) => void`
            if t.starts_with('(')
                && let Some((params_str, rest)) = extract_paren_group(&t[1..]).ok()
                && let Some(ret_str) = rest.trim_start().strip_prefix("=>").map(str::trim)
            {
                let ret = infer_ts_sig_type(ret_str, known_structs)?;
                let mut args = Vec::new();
                for part in split_top_level(params_str, ',') {
                    let p = part.trim();
                    if p.is_empty() {
                        continue;
                    }
                    let ty_str = p.split_once(':').map_or(p, |(_, rhs)| rhs.trim());
                    let st = infer_ts_sig_type(ty_str, known_structs)?;
                    if matches!(st, SigType::Void) {
                        return None;
                    }
                    args.push(st);
                }
                return Some(StructFieldType::TypedFnPtr(Box::new(FnSigSpec {
                    ret,
                    args,
                    variadic: false,
                })));
            }
            None
        }
    }
}

fn infer_ts_sig_type(type_text: &str, known_structs: &HashSet<String>) -> Option<SigType> {
    let t = type_text.trim();
    match t {
        "void" => Some(SigType::Void),
        "number" => Some(SigType::F64),
        "boolean" => Some(SigType::Bool),
        "bigint" => Some(SigType::I64),
        "i8" => Some(SigType::I8),
        "u8" => Some(SigType::U8),
        "i16" => Some(SigType::I16),
        "u16" => Some(SigType::U16),
        "i32" => Some(SigType::I32),
        "u32" => Some(SigType::U32),
        "i64" => Some(SigType::I64),
        "u64" => Some(SigType::U64),
        "f32" => Some(SigType::F32),
        "f64" => Some(SigType::F64),
        "bool" => Some(SigType::Bool),
        "ptr" | "uintptr" | "Pointer" => Some(SigType::Ptr),
        _ if t.starts_with("unsafe.Ptr<") || t.starts_with("Ptr<") => {
            let inner = t
                .strip_prefix("unsafe.Ptr<")
                .or_else(|| t.strip_prefix("Ptr<"))
                .and_then(|r| r.strip_suffix('>'))?
                .trim();
            if inner.is_empty() || inner == "void" {
                Some(SigType::Ptr)
            } else {
                Some(SigType::TypedPtr(Box::new(infer_ts_sig_type(
                    inner,
                    known_structs,
                )?)))
            }
        }
        _ if known_structs.contains(t) => Some(SigType::NamedStruct(t.to_owned())),
        _ => None,
    }
}

struct PendingStruct {
    name: String,
    is_class: bool,
    repr: StructRepr,
    offset: usize,
    fields: Vec<(String, StructFieldType, Option<u32>, usize)>,
}

/// Scans top-level `interface` and `class` declarations in `file` for
/// `//@tachyon-struct` annotations and computes their LP64 C-ABI `StructLayout`s.
///
/// Validates POD-only field types, non-zero array bounds, and acyclic value embedding.
pub fn collect_struct_layouts_checked(
    source: &str,
    file: P<SourceFile>,
) -> Result<Vec<StructLayout>, StructLayoutError> {
    collect_struct_layouts_checked_with_external(source, file, &[])
}

/// Like `collect_struct_layouts_checked`, but also makes `external` struct layouts
/// (e.g. imported from other modules) visible for embedded fields and pointer targets.
pub fn collect_struct_layouts_checked_with_external(
    source: &str,
    file: P<SourceFile>,
    external: &[StructLayout],
) -> Result<Vec<StructLayout>, StructLayoutError> {
    // Pass 1: discover all annotated struct names so forward/out-of-order references
    // and self-referential `Ptr<Self>` fields resolve cleanly.
    let mut struct_decls = Vec::new();
    let mut known_names: HashSet<String> = external.iter().map(|s| s.name.clone()).collect();
    for &stmt in file.statements().nodes() {
        let is_class = match stmt.kind() {
            K::InterfaceDeclaration => false,
            K::ClassDeclaration => true,
            _ => continue,
        };
        let raw_pos = stmt.pos().source_offset().unwrap_or(0) as usize;
        let start = tsrs_scanner::skip_trivia(source, raw_pos as u32) as usize;
        let trivia = source.get(raw_pos..start).unwrap_or("");
        let repr = parse_struct_directive(trivia).map_err(|message| StructLayoutError {
            message,
            offset: start,
        })?;
        let Some(repr) = repr else {
            continue;
        };
        let Some(name_node) = stmt.name() else {
            continue;
        };
        let name = name_node.text().to_owned();
        known_names.insert(name.clone());
        struct_decls.push((stmt, name, is_class, repr, start));
    }

    if struct_decls.is_empty() {
        return Ok(Vec::new());
    }

    // Pass 2: parse member directives and infer types.
    let mut pending = Vec::with_capacity(struct_decls.len());
    for (stmt, name, is_class, repr, decl_start) in struct_decls {
        let mut fields = Vec::new();
        for &member in stmt.members() {
            let is_field = matches!(member.kind(), K::PropertySignature | K::PropertyDeclaration);
            if !is_field {
                continue;
            }
            // Skip static class properties — they do not belong to instance C-ABI memory.
            if member.kind() == K::PropertyDeclaration
                && member
                    .modifier_flags()
                    .contains(tsrs_ast::ModifierFlags::Static)
            {
                continue;
            }
            let m_pos = member.pos().source_offset().unwrap_or(0) as usize;
            let m_start = tsrs_scanner::skip_trivia(source, m_pos as u32) as usize;
            let m_trivia = source.get(m_pos..m_start).unwrap_or("");
            let Some(m_name_node) = member.name() else {
                return Err(StructLayoutError {
                    message: format!("unnamed field in //@tachyon-struct {name}"),
                    offset: m_start,
                });
            };
            let fname = m_name_node.text().to_owned();

            let (fty, field_align_override) = if let Some(parsed) = parse_field_directive(m_trivia)
                .map_err(|message| StructLayoutError {
                    message: format!("in {name}.{fname}: {message}"),
                    offset: m_start,
                })? {
                parsed
            } else {
                let ty_str = if let Some(tn) = member.type_node() {
                    let ts =
                        tsrs_scanner::skip_trivia(source, tn.pos().source_offset().unwrap_or(0))
                            as usize;
                    let te = tn.end().source_offset().unwrap_or(0) as usize;
                    source.get(ts..te).unwrap_or("").trim()
                } else {
                    let m_end = member.end().source_offset().unwrap_or(0) as usize;
                    let member_src = source.get(m_start..m_end).unwrap_or("");
                    member_src
                        .split_once(':')
                        .map(|(_, rhs)| {
                            rhs.split('=')
                                .next()
                                .unwrap_or(rhs)
                                .trim()
                                .trim_end_matches(';')
                                .trim()
                        })
                        .unwrap_or("")
                };
                let Some(inferred) = infer_default_field_type(ty_str, &known_names) else {
                    return Err(StructLayoutError {
                        message: format!(
                            "disallowed or unannotated field type '{ty_str}' in //@tachyon-struct {name}.{fname}; only POD types, fixed arrays, pointers, or nested //@tachyon-struct are allowed"
                        ),
                        offset: m_start,
                    });
                };
                (inferred, None)
            };

            fields.push((fname, fty, field_align_override, m_start));
        }
        pending.push(PendingStruct {
            name,
            is_class,
            repr,
            offset: decl_start,
            fields,
        });
    }

    // Pass 3: topological resolution with cycle detection.
    let pending_map: HashMap<String, usize> = pending
        .iter()
        .enumerate()
        .map(|(i, p)| (p.name.clone(), i))
        .collect();
    let mut resolved: HashMap<String, StructLayout> = external
        .iter()
        .map(|s| (s.name.clone(), s.clone()))
        .collect();
    let mut visiting: HashSet<String> = HashSet::new();

    fn resolve_one(
        idx: usize,
        pending: &[PendingStruct],
        pending_map: &HashMap<String, usize>,
        resolved: &mut HashMap<String, StructLayout>,
        visiting: &mut HashSet<String>,
    ) -> Result<(), StructLayoutError> {
        let p = &pending[idx];
        if resolved.contains_key(&p.name) {
            return Ok(());
        }
        if !visiting.insert(p.name.clone()) {
            return Err(StructLayoutError {
                message: format!(
                    "cyclic value embedding detected in //@tachyon-struct '{}'",
                    p.name
                ),
                offset: p.offset,
            });
        }

        // Resolve embedded struct dependencies first.
        for (fname, fty, _, foff) in &p.fields {
            let mut deps = Vec::new();
            fty.collect_embedded_structs(&mut deps);
            for dep in deps {
                if resolved.contains_key(&dep) {
                    continue;
                }
                let Some(&dep_idx) = pending_map.get(&dep) else {
                    return Err(StructLayoutError {
                        message: format!(
                            "unknown //@tachyon-struct '{dep}' referenced by {}.{}",
                            p.name, fname
                        ),
                        offset: *foff,
                    });
                };
                resolve_one(dep_idx, pending, pending_map, resolved, visiting)?;
            }
        }

        let mut fields = Vec::with_capacity(p.fields.len());
        let mut cur_offset = 0u32;
        let mut max_align = 1u32;
        for (fname, fty, field_align_override, foff) in &p.fields {
            let Some((fsize, natural_align)) = fty.size_align(resolved) else {
                return Err(StructLayoutError {
                    message: format!("failed to compute layout for field {}.{}", p.name, fname),
                    offset: *foff,
                });
            };
            let effective_align = if p.repr.packed {
                1
            } else {
                natural_align.max(field_align_override.unwrap_or(1))
            };
            cur_offset =
                align_up(cur_offset, effective_align).ok_or_else(|| StructLayoutError {
                    message: format!("struct layout offset overflow in {}", p.name),
                    offset: *foff,
                })?;
            max_align = max_align.max(effective_align);
            fields.push(StructFieldLayout {
                name: fname.clone(),
                ty: fty.clone(),
                offset: cur_offset,
                size: fsize,
                align: effective_align,
            });
            cur_offset = cur_offset
                .checked_add(fsize)
                .ok_or_else(|| StructLayoutError {
                    message: format!("struct layout size overflow in {}", p.name),
                    offset: *foff,
                })?;
        }

        let struct_align = if p.repr.packed {
            p.repr.explicit_align.unwrap_or(1)
        } else {
            max_align.max(p.repr.explicit_align.unwrap_or(1))
        };
        let total_size = align_up(cur_offset, struct_align).ok_or_else(|| StructLayoutError {
            message: format!("struct layout tail padding overflow in {}", p.name),
            offset: p.offset,
        })?;

        visiting.remove(&p.name);
        resolved.insert(
            p.name.clone(),
            StructLayout {
                name: p.name.clone(),
                is_class: p.is_class,
                repr: p.repr,
                size: total_size,
                align: struct_align,
                fields,
            },
        );
        Ok(())
    }

    for i in 0..pending.len() {
        resolve_one(i, &pending, &pending_map, &mut resolved, &mut visiting)?;
    }

    // Return in original declaration order.
    let layouts = pending
        .into_iter()
        .filter_map(|p| resolved.remove(&p.name))
        .collect();
    Ok(layouts)
}

/// Backwards-compatible wrapper returning `Vec<StructLayout>` (empty on error).
pub fn collect_struct_layouts(source: &str, file: P<SourceFile>) -> Vec<StructLayout> {
    collect_struct_layouts_checked(source, file).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ParseGoal, SourceKind, lower};

    #[test]
    fn parses_repr_nested_multidim_class_and_fnptr() {
        let src = r#"
import * as unsafe from "tachyon:unsafe";

//@tachyon-struct
interface Vec3 {
    x: number;
    y: number;
    z: number;
}

//@tachyon-struct repr(packed)
interface LayoutPacked {
    //@tachyon-field u8
    tag: number;
    //@tachyon-field i32
    val: number;
    //@tachyon-field u16
    flags: number;
    //@tachyon-field f64
    weight: number;
}

//@tachyon-struct repr(C, align(64))
class RigidBody {
    pos: Vec3;
    //@tachyon-field f64[3][3]
    inertia: number[][];
    //@tachyon-field i32[4] align(16)
    tags: number[];
    //@tachyon-field i32
    id: number = 0;
    next: unsafe.Ptr<RigidBody> = unsafe.NULL;
    //@tachyon-field fn(*RigidBody, f64) -> i32
    step: (self: RigidBody, dt: number) => number;
}

//@tachyon-struct
interface MeshPatch {
    //@tachyon-field Vec3[2][3]
    verts: Vec3[][];
    //@tachyon-field u32
    count: number;
}

const sz = unsafe.sizeof<RigidBody>();
const p = unsafe.alloc<RigidBody>();
"#;
        let out = lower("test.ts", src, SourceKind::TypeScript, ParseGoal::Script)
            .expect("lower valid tachyon-struct");
        let layouts = &out.metadata.struct_layouts;
        assert_eq!(layouts.len(), 4);

        // Vec3: 24 bytes, align 8
        assert_eq!(layouts[0].size, 24);
        assert_eq!(layouts[0].align, 8);
        assert!(!layouts[0].is_class);

        // LayoutPacked: 1 + 4 + 2 + 8 = 15 bytes, align 1
        assert_eq!(layouts[1].size, 15);
        assert_eq!(layouts[1].align, 1);
        assert_eq!(layouts[1].field("val").unwrap().offset, 1);
        assert_eq!(layouts[1].field("flags").unwrap().offset, 5);
        assert_eq!(layouts[1].field("weight").unwrap().offset, 7);

        // RigidBody (class):
        // pos: 0..24 (align 8)
        // inertia f64[3][3]: 24..96 (72 bytes, align 8)
        // tags i32[4] align(16): 96..112 (16 bytes, align 16)
        // id i32: 112..116
        // next ptr: 120..128
        // step fn: 128..136
        // aligned(64) -> total 192
        let rb = &layouts[2];
        assert!(rb.is_class);
        assert_eq!(rb.align, 64);
        assert_eq!(rb.size, 192);
        assert_eq!(rb.field("pos").unwrap().offset, 0);
        assert_eq!(rb.field("inertia").unwrap().offset, 24);
        assert_eq!(rb.field("inertia").unwrap().size, 72);
        assert_eq!(rb.field("tags").unwrap().offset, 96);
        assert_eq!(rb.field("id").unwrap().offset, 112);
        assert_eq!(rb.field("next").unwrap().offset, 120);
        assert_eq!(rb.field("step").unwrap().offset, 128);

        // MeshPatch: Vec3[2][3] = 2*3*24 = 144 bytes, count at 144..148, tail pad -> 152
        let mp = &layouts[3];
        assert_eq!(mp.size, 152);
        assert_eq!(mp.align, 8);
        assert_eq!(mp.field("verts").unwrap().size, 144);
        assert_eq!(mp.field("count").unwrap().offset, 144);

        // Emitted JS rewrites import * as unsafe from "tachyon:unsafe" and class RigidBody
        assert!(out.code.contains("const unsafe = tachyonUnsafe;"));
        assert!(out.code.contains("function RigidBody("));
        assert!(out.code.contains("const sz = 192;"));
    }

    #[test]
    fn rejects_cyclic_struct_and_managed_fields() {
        let cyclic = r#"
//@tachyon-struct
interface A { b: B; }
//@tachyon-struct
interface B { a: A; }
"#;
        let err = lower("cyc.ts", cyclic, SourceKind::TypeScript, ParseGoal::Script)
            .expect_err("must reject cyclic embedding");
        assert!(err.message.contains("cyclic"), "got: {}", err.message);

        let managed = r#"
//@tachyon-struct
interface Bad { name: string; }
"#;
        let err2 = lower("bad.ts", managed, SourceKind::TypeScript, ParseGoal::Script)
            .expect_err("must reject string field");
        assert!(err2.message.contains("disallowed"), "got: {}", err2.message);
    }

    #[test]
    fn parses_dynamic_fn_sig_dsl_with_repr_and_align() {
        let s1 = parse_fn_sig("i32(*RigidBody, &u32, Ptr<f64>, ...)").unwrap();
        assert!(s1.variadic);
        assert_eq!(s1.ret, SigType::I32);
        assert_eq!(s1.args.len(), 3);

        let s2 =
            parse_fn_sig("fn(repr(packed){u8, i32}, {u8, i32 align(8)}) -> {f64, f64}").unwrap();
        assert!(!s2.variadic);
        assert_eq!(s2.args.len(), 2);
        match &s2.args[0] {
            SigType::AnonStruct { repr, fields } => {
                assert!(repr.packed);
                assert_eq!(fields.len(), 2);
            }
            other => panic!("expected AnonStruct, got {other:?}"),
        }
        match &s2.args[1] {
            SigType::AnonStruct { repr, fields } => {
                assert!(!repr.packed);
                assert_eq!(fields[1].1, Some(8));
            }
            other => panic!("expected AnonStruct, got {other:?}"),
        }
    }

    #[test]
    fn parses_space_separated_tachyon_directives_and_legacy_aliases() {
        let src = r#"
import * as unsafe from "tachyon:unsafe";

//@tachyon struct
interface Vec3Space {
    //@tachyon field f32
    x: number;
    // @tachyon field f32
    y: number;
    //@tachyon field f32
    z: number;
}

// @tachyon struct repr(C, align(16))
class ParticleSpace {
    pos: Vec3Space;
    //@tachyon field u32
    id: number = 0;
}

//@tachyon-struct repr(packed)
interface LegacyPacked {
    //@tachyon-field u8
    tag: number;
    //@tachyon field i32
    val: number;
}

//@tachyon structnotreal
interface Ignored {
    a: string;
}
"#;
        let out = lower("space.ts", src, SourceKind::TypeScript, ParseGoal::Script)
            .expect("lower space-separated directives");
        let layouts = &out.metadata.struct_layouts;
        assert_eq!(layouts.len(), 3);

        assert_eq!(layouts[0].name, "Vec3Space");
        assert_eq!(layouts[0].size, 12);
        assert_eq!(layouts[0].align, 4);

        assert_eq!(layouts[1].name, "ParticleSpace");
        assert!(layouts[1].is_class);
        assert_eq!(layouts[1].size, 16);
        assert_eq!(layouts[1].align, 16);
        assert_eq!(layouts[1].field("id").unwrap().offset, 12);

        assert_eq!(layouts[2].name, "LegacyPacked");
        assert_eq!(layouts[2].size, 5);
        assert_eq!(layouts[2].align, 1);
        assert_eq!(layouts[2].field("val").unwrap().offset, 1);
    }
}
