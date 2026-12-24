//! `//@tachyon-struct` and `//@tachyon-field` C-ABI POD struct layout parser.
//!
//! Parses leading comment directives attached to TypeScript `interface` declarations
//! and their property signatures, computing deterministic C-ABI `size`, `align`,
//! and per-field `offset` values shared identically between the interpreter
//! (`__tachyon_unsafe`) and the AOT backend.

use std::collections::HashMap;

use tsrs_ast::{Kind as K, Node, SourceFile};
use tsrs_core::P;

/// POD scalar or nested-struct field type allowed inside a `//@tachyon-struct`.
///
/// Managed JS values (`JsVal`, strings, JS objects) are intentionally disallowed so
/// non-moving precise GC never has to scan raw-pointer-casted structs.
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
    Struct(String),
}

impl StructFieldType {
    #[must_use]
    pub fn parse_tag(tag: &str) -> Option<Self> {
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
            _ => None,
        }
    }

    #[must_use]
    pub fn tag_name(&self) -> &str {
        match self {
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::I16 => "i16",
            Self::U16 => "u16",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::I64 => "i64",
            Self::U64 => "u64",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Bool => "bool",
            Self::Ptr => "ptr",
            Self::Struct(name) => name.as_str(),
        }
    }

    /// Size and natural alignment on LP64 / 64-bit C ABI targets (pointer = 8 bytes).
    #[must_use]
    pub fn size_align(&self, resolved: &HashMap<String, StructLayout>) -> Option<(u32, u32)> {
        match self {
            Self::I8 | Self::U8 | Self::Bool => Some((1, 1)),
            Self::I16 | Self::U16 => Some((2, 2)),
            Self::I32 | Self::U32 | Self::F32 => Some((4, 4)),
            Self::I64 | Self::U64 | Self::F64 | Self::Ptr => Some((8, 8)),
            Self::Struct(name) => resolved.get(name).map(|l| (l.size, l.align)),
        }
    }
}

/// Representation options from `//@tachyon-struct repr(...)`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StructRepr {
    pub packed: bool,
    pub explicit_align: Option<u32>,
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

fn parse_struct_directive(trivia: &str) -> Option<StructRepr> {
    let mut found = None;
    for line in trivia.lines() {
        let trimmed = line.trim();
        let rest = if let Some(r) = trimmed.strip_prefix("//@tachyon-struct") {
            r.trim()
        } else if let Some(r) = trimmed.strip_prefix("// @tachyon-struct") {
            r.trim()
        } else {
            continue;
        };
        let mut repr = StructRepr::default();
        if let Some(inner) = rest.strip_prefix("repr(").and_then(|s| s.strip_suffix(')')) {
            for part in inner.split(',') {
                let p = part.trim();
                if p == "packed" {
                    repr.packed = true;
                } else if let Some(a) = p.strip_prefix("align(").and_then(|s| s.strip_suffix(')'))
                    && let Ok(n) = a.trim().parse::<u32>()
                    && n.is_power_of_two()
                {
                    repr.explicit_align = Some(n);
                }
            }
        }
        found = Some(repr);
    }
    found
}

fn parse_field_directive(trivia: &str) -> Option<(StructFieldType, Option<u32>)> {
    for line in trivia.lines() {
        let trimmed = line.trim();
        let rest = if let Some(r) = trimmed.strip_prefix("//@tachyon-field") {
            r.trim()
        } else if let Some(r) = trimmed.strip_prefix("// @tachyon-field") {
            r.trim()
        } else {
            continue;
        };
        let mut ty_tok = None;
        let mut explicit_align = None;
        for part in rest.split(|c: char| c.is_whitespace() || c == ',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            if let Some(a) = p.strip_prefix("align(").and_then(|s| s.strip_suffix(')'))
                && let Ok(n) = a.trim().parse::<u32>()
                && n.is_power_of_two()
            {
                explicit_align = Some(n);
            } else if ty_tok.is_none() {
                ty_tok = Some(p);
            }
        }
        if let Some(t) = ty_tok {
            let fty = StructFieldType::parse_tag(t)
                .unwrap_or_else(|| StructFieldType::Struct(t.to_owned()));
            return Some((fty, explicit_align));
        }
    }
    None
}

fn infer_default_field_type(type_text: &str, resolved: &HashMap<String, StructLayout>) -> Option<StructFieldType> {
    let t = type_text.trim();
    match t {
        "number" => Some(StructFieldType::F64),
        "boolean" => Some(StructFieldType::Bool),
        "bigint" => Some(StructFieldType::I64),
        _ => {
            if let Some(ft) = StructFieldType::parse_tag(t) {
                Some(ft)
            } else if resolved.contains_key(t) {
                Some(StructFieldType::Struct(t.to_owned()))
            } else {
                None
            }
        }
    }
}

/// Scans top-level `interface` declarations in `file` for `//@tachyon-struct` annotations
/// and computes their C-ABI `StructLayout`s in declaration order.
pub fn collect_struct_layouts(source: &str, file: P<SourceFile>) -> Vec<StructLayout> {
    let mut layouts = Vec::new();
    let mut by_name: HashMap<String, StructLayout> = HashMap::new();

    for &stmt in file.statements().nodes() {
        if stmt.kind() != K::InterfaceDeclaration {
            continue;
        }
        let raw_pos = stmt.pos().source_offset().unwrap_or(0) as usize;
        let start = tsrs_scanner::skip_trivia(source, raw_pos as u32) as usize;
        let trivia = source.get(raw_pos..start).unwrap_or("");
        let Some(repr) = parse_struct_directive(trivia) else {
            continue;
        };
        let Some(name_node) = stmt.name() else {
            continue;
        };
        let name = name_node.text().to_owned();
        let members = stmt.members();
        let mut fields = Vec::new();
        let mut cur_offset = 0u32;
        let mut max_align = 1u32;
        let mut valid = true;

        for &member in members {
            if member.kind() != K::PropertySignature {
                continue;
            }
            let m_pos = member.pos().source_offset().unwrap_or(0) as usize;
            let m_start = tsrs_scanner::skip_trivia(source, m_pos as u32) as usize;
            let m_trivia = source.get(m_pos..m_start).unwrap_or("");
            let Some(m_name_node) = member.name() else {
                valid = false;
                break;
            };
            let fname = m_name_node.text().to_owned();

            let (fty, field_align_override) = if let Some(parsed) = parse_field_directive(m_trivia) {
                parsed
            } else {
                let m_end = member.end().source_offset().unwrap_or(0) as usize;
                let member_src = source.get(m_start..m_end).unwrap_or("");
                let ty_str = member_src
                    .split_once(':')
                    .map(|(_, rhs)| rhs.trim().trim_end_matches(';').trim())
                    .unwrap_or("");
                let Some(inferred) = infer_default_field_type(ty_str, &by_name) else {
                    valid = false;
                    break;
                };
                (inferred, None)
            };

            let Some((fsize, natural_align)) = fty.size_align(&by_name) else {
                valid = false;
                break;
            };
            let effective_align = if repr.packed {
                1
            } else {
                natural_align.max(field_align_override.unwrap_or(1))
            };
            cur_offset = align_up(cur_offset, effective_align);
            max_align = max_align.max(effective_align);
            fields.push(StructFieldLayout {
                name: fname,
                ty: fty,
                offset: cur_offset,
                size: fsize,
                align: effective_align,
            });
            cur_offset += fsize;
        }

        if !valid {
            continue;
        }
        let struct_align = if repr.packed {
            repr.explicit_align.unwrap_or(1)
        } else {
            max_align.max(repr.explicit_align.unwrap_or(1))
        };
        let total_size = align_up(cur_offset, struct_align);
        let layout = StructLayout {
            name: name.clone(),
            repr,
            size: total_size,
            align: struct_align,
            fields,
        };
        by_name.insert(name, layout.clone());
        layouts.push(layout);
    }

    layouts
}
