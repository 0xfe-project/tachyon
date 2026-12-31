//! Linkerless `Tachyon Image v1` serializer for NJVM `CompiledArtifact`.
//!
//! Converts NJVM's `CompiledArtifact` directly into a compact, self-contained
//! binary image appended to `tachyon-stub` (zero `clang`/`cc`/`ld` invocation).
//!
//! Layout of `Tachyon Image v1` (little-endian):
//! - `magic[8]` = `b"TACHIMG1"`
//! - `version: u32` = 1
//! - `arch: u32` (1 = x86_64, 2 = aarch64)
//! - `text_size: u32`, `rodata_size: u32`, `data_size: u32`, `bss_size: u32`
//! - `entry_offset: u32` (byte offset of `main` inside `.text`)
//! - `num_externs: u32`
//! - `num_relocs: u32`
//! - `text[text_size]` (raw machine code; internal relocs already resolved)
//! - `rodata[rodata_size]`
//! - `data[data_size]`
//! - `extern_names`: `num_externs` entries of `(name_len: u16, utf8 bytes)`
//! - `relocs`: `num_relocs` entries of `(section: u8, kind: u8, reserved: u16, offset: u32, target_kind: u8, pad[3], target_index: u32, addend: i64)` (24 bytes each)
//!   - `section`: 0=Text, 1=Rodata, 2=Data
//!   - `kind`: 1=Abs64, 2=X64CallRel32, 3=X64PcRel32, 4=X64GotPcRel32
//!   - `target_kind`: 0=SectionOffset (target_index = section_idx, addend = offset + reloc.addend), 1=ExternSymbol (target_index = extern_idx)
//!
//! Appended at EOF of `tachyon-stub`:
//! - `image_bytes`
//! - `trailer[16]`: `image_len: u64` + `b"TACHEND1"`

use std::collections::HashMap;

use codegen_core::{CompiledArtifact, RelocKind, RelocTarget, SectionId, SectionKind, TargetArch};

pub const IMAGE_MAGIC: &[u8; 8] = b"TACHIMG1";
pub const TRAILER_MAGIC: &[u8; 8] = b"TACHEND1";
pub const IMAGE_VERSION: u32 = 1;

pub const ARCH_X86_64: u32 = 1;
pub const ARCH_AARCH64: u32 = 2;

pub const SEC_TEXT: u8 = 0;
pub const SEC_RODATA: u8 = 1;
pub const SEC_DATA: u8 = 2;
pub const SEC_BSS: u8 = 3;

pub const RELOC_ABS64: u8 = 1;
pub const RELOC_X64_CALL_REL32: u8 = 2;
pub const RELOC_X64_PCREL32: u8 = 3;
pub const RELOC_X64_GOT_PCREL32: u8 = 4;

pub const TARGET_SECTION: u8 = 0;
pub const TARGET_EXTERN: u8 = 1;

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn align_up(v: usize, align: usize) -> usize {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

/// Serializes a `CompiledArtifact` into `Tachyon Image v1` bytes.
pub fn emit_tachyon_image(artifact: &CompiledArtifact) -> Result<Vec<u8>, String> {
    let obj = &artifact.object;
    let arch = match obj.target.arch {
        TargetArch::X86_64 => ARCH_X86_64,
        TargetArch::AArch64 => ARCH_AARCH64,
        other => return Err(format!("unsupported arch for Tachyon Image: {other:?}")),
    };

    // Merge sections by SectionKind into 4 flat buffers: Text, Rodata, Data, Bss.
    let mut text = Vec::<u8>::new();
    let mut rodata = Vec::<u8>::new();
    let mut data = Vec::<u8>::new();
    let mut bss_size: usize = 0;

    // Map each NJVM SectionId -> (flat_sec_idx, base_offset_within_flat_sec)
    let mut sec_map: HashMap<SectionId, (u8, usize)> = HashMap::new();
    for sec in &obj.sections {
        let align = (sec.align as usize).max(1);
        match sec.kind {
            SectionKind::Text => {
                let off = align_up(text.len(), align.max(16));
                text.resize(off, 0xCC);
                text.extend_from_slice(&sec.bytes);
                sec_map.insert(sec.id, (SEC_TEXT, off));
            }
            SectionKind::Rodata => {
                let off = align_up(rodata.len(), align);
                rodata.resize(off, 0);
                rodata.extend_from_slice(&sec.bytes);
                sec_map.insert(sec.id, (SEC_RODATA, off));
            }
            SectionKind::Data => {
                let off = align_up(data.len(), align);
                data.resize(off, 0);
                data.extend_from_slice(&sec.bytes);
                sec_map.insert(sec.id, (SEC_DATA, off));
            }
            SectionKind::Bss => {
                let off = align_up(bss_size, align);
                bss_size = off + sec.bss_size as usize;
                sec_map.insert(sec.id, (SEC_BSS, off));
            }
            SectionKind::TlsData | SectionKind::TlsBss => {
                return Err("TLS sections are not supported in Tachyon Image v1".to_owned());
            }
        }
    }

    // Build SymbolId -> (flat_sec_idx, flat_offset) and locate `main`.
    let mut sym_map: HashMap<codegen_core::SymbolId, (u8, u64)> = HashMap::new();
    let mut entry_offset: Option<u32> = None;
    for sym in &obj.symbols {
        let &(fsec, base) = sec_map.get(&sym.section).ok_or_else(|| {
            format!(
                "symbol {} references unknown section {:?}",
                sym.name, sym.section
            )
        })?;
        let flat_off = base as u64 + sym.offset;
        sym_map.insert(sym.id, (fsec, flat_off));
        if sym.name == "main" && fsec == SEC_TEXT {
            entry_offset = Some(flat_off as u32);
        }
    }
    let entry_offset =
        entry_offset.ok_or_else(|| "Tachyon Image requires exported `main` symbol".to_owned())?;

    // Collect extern symbols (strip leading underscore if any on macOS).
    let mut ext_names: Vec<String> = Vec::with_capacity(obj.extern_symbols.len());
    let mut ext_id_map: HashMap<codegen_core::ExternSymbolId, u32> = HashMap::new();
    for ext in &obj.extern_symbols {
        let idx = ext_names.len() as u32;
        ext_names.push(ext.name.clone());
        ext_id_map.insert(ext.id, idx);
    }

    // Convert relocations; resolve intra-Text PC-relative relocs right now!
    struct EncodedReloc {
        section: u8,
        kind: u8,
        offset: u32,
        target_kind: u8,
        target_index: u32,
        addend: i64,
    }
    let mut relocs = Vec::<EncodedReloc>::new();

    for r in &obj.relocations {
        let &(src_sec, src_base) = sec_map
            .get(&r.section)
            .ok_or_else(|| format!("reloc references unknown section {:?}", r.section))?;
        let src_off = src_base as u64 + r.offset;

        let rkind = match r.kind {
            RelocKind::Abs64 => RELOC_ABS64,
            RelocKind::X64CallRel32 => RELOC_X64_CALL_REL32,
            RelocKind::X64PcRel32 => RELOC_X64_PCREL32,
            RelocKind::X64GotPcRel32 => RELOC_X64_GOT_PCREL32,
            other => {
                return Err(format!(
                    "unsupported reloc kind in Tachyon Image: {other:?}"
                ));
            }
        };

        match r.target {
            RelocTarget::LocalSymbol(sid) => {
                let &(tsec, toff) = sym_map
                    .get(&sid)
                    .ok_or_else(|| format!("reloc references unknown local symbol {:?}", sid))?;
                // Intra-Text PC-relative call/lea can be resolved statically right now!
                if src_sec == SEC_TEXT
                    && tsec == SEC_TEXT
                    && matches!(rkind, RELOC_X64_CALL_REL32 | RELOC_X64_PCREL32)
                {
                    let disp = (toff as i64) + r.addend - (src_off as i64);
                    let disp32 = i32::try_from(disp)
                        .map_err(|_| format!("intra-text rel32 overflow: {disp}"))?;
                    let pos = src_off as usize;
                    text[pos..pos + 4].copy_from_slice(&disp32.to_le_bytes());
                } else {
                    relocs.push(EncodedReloc {
                        section: src_sec,
                        kind: rkind,
                        offset: src_off as u32,
                        target_kind: TARGET_SECTION,
                        target_index: u32::from(tsec),
                        addend: (toff as i64) + r.addend,
                    });
                }
            }
            RelocTarget::SectionOffset { section, offset } => {
                let &(tsec, tbase) = sec_map.get(&section).ok_or_else(|| {
                    format!("reloc references unknown target section {:?}", section)
                })?;
                let toff = tbase as u64 + offset;
                if src_sec == SEC_TEXT
                    && tsec == SEC_TEXT
                    && matches!(rkind, RELOC_X64_CALL_REL32 | RELOC_X64_PCREL32)
                {
                    let disp = (toff as i64) + r.addend - (src_off as i64);
                    let disp32 = i32::try_from(disp)
                        .map_err(|_| format!("intra-text rel32 overflow: {disp}"))?;
                    let pos = src_off as usize;
                    text[pos..pos + 4].copy_from_slice(&disp32.to_le_bytes());
                } else {
                    relocs.push(EncodedReloc {
                        section: src_sec,
                        kind: rkind,
                        offset: src_off as u32,
                        target_kind: TARGET_SECTION,
                        target_index: u32::from(tsec),
                        addend: (toff as i64) + r.addend,
                    });
                }
            }
            RelocTarget::ExternSymbol(eid) => {
                let ext_idx = *ext_id_map
                    .get(&eid)
                    .ok_or_else(|| format!("reloc references unknown extern symbol {:?}", eid))?;
                relocs.push(EncodedReloc {
                    section: src_sec,
                    kind: rkind,
                    offset: src_off as u32,
                    target_kind: TARGET_EXTERN,
                    target_index: ext_idx,
                    addend: r.addend,
                });
            }
        }
    }

    let mut out =
        Vec::with_capacity(64 + text.len() + rodata.len() + data.len() + relocs.len() * 24);
    out.extend_from_slice(IMAGE_MAGIC);
    push_u32(&mut out, IMAGE_VERSION);
    push_u32(&mut out, arch);
    push_u32(&mut out, text.len() as u32);
    push_u32(&mut out, rodata.len() as u32);
    push_u32(&mut out, data.len() as u32);
    push_u32(&mut out, bss_size as u32);
    push_u32(&mut out, entry_offset);
    push_u32(&mut out, ext_names.len() as u32);
    push_u32(&mut out, relocs.len() as u32);
    out.extend_from_slice(&text);
    out.extend_from_slice(&rodata);
    out.extend_from_slice(&data);
    for name in &ext_names {
        let b = name.as_bytes();
        push_u16(&mut out, b.len() as u16);
        out.extend_from_slice(b);
    }
    for r in &relocs {
        out.push(r.section);
        out.push(r.kind);
        push_u16(&mut out, 0);
        push_u32(&mut out, r.offset);
        out.push(r.target_kind);
        out.extend_from_slice(&[0u8; 3]);
        push_u32(&mut out, r.target_index);
        push_i64(&mut out, r.addend);
    }
    Ok(out)
}

/// Packs `stub_bytes` + `image_bytes` + 16-byte EOF trailer into a standalone executable.
pub fn pack_standalone_executable(stub_bytes: &[u8], image_bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(stub_bytes.len() + image_bytes.len() + 16);
    out.extend_from_slice(stub_bytes);
    out.extend_from_slice(image_bytes);
    push_u64(&mut out, image_bytes.len() as u64);
    out.extend_from_slice(TRAILER_MAGIC);
    out
}
