#![allow(unsafe_code)]

//! Prebuilt linkerless AOT runtime host template (tachyon-stub).
//!
//! tachyonc appends a Tachyon Image v1 + 16-byte EOF trailer directly to a
//! copy of this binary — zero clang/cc/ld invocation required.

use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::process::ExitCode;

const IMAGE_MAGIC: &[u8; 8] = b"TACHIMG1";
const TRAILER_MAGIC: &[u8; 8] = b"TACHEND1";

const RELOC_ABS64: u8 = 1;
const RELOC_X64_CALL_REL32: u8 = 2;
const RELOC_X64_PCREL32: u8 = 3;
const RELOC_X64_GOT_PCREL32: u8 = 4;

const TARGET_SECTION: u8 = 0;
const TARGET_EXTERN: u8 = 1;

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const PROT_EXEC: i32 = 4;
const MAP_PRIVATE: i32 = 0x02;
const MAP_ANONYMOUS: i32 = 0x20;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut c_void;
    fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
    fn memset(s: *mut c_void, c: i32, n: usize) -> *mut c_void;
    fn memmove(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void;
    fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void;
}

fn resolve_extern_symbol(name: &str) -> Option<usize> {
    let addr = match name {
        "tachyon_root_mark" => tachyon_abi::tachyon_root_mark as *const c_void as usize,
        "tachyon_root_push" => tachyon_abi::tachyon_root_push as *const c_void as usize,
        "tachyon_root_truncate" => tachyon_abi::tachyon_root_truncate as *const c_void as usize,
        "tachyon_gc_collect" => tachyon_abi::tachyon_gc_collect as *const c_void as usize,
        "tachyon_throw" => tachyon_abi::tachyon_throw as *const c_void as usize,
        "tachyon_has_exception" => tachyon_abi::tachyon_has_exception as *const c_void as usize,
        "tachyon_take_exception" => tachyon_abi::tachyon_take_exception as *const c_void as usize,
        "tachyon_val_from_f64" => tachyon_abi::tachyon_val_from_f64 as *const c_void as usize,
        "tachyon_val_from_i32" => tachyon_abi::tachyon_val_from_i32 as *const c_void as usize,
        "tachyon_val_as_f64" => tachyon_abi::tachyon_val_as_f64 as *const c_void as usize,
        "tachyon_const_string" => tachyon_abi::tachyon_const_string as *const c_void as usize,
        "tachyon_new_string" => tachyon_abi::tachyon_new_string as *const c_void as usize,
        "tachyon_get_global" => tachyon_abi::tachyon_get_global as *const c_void as usize,
        "tachyon_set_global" => tachyon_abi::tachyon_set_global as *const c_void as usize,
        "tachyon_new_object_lit" => tachyon_abi::tachyon_new_object_lit as *const c_void as usize,
        "tachyon_new_object_lit_cached" => tachyon_abi::tachyon_new_object_lit_cached as *const c_void as usize,
        "tachyon_get_prop" => tachyon_abi::tachyon_get_prop as *const c_void as usize,
        "tachyon_set_prop" => tachyon_abi::tachyon_set_prop as *const c_void as usize,
        "tachyon_prop_ic_get" => tachyon_abi::tachyon_prop_ic_get as *const c_void as usize,
        "tachyon_prop_ic_set" => tachyon_abi::tachyon_prop_ic_set as *const c_void as usize,
        "tachyon_obj_shape" => tachyon_abi::tachyon_obj_shape as *const c_void as usize,
        "tachyon_obj_slot_get" => tachyon_abi::tachyon_obj_slot_get as *const c_void as usize,
        "tachyon_obj_slot_set" => tachyon_abi::tachyon_obj_slot_set as *const c_void as usize,
        "tachyon_new_array" => tachyon_abi::tachyon_new_array as *const c_void as usize,
        "tachyon_get_elem" => tachyon_abi::tachyon_get_elem as *const c_void as usize,
        "tachyon_set_elem" => tachyon_abi::tachyon_set_elem as *const c_void as usize,
        "tachyon_len_get" => tachyon_abi::tachyon_len_get as *const c_void as usize,
        "tachyon_str_char_code_at" => tachyon_abi::tachyon_str_char_code_at as *const c_void as usize,
        "tachyon_array_method_buf" => tachyon_abi::tachyon_array_method_buf as *const c_void as usize,
        "tachyon_new_array_sized" => tachyon_abi::tachyon_new_array_sized as *const c_void as usize,
        "tachyon_make_env" => tachyon_abi::tachyon_make_env as *const c_void as usize,
        "tachyon_array_push1" => tachyon_abi::tachyon_array_push1 as *const c_void as usize,
        "tachyon_array_fast_buf" => tachyon_abi::tachyon_array_fast_buf as *const c_void as usize,
        "tachyon_ta_fast_buf" => tachyon_abi::tachyon_ta_fast_buf as *const c_void as usize,
        "tachyon_make_closure" => tachyon_abi::tachyon_make_closure as *const c_void as usize,
        "tachyon_make_coro_closure" => tachyon_abi::tachyon_make_coro_closure as *const c_void as usize,
        "tachyon_upvalue_get" => tachyon_abi::tachyon_upvalue_get as *const c_void as usize,
        "tachyon_upvalue_set" => tachyon_abi::tachyon_upvalue_set as *const c_void as usize,
        "tachyon_coro_create" => tachyon_abi::tachyon_coro_create as *const c_void as usize,
        "tachyon_coro_get_state" => tachyon_abi::tachyon_coro_get_state as *const c_void as usize,
        "tachyon_coro_set_state" => tachyon_abi::tachyon_coro_set_state as *const c_void as usize,
        "tachyon_coro_get_slot" => tachyon_abi::tachyon_coro_get_slot as *const c_void as usize,
        "tachyon_coro_set_slot" => tachyon_abi::tachyon_coro_set_slot as *const c_void as usize,
        "tachyon_gen_next_prepare" => tachyon_abi::tachyon_gen_next_prepare as *const c_void as usize,
        "tachyon_coro_complete" => tachyon_abi::tachyon_coro_complete as *const c_void as usize,
        "tachyon_is_pristine_promise_resolve" => tachyon_abi::tachyon_is_pristine_promise_resolve as *const c_void as usize,
        "tachyon_gen_next_unboxed_slow" => tachyon_abi::tachyon_gen_next_unboxed_slow as *const c_void as usize,
        "tachyon_call" => tachyon_abi::tachyon_call as *const c_void as usize,
        "tachyon_construct" => tachyon_abi::tachyon_construct as *const c_void as usize,
        "tachyon_add" => tachyon_abi::tachyon_add as *const c_void as usize,
        "tachyon_eq" => tachyon_abi::tachyon_eq as *const c_void as usize,
        "tachyon_strict_eq" => tachyon_abi::tachyon_strict_eq as *const c_void as usize,
        "tachyon_to_boolean" => tachyon_abi::tachyon_to_boolean as *const c_void as usize,
        "tachyon_typeof" => tachyon_abi::tachyon_typeof as *const c_void as usize,
        "tachyon_cmp" => tachyon_abi::tachyon_cmp as *const c_void as usize,
        "tachyon_to_number" => tachyon_abi::tachyon_to_number as *const c_void as usize,
        "tachyon_rt_new" => tachyon_abi::tachyon_rt_new as *const c_void as usize,
        "tachyon_rt_free" => tachyon_abi::tachyon_rt_free as *const c_void as usize,
        "tachyon_rt_new_aot" => tachyon_abi::tachyon_rt_new_aot as *const c_void as usize,
        "tachyon_rt_free_aot" => tachyon_abi::tachyon_rt_free_aot as *const c_void as usize,
        "tachyon_rt_run_aot_entry" => tachyon_abi::tachyon_rt_run_aot_entry as *const c_void as usize,
        "tachyon_rt_run_main" => tachyon_abi::tachyon_rt_run_main as *const c_void as usize,
        "tachyon_rt_eval_interp" => tachyon_abi::tachyon_rt_eval_interp as *const c_void as usize,
        "tachyon_to_i32_slow" => tachyon_abi::tachyon_to_i32_slow as *const c_void as usize,
        "tachyon_js_round" => tachyon_abi::tachyon_js_round as *const c_void as usize,
        "tachyon_fmod" => tachyon_abi::tachyon_fmod as *const c_void as usize,
        "tachyon_prop_get_slow_raw" => tachyon_abi::tachyon_prop_get_slow_raw as *const c_void as usize,
        "tachyon_prop_set_slow_raw" => tachyon_abi::tachyon_prop_set_slow_raw as *const c_void as usize,
        "tachyon_const_string_raw" => tachyon_abi::tachyon_const_string_raw as *const c_void as usize,
        "tachyon_get_global_raw" => tachyon_abi::tachyon_get_global_raw as *const c_void as usize,
        "tachyon_set_global_raw" => tachyon_abi::tachyon_set_global_raw as *const c_void as usize,
        "tachyon_rt_run_main_raw" => tachyon_abi::tachyon_rt_run_main_raw as *const c_void as usize,
        "tachyon_soa_grow" => tachyon_abi::tachyon_soa_grow as *const c_void as usize,
        "tachyon_soa_free" => tachyon_abi::tachyon_soa_free as *const c_void as usize,
        "tachyon_i32_dec_len" => tachyon_abi::tachyon_i32_dec_len as *const c_void as usize,
        "tachyon_i32_dec_char_code_at" => tachyon_abi::tachyon_i32_dec_char_code_at as *const c_void as usize,
        "memset" => memset as *const c_void as usize,
        "memmove" => memmove as *const c_void as usize,
        "memcpy" => memcpy as *const c_void as usize,
        _ => return None,
    };
    Some(addr)
}

fn read_u16(buf: &[u8], off: &mut usize) -> Result<u16, &'static str> {
    if *off + 2 > buf.len() {
        return Err("truncated u16");
    }
    let v = u16::from_le_bytes([buf[*off], buf[*off + 1]]);
    *off += 2;
    Ok(v)
}

fn read_u32(buf: &[u8], off: &mut usize) -> Result<u32, &'static str> {
    if *off + 4 > buf.len() {
        return Err("truncated u32");
    }
    let v = u32::from_le_bytes([buf[*off], buf[*off + 1], buf[*off + 2], buf[*off + 3]]);
    *off += 4;
    Ok(v)
}

fn read_i64(buf: &[u8], off: &mut usize) -> Result<i64, &'static str> {
    if *off + 8 > buf.len() {
        return Err("truncated i64");
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(&buf[*off..*off + 8]);
    *off += 8;
    Ok(i64::from_le_bytes(b))
}

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn load_embedded_image() -> Result<Vec<u8>, String> {
    let exe_path = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    let mut f = File::open(&exe_path).map_err(|e| format!("open exe failed: {e}"))?;
    let len = f.metadata().map_err(|e| format!("stat exe failed: {e}"))?.len();
    if len < 16 {
        return Err("no Tachyon Image embedded in executable".to_owned());
    }
    f.seek(SeekFrom::End(-16))
        .map_err(|e| format!("seek trailer failed: {e}"))?;
    let mut trailer = [0u8; 16];
    f.read_exact(&mut trailer)
        .map_err(|e| format!("read trailer failed: {e}"))?;
    if &trailer[8..16] != TRAILER_MAGIC {
        return Err("no Tachyon Image trailer found (tachyon-stub is a runtime template; run tachyonc to pack a program)".to_owned());
    }
    let img_len = u64::from_le_bytes(trailer[0..8].try_into().unwrap());
    if img_len + 16 > len {
        return Err("corrupt Tachyon Image length".to_owned());
    }
    f.seek(SeekFrom::End(-(img_len as i64) - 16))
        .map_err(|e| format!("seek image failed: {e}"))?;
    let mut buf = vec![0u8; img_len as usize];
    f.read_exact(&mut buf)
        .map_err(|e| format!("read image failed: {e}"))?;
    Ok(buf)
}

fn run_image(img: &[u8]) -> Result<i32, String> {
    if img.len() < 44 || &img[0..8] != IMAGE_MAGIC {
        return Err("invalid Tachyon Image header".to_owned());
    }
    let mut cur = 8usize;
    let version = read_u32(img, &mut cur)?;
    if version != 1 {
        return Err(format!("unsupported Tachyon Image version {version}"));
    }
    let _arch = read_u32(img, &mut cur)?;
    let text_size = read_u32(img, &mut cur)? as usize;
    let rodata_size = read_u32(img, &mut cur)? as usize;
    let data_size = read_u32(img, &mut cur)? as usize;
    let bss_size = read_u32(img, &mut cur)? as usize;
    let entry_offset = read_u32(img, &mut cur)? as usize;
    let num_externs = read_u32(img, &mut cur)? as usize;
    let num_relocs = read_u32(img, &mut cur)? as usize;

    if cur + text_size + rodata_size + data_size > img.len() {
        return Err("truncated image sections".to_owned());
    }
    let text_src = &img[cur..cur + text_size];
    cur += text_size;
    let rodata_src = &img[cur..cur + rodata_size];
    cur += rodata_size;
    let data_src = &img[cur..cur + data_size];
    cur += data_size;

    let mut extern_addrs = Vec::with_capacity(num_externs);
    for _ in 0..num_externs {
        let nlen = read_u16(img, &mut cur)? as usize;
        if cur + nlen > img.len() {
            return Err("truncated extern name".to_owned());
        }
        let name = std::str::from_utf8(&img[cur..cur + nlen])
            .map_err(|_| "invalid utf8 extern name")?;
        cur += nlen;
        let addr = resolve_extern_symbol(name)
            .ok_or_else(|| format!("unresolved runtime ABI symbol: {name}"))?;
        extern_addrs.push(addr);
    }

    const PAGE: usize = 4096;
    let text_off = 0usize;
    let plt_off = align_up(text_off + text_size, 16);
    let rodata_off = align_up(plt_off + num_externs * 16, 16);
    let rx_len = align_up(rodata_off + rodata_size, PAGE).max(PAGE);

    let got_off = rx_len;
    let data_off = align_up(got_off + num_externs * 8, 16);
    let bss_off = align_up(data_off + data_size, 16);
    let rw_end = align_up(bss_off + bss_size, PAGE);
    let total_len = rw_end.max(rx_len + PAGE);

    let base_ptr = unsafe {
        mmap(
            core::ptr::null_mut(),
            total_len,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if base_ptr as isize == -1 || base_ptr.is_null() {
        return Err("mmap failed for Tachyon Image".to_owned());
    }
    let base = base_ptr as usize;
    let mem = unsafe { core::slice::from_raw_parts_mut(base_ptr.cast::<u8>(), total_len) };

    mem[text_off..text_off + text_size].copy_from_slice(text_src);
    mem[rodata_off..rodata_off + rodata_size].copy_from_slice(rodata_src);
    mem[data_off..data_off + data_size].copy_from_slice(data_src);

    for (i, &addr) in extern_addrs.iter().enumerate() {
        let p = plt_off + i * 16;
        mem[p..p + 6].copy_from_slice(&[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
        mem[p + 6..p + 14].copy_from_slice(&(addr as u64).to_le_bytes());
        mem[p + 14..p + 16].copy_from_slice(&[0xCC, 0xCC]);

        let g = got_off + i * 8;
        mem[g..g + 8].copy_from_slice(&(addr as u64).to_le_bytes());
    }

    let sec_bases = [
        base + text_off,
        base + rodata_off,
        base + data_off,
        base + bss_off,
    ];
    let sec_offs = [text_off, rodata_off, data_off, bss_off];

    for _ in 0..num_relocs {
        if cur + 24 > img.len() {
            unsafe { munmap(base_ptr, total_len) };
            return Err("truncated relocation table".to_owned());
        }
        let src_sec = img[cur];
        let kind = img[cur + 1];
        cur += 4;
        let rel_off = read_u32(img, &mut cur)? as usize;
        let target_kind = img[cur];
        cur += 4;
        let target_idx = read_u32(img, &mut cur)? as usize;
        let addend = read_i64(img, &mut cur)?;

        let patch_pos = sec_offs[src_sec as usize] + rel_off;
        let patch_va = (base + patch_pos) as i64;

        let target_va: i64 = match target_kind {
            TARGET_SECTION => (sec_bases[target_idx] as i64) + addend,
            TARGET_EXTERN => {
                if kind == RELOC_X64_GOT_PCREL32 {
                    (base + got_off + target_idx * 8) as i64 + addend
                } else if kind == RELOC_X64_CALL_REL32 || kind == RELOC_X64_PCREL32 {
                    (base + plt_off + target_idx * 16) as i64 + addend
                } else {
                    (extern_addrs[target_idx] as i64) + addend
                }
            }
            _ => {
                unsafe { munmap(base_ptr, total_len) };
                return Err("invalid relocation target kind".to_owned());
            }
        };

        match kind {
            RELOC_ABS64 => {
                mem[patch_pos..patch_pos + 8].copy_from_slice(&(target_va as u64).to_le_bytes());
            }
            RELOC_X64_CALL_REL32 | RELOC_X64_PCREL32 | RELOC_X64_GOT_PCREL32 => {
                let disp = target_va - patch_va;
                let disp32 = i32::try_from(disp).map_err(|_| {
                    unsafe { munmap(base_ptr, total_len) };
                    format!("rel32 overflow: {disp}")
                })?;
                mem[patch_pos..patch_pos + 4].copy_from_slice(&disp32.to_le_bytes());
            }
            _ => {
                unsafe { munmap(base_ptr, total_len) };
                return Err(format!("unsupported relocation kind {kind}"));
            }
        }
    }

    let mp = unsafe { mprotect(base_ptr, rx_len, PROT_READ | PROT_EXEC) };
    if mp != 0 {
        unsafe { munmap(base_ptr, total_len) };
        return Err("mprotect(PROT_READ | PROT_EXEC) failed".to_owned());
    }

    let entry_fn: extern "C" fn() -> i32 =
        unsafe { core::mem::transmute((base + text_off + entry_offset) as *const c_void) };
    let rc = entry_fn();
    unsafe { munmap(base_ptr, total_len) };
    Ok(rc)
}

fn main() -> ExitCode {
    match load_embedded_image().and_then(|img| run_image(&img)) {
        Ok(rc) => ExitCode::from(rc as u8),
        Err(e) => {
            eprintln!("tachyon-stub error: {e}");
            ExitCode::from(1)
        }
    }
}
