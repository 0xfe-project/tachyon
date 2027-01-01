#![allow(unsafe_code)]

//! Linkerless `Tachyon Image v1` loader, relocator, and executor.
//!
//! Shared by both `tachyon-stub` (standalone Tachyon CLI executables) and host
//! embedders such as `xmas-stub` (via `load_and_run_image_with_runtime`).

use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use tachyon::engine::api::core::Runtime;

pub const IMAGE_MAGIC: &[u8; 8] = b"TACHIMG1";
pub const TRAILER_MAGIC: &[u8; 8] = b"TACHEND1";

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

/// Resolves an external runtime ABI symbol name referenced by a `Tachyon Image v1`.
pub fn resolve_extern_symbol(name: &str) -> Option<usize> {
    let addr = match name {
        "tachyon_root_mark" => crate::tachyon_root_mark as *const c_void as usize,
        "tachyon_root_push" => crate::tachyon_root_push as *const c_void as usize,
        "tachyon_root_truncate" => crate::tachyon_root_truncate as *const c_void as usize,
        "tachyon_gc_collect" => crate::tachyon_gc_collect as *const c_void as usize,
        "tachyon_throw" => crate::tachyon_throw as *const c_void as usize,
        "tachyon_has_exception" => crate::tachyon_has_exception as *const c_void as usize,
        "tachyon_take_exception" => crate::tachyon_take_exception as *const c_void as usize,
        "tachyon_val_from_f64" => crate::tachyon_val_from_f64 as *const c_void as usize,
        "tachyon_val_from_i32" => crate::tachyon_val_from_i32 as *const c_void as usize,
        "tachyon_val_as_f64" => crate::tachyon_val_as_f64 as *const c_void as usize,
        "tachyon_const_string" => crate::tachyon_const_string as *const c_void as usize,
        "tachyon_new_string" => crate::tachyon_new_string as *const c_void as usize,
        "tachyon_get_global" => crate::tachyon_get_global as *const c_void as usize,
        "tachyon_set_global" => crate::tachyon_set_global as *const c_void as usize,
        "tachyon_new_object_lit" => crate::tachyon_new_object_lit as *const c_void as usize,
        "tachyon_new_object_lit_cached" => {
            crate::tachyon_new_object_lit_cached as *const c_void as usize
        }
        "tachyon_get_prop" => crate::tachyon_get_prop as *const c_void as usize,
        "tachyon_set_prop" => crate::tachyon_set_prop as *const c_void as usize,
        "tachyon_prop_ic_get" => crate::tachyon_prop_ic_get as *const c_void as usize,
        "tachyon_prop_ic_set" => crate::tachyon_prop_ic_set as *const c_void as usize,
        "tachyon_obj_shape" => crate::tachyon_obj_shape as *const c_void as usize,
        "tachyon_obj_slot_get" => crate::tachyon_obj_slot_get as *const c_void as usize,
        "tachyon_obj_slot_set" => crate::tachyon_obj_slot_set as *const c_void as usize,
        "tachyon_new_array" => crate::tachyon_new_array as *const c_void as usize,
        "tachyon_get_elem" => crate::tachyon_get_elem as *const c_void as usize,
        "tachyon_set_elem" => crate::tachyon_set_elem as *const c_void as usize,
        "tachyon_len_get" => crate::tachyon_len_get as *const c_void as usize,
        "tachyon_str_char_code_at" => crate::tachyon_str_char_code_at as *const c_void as usize,
        "tachyon_json_parse_1" => crate::tachyon_json_parse_1 as *const c_void as usize,
        "tachyon_json_stringify_1" => crate::tachyon_json_stringify_1 as *const c_void as usize,
        "tachyon_array_method_buf" => crate::tachyon_array_method_buf as *const c_void as usize,
        "tachyon_new_array_sized" => crate::tachyon_new_array_sized as *const c_void as usize,
        "tachyon_make_env" => crate::tachyon_make_env as *const c_void as usize,
        "tachyon_array_push1" => crate::tachyon_array_push1 as *const c_void as usize,
        "tachyon_array_fast_buf" => crate::tachyon_array_fast_buf as *const c_void as usize,
        "tachyon_ta_fast_buf" => crate::tachyon_ta_fast_buf as *const c_void as usize,
        "tachyon_make_closure" => crate::tachyon_make_closure as *const c_void as usize,
        "tachyon_make_coro_closure" => crate::tachyon_make_coro_closure as *const c_void as usize,
        "tachyon_upvalue_get" => crate::tachyon_upvalue_get as *const c_void as usize,
        "tachyon_upvalue_set" => crate::tachyon_upvalue_set as *const c_void as usize,
        "tachyon_coro_create" => crate::tachyon_coro_create as *const c_void as usize,
        "tachyon_coro_get_state" => crate::tachyon_coro_get_state as *const c_void as usize,
        "tachyon_coro_set_state" => crate::tachyon_coro_set_state as *const c_void as usize,
        "tachyon_coro_get_slot" => crate::tachyon_coro_get_slot as *const c_void as usize,
        "tachyon_coro_set_slot" => crate::tachyon_coro_set_slot as *const c_void as usize,
        "tachyon_gen_next_prepare" => crate::tachyon_gen_next_prepare as *const c_void as usize,
        "tachyon_coro_complete" => crate::tachyon_coro_complete as *const c_void as usize,
        "tachyon_is_pristine_promise_resolve" => {
            crate::tachyon_is_pristine_promise_resolve as *const c_void as usize
        }
        "tachyon_gen_next_unboxed_slow" => {
            crate::tachyon_gen_next_unboxed_slow as *const c_void as usize
        }
        "tachyon_call" => crate::tachyon_call as *const c_void as usize,
        "tachyon_construct" => crate::tachyon_construct as *const c_void as usize,
        "tachyon_add" => crate::tachyon_add as *const c_void as usize,
        "tachyon_eq" => crate::tachyon_eq as *const c_void as usize,
        "tachyon_strict_eq" => crate::tachyon_strict_eq as *const c_void as usize,
        "tachyon_to_boolean" => crate::tachyon_to_boolean as *const c_void as usize,
        "tachyon_typeof" => crate::tachyon_typeof as *const c_void as usize,
        "tachyon_cmp" => crate::tachyon_cmp as *const c_void as usize,
        "tachyon_to_number" => crate::tachyon_to_number as *const c_void as usize,
        "tachyon_rt_new" => crate::tachyon_rt_new as *const c_void as usize,
        "tachyon_rt_free" => crate::tachyon_rt_free as *const c_void as usize,
        "tachyon_gpu_register_spirv" => crate::tachyon_gpu_register_spirv as *const c_void as usize,
        "tachyon_gpu_register_metal" => crate::tachyon_gpu_register_metal as *const c_void as usize,
        "tachyon_rt_new_aot" => crate::tachyon_rt_new_aot as *const c_void as usize,
        "tachyon_rt_free_aot" => crate::tachyon_rt_free_aot as *const c_void as usize,
        "tachyon_rt_run_aot_entry" => crate::tachyon_rt_run_aot_entry as *const c_void as usize,
        "tachyon_rt_run_main" => crate::tachyon_rt_run_main as *const c_void as usize,
        "tachyon_rt_eval_interp" => crate::tachyon_rt_eval_interp as *const c_void as usize,
        "tachyon_to_i32_slow" => crate::tachyon_to_i32_slow as *const c_void as usize,
        "tachyon_js_round" => crate::tachyon_js_round as *const c_void as usize,
        "tachyon_fmod" => crate::tachyon_fmod as *const c_void as usize,
        "tachyon_prop_get_slow_raw" => crate::tachyon_prop_get_slow_raw as *const c_void as usize,
        "tachyon_prop_set_slow_raw" => crate::tachyon_prop_set_slow_raw as *const c_void as usize,
        "tachyon_const_string_raw" => crate::tachyon_const_string_raw as *const c_void as usize,
        "tachyon_get_global_raw" => crate::tachyon_get_global_raw as *const c_void as usize,
        "tachyon_set_global_raw" => crate::tachyon_set_global_raw as *const c_void as usize,
        "tachyon_rt_run_main_raw" => crate::tachyon_rt_run_main_raw as *const c_void as usize,
        "tachyon_import_module_raw" => crate::tachyon_import_module_raw as *const c_void as usize,
        "tachyon_dynamic_import_raw" => crate::tachyon_dynamic_import_raw as *const c_void as usize,
        "tachyon_soa_grow" => crate::tachyon_soa_grow as *const c_void as usize,
        "tachyon_soa_free" => crate::tachyon_soa_free as *const c_void as usize,
        "tachyon_i32_dec_len" => crate::tachyon_i32_dec_len as *const c_void as usize,
        "tachyon_i32_dec_char_code_at" => {
            crate::tachyon_i32_dec_char_code_at as *const c_void as usize
        }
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

/// Reads an embedded `Tachyon Image v1` from the EOF trailer of `exe_path`.
pub fn load_embedded_image_from_path(exe_path: &Path) -> Result<Vec<u8>, String> {
    let mut f = File::open(exe_path).map_err(|e| format!("open exe failed: {e}"))?;
    let len = f
        .metadata()
        .map_err(|e| format!("stat exe failed: {e}"))?
        .len();
    if len < 16 {
        return Err("no Tachyon Image embedded in executable".to_owned());
    }
    f.seek(SeekFrom::End(-16))
        .map_err(|e| format!("seek trailer failed: {e}"))?;
    let mut trailer = [0u8; 16];
    f.read_exact(&mut trailer)
        .map_err(|e| format!("read trailer failed: {e}"))?;
    if &trailer[8..16] != TRAILER_MAGIC {
        return Err("no Tachyon Image trailer found".to_owned());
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

/// Reads an embedded `Tachyon Image v1` from the current executable's EOF trailer.
pub fn load_embedded_image() -> Result<Vec<u8>, String> {
    let exe_path = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    load_embedded_image_from_path(&exe_path)
}

/// Maps, relocates, and executes a `Tachyon Image v1` byte buffer.
pub fn run_image(img: &[u8]) -> Result<i32, String> {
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
        let name =
            std::str::from_utf8(&img[cur..cur + nlen]).map_err(|_| "invalid utf8 extern name")?;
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
    // Note: when running inside a host runtime that may continue executing
    // async callbacks/closures into mapped AOT code after entry returns, callers
    // that need persistent mapped code should use `run_image_with_runtime`, which
    // keeps the mapping alive for the lifetime of the returned guard or process.
    unsafe { munmap(base_ptr, total_len) };
    Ok(rc)
}

/// Guard keeping a mapped `Tachyon Image v1` executable in memory while async
/// host tasks (e.g. `tokio::task::LocalSet` timers/I/O) may still invoke AOT
/// closures or coroutine resume entries after top-level execution returns.
pub struct MappedImage {
    base_ptr: *mut c_void,
    total_len: usize,
}

impl Drop for MappedImage {
    fn drop(&mut self) {
        if !self.base_ptr.is_null() && self.total_len > 0 {
            unsafe { munmap(self.base_ptr, self.total_len) };
        }
    }
}

/// Maps, relocates, and executes a `Tachyon Image v1` against a host-initialized
/// `tachyon::engine::api::core::Runtime` (preserving all registered built-in
/// modules, `ModuleLoader`, globals, and pending jobs).
///
/// Returns `(exit_code, MappedImage)`; drop the `MappedImage` only after the
/// host event loop has finished draining all async tasks.
pub fn run_image_with_runtime(img: &[u8], runtime: &Runtime) -> Result<(i32, MappedImage), String> {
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
        let name =
            std::str::from_utf8(&img[cur..cur + nlen]).map_err(|_| "invalid utf8 extern name")?;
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
    let mapped = MappedImage {
        base_ptr,
        total_len,
    };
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
            _ => return Err("invalid relocation target kind".to_owned()),
        };

        match kind {
            RELOC_ABS64 => {
                mem[patch_pos..patch_pos + 8].copy_from_slice(&(target_va as u64).to_le_bytes());
            }
            RELOC_X64_CALL_REL32 | RELOC_X64_PCREL32 | RELOC_X64_GOT_PCREL32 => {
                let disp = target_va - patch_va;
                let disp32 = i32::try_from(disp).map_err(|_| format!("rel32 overflow: {disp}"))?;
                mem[patch_pos..patch_pos + 4].copy_from_slice(&disp32.to_le_bytes());
            }
            _ => return Err(format!("unsupported relocation kind {kind}")),
        }
    }

    let mp = unsafe { mprotect(base_ptr, rx_len, PROT_READ | PROT_EXEC) };
    if mp != 0 {
        return Err("mprotect(PROT_READ | PROT_EXEC) failed".to_owned());
    }

    let entry_fn: extern "C" fn() -> i32 =
        unsafe { core::mem::transmute((base + text_off + entry_offset) as *const c_void) };
    let rc = crate::with_injected_host_runtime(runtime, || entry_fn());
    Ok((rc, mapped))
}

/// Loads the embedded `Tachyon Image v1` from the current executable and runs it
/// inside the host-initialized `runtime`.
pub fn load_and_run_image_with_runtime(runtime: &Runtime) -> Result<(i32, MappedImage), String> {
    let img = load_embedded_image()?;
    run_image_with_runtime(&img, runtime)
}
