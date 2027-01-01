//! Layered in-process GPU execution runtime for Tachyon (`"tachyon:gpu"` + global `tachyonGpu`).
//!
//! - Under `feature = "runtime"` alone: dispatches precompiled single-platform kernels
//!   (SPIR-V 1.5 on Linux/Windows, native MSL 3.x on macOS) directly in-process via
//!   `njvm-gpu-rt` (`njvm_gpu_buf_t` / `njvm_gpu_dispatch`), with zero NJVM compiler deps.
//! - Under `feature = "jit"`: compiles `//@tachyon kernel` TypeScript modules on first
//!   dispatch into the host platform's native shader format via `njvm::spirv` / `njvm::metal`.
//! - Exposes `GpuBuffer` (explicit device-resident memory) interoperable with
//!   `TypedArray`, `ArrayBuffer`, and `tachyon:unsafe` `StructArray`.

#![allow(unsafe_code)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::rc::Rc;
#[cfg(feature = "jit")]
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "jit")]
use njvm_gpu_rt::NJVM_GPU_DESC_MAGIC;
pub use njvm_gpu_rt::njvm_gpu_desc_t;
use njvm_gpu_rt::{
    NJVM_GPU_ERR_ALLOC, NJVM_GPU_ERR_COMPILE, NJVM_GPU_ERR_DISPATCH, NJVM_GPU_ERR_FORMAT,
    NJVM_GPU_ERR_INVALID_ARG, NJVM_GPU_ERR_NO_DEVICE, NJVM_GPU_ERR_UNSUPPORTED, NJVM_GPU_OK,
    njvm_gpu_available, njvm_gpu_buf_alloc, njvm_gpu_buf_download, njvm_gpu_buf_free,
    njvm_gpu_buf_t, njvm_gpu_buf_upload, njvm_gpu_dispatch,
};
use tachyon::engine::api::core::{
    FunctionOptions, Js, JsString, NativeErrorKind, ObjectRef, OrdinaryPropertyDescriptor,
    PropertyKey, Runtime, RuntimeError, Scope, TypedArrayKind, Value,
};

/// Returns `true` if the in-process `njvm-gpu-rt` backend found a usable Vulkan 1.2+ or Metal 3 device.
#[must_use]
pub fn gpu_available() -> bool {
    njvm_gpu_available() != 0
}

fn gpu_err_str(code: i32) -> &'static str {
    match code {
        NJVM_GPU_OK => "ok",
        NJVM_GPU_ERR_INVALID_ARG => "invalid argument",
        NJVM_GPU_ERR_NO_DEVICE => "no compatible GPU device available",
        NJVM_GPU_ERR_FORMAT => "incompatible shader format for target platform",
        NJVM_GPU_ERR_COMPILE => "GPU compute pipeline compilation failed",
        NJVM_GPU_ERR_ALLOC => "GPU buffer allocation failed",
        NJVM_GPU_ERR_DISPATCH => "GPU compute dispatch failed",
        NJVM_GPU_ERR_UNSUPPORTED => "GPU runtime unsupported on this platform",
        _ => "unknown GPU runtime error",
    }
}

/// Stable pointer to a `njvm_gpu_desc_t` followed inline at `blob_offset` by its shader blob.
///
/// `njvm-gpu-rt` caches compiled compute pipelines keyed by the descriptor address, so every
/// pointer stored here must remain valid and never be reused for a different shader binary.
#[derive(Clone, Copy, Debug)]
struct StableKernelDesc {
    desc_ptr: *const njvm_gpu_desc_t,
}

#[cfg(feature = "jit")]
#[derive(Hash, Eq, PartialEq)]
struct DescInternKey {
    format: u32,
    workgroup_size: [u32; 3],
    param_size: u32,
    blob_len: u64,
    blob: Vec<u8>,
}

/// Interns a JIT-compiled `(njvm_gpu_desc_t, blob)` into a leaked, 8-byte-aligned static buffer
/// so its address is stable and never reused across `Runtime` lifetimes in the same process.
#[cfg(feature = "jit")]
fn intern_jit_desc(
    format: u32,
    workgroup_size: [u32; 3],
    param_size: u32,
    blob: Vec<u8>,
    blob_len: u64,
) -> StableKernelDesc {
    static INTERNED: OnceLock<Mutex<HashMap<DescInternKey, usize>>> = OnceLock::new();
    let map = INTERNED.get_or_init(|| Mutex::new(HashMap::new()));
    let key = DescInternKey {
        format,
        workgroup_size,
        param_size,
        blob_len,
        blob,
    };
    let mut guard = map.lock().expect("GPU descriptor interner poisoned");
    if let Some(&addr) = guard.get(&key) {
        return StableKernelDesc {
            desc_ptr: addr as *const njvm_gpu_desc_t,
        };
    }

    let desc_size = std::mem::size_of::<njvm_gpu_desc_t>();
    debug_assert_eq!(desc_size, 40);
    let total_bytes = desc_size + key.blob.len();
    let word_count = total_bytes.div_ceil(8);
    let mut words = vec![0u64; word_count].into_boxed_slice();
    let desc = njvm_gpu_desc_t {
        magic: NJVM_GPU_DESC_MAGIC,
        format: key.format,
        blob_len: key.blob_len,
        blob_offset: desc_size as i64,
        wg_x: key.workgroup_size[0],
        wg_y: key.workgroup_size[1],
        wg_z: key.workgroup_size[2],
        param_size: key.param_size,
    };
    unsafe {
        let base = words.as_mut_ptr().cast::<u8>();
        std::ptr::copy_nonoverlapping((&raw const desc).cast::<u8>(), base, desc_size);
        std::ptr::copy_nonoverlapping(key.blob.as_ptr(), base.add(desc_size), key.blob.len());
    }
    let leaked: &'static [u64] = Box::leak(words);
    let addr = leaked.as_ptr() as usize;
    guard.insert(key, addr);
    StableKernelDesc {
        desc_ptr: addr as *const njvm_gpu_desc_t,
    }
}

#[derive(Clone, Debug)]
struct ParamMeta {
    name: String,
    kind: ParamMetaKind,
}

#[derive(Clone, Debug)]
enum ParamMetaKind {
    Scalar(String),
    Buffer {
        _elem: String,
        elem_size: u32,
        mutable: bool,
    },
}

#[derive(Default)]
struct GpuState {
    /// Cached JIT-compiled kernel descriptors keyed by `(module_source, kernel_name)`.
    compiled: HashMap<(String, String), StableKernelDesc>,
    /// Precompiled AOT kernel descriptors embedded in `.rodata`, keyed by kernel name.
    precompiled: HashMap<String, StableKernelDesc>,
}

/// Host-side GPU runtime state attached to a Tachyon `Runtime`.
#[derive(Clone, Default)]
pub struct GpuRuntime {
    state: Rc<RefCell<GpuState>>,
}

impl GpuRuntime {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a precompiled single-platform `njvm_gpu_desc_t` embedded in an AOT binary's
    /// `.rodata.__njvm_gpu_<sym>` section (zero copy, zero JIT compiler dependency).
    ///
    /// # Safety
    /// `desc_ptr` must point to a valid, 8-byte-aligned `njvm_gpu_desc_t` whose inline shader
    /// blob remains readable for the lifetime of this runtime.
    pub unsafe fn register_precompiled_desc(&self, name: &str, desc_ptr: *const njvm_gpu_desc_t) {
        if desc_ptr.is_null() {
            return;
        }
        self.state
            .borrow_mut()
            .precompiled
            .insert(name.to_owned(), StableKernelDesc { desc_ptr });
    }

    /// Ensures `kernel_name` from `source` is compiled (or found in precompiled cache).
    fn get_or_compile(&self, source: &str, kernel_name: &str) -> Result<StableKernelDesc, String> {
        let key = (source.to_owned(), kernel_name.to_owned());
        if let Some(&k) = self.state.borrow().compiled.get(&key) {
            return Ok(k);
        }
        if let Some(&k) = self.state.borrow().precompiled.get(kernel_name) {
            return Ok(k);
        }
        #[cfg(feature = "jit")]
        {
            let compiled = crate::lower::compile_ts_gpu_module("<gpu>.ts", source)?;
            let mut st = self.state.borrow_mut();
            let mut found = None;
            for k in compiled.kernels {
                let desc = intern_jit_desc(
                    k.format,
                    k.spec.workgroup_size,
                    k.param_size,
                    k.blob,
                    k.blob_len,
                );
                if k.spec.name == kernel_name {
                    found = Some(desc);
                }
                st.compiled.insert((source.to_owned(), k.spec.name), desc);
            }
            found.ok_or_else(|| format!("GPU kernel '{kernel_name}' not found in module"))
        }
        #[cfg(not(feature = "jit"))]
        {
            let _ = source;
            Err(format!(
                "GPU kernel '{kernel_name}' is not precompiled and tachyon-gpu was built without the 'jit' feature"
            ))
        }
    }
}

// ---------------- Explicit Device-Resident GpuBuffer ----------------

struct GpuBufferInner {
    raw: njvm_gpu_buf_t,
    byte_len: usize,
    elem_len: usize,
    freed: bool,
}

impl Drop for GpuBufferInner {
    fn drop(&mut self) {
        if !self.freed && !self.raw.handle.is_null() {
            unsafe {
                njvm_gpu_buf_free(&raw mut self.raw);
            }
            self.freed = true;
        }
    }
}

/// Host object payload attached to every JS `GpuBuffer` instance.
struct GpuBufferHandle {
    inner: RefCell<GpuBufferInner>,
}

impl GpuBufferHandle {
    fn alloc_zeroed(byte_len: usize, elem_len: usize) -> Result<Self, String> {
        let alloc_size = byte_len.max(4) as u64;
        let mut raw = njvm_gpu_buf_t::default();
        let rc = unsafe { njvm_gpu_buf_alloc(alloc_size, &raw mut raw) };
        if rc != NJVM_GPU_OK {
            return Err(format!(
                "GpuBuffer allocation failed ({rc}: {})",
                gpu_err_str(rc)
            ));
        }
        if !raw.host_ptr.is_null() {
            unsafe {
                std::ptr::write_bytes(raw.host_ptr.cast::<u8>(), 0, alloc_size as usize);
            }
        }
        Ok(Self {
            inner: RefCell::new(GpuBufferInner {
                raw,
                byte_len,
                elem_len,
                freed: false,
            }),
        })
    }

    fn alloc_and_upload(src: &[u8], elem_len: usize) -> Result<Self, String> {
        let handle = Self::alloc_zeroed(src.len(), elem_len)?;
        handle.upload_slice(src, 0)?;
        Ok(handle)
    }

    fn upload_slice(&self, src: &[u8], dst_offset: usize) -> Result<(), String> {
        let mut inner = self.inner.borrow_mut();
        if inner.freed || inner.raw.handle.is_null() {
            return Err("GpuBuffer has been freed".to_owned());
        }
        let end = dst_offset
            .checked_add(src.len())
            .ok_or_else(|| "GpuBuffer.upload: offset overflow".to_owned())?;
        if end > inner.byte_len {
            return Err(format!(
                "GpuBuffer.upload: write range {dst_offset}..{end} exceeds buffer byteLength {}",
                inner.byte_len
            ));
        }
        if !src.is_empty() {
            let rc = unsafe {
                njvm_gpu_buf_upload(
                    &raw mut inner.raw,
                    src.as_ptr().cast::<c_void>(),
                    src.len() as u64,
                    dst_offset as u64,
                )
            };
            if rc != NJVM_GPU_OK {
                return Err(format!(
                    "GpuBuffer.upload failed ({rc}: {})",
                    gpu_err_str(rc)
                ));
            }
        }
        Ok(())
    }

    unsafe fn upload_raw_ptr(
        &self,
        src_ptr: *const u8,
        len: usize,
        dst_offset: usize,
    ) -> Result<(), String> {
        let mut inner = self.inner.borrow_mut();
        if inner.freed || inner.raw.handle.is_null() {
            return Err("GpuBuffer has been freed".to_owned());
        }
        let end = dst_offset
            .checked_add(len)
            .ok_or_else(|| "GpuBuffer.upload: offset overflow".to_owned())?;
        if end > inner.byte_len {
            return Err(format!(
                "GpuBuffer.upload: write range {dst_offset}..{end} exceeds buffer byteLength {}",
                inner.byte_len
            ));
        }
        if len > 0 {
            let rc = unsafe {
                njvm_gpu_buf_upload(
                    &raw mut inner.raw,
                    src_ptr.cast::<c_void>(),
                    len as u64,
                    dst_offset as u64,
                )
            };
            if rc != NJVM_GPU_OK {
                return Err(format!(
                    "GpuBuffer.upload failed ({rc}: {})",
                    gpu_err_str(rc)
                ));
            }
        }
        Ok(())
    }

    fn download_to_vec(&self, src_offset: usize, len: usize) -> Result<Vec<u8>, String> {
        let inner = self.inner.borrow();
        if inner.freed || inner.raw.handle.is_null() {
            return Err("GpuBuffer has been freed".to_owned());
        }
        let end = src_offset
            .checked_add(len)
            .ok_or_else(|| "GpuBuffer.download: offset overflow".to_owned())?;
        if end > inner.byte_len {
            return Err(format!(
                "GpuBuffer.download: read range {src_offset}..{end} exceeds buffer byteLength {}",
                inner.byte_len
            ));
        }
        let mut out = vec![0u8; len];
        if len > 0 {
            let rc = unsafe {
                njvm_gpu_buf_download(
                    &raw const inner.raw,
                    out.as_mut_ptr().cast::<c_void>(),
                    len as u64,
                    src_offset as u64,
                )
            };
            if rc != NJVM_GPU_OK {
                return Err(format!(
                    "GpuBuffer.download failed ({rc}: {})",
                    gpu_err_str(rc)
                ));
            }
        }
        Ok(out)
    }

    unsafe fn download_raw_ptr(
        &self,
        dst_ptr: *mut u8,
        len: usize,
        src_offset: usize,
    ) -> Result<(), String> {
        let inner = self.inner.borrow();
        if inner.freed || inner.raw.handle.is_null() {
            return Err("GpuBuffer has been freed".to_owned());
        }
        let end = src_offset
            .checked_add(len)
            .ok_or_else(|| "GpuBuffer.download: offset overflow".to_owned())?;
        if end > inner.byte_len {
            return Err(format!(
                "GpuBuffer.download: read range {src_offset}..{end} exceeds buffer byteLength {}",
                inner.byte_len
            ));
        }
        if len > 0 {
            let rc = unsafe {
                njvm_gpu_buf_download(
                    &raw const inner.raw,
                    dst_ptr.cast::<c_void>(),
                    len as u64,
                    src_offset as u64,
                )
            };
            if rc != NJVM_GPU_OK {
                return Err(format!(
                    "GpuBuffer.download failed ({rc}: {})",
                    gpu_err_str(rc)
                ));
            }
        }
        Ok(())
    }

    fn free_now(&self) {
        let mut inner = self.inner.borrow_mut();
        if !inner.freed && !inner.raw.handle.is_null() {
            unsafe {
                njvm_gpu_buf_free(&raw mut inner.raw);
            }
        }
        inner.freed = true;
        inner.byte_len = 0;
        inner.elem_len = 0;
    }

    fn device_info(&self) -> Result<(u64, usize), String> {
        let inner = self.inner.borrow();
        if inner.freed || inner.raw.handle.is_null() {
            return Err("GpuBuffer has been freed".to_owned());
        }
        Ok((inner.raw.device_addr, inner.byte_len))
    }
}

/// RAII temporary GPU buffer used for automatic H2D/D2H on host arrays (`TypedArray`,
/// `ArrayBuffer`, `StructArray`) passed directly to `kernel.dispatch`.
struct TempGpuBuf {
    raw: njvm_gpu_buf_t,
    byte_len: usize,
    mutable: bool,
    backing: HostBufferBacking,
}

impl Drop for TempGpuBuf {
    fn drop(&mut self) {
        if !self.raw.handle.is_null() {
            unsafe {
                njvm_gpu_buf_free(&raw mut self.raw);
            }
        }
    }
}

enum HostBufferBacking {
    TypedArray {
        buffer: ObjectRef,
        byte_offset: usize,
        byte_len: usize,
    },
    ArrayBuffer {
        buffer: ObjectRef,
        byte_len: usize,
    },
    StructArray {
        ptr: *mut u8,
        byte_len: usize,
    },
}

enum ScalarDispatchArg {
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
}

enum DispatchArg {
    Scalar(ScalarDispatchArg),
    Buffer { device_addr: u64, elem_count: u32 },
}

fn push_aligned(out: &mut Vec<u8>, align: usize, bytes: &[u8]) {
    let rem = out.len() % align;
    if rem != 0 {
        out.resize(out.len() + (align - rem), 0);
    }
    out.extend_from_slice(bytes);
}

/// Packs kernel arguments into the exact natural-alignment byte layout expected by
/// `njvm-gpu-lower`, `njvm::spirv`, `njvm::metal`, and `njvm-gpu-rt`.
fn pack_dispatch_params(args: &[DispatchArg]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut max_align = 4usize;
    for a in args {
        match a {
            DispatchArg::Scalar(s) => match s {
                ScalarDispatchArg::I32(v) => push_aligned(&mut out, 4, &v.to_le_bytes()),
                ScalarDispatchArg::U32(v) => push_aligned(&mut out, 4, &v.to_le_bytes()),
                ScalarDispatchArg::F32(v) => push_aligned(&mut out, 4, &v.to_le_bytes()),
                ScalarDispatchArg::I64(v) => {
                    max_align = 8;
                    push_aligned(&mut out, 8, &v.to_le_bytes());
                }
                ScalarDispatchArg::U64(v) => {
                    max_align = 8;
                    push_aligned(&mut out, 8, &v.to_le_bytes());
                }
                ScalarDispatchArg::F64(v) => {
                    max_align = 8;
                    push_aligned(&mut out, 8, &v.to_le_bytes());
                }
            },
            DispatchArg::Buffer {
                device_addr,
                elem_count,
            } => {
                max_align = 8;
                push_aligned(&mut out, 8, &device_addr.to_le_bytes());
                push_aligned(&mut out, 4, &elem_count.to_le_bytes());
            }
        }
    }
    // Pad tail to struct alignment (4 or 8) so Metal `sizeof(NjvmParams)` matches without
    // ever crossing the 128-byte Vulkan push-constant limit (128 is a multiple of 8).
    let rem = out.len() % max_align;
    if rem != 0 {
        out.resize(out.len() + (max_align - rem), 0);
    }
    out
}

// ---------------- JS Binding Helpers ----------------

fn set_data_prop(
    ctx: &mut impl Js,
    obj: &ObjectRef,
    name: &str,
    val: Value,
) -> Result<(), RuntimeError> {
    let key = PropertyKey::from_js_string(JsString::try_from_utf8(name)?);
    ctx.define_own_property(
        obj,
        &key,
        &OrdinaryPropertyDescriptor::data(val, true, true, true),
    )?;
    Ok(())
}

fn get_prop_str(scope: &mut Scope<'_>, obj: &ObjectRef, name: &str) -> Result<Value, RuntimeError> {
    let key = PropertyKey::from_js_string(JsString::try_from_utf8(name)?);
    scope.get_property(obj, &key)
}

fn js_throw(scope: &mut Scope<'_>, msg: &str) -> RuntimeError {
    scope.throw_error(NativeErrorKind::Internal, msg)
}

fn js_range_error(scope: &mut Scope<'_>, msg: &str) -> RuntimeError {
    scope.throw_error(NativeErrorKind::Range, msg)
}

fn js_type_error(scope: &mut Scope<'_>, msg: &str) -> RuntimeError {
    scope.throw_error(NativeErrorKind::Type, msg)
}

fn typed_array_elem_bytes(kind: TypedArrayKind) -> usize {
    match kind {
        TypedArrayKind::Int8 | TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => 1,
        TypedArrayKind::Int16 | TypedArrayKind::Uint16 | TypedArrayKind::Float16 => 2,
        TypedArrayKind::Int32 | TypedArrayKind::Uint32 | TypedArrayKind::Float32 => 4,
        TypedArrayKind::Float64 | TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => 8,
    }
}

fn parse_grid(scope: &mut Scope<'_>, val: &Value) -> Result<[u32; 3], RuntimeError> {
    if let Some(n) = val.as_number() {
        let x = n as u32;
        if x == 0 {
            return Err(js_throw(scope, "gpu.dispatch: grid dimension must be > 0"));
        }
        return Ok([x, 1, 1]);
    }
    if let Some(obj) = val.as_object() {
        let g0 = get_prop_str(scope, obj, "0")?.as_number().unwrap_or(0.0) as u32;
        let g1 = get_prop_str(scope, obj, "1")?.as_number().unwrap_or(1.0) as u32;
        let g2 = get_prop_str(scope, obj, "2")?.as_number().unwrap_or(1.0) as u32;
        if g0 == 0 || g1 == 0 || g2 == 0 {
            return Err(js_throw(
                scope,
                "gpu.dispatch: grid dimensions [gx, gy, gz] must all be > 0",
            ));
        }
        return Ok([g0, g1, g2]);
    }
    Err(js_throw(
        scope,
        "gpu.dispatch: first argument must be grid size (number or [gx, gy?, gz?])",
    ))
}

fn parse_params_meta(
    scope: &mut Scope<'_>,
    arr: &ObjectRef,
) -> Result<Vec<ParamMeta>, RuntimeError> {
    let len = get_prop_str(scope, arr, "length")?
        .as_number()
        .unwrap_or(0.0) as usize;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let item = get_prop_str(scope, arr, &i.to_string())?;
        let Some(obj) = item.as_object() else {
            continue;
        };
        let name = match get_prop_str(scope, obj, "name")? {
            Value::String(s) => s.to_utf8_lossy(),
            _ => format!("arg{i}"),
        };
        let kind = match get_prop_str(scope, obj, "kind")? {
            Value::String(s) => s.to_utf8_lossy(),
            _ => String::new(),
        };
        if kind == "scalar" {
            let ty = match get_prop_str(scope, obj, "type")? {
                Value::String(s) => s.to_utf8_lossy(),
                _ => "f32".to_owned(),
            };
            out.push(ParamMeta {
                name,
                kind: ParamMetaKind::Scalar(ty),
            });
        } else if kind == "buffer" {
            let elem = match get_prop_str(scope, obj, "elem")? {
                Value::String(s) => s.to_utf8_lossy(),
                _ => "f32".to_owned(),
            };
            let elem_size = get_prop_str(scope, obj, "elemSize")?
                .as_number()
                .unwrap_or(4.0) as u32;
            let mutable = get_prop_str(scope, obj, "mutable")?.to_boolean();
            out.push(ParamMeta {
                name,
                kind: ParamMetaKind::Buffer {
                    _elem: elem,
                    elem_size,
                    mutable,
                },
            });
        }
    }
    Ok(out)
}

/// Inspects a JS object as a `tachyon:unsafe` `StructArray`, returning
/// `(raw_host_ptr, byte_len, elem_count)` when valid.
fn inspect_struct_array(
    scope: &mut Scope<'_>,
    val: &Value,
    obj: &ObjectRef,
    fallback_elem_size: Option<u32>,
) -> Result<Option<(*mut u8, usize, usize)>, RuntimeError> {
    let global = scope.global_object()?;
    let unsafe_val = get_prop_str(scope, &global, "tachyonUnsafe")?;
    let Some(uobj) = unsafe_val.as_object() else {
        return Ok(None);
    };
    let length_val = get_prop_str(scope, obj, "length")?;
    let Some(n_f64) = length_val.as_number() else {
        return Ok(None);
    };
    if !n_f64.is_finite() || n_f64 < 0.0 {
        return Ok(None);
    }
    let elem_len = n_f64 as usize;
    let byte_len_val = get_prop_str(scope, obj, "byteLength")?;
    let byte_len = if let Some(bl) = byte_len_val.as_number()
        && bl.is_finite()
        && bl >= 0.0
    {
        bl as usize
    } else if let Some(es) = fallback_elem_size {
        elem_len.saturating_mul(es as usize)
    } else {
        return Ok(None);
    };
    let addr_fn = get_prop_str(scope, uobj, "addrOf")?;
    let Some(addr_obj) = addr_fn.as_object() else {
        return Ok(None);
    };
    let Some(addr_callable) = scope.as_callable(addr_obj)? else {
        return Ok(None);
    };
    let Ok(addr_val) = scope.call(&addr_callable, unsafe_val, std::slice::from_ref(val)) else {
        return Ok(None);
    };
    let Some(addr_f64) = addr_val.as_number() else {
        return Ok(None);
    };
    if !addr_f64.is_finite() || addr_f64 < 0.0 {
        return Ok(None);
    }
    let ptr = addr_f64 as u64 as usize as *mut u8;
    if ptr.is_null() && byte_len > 0 {
        return Ok(None);
    }
    Ok(Some((ptr, byte_len, elem_len)))
}

/// Inspects a host array (`TypedArray`, `ArrayBuffer`, or `StructArray`) and stages it into
/// a temporary `njvm_gpu_buf_t` (H2D) for `kernel.dispatch`.
fn stage_host_buffer_for_dispatch(
    scope: &mut Scope<'_>,
    val: &Value,
    obj: &ObjectRef,
    elem_size: u32,
    mutable: bool,
    arg_name: &str,
) -> Result<(TempGpuBuf, u32), RuntimeError> {
    // 1. TypedArray
    if let Some(view) = scope.typed_array_view(obj)? {
        let elem_bytes = typed_array_elem_bytes(view.kind);
        let len_elems = view.length.unwrap_or(0);
        let byte_len = len_elems * elem_bytes;
        let byte_offset = view.byte_offset;
        let alloc_size = byte_len.max(4) as u64;
        let mut raw = njvm_gpu_buf_t::default();
        let rc = unsafe { njvm_gpu_buf_alloc(alloc_size, &raw mut raw) };
        if rc != NJVM_GPU_OK {
            return Err(js_throw(
                scope,
                &format!(
                    "gpu.dispatch: GPU buffer allocation failed for '{arg_name}' ({rc}: {})",
                    gpu_err_str(rc)
                ),
            ));
        }
        let mut temp = TempGpuBuf {
            raw,
            byte_len,
            mutable,
            backing: HostBufferBacking::TypedArray {
                buffer: view.buffer.clone(),
                byte_offset,
                byte_len,
            },
        };
        if byte_len > 0 {
            let upload_rc = scope.with_array_buffer_bytes(&view.buffer, |all| {
                let slice = all.get(byte_offset..byte_offset + byte_len).unwrap_or(&[]);
                if slice.is_empty() {
                    NJVM_GPU_OK
                } else {
                    unsafe {
                        njvm_gpu_buf_upload(
                            &raw mut temp.raw,
                            slice.as_ptr().cast::<c_void>(),
                            slice.len() as u64,
                            0,
                        )
                    }
                }
            })?;
            if upload_rc != NJVM_GPU_OK {
                return Err(js_throw(
                    scope,
                    &format!(
                        "gpu.dispatch: H2D upload failed for '{arg_name}' ({upload_rc}: {})",
                        gpu_err_str(upload_rc)
                    ),
                ));
            }
        }
        let elem_count = (byte_len as u32) / elem_size.max(1);
        return Ok((temp, elem_count));
    }

    // 2. ArrayBuffer
    if let Some(byte_len) = scope.array_buffer_len(obj)? {
        let alloc_size = byte_len.max(4) as u64;
        let mut raw = njvm_gpu_buf_t::default();
        let rc = unsafe { njvm_gpu_buf_alloc(alloc_size, &raw mut raw) };
        if rc != NJVM_GPU_OK {
            return Err(js_throw(
                scope,
                &format!(
                    "gpu.dispatch: GPU buffer allocation failed for '{arg_name}' ({rc}: {})",
                    gpu_err_str(rc)
                ),
            ));
        }
        let mut temp = TempGpuBuf {
            raw,
            byte_len,
            mutable,
            backing: HostBufferBacking::ArrayBuffer {
                buffer: obj.clone(),
                byte_len,
            },
        };
        if byte_len > 0 {
            let upload_rc = scope.with_array_buffer_bytes(obj, |all| unsafe {
                njvm_gpu_buf_upload(
                    &raw mut temp.raw,
                    all.as_ptr().cast::<c_void>(),
                    all.len() as u64,
                    0,
                )
            })?;
            if upload_rc != NJVM_GPU_OK {
                return Err(js_throw(
                    scope,
                    &format!(
                        "gpu.dispatch: H2D upload failed for '{arg_name}' ({upload_rc}: {})",
                        gpu_err_str(upload_rc)
                    ),
                ));
            }
        }
        let elem_count = (byte_len as u32) / elem_size.max(1);
        return Ok((temp, elem_count));
    }

    // 3. StructArray (from tachyon:unsafe allocArray<T>(n) / castArray<T>(ptr, n))
    if let Some((ptr, byte_len, _elem_len)) =
        inspect_struct_array(scope, val, obj, Some(elem_size))?
    {
        let alloc_size = byte_len.max(4) as u64;
        let mut raw = njvm_gpu_buf_t::default();
        let rc = unsafe { njvm_gpu_buf_alloc(alloc_size, &raw mut raw) };
        if rc != NJVM_GPU_OK {
            return Err(js_throw(
                scope,
                &format!(
                    "gpu.dispatch: GPU buffer allocation failed for '{arg_name}' ({rc}: {})",
                    gpu_err_str(rc)
                ),
            ));
        }
        let mut temp = TempGpuBuf {
            raw,
            byte_len,
            mutable,
            backing: HostBufferBacking::StructArray { ptr, byte_len },
        };
        if byte_len > 0 {
            let upload_rc = unsafe {
                njvm_gpu_buf_upload(&raw mut temp.raw, ptr.cast::<c_void>(), byte_len as u64, 0)
            };
            if upload_rc != NJVM_GPU_OK {
                return Err(js_throw(
                    scope,
                    &format!(
                        "gpu.dispatch: H2D upload failed for '{arg_name}' ({upload_rc}: {})",
                        gpu_err_str(upload_rc)
                    ),
                ));
            }
        }
        let elem_count = (byte_len as u32) / elem_size.max(1);
        return Ok((temp, elem_count));
    }

    Err(js_type_error(
        scope,
        &format!(
            "gpu.dispatch: buffer argument '{arg_name}' must be a GpuBuffer, TypedArray, ArrayBuffer, or StructArray"
        ),
    ))
}

/// Copies a mutable temporary GPU buffer back to its JS host array (D2H).
fn download_temp_buffer(scope: &mut Scope<'_>, temp: &TempGpuBuf) -> Result<(), RuntimeError> {
    if !temp.mutable || temp.byte_len == 0 {
        return Ok(());
    }
    match &temp.backing {
        HostBufferBacking::TypedArray {
            buffer,
            byte_offset,
            byte_len,
        } => {
            let mut host = vec![0u8; *byte_len];
            let rc = unsafe {
                njvm_gpu_buf_download(
                    &raw const temp.raw,
                    host.as_mut_ptr().cast::<c_void>(),
                    *byte_len as u64,
                    0,
                )
            };
            if rc != NJVM_GPU_OK {
                return Err(js_throw(
                    scope,
                    &format!(
                        "gpu.dispatch: D2H download failed ({rc}: {})",
                        gpu_err_str(rc)
                    ),
                ));
            }
            scope.write_array_buffer(buffer, *byte_offset, &host)?;
        }
        HostBufferBacking::ArrayBuffer { buffer, byte_len } => {
            let mut host = vec![0u8; *byte_len];
            let rc = unsafe {
                njvm_gpu_buf_download(
                    &raw const temp.raw,
                    host.as_mut_ptr().cast::<c_void>(),
                    *byte_len as u64,
                    0,
                )
            };
            if rc != NJVM_GPU_OK {
                return Err(js_throw(
                    scope,
                    &format!(
                        "gpu.dispatch: D2H download failed ({rc}: {})",
                        gpu_err_str(rc)
                    ),
                ));
            }
            scope.write_array_buffer(buffer, 0, &host)?;
        }
        HostBufferBacking::StructArray { ptr, byte_len } => {
            let rc = unsafe {
                njvm_gpu_buf_download(
                    &raw const temp.raw,
                    ptr.cast::<c_void>(),
                    *byte_len as u64,
                    0,
                )
            };
            if rc != NJVM_GPU_OK {
                return Err(js_throw(
                    scope,
                    &format!(
                        "gpu.dispatch: D2H download failed ({rc}: {})",
                        gpu_err_str(rc)
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Uploads a JS host array (`TypedArray`, `ArrayBuffer`, or `StructArray`) into `handle` at `dst_offset`.
fn upload_js_source_to_gpu_buf(
    scope: &mut Scope<'_>,
    handle: &GpuBufferHandle,
    src_val: &Value,
    dst_offset: usize,
) -> Result<(), RuntimeError> {
    let Some(obj) = src_val.as_object() else {
        return Err(js_type_error(
            scope,
            "GpuBuffer.upload: source must be a TypedArray, ArrayBuffer, or StructArray",
        ));
    };
    if let Some(view) = scope.typed_array_view(obj)? {
        let elem_bytes = typed_array_elem_bytes(view.kind);
        let byte_len = view.length.unwrap_or(0) * elem_bytes;
        let byte_offset = view.byte_offset;
        let res = scope.with_array_buffer_bytes(&view.buffer, |all| {
            let slice = all.get(byte_offset..byte_offset + byte_len).unwrap_or(&[]);
            handle.upload_slice(slice, dst_offset)
        })?;
        return res.map_err(|e| js_throw(scope, &e));
    }
    if scope.array_buffer_len(obj)?.is_some() {
        let res = scope.with_array_buffer_bytes(obj, |all| handle.upload_slice(all, dst_offset))?;
        return res.map_err(|e| js_throw(scope, &e));
    }
    if let Some((ptr, byte_len, _)) = inspect_struct_array(scope, src_val, obj, None)? {
        return unsafe { handle.upload_raw_ptr(ptr, byte_len, dst_offset) }
            .map_err(|e| js_throw(scope, &e));
    }
    Err(js_type_error(
        scope,
        "GpuBuffer.upload: source must be a TypedArray, ArrayBuffer, or StructArray",
    ))
}

/// Allocates a new `GpuBuffer` JS object from a `byteLength` or host array (`TypedArray`,
/// `ArrayBuffer`, `StructArray`).
fn construct_gpu_buffer(
    scope: &mut Scope<'_>,
    proto: &ObjectRef,
    arg: &Value,
    allow_number: bool,
) -> Result<Value, RuntimeError> {
    let handle = if allow_number && let Some(n) = arg.as_number() {
        if !n.is_finite() || n <= 0.0 {
            return Err(js_range_error(
                scope,
                "GpuBuffer: byteLength must be a positive finite number",
            ));
        }
        let byte_len = n as usize;
        GpuBufferHandle::alloc_zeroed(byte_len, byte_len).map_err(|e| js_throw(scope, &e))?
    } else if let Some(obj) = arg.as_object() {
        if let Some(view) = scope.typed_array_view(obj)? {
            let elem_bytes = typed_array_elem_bytes(view.kind);
            let elem_len = view.length.unwrap_or(0);
            let byte_len = elem_len * elem_bytes;
            let byte_offset = view.byte_offset;
            scope
                .with_array_buffer_bytes(&view.buffer, |all| {
                    let slice = all.get(byte_offset..byte_offset + byte_len).unwrap_or(&[]);
                    GpuBufferHandle::alloc_and_upload(slice, elem_len)
                })?
                .map_err(|e| js_throw(scope, &e))?
        } else if scope.array_buffer_len(obj)?.is_some() {
            scope
                .with_array_buffer_bytes(obj, |all| {
                    GpuBufferHandle::alloc_and_upload(all, all.len())
                })?
                .map_err(|e| js_throw(scope, &e))?
        } else if let Some((ptr, byte_len, elem_len)) = inspect_struct_array(scope, arg, obj, None)?
        {
            let h = GpuBufferHandle::alloc_zeroed(byte_len, elem_len)
                .map_err(|e| js_throw(scope, &e))?;
            unsafe { h.upload_raw_ptr(ptr, byte_len, 0) }.map_err(|e| js_throw(scope, &e))?;
            h
        } else {
            return Err(js_type_error(
                scope,
                "GpuBuffer: expected byteLength, TypedArray, ArrayBuffer, or StructArray",
            ));
        }
    } else {
        return Err(js_type_error(
            scope,
            "GpuBuffer: expected byteLength, TypedArray, ArrayBuffer, or StructArray",
        ));
    };

    let (byte_len, elem_len, device_addr) = {
        let inner = handle.inner.borrow();
        (inner.byte_len, inner.elem_len, inner.raw.device_addr)
    };
    let js_obj = scope.new_host_object(handle, Some(proto))?;
    set_data_prop(scope, &js_obj, "byteLength", Value::number(byte_len as f64))?;
    set_data_prop(scope, &js_obj, "length", Value::number(elem_len as f64))?;
    set_data_prop(
        scope,
        &js_obj,
        "deviceAddr",
        Value::number(device_addr as f64),
    )?;
    set_data_prop(scope, &js_obj, "freed", Value::Bool(false))?;
    Ok(Value::Object(js_obj))
}

fn parse_scalar_i64(val: &Value) -> i64 {
    match val {
        Value::Int(i) => i64::from(*i),
        Value::Float(f) => *f as i64,
        Value::BigInt(bi) => bi
            .to_string_radix(10)
            .ok()
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or_else(|| bi.to_f64() as i64),
        _ => 0,
    }
}

fn parse_scalar_u64(val: &Value) -> u64 {
    match val {
        Value::Int(i) => *i as u64,
        Value::Float(f) => *f as u64,
        Value::BigInt(bi) => bi
            .to_string_radix(10)
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or_else(|| bi.to_f64() as u64),
        _ => 0,
    }
}

fn install_gpu_buffer_class(ctx: &mut impl Js) -> Result<ObjectRef, RuntimeError> {
    let proto = ctx.new_object()?;

    // GpuBuffer.prototype.upload(src, dstOffset = 0) / .write(...)
    let upload_fn = ctx.new_function(
        FunctionOptions::new("upload").length(1),
        |scope: &mut Scope<'_>| -> Result<Value, RuntimeError> {
            let Some(handle) = scope.this_host_data::<GpuBufferHandle>()? else {
                return Err(js_type_error(scope, "GpuBuffer.upload: invalid receiver"));
            };
            let src = scope.arg(0);
            let dst_offset = if scope.argc() > 1 {
                let off = scope.arg(1).as_number().unwrap_or(0.0);
                if !off.is_finite() || off < 0.0 {
                    return Err(js_range_error(
                        scope,
                        "GpuBuffer.upload: dstOffset must be >= 0",
                    ));
                }
                off as usize
            } else {
                0
            };
            upload_js_source_to_gpu_buf(scope, &handle, &src, dst_offset)?;
            Ok(Value::Undefined)
        },
    )?;
    set_data_prop(
        ctx,
        &proto,
        "upload",
        Value::Object(upload_fn.as_object().clone()),
    )?;
    set_data_prop(ctx, &proto, "write", Value::Object(upload_fn.into_object()))?;

    // GpuBuffer.prototype.download(dst?, srcOffset = 0) / .read(...)
    let download_fn = ctx.new_function(
        FunctionOptions::new("download").length(0),
        |scope: &mut Scope<'_>| -> Result<Value, RuntimeError> {
            let Some(handle) = scope.this_host_data::<GpuBufferHandle>()? else {
                return Err(js_type_error(scope, "GpuBuffer.download: invalid receiver"));
            };
            let dst_val = if scope.argc() > 0 {
                scope.arg(0)
            } else {
                Value::Undefined
            };
            let src_offset = if scope.argc() > 1 {
                let off = scope.arg(1).as_number().unwrap_or(0.0);
                if !off.is_finite() || off < 0.0 {
                    return Err(js_range_error(
                        scope,
                        "GpuBuffer.download: srcOffset must be >= 0",
                    ));
                }
                off as usize
            } else {
                0
            };

            if matches!(dst_val, Value::Undefined | Value::Null) {
                let (_, total_len) = handle.device_info().map_err(|e| js_throw(scope, &e))?;
                if src_offset > total_len {
                    return Err(js_range_error(
                        scope,
                        "GpuBuffer.download: srcOffset exceeds buffer byteLength",
                    ));
                }
                let bytes = handle
                    .download_to_vec(src_offset, total_len - src_offset)
                    .map_err(|e| js_throw(scope, &e))?;
                let ab = scope.new_array_buffer(&bytes)?;
                let u8arr =
                    scope.new_typed_array(TypedArrayKind::Uint8, &ab, 0, Some(bytes.len()))?;
                return Ok(Value::Object(u8arr));
            }

            let Some(dst_obj) = dst_val.as_object() else {
                return Err(js_type_error(
                    scope,
                    "GpuBuffer.download: destination must be a TypedArray, ArrayBuffer, or StructArray",
                ));
            };

            if let Some(view) = scope.typed_array_view(dst_obj)? {
                let elem_bytes = typed_array_elem_bytes(view.kind);
                let byte_len = view.length.unwrap_or(0) * elem_bytes;
                let bytes = handle
                    .download_to_vec(src_offset, byte_len)
                    .map_err(|e| js_throw(scope, &e))?;
                scope.write_array_buffer(&view.buffer, view.byte_offset, &bytes)?;
                return Ok(dst_val);
            }
            if let Some(byte_len) = scope.array_buffer_len(dst_obj)? {
                let bytes = handle
                    .download_to_vec(src_offset, byte_len)
                    .map_err(|e| js_throw(scope, &e))?;
                scope.write_array_buffer(dst_obj, 0, &bytes)?;
                return Ok(dst_val);
            }
            if let Some((ptr, byte_len, _)) =
                inspect_struct_array(scope, &dst_val, dst_obj, None)?
            {
                unsafe { handle.download_raw_ptr(ptr, byte_len, src_offset) }
                    .map_err(|e| js_throw(scope, &e))?;
                return Ok(dst_val);
            }
            Err(js_type_error(
                scope,
                "GpuBuffer.download: destination must be a TypedArray, ArrayBuffer, or StructArray",
            ))
        },
    )?;
    set_data_prop(
        ctx,
        &proto,
        "download",
        Value::Object(download_fn.as_object().clone()),
    )?;
    set_data_prop(
        ctx,
        &proto,
        "read",
        Value::Object(download_fn.into_object()),
    )?;

    // GpuBuffer.prototype.free() / .destroy()
    let free_fn = ctx.new_function(
        FunctionOptions::new("free").length(0),
        |scope: &mut Scope<'_>| -> Result<Value, RuntimeError> {
            let Some(handle) = scope.this_host_data::<GpuBufferHandle>()? else {
                return Err(js_type_error(scope, "GpuBuffer.free: invalid receiver"));
            };
            handle.free_now();
            if let Value::Object(this_obj) = scope.this() {
                set_data_prop(scope, &this_obj, "byteLength", Value::Int(0))?;
                set_data_prop(scope, &this_obj, "length", Value::Int(0))?;
                set_data_prop(scope, &this_obj, "deviceAddr", Value::Int(0))?;
                set_data_prop(scope, &this_obj, "freed", Value::Bool(true))?;
            }
            Ok(Value::Undefined)
        },
    )?;
    set_data_prop(
        ctx,
        &proto,
        "free",
        Value::Object(free_fn.as_object().clone()),
    )?;
    set_data_prop(ctx, &proto, "destroy", Value::Object(free_fn.into_object()))?;

    // Constructor: new GpuBuffer(byteLength | TypedArray | ArrayBuffer | StructArray)
    let ctor_fn = ctx.new_function(
        FunctionOptions::new("GpuBuffer")
            .length(1)
            .constructor()
            .data(vec![Value::Object(proto.clone())]),
        |scope: &mut Scope<'_>| -> Result<Value, RuntimeError> {
            let proto_val = scope.data(0);
            let Some(proto_obj) = proto_val.as_object() else {
                return Err(js_throw(scope, "GpuBuffer prototype missing"));
            };
            let arg = scope.arg(0);
            construct_gpu_buffer(scope, proto_obj, &arg, true)
        },
    )?;
    let ctor_obj = ctor_fn.into_object();

    // Link prototype <-> constructor so `buf instanceof GpuBuffer` works
    set_data_prop(ctx, &ctor_obj, "prototype", Value::Object(proto.clone()))?;
    set_data_prop(ctx, &proto, "constructor", Value::Object(ctor_obj.clone()))?;

    // GpuBuffer.alloc(byteLength)
    let alloc_fn = ctx.new_function(
        FunctionOptions::new("alloc")
            .length(1)
            .data(vec![Value::Object(proto.clone())]),
        |scope: &mut Scope<'_>| -> Result<Value, RuntimeError> {
            let proto_val = scope.data(0);
            let Some(proto_obj) = proto_val.as_object() else {
                return Err(js_throw(scope, "GpuBuffer prototype missing"));
            };
            let arg = scope.arg(0);
            if arg.as_number().is_none() {
                return Err(js_type_error(
                    scope,
                    "GpuBuffer.alloc: byteLength must be a number",
                ));
            }
            construct_gpu_buffer(scope, proto_obj, &arg, true)
        },
    )?;
    set_data_prop(
        ctx,
        &ctor_obj,
        "alloc",
        Value::Object(alloc_fn.into_object()),
    )?;

    // GpuBuffer.from(TypedArray | ArrayBuffer | StructArray)
    let from_fn = ctx.new_function(
        FunctionOptions::new("from")
            .length(1)
            .data(vec![Value::Object(proto)]),
        |scope: &mut Scope<'_>| -> Result<Value, RuntimeError> {
            let proto_val = scope.data(0);
            let Some(proto_obj) = proto_val.as_object() else {
                return Err(js_throw(scope, "GpuBuffer prototype missing"));
            };
            let arg = scope.arg(0);
            construct_gpu_buffer(scope, proto_obj, &arg, false)
        },
    )?;
    set_data_prop(ctx, &ctor_obj, "from", Value::Object(from_fn.into_object()))?;

    Ok(ctor_obj)
}

/// Installs the `"tachyon:gpu"` built-in module and `globalThis.tachyonGpu` on `runtime`.
pub fn install_gpu_module(runtime: &Runtime) -> Result<GpuRuntime, RuntimeError> {
    let gpu_rt = GpuRuntime::new();
    let mut ctx = runtime.context();
    let root_obj = ctx.new_object()?;

    let gpu_buffer_ctor = install_gpu_buffer_class(&mut ctx)?;
    set_data_prop(
        &mut ctx,
        &root_obj,
        "GpuBuffer",
        Value::Object(gpu_buffer_ctor.clone()),
    )?;

    // gpu._registerModule(source)
    let rt_reg = gpu_rt.clone();
    let register_mod_fn = ctx.new_function(
        FunctionOptions::new("_registerModule").length(1),
        move |scope: &mut Scope<'_>| -> Result<Value, RuntimeError> {
            let src_val = scope.arg(0);
            let source = match src_val {
                Value::String(s) => s.to_utf8_lossy(),
                _ => String::new(),
            };
            let mod_obj = scope.new_object()?;
            let rt_k = rt_reg.clone();
            let src_rc = Rc::new(source);

            let kernel_fn = scope.new_function(
                FunctionOptions::new("kernel").length(3),
                move |scope: &mut Scope<'_>| -> Result<Value, RuntimeError> {
                    let kname = match scope.arg(0) {
                        Value::String(s) => s.to_utf8_lossy(),
                        _ => return Err(js_throw(scope, "kernel name must be a string")),
                    };
                    let wg_val = scope.arg(1);
                    let params_val = scope.arg(2);
                    let params = if let Some(pobj) = params_val.as_object() {
                        parse_params_meta(scope, pobj)?
                    } else {
                        Vec::new()
                    };
                    let kobj = scope.new_object()?;
                    set_data_prop(
                        scope,
                        &kobj,
                        "name",
                        Value::String(JsString::try_from_utf8(&kname)?),
                    )?;
                    set_data_prop(scope, &kobj, "workgroupSize", wg_val)?;

                    // kernel.dispatch(grid, ...args) -> in-process njvm-gpu-rt dispatch
                    let rt_disp = rt_k.clone();
                    let src_disp = Rc::clone(&src_rc);
                    let name_disp = kname.clone();
                    let params_rc = Rc::new(params);
                    let dispatch_fn = scope.new_function(
                        FunctionOptions::new("dispatch").length(1),
                        move |scope: &mut Scope<'_>| -> Result<Value, RuntimeError> {
                            let grid_val = scope.arg(0);
                            let grid = parse_grid(scope, &grid_val)?;
                            let argc = scope.argc();
                            if argc < 1 + params_rc.len() {
                                return Err(js_throw(
                                    scope,
                                    &format!(
                                        "GPU kernel '{name_disp}'.dispatch expects {} kernel args, got {}",
                                        params_rc.len(),
                                        argc.saturating_sub(1)
                                    ),
                                ));
                            }
                            let cached = rt_disp
                                .get_or_compile(&src_disp, &name_disp)
                                .map_err(|e| js_throw(scope, &e))?;

                            let mut temp_buffers: Vec<TempGpuBuf> = Vec::new();
                            let mut dispatch_args: Vec<DispatchArg> =
                                Vec::with_capacity(params_rc.len());

                            for (i, p) in params_rc.iter().enumerate() {
                                let val = scope.arg(1 + i);
                                match &p.kind {
                                    ParamMetaKind::Scalar(tag) => {
                                        let s = match tag.as_str() {
                                            "i8" | "i16" | "i32" => ScalarDispatchArg::I32(
                                                val.as_number().unwrap_or(0.0) as i32,
                                            ),
                                            "u8" | "u16" | "u32" => ScalarDispatchArg::U32(
                                                val.as_number().unwrap_or(0.0) as u32,
                                            ),
                                            "bool" => {
                                                ScalarDispatchArg::U32(u32::from(val.to_boolean()))
                                            }
                                            "i64" => ScalarDispatchArg::I64(parse_scalar_i64(&val)),
                                            "u64" => ScalarDispatchArg::U64(parse_scalar_u64(&val)),
                                            "f64" => {
                                                ScalarDispatchArg::F64(val.as_number().unwrap_or(0.0))
                                            }
                                            _ => ScalarDispatchArg::F32(
                                                val.as_number().unwrap_or(0.0) as f32,
                                            ),
                                        };
                                        dispatch_args.push(DispatchArg::Scalar(s));
                                    }
                                    ParamMetaKind::Buffer {
                                        _elem: _,
                                        elem_size,
                                        mutable,
                                    } => {
                                        let Some(obj) = val.as_object() else {
                                            return Err(js_type_error(
                                                scope,
                                                &format!(
                                                    "gpu.dispatch: buffer argument '{}' must be a GpuBuffer, TypedArray, ArrayBuffer, or StructArray",
                                                    p.name
                                                ),
                                            ));
                                        };
                                        // Fast path: explicit device-resident GpuBuffer (zero H2D/D2H)
                                        if let Some(gpu_buf) =
                                            scope.host_data::<GpuBufferHandle>(obj)?
                                        {
                                            let (device_addr, byte_len) = gpu_buf
                                                .device_info()
                                                .map_err(|e| js_throw(scope, &e))?;
                                            let elem_count =
                                                (byte_len as u32) / (*elem_size).max(1);
                                            dispatch_args.push(DispatchArg::Buffer {
                                                device_addr,
                                                elem_count,
                                            });
                                        } else {
                                            // Host array path: auto H2D before dispatch, auto D2H if mutable
                                            let (temp, elem_count) = stage_host_buffer_for_dispatch(
                                                scope,
                                                &val,
                                                obj,
                                                *elem_size,
                                                *mutable,
                                                &p.name,
                                            )?;
                                            let device_addr = temp.raw.device_addr;
                                            temp_buffers.push(temp);
                                            dispatch_args.push(DispatchArg::Buffer {
                                                device_addr,
                                                elem_count,
                                            });
                                        }
                                    }
                                }
                            }

                            let param_bytes = pack_dispatch_params(&dispatch_args);
                            let rc = unsafe {
                                njvm_gpu_dispatch(
                                    cached.desc_ptr,
                                    grid[0],
                                    grid[1],
                                    grid[2],
                                    if param_bytes.is_empty() {
                                        std::ptr::null()
                                    } else {
                                        param_bytes.as_ptr().cast::<c_void>()
                                    },
                                    param_bytes.len() as u32,
                                )
                            };
                            if rc != NJVM_GPU_OK {
                                return Err(js_throw(
                                    scope,
                                    &format!(
                                        "GPU kernel '{name_disp}' dispatch failed ({rc}: {})",
                                        gpu_err_str(rc)
                                    ),
                                ));
                            }

                            for temp in &temp_buffers {
                                download_temp_buffer(scope, temp)?;
                            }
                            Ok(Value::Undefined)
                        },
                    )?;
                    set_data_prop(
                        scope,
                        &kobj,
                        "dispatch",
                        Value::Object(dispatch_fn.into_object()),
                    )?;
                    Ok(Value::Object(kobj))
                },
            )?;
            set_data_prop(
                scope,
                &mod_obj,
                "kernel",
                Value::Object(kernel_fn.into_object()),
            )?;
            Ok(Value::Object(mod_obj))
        },
    )?;
    set_data_prop(
        &mut ctx,
        &root_obj,
        "_registerModule",
        Value::Object(register_mod_fn.into_object()),
    )?;

    // gpu._shared(name, elem, elemSize, count)
    let shared_fn = ctx.new_function(
        FunctionOptions::new("_shared").length(4),
        |scope: &mut Scope<'_>| -> Result<Value, RuntimeError> {
            let a0 = scope.arg(0);
            let a1 = scope.arg(1);
            let a2 = scope.arg(2);
            let a3 = scope.arg(3);
            let o = scope.new_object()?;
            set_data_prop(scope, &o, "name", a0)?;
            set_data_prop(scope, &o, "elem", a1)?;
            set_data_prop(scope, &o, "elemSize", a2)?;
            set_data_prop(scope, &o, "length", a3)?;
            Ok(Value::Object(o))
        },
    )?;
    set_data_prop(
        &mut ctx,
        &root_obj,
        "_shared",
        Value::Object(shared_fn.into_object()),
    )?;

    // gpu.available() -> boolean
    let avail_fn = ctx.new_function(
        FunctionOptions::new("available").length(0),
        |_scope: &mut Scope<'_>| -> Result<Value, RuntimeError> {
            Ok(Value::Bool(gpu_available()))
        },
    )?;
    set_data_prop(
        &mut ctx,
        &root_obj,
        "available",
        Value::Object(avail_fn.into_object()),
    )?;

    // gpu.info() -> { available: boolean, backend: string }
    let info_fn = ctx.new_function(
        FunctionOptions::new("info").length(0),
        |scope: &mut Scope<'_>| -> Result<Value, RuntimeError> {
            let o = scope.new_object()?;
            let avail = gpu_available();
            let backend = if cfg!(target_os = "macos") {
                "metal"
            } else if cfg!(any(target_os = "linux", target_os = "windows")) {
                "vulkan"
            } else {
                "unsupported"
            };
            set_data_prop(scope, &o, "available", Value::Bool(avail))?;
            set_data_prop(
                scope,
                &o,
                "backend",
                Value::String(JsString::try_from_utf8(backend)?),
            )?;
            Ok(Value::Object(o))
        },
    )?;
    set_data_prop(
        &mut ctx,
        &root_obj,
        "info",
        Value::Object(info_fn.into_object()),
    )?;

    // Sub-namespaces for named imports: { gpu, GpuBuffer, sync, atomic } from "tachyon:gpu"
    let sync_obj = ctx.new_object()?;
    let atomic_obj = ctx.new_object()?;
    set_data_prop(&mut ctx, &root_obj, "gpu", Value::Object(root_obj.clone()))?;
    set_data_prop(&mut ctx, &root_obj, "sync", Value::Object(sync_obj.clone()))?;
    set_data_prop(
        &mut ctx,
        &root_obj,
        "atomic",
        Value::Object(atomic_obj.clone()),
    )?;

    // Install globalThis.tachyonGpu
    let global = ctx.global_object()?;
    set_data_prop(
        &mut ctx,
        &global,
        "tachyonGpu",
        Value::Object(root_obj.clone()),
    )?;

    // Register built-in ES module "tachyon:gpu"
    runtime.register_builtin_module(
        "tachyon:gpu",
        vec![
            ("default".to_owned(), Value::Object(root_obj.clone())),
            ("gpu".to_owned(), Value::Object(root_obj)),
            ("GpuBuffer".to_owned(), Value::Object(gpu_buffer_ctor)),
            ("sync".to_owned(), Value::Object(sync_obj)),
            ("atomic".to_owned(), Value::Object(atomic_obj)),
        ],
    )?;

    Ok(gpu_rt)
}
