//! Layered GPU execution runtime for Tachyon (`"tachyon:gpu"` + global `tachyonGpu`).
//!
//! - Under `feature = "runtime"` alone: dispatches precompiled SPIR-V / Metal kernels
//!   with zero NJVM compiler dependency.
//! - Under `feature = "jit"`: compiles `//@tachyon kernel` TypeScript modules on first
//!   dispatch (or `.toSpirv()` / `.toMetal()`) via `njvm-gpu-lower` + `njvm-spirv` +
//!   `njvm-metal`, caching compiled binaries per `(source, kernel_name)`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use tachyon::engine::api::core::{
    FunctionOptions, Js, JsString, NativeErrorKind, ObjectRef, OrdinaryPropertyDescriptor,
    PropertyKey, Runtime, RuntimeError, Scope, TypedArrayKind, Value,
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Precompiled or JIT-compiled GPU kernel binary cache entry.
#[derive(Clone, Debug)]
pub struct CachedKernel {
    pub name: String,
    pub workgroup_size: [u32; 3],
    pub spirv: Vec<u8>,
    pub metal: Option<String>,
    pub metal_error: Option<String>,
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
    /// Cached compiled kernels keyed by `(module_source_or_id, kernel_name)`.
    compiled: HashMap<(String, String), CachedKernel>,
    /// Precompiled kernels registered by AOT images, keyed by kernel name.
    precompiled: HashMap<String, CachedKernel>,
    /// Cached path to the Vulkan compute runner executable.
    vk_runner: Option<PathBuf>,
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

    /// Registers a precompiled SPIR-V / Metal kernel (used by AOT images without JIT).
    pub fn register_precompiled(&self, kernel: CachedKernel) {
        self.state
            .borrow_mut()
            .precompiled
            .insert(kernel.name.clone(), kernel);
    }

    /// Attaches precompiled Metal MSL source to an already-registered kernel.
    pub fn attach_precompiled_metal(&self, name: &str, msl: String) {
        if let Some(k) = self.state.borrow_mut().precompiled.get_mut(name) {
            k.metal = Some(msl);
            k.metal_error = None;
        }
    }

    /// Ensures `kernel_name` from `source` is compiled (or found in precompiled cache).
    fn get_or_compile(&self, source: &str, kernel_name: &str) -> Result<CachedKernel, String> {
        let key = (source.to_owned(), kernel_name.to_owned());
        if let Some(k) = self.state.borrow().compiled.get(&key) {
            return Ok(k.clone());
        }
        if let Some(k) = self.state.borrow().precompiled.get(kernel_name) {
            return Ok(k.clone());
        }
        #[cfg(feature = "jit")]
        {
            let compiled = crate::lower::compile_ts_gpu_module("<gpu>.ts", source)?;
            let mut st = self.state.borrow_mut();
            let mut found = None;
            for k in compiled.kernels {
                let entry = CachedKernel {
                    name: k.spec.name.clone(),
                    workgroup_size: k.spec.workgroup_size,
                    spirv: k.spirv,
                    metal: k.metal,
                    metal_error: k.metal_error,
                };
                if entry.name == kernel_name {
                    found = Some(entry.clone());
                }
                st.compiled
                    .insert((source.to_owned(), entry.name.clone()), entry);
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

    fn resolve_vk_runner(&self) -> Result<PathBuf, String> {
        if let Some(p) = self.state.borrow().vk_runner.clone()
            && p.exists()
        {
            return Ok(p);
        }
        let runner = locate_or_build_vk_runner()?;
        self.state.borrow_mut().vk_runner = Some(runner.clone());
        Ok(runner)
    }
}

/// Locates `njvm-vk-run.exe` (via `NJVM_VK_RUN`, `/tmp/njvm-vk-run.exe`, or building from
/// sibling NJVM checkout on WSL2 with Windows clang.exe).
pub fn locate_or_build_vk_runner() -> Result<PathBuf, String> {
    if let Ok(p) = std::env::var("NJVM_VK_RUN") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Ok(pb);
        }
    }
    let cached = PathBuf::from("/tmp/njvm-vk-run.exe");
    if cached.exists() {
        return Ok(cached);
    }
    let win_clang = Path::new("/mnt/c/Program Files/LLVM/bin/clang.exe");
    if win_clang.exists() {
        let candidates = [
            "/home/lemonhx/NJVM/tools/njvm-vk-run/njvm-vk-run.c",
            "/home/lemonhx/NJVM-gpu-67/tools/njvm-vk-run/njvm-vk-run.c",
            "/home/lemonhx/NJVM-gpu-66/tools/njvm-vk-run/njvm-vk-run.c",
        ];
        if let Some(src) = candidates.iter().find(|p| Path::new(p).exists()) {
            let src_win = wslpath_w(Path::new(src))?;
            let out_win = wslpath_w(&cached)?;
            let out = Command::new(win_clang)
                .args(["-O2", "-o", &out_win, &src_win])
                .output()
                .map_err(|e| format!("failed to run clang.exe: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "failed to build njvm-vk-run.exe: {}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&cached, std::fs::Permissions::from_mode(0o755));
            }
            return Ok(cached);
        }
    }
    Err("no Vulkan compute runner found (set NJVM_VK_RUN)".to_owned())
}

fn wslpath_w(p: &Path) -> Result<String, String> {
    let out = Command::new("wslpath")
        .arg("-w")
        .arg(p)
        .output()
        .map_err(|e| format!("wslpath failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "wslpath -w {} failed: {}",
            p.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn is_windows_exe(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
}

fn runner_path_arg(runner: &Path, path: &Path) -> Result<String, String> {
    if cfg!(unix) && is_windows_exe(runner) {
        wslpath_w(path)
    } else {
        Ok(path.to_string_lossy().into_owned())
    }
}

/// Query GPU device availability via the active runner.
pub fn query_gpu_info(gpu_rt: &GpuRuntime) -> Result<String, String> {
    let runner = gpu_rt.resolve_vk_runner()?;
    let out = Command::new(&runner)
        .arg("--info")
        .output()
        .map_err(|e| format!("failed to run {}: {e}", runner.display()))?;
    if !out.status.success() {
        return Err(format!(
            "GPU info query failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

/// A buffer argument prepared for GPU dispatch.
struct BufferArg {
    name: String,
    bytes: Vec<u8>,
    elem_count: u32,
    mutable: bool,
    backing: BufferBacking,
}

enum BufferBacking {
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
        obj: ObjectRef,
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
    Buffer(usize), // index into buffers vec
}

fn dispatch_spirv(
    runner: &Path,
    spv: &[u8],
    entry: &str,
    grid: [u32; 3],
    buffers: &mut [BufferArg],
    args: &[DispatchArg],
) -> Result<(), String> {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let work_dir = std::env::temp_dir().join(format!("tachyon-gpu-{}-{seq}", std::process::id()));
    std::fs::create_dir_all(&work_dir)
        .map_err(|e| format!("failed to create GPU temp dir: {e}"))?;

    let res = (|| -> Result<(), String> {
        let spv_path = work_dir.join("kernel.spv");
        std::fs::write(&spv_path, spv).map_err(|e| format!("failed to write kernel.spv: {e}"))?;

        let mut cmd = Command::new(runner);
        cmd.arg(runner_path_arg(runner, &spv_path)?)
            .arg("--entry")
            .arg(entry)
            .arg("--grid")
            .arg(grid[0].to_string())
            .arg(grid[1].to_string())
            .arg(grid[2].to_string());

        let mut out_paths: Vec<Option<PathBuf>> = Vec::with_capacity(buffers.len());
        for (i, b) in buffers.iter().enumerate() {
            let in_path = work_dir.join(format!("buf_{i}_in.bin"));
            let byte_size = b.bytes.len().max(4);
            let mut padded = b.bytes.clone();
            if padded.len() < byte_size {
                padded.resize(byte_size, 0);
            }
            std::fs::write(&in_path, &padded)
                .map_err(|e| format!("failed to write buffer input: {e}"))?;
            let in_arg = runner_path_arg(runner, &in_path)?;
            let mut spec = format!("{}:{}:in={in_arg}", b.name, byte_size);
            if b.mutable {
                let out_path = work_dir.join(format!("buf_{i}_out.bin"));
                let out_arg = runner_path_arg(runner, &out_path)?;
                spec.push_str(&format!(",out={out_arg}"));
                out_paths.push(Some(out_path));
            } else {
                out_paths.push(None);
            }
            cmd.arg("--buf").arg(spec);
        }

        for a in args {
            match a {
                DispatchArg::Scalar(s) => {
                    let s_arg = match s {
                        ScalarDispatchArg::I32(v) => format!("i32:{v}"),
                        ScalarDispatchArg::U32(v) => format!("u32:{v}"),
                        ScalarDispatchArg::I64(v) => format!("u64:{}", *v as u64),
                        ScalarDispatchArg::U64(v) => format!("u64:{v}"),
                        ScalarDispatchArg::F32(v) => format!("f32:{v}"),
                        ScalarDispatchArg::F64(v) => format!("u64:{}", v.to_bits()),
                    };
                    cmd.arg("--arg").arg(s_arg);
                }
                DispatchArg::Buffer(bi) => {
                    let b = &buffers[*bi];
                    cmd.arg("--arg")
                        .arg(format!("ptr:{}", b.name))
                        .arg("--arg")
                        .arg(format!("u32:{}", b.elem_count));
                }
            }
        }

        let out = cmd
            .output()
            .map_err(|e| format!("failed to invoke GPU runner {}: {e}", runner.display()))?;
        if !out.status.success() {
            return Err(format!(
                "GPU dispatch failed (status {:?}):
stdout: {}
stderr: {}",
                out.status.code(),
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            ));
        }

        for (i, b) in buffers.iter_mut().enumerate() {
            if let Some(ref out_path) = out_paths[i] {
                let got = std::fs::read(out_path)
                    .map_err(|e| format!("failed to read GPU output buffer: {e}"))?;
                let copy_len = b.bytes.len().min(got.len());
                b.bytes[..copy_len].copy_from_slice(&got[..copy_len]);
            }
        }
        Ok(())
    })();

    let _ = std::fs::remove_dir_all(&work_dir);
    res
}

// ---------------- JS Binding Installation ----------------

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

fn read_js_buffer(
    scope: &mut Scope<'_>,
    val: &Value,
    elem_size: u32,
    mutable: bool,
    arg_name: &str,
) -> Result<BufferArg, RuntimeError> {
    let Some(obj) = val.as_object() else {
        return Err(js_throw(
            scope,
            &format!(
                "gpu.dispatch: buffer argument '{arg_name}' must be a TypedArray, ArrayBuffer, or StructArray"
            ),
        ));
    };

    // 1. TypedArray
    if let Some(view) = scope.typed_array_view(obj)? {
        let elem_bytes = match view.kind {
            TypedArrayKind::Int8 | TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => 1,
            TypedArrayKind::Int16 | TypedArrayKind::Uint16 => 2,
            TypedArrayKind::Int32 | TypedArrayKind::Uint32 | TypedArrayKind::Float32 => 4,
            TypedArrayKind::Float64 | TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => 8,
            #[allow(unreachable_patterns)]
            _ => 4,
        };
        let len_elems = view.length.unwrap_or(0);
        let byte_len = len_elems * elem_bytes;
        let byte_offset = view.byte_offset;
        let bytes = scope.with_array_buffer_bytes(&view.buffer, |all| {
            all.get(byte_offset..byte_offset + byte_len)
                .unwrap_or(&[])
                .to_vec()
        })?;
        let elem_count = (byte_len as u32) / elem_size.max(1);
        return Ok(BufferArg {
            name: arg_name.to_owned(),
            bytes,
            elem_count,
            mutable,
            backing: BufferBacking::TypedArray {
                buffer: view.buffer,
                byte_offset,
                byte_len,
            },
        });
    }

    // 2. ArrayBuffer
    if let Some(byte_len) = scope.array_buffer_len(obj)? {
        let bytes = scope.with_array_buffer_bytes(obj, |all| all.to_vec())?;
        let elem_count = (byte_len as u32) / elem_size.max(1);
        return Ok(BufferArg {
            name: arg_name.to_owned(),
            bytes,
            elem_count,
            mutable,
            backing: BufferBacking::ArrayBuffer {
                buffer: obj.clone(),
                byte_len,
            },
        });
    }

    // 3. StructArray (from tachyon:unsafe allocArray<T>(n)) via tachyonUnsafe.addrOf + length
    let global = scope.global_object()?;
    let unsafe_val = get_prop_str(scope, &global, "tachyonUnsafe")?;
    if let Some(uobj) = unsafe_val.as_object() {
        let length_val = get_prop_str(scope, obj, "length")?;
        if let Some(n) = length_val.as_number() {
            let addr_fn = get_prop_str(scope, uobj, "addrOf")?;
            let read_u8 = get_prop_str(scope, uobj, "readU8")?;
            if let (Some(addr_obj), Some(read_obj)) = (addr_fn.as_object(), read_u8.as_object())
                && let (Some(addr_fn_c), Some(read_fn_c)) =
                    (scope.as_callable(addr_obj)?, scope.as_callable(read_obj)?)
            {
                let addr_val =
                    scope.call(&addr_fn_c, unsafe_val.clone(), std::slice::from_ref(val))?;
                let byte_len = (n as usize) * (elem_size as usize);
                let mut bytes = Vec::with_capacity(byte_len);
                for off in 0..byte_len {
                    let b = scope.call(
                        &read_fn_c,
                        unsafe_val.clone(),
                        &[addr_val.clone(), Value::number(off as f64)],
                    )?;
                    bytes.push(b.as_number().unwrap_or(0.0) as u8);
                }
                return Ok(BufferArg {
                    name: arg_name.to_owned(),
                    bytes,
                    elem_count: n as u32,
                    mutable,
                    backing: BufferBacking::StructArray {
                        obj: obj.clone(),
                        byte_len,
                    },
                });
            }
        }
    }

    Err(js_throw(
        scope,
        &format!(
            "gpu.dispatch: argument '{arg_name}' is not a valid TypedArray, ArrayBuffer, or StructArray"
        ),
    ))
}

fn write_js_buffer(scope: &mut Scope<'_>, b: &BufferArg) -> Result<(), RuntimeError> {
    if !b.mutable {
        return Ok(());
    }
    match &b.backing {
        BufferBacking::TypedArray {
            buffer,
            byte_offset,
            byte_len,
        } => {
            let len = (*byte_len).min(b.bytes.len());
            scope.write_array_buffer(buffer, *byte_offset, &b.bytes[..len])?;
        }
        BufferBacking::ArrayBuffer { buffer, byte_len } => {
            let len = (*byte_len).min(b.bytes.len());
            scope.write_array_buffer(buffer, 0, &b.bytes[..len])?;
        }
        BufferBacking::StructArray { obj, byte_len } => {
            let global = scope.global_object()?;
            let unsafe_val = get_prop_str(scope, &global, "tachyonUnsafe")?;
            if let Some(uobj) = unsafe_val.as_object() {
                let addr_fn = get_prop_str(scope, uobj, "addrOf")?;
                let write_u8 = get_prop_str(scope, uobj, "writeU8")?;
                if let (Some(addr_obj), Some(write_obj)) =
                    (addr_fn.as_object(), write_u8.as_object())
                    && let (Some(addr_fn_c), Some(write_fn_c)) =
                        (scope.as_callable(addr_obj)?, scope.as_callable(write_obj)?)
                {
                    let obj_val = Value::Object(obj.clone());
                    let addr_val = scope.call(&addr_fn_c, unsafe_val.clone(), &[obj_val])?;
                    let len = (*byte_len).min(b.bytes.len());
                    for (off, &byte) in b.bytes[..len].iter().enumerate() {
                        scope.call(
                            &write_fn_c,
                            unsafe_val.clone(),
                            &[
                                addr_val.clone(),
                                Value::number(off as f64),
                                Value::number(f64::from(byte)),
                            ],
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Installs the `"tachyon:gpu"` built-in module and `globalThis.tachyonGpu` on `runtime`.
pub fn install_gpu_module(runtime: &Runtime) -> Result<GpuRuntime, RuntimeError> {
    let gpu_rt = GpuRuntime::new();
    let mut ctx = runtime.context();
    let root_obj = ctx.new_object()?;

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
                    set_data_prop(scope, &kobj, "name", Value::String(JsString::try_from_utf8(&kname)?))?;
                    set_data_prop(scope, &kobj, "workgroupSize", wg_val)?;

                    // kernel.toSpirv()
                    let rt_spv = rt_k.clone();
                    let src_spv = Rc::clone(&src_rc);
                    let name_spv = kname.clone();
                    let to_spirv_fn = scope.new_function(
                        FunctionOptions::new("toSpirv").length(0),
                        move |scope: &mut Scope<'_>| -> Result<Value, RuntimeError> {
                            let cached = rt_spv
                                .get_or_compile(&src_spv, &name_spv)
                                .map_err(|e| js_throw(scope, &e))?;
                            let ab = scope.new_array_buffer(&cached.spirv)?;
                            let ta = scope.new_typed_array(
                                tachyon::engine::api::core::TypedArrayKind::Uint8,
                                &ab,
                                0,
                                Some(cached.spirv.len()),
                            )?;
                            Ok(Value::Object(ta))
                        },
                    )?;
                    set_data_prop(scope, &kobj, "toSpirv", Value::Object(to_spirv_fn.into_object()))?;

                    // kernel.toMetal()
                    let rt_msl = rt_k.clone();
                    let src_msl = Rc::clone(&src_rc);
                    let name_msl = kname.clone();
                    let to_metal_fn = scope.new_function(
                        FunctionOptions::new("toMetal").length(0),
                        move |scope: &mut Scope<'_>| -> Result<Value, RuntimeError> {
                            let cached = rt_msl
                                .get_or_compile(&src_msl, &name_msl)
                                .map_err(|e| js_throw(scope, &e))?;
                            match cached.metal {
                                Some(msl) => Ok(Value::String(JsString::try_from_utf8(&msl)?)),
                                None => Err(js_throw(
                                    scope,
                                    &cached
                                        .metal_error
                                        .unwrap_or_else(|| "Metal MSL unavailable".to_owned()),
                                )),
                            }
                        },
                    )?;
                    set_data_prop(scope, &kobj, "toMetal", Value::Object(to_metal_fn.into_object()))?;

                    // kernel.dispatch(grid, ...args)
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
                            let runner = rt_disp
                                .resolve_vk_runner()
                                .map_err(|e| js_throw(scope, &e))?;

                            let mut buffers = Vec::new();
                            let mut dispatch_args = Vec::new();
                            for (i, p) in params_rc.iter().enumerate() {
                                let val = scope.arg(1 + i);
                                match &p.kind {
                                    ParamMetaKind::Scalar(tag) => {
                                        let n = val.as_number().unwrap_or(0.0);
                                        let s = match tag.as_str() {
                                            "i8" | "i16" | "i32" => ScalarDispatchArg::I32(n as i32),
                                            "u8" | "u16" | "u32" => ScalarDispatchArg::U32(n as u32),
                                            "bool" => ScalarDispatchArg::U32(u32::from(val.to_boolean())),
                                            "i64" => ScalarDispatchArg::I64(n as i64),
                                            "u64" => ScalarDispatchArg::U64(n as u64),
                                            "f64" => ScalarDispatchArg::F64(n),
                                            _ => ScalarDispatchArg::F32(n as f32),
                                        };
                                        dispatch_args.push(DispatchArg::Scalar(s));
                                    }
                                    ParamMetaKind::Buffer {
                                        _elem: _,
                                        elem_size,
                                        mutable,
                                    } => {
                                        let buf = read_js_buffer(
                                            scope,
                                            &val,
                                            *elem_size,
                                            *mutable,
                                            &p.name,
                                        )?;
                                        let bi = buffers.len();
                                        buffers.push(buf);
                                        dispatch_args.push(DispatchArg::Buffer(bi));
                                    }
                                }
                            }

                            dispatch_spirv(
                                &runner,
                                &cached.spirv,
                                &name_disp,
                                grid,
                                &mut buffers,
                                &dispatch_args,
                            )
                            .map_err(|e| js_throw(scope, &e))?;

                            for b in &buffers {
                                write_js_buffer(scope, b)?;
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

    // gpu.info()
    let rt_info = gpu_rt.clone();
    let info_fn = ctx.new_function(
        FunctionOptions::new("info").length(0),
        move |scope: &mut Scope<'_>| -> Result<Value, RuntimeError> {
            let o = scope.new_object()?;
            match query_gpu_info(&rt_info) {
                Ok(txt) => {
                    set_data_prop(scope, &o, "available", Value::Bool(true))?;
                    set_data_prop(
                        scope,
                        &o,
                        "devices",
                        Value::String(JsString::try_from_utf8(&txt)?),
                    )?;
                }
                Err(e) => {
                    set_data_prop(scope, &o, "available", Value::Bool(false))?;
                    set_data_prop(
                        scope,
                        &o,
                        "error",
                        Value::String(JsString::try_from_utf8(&e)?),
                    )?;
                }
            }
            Ok(Value::Object(o))
        },
    )?;
    set_data_prop(
        &mut ctx,
        &root_obj,
        "info",
        Value::Object(info_fn.into_object()),
    )?;

    // Sub-namespaces for named imports: { gpu, sync, atomic } from "tachyon:gpu"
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
            ("sync".to_owned(), Value::Object(sync_obj)),
            ("atomic".to_owned(), Value::Object(atomic_obj)),
        ],
    )?;

    Ok(gpu_rt)
}
