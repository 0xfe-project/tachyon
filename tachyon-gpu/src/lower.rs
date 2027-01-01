//! Lowering TypeScript `//@tachyon kernel` + `//@tachyon shared` + pure helper functions
//! directly from `tsrs_ast` into NJVM-IR v2 (`TargetLayout::gpu64()`), then compiling
//! through `njvm-gpu-lower` into the single target-native shader format
//! (`njvm::spirv` SPIR-V 1.5 for Linux/Windows, `njvm::metal` MSL 3.x for macOS/iOS).

use std::collections::{HashMap, HashSet};

use njvm::gpu_embed::{NJVM_GPU_FORMAT_MSL, NJVM_GPU_FORMAT_SPIRV};
use njvm_gpu_lower::{LowerOptions, lower_module_to_gpu, verify_gpu_module};
use njvm_ir::{
    AbiType, AtomicOp, BinaryOp, CallCSig, ConstVal, Expr, Function, FunctionType, GpuBarrierKind,
    GpuBuiltin, GpuKernel, GpuScope, GpuSharedVar, MemType, Module, Op, TargetLayout, Type,
    UnaryOp,
};
use tachyon_frontend::gpu::{
    GpuElementType, GpuKernelSpec, GpuParamType, GpuScalarType, GpuSharedSpec,
    collect_gpu_metadata_checked,
};
use tachyon_frontend::struct_layout::{
    StructFieldType, StructLayout, collect_struct_layouts_checked_with_external,
};
use tsrs_ast::{Kind as K, ModifierFlags as M, Node, SourceFile, SourceFileParseOptions};
use tsrs_core::{P, ScriptKind};

type N = P<Node>;

/// Single target-native GPU shader format embedded per platform.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GpuTargetFormat {
    /// Vulkan 1.2+ SPIR-V 1.5 binary (Linux / Windows).
    Spirv,
    /// Native Apple Metal Shading Language 3.x UTF-8 source (macOS / iOS).
    Metal,
}

impl GpuTargetFormat {
    /// Returns the default native GPU shader format for the current compilation host.
    #[must_use]
    pub const fn host() -> Self {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            Self::Metal
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            Self::Spirv
        }
    }

    /// Returns the `njvm_gpu_desc_t::format` tag (`1` = SPIR-V, `2` = MSL).
    #[must_use]
    pub const fn abi_format(self) -> u32 {
        match self {
            Self::Spirv => NJVM_GPU_FORMAT_SPIRV,
            Self::Metal => NJVM_GPU_FORMAT_MSL,
        }
    }
}

/// Compiled single-platform output for a GPU kernel.
#[derive(Clone, Debug)]
pub struct CompiledKernel {
    pub spec: GpuKernelSpec,
    /// `NJVM_GPU_FORMAT_SPIRV` (1) or `NJVM_GPU_FORMAT_MSL` (2).
    pub format: u32,
    /// Parameter block byte size matching `njvm-gpu-lower`'s natural-aligned layout.
    pub param_size: u32,
    /// Raw shader bytes (SPIR-V words in little-endian, or NUL-terminated UTF-8 MSL).
    pub blob: Vec<u8>,
    /// Shader byte length (excluding the trailing NUL byte for MSL).
    pub blob_len: u64,
}

/// Compiled output for all GPU kernels in a TypeScript module.
#[derive(Clone, Debug)]
pub struct CompiledGpuModule {
    pub structs: Vec<StructLayout>,
    pub shared_vars: Vec<GpuSharedSpec>,
    pub kernels: Vec<CompiledKernel>,
    pub njvm_module: Module,
}

/// Compile a TypeScript source file containing `//@tachyon kernel` declarations
/// into NJVM-IR (`Gpu64`) and the host platform's native shader format.
pub fn compile_ts_gpu_module(filename: &str, source: &str) -> Result<CompiledGpuModule, String> {
    compile_ts_gpu_module_for_format(filename, source, &[], GpuTargetFormat::host())
}

/// Compile a TypeScript GPU module with externally imported `//@tachyon struct` layouts
/// into the host platform's native shader format.
pub fn compile_ts_gpu_module_with_structs(
    filename: &str,
    source: &str,
    external_structs: &[StructLayout],
) -> Result<CompiledGpuModule, String> {
    compile_ts_gpu_module_for_format(filename, source, external_structs, GpuTargetFormat::host())
}

/// Compile a TypeScript GPU module with external structs into a specific target shader format
/// (single-platform: SPIR-V 1.5 for Linux/Windows, MSL 3.x for macOS/iOS).
pub fn compile_ts_gpu_module_for_format(
    filename: &str,
    source: &str,
    external_structs: &[StructLayout],
    target_format: GpuTargetFormat,
) -> Result<CompiledGpuModule, String> {
    let region = tsrs_core::arena::Region::new_scratch(65536);
    let _scope = region.enter();
    let file = tsrs_parser::parse_source_file(
        SourceFileParseOptions {
            file_name: "/input.ts".into(),
            ..Default::default()
        },
        source,
        ScriptKind::TS,
    );
    if let Some(d) = file.diagnostics().first() {
        return Err(format!("parse error in {filename}: {}", d.localize()));
    }

    let mut structs = external_structs.to_vec();
    let local_structs =
        collect_struct_layouts_checked_with_external(source, file, external_structs)
            .map_err(|e| format!("{filename}: {}", e.message))?;
    structs.extend(local_structs);
    let (kernels, shared_vars) = collect_gpu_metadata_checked(source, file, &structs)
        .map_err(|e| format!("{filename}: {}", e.message))?;
    if kernels.is_empty() {
        return Err(format!(
            "no //@tachyon kernel declarations found in {filename}"
        ));
    }

    let njvm_module = lower_file_to_njvm(source, file, &structs, &kernels, &shared_vars)?;
    njvm_ir::verify_module(&njvm_module)
        .map_err(|e| format!("NJVM-IR verification failed: {e}"))?;

    let gpu_module = lower_module_to_gpu(&njvm_module, &LowerOptions::default())
        .map_err(|e| format!("GPU lowering failed: {e}"))?;
    verify_gpu_module(&gpu_module).map_err(|e| format!("GPU verification failed: {e}"))?;

    let mut compiled = Vec::with_capacity(kernels.len());
    for (idx, k) in kernels.into_iter().enumerate() {
        let gpu_k = &gpu_module.kernels[idx];
        let param_size = gpu_k
            .params
            .iter()
            .map(|p| p.offset + p.ty.byte_size())
            .max()
            .unwrap_or(0);
        let (blob, blob_len) = match target_format {
            GpuTargetFormat::Spirv => {
                let spv = njvm::spirv::emit_kernel_spirv(&gpu_module, idx)
                    .map_err(|e| format!("SPIR-V compilation failed for '{}': {e}", k.name))?;
                let len = spv.len() as u64;
                (spv, len)
            }
            GpuTargetFormat::Metal => {
                let msl = njvm::metal::emit_kernel_msl(&gpu_module, idx)
                    .map_err(|e| format!("Metal MSL compilation failed for '{}': {e}", k.name))?;
                let len = msl.len() as u64;
                let mut bytes = msl.into_bytes();
                bytes.push(0); // NUL-terminate for C callers / NSString
                (bytes, len)
            }
        };
        compiled.push(CompiledKernel {
            spec: k,
            format: target_format.abi_format(),
            param_size,
            blob,
            blob_len,
        });
    }

    Ok(CompiledGpuModule {
        structs,
        shared_vars,
        kernels: compiled,
        njvm_module,
    })
}

/// Compile a single named kernel from TypeScript source.
pub fn compile_ts_gpu_kernel(
    filename: &str,
    source: &str,
    kernel_name: &str,
) -> Result<CompiledKernel, String> {
    let m = compile_ts_gpu_module(filename, source)?;
    m.kernels
        .into_iter()
        .find(|k| k.spec.name == kernel_name)
        .ok_or_else(|| format!("GPU kernel '{kernel_name}' not found in {filename}"))
}

// ---------------- Type Conversions ----------------

fn scalar_to_mem(s: GpuScalarType) -> MemType {
    match s {
        GpuScalarType::I8 => MemType::I8,
        GpuScalarType::U8 | GpuScalarType::Bool => MemType::U8,
        GpuScalarType::I16 => MemType::I16,
        GpuScalarType::U16 => MemType::U16,
        GpuScalarType::I32 | GpuScalarType::U32 => MemType::I32,
        GpuScalarType::I64 | GpuScalarType::U64 => MemType::I64,
        GpuScalarType::F32 => MemType::F32,
        GpuScalarType::F64 => MemType::F64,
    }
}

fn struct_field_to_scalar(ft: &StructFieldType) -> Option<GpuScalarType> {
    match ft {
        StructFieldType::I8 => Some(GpuScalarType::I8),
        StructFieldType::U8 => Some(GpuScalarType::U8),
        StructFieldType::I16 => Some(GpuScalarType::I16),
        StructFieldType::U16 => Some(GpuScalarType::U16),
        StructFieldType::I32 => Some(GpuScalarType::I32),
        StructFieldType::U32 => Some(GpuScalarType::U32),
        StructFieldType::I64 => Some(GpuScalarType::I64),
        StructFieldType::U64 | StructFieldType::Ptr | StructFieldType::TypedPtr(_) => {
            Some(GpuScalarType::U64)
        }
        StructFieldType::F32 => Some(GpuScalarType::F32),
        StructFieldType::F64 => Some(GpuScalarType::F64),
        StructFieldType::Bool => Some(GpuScalarType::Bool),
        _ => None,
    }
}

/// Widened working type used in NJVM-IR locals/expressions for GPU.
/// (i8/i16 -> i32, u8/u16/bool -> u32, matching njvm-gpu-lower's GpuScalarType).
fn gpu_work_type(s: GpuScalarType) -> Type {
    match s {
        GpuScalarType::I8 | GpuScalarType::I16 | GpuScalarType::I32 => Type::I32,
        GpuScalarType::U8 | GpuScalarType::U16 | GpuScalarType::U32 | GpuScalarType::Bool => {
            Type::U32
        }
        GpuScalarType::I64 => Type::I64,
        GpuScalarType::U64 => Type::U64,
        GpuScalarType::F32 => Type::F32,
        GpuScalarType::F64 => Type::F64,
    }
}

fn is_float_type(ty: Type) -> bool {
    matches!(ty, Type::F32 | Type::F64)
}

fn is_signed_int(ty: Type) -> bool {
    matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64)
}

fn is_64_type(ty: Type) -> bool {
    matches!(ty, Type::I64 | Type::U64 | Type::F64 | Type::Ptr)
}

fn const_zero(ty: Type) -> Expr {
    match ty {
        Type::I8 | Type::U8 | Type::I16 | Type::U16 | Type::I32 | Type::U32 => Expr::Const {
            ty,
            val: ConstVal::I32(0),
        },
        Type::I64 | Type::U64 | Type::Ptr => Expr::Const {
            ty,
            val: ConstVal::I64(0),
        },
        Type::F32 => Expr::Const {
            ty: Type::F32,
            val: ConstVal::f32(0.0),
        },
        Type::F64 => Expr::Const {
            ty: Type::F64,
            val: ConstVal::f64(0.0),
        },
        Type::V128 => Expr::Const {
            ty: Type::I64,
            val: ConstVal::I64(0),
        },
    }
}

fn const_i32(v: i32) -> Expr {
    Expr::Const {
        ty: Type::I32,
        val: ConstVal::I32(v),
    }
}

fn const_u32(v: u32) -> Expr {
    Expr::Const {
        ty: Type::U32,
        val: ConstVal::I32(v as i32),
    }
}

fn const_u64(v: u64) -> Expr {
    Expr::Const {
        ty: Type::U64,
        val: ConstVal::I64(v as i64),
    }
}

fn coerce(expr: Expr, from: Type, to: Type) -> Expr {
    if from == to {
        return expr;
    }
    Expr::Convert {
        from,
        to,
        val: Box::new(expr),
    }
}

fn unify_numeric(a: Type, b: Type) -> Type {
    if a == b {
        return a;
    }
    if a == Type::F64 || b == Type::F64 {
        return Type::F64;
    }
    if a == Type::F32 || b == Type::F32 {
        return Type::F32;
    }
    if a == Type::Ptr || b == Type::Ptr {
        return Type::U64;
    }
    if a == Type::U64 || b == Type::U64 {
        return Type::U64;
    }
    if a == Type::I64 || b == Type::I64 {
        return Type::I64;
    }
    if a == Type::U32 || b == Type::U32 {
        return Type::U32;
    }
    Type::I32
}

fn node_text(source: &str, n: N) -> &str {
    let raw = n.pos().source_offset().unwrap_or(0);
    let start = tsrs_scanner::skip_trivia(source, raw) as usize;
    let end = n.end().source_offset().unwrap_or(0) as usize;
    source.get(start..end).unwrap_or("").trim()
}

// ---------------- Module Lowering ----------------

#[derive(Clone, Debug)]
struct HelperSig {
    func_idx: u32,
    type_idx: u32,
    params: Vec<(String, HelperParamTy)>,
    ret: Option<Type>,
}

#[derive(Clone, Debug)]
enum HelperParamTy {
    Scalar(Type),
    Buffer {
        elem: GpuElementType,
        mutable: bool,
    },
    FnPtr {
        param_tys: Vec<Type>,
        ret: Option<Type>,
    },
}

#[derive(Clone, Debug)]
struct SharedInfo {
    var_idx: u32,
    elem: GpuElementType,
    elem_size: u32,
    count: u32,
}

#[derive(Clone, Debug)]
enum ConstBinding {
    Int(i64),
    Float(f64),
    Bool(bool),
}

#[derive(Clone, Debug)]
enum VarBinding {
    Scalar {
        local: u32,
        ty: Type,
    },
    Buffer {
        ptr_local: u32,
        len_local: u32,
        elem: GpuElementType,
        elem_size: u32,
        mutable: bool,
    },
    /// Reference to an element (or nested struct/fixed-array) inside a buffer or shared var.
    StructRef {
        ptr_local: u32,
        struct_name: String,
        mutable: bool,
    },
    /// Local variable holding a device function pointer (1-based ID in Gpu64, Type::Ptr).
    FnPtr {
        local: u32,
        _type_idx: u32,
        param_tys: Vec<Type>,
        ret: Option<Type>,
    },
}

fn type_to_abi(ty: Type) -> AbiType {
    match ty {
        Type::I8 => AbiType::I8,
        Type::U8 => AbiType::U8,
        Type::I16 => AbiType::I16,
        Type::U16 => AbiType::U16,
        Type::I32 => AbiType::I32,
        Type::U32 => AbiType::U32,
        Type::I64 => AbiType::I64,
        Type::U64 => AbiType::U64,
        Type::F32 => AbiType::F32,
        Type::F64 => AbiType::F64,
        Type::Ptr => AbiType::Ptr,
        Type::V128 => AbiType::V128,
    }
}

struct LowerCtx<'a> {
    source: &'a str,
    structs: &'a HashMap<String, StructLayout>,
    shared_vars: &'a HashMap<String, SharedInfo>,
    helpers: &'a HashMap<String, HelperSig>,
    top_consts: &'a HashMap<String, ConstBinding>,
    types: &'a mut Vec<FunctionType>,
    call_c_sigs: &'a mut Vec<CallCSig>,
    params: Vec<Type>,
    locals: Vec<Type>,
    ret_ty: Option<Type>,
    scopes: Vec<HashMap<String, VarBinding>>,
    next_label: u32,
    loop_stack: Vec<(u32, u32)>, // (break_label, continue_label)
    break_only_stack: Vec<u32>,  // for switch
}

impl<'a> LowerCtx<'a> {
    fn alloc_local(&mut self, ty: Type) -> u32 {
        let idx = (self.params.len() + self.locals.len()) as u32;
        self.locals.push(ty);
        idx
    }

    fn alloc_label(&mut self) -> u32 {
        let id = self.next_label;
        self.next_label += 1;
        id
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn define(&mut self, name: String, binding: VarBinding) {
        if let Some(s) = self.scopes.last_mut() {
            s.insert(name, binding);
        }
    }

    fn lookup(&self, name: &str) -> Option<&VarBinding> {
        for s in self.scopes.iter().rev() {
            if let Some(v) = s.get(name) {
                return Some(v);
            }
        }
        None
    }

    fn intern_type(&mut self, params: Vec<Type>, results: Vec<Type>) -> u32 {
        let ft = FunctionType { params, results };
        if let Some(pos) = self.types.iter().position(|t| *t == ft) {
            return pos as u32;
        }
        let idx = self.types.len() as u32;
        self.types.push(ft);
        idx
    }

    fn intern_call_c_sig(&mut self, params: &[Type], ret: Option<Type>) -> u32 {
        let sig = CallCSig {
            params: params.iter().copied().map(type_to_abi).collect(),
            ret: ret.map(type_to_abi).unwrap_or(AbiType::Void),
            fixed_args: None,
        };
        if let Some(pos) = self.call_c_sigs.iter().position(|s| *s == sig) {
            return pos as u32;
        }
        let idx = self.call_c_sigs.len() as u32;
        self.call_c_sigs.push(sig);
        idx
    }

    fn parse_annotation_type(&self, ty_node: N) -> Option<Type> {
        let txt = node_text(self.source, ty_node);
        GpuScalarType::parse_tag(txt).map(gpu_work_type)
    }

    fn parse_fnptr_annotation(&mut self, ty_node: N) -> Option<(u32, Vec<Type>, Option<Type>)> {
        let txt = node_text(self.source, ty_node);
        // Match `(a: i32, b: f32) => i32`
        let (lhs, rhs) = txt.split_once("=>")?;
        let lhs = lhs.trim().strip_prefix('(')?.strip_suffix(')')?;
        let mut param_tys = Vec::new();
        for part in lhs.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let ty_str = p.split_once(':').map_or(p, |(_, r)| r.trim());
            let s = GpuScalarType::parse_tag(ty_str)?;
            param_tys.push(gpu_work_type(s));
        }
        let rtrim = rhs.trim();
        let ret = if rtrim == "void" {
            None
        } else {
            Some(gpu_work_type(GpuScalarType::parse_tag(rtrim)?))
        };
        let results = ret.into_iter().collect();
        let type_idx = self.intern_type(param_tys.clone(), results);
        Some((type_idx, param_tys, ret))
    }
}

fn lower_file_to_njvm(
    source: &str,
    file: P<SourceFile>,
    structs: &[StructLayout],
    kernels: &[GpuKernelSpec],
    shared_vars: &[GpuSharedSpec],
) -> Result<Module, String> {
    let mut module = Module::with_target_layout(TargetLayout::gpu64());
    let structs_map: HashMap<String, StructLayout> = structs
        .iter()
        .cloned()
        .map(|s| (s.name.clone(), s))
        .collect();
    let kernel_names: HashSet<&str> = kernels.iter().map(|k| k.name.as_str()).collect();
    let shared_names: HashSet<&str> = shared_vars.iter().map(|s| s.name.as_str()).collect();

    // 1. Register workgroup-shared variables
    let mut shared_map: HashMap<String, SharedInfo> = HashMap::new();
    for sv in shared_vars {
        let var_idx = module.gpu_shared_vars.len() as u32;
        let elem_size = sv
            .elem
            .byte_size(structs)
            .ok_or_else(|| format!("unknown shared element type for '{}'", sv.name))?;
        let (ir_elem_ty, ir_count, align) = match &sv.elem {
            GpuElementType::Scalar(s) => (gpu_work_type(*s), sv.count, sv.align),
            GpuElementType::Struct(_) => {
                let total_bytes = elem_size
                    .checked_mul(sv.count)
                    .ok_or_else(|| format!("shared '{}' size overflow", sv.name))?;
                let words = total_bytes.div_ceil(4);
                (Type::U32, words, sv.align.max(4))
            }
        };
        module.gpu_shared_vars.push(GpuSharedVar {
            name: sv.name.clone(),
            elem_ty: ir_elem_ty,
            elem_count: ir_count,
            align,
        });
        shared_map.insert(
            sv.name.clone(),
            SharedInfo {
                var_idx,
                elem: sv.elem.clone(),
                elem_size,
                count: sv.count,
            },
        );
    }

    // 2. Collect top-level scalar consts (e.g. `const TILE = 16;`)
    let mut top_consts: HashMap<String, ConstBinding> = HashMap::new();
    for &stmt in file.statements().nodes() {
        if stmt.kind() != K::VariableStatement {
            continue;
        }
        let decls = stmt
            .as_variable_statement()
            .declaration_list
            .as_variable_declaration_list()
            .declarations
            .nodes();
        for &d in decls {
            let Some(name_node) = d.name() else { continue };
            let name = name_node.text();
            if shared_names.contains(name) {
                continue;
            }
            let Some(init) = d.initializer() else {
                continue;
            };
            if let Some(c) = eval_const_node(source, init) {
                top_consts.insert(name.to_owned(), c);
            }
        }
    }

    // 3. Collect all top-level FunctionDeclarations: helpers first, then kernels.
    let mut helper_nodes: Vec<(String, N)> = Vec::new();
    let mut kernel_nodes: HashMap<String, N> = HashMap::new();
    for &stmt in file.statements().nodes() {
        if stmt.kind() != K::FunctionDeclaration {
            continue;
        }
        let Some(name_node) = stmt.name() else {
            continue;
        };
        let name = name_node.text().to_owned();
        if stmt.body().is_none() {
            continue;
        }
        if kernel_names.contains(name.as_str()) {
            kernel_nodes.insert(name, stmt);
        } else {
            helper_nodes.push((name, stmt));
        }
    }

    // Discover helper function signatures (skip non-GPU host functions that fail scalar/buffer param parsing)
    let mut helpers: HashMap<String, HelperSig> = HashMap::new();
    let mut valid_helpers: Vec<(String, N)> = Vec::new();
    for (hname, hnode) in helper_nodes {
        if let Some((hparams, ir_params, ret_ty)) = parse_helper_sig(source, hnode, &structs_map) {
            let func_idx = valid_helpers.len() as u32;
            let results: Vec<Type> = ret_ty.into_iter().collect();
            let ft = FunctionType {
                params: ir_params,
                results,
            };
            let type_idx = if let Some(pos) = module.types.iter().position(|t| *t == ft) {
                pos as u32
            } else {
                let idx = module.types.len() as u32;
                module.types.push(ft);
                idx
            };
            helpers.insert(
                hname.clone(),
                HelperSig {
                    func_idx,
                    type_idx,
                    params: hparams,
                    ret: ret_ty,
                },
            );
            valid_helpers.push((hname, hnode));
        }
    }

    // 4. Lower helper functions into module.functions[0..valid_helpers.len()]
    for (hname, hnode) in &valid_helpers {
        let sig = helpers.get(hname).unwrap().clone();
        let func = lower_helper_function(
            source,
            *hnode,
            &sig,
            &structs_map,
            &shared_map,
            &helpers,
            &top_consts,
            &mut module.types,
            &mut module.call_c_sigs,
        )
        .map_err(|e| format!("in GPU helper '{hname}': {e}"))?;
        module.functions.push(func);
    }

    // 5. Lower kernel functions
    for kspec in kernels {
        let &knode = kernel_nodes
            .get(&kspec.name)
            .ok_or_else(|| format!("kernel AST node not found for '{}'", kspec.name))?;
        let func_idx = module.functions.len() as u32;
        let func = lower_kernel_function(
            source,
            knode,
            kspec,
            &structs_map,
            &shared_map,
            &helpers,
            &top_consts,
            &mut module.types,
            &mut module.call_c_sigs,
        )
        .map_err(|e| format!("in GPU kernel '{}': {e}", kspec.name))?;
        module.functions.push(func);
        module.gpu_kernels.push(GpuKernel {
            func_idx,
            name: kspec.name.clone(),
            workgroup_size: kspec.workgroup_size,
        });
    }

    Ok(module)
}

fn eval_const_node(source: &str, n: N) -> Option<ConstBinding> {
    match n.kind() {
        K::NumericLiteral => {
            let txt = node_text(source, n).replace('_', "");
            if txt.contains('.') || txt.contains('e') || txt.contains('E') {
                txt.parse::<f64>().ok().map(ConstBinding::Float)
            } else if let Some(hex) = txt.strip_prefix("0x").or_else(|| txt.strip_prefix("0X")) {
                i64::from_str_radix(hex, 16).ok().map(ConstBinding::Int)
            } else {
                txt.parse::<i64>().ok().map(ConstBinding::Int)
            }
        }
        K::TrueKeyword => Some(ConstBinding::Bool(true)),
        K::FalseKeyword => Some(ConstBinding::Bool(false)),
        K::PrefixUnaryExpression => {
            let u = n.as_prefix_unary_expression();
            if u.operator == K::MinusToken {
                match eval_const_node(source, u.operand)? {
                    ConstBinding::Int(v) => Some(ConstBinding::Int(-v)),
                    ConstBinding::Float(v) => Some(ConstBinding::Float(-v)),
                    _ => None,
                }
            } else {
                None
            }
        }
        _ => None,
    }
}

#[allow(clippy::type_complexity)]
fn parse_helper_sig(
    source: &str,
    node: N,
    structs: &HashMap<String, StructLayout>,
) -> Option<(Vec<(String, HelperParamTy)>, Vec<Type>, Option<Type>)> {
    if node.modifier_flags().contains(M::Async)
        || node.as_function_declaration().asterisk_token().is_some()
    {
        return None;
    }
    let mut params = Vec::new();
    let mut ir_params = Vec::new();
    for &p in node.parameters() {
        let pname = p.name()?.text().to_owned();
        let pty_str = p.type_node().map(|t| node_text(source, t)).unwrap_or("f32");
        if let Some(s) = GpuScalarType::parse_tag(pty_str) {
            let ty = gpu_work_type(s);
            params.push((pname, HelperParamTy::Scalar(ty)));
            ir_params.push(ty);
        } else if let Some(inner) = pty_str
            .strip_prefix("Buffer<")
            .or_else(|| pty_str.strip_prefix("gpu.Buffer<"))
            .and_then(|r| r.strip_suffix('>'))
        {
            let elem = parse_elem_quick(inner, structs)?;
            params.push((
                pname,
                HelperParamTy::Buffer {
                    elem,
                    mutable: false,
                },
            ));
            ir_params.push(Type::Ptr);
            ir_params.push(Type::U32);
        } else if let Some(inner) = pty_str
            .strip_prefix("BufferMut<")
            .or_else(|| pty_str.strip_prefix("gpu.BufferMut<"))
            .and_then(|r| r.strip_suffix('>'))
        {
            let elem = parse_elem_quick(inner, structs)?;
            params.push((
                pname,
                HelperParamTy::Buffer {
                    elem,
                    mutable: true,
                },
            ));
            ir_params.push(Type::Ptr);
            ir_params.push(Type::U32);
        } else if let Some((lhs, rhs)) = pty_str.split_once("=>") {
            let lhs = lhs.trim().strip_prefix('(')?.strip_suffix(')')?;
            let mut ptys = Vec::new();
            for part in lhs.split(',') {
                let part = part.trim();
                if part.is_empty() {
                    continue;
                }
                let ts = part.split_once(':').map_or(part, |(_, r)| r.trim());
                ptys.push(gpu_work_type(GpuScalarType::parse_tag(ts)?));
            }
            let rtrim = rhs.trim();
            let ret = if rtrim == "void" {
                None
            } else {
                Some(gpu_work_type(GpuScalarType::parse_tag(rtrim)?))
            };
            params.push((
                pname,
                HelperParamTy::FnPtr {
                    param_tys: ptys,
                    ret,
                },
            ));
            ir_params.push(Type::Ptr);
        } else {
            return None;
        }
    }
    let ret_ty = match node.type_node().map(|t| node_text(source, t)) {
        None | Some("void") => None,
        Some(s) => Some(gpu_work_type(GpuScalarType::parse_tag(s)?)),
    };
    Some((params, ir_params, ret_ty))
}

fn parse_elem_quick(text: &str, structs: &HashMap<String, StructLayout>) -> Option<GpuElementType> {
    let t = text.trim();
    if let Some(s) = GpuScalarType::parse_tag(t) {
        return Some(GpuElementType::Scalar(s));
    }
    if structs.contains_key(t) {
        return Some(GpuElementType::Struct(t.to_owned()));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn lower_helper_function(
    source: &str,
    node: N,
    sig: &HelperSig,
    structs: &HashMap<String, StructLayout>,
    shared_vars: &HashMap<String, SharedInfo>,
    helpers: &HashMap<String, HelperSig>,
    top_consts: &HashMap<String, ConstBinding>,
    types: &mut Vec<FunctionType>,
    call_c_sigs: &mut Vec<CallCSig>,
) -> Result<Function, String> {
    let mut params = Vec::new();
    let mut scope = HashMap::new();
    for (pname, pty) in &sig.params {
        match pty {
            HelperParamTy::Scalar(t) => {
                let idx = params.len() as u32;
                params.push(*t);
                scope.insert(pname.clone(), VarBinding::Scalar { local: idx, ty: *t });
            }
            HelperParamTy::Buffer { elem, mutable } => {
                let ptr_local = params.len() as u32;
                params.push(Type::Ptr);
                let len_local = params.len() as u32;
                params.push(Type::U32);
                let elem_size = elem_byte_size(elem, structs)?;
                scope.insert(
                    pname.clone(),
                    VarBinding::Buffer {
                        ptr_local,
                        len_local,
                        elem: elem.clone(),
                        elem_size,
                        mutable: *mutable,
                    },
                );
            }
            HelperParamTy::FnPtr { param_tys, ret } => {
                let local = params.len() as u32;
                params.push(Type::Ptr);
                let ft = FunctionType {
                    params: param_tys.clone(),
                    results: (*ret).into_iter().collect(),
                };
                let type_idx = if let Some(pos) = types.iter().position(|t| *t == ft) {
                    pos as u32
                } else {
                    let id = types.len() as u32;
                    types.push(ft);
                    id
                };
                scope.insert(
                    pname.clone(),
                    VarBinding::FnPtr {
                        local,
                        _type_idx: type_idx,
                        param_tys: param_tys.clone(),
                        ret: *ret,
                    },
                );
            }
        }
    }
    let mut ctx = LowerCtx {
        source,
        structs,
        shared_vars,
        helpers,
        top_consts,
        types,
        call_c_sigs,
        params,
        locals: Vec::new(),
        ret_ty: sig.ret,
        scopes: vec![scope],
        next_label: 1,
        loop_stack: Vec::new(),
        break_only_stack: Vec::new(),
    };
    let body_node = node.body().ok_or("helper missing body")?;
    let mut ops = Vec::new();
    lower_block_stmts(&mut ctx, body_node.statements(), &mut ops)?;
    if let Some(rt) = sig.ret
        && !matches!(ops.last(), Some(Op::Return { .. }))
    {
        ops.push(Op::Return {
            vals: vec![const_zero(rt)],
        });
    }
    Ok(Function {
        params: ctx.params,
        results: sig.ret.into_iter().collect(),
        locals: ctx.locals,
        body: ops,
    })
}

#[allow(clippy::too_many_arguments)]
fn lower_kernel_function(
    source: &str,
    node: N,
    spec: &GpuKernelSpec,
    structs: &HashMap<String, StructLayout>,
    shared_vars: &HashMap<String, SharedInfo>,
    helpers: &HashMap<String, HelperSig>,
    top_consts: &HashMap<String, ConstBinding>,
    types: &mut Vec<FunctionType>,
    call_c_sigs: &mut Vec<CallCSig>,
) -> Result<Function, String> {
    let mut params = Vec::new();
    let mut scope = HashMap::new();
    for p in &spec.params {
        match &p.ty {
            GpuParamType::Scalar(s) => {
                let ty = gpu_work_type(*s);
                let idx = params.len() as u32;
                params.push(ty);
                scope.insert(p.name.clone(), VarBinding::Scalar { local: idx, ty });
            }
            GpuParamType::Buffer { elem, mutable } => {
                let ptr_local = params.len() as u32;
                params.push(Type::Ptr);
                let len_local = params.len() as u32;
                params.push(Type::U32);
                let elem_size = elem_byte_size(elem, structs)?;
                scope.insert(
                    p.name.clone(),
                    VarBinding::Buffer {
                        ptr_local,
                        len_local,
                        elem: elem.clone(),
                        elem_size,
                        mutable: *mutable,
                    },
                );
            }
        }
    }
    let mut ctx = LowerCtx {
        source,
        structs,
        shared_vars,
        helpers,
        top_consts,
        types,
        call_c_sigs,
        params,
        locals: Vec::new(),
        ret_ty: None,
        scopes: vec![scope],
        next_label: 1,
        loop_stack: Vec::new(),
        break_only_stack: Vec::new(),
    };
    let body_node = node.body().ok_or("kernel missing body")?;
    let mut ops = Vec::new();
    lower_block_stmts(&mut ctx, body_node.statements(), &mut ops)?;
    Ok(Function {
        params: ctx.params,
        results: Vec::new(),
        locals: ctx.locals,
        body: ops,
    })
}

fn elem_byte_size(
    elem: &GpuElementType,
    structs: &HashMap<String, StructLayout>,
) -> Result<u32, String> {
    match elem {
        GpuElementType::Scalar(s) => Ok(s.byte_size()),
        GpuElementType::Struct(name) => structs
            .get(name)
            .map(|l| l.size)
            .ok_or_else(|| format!("unknown struct '{name}'")),
    }
}

// ---------------- Statement Lowering ----------------

fn lower_block_stmts(ctx: &mut LowerCtx<'_>, stmts: &[N], out: &mut Vec<Op>) -> Result<(), String> {
    for &s in stmts {
        lower_stmt(ctx, s, out)?;
    }
    Ok(())
}

fn lower_stmt(ctx: &mut LowerCtx<'_>, n: N, out: &mut Vec<Op>) -> Result<(), String> {
    match n.kind() {
        K::EmptyStatement => Ok(()),
        K::Block => {
            ctx.push_scope();
            let res = lower_block_stmts(ctx, n.statements(), out);
            ctx.pop_scope();
            res
        }
        K::VariableStatement => {
            let list = n.as_variable_statement().declaration_list;
            lower_var_decl_list(ctx, list, out)
        }
        K::ExpressionStatement => {
            if let Some(e) = n.expression() {
                lower_expr_stmt(ctx, e, out)?;
            }
            Ok(())
        }
        K::ReturnStatement => {
            if let Some(e) = n.expression() {
                let expected = ctx.ret_ty;
                let (val, ty) = lower_expr(ctx, e, expected, out)?;
                let v = if let Some(rt) = expected {
                    coerce(val, ty, rt)
                } else {
                    val
                };
                out.push(Op::Return { vals: vec![v] });
            } else {
                out.push(Op::Return { vals: Vec::new() });
            }
            Ok(())
        }
        K::IfStatement => {
            let s = n.as_if_statement();
            let cond = lower_cond(ctx, s.expression, out)?;
            let mut then_ops = Vec::new();
            ctx.push_scope();
            lower_stmt(ctx, s.then_statement, &mut then_ops)?;
            ctx.pop_scope();
            let mut else_ops = Vec::new();
            if let Some(el) = s.else_statement {
                ctx.push_scope();
                lower_stmt(ctx, el, &mut else_ops)?;
                ctx.pop_scope();
            }
            out.push(Op::If {
                cond,
                then_body: then_ops,
                else_body: else_ops,
            });
            Ok(())
        }
        K::WhileStatement => {
            let head_lbl = ctx.alloc_label();
            let exit_lbl = ctx.alloc_label();
            out.push(Op::Label {
                id: head_lbl,
                params: Vec::new(),
            });
            let cond = lower_cond(ctx, n.expression().unwrap(), out)?;
            let neg = Expr::Binary {
                op: BinaryOp::Eq,
                lhs: Box::new(cond),
                rhs: Box::new(const_i32(0)),
                ty: Type::I32,
            };
            out.push(Op::JmpIf {
                cond: neg,
                target: exit_lbl,
            });
            ctx.loop_stack.push((exit_lbl, head_lbl));
            ctx.push_scope();
            let res = lower_stmt(ctx, n.statement(), out);
            ctx.pop_scope();
            ctx.loop_stack.pop();
            res?;
            out.push(Op::Jmp { target: head_lbl });
            out.push(Op::Label {
                id: exit_lbl,
                params: Vec::new(),
            });
            Ok(())
        }
        K::DoStatement => {
            let body_lbl = ctx.alloc_label();
            let cond_lbl = ctx.alloc_label();
            let exit_lbl = ctx.alloc_label();
            out.push(Op::Label {
                id: body_lbl,
                params: Vec::new(),
            });
            ctx.loop_stack.push((exit_lbl, cond_lbl));
            ctx.push_scope();
            let res = lower_stmt(ctx, n.statement(), out);
            ctx.pop_scope();
            ctx.loop_stack.pop();
            res?;
            out.push(Op::Label {
                id: cond_lbl,
                params: Vec::new(),
            });
            let cond = lower_cond(ctx, n.expression().unwrap(), out)?;
            out.push(Op::JmpIf {
                cond,
                target: body_lbl,
            });
            out.push(Op::Label {
                id: exit_lbl,
                params: Vec::new(),
            });
            Ok(())
        }
        K::ForStatement => {
            let s = n.as_for_statement();
            ctx.push_scope();
            if let Some(init) = s.initializer {
                if init.kind() == K::VariableDeclarationList {
                    lower_var_decl_list(ctx, init, out)?;
                } else {
                    lower_expr_stmt(ctx, init, out)?;
                }
            }
            let head_lbl = ctx.alloc_label();
            let step_lbl = ctx.alloc_label();
            let exit_lbl = ctx.alloc_label();
            out.push(Op::Label {
                id: head_lbl,
                params: Vec::new(),
            });
            if let Some(cond_node) = s.condition {
                let cond = lower_cond(ctx, cond_node, out)?;
                let neg = Expr::Binary {
                    op: BinaryOp::Eq,
                    lhs: Box::new(cond),
                    rhs: Box::new(const_i32(0)),
                    ty: Type::I32,
                };
                out.push(Op::JmpIf {
                    cond: neg,
                    target: exit_lbl,
                });
            }
            ctx.loop_stack.push((exit_lbl, step_lbl));
            let body_res = lower_stmt(ctx, n.statement(), out);
            ctx.loop_stack.pop();
            body_res?;
            out.push(Op::Label {
                id: step_lbl,
                params: Vec::new(),
            });
            if let Some(inc) = s.incrementor {
                lower_expr_stmt(ctx, inc, out)?;
            }
            out.push(Op::Jmp { target: head_lbl });
            out.push(Op::Label {
                id: exit_lbl,
                params: Vec::new(),
            });
            ctx.pop_scope();
            Ok(())
        }
        K::SwitchStatement => {
            let sw = n.as_switch_statement();
            let (scrut, sty) = lower_expr(ctx, sw.expression, Some(Type::I32), out)?;
            let scrut_local = ctx.alloc_local(sty);
            out.push(Op::LocalSet {
                idx: scrut_local,
                val: scrut,
            });
            let exit_lbl = ctx.alloc_label();
            let clauses = sw.case_block.as_case_block().clauses.nodes();
            let clause_lbls: Vec<u32> = (0..clauses.len()).map(|_| ctx.alloc_label()).collect();
            let mut default_lbl = exit_lbl;
            for (i, &c) in clauses.iter().enumerate() {
                if c.kind() == K::CaseClause {
                    let (cv, cty) = lower_expr(ctx, c.as_case_clause().expression, Some(sty), out)?;
                    let cmp_ty = unify_numeric(sty, cty);
                    let eq = Expr::Binary {
                        op: BinaryOp::Eq,
                        lhs: Box::new(coerce(Expr::LocalGet(scrut_local), sty, cmp_ty)),
                        rhs: Box::new(coerce(cv, cty, cmp_ty)),
                        ty: cmp_ty,
                    };
                    out.push(Op::JmpIf {
                        cond: eq,
                        target: clause_lbls[i],
                    });
                } else {
                    default_lbl = clause_lbls[i];
                }
            }
            out.push(Op::Jmp {
                target: default_lbl,
            });
            ctx.break_only_stack.push(exit_lbl);
            for (i, &c) in clauses.iter().enumerate() {
                out.push(Op::Label {
                    id: clause_lbls[i],
                    params: Vec::new(),
                });
                lower_block_stmts(ctx, c.statements(), out)?;
            }
            ctx.break_only_stack.pop();
            out.push(Op::Label {
                id: exit_lbl,
                params: Vec::new(),
            });
            Ok(())
        }
        K::BreakStatement => {
            if let Some(&lbl) = ctx.break_only_stack.last() {
                out.push(Op::Jmp { target: lbl });
                Ok(())
            } else if let Some(&(brk, _)) = ctx.loop_stack.last() {
                out.push(Op::Jmp { target: brk });
                Ok(())
            } else {
                Err("break outside of loop or switch".to_owned())
            }
        }
        K::ContinueStatement => {
            if let Some(&(_, cont)) = ctx.loop_stack.last() {
                out.push(Op::Jmp { target: cont });
                Ok(())
            } else {
                Err("continue outside of loop".to_owned())
            }
        }
        other => Err(format!("unsupported statement in GPU kernel: {other:?}")),
    }
}

fn lower_var_decl_list(ctx: &mut LowerCtx<'_>, list: N, out: &mut Vec<Op>) -> Result<(), String> {
    for &d in list.as_variable_declaration_list().declarations.nodes() {
        let name = d.name().ok_or("missing variable name")?.text().to_owned();
        let init = d.initializer();

        // Check for struct reference binding: `const p = particles.at(i);` or `const p = particles[i];`
        if let Some(init_node) = init
            && let Some((ptr_expr, struct_name, mutable)) =
                try_lower_struct_ref_expr(ctx, init_node, out)?
        {
            let ptr_local = ctx.alloc_local(Type::Ptr);
            out.push(Op::LocalSet {
                idx: ptr_local,
                val: ptr_expr,
            });
            ctx.define(
                name,
                VarBinding::StructRef {
                    ptr_local,
                    struct_name,
                    mutable,
                },
            );
            continue;
        }

        // Check for function pointer variable: `const f: (x: i32) => i32 = cond ? opA : opB;`
        if let Some(tn) = d.type_node()
            && let Some((type_idx, param_tys, ret)) = ctx.parse_fnptr_annotation(tn)
        {
            let local = ctx.alloc_local(Type::Ptr);
            let val = if let Some(init_node) = init {
                lower_fnptr_expr(ctx, init_node, out)?
            } else {
                const_zero(Type::Ptr)
            };
            out.push(Op::LocalSet { idx: local, val });
            ctx.define(
                name,
                VarBinding::FnPtr {
                    local,
                    _type_idx: type_idx,
                    param_tys,
                    ret,
                },
            );
            continue;
        }

        // Also detect unannotated fnptr variable initialized from helper or ternary of helpers
        if let Some(init_node) = init
            && let Some((fn_val, type_idx, param_tys, ret)) =
                try_lower_inferred_fnptr(ctx, init_node, out)?
        {
            let local = ctx.alloc_local(Type::Ptr);
            out.push(Op::LocalSet {
                idx: local,
                val: fn_val,
            });
            ctx.define(
                name,
                VarBinding::FnPtr {
                    local,
                    _type_idx: type_idx,
                    param_tys,
                    ret,
                },
            );
            continue;
        }

        let explicit_ty = d.type_node().and_then(|t| ctx.parse_annotation_type(t));
        let (val, ty) = if let Some(init_node) = init {
            let (v, inferred) = lower_expr(ctx, init_node, explicit_ty, out)?;
            let final_ty = explicit_ty.unwrap_or(inferred);
            (coerce(v, inferred, final_ty), final_ty)
        } else {
            let final_ty = explicit_ty.unwrap_or(Type::I32);
            (const_zero(final_ty), final_ty)
        };
        let local = ctx.alloc_local(ty);
        out.push(Op::LocalSet { idx: local, val });
        ctx.define(name, VarBinding::Scalar { local, ty });
    }
    Ok(())
}

fn try_lower_struct_ref_expr(
    ctx: &mut LowerCtx<'_>,
    n: N,
    out: &mut Vec<Op>,
) -> Result<Option<(Expr, String, bool)>, String> {
    match n.kind() {
        K::CallExpression => {
            let callee = n.expression().unwrap();
            if callee.kind() == K::PropertyAccessExpression {
                let pa = callee.as_property_access_expression();
                if pa.name.text() == "at" && pa.expression.kind() == K::Identifier {
                    let bname = pa.expression.text();
                    if let Some(VarBinding::Buffer {
                        ptr_local,
                        elem: GpuElementType::Struct(sname),
                        elem_size,
                        mutable,
                        ..
                    }) = ctx.lookup(bname).cloned()
                    {
                        let args = n.arguments();
                        if args.len() != 1 {
                            return Err("buffer.at(i) expects 1 argument".to_owned());
                        }
                        let (idx_e, idx_ty) = lower_expr(ctx, args[0], Some(Type::U32), out)?;
                        let ptr =
                            ptr_add_indexed(Expr::LocalGet(ptr_local), idx_e, idx_ty, elem_size);
                        return Ok(Some((ptr, sname, mutable)));
                    }
                }
            }
            Ok(None)
        }
        K::ElementAccessExpression => {
            let ea = n.as_element_access_expression();
            if ea.expression.kind() == K::Identifier {
                let bname = ea.expression.text();
                if let Some(VarBinding::Buffer {
                    ptr_local,
                    elem: GpuElementType::Struct(sname),
                    elem_size,
                    mutable,
                    ..
                }) = ctx.lookup(bname).cloned()
                {
                    let (idx_e, idx_ty) =
                        lower_expr(ctx, ea.argument_expression, Some(Type::U32), out)?;
                    let ptr = ptr_add_indexed(Expr::LocalGet(ptr_local), idx_e, idx_ty, elem_size);
                    return Ok(Some((ptr, sname, mutable)));
                }
            }
            Ok(None)
        }
        K::PropertyAccessExpression => {
            let pa = n.as_property_access_expression();
            if let Some((base_ptr, base_sname, mutable)) =
                try_lower_struct_ref_expr(ctx, pa.expression, out)?
            {
                let fname = pa.name.text();
                let layout = ctx
                    .structs
                    .get(&base_sname)
                    .ok_or_else(|| format!("unknown struct '{base_sname}'"))?;
                let field = layout
                    .field(fname)
                    .ok_or_else(|| format!("struct '{base_sname}' has no field '{fname}'"))?;
                if let StructFieldType::Struct(sub_name) = &field.ty {
                    let sub_ptr = ptr_add_const(base_ptr, field.offset);
                    return Ok(Some((sub_ptr, sub_name.clone(), mutable)));
                }
            }
            Ok(None)
        }
        K::Identifier => {
            if let Some(VarBinding::StructRef {
                ptr_local,
                struct_name,
                mutable,
            }) = ctx.lookup(n.text()).cloned()
            {
                return Ok(Some((Expr::LocalGet(ptr_local), struct_name, mutable)));
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

#[allow(clippy::type_complexity)]
fn try_lower_inferred_fnptr(
    ctx: &mut LowerCtx<'_>,
    n: N,
    out: &mut Vec<Op>,
) -> Result<Option<(Expr, u32, Vec<Type>, Option<Type>)>, String> {
    match n.kind() {
        K::Identifier => {
            if let Some(h) = ctx.helpers.get(n.text()).cloned() {
                let ptys: Option<Vec<Type>> = h
                    .params
                    .iter()
                    .map(|(_, pt)| match pt {
                        HelperParamTy::Scalar(t) => Some(*t),
                        _ => None,
                    })
                    .collect();
                if let Some(param_tys) = ptys {
                    return Ok(Some((
                        Expr::FuncAddr(h.func_idx),
                        h.type_idx,
                        param_tys,
                        h.ret,
                    )));
                }
            }
            Ok(None)
        }
        K::ConditionalExpression => {
            let c = n.as_conditional_expression();
            if let Some((t_e, t_tidx, t_ptys, t_ret)) =
                try_lower_inferred_fnptr(ctx, c.when_true, out)?
                && let Some((f_e, _, _, _)) = try_lower_inferred_fnptr(ctx, c.when_false, out)?
            {
                let cond = lower_cond(ctx, c.condition, out)?;
                let sel = Expr::Select {
                    cond: Box::new(cond),
                    then_val: Box::new(t_e),
                    else_val: Box::new(f_e),
                };
                return Ok(Some((sel, t_tidx, t_ptys, t_ret)));
            }
            Ok(None)
        }
        K::ParenthesizedExpression => try_lower_inferred_fnptr(ctx, n.expression().unwrap(), out),
        _ => Ok(None),
    }
}

fn lower_fnptr_expr(ctx: &mut LowerCtx<'_>, n: N, out: &mut Vec<Op>) -> Result<Expr, String> {
    match n.kind() {
        K::Identifier => {
            let name = n.text();
            if let Some(h) = ctx.helpers.get(name) {
                return Ok(Expr::FuncAddr(h.func_idx));
            }
            if let Some(VarBinding::FnPtr { local, .. }) = ctx.lookup(name) {
                return Ok(Expr::LocalGet(*local));
            }
            Err(format!("unknown GPU function '{name}'"))
        }
        K::ConditionalExpression => {
            let c = n.as_conditional_expression();
            let cond = lower_cond(ctx, c.condition, out)?;
            let t = lower_fnptr_expr(ctx, c.when_true, out)?;
            let f = lower_fnptr_expr(ctx, c.when_false, out)?;
            Ok(Expr::Select {
                cond: Box::new(cond),
                then_val: Box::new(t),
                else_val: Box::new(f),
            })
        }
        K::ParenthesizedExpression => lower_fnptr_expr(ctx, n.expression().unwrap(), out),
        _ => Err("expected GPU function reference".to_owned()),
    }
}

// ---------------- Address & Memory Helpers ----------------

fn ptr_add_const(base: Expr, offset: u32) -> Expr {
    if offset == 0 {
        return base;
    }
    Expr::Binary {
        op: BinaryOp::Add,
        lhs: Box::new(base),
        rhs: Box::new(Expr::Const {
            ty: Type::Ptr,
            val: ConstVal::I64(offset as i64),
        }),
        ty: Type::Ptr,
    }
}

fn ptr_add_indexed(base: Expr, idx: Expr, idx_ty: Type, stride: u32) -> Expr {
    let idx64 = coerce(idx, idx_ty, Type::U64);
    let byte_off = if stride == 1 {
        idx64
    } else {
        Expr::Binary {
            op: BinaryOp::Mul,
            lhs: Box::new(idx64),
            rhs: Box::new(const_u64(stride as u64)),
            ty: Type::U64,
        }
    };
    Expr::Binary {
        op: BinaryOp::Add,
        lhs: Box::new(base),
        rhs: Box::new(coerce(byte_off, Type::U64, Type::Ptr)),
        ty: Type::Ptr,
    }
}

/// Resolves a struct field/fixed-array lvalue chain to `(ptr_expr, scalar_type, mutable)`.
fn resolve_lvalue_mem(
    ctx: &mut LowerCtx<'_>,
    n: N,
    out: &mut Vec<Op>,
) -> Result<Option<(Expr, GpuScalarType, bool)>, String> {
    if n.kind() == K::PropertyAccessExpression {
        let pa = n.as_property_access_expression();
        if let Some((base_ptr, sname, mutable)) =
            try_lower_struct_ref_expr(ctx, pa.expression, out)?
        {
            let fname = pa.name.text();
            let layout = ctx
                .structs
                .get(&sname)
                .ok_or_else(|| format!("unknown struct '{sname}'"))?
                .clone();
            let field = layout
                .field(fname)
                .ok_or_else(|| format!("struct '{sname}' has no field '{fname}'"))?;
            let st = struct_field_to_scalar(&field.ty)
                .ok_or_else(|| format!("field '{sname}.{fname}' is not a scalar GPU field"))?;
            let addr = ptr_add_const(base_ptr, field.offset);
            return Ok(Some((addr, st, mutable)));
        }
    } else if n.kind() == K::ElementAccessExpression {
        let ea = n.as_element_access_expression();
        // Fixed-array field access: `p.arr[j]`
        if ea.expression.kind() == K::PropertyAccessExpression {
            let pa = ea.expression.as_property_access_expression();
            if let Some((base_ptr, sname, mutable)) =
                try_lower_struct_ref_expr(ctx, pa.expression, out)?
            {
                let fname = pa.name.text();
                let layout = ctx
                    .structs
                    .get(&sname)
                    .ok_or_else(|| format!("unknown struct '{sname}'"))?
                    .clone();
                let field = layout
                    .field(fname)
                    .ok_or_else(|| format!("struct '{sname}' has no field '{fname}'"))?;
                if let StructFieldType::FixedArray(elem, _len) = &field.ty
                    && let Some(st) = struct_field_to_scalar(elem)
                {
                    let (idx_e, idx_ty) =
                        lower_expr(ctx, ea.argument_expression, Some(Type::U32), out)?;
                    let field_base = ptr_add_const(base_ptr, field.offset);
                    let addr = ptr_add_indexed(field_base, idx_e, idx_ty, st.byte_size());
                    return Ok(Some((addr, st, mutable)));
                }
            }
        }
    }
    Ok(None)
}

fn emit_scalar_load(addr: Expr, s: GpuScalarType) -> (Expr, Type) {
    let mty = scalar_to_mem(s);
    let align = s.byte_size();
    let raw = Expr::Load {
        ty: mty,
        ptr: Box::new(addr),
        offset: 0,
        align,
    };
    let work_ty = gpu_work_type(s);
    let loaded_ty = match mty {
        MemType::I8 => Type::I8,
        MemType::U8 => Type::U8,
        MemType::I16 => Type::I16,
        MemType::U16 => Type::U16,
        MemType::I32 => Type::I32,
        MemType::I64 => Type::I64,
        MemType::F32 => Type::F32,
        MemType::F64 => Type::F64,
        MemType::Ptr | MemType::V128 => Type::U64,
    };
    (coerce(raw, loaded_ty, work_ty), work_ty)
}

fn emit_scalar_store(addr: Expr, s: GpuScalarType, val: Expr, val_ty: Type) -> Op {
    let mty = scalar_to_mem(s);
    let store_ty = match mty {
        MemType::I8 => Type::I8,
        MemType::U8 => Type::U8,
        MemType::I16 => Type::I16,
        MemType::U16 => Type::U16,
        MemType::I32 => Type::I32,
        MemType::I64 => Type::I64,
        MemType::F32 => Type::F32,
        MemType::F64 => Type::F64,
        MemType::Ptr | MemType::V128 => Type::U64,
    };
    Op::Store {
        ty: mty,
        ptr: addr,
        val: coerce(val, val_ty, store_ty),
        offset: 0,
        align: s.byte_size(),
    }
}

// ---------------- Expression Statement & Assignment Lowering ----------------

fn lower_expr_stmt(ctx: &mut LowerCtx<'_>, n: N, out: &mut Vec<Op>) -> Result<(), String> {
    match n.kind() {
        K::CallExpression => {
            if try_lower_void_call(ctx, n, out)? {
                return Ok(());
            }
            let (e, _) = lower_expr(ctx, n, None, out)?;
            out.push(Op::Drop { val: e });
            Ok(())
        }
        K::BinaryExpression => {
            let b = n.as_binary_expression();
            if is_assignment_op(b.operator_token.kind()) {
                lower_assignment(ctx, b.left, b.operator_token.kind(), b.right(), out)?;
                return Ok(());
            }
            let (e, _) = lower_expr(ctx, n, None, out)?;
            out.push(Op::Drop { val: e });
            Ok(())
        }
        K::PrefixUnaryExpression | K::PostfixUnaryExpression => {
            let (op, operand) = if n.kind() == K::PrefixUnaryExpression {
                let u = n.as_prefix_unary_expression();
                (u.operator, u.operand)
            } else {
                let u = n.as_postfix_unary_expression();
                (u.operator, u.operand)
            };
            if matches!(op, K::PlusPlusToken | K::MinusMinusToken) {
                let _ = lower_update_expr(ctx, operand, op == K::PlusPlusToken, true, out)?;
                return Ok(());
            }
            let (e, _) = lower_expr(ctx, n, None, out)?;
            out.push(Op::Drop { val: e });
            Ok(())
        }
        _ => {
            let (e, _) = lower_expr(ctx, n, None, out)?;
            out.push(Op::Drop { val: e });
            Ok(())
        }
    }
}

fn is_assignment_op(op: K) -> bool {
    matches!(
        op,
        K::EqualsToken
            | K::PlusEqualsToken
            | K::MinusEqualsToken
            | K::AsteriskEqualsToken
            | K::SlashEqualsToken
            | K::PercentEqualsToken
            | K::AmpersandEqualsToken
            | K::BarEqualsToken
            | K::CaretEqualsToken
            | K::LessThanLessThanEqualsToken
            | K::GreaterThanGreaterThanEqualsToken
            | K::GreaterThanGreaterThanGreaterThanEqualsToken
    )
}

fn compound_binop(op: K) -> Option<(BinaryOp, bool)> {
    match op {
        K::PlusEqualsToken => Some((BinaryOp::Add, false)),
        K::MinusEqualsToken => Some((BinaryOp::Sub, false)),
        K::AsteriskEqualsToken => Some((BinaryOp::Mul, false)),
        K::SlashEqualsToken => Some((BinaryOp::Div, false)),
        K::PercentEqualsToken => Some((BinaryOp::Rem, false)),
        K::AmpersandEqualsToken => Some((BinaryOp::And, false)),
        K::BarEqualsToken => Some((BinaryOp::Or, false)),
        K::CaretEqualsToken => Some((BinaryOp::Xor, false)),
        K::LessThanLessThanEqualsToken => Some((BinaryOp::Shl, false)),
        K::GreaterThanGreaterThanEqualsToken => Some((BinaryOp::Shr, false)),
        K::GreaterThanGreaterThanGreaterThanEqualsToken => Some((BinaryOp::Shr, true)),
        _ => None,
    }
}

fn lower_assignment(
    ctx: &mut LowerCtx<'_>,
    left: N,
    op: K,
    right: N,
    out: &mut Vec<Op>,
) -> Result<(Expr, Type), String> {
    // 1. Local scalar variable assignment
    if left.kind() == K::Identifier {
        let name = left.text();
        if let Some(VarBinding::Scalar { local, ty }) = ctx.lookup(name).cloned() {
            let (rhs_e, rhs_ty) = lower_expr(ctx, right, Some(ty), out)?;
            let val = if let Some((bop, unsigned_shr)) = compound_binop(op) {
                build_binary(bop, unsigned_shr, Expr::LocalGet(local), ty, rhs_e, rhs_ty).0
            } else {
                rhs_e
            };
            let val = coerce(
                val,
                if op == K::EqualsToken {
                    rhs_ty
                } else {
                    unify_numeric(ty, rhs_ty)
                },
                ty,
            );
            out.push(Op::LocalSet { idx: local, val });
            return Ok((Expr::LocalGet(local), ty));
        }
        if let Some(VarBinding::FnPtr { local, .. }) = ctx.lookup(name).cloned() {
            let val = lower_fnptr_expr(ctx, right, out)?;
            out.push(Op::LocalSet { idx: local, val });
            return Ok((Expr::LocalGet(local), Type::Ptr));
        }
        return Err(format!(
            "cannot assign to unknown or immutable GPU variable '{name}'"
        ));
    }

    // 2. Buffer or shared element assignment: `out[i] = v` / `sdata[lid] = v`
    if left.kind() == K::ElementAccessExpression {
        let ea = left.as_element_access_expression();
        if ea.expression.kind() == K::Identifier {
            let bname = ea.expression.text();
            if let Some(VarBinding::Buffer {
                ptr_local,
                len_local,
                elem: GpuElementType::Scalar(s),
                elem_size,
                mutable,
            }) = ctx.lookup(bname).cloned()
            {
                if !mutable {
                    return Err(format!("cannot write to read-only Buffer '{bname}'"));
                }
                let work_ty = gpu_work_type(s);
                let (idx_e, idx_ty) =
                    lower_expr(ctx, ea.argument_expression, Some(Type::U32), out)?;
                let idx_u32 = coerce(idx_e, idx_ty, Type::U32);
                let idx_local = ctx.alloc_local(Type::U32);
                out.push(Op::LocalSet {
                    idx: idx_local,
                    val: idx_u32,
                });
                let (rhs_e, rhs_ty) = lower_expr(ctx, right, Some(work_ty), out)?;
                let addr = ptr_add_indexed(
                    Expr::LocalGet(ptr_local),
                    Expr::LocalGet(idx_local),
                    Type::U32,
                    elem_size,
                );
                let final_val = if let Some((bop, unsigned_shr)) = compound_binop(op) {
                    let (cur_e, cur_ty) = emit_scalar_load(addr.clone(), s);
                    let (res_e, res_ty) =
                        build_binary(bop, unsigned_shr, cur_e, cur_ty, rhs_e, rhs_ty);
                    coerce(res_e, res_ty, work_ty)
                } else {
                    coerce(rhs_e, rhs_ty, work_ty)
                };
                let cond = Expr::Binary {
                    op: BinaryOp::Lt,
                    lhs: Box::new(Expr::LocalGet(idx_local)),
                    rhs: Box::new(Expr::LocalGet(len_local)),
                    ty: Type::U32,
                };
                let store_op = emit_scalar_store(addr, s, final_val, work_ty);
                out.push(Op::If {
                    cond,
                    then_body: vec![store_op],
                    else_body: Vec::new(),
                });
                return Ok((const_zero(work_ty), work_ty));
            }
            if let Some(sv) = ctx.shared_vars.get(bname).cloned()
                && let GpuElementType::Scalar(s) = sv.elem
            {
                let work_ty = gpu_work_type(s);
                let (idx_e, idx_ty) =
                    lower_expr(ctx, ea.argument_expression, Some(Type::U32), out)?;
                let idx_u32 = coerce(idx_e, idx_ty, Type::U32);
                let idx_local = ctx.alloc_local(Type::U32);
                out.push(Op::LocalSet {
                    idx: idx_local,
                    val: idx_u32,
                });
                let (rhs_e, rhs_ty) = lower_expr(ctx, right, Some(work_ty), out)?;
                let addr = ptr_add_indexed(
                    Expr::GpuSharedAddr(sv.var_idx),
                    Expr::LocalGet(idx_local),
                    Type::U32,
                    sv.elem_size,
                );
                let final_val = if let Some((bop, unsigned_shr)) = compound_binop(op) {
                    let (cur_e, cur_ty) = emit_scalar_load(addr.clone(), s);
                    let (res_e, res_ty) =
                        build_binary(bop, unsigned_shr, cur_e, cur_ty, rhs_e, rhs_ty);
                    coerce(res_e, res_ty, work_ty)
                } else {
                    coerce(rhs_e, rhs_ty, work_ty)
                };
                let cond = Expr::Binary {
                    op: BinaryOp::Lt,
                    lhs: Box::new(Expr::LocalGet(idx_local)),
                    rhs: Box::new(const_u32(sv.count)),
                    ty: Type::U32,
                };
                let store_op = emit_scalar_store(addr, s, final_val, work_ty);
                out.push(Op::If {
                    cond,
                    then_body: vec![store_op],
                    else_body: Vec::new(),
                });
                return Ok((const_zero(work_ty), work_ty));
            }
        }
    }

    // 3. Struct field or fixed-array field assignment: `p.x = ...`, `p.pos.x += ...`, `p.arr[j] = ...`
    if let Some((addr, s, mutable)) = resolve_lvalue_mem(ctx, left, out)? {
        if !mutable {
            return Err("cannot write to field of read-only Buffer struct".to_owned());
        }
        let work_ty = gpu_work_type(s);
        let (rhs_e, rhs_ty) = lower_expr(ctx, right, Some(work_ty), out)?;
        let final_val = if let Some((bop, unsigned_shr)) = compound_binop(op) {
            let (cur_e, cur_ty) = emit_scalar_load(addr.clone(), s);
            let (res_e, res_ty) = build_binary(bop, unsigned_shr, cur_e, cur_ty, rhs_e, rhs_ty);
            coerce(res_e, res_ty, work_ty)
        } else {
            coerce(rhs_e, rhs_ty, work_ty)
        };
        out.push(emit_scalar_store(addr, s, final_val, work_ty));
        return Ok((const_zero(work_ty), work_ty));
    }

    Err("unsupported assignment target in GPU kernel".to_owned())
}

fn lower_update_expr(
    ctx: &mut LowerCtx<'_>,
    operand: N,
    is_inc: bool,
    is_prefix: bool,
    out: &mut Vec<Op>,
) -> Result<(Expr, Type), String> {
    if operand.kind() != K::Identifier {
        return Err("++/-- only supported on local scalar variables in GPU kernels".to_owned());
    }
    let name = operand.text();
    let Some(VarBinding::Scalar { local, ty }) = ctx.lookup(name).cloned() else {
        return Err(format!("++/-- target '{name}' is not a scalar variable"));
    };
    let one = match ty {
        Type::I32 => const_i32(1),
        Type::U32 => const_u32(1),
        Type::I64 => Expr::Const {
            ty: Type::I64,
            val: ConstVal::I64(1),
        },
        Type::U64 => const_u64(1),
        Type::F32 => Expr::Const {
            ty: Type::F32,
            val: ConstVal::f32(1.0),
        },
        Type::F64 => Expr::Const {
            ty: Type::F64,
            val: ConstVal::f64(1.0),
        },
        _ => const_i32(1),
    };
    let op = if is_inc { BinaryOp::Add } else { BinaryOp::Sub };
    if is_prefix {
        let next = Expr::Binary {
            op,
            lhs: Box::new(Expr::LocalGet(local)),
            rhs: Box::new(one),
            ty,
        };
        out.push(Op::LocalSet {
            idx: local,
            val: next,
        });
        Ok((Expr::LocalGet(local), ty))
    } else {
        let old_tmp = ctx.alloc_local(ty);
        out.push(Op::LocalSet {
            idx: old_tmp,
            val: Expr::LocalGet(local),
        });
        let next = Expr::Binary {
            op,
            lhs: Box::new(Expr::LocalGet(old_tmp)),
            rhs: Box::new(one),
            ty,
        };
        out.push(Op::LocalSet {
            idx: local,
            val: next,
        });
        Ok((Expr::LocalGet(old_tmp), ty))
    }
}

// ---------------- Void Call Lowering (sync.*, buf.set, sdata.store, void helpers) ----------------

fn try_lower_void_call(ctx: &mut LowerCtx<'_>, n: N, out: &mut Vec<Op>) -> Result<bool, String> {
    let callee = n.expression().unwrap();
    let args = n.arguments();

    // sync.workgroup(), sync.workgroupMemory(), sync.subgroup(), sync.deviceMemory()
    if callee.kind() == K::PropertyAccessExpression {
        let pa = callee.as_property_access_expression();
        let obj_text = node_text(ctx.source, pa.expression);
        let method = pa.name.text();
        if obj_text == "sync" || obj_text == "gpu.sync" {
            let (kind, scope) = match method {
                "workgroup" => (GpuBarrierKind::Control, GpuScope::Workgroup),
                "workgroupMemory" => (GpuBarrierKind::Memory, GpuScope::Workgroup),
                "subgroup" => (GpuBarrierKind::Control, GpuScope::Subgroup),
                "deviceMemory" => (GpuBarrierKind::Memory, GpuScope::Device),
                _ => return Err(format!("unknown sync method '{method}'")),
            };
            out.push(Op::GpuBarrier { kind, scope });
            return Ok(true);
        }

        // buf.set(idx, val)
        if pa.expression.kind() == K::Identifier {
            let recv = pa.expression.text();
            if method == "set"
                && let Some(VarBinding::Buffer {
                    ptr_local,
                    len_local,
                    elem: GpuElementType::Scalar(s),
                    elem_size,
                    mutable,
                }) = ctx.lookup(recv).cloned()
            {
                if !mutable {
                    return Err(format!("cannot call .set() on read-only Buffer '{recv}'"));
                }
                if args.len() != 2 {
                    return Err(format!("{recv}.set(idx, val) expects 2 arguments"));
                }
                let work_ty = gpu_work_type(s);
                let (idx_e, idx_ty) = lower_expr(ctx, args[0], Some(Type::U32), out)?;
                let idx_local = ctx.alloc_local(Type::U32);
                out.push(Op::LocalSet {
                    idx: idx_local,
                    val: coerce(idx_e, idx_ty, Type::U32),
                });
                let (val_e, val_ty) = lower_expr(ctx, args[1], Some(work_ty), out)?;
                let addr = ptr_add_indexed(
                    Expr::LocalGet(ptr_local),
                    Expr::LocalGet(idx_local),
                    Type::U32,
                    elem_size,
                );
                let cond = Expr::Binary {
                    op: BinaryOp::Lt,
                    lhs: Box::new(Expr::LocalGet(idx_local)),
                    rhs: Box::new(Expr::LocalGet(len_local)),
                    ty: Type::U32,
                };
                let store_op = emit_scalar_store(addr, s, val_e, val_ty);
                out.push(Op::If {
                    cond,
                    then_body: vec![store_op],
                    else_body: Vec::new(),
                });
                return Ok(true);
            }
            // sdata.store(idx, val) / sdata.set(idx, val)
            if matches!(method, "store" | "set")
                && let Some(sv) = ctx.shared_vars.get(recv).cloned()
                && let GpuElementType::Scalar(s) = sv.elem
            {
                if args.len() != 2 {
                    return Err(format!("{recv}.{method}(idx, val) expects 2 arguments"));
                }
                let work_ty = gpu_work_type(s);
                let (idx_e, idx_ty) = lower_expr(ctx, args[0], Some(Type::U32), out)?;
                let idx_local = ctx.alloc_local(Type::U32);
                out.push(Op::LocalSet {
                    idx: idx_local,
                    val: coerce(idx_e, idx_ty, Type::U32),
                });
                let (val_e, val_ty) = lower_expr(ctx, args[1], Some(work_ty), out)?;
                let addr = ptr_add_indexed(
                    Expr::GpuSharedAddr(sv.var_idx),
                    Expr::LocalGet(idx_local),
                    Type::U32,
                    sv.elem_size,
                );
                let cond = Expr::Binary {
                    op: BinaryOp::Lt,
                    lhs: Box::new(Expr::LocalGet(idx_local)),
                    rhs: Box::new(const_u32(sv.count)),
                    ty: Type::U32,
                };
                let store_op = emit_scalar_store(addr, s, val_e, val_ty);
                out.push(Op::If {
                    cond,
                    then_body: vec![store_op],
                    else_body: Vec::new(),
                });
                return Ok(true);
            }
        }

        // atomic.store(buf, idx, val)
        if (obj_text == "atomic" || obj_text == "gpu.atomic") && method == "store" {
            let _ = lower_atomic_call(ctx, method, args, out)?;
            return Ok(true);
        }
    }

    // Direct call to void helper function
    if callee.kind() == K::Identifier {
        let fname = callee.text();
        if let Some(h) = ctx.helpers.get(fname).cloned()
            && h.ret.is_none()
        {
            let lowered_args = lower_helper_args(ctx, &h.params, args, out)?;
            out.push(Op::Call {
                func_idx: h.func_idx,
                args: lowered_args,
            });
            return Ok(true);
        }
        if let Some(VarBinding::FnPtr {
            local,
            _type_idx: _,
            param_tys,
            ret: None,
        }) = ctx.lookup(fname).cloned()
        {
            let sig_idx = ctx.intern_call_c_sig(&param_tys, None);
            let mut lowered_args = Vec::with_capacity(param_tys.len());
            for (i, &pt) in param_tys.iter().enumerate() {
                let a = args.get(i).ok_or("missing argument in indirect GPU call")?;
                let (e, t) = lower_expr(ctx, *a, Some(pt), out)?;
                lowered_args.push(coerce(e, t, pt));
            }
            out.push(Op::CallCIndirect {
                sig_idx,
                callee: Expr::LocalGet(local),
                args: lowered_args,
                sret_dst: None,
                ret_local: None,
            });
            return Ok(true);
        }
    }

    Ok(false)
}

fn lower_helper_args(
    ctx: &mut LowerCtx<'_>,
    params: &[(String, HelperParamTy)],
    args: &[N],
    out: &mut Vec<Op>,
) -> Result<Vec<Expr>, String> {
    if args.len() != params.len() {
        return Err(format!(
            "GPU helper expects {} arguments, got {}",
            params.len(),
            args.len()
        ));
    }
    let mut out_args = Vec::new();
    for ((_, pty), &arg) in params.iter().zip(args.iter()) {
        match pty {
            HelperParamTy::Scalar(t) => {
                let (e, ety) = lower_expr(ctx, arg, Some(*t), out)?;
                out_args.push(coerce(e, ety, *t));
            }
            HelperParamTy::Buffer { .. } => {
                if arg.kind() != K::Identifier {
                    return Err("buffer argument must be a buffer variable".to_owned());
                }
                let bname = arg.text();
                let Some(VarBinding::Buffer {
                    ptr_local,
                    len_local,
                    ..
                }) = ctx.lookup(bname)
                else {
                    return Err(format!("'{bname}' is not a GPU buffer"));
                };
                out_args.push(Expr::LocalGet(*ptr_local));
                out_args.push(Expr::LocalGet(*len_local));
            }
            HelperParamTy::FnPtr { .. } => {
                out_args.push(lower_fnptr_expr(ctx, arg, out)?);
            }
        }
    }
    Ok(out_args)
}

fn lower_atomic_call(
    ctx: &mut LowerCtx<'_>,
    method: &str,
    args: &[N],
    out: &mut Vec<Op>,
) -> Result<(Expr, Type), String> {
    let aop = match method {
        "load" => AtomicOp::Load,
        "store" => AtomicOp::Store,
        "add" => AtomicOp::Add,
        "sub" => AtomicOp::Sub,
        "and" => AtomicOp::And,
        "or" => AtomicOp::Or,
        "xor" => AtomicOp::Xor,
        "xchg" | "exchange" => AtomicOp::Xchg,
        "cmpxchg" | "compareExchange" => AtomicOp::Cmpxchg,
        _ => return Err(format!("unknown atomic method '{method}'")),
    };
    if args.len() < 2 {
        return Err(format!("atomic.{method} requires at least (target, index)"));
    }
    let target = args[0];
    if target.kind() != K::Identifier {
        return Err("atomic target must be a BufferMut or Shared variable".to_owned());
    }
    let tname = target.text();
    let (base_ptr, elem_s, stride) = if let Some(VarBinding::Buffer {
        ptr_local,
        elem: GpuElementType::Scalar(s),
        elem_size,
        mutable,
        ..
    }) = ctx.lookup(tname).cloned()
    {
        if !mutable && aop != AtomicOp::Load {
            return Err(format!(
                "cannot perform atomic.{method} on read-only Buffer '{tname}'"
            ));
        }
        (Expr::LocalGet(ptr_local), s, elem_size)
    } else if let Some(sv) = ctx.shared_vars.get(tname).cloned()
        && let GpuElementType::Scalar(s) = sv.elem
    {
        (Expr::GpuSharedAddr(sv.var_idx), s, sv.elem_size)
    } else {
        return Err(format!(
            "atomic target '{tname}' must be a scalar BufferMut or Shared"
        ));
    };
    let width = elem_s.byte_size() as u8;
    if width != 4 && width != 8 {
        return Err(format!(
            "GPU atomics require 32-bit or 64-bit integer elements, got {width} bytes"
        ));
    }
    let work_ty = gpu_work_type(elem_s);
    let (idx_e, idx_ty) = lower_expr(ctx, args[1], Some(Type::U32), out)?;
    let addr = ptr_add_indexed(base_ptr, idx_e, idx_ty, stride);

    let val = if args.len() >= 3 {
        let (v, vt) = lower_expr(ctx, args[2], Some(work_ty), out)?;
        Some(coerce(v, vt, work_ty))
    } else {
        None
    };
    let replacement = if aop == AtomicOp::Cmpxchg {
        let rnode = args
            .get(3)
            .ok_or("atomic.cmpxchg expects 4 args (buf, idx, expected, replacement)")?;
        let (r, rt) = lower_expr(ctx, *rnode, Some(work_ty), out)?;
        Some(coerce(r, rt, work_ty))
    } else {
        None
    };
    let dest = if aop == AtomicOp::Store {
        None
    } else {
        Some(ctx.alloc_local(work_ty))
    };
    out.push(Op::Atomic {
        op: aop,
        width,
        offset: 0,
        ptr: Some(addr),
        val,
        replacement,
        dest,
    });
    if let Some(d) = dest {
        Ok((Expr::LocalGet(d), work_ty))
    } else {
        Ok((const_zero(work_ty), work_ty))
    }
}

// ---------------- Expression Lowering ----------------

fn lower_cond(ctx: &mut LowerCtx<'_>, n: N, out: &mut Vec<Op>) -> Result<Expr, String> {
    let (e, ty) = lower_expr(ctx, n, Some(Type::I32), out)?;
    if ty == Type::I32 {
        Ok(e)
    } else {
        Ok(Expr::Binary {
            op: BinaryOp::Ne,
            lhs: Box::new(e),
            rhs: Box::new(const_zero(ty)),
            ty,
        })
    }
}

fn build_binary(
    op: BinaryOp,
    unsigned_shr: bool,
    lhs: Expr,
    lty: Type,
    rhs: Expr,
    rty: Type,
) -> (Expr, Type) {
    if matches!(
        op,
        BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
    ) {
        let cmp_ty = unify_numeric(lty, rty);
        let e = Expr::Binary {
            op,
            lhs: Box::new(coerce(lhs, lty, cmp_ty)),
            rhs: Box::new(coerce(rhs, rty, cmp_ty)),
            ty: cmp_ty,
        };
        return (e, Type::I32);
    }
    if unsigned_shr {
        let ty = if is_64_type(lty) {
            Type::U64
        } else {
            Type::U32
        };
        let e = Expr::Binary {
            op: BinaryOp::Shr,
            lhs: Box::new(coerce(lhs, lty, ty)),
            rhs: Box::new(coerce(rhs, rty, ty)),
            ty,
        };
        return (e, ty);
    }
    let ty = if matches!(
        op,
        BinaryOp::And | BinaryOp::Or | BinaryOp::Xor | BinaryOp::Shl | BinaryOp::Shr
    ) {
        let u = unify_numeric(lty, rty);
        if is_float_type(u) { Type::I32 } else { u }
    } else {
        unify_numeric(lty, rty)
    };
    let e = Expr::Binary {
        op,
        lhs: Box::new(coerce(lhs, lty, ty)),
        rhs: Box::new(coerce(rhs, rty, ty)),
        ty,
    };
    (e, ty)
}

fn lower_expr(
    ctx: &mut LowerCtx<'_>,
    n: N,
    hint: Option<Type>,
    out: &mut Vec<Op>,
) -> Result<(Expr, Type), String> {
    match n.kind() {
        K::ParenthesizedExpression => lower_expr(ctx, n.expression().unwrap(), hint, out),
        K::AsExpression | K::TypeAssertionExpression => {
            let target = n.type_node().and_then(|t| ctx.parse_annotation_type(t));
            let (e, ty) = lower_expr(ctx, n.expression().unwrap(), target, out)?;
            if let Some(t) = target {
                Ok((coerce(e, ty, t), t))
            } else {
                Ok((e, ty))
            }
        }
        K::NonNullExpression | K::SatisfiesExpression => {
            lower_expr(ctx, n.expression().unwrap(), hint, out)
        }
        K::TrueKeyword => Ok((const_u32(1), Type::U32)),
        K::FalseKeyword => Ok((const_u32(0), Type::U32)),
        K::NumericLiteral => {
            let txt = node_text(ctx.source, n).replace('_', "");
            let is_fp = txt.contains('.') || txt.contains('e') || txt.contains('E');
            if is_fp {
                let v: f64 = txt
                    .parse()
                    .map_err(|_| format!("invalid float literal '{txt}'"))?;
                let ty = match hint {
                    Some(Type::F64) => Type::F64,
                    _ => Type::F32,
                };
                let c = if ty == Type::F64 {
                    ConstVal::f64(v)
                } else {
                    ConstVal::f32(v as f32)
                };
                Ok((Expr::Const { ty, val: c }, ty))
            } else {
                let v: i64 =
                    if let Some(hex) = txt.strip_prefix("0x").or_else(|| txt.strip_prefix("0X")) {
                        i64::from_str_radix(hex, 16)
                            .map_err(|_| format!("invalid hex literal '{txt}'"))?
                    } else {
                        txt.parse()
                            .map_err(|_| format!("invalid int literal '{txt}'"))?
                    };
                let ty = hint.unwrap_or(Type::I32);
                match ty {
                    Type::I32 => Ok((const_i32(v as i32), Type::I32)),
                    Type::U32 => Ok((const_u32(v as u32), Type::U32)),
                    Type::I64 => Ok((
                        Expr::Const {
                            ty: Type::I64,
                            val: ConstVal::I64(v),
                        },
                        Type::I64,
                    )),
                    Type::U64 => Ok((const_u64(v as u64), Type::U64)),
                    Type::F32 => Ok((
                        Expr::Const {
                            ty: Type::F32,
                            val: ConstVal::f32(v as f32),
                        },
                        Type::F32,
                    )),
                    Type::F64 => Ok((
                        Expr::Const {
                            ty: Type::F64,
                            val: ConstVal::f64(v as f64),
                        },
                        Type::F64,
                    )),
                    _ => Ok((const_i32(v as i32), Type::I32)),
                }
            }
        }
        K::Identifier => {
            let name = n.text();
            if let Some(VarBinding::Scalar { local, ty }) = ctx.lookup(name) {
                return Ok((Expr::LocalGet(*local), *ty));
            }
            if let Some(c) = ctx.top_consts.get(name) {
                return match c {
                    ConstBinding::Int(v) => {
                        let ty = hint.unwrap_or(Type::I32);
                        match ty {
                            Type::U32 => Ok((const_u32(*v as u32), Type::U32)),
                            Type::I64 => Ok((
                                Expr::Const {
                                    ty: Type::I64,
                                    val: ConstVal::I64(*v),
                                },
                                Type::I64,
                            )),
                            Type::U64 => Ok((const_u64(*v as u64), Type::U64)),
                            Type::F32 => Ok((
                                Expr::Const {
                                    ty: Type::F32,
                                    val: ConstVal::f32(*v as f32),
                                },
                                Type::F32,
                            )),
                            Type::F64 => Ok((
                                Expr::Const {
                                    ty: Type::F64,
                                    val: ConstVal::f64(*v as f64),
                                },
                                Type::F64,
                            )),
                            _ => Ok((const_i32(*v as i32), Type::I32)),
                        }
                    }
                    ConstBinding::Float(v) => {
                        let ty = if hint == Some(Type::F64) {
                            Type::F64
                        } else {
                            Type::F32
                        };
                        let val = if ty == Type::F64 {
                            ConstVal::f64(*v)
                        } else {
                            ConstVal::f32(*v as f32)
                        };
                        Ok((Expr::Const { ty, val }, ty))
                    }
                    ConstBinding::Bool(b) => Ok((const_u32(u32::from(*b)), Type::U32)),
                };
            }
            Err(format!("unknown GPU identifier '{name}'"))
        }
        K::PropertyAccessExpression => {
            let pa = n.as_property_access_expression();
            let prop = pa.name.text();

            // gpu.globalId().x/y/z etc.
            if pa.expression.kind() == K::CallExpression
                && let Some(b) = try_match_gpu_dim3_builtin(ctx.source, pa.expression, prop)
            {
                return Ok((Expr::GpuBuiltin(b), Type::U32));
            }

            // buf.length / sdata.length
            if prop == "length" && pa.expression.kind() == K::Identifier {
                let recv = pa.expression.text();
                if let Some(VarBinding::Buffer { len_local, .. }) = ctx.lookup(recv) {
                    return Ok((Expr::LocalGet(*len_local), Type::U32));
                }
                if let Some(sv) = ctx.shared_vars.get(recv) {
                    return Ok((const_u32(sv.count), Type::U32));
                }
            }

            // Struct field read: `p.x`, `particles.at(i).x`, `p.pos.x`
            if let Some((addr, s, _)) = resolve_lvalue_mem(ctx, n, out)? {
                return Ok(emit_scalar_load(addr, s));
            }

            Err(format!(
                "unsupported property access '.{prop}' in GPU kernel"
            ))
        }
        K::ElementAccessExpression => {
            let ea = n.as_element_access_expression();
            // Struct fixed-array element read: `p.arr[j]`
            if let Some((addr, s, _)) = resolve_lvalue_mem(ctx, n, out)? {
                return Ok(emit_scalar_load(addr, s));
            }
            // Buffer or Shared scalar indexing: `buf[i]` / `sdata[lid]`
            if ea.expression.kind() == K::Identifier {
                let recv = ea.expression.text();
                if let Some(VarBinding::Buffer {
                    ptr_local,
                    len_local,
                    elem: GpuElementType::Scalar(s),
                    elem_size,
                    ..
                }) = ctx.lookup(recv).cloned()
                {
                    return lower_buffer_checked_load(
                        ctx,
                        Expr::LocalGet(ptr_local),
                        Expr::LocalGet(len_local),
                        s,
                        elem_size,
                        ea.argument_expression,
                        None,
                        out,
                    );
                }
                if let Some(sv) = ctx.shared_vars.get(recv).cloned()
                    && let GpuElementType::Scalar(s) = sv.elem
                {
                    return lower_buffer_checked_load(
                        ctx,
                        Expr::GpuSharedAddr(sv.var_idx),
                        const_u32(sv.count),
                        s,
                        sv.elem_size,
                        ea.argument_expression,
                        None,
                        out,
                    );
                }
            }
            Err("unsupported element access in GPU kernel".to_owned())
        }
        K::CallExpression => lower_call_expr(ctx, n, hint, out),
        K::PrefixUnaryExpression => {
            let u = n.as_prefix_unary_expression();
            match u.operator {
                K::PlusPlusToken => lower_update_expr(ctx, u.operand, true, true, out),
                K::MinusMinusToken => lower_update_expr(ctx, u.operand, false, true, out),
                K::PlusToken => lower_expr(ctx, u.operand, hint, out),
                K::MinusToken => {
                    let (v, ty) = lower_expr(ctx, u.operand, hint, out)?;
                    if is_float_type(ty) {
                        Ok((
                            Expr::Unary {
                                op: UnaryOp::Neg,
                                val: Box::new(v),
                                ty,
                            },
                            ty,
                        ))
                    } else {
                        let sty = if ty == Type::U32 {
                            Type::I32
                        } else if ty == Type::U64 {
                            Type::I64
                        } else {
                            ty
                        };
                        let cv = coerce(v, ty, sty);
                        Ok((
                            Expr::Binary {
                                op: BinaryOp::Sub,
                                lhs: Box::new(const_zero(sty)),
                                rhs: Box::new(cv),
                                ty: sty,
                            },
                            sty,
                        ))
                    }
                }
                K::ExclamationToken => {
                    let c = lower_cond(ctx, u.operand, out)?;
                    Ok((
                        Expr::Binary {
                            op: BinaryOp::Eq,
                            lhs: Box::new(c),
                            rhs: Box::new(const_i32(0)),
                            ty: Type::I32,
                        },
                        Type::I32,
                    ))
                }
                K::TildeToken => {
                    let (v, ty) = lower_expr(ctx, u.operand, hint, out)?;
                    let ity = if is_float_type(ty) { Type::I32 } else { ty };
                    let cv = coerce(v, ty, ity);
                    let all_ones = if is_64_type(ity) {
                        Expr::Const {
                            ty: ity,
                            val: ConstVal::I64(-1),
                        }
                    } else {
                        Expr::Const {
                            ty: ity,
                            val: ConstVal::I32(-1),
                        }
                    };
                    Ok((
                        Expr::Binary {
                            op: BinaryOp::Xor,
                            lhs: Box::new(cv),
                            rhs: Box::new(all_ones),
                            ty: ity,
                        },
                        ity,
                    ))
                }
                other => Err(format!(
                    "unsupported prefix operator {other:?} in GPU kernel"
                )),
            }
        }
        K::PostfixUnaryExpression => {
            let u = n.as_postfix_unary_expression();
            match u.operator {
                K::PlusPlusToken => lower_update_expr(ctx, u.operand, true, false, out),
                K::MinusMinusToken => lower_update_expr(ctx, u.operand, false, false, out),
                other => Err(format!(
                    "unsupported postfix operator {other:?} in GPU kernel"
                )),
            }
        }
        K::ConditionalExpression => {
            let c = n.as_conditional_expression();
            let cond = lower_cond(ctx, c.condition, out)?;
            let (t_e, t_ty) = lower_expr(ctx, c.when_true, hint, out)?;
            let (f_e, f_ty) = lower_expr(ctx, c.when_false, Some(t_ty), out)?;
            let ty = unify_numeric(t_ty, f_ty);
            Ok((
                Expr::Select {
                    cond: Box::new(cond),
                    then_val: Box::new(coerce(t_e, t_ty, ty)),
                    else_val: Box::new(coerce(f_e, f_ty, ty)),
                },
                ty,
            ))
        }
        K::BinaryExpression => {
            let b = n.as_binary_expression();
            let op = b.operator_token.kind();
            if is_assignment_op(op) {
                return lower_assignment(ctx, b.left, op, b.right(), out);
            }
            // Special pattern: `buf.get(i) ?? fallback` / `sdata.get(i) ?? fallback`
            if op == K::QuestionQuestionToken {
                if let Some((e, ty)) =
                    try_lower_checked_get_with_default(ctx, b.left, b.right(), hint, out)?
                {
                    return Ok((e, ty));
                }
                return lower_expr(ctx, b.left, hint, out);
            }
            // Short-circuit logical && and ||
            if op == K::AmpersandAmpersandToken {
                let res_local = ctx.alloc_local(Type::I32);
                let l = lower_cond(ctx, b.left, out)?;
                let mut then_body = Vec::new();
                let r = lower_cond(ctx, b.right(), &mut then_body)?;
                then_body.push(Op::LocalSet {
                    idx: res_local,
                    val: r,
                });
                out.push(Op::If {
                    cond: l,
                    then_body,
                    else_body: vec![Op::LocalSet {
                        idx: res_local,
                        val: const_i32(0),
                    }],
                });
                return Ok((Expr::LocalGet(res_local), Type::I32));
            }
            if op == K::BarBarToken {
                let res_local = ctx.alloc_local(Type::I32);
                let l = lower_cond(ctx, b.left, out)?;
                let mut else_body = Vec::new();
                let r = lower_cond(ctx, b.right(), &mut else_body)?;
                else_body.push(Op::LocalSet {
                    idx: res_local,
                    val: r,
                });
                out.push(Op::If {
                    cond: l,
                    then_body: vec![Op::LocalSet {
                        idx: res_local,
                        val: const_i32(1),
                    }],
                    else_body,
                });
                return Ok((Expr::LocalGet(res_local), Type::I32));
            }
            let (bop, unsigned_shr) = match op {
                K::PlusToken => (BinaryOp::Add, false),
                K::MinusToken => (BinaryOp::Sub, false),
                K::AsteriskToken => (BinaryOp::Mul, false),
                K::SlashToken => (BinaryOp::Div, false),
                K::PercentToken => (BinaryOp::Rem, false),
                K::AmpersandToken => (BinaryOp::And, false),
                K::BarToken => (BinaryOp::Or, false),
                K::CaretToken => (BinaryOp::Xor, false),
                K::LessThanLessThanToken => (BinaryOp::Shl, false),
                K::GreaterThanGreaterThanToken => (BinaryOp::Shr, false),
                K::GreaterThanGreaterThanGreaterThanToken => (BinaryOp::Shr, true),
                K::EqualsEqualsToken | K::EqualsEqualsEqualsToken => (BinaryOp::Eq, false),
                K::ExclamationEqualsToken | K::ExclamationEqualsEqualsToken => {
                    (BinaryOp::Ne, false)
                }
                K::LessThanToken => (BinaryOp::Lt, false),
                K::LessThanEqualsToken => (BinaryOp::Le, false),
                K::GreaterThanToken => (BinaryOp::Gt, false),
                K::GreaterThanEqualsToken => (BinaryOp::Ge, false),
                other => {
                    return Err(format!(
                        "unsupported binary operator {other:?} in GPU kernel"
                    ));
                }
            };
            let (l_e, l_ty) = lower_expr(ctx, b.left, hint, out)?;
            let r_hint = if is_float_type(l_ty) || is_64_type(l_ty) || l_ty == Type::U32 {
                Some(l_ty)
            } else {
                hint
            };
            let (r_e, r_ty) = lower_expr(ctx, b.right(), r_hint, out)?;
            Ok(build_binary(bop, unsigned_shr, l_e, l_ty, r_e, r_ty))
        }
        other => Err(format!("unsupported expression in GPU kernel: {other:?}")),
    }
}

fn try_lower_checked_get_with_default(
    ctx: &mut LowerCtx<'_>,
    left: N,
    default_node: N,
    _hint: Option<Type>,
    out: &mut Vec<Op>,
) -> Result<Option<(Expr, Type)>, String> {
    if left.kind() != K::CallExpression {
        return Ok(None);
    }
    let callee = left.expression().unwrap();
    if callee.kind() != K::PropertyAccessExpression {
        return Ok(None);
    }
    let pa = callee.as_property_access_expression();
    if pa.name.text() != "get" || pa.expression.kind() != K::Identifier {
        return Ok(None);
    }
    let args = left.arguments();
    if args.len() != 1 {
        return Ok(None);
    }
    let recv = pa.expression.text();
    if let Some(VarBinding::Buffer {
        ptr_local,
        len_local,
        elem: GpuElementType::Scalar(s),
        elem_size,
        ..
    }) = ctx.lookup(recv).cloned()
    {
        let work_ty = gpu_work_type(s);
        let (def_e, def_ty) = lower_expr(ctx, default_node, Some(work_ty), out)?;
        let def_coerced = coerce(def_e, def_ty, work_ty);
        let res = lower_buffer_checked_load(
            ctx,
            Expr::LocalGet(ptr_local),
            Expr::LocalGet(len_local),
            s,
            elem_size,
            args[0],
            Some(def_coerced),
            out,
        )?;
        return Ok(Some(res));
    }
    if let Some(sv) = ctx.shared_vars.get(recv).cloned()
        && let GpuElementType::Scalar(s) = sv.elem
    {
        let work_ty = gpu_work_type(s);
        let (def_e, def_ty) = lower_expr(ctx, default_node, Some(work_ty), out)?;
        let def_coerced = coerce(def_e, def_ty, work_ty);
        let res = lower_buffer_checked_load(
            ctx,
            Expr::GpuSharedAddr(sv.var_idx),
            const_u32(sv.count),
            s,
            sv.elem_size,
            args[0],
            Some(def_coerced),
            out,
        )?;
        return Ok(Some(res));
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn lower_buffer_checked_load(
    ctx: &mut LowerCtx<'_>,
    base_ptr: Expr,
    len_expr: Expr,
    s: GpuScalarType,
    stride: u32,
    idx_node: N,
    default_val: Option<Expr>,
    out: &mut Vec<Op>,
) -> Result<(Expr, Type), String> {
    let work_ty = gpu_work_type(s);
    let (idx_e, idx_ty) = lower_expr(ctx, idx_node, Some(Type::U32), out)?;
    let idx_local = ctx.alloc_local(Type::U32);
    out.push(Op::LocalSet {
        idx: idx_local,
        val: coerce(idx_e, idx_ty, Type::U32),
    });
    let res_local = ctx.alloc_local(work_ty);
    let addr = ptr_add_indexed(base_ptr, Expr::LocalGet(idx_local), Type::U32, stride);
    let (loaded, _) = emit_scalar_load(addr, s);
    let cond = Expr::Binary {
        op: BinaryOp::Lt,
        lhs: Box::new(Expr::LocalGet(idx_local)),
        rhs: Box::new(len_expr),
        ty: Type::U32,
    };
    out.push(Op::If {
        cond,
        then_body: vec![Op::LocalSet {
            idx: res_local,
            val: loaded,
        }],
        else_body: vec![Op::LocalSet {
            idx: res_local,
            val: default_val.unwrap_or_else(|| const_zero(work_ty)),
        }],
    });
    Ok((Expr::LocalGet(res_local), work_ty))
}

fn try_match_gpu_dim3_builtin(source: &str, call_node: N, axis: &str) -> Option<GpuBuiltin> {
    let callee = node_text(source, call_node.expression()?);
    match (callee, axis) {
        ("gpu.globalId", "x") => Some(GpuBuiltin::GlobalInvocationIdX),
        ("gpu.globalId", "y") => Some(GpuBuiltin::GlobalInvocationIdY),
        ("gpu.globalId", "z") => Some(GpuBuiltin::GlobalInvocationIdZ),
        ("gpu.localId", "x") => Some(GpuBuiltin::LocalInvocationIdX),
        ("gpu.localId", "y") => Some(GpuBuiltin::LocalInvocationIdY),
        ("gpu.localId", "z") => Some(GpuBuiltin::LocalInvocationIdZ),
        ("gpu.workgroupId", "x") => Some(GpuBuiltin::WorkgroupIdX),
        ("gpu.workgroupId", "y") => Some(GpuBuiltin::WorkgroupIdY),
        ("gpu.workgroupId", "z") => Some(GpuBuiltin::WorkgroupIdZ),
        ("gpu.workgroupSize", "x") => Some(GpuBuiltin::WorkgroupSizeX),
        ("gpu.workgroupSize", "y") => Some(GpuBuiltin::WorkgroupSizeY),
        ("gpu.workgroupSize", "z") => Some(GpuBuiltin::WorkgroupSizeZ),
        ("gpu.numWorkgroups", "x") => Some(GpuBuiltin::NumWorkgroupsX),
        ("gpu.numWorkgroups", "y") => Some(GpuBuiltin::NumWorkgroupsY),
        ("gpu.numWorkgroups", "z") => Some(GpuBuiltin::NumWorkgroupsZ),
        _ => None,
    }
}

fn lower_call_expr(
    ctx: &mut LowerCtx<'_>,
    n: N,
    hint: Option<Type>,
    out: &mut Vec<Op>,
) -> Result<(Expr, Type), String> {
    let callee = n.expression().unwrap();
    let args = n.arguments();

    if callee.kind() == K::PropertyAccessExpression {
        let pa = callee.as_property_access_expression();
        let obj_text = node_text(ctx.source, pa.expression);
        let method = pa.name.text();

        // Direct 1D builtin shortcuts: gpu.globalIdX(), gpu.localIdX(), etc.
        if obj_text == "gpu" {
            let b = match method {
                "globalIdX" => Some(GpuBuiltin::GlobalInvocationIdX),
                "globalIdY" => Some(GpuBuiltin::GlobalInvocationIdY),
                "globalIdZ" => Some(GpuBuiltin::GlobalInvocationIdZ),
                "localIdX" => Some(GpuBuiltin::LocalInvocationIdX),
                "localIdY" => Some(GpuBuiltin::LocalInvocationIdY),
                "localIdZ" => Some(GpuBuiltin::LocalInvocationIdZ),
                "workgroupIdX" => Some(GpuBuiltin::WorkgroupIdX),
                "workgroupIdY" => Some(GpuBuiltin::WorkgroupIdY),
                "workgroupIdZ" => Some(GpuBuiltin::WorkgroupIdZ),
                "workgroupSizeX" => Some(GpuBuiltin::WorkgroupSizeX),
                "workgroupSizeY" => Some(GpuBuiltin::WorkgroupSizeY),
                "workgroupSizeZ" => Some(GpuBuiltin::WorkgroupSizeZ),
                "numWorkgroupsX" => Some(GpuBuiltin::NumWorkgroupsX),
                "numWorkgroupsY" => Some(GpuBuiltin::NumWorkgroupsY),
                "numWorkgroupsZ" => Some(GpuBuiltin::NumWorkgroupsZ),
                _ => None,
            };
            if let Some(builtin) = b {
                return Ok((Expr::GpuBuiltin(builtin), Type::U32));
            }
        }

        // gpu.subgroup.id() / laneId() / size()
        if obj_text == "gpu.subgroup" || obj_text == "subgroup" {
            let b = match method {
                "id" => Some(GpuBuiltin::SubgroupId),
                "laneId" => Some(GpuBuiltin::SubgroupLocalInvocationId),
                "size" => Some(GpuBuiltin::SubgroupSize),
                _ => None,
            };
            if let Some(builtin) = b {
                return Ok((Expr::GpuBuiltin(builtin), Type::U32));
            }
        }

        // atomic.*
        if obj_text == "atomic" || obj_text == "gpu.atomic" {
            return lower_atomic_call(ctx, method, args, out);
        }

        // Math.*
        if obj_text == "Math" {
            return lower_math_call(ctx, method, args, hint, out);
        }

        // buf.get(i) / sdata.load(i) / sdata.get(i)
        if pa.expression.kind() == K::Identifier {
            let recv = pa.expression.text();
            if matches!(method, "get" | "at")
                && args.len() == 1
                && let Some(VarBinding::Buffer {
                    ptr_local,
                    len_local,
                    elem: GpuElementType::Scalar(s),
                    elem_size,
                    ..
                }) = ctx.lookup(recv).cloned()
            {
                return lower_buffer_checked_load(
                    ctx,
                    Expr::LocalGet(ptr_local),
                    Expr::LocalGet(len_local),
                    s,
                    elem_size,
                    args[0],
                    None,
                    out,
                );
            }
            if matches!(method, "load" | "get")
                && args.len() == 1
                && let Some(sv) = ctx.shared_vars.get(recv).cloned()
                && let GpuElementType::Scalar(s) = sv.elem
            {
                return lower_buffer_checked_load(
                    ctx,
                    Expr::GpuSharedAddr(sv.var_idx),
                    const_u32(sv.count),
                    s,
                    sv.elem_size,
                    args[0],
                    None,
                    out,
                );
            }
        }
    }

    // Scalar cast helpers: i32(x), u32(x), f32(x), f64(x), i64(x), u64(x)
    if callee.kind() == K::Identifier {
        let fname = callee.text();
        if args.len() == 1
            && let Some(s) = GpuScalarType::parse_tag(fname)
        {
            let dst = gpu_work_type(s);
            let (e, ty) = lower_expr(ctx, args[0], Some(dst), out)?;
            return Ok((coerce(e, ty, dst), dst));
        }
        // Direct helper function call (including recursion!)
        if let Some(h) = ctx.helpers.get(fname).cloned() {
            let lowered_args = lower_helper_args(ctx, &h.params, args, out)?;
            let ret_ty = h
                .ret
                .ok_or_else(|| format!("void helper '{fname}' used as value"))?;
            return Ok((
                Expr::Call {
                    func_idx: h.func_idx,
                    args: lowered_args,
                },
                ret_ty,
            ));
        }
        // Indirect function pointer call
        if let Some(VarBinding::FnPtr {
            local,
            _type_idx: _,
            param_tys,
            ret,
        }) = ctx.lookup(fname).cloned()
        {
            let ret_ty = ret.ok_or_else(|| format!("void fnptr '{fname}' used as value"))?;
            if args.len() != param_tys.len() {
                return Err(format!(
                    "indirect GPU call '{fname}' expects {} args, got {}",
                    param_tys.len(),
                    args.len()
                ));
            }
            let sig_idx = ctx.intern_call_c_sig(&param_tys, Some(ret_ty));
            let mut lowered_args = Vec::with_capacity(param_tys.len());
            for (a, &pt) in args.iter().zip(param_tys.iter()) {
                let (e, t) = lower_expr(ctx, *a, Some(pt), out)?;
                lowered_args.push(coerce(e, t, pt));
            }
            return Ok((
                Expr::CallCIndirect {
                    sig_idx,
                    callee: Box::new(Expr::LocalGet(local)),
                    args: lowered_args,
                },
                ret_ty,
            ));
        }
    }

    Err(format!(
        "unsupported call '{}' in GPU kernel",
        node_text(ctx.source, callee)
    ))
}

fn lower_math_call(
    ctx: &mut LowerCtx<'_>,
    method: &str,
    args: &[N],
    hint: Option<Type>,
    out: &mut Vec<Op>,
) -> Result<(Expr, Type), String> {
    let fhint = match hint {
        Some(Type::F64) => Some(Type::F64),
        _ => Some(Type::F32),
    };
    match method {
        "sqrt" | "abs" | "ceil" | "floor" | "trunc" | "round" => {
            if args.len() != 1 {
                return Err(format!("Math.{method} expects 1 argument"));
            }
            let (v, ty) = lower_expr(ctx, args[0], fhint, out)?;
            let uop = match method {
                "sqrt" => UnaryOp::Sqrt,
                "abs" => UnaryOp::Abs,
                "ceil" => UnaryOp::Ceil,
                "floor" => UnaryOp::Floor,
                "trunc" => UnaryOp::Trunc,
                _ => UnaryOp::Nearest,
            };
            let fty = if is_float_type(ty) {
                ty
            } else if method == "abs" && is_signed_int(ty) {
                // integer abs via select(v < 0, -v, v)
                let tmp = ctx.alloc_local(ty);
                out.push(Op::LocalSet { idx: tmp, val: v });
                let cond = Expr::Binary {
                    op: BinaryOp::Lt,
                    lhs: Box::new(Expr::LocalGet(tmp)),
                    rhs: Box::new(const_zero(ty)),
                    ty,
                };
                let neg = Expr::Binary {
                    op: BinaryOp::Sub,
                    lhs: Box::new(const_zero(ty)),
                    rhs: Box::new(Expr::LocalGet(tmp)),
                    ty,
                };
                return Ok((
                    Expr::Select {
                        cond: Box::new(cond),
                        then_val: Box::new(neg),
                        else_val: Box::new(Expr::LocalGet(tmp)),
                    },
                    ty,
                ));
            } else {
                Type::F32
            };
            Ok((
                Expr::Unary {
                    op: uop,
                    val: Box::new(coerce(v, ty, fty)),
                    ty: fty,
                },
                fty,
            ))
        }
        "fround" => {
            if args.len() != 1 {
                return Err("Math.fround expects 1 argument".to_owned());
            }
            let (v, ty) = lower_expr(ctx, args[0], Some(Type::F32), out)?;
            Ok((coerce(v, ty, Type::F32), Type::F32))
        }
        "imul" => {
            if args.len() != 2 {
                return Err("Math.imul expects 2 arguments".to_owned());
            }
            let (a, at) = lower_expr(ctx, args[0], Some(Type::I32), out)?;
            let (b, bt) = lower_expr(ctx, args[1], Some(Type::I32), out)?;
            Ok((
                Expr::Binary {
                    op: BinaryOp::Mul,
                    lhs: Box::new(coerce(a, at, Type::I32)),
                    rhs: Box::new(coerce(b, bt, Type::I32)),
                    ty: Type::I32,
                },
                Type::I32,
            ))
        }
        "min" | "max" => {
            if args.len() != 2 {
                return Err(format!("Math.{method} expects 2 arguments"));
            }
            let (a, at) = lower_expr(ctx, args[0], hint, out)?;
            let (b, bt) = lower_expr(ctx, args[1], Some(at), out)?;
            let ty = unify_numeric(at, bt);
            let bop = if method == "min" {
                BinaryOp::Min
            } else {
                BinaryOp::Max
            };
            Ok((
                Expr::Binary {
                    op: bop,
                    lhs: Box::new(coerce(a, at, ty)),
                    rhs: Box::new(coerce(b, bt, ty)),
                    ty,
                },
                ty,
            ))
        }
        other => Err(format!("unsupported Math.{other} in GPU kernel")),
    }
}
