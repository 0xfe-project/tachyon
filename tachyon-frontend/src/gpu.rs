//! `//@tachyon kernel` and `//@tachyon shared` frontend directive parser and
//! static GPU subset validator.
//!
//! Aligns with NJVM's GPU compute pipeline (`TargetKind::Gpu64`, `njvm-gpu-lower`,
//! `njvm::spirv`, `njvm::metal`) and the zero-`unsafe` `Buffer<T>` / `BufferMut<T>`
//! / `Shared<T>` programming model.

use std::collections::{HashMap, HashSet};

use tsrs_ast::{Kind as K, ModifierFlags as M, Node, SourceFile};
use tsrs_core::P;

use crate::struct_layout::{StructFieldType, StructLayout, strip_tachyon_directive};

/// Scalar value type supported in GPU kernel parameters, locals, and buffers.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum GpuScalarType {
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
}

impl GpuScalarType {
    #[must_use]
    pub fn parse_tag(s: &str) -> Option<Self> {
        match s.trim() {
            "i8" => Some(Self::I8),
            "u8" => Some(Self::U8),
            "i16" => Some(Self::I16),
            "u16" => Some(Self::U16),
            "i32" => Some(Self::I32),
            "u32" => Some(Self::U32),
            "i64" | "bigint" => Some(Self::I64),
            "u64" => Some(Self::U64),
            "f32" => Some(Self::F32),
            "f64" | "number" => Some(Self::F64),
            "bool" | "boolean" => Some(Self::Bool),
            _ => None,
        }
    }

    #[must_use]
    pub const fn tag_name(self) -> &'static str {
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
        }
    }

    #[must_use]
    pub const fn byte_size(self) -> u32 {
        match self {
            Self::I8 | Self::U8 | Self::Bool => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    #[must_use]
    pub const fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }
}

/// Element type stored inside a `Buffer<T>`, `BufferMut<T>`, or `Shared<T>`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GpuElementType {
    Scalar(GpuScalarType),
    Struct(String),
}

impl GpuElementType {
    #[must_use]
    pub fn byte_size(&self, structs: &[StructLayout]) -> Option<u32> {
        match self {
            Self::Scalar(s) => Some(s.byte_size()),
            Self::Struct(name) => structs.iter().find(|s| s.name == *name).map(|s| s.size),
        }
    }

    #[must_use]
    pub fn align(&self, structs: &[StructLayout]) -> Option<u32> {
        match self {
            Self::Scalar(s) => Some(s.byte_size()),
            Self::Struct(name) => structs.iter().find(|s| s.name == *name).map(|s| s.align),
        }
    }

    #[must_use]
    pub fn tag_name(&self) -> String {
        match self {
            Self::Scalar(s) => s.tag_name().to_owned(),
            Self::Struct(name) => name.clone(),
        }
    }
}

/// Parameter type allowed in a `//@tachyon kernel` entry-point signature.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GpuParamType {
    Scalar(GpuScalarType),
    /// Device buffer parameter, lowered to `(ptr: u64, len: u32)` in the GPU ABI.
    Buffer {
        elem: GpuElementType,
        mutable: bool,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GpuParamSpec {
    pub name: String,
    pub ty: GpuParamType,
}

/// Workgroup-shared memory declaration annotated with `//@tachyon shared`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GpuSharedSpec {
    pub name: String,
    pub elem: GpuElementType,
    pub count: u32,
    pub align: u32,
    pub offset: usize,
}

/// Compute kernel entry point annotated with `//@tachyon kernel ...`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GpuKernelSpec {
    pub name: String,
    pub workgroup_size: [u32; 3],
    pub params: Vec<GpuParamSpec>,
    pub is_exported: bool,
    pub offset: usize,
    pub source_start: usize,
    pub source_end: usize,
}

/// Diagnostic error produced when a `//@tachyon kernel` or `//@tachyon shared` is invalid.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GpuDiagnosticError {
    pub message: String,
    pub offset: usize,
}

/// Parses `//@tachyon kernel [workgroup(x[, y[, z]]) | workgroup=[x, y, z]]`.
pub fn parse_kernel_directive(trivia: &str) -> Result<Option<[u32; 3]>, String> {
    let mut found = None;
    for line in trivia.lines() {
        let Some(rest) = strip_tachyon_directive(line, "kernel") else {
            continue;
        };
        let dims = if rest.is_empty() {
            [1, 1, 1]
        } else {
            parse_workgroup_spec(rest)?
        };
        found = Some(dims);
    }
    Ok(found)
}

/// Parses `//@tachyon shared [align(N)]`.
pub fn parse_shared_directive(trivia: &str) -> Result<Option<u32>, String> {
    let mut found = None;
    for line in trivia.lines() {
        let Some(rest) = strip_tachyon_directive(line, "shared") else {
            continue;
        };
        let align = if rest.is_empty() {
            0
        } else if let Some(inner) = rest
            .strip_prefix("align(")
            .and_then(|r| r.strip_suffix(')'))
        {
            let n: u32 = inner
                .trim()
                .parse()
                .map_err(|_| format!("invalid align in //@tachyon shared: '{rest}'"))?;
            if n == 0 || !n.is_power_of_two() {
                return Err(format!(
                    "//@tachyon shared align must be a positive power of two, got {n}"
                ));
            }
            n
        } else {
            return Err(format!("invalid //@tachyon shared option: '{rest}'"));
        };
        found = Some(align);
    }
    Ok(found)
}

fn parse_workgroup_spec(rest: &str) -> Result<[u32; 3], String> {
    let inner = if let Some(s) = rest
        .strip_prefix("workgroup(")
        .and_then(|r| r.strip_suffix(')'))
    {
        s
    } else if let Some(s) = rest
        .strip_prefix("workgroup_size(")
        .and_then(|r| r.strip_suffix(')'))
    {
        s
    } else if let Some(rhs) = rest
        .strip_prefix("workgroup")
        .or_else(|| rest.strip_prefix("workgroup_size"))
        .map(str::trim)
        .and_then(|r| r.strip_prefix('='))
        .map(str::trim)
    {
        rhs.strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(rhs)
    } else {
        return Err(format!(
            "invalid //@tachyon kernel option '{rest}': expected workgroup(x, y, z)"
        ));
    };

    let mut nums = Vec::new();
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let n: u32 = p
            .parse()
            .map_err(|_| format!("invalid workgroup dimension '{p}' in //@tachyon kernel"))?;
        if n == 0 {
            return Err("workgroup dimensions in //@tachyon kernel must be > 0".to_owned());
        }
        nums.push(n);
    }
    match nums.as_slice() {
        [x] => Ok([*x, 1, 1]),
        [x, y] => Ok([*x, *y, 1]),
        [x, y, z] => Ok([*x, *y, *z]),
        _ => Err(format!(
            "workgroup in //@tachyon kernel expects 1 to 3 dimensions, got {}",
            nums.len()
        )),
    }
}

fn validate_gpu_struct(
    name: &str,
    structs_by_name: &HashMap<&str, &StructLayout>,
    visiting: &mut HashSet<String>,
) -> Result<(), String> {
    let Some(&layout) = structs_by_name.get(name) else {
        return Err(format!(
            "unknown //@tachyon struct '{name}' used in GPU kernel"
        ));
    };
    if layout.repr.packed {
        return Err(format!(
            "//@tachyon struct '{name}' uses repr(packed), which is not supported on GPU"
        ));
    }
    if !visiting.insert(name.to_owned()) {
        return Ok(());
    }
    for f in &layout.fields {
        validate_gpu_field_type(name, &f.name, &f.ty, structs_by_name, visiting)?;
    }
    visiting.remove(name);
    Ok(())
}

fn validate_gpu_field_type(
    struct_name: &str,
    field_name: &str,
    ty: &StructFieldType,
    structs_by_name: &HashMap<&str, &StructLayout>,
    visiting: &mut HashSet<String>,
) -> Result<(), String> {
    match ty {
        StructFieldType::I8
        | StructFieldType::U8
        | StructFieldType::I16
        | StructFieldType::U16
        | StructFieldType::I32
        | StructFieldType::U32
        | StructFieldType::I64
        | StructFieldType::U64
        | StructFieldType::F32
        | StructFieldType::F64
        | StructFieldType::Bool => Ok(()),
        StructFieldType::Ptr | StructFieldType::TypedPtr(_) => Ok(()),
        StructFieldType::FnPtr | StructFieldType::TypedFnPtr(_) => Err(format!(
            "//@tachyon struct '{struct_name}.{field_name}' contains a function pointer, which is not allowed in GPU buffers"
        )),
        StructFieldType::Struct(sub) => validate_gpu_struct(sub, structs_by_name, visiting),
        StructFieldType::FixedArray(elem, _) => {
            validate_gpu_field_type(struct_name, field_name, elem, structs_by_name, visiting)
        }
    }
}

fn parse_gpu_element_type(
    text: &str,
    structs_by_name: &HashMap<&str, &StructLayout>,
) -> Result<GpuElementType, String> {
    let t = text.trim();
    if let Some(s) = GpuScalarType::parse_tag(t) {
        return Ok(GpuElementType::Scalar(s));
    }
    if structs_by_name.contains_key(t) {
        let mut visiting = HashSet::new();
        validate_gpu_struct(t, structs_by_name, &mut visiting)?;
        return Ok(GpuElementType::Struct(t.to_owned()));
    }
    Err(format!(
        "unsupported GPU element type '{t}': expected scalar (i8..u64, f32, f64, bool) or //@tachyon struct"
    ))
}

fn parse_gpu_param_type(
    text: &str,
    structs_by_name: &HashMap<&str, &StructLayout>,
) -> Result<GpuParamType, String> {
    let t = text.trim();
    if let Some(s) = GpuScalarType::parse_tag(t) {
        return Ok(GpuParamType::Scalar(s));
    }
    if let Some(inner) = t
        .strip_prefix("Buffer<")
        .or_else(|| t.strip_prefix("gpu.Buffer<"))
        .and_then(|r| r.strip_suffix('>'))
    {
        let elem = parse_gpu_element_type(inner, structs_by_name)?;
        return Ok(GpuParamType::Buffer {
            elem,
            mutable: false,
        });
    }
    if let Some(inner) = t
        .strip_prefix("BufferMut<")
        .or_else(|| t.strip_prefix("gpu.BufferMut<"))
        .and_then(|r| r.strip_suffix('>'))
    {
        let elem = parse_gpu_element_type(inner, structs_by_name)?;
        return Ok(GpuParamType::Buffer {
            elem,
            mutable: true,
        });
    }
    let typed_array_elem = match t {
        "Int8Array" => Some(GpuScalarType::I8),
        "Uint8Array" | "Uint8ClampedArray" => Some(GpuScalarType::U8),
        "Int16Array" => Some(GpuScalarType::I16),
        "Uint16Array" => Some(GpuScalarType::U16),
        "Int32Array" => Some(GpuScalarType::I32),
        "Uint32Array" => Some(GpuScalarType::U32),
        "Float32Array" => Some(GpuScalarType::F32),
        "Float64Array" => Some(GpuScalarType::F64),
        "BigInt64Array" => Some(GpuScalarType::I64),
        "BigUint64Array" => Some(GpuScalarType::U64),
        _ => None,
    };
    if let Some(s) = typed_array_elem {
        return Ok(GpuParamType::Buffer {
            elem: GpuElementType::Scalar(s),
            mutable: true,
        });
    }
    Err(format!(
        "unsupported GPU kernel parameter type '{t}': expected scalar (i32/u32/f32/f64/i64/u64/bool/number), Buffer<T>, BufferMut<T>, or TypedArray"
    ))
}

fn node_text(source: &str, n: P<Node>) -> &str {
    let raw = n.pos().source_offset().unwrap_or(0);
    let start = tsrs_scanner::skip_trivia(source, raw) as usize;
    let end = n.end().source_offset().unwrap_or(0) as usize;
    source.get(start..end).unwrap_or("").trim()
}

fn node_start(source: &str, n: P<Node>) -> usize {
    let raw = n.pos().source_offset().unwrap_or(0);
    tsrs_scanner::skip_trivia(source, raw) as usize
}

/// Validates that a GPU kernel body stays within the static GPU subset.
fn validate_gpu_body(
    source: &str,
    kernel_name: &str,
    body: P<Node>,
) -> Result<(), GpuDiagnosticError> {
    let mut err: Option<GpuDiagnosticError> = None;
    walk_gpu_node(source, kernel_name, body, &mut err);
    if let Some(e) = err {
        return Err(e);
    }
    Ok(())
}

fn walk_gpu_node(
    source: &str,
    kernel_name: &str,
    n: P<Node>,
    err: &mut Option<GpuDiagnosticError>,
) {
    if err.is_some() {
        return;
    }
    let reject = |msg: &str| -> GpuDiagnosticError {
        GpuDiagnosticError {
            message: format!("in //@tachyon kernel '{kernel_name}': {msg}"),
            offset: node_start(source, n),
        }
    };
    match n.kind() {
        K::TryStatement | K::CatchClause | K::ThrowStatement => {
            *err = Some(reject(
                "try/catch/finally/throw is not allowed in GPU kernels",
            ));
            return;
        }
        K::AwaitExpression | K::YieldExpression => {
            *err = Some(reject("await/yield is not allowed in GPU kernels"));
            return;
        }
        K::WithStatement => {
            *err = Some(reject("with statement is not allowed in GPU kernels"));
            return;
        }
        K::ClassDeclaration | K::ClassExpression | K::NewExpression => {
            *err = Some(reject(
                "class/new heap allocation is not allowed in GPU kernels",
            ));
            return;
        }
        K::ObjectLiteralExpression => {
            *err = Some(reject("object literals are not allowed in GPU kernels"));
            return;
        }
        K::ArrayLiteralExpression => {
            *err = Some(reject("array literals are not allowed in GPU kernels"));
            return;
        }
        K::StringLiteral | K::NoSubstitutionTemplateLiteral | K::TemplateExpression => {
            *err = Some(reject("strings/templates are not allowed in GPU kernels"));
            return;
        }
        K::RegularExpressionLiteral => {
            *err = Some(reject("regular expressions are not allowed in GPU kernels"));
            return;
        }
        K::ArrowFunction | K::FunctionExpression | K::FunctionDeclaration => {
            *err = Some(reject(
                "nested functions/closures are not allowed inside GPU kernels",
            ));
            return;
        }
        K::ForInStatement | K::ForOfStatement => {
            *err = Some(reject("for-in/for-of loops are not allowed in GPU kernels"));
            return;
        }
        K::DeleteExpression | K::TypeOfExpression | K::VoidExpression => {
            *err = Some(reject(
                "delete/typeof/void operators are not allowed in GPU kernels",
            ));
            return;
        }
        K::ThisKeyword | K::SuperKeyword => {
            *err = Some(reject("this/super is not allowed in GPU kernels"));
            return;
        }
        K::BinaryExpression => {
            let op = n.as_binary_expression().operator_token.kind();
            if matches!(op, K::InKeyword | K::InstanceOfKeyword) {
                *err = Some(reject(
                    "in/instanceof operators are not allowed in GPU kernels",
                ));
                return;
            }
        }
        K::CallExpression => {
            if let Some(callee) = n.expression()
                && callee.kind() == K::Identifier
                && callee.text() == "eval"
            {
                *err = Some(reject("eval() is not allowed in GPU kernels"));
                return;
            }
        }
        _ => {}
    }

    let skip_type = match n.kind() {
        K::VariableDeclaration | K::Parameter => n.type_node(),
        _ => None,
    };
    n.for_each_child(&mut |child| {
        if err.is_some() {
            return true;
        }
        if skip_type == Some(child) {
            return false;
        }
        if matches!(
            child.kind(),
            K::TypeReference
                | K::TypeQuery
                | K::TypeLiteral
                | K::ArrayType
                | K::TupleType
                | K::UnionType
                | K::IntersectionType
                | K::FunctionType
        ) {
            return false;
        }
        walk_gpu_node(source, kernel_name, child, err);
        err.is_some()
    });
}

/// Scans top-level statements in `file` for `//@tachyon shared` and `//@tachyon kernel`
/// annotations, validating signatures, struct layouts, and GPU subset rules.
pub fn collect_gpu_metadata_checked(
    source: &str,
    file: P<SourceFile>,
    structs: &[StructLayout],
) -> Result<(Vec<GpuKernelSpec>, Vec<GpuSharedSpec>), GpuDiagnosticError> {
    if !source.contains("@tachyon") {
        return Ok((Vec::new(), Vec::new()));
    }
    let structs_by_name: HashMap<&str, &StructLayout> =
        structs.iter().map(|s| (s.name.as_str(), s)).collect();

    let mut shared_vars = Vec::new();
    let mut kernels = Vec::new();
    let mut kernel_names = HashSet::new();

    for &stmt in file.statements().nodes() {
        let raw_pos = stmt.pos().source_offset().unwrap_or(0) as usize;
        let start = tsrs_scanner::skip_trivia(source, raw_pos as u32) as usize;
        let trivia = source.get(raw_pos..start).unwrap_or("");

        if let Some(explicit_align) =
            parse_shared_directive(trivia).map_err(|message| GpuDiagnosticError {
                message,
                offset: start,
            })?
        {
            if stmt.kind() != K::VariableStatement {
                return Err(GpuDiagnosticError {
                    message: "//@tachyon shared must be attached to a top-level const declaration"
                        .to_owned(),
                    offset: start,
                });
            }
            let decls = stmt
                .as_variable_statement()
                .declaration_list
                .as_variable_declaration_list()
                .declarations
                .nodes();
            if decls.len() != 1 {
                return Err(GpuDiagnosticError {
                    message: "//@tachyon shared requires a single variable declaration".to_owned(),
                    offset: start,
                });
            }
            let decl = decls[0];
            let Some(name_node) = decl.name() else {
                return Err(GpuDiagnosticError {
                    message: "missing name in //@tachyon shared declaration".to_owned(),
                    offset: start,
                });
            };
            let var_name = name_node.text().to_owned();
            let Some(init) = decl.initializer() else {
                return Err(GpuDiagnosticError {
                    message: format!(
                        "//@tachyon shared '{var_name}' must be initialized with gpu.shared<T>(N)"
                    ),
                    offset: start,
                });
            };
            if init.kind() != K::CallExpression {
                return Err(GpuDiagnosticError {
                    message: format!(
                        "//@tachyon shared '{var_name}' initializer must be gpu.shared<T>(N)"
                    ),
                    offset: start,
                });
            }
            let callee_text = init
                .expression()
                .map(|e| node_text(source, e))
                .unwrap_or("");
            if callee_text != "gpu.shared" && callee_text != "shared" {
                return Err(GpuDiagnosticError {
                    message: format!(
                        "//@tachyon shared '{var_name}' initializer must call gpu.shared<T>(N), got '{callee_text}'"
                    ),
                    offset: start,
                });
            }
            let type_args = init.type_arguments();
            let Some(&ta) = type_args.first() else {
                return Err(GpuDiagnosticError {
                    message: format!(
                        "//@tachyon shared '{var_name}' requires an explicit element type argument gpu.shared<T>(N)"
                    ),
                    offset: start,
                });
            };
            let elem = parse_gpu_element_type(node_text(source, ta), &structs_by_name).map_err(
                |message| GpuDiagnosticError {
                    message: format!("in //@tachyon shared '{var_name}': {message}"),
                    offset: start,
                },
            )?;
            let args = init.arguments();
            if args.len() != 1 {
                return Err(GpuDiagnosticError {
                    message: format!(
                        "//@tachyon shared '{var_name}' expects exactly 1 length argument gpu.shared<T>(N)"
                    ),
                    offset: start,
                });
            }
            let count_str = node_text(source, args[0]).replace('_', "");
            let count: u32 = count_str.parse().map_err(|_| GpuDiagnosticError {
                message: format!(
                    "//@tachyon shared '{var_name}' length must be a positive integer constant, got '{count_str}'"
                ),
                offset: start,
            })?;
            if count == 0 {
                return Err(GpuDiagnosticError {
                    message: format!("//@tachyon shared '{var_name}' length must be > 0"),
                    offset: start,
                });
            }
            shared_vars.push(GpuSharedSpec {
                name: var_name,
                elem,
                count,
                align: explicit_align,
                offset: start,
            });
            continue;
        }

        let Some(workgroup_size) =
            parse_kernel_directive(trivia).map_err(|message| GpuDiagnosticError {
                message,
                offset: start,
            })?
        else {
            continue;
        };

        if stmt.kind() != K::FunctionDeclaration {
            return Err(GpuDiagnosticError {
                message: "//@tachyon kernel must be attached to a top-level function declaration"
                    .to_owned(),
                offset: start,
            });
        }
        let Some(name_node) = stmt.name() else {
            return Err(GpuDiagnosticError {
                message: "//@tachyon kernel function must have a name".to_owned(),
                offset: start,
            });
        };
        let kname = name_node.text().to_owned();
        if !kernel_names.insert(kname.clone()) {
            return Err(GpuDiagnosticError {
                message: format!("duplicate //@tachyon kernel '{kname}'"),
                offset: start,
            });
        }
        if stmt.modifier_flags().contains(M::Async) {
            return Err(GpuDiagnosticError {
                message: format!("//@tachyon kernel '{kname}' cannot be async"),
                offset: start,
            });
        }
        if stmt.as_function_declaration().asterisk_token().is_some() {
            return Err(GpuDiagnosticError {
                message: format!("//@tachyon kernel '{kname}' cannot be a generator function"),
                offset: start,
            });
        }
        let Some(body) = stmt.body() else {
            return Err(GpuDiagnosticError {
                message: format!("//@tachyon kernel '{kname}' must have a function body"),
                offset: start,
            });
        };
        if let Some(ret_ty) = stmt.type_node() {
            let ret_str = node_text(source, ret_ty);
            if ret_str != "void" {
                return Err(GpuDiagnosticError {
                    message: format!(
                        "//@tachyon kernel '{kname}' must return void (got '{ret_str}')"
                    ),
                    offset: node_start(source, ret_ty),
                });
            }
        }

        let mut params = Vec::new();
        for &p in stmt.parameters() {
            let p_start = node_start(source, p);
            let p_decl = p.as_parameter_declaration();
            if p_decl.dot_dot_dot_token().is_some() {
                return Err(GpuDiagnosticError {
                    message: format!(
                        "//@tachyon kernel '{kname}' does not support rest parameters"
                    ),
                    offset: p_start,
                });
            }
            if p_decl.question_token().is_some() || p.initializer().is_some() {
                return Err(GpuDiagnosticError {
                    message: format!(
                        "//@tachyon kernel '{kname}' does not support optional or default parameters"
                    ),
                    offset: p_start,
                });
            }
            let Some(pname_node) = p.name() else {
                return Err(GpuDiagnosticError {
                    message: format!("unnamed parameter in //@tachyon kernel '{kname}'"),
                    offset: p_start,
                });
            };
            if pname_node.kind() != K::Identifier {
                return Err(GpuDiagnosticError {
                    message: format!(
                        "//@tachyon kernel '{kname}' does not support destructuring parameters"
                    ),
                    offset: p_start,
                });
            }
            let pname = pname_node.text().to_owned();
            let Some(pty_node) = p.type_node() else {
                return Err(GpuDiagnosticError {
                    message: format!(
                        "parameter '{pname}' in //@tachyon kernel '{kname}' requires an explicit GPU type annotation"
                    ),
                    offset: p_start,
                });
            };
            let pty_str = node_text(source, pty_node);
            let pty = parse_gpu_param_type(pty_str, &structs_by_name).map_err(|message| {
                GpuDiagnosticError {
                    message: format!(
                        "in //@tachyon kernel '{kname}' parameter '{pname}': {message}"
                    ),
                    offset: node_start(source, pty_node),
                }
            })?;
            params.push(GpuParamSpec {
                name: pname,
                ty: pty,
            });
        }

        validate_gpu_body(source, &kname, body)?;

        kernels.push(GpuKernelSpec {
            name: kname,
            workgroup_size,
            params,
            is_exported: stmt.modifier_flags().contains(M::Export),
            offset: start,
            source_start: start,
            source_end: stmt.end().source_offset().unwrap_or(0) as usize,
        });
    }

    Ok((kernels, shared_vars))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ParseGoal, SourceKind, lower};

    #[test]
    fn parses_gpu_kernel_shared_and_struct_buffers() {
        let src = r#"
import { gpu, sync, Buffer, BufferMut, f32, i32, u32 } from "tachyon:gpu";

//@tachyon struct repr(C)
interface Particle {
    //@tachyon field f32
    x: number;
    //@tachyon field f32
    vx: number;
}

//@tachyon shared
const sdata = gpu.shared<i32>(64);

//@tachyon kernel workgroup(64, 1, 1)
export function step(particles: BufferMut<Particle>, dt: f32): void {
    const i: u32 = gpu.globalId().x;
    if (i >= particles.length) return;
    const p = particles.at(i);
    p.x = p.x + p.vx * dt;
}

//@tachyon kernel workgroup(64)
function reduceSum(inp: Buffer<i32>, out: BufferMut<i32>): void {
    const gid: u32 = gpu.globalId().x;
    const lid: u32 = gpu.localId().x;
    sdata.store(lid, inp.get(gid) ?? 0);
    sync.workgroup();
    if (lid === 0) {
        out.set(gpu.workgroupId().x, sdata.load(0));
    }
}
"#;
        let out = lower("gpu_ok.ts", src, SourceKind::TypeScript, ParseGoal::Module)
            .expect("valid gpu module");
        assert_eq!(out.metadata.gpu_shared_vars.len(), 1);
        assert_eq!(out.metadata.gpu_shared_vars[0].name, "sdata");
        assert_eq!(out.metadata.gpu_shared_vars[0].count, 64);
        assert_eq!(
            out.metadata.gpu_shared_vars[0].elem,
            GpuElementType::Scalar(GpuScalarType::I32)
        );

        assert_eq!(out.metadata.gpu_kernels.len(), 2);
        assert_eq!(out.metadata.gpu_kernels[0].name, "step");
        assert_eq!(out.metadata.gpu_kernels[0].workgroup_size, [64, 1, 1]);
        assert!(out.metadata.gpu_kernels[0].is_exported);
        assert_eq!(out.metadata.gpu_kernels[0].params.len(), 2);
        assert_eq!(
            out.metadata.gpu_kernels[0].params[0].ty,
            GpuParamType::Buffer {
                elem: GpuElementType::Struct("Particle".to_owned()),
                mutable: true,
            }
        );
        assert_eq!(
            out.metadata.gpu_kernels[0].params[1].ty,
            GpuParamType::Scalar(GpuScalarType::F32)
        );
        assert_eq!(out.metadata.gpu_kernels[1].workgroup_size, [64, 1, 1]);
    }

    #[test]
    fn rejects_invalid_gpu_kernels() {
        let bad_ret = r#"
//@tachyon kernel workgroup(64)
function bad(x: f32): f32 { return x; }
"#;
        let e = lower(
            "bad_ret.ts",
            bad_ret,
            SourceKind::TypeScript,
            ParseGoal::Script,
        )
        .expect_err("must reject non-void kernel");
        assert!(e.message.contains("must return void"), "got: {}", e.message);

        let bad_param = r#"
//@tachyon kernel workgroup(64)
function bad(s: string): void {}
"#;
        let e = lower(
            "bad_param.ts",
            bad_param,
            SourceKind::TypeScript,
            ParseGoal::Script,
        )
        .expect_err("must reject string param");
        assert!(
            e.message.contains("unsupported GPU kernel parameter"),
            "got: {}",
            e.message
        );

        let bad_packed = r#"
//@tachyon struct repr(packed)
interface Packed {
    //@tachyon field u8
    a: number;
    //@tachyon field i32
    b: number;
}
//@tachyon kernel workgroup(64)
function bad(p: Buffer<Packed>): void {}
"#;
        let e = lower(
            "bad_packed.ts",
            bad_packed,
            SourceKind::TypeScript,
            ParseGoal::Script,
        )
        .expect_err("must reject packed struct");
        assert!(e.message.contains("repr(packed)"), "got: {}", e.message);

        let bad_body = r#"
//@tachyon kernel workgroup(64)
function bad(out: BufferMut<i32>): void {
    const obj = { a: 1 };
    out.set(0, obj.a);
}
"#;
        let e = lower(
            "bad_body.ts",
            bad_body,
            SourceKind::TypeScript,
            ParseGoal::Script,
        )
        .expect_err("must reject object literal");
        assert!(e.message.contains("object literals"), "got: {}", e.message);

        let bad_wg = r#"
//@tachyon kernel workgroup(0, 1, 1)
function bad(): void {}
"#;
        let e = lower(
            "bad_wg.ts",
            bad_wg,
            SourceKind::TypeScript,
            ParseGoal::Script,
        )
        .expect_err("must reject zero workgroup");
        assert!(e.message.contains("must be > 0"), "got: {}", e.message);
    }
}
