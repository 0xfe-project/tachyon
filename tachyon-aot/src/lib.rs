//! Tachyon AOT: minimal structured Rust AOT IR, tsrs + `TachyonMetadata` lowering,
//! target-independent safepoint `RootStack` liveness analysis, target-agnostic
//! `AotBackend` trait, direct NJVM native backend (`NjvmBackend`), and native build driver.

pub mod backend;
pub mod driver;
pub(crate) mod helpers;
pub mod image;
pub mod ir;
pub mod lower;
pub mod module;
pub mod njvm_backend;
pub mod opt;
pub mod rooting;
pub mod wasm_backend;

pub use backend::{AotBackend, CompileError, TextDumpBackend, compile_with_backend};
pub use driver::{
    NativeBuildArtifact, NativeBuildConfig, NativeBuildError, compile_modules_to_image,
    compile_modules_to_native, compile_source_to_image, compile_source_to_native,
};
pub use ir::{
    AbiSymbolId, ArrayHoMethod, BinOp, ConstLit, ConvertOp, Effects, Expr, ExprKind, FX, FuncId,
    HoistedContainer, HoistedObject, LabelId, LocalId, PropKey, RawScalarKind, SafepointId,
    ShapeDescId, ShapeSlotHint, SoaId, Stmt, StmtKind, StringId, SwitchCase, UnOp, ValType,
};
pub use lower::{
    ModuleGraph, ModuleInput, MultiModuleMetadata, lower_modules, lower_modules_direct,
    lower_program, lower_source, topo_sort_modules,
};
pub use module::{
    AbiSymbol, AotFunction, AotModule, FallbackReason, FunctionLowering, LocalDecl,
    SafepointRootPlan, ShapeDescriptor, UpvalueDecl, ValidationError,
};
pub use njvm_backend::{NjvmBackend, NjvmBackendConfig, NjvmBackendError, NjvmBackendOutput};
pub use tachyon_frontend::{ParseGoal, SourceKind, TypedArrayKind};
