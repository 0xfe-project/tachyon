//! Tachyon AOT: minimal structured Rust AOT IR, tsrs + `TachyonMetadata` lowering,
//! target-independent safepoint `RootStack` liveness analysis, target-agnostic
//! `AotBackend` trait, C11 backend (`CBackend`), and Linux native build driver.

pub mod backend;
pub mod c_backend;
pub mod driver;
pub mod ir;
pub mod lower;
pub mod module;
pub mod njvm_backend;
pub mod opt;
pub mod rooting;

pub use backend::{AotBackend, CompileError, TextDumpBackend, compile_with_backend};
pub use c_backend::{CBackend, CBackendConfig, CBackendError, CBackendOutput};
pub use njvm_backend::{NjvmBackend, NjvmBackendConfig, NjvmBackendError, NjvmBackendOutput};
pub use driver::{
    NativeBackendKind, NativeBuildArtifact, NativeBuildConfig, NativeBuildError,
    compile_source_to_native,
};
pub use ir::{
    AbiSymbolId, ArrayHoMethod, BinOp, ConstLit, ConvertOp, Effects, Expr, ExprKind, FX, FuncId,
    HoistedContainer, HoistedObject, LabelId, LocalId, PropKey, RawScalarKind, SafepointId, ShapeDescId, ShapeSlotHint, SoaId, Stmt,
    StmtKind, StringId, SwitchCase, UnOp, ValType,
};
pub use lower::{lower_program, lower_source};
pub use module::{
    AbiSymbol, AotFunction, AotModule, FallbackReason, FunctionLowering, LocalDecl,
    SafepointRootPlan, ShapeDescriptor, UpvalueDecl, ValidationError,
};
pub use tachyon_frontend::{ParseGoal, SourceKind, TypedArrayKind};
