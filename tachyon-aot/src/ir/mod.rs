//! Minimal structured Rust AOT IR for Tachyon.
//!
//! Target-independent representation designed to serve both the C11 backend
//! and the future NJVM backend, with explicit value types, effect bitmasks,
//! and build-time constant folding.

mod expr;
mod fold;
mod stmt;
mod types;

pub use expr::{Expr, ExprKind};
pub use stmt::{Stmt, StmtKind, SuspendKind, SwitchCase};
pub use types::{
    AbiSymbolId, ArrayHoMethod, BinOp, ConstLit, ConvertOp, DenseAxpyHint, Effects, FX, FuncId,
    HoistedContainer, HoistedObject, LabelId, LocalId, LogicalOp, PropKey, RawScalarKind,
    SafepointId, ShapeDescId, ShapeSlotHint, SoaId, StringId, UnOp, ValType,
};
