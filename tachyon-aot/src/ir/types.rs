//! Primitive value types, effect bitmasks, typed IDs, constants, and operators for Tachyon AOT IR.

use std::fmt;
use std::ops::{BitOr, BitOrAssign};

use super::expr::Expr;

/// Primitive and boxed value types in Tachyon AOT IR.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum ValType {
    /// Statement or void expression.
    #[default]
    None,
    /// Unboxed 32-bit signed integer.
    I32,
    /// Unboxed 32-bit unsigned integer.
    U32,
    /// Unboxed IEEE-754 double-precision float.
    F64,
    /// Boxed 64-bit `tachyon_core::Value` (requires GC rooting across safepoints).
    JsVal,
    /// Raw heap/arena reference or opaque handle pointer.
    Ptr,
}

impl ValType {
    #[must_use]
    pub const fn is_numeric(self) -> bool {
        matches!(self, Self::I32 | Self::U32 | Self::F64)
    }

    #[must_use]
    pub const fn is_int(self) -> bool {
        matches!(self, Self::I32 | Self::U32)
    }

    #[must_use]
    pub const fn needs_gc_root(self) -> bool {
        matches!(self, Self::JsVal)
    }
}

impl fmt::Display for ValType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("none"),
            Self::I32 => f.write_str("i32"),
            Self::U32 => f.write_str("u32"),
            Self::F64 => f.write_str("f64"),
            Self::JsVal => f.write_str("jsval"),
            Self::Ptr => f.write_str("ptr"),
        }
    }
}

/// Side-effect bitmask propagated bottom-up through IR constructors.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Effects(u8);

impl Effects {
    pub const NONE: Self = Self(0);
    /// Reads heap or object memory.
    pub const READ_MEM: Self = Self(1 << 0);
    /// Writes heap or object memory.
    pub const WRITE_MEM: Self = Self(1 << 1);
    /// May call into runtime/JS (may allocate, trigger GC, or throw).
    pub const CALL: Self = Self(1 << 2);
    /// Reads a global binding.
    pub const READ_GLOBAL: Self = Self(1 << 3);
    /// Writes a local variable (prevents reordering expressions across it).
    pub const WRITE_LOCAL: Self = Self(1 << 4);

    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[must_use]
    pub const fn is_pure(self) -> bool {
        self.0 == 0
    }

    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[must_use]
    pub const fn may_gc(self) -> bool {
        self.contains(Self::CALL)
    }

    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOr for Effects {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for Effects {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl fmt::Display for Effects {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_pure() {
            return f.write_str("none");
        }
        let mut first = true;
        let flags = [
            (Self::READ_MEM, "R"),
            (Self::WRITE_MEM, "W"),
            (Self::CALL, "C"),
            (Self::READ_GLOBAL, "G"),
            (Self::WRITE_LOCAL, "L"),
        ];
        for (flag, tag) in flags {
            if self.contains(flag) {
                if !first {
                    f.write_str("|")?;
                }
                f.write_str(tag)?;
                first = false;
            }
        }
        Ok(())
    }
}

/// Alias matching Porffor's `FX` naming convention.
pub type FX = Effects;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct LocalId(pub u32);

/// Identifier for an escape-analyzed non-escaping SoA (Struct-of-Arrays) buffer in a function.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct SoaId(pub u32);

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FuncId(pub u32);

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct StringId(pub u32);

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ShapeDescId(pub u32);

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct AbiSymbolId(pub u32);

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SafepointId(pub u32);

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct LabelId(pub u32);

/// Compile-time constant literal.
#[derive(Clone, Copy, Debug)]
pub enum ConstLit {
    I32(i32),
    U32(u32),
    F64(f64),
    Bool(bool),
    Null,
    Undefined,
    String(StringId),
}

impl PartialEq for ConstLit {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::I32(a), Self::I32(b)) => a == b,
            (Self::U32(a), Self::U32(b)) => a == b,
            (Self::F64(a), Self::F64(b)) => a.to_bits() == b.to_bits(),
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Null, Self::Null) | (Self::Undefined, Self::Undefined) => true,
            (Self::String(a), Self::String(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for ConstLit {}

impl ConstLit {
    #[must_use]
    pub const fn val_type(self) -> ValType {
        match self {
            Self::I32(_) | Self::Bool(_) => ValType::I32,
            Self::U32(_) => ValType::U32,
            Self::F64(_) => ValType::F64,
            Self::Null | Self::Undefined | Self::String(_) => ValType::JsVal,
        }
    }
}

/// Binary operators (primitive and JS slow-path).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    UShr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    /// Generic JS `+` (number addition or string concatenation; may allocate/throw).
    JsAdd,
    /// Generic JS `==` (abstract equality; may call ToPrimitive).
    JsEq,
    /// Generic JS `===` (strict equality; no GC).
    JsStrictEq,
    /// Generic JS relational comparisons (may call ToPrimitive).
    JsLt,
    JsLe,
    JsGt,
    JsGe,
}

impl BinOp {
    #[must_use]
    pub const fn is_comparison(self) -> bool {
        matches!(
            self,
            Self::Eq
                | Self::Ne
                | Self::Lt
                | Self::Le
                | Self::Gt
                | Self::Ge
                | Self::JsEq
                | Self::JsStrictEq
                | Self::JsLt
                | Self::JsLe
                | Self::JsGt
                | Self::JsGe
        )
    }

    #[must_use]
    pub const fn may_call(self) -> bool {
        matches!(
            self,
            Self::JsAdd | Self::JsEq | Self::JsLt | Self::JsLe | Self::JsGt | Self::JsGe
        )
    }
}

/// Short-circuit logical operators (`&&`, `||`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum LogicalOp {
    And,
    Or,
}

/// Unary operators.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum UnOp {
    Neg,
    Not,
    BitNot,
    Abs,
    Floor,
    Ceil,
    Trunc,
    Round,
    Sqrt,
    JsTruthy,
    JsTypeof,
    JsToNumber,
}

impl UnOp {
    #[must_use]
    pub const fn may_call(self) -> bool {
        matches!(self, Self::JsToNumber)
    }
}

/// Primitive and boxing/unboxing conversions.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ConvertOp {
    I32ToF64,
    U32ToF64,
    F64ToI32,
    F64ToU32,
    I32ToU32,
    U32ToI32,
    BoxI32,
    BoxU32,
    BoxF64,
    BoxBool,
    UnboxI32,
    UnboxF64,
    UnboxBool,
}

impl ConvertOp {
    #[must_use]
    pub const fn result_type(self) -> ValType {
        match self {
            Self::I32ToF64 | Self::U32ToF64 | Self::UnboxF64 => ValType::F64,
            Self::F64ToI32 | Self::U32ToI32 | Self::UnboxI32 | Self::UnboxBool => ValType::I32,
            Self::F64ToU32 | Self::I32ToU32 => ValType::U32,
            Self::BoxI32 | Self::BoxU32 | Self::BoxF64 | Self::BoxBool => ValType::JsVal,
        }
    }
}

/// Mid-end verified or speculated shape+slot hint attached to a `PropGet` / `PropSet`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ShapeSlotHint {
    pub shape: ShapeDescId,
    pub slot: u32,
}

/// Array higher-order method recognized by the mid-end for direct inline-loop emission.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ArrayHoMethod {
    Filter,
    Map,
    Reduce,
    ForEach,
}

impl ArrayHoMethod {
    #[must_use]
    pub const fn runtime_id(self) -> u32 {
        match self {
            Self::Filter => 0,
            Self::Map => 1,
            Self::Reduce => 2,
            Self::ForEach => 3,
        }
    }

    #[must_use]
    pub const fn is_reduce(self) -> bool {
        matches!(self, Self::Reduce)
    }
}

/// Container local hoisted before a `Loop` by the mid-end buffer-hoisting pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HoistedContainer {
    pub local: LocalId,
    pub typed: Option<tachyon_frontend::TypedArrayKind>,
}

/// Scalar type for raw memory load/store (`tachyonUnsafe.read*/write*` & `//@tachyon-struct`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum RawScalarKind {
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
    Ptr,
}

impl RawScalarKind {
    #[must_use]
    pub const fn val_type(self) -> ValType {
        match self {
            Self::I8 | Self::U8 | Self::I16 | Self::U16 | Self::I32 | Self::Bool => ValType::I32,
            Self::U32 => ValType::U32,
            Self::I64 | Self::U64 | Self::F32 | Self::F64 | Self::Ptr => ValType::F64,
        }
    }
}

/// Shape-guarded object local whose slots pointer is hoisted once before a `Loop`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct HoistedObject {
    pub local: LocalId,
    pub shape: ShapeDescId,
    pub min_slots: u32,
}

/// Vectorizable dense f64 AXPY loop hint:
/// `for (; idx < limit; idx += 1) { dst[idx] = dst[idx] + scalar * src[idx]; }`
#[derive(Clone, Debug, PartialEq)]
pub struct DenseAxpyHint {
    pub idx: LocalId,
    pub limit: Box<Expr>,
    pub dst: LocalId,
    pub src: LocalId,
    pub scalar: LocalId,
}

/// Property access key: static interned name or computed expression.
#[derive(Clone, Debug, PartialEq)]
pub enum PropKey {
    Named(StringId),
    Computed(Box<Expr>),
}

impl PropKey {
    #[must_use]
    pub fn fx(&self) -> Effects {
        match self {
            Self::Named(_) => Effects::NONE,
            Self::Computed(expr) => expr.fx,
        }
    }
}

