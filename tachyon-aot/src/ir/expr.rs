//! Typed IR expressions and builder constructors.

use tachyon_frontend::TypedArrayKind;

use super::fold::{const_truthiness, fold_binary, fold_convert, fold_unary};
use super::types::{
    AbiSymbolId, ArrayHoMethod, BinOp, ConstLit, ConvertOp, Effects, FuncId, LocalId, LogicalOp, PropKey,
    RawScalarKind, SoaId,
    SafepointId, ShapeDescId, ShapeSlotHint, StringId, UnOp, ValType,
};

#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub ty: ValType,
    pub fx: Effects,
}

/// Structured expression kinds.
#[derive(Clone, Debug, PartialEq)]
pub enum ExprKind {
    Const(ConstLit),
    Local(LocalId),
    GlobalGet {
        name: StringId,
    },
    UpvalueGet {
        slot: u32,
    },
    This,
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
        safepoint: Option<SafepointId>,
    },
    Unary {
        op: UnOp,
        arg: Box<Expr>,
        safepoint: Option<SafepointId>,
    },
    Convert {
        op: ConvertOp,
        arg: Box<Expr>,
    },
    Select {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
    },
    /// Short-circuit logical expression (`lhs && rhs` or `lhs || rhs`).
    /// Evaluates `lhs` exactly once; evaluates `rhs` only when not short-circuited.
    Logical {
        op: LogicalOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    /// Directly synthesized object literal `{ k0: v0, k1: v1, ... }`.
    /// Keys live in `AotModule::shapes[shape]` rather than being split into define-field ops.
    NewObj {
        shape: ShapeDescId,
        values: Vec<Expr>,
        safepoint: Option<SafepointId>,
    },
    NewArray {
        elements: Vec<Expr>,
        safepoint: Option<SafepointId>,
    },
    NewTypedArray {
        kind: TypedArrayKind,
        arg: Box<Expr>,
        safepoint: Option<SafepointId>,
    },
    PropGet {
        object: Box<Expr>,
        key: PropKey,
        shape_hint: Option<ShapeSlotHint>,
        safepoint: Option<SafepointId>,
    },
    ElemGet {
        container: Box<Expr>,
        index: Box<Expr>,
        typed: Option<TypedArrayKind>,
        safepoint: Option<SafepointId>,
    },
    LenGet {
        container: Box<Expr>,
    },
    CallDirect {
        func: FuncId,
        args: Vec<Expr>,
        safepoint: Option<SafepointId>,
    },
    CallDynamic {
        callee: Box<Expr>,
        this_arg: Option<Box<Expr>>,
        args: Vec<Expr>,
        is_new: bool,
        known_callee: Option<FuncId>,
        safepoint: Option<SafepointId>,
    },
    CallAbi {
        symbol: AbiSymbolId,
        args: Vec<Expr>,
        safepoint: Option<SafepointId>,
    },
    MakeClosure {
        func: FuncId,
        captures: Vec<Expr>,
        /// When `Some(slot)`, this zero-capture closure is cached in a per-module slot
        /// so repeated executions reuse the same closure object (only valid when not mutated).
        static_cache_slot: Option<u32>,
        safepoint: Option<SafepointId>,
    },
    /// Recognized `arr.filter/map/reduce/forEach(inline_closure[, init])` lowered by mid-end opt.
    ArrayHoCall {
        array: Box<Expr>,
        method: ArrayHoMethod,
        method_name: StringId,
        callback: FuncId,
        captures: Vec<Expr>,
        init: Option<Box<Expr>>,
        safepoint: Option<SafepointId>,
    },
    /// Recognized single-argument `obj.push(val)` fast path lowered by mid-end opt.
    ArrayPush1 {
        array: Box<Expr>,
        value: Box<Expr>,
        safepoint: Option<SafepointId>,
    },
    /// Recognized single-argument `str.charCodeAt(idx)` fast path lowered by mid-end opt.
    StrCharCodeAt {
        string: Box<Expr>,
        index: Box<Expr>,
        safepoint: Option<SafepointId>,
    },
    /// Fused `arr.filter(f).map(m).reduce(r, init)` single-pass loop with zero intermediate arrays.
    ArrayFilterMapReduce {
        array: Box<Expr>,
        filter_cb: FuncId,
        filter_caps: Vec<Expr>,
        map_cb: FuncId,
        map_caps: Vec<Expr>,
        reduce_cb: FuncId,
        reduce_caps: Vec<Expr>,
        init: Box<Expr>,
        safepoint: Option<SafepointId>,
    },
    /// Fused `arr.filter(f).length` single-pass count with zero intermediate array allocation.
    ArrayFilterLen {
        array: Box<Expr>,
        filter_cb: FuncId,
        filter_caps: Vec<Expr>,
        safepoint: Option<SafepointId>,
    },
    /// Direct raw-pointer scalar load `*(T*)((uint8_t*)(uintptr_t)ptr + offset)` (zero FFI).
    RawMemLoad {
        ptr: Box<Expr>,
        offset: Box<Expr>,
        kind: RawScalarKind,
    },
    /// Direct raw-pointer scalar store `*(T*)((uint8_t*)(uintptr_t)ptr + offset) = val` (zero FFI).
    RawMemStore {
        ptr: Box<Expr>,
        offset: Box<Expr>,
        value: Box<Expr>,
        kind: RawScalarKind,
    },
    /// Scalar-replaced `(num + "").length` for non-escaping numeric-to-string temporaries.
    NumStrLen {
        value: Box<Expr>,
        safepoint: Option<SafepointId>,
    },
    /// Scalar-replaced `(num + "").charCodeAt(index)` for non-escaping numeric-to-string temporaries.
    NumStrCharCodeAt {
        value: Box<Expr>,
        index: Box<Expr>,
        safepoint: Option<SafepointId>,
    },
    /// Push one unboxed numeric record onto an escape-analyzed SoA buffer, returning new length.
    SoaPush {
        soa: SoaId,
        fields: Vec<Expr>,
    },
    /// Read field `field` at `index` from an escape-analyzed SoA buffer (unboxed F64).
    SoaGet {
        soa: SoaId,
        index: Box<Expr>,
        field: u32,
    },
    /// Reset an escape-analyzed SoA buffer length to 0 (re-initialization of `[]`).
    SoaReset {
        soa: SoaId,
    },
    /// Current length of an escape-analyzed SoA buffer (unboxed I32).
    SoaLen {
        soa: SoaId,
    },
}

impl Expr {
    #[must_use]
    pub const fn const_i32(v: i32) -> Self {
        Self {
            kind: ExprKind::Const(ConstLit::I32(v)),
            ty: ValType::I32,
            fx: Effects::NONE,
        }
    }

    #[must_use]
    pub const fn const_u32(v: u32) -> Self {
        Self {
            kind: ExprKind::Const(ConstLit::U32(v)),
            ty: ValType::U32,
            fx: Effects::NONE,
        }
    }

    #[must_use]
    pub const fn const_f64(v: f64) -> Self {
        Self {
            kind: ExprKind::Const(ConstLit::F64(v)),
            ty: ValType::F64,
            fx: Effects::NONE,
        }
    }

    #[must_use]
    pub const fn const_bool(v: bool) -> Self {
        Self {
            kind: ExprKind::Const(ConstLit::Bool(v)),
            ty: ValType::I32,
            fx: Effects::NONE,
        }
    }

    #[must_use]
    pub const fn const_null() -> Self {
        Self {
            kind: ExprKind::Const(ConstLit::Null),
            ty: ValType::JsVal,
            fx: Effects::NONE,
        }
    }

    #[must_use]
    pub const fn const_undefined() -> Self {
        Self {
            kind: ExprKind::Const(ConstLit::Undefined),
            ty: ValType::JsVal,
            fx: Effects::NONE,
        }
    }

    #[must_use]
    pub const fn const_string(id: StringId) -> Self {
        Self {
            kind: ExprKind::Const(ConstLit::String(id)),
            ty: ValType::JsVal,
            fx: Effects::NONE,
        }
    }

    #[must_use]
    pub const fn local(id: LocalId, ty: ValType) -> Self {
        Self {
            kind: ExprKind::Local(id),
            ty,
            fx: Effects::NONE,
        }
    }

    #[must_use]
    pub const fn global_get(name: StringId) -> Self {
        Self {
            kind: ExprKind::GlobalGet { name },
            ty: ValType::JsVal,
            fx: Effects::READ_GLOBAL,
        }
    }

    #[must_use]
    pub const fn upvalue_get(slot: u32, ty: ValType) -> Self {
        Self {
            kind: ExprKind::UpvalueGet { slot },
            ty,
            fx: Effects::READ_MEM,
        }
    }

    #[must_use]
    pub const fn this_val() -> Self {
        Self {
            kind: ExprKind::This,
            ty: ValType::JsVal,
            fx: Effects::NONE,
        }
    }

    /// Construct a binary expression with build-time constant folding.
    #[must_use]
    pub fn binary(op: BinOp, operand_ty: ValType, lhs: Self, rhs: Self) -> Self {
        if let Some(folded) = fold_binary(op, operand_ty, &lhs, &rhs) {
            return folded;
        }
        let ty = if op.is_comparison() {
            ValType::I32
        } else if matches!(op, BinOp::JsAdd) {
            ValType::JsVal
        } else {
            operand_ty
        };
        let mut fx = lhs.fx | rhs.fx;
        if op.may_call() {
            fx |= Effects::CALL;
        }
        Self {
            kind: ExprKind::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                safepoint: None,
            },
            ty,
            fx,
        }
    }

    /// Construct a unary expression with build-time constant folding.
    #[must_use]
    pub fn unary(op: UnOp, result_ty: ValType, arg: Self) -> Self {
        if let Some(folded) = fold_unary(op, result_ty, &arg) {
            return folded;
        }
        let mut fx = arg.fx;
        if op.may_call() {
            fx |= Effects::CALL;
        }
        Self {
            kind: ExprKind::Unary {
                op,
                arg: Box::new(arg),
                safepoint: None,
            },
            ty: result_ty,
            fx,
        }
    }

    /// Construct a conversion with build-time constant folding and box/unbox cancellation.
    #[must_use]
    pub fn convert(op: ConvertOp, arg: Self) -> Self {
        if let Some(folded) = fold_convert(op, &arg) {
            return folded;
        }
        // Cancel redundant round-trip Box/Unbox when inner expression is pure.
        if arg.fx.is_pure()
            && let ExprKind::Convert {
                op: inner_op,
                arg: inner,
            } = &arg.kind
        {
            let cancels = matches!(
                (op, *inner_op),
                (ConvertOp::UnboxI32, ConvertOp::BoxI32)
                    | (ConvertOp::UnboxF64, ConvertOp::BoxF64)
                    | (ConvertOp::UnboxBool, ConvertOp::BoxBool)
            );
            if cancels {
                return (**inner).clone();
            }
        }
        let ty = op.result_type();
        let fx = arg.fx;
        Self {
            kind: ExprKind::Convert {
                op,
                arg: Box::new(arg),
            },
            ty,
            fx,
        }
    }

    /// Construct a conditional select expression, folding constant conditions when safe.
    #[must_use]
    pub fn select(cond: Self, then_expr: Self, else_expr: Self) -> Self {
        if let Some(truth) = const_truthiness(&cond) {
            return if truth { then_expr } else { else_expr };
        }
        let ty = if then_expr.ty == else_expr.ty {
            then_expr.ty
        } else {
            ValType::JsVal
        };
        let fx = cond.fx | then_expr.fx | else_expr.fx;
        Self {
            kind: ExprKind::Select {
                cond: Box::new(cond),
                then_expr: Box::new(then_expr),
                else_expr: Box::new(else_expr),
            },
            ty,
            fx,
        }
    }

    /// Construct a short-circuit logical expression (`&&` / `||`), folding constant LHS.
    #[must_use]
    pub fn logical(op: LogicalOp, lhs: Self, rhs: Self) -> Self {
        if let Some(truth) = const_truthiness(&lhs) {
            return match (op, truth) {
                (LogicalOp::And, false) | (LogicalOp::Or, true) => lhs,
                (LogicalOp::And, true) | (LogicalOp::Or, false) => rhs,
            };
        }
        let ty = if lhs.ty == rhs.ty {
            lhs.ty
        } else {
            ValType::JsVal
        };
        let fx = lhs.fx | rhs.fx;
        Self {
            kind: ExprKind::Logical {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
            ty,
            fx,
        }
    }

    /// Construct a synthesized object literal `NewObj(keys)`.
    #[must_use]
    pub fn new_obj(shape: ShapeDescId, values: Vec<Self>) -> Self {
        let mut fx = Effects::CALL | Effects::WRITE_MEM;
        for v in &values {
            fx |= v.fx;
        }
        Self {
            kind: ExprKind::NewObj {
                shape,
                values,
                safepoint: None,
            },
            ty: ValType::JsVal,
            fx,
        }
    }

    #[must_use]
    pub fn new_array(elements: Vec<Self>) -> Self {
        let mut fx = Effects::CALL | Effects::WRITE_MEM;
        for e in &elements {
            fx |= e.fx;
        }
        Self {
            kind: ExprKind::NewArray {
                elements,
                safepoint: None,
            },
            ty: ValType::JsVal,
            fx,
        }
    }

    #[must_use]
    pub fn new_typed_array(kind: TypedArrayKind, arg: Self) -> Self {
        let fx = Effects::CALL | Effects::WRITE_MEM | arg.fx;
        Self {
            kind: ExprKind::NewTypedArray {
                kind,
                arg: Box::new(arg),
                safepoint: None,
            },
            ty: ValType::JsVal,
            fx,
        }
    }

    #[must_use]
    pub fn prop_get(object: Self, key: PropKey) -> Self {
        let fx = Effects::READ_MEM | Effects::CALL | object.fx | key.fx();
        Self {
            kind: ExprKind::PropGet {
                object: Box::new(object),
                key,
                shape_hint: None,
                safepoint: None,
            },
            ty: ValType::JsVal,
            fx,
        }
    }

    #[must_use]
    pub fn elem_get(container: Self, index: Self, typed: Option<TypedArrayKind>) -> Self {
        let mut fx = Effects::READ_MEM | container.fx | index.fx;
        let ty = match typed {
            Some(
                TypedArrayKind::Int8
                | TypedArrayKind::Uint8
                | TypedArrayKind::Uint8Clamped
                | TypedArrayKind::Int16
                | TypedArrayKind::Uint16
                | TypedArrayKind::Int32,
            ) => ValType::I32,
            Some(TypedArrayKind::Uint32) => ValType::U32,
            Some(TypedArrayKind::Float32 | TypedArrayKind::Float64) => ValType::F64,
            Some(TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64) | None => {
                fx |= Effects::CALL;
                ValType::JsVal
            }
        };
        Self {
            kind: ExprKind::ElemGet {
                container: Box::new(container),
                index: Box::new(index),
                typed,
                safepoint: None,
            },
            ty,
            fx,
        }
    }

    #[must_use]
    pub fn len_get(container: Self) -> Self {
        let fx = Effects::READ_MEM | container.fx;
        Self {
            kind: ExprKind::LenGet {
                container: Box::new(container),
            },
            ty: ValType::I32,
            fx,
        }
    }

    #[must_use]
    pub fn call_direct(func: FuncId, args: Vec<Self>, return_ty: ValType) -> Self {
        let mut fx = Effects::CALL;
        for a in &args {
            fx |= a.fx;
        }
        Self {
            kind: ExprKind::CallDirect {
                func,
                args,
                safepoint: None,
            },
            ty: return_ty,
            fx,
        }
    }

    #[must_use]
    pub fn call_dynamic(
        callee: Self,
        this_arg: Option<Self>,
        args: Vec<Self>,
        is_new: bool,
    ) -> Self {
        let mut fx = Effects::CALL | callee.fx;
        if let Some(t) = &this_arg {
            fx |= t.fx;
        }
        for a in &args {
            fx |= a.fx;
        }
        Self {
            kind: ExprKind::CallDynamic {
                callee: Box::new(callee),
                this_arg: this_arg.map(Box::new),
                args,
                is_new,
                known_callee: None,
                safepoint: None,
            },
            ty: ValType::JsVal,
            fx,
        }
    }

    #[must_use]
    pub fn call_abi(
        symbol: AbiSymbolId,
        args: Vec<Self>,
        return_ty: ValType,
        symbol_fx: Effects,
    ) -> Self {
        let mut fx = symbol_fx;
        for a in &args {
            fx |= a.fx;
        }
        Self {
            kind: ExprKind::CallAbi {
                symbol,
                args,
                safepoint: None,
            },
            ty: return_ty,
            fx,
        }
    }

    #[must_use]
    pub fn make_closure(func: FuncId, captures: Vec<Self>) -> Self {
        let mut fx = Effects::CALL | Effects::WRITE_MEM;
        for c in &captures {
            fx |= c.fx;
        }
        Self {
            kind: ExprKind::MakeClosure {
                func,
                captures,
                static_cache_slot: None,
                safepoint: None,
            },
            ty: ValType::JsVal,
            fx,
        }
    }
}

