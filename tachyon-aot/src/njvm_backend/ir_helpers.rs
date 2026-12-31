#![allow(dead_code)]
//! Low-level NJVM-IR expression/op builders and per-function frame allocator for `NjvmBackend`.

use njvm_ir::{BinaryOp, ConstVal, Expr, LabelId, MemType, Op, Type, UnaryOp};

use super::abi::{
    BOXED_MIN, CANON_NAN_BITS, CX_ENV_OBJ, CX_HEAP_VIEW, CX_SHADOW_HEAD, HV_OBJECTS_LEN,
    HV_OBJECTS_PTR, HV_VALUES_PTR, OBJ_HDR_SIZE, OBJ_HDR_SLOTS_LOG, OBJ_HDR_SLOTS_START,
    ROOT_FRAME_COUNT, ROOT_FRAME_PREV, ROOT_FRAME_SLOTS, STATUS_OK, TAG_INT32, TAG_INT32_HI,
    VAL_FALSE, VAL_TRUE, VAL_UNDEFINED,
};

// ---- Typed NJVM-IR Expr constructors ----

pub(super) fn c_i32(v: i32) -> Expr {
    Expr::Const {
        ty: Type::I32,
        val: ConstVal::I32(v),
    }
}

pub(super) fn c_u32(v: u32) -> Expr {
    Expr::Const {
        ty: Type::U32,
        val: ConstVal::I32(v as i32),
    }
}

pub(super) fn c_i64(v: i64) -> Expr {
    Expr::Const {
        ty: Type::I64,
        val: ConstVal::I64(v),
    }
}

pub(super) fn c_u64(v: u64) -> Expr {
    Expr::Const {
        ty: Type::U64,
        val: ConstVal::I64(v as i64),
    }
}

pub(super) fn c_f64(v: f64) -> Expr {
    Expr::Const {
        ty: Type::F64,
        val: ConstVal::f64(v),
    }
}

pub(super) fn c_null() -> Expr {
    Expr::Const {
        ty: Type::Ptr,
        val: ConstVal::I64(0),
    }
}

pub(super) fn lget(idx: u32) -> Expr {
    Expr::LocalGet(idx)
}

pub(super) fn lset(idx: u32, val: Expr) -> Op {
    Op::LocalSet { idx, val }
}

pub(super) fn bin(op: BinaryOp, lhs: Expr, rhs: Expr, ty: Type) -> Expr {
    Expr::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        ty,
    }
}

pub(super) fn un(op: UnaryOp, val: Expr, ty: Type) -> Expr {
    Expr::Unary {
        op,
        val: Box::new(val),
        ty,
    }
}

pub(super) fn conv(from: Type, to: Type, val: Expr) -> Expr {
    if from == to {
        return val;
    }
    Expr::Convert {
        from,
        to,
        val: Box::new(val),
    }
}

pub(super) fn bitcast(from: Type, to: Type, val: Expr) -> Expr {
    Expr::Bitcast {
        from,
        to,
        val: Box::new(val),
    }
}

pub(super) fn sel(cond: Expr, then_val: Expr, else_val: Expr) -> Expr {
    Expr::Select {
        cond: Box::new(cond),
        then_val: Box::new(then_val),
        else_val: Box::new(else_val),
    }
}

pub(super) fn load(ty: MemType, ptr: Expr, offset: u32, align: u32) -> Expr {
    Expr::Load {
        ty,
        ptr: Box::new(ptr),
        offset,
        align,
    }
}

pub(super) fn store(ty: MemType, ptr: Expr, val: Expr, offset: u32, align: u32) -> Op {
    Op::Store {
        ty,
        ptr,
        val,
        offset,
        align,
    }
}

/// Pointer addition `base + offset_bytes` (both `Ptr`, where offset is `u64` converted to `Ptr`).
pub(super) fn ptr_add_u64(base: Expr, byte_offset_u64: Expr) -> Expr {
    bin(
        BinaryOp::Add,
        base,
        conv(Type::U64, Type::Ptr, byte_offset_u64),
        Type::Ptr,
    )
}

/// Pointer addition by a constant byte offset.
pub(super) fn ptr_add_const(base: Expr, byte_offset: u32) -> Expr {
    if byte_offset == 0 {
        return base;
    }
    ptr_add_u64(base, c_u64(u64::from(byte_offset)))
}

/// Pointer + `u32_idx * elem_size`.
pub(super) fn ptr_elem_u32(base: Expr, idx_u32: Expr, elem_size: u64) -> Expr {
    let idx64 = conv(Type::U32, Type::U64, idx_u32);
    let bytes = if elem_size == 1 {
        idx64
    } else if elem_size.is_power_of_two() {
        bin(
            BinaryOp::Shl,
            idx64,
            c_u64(u64::from(elem_size.trailing_zeros())),
            Type::U64,
        )
    } else {
        bin(BinaryOp::Mul, idx64, c_u64(elem_size), Type::U64)
    };
    ptr_add_u64(base, bytes)
}

pub(super) fn load_u64(ptr: Expr, offset: u32) -> Expr {
    conv(Type::I64, Type::U64, load(MemType::I64, ptr, offset, 8))
}

pub(super) fn load_u32(ptr: Expr, offset: u32) -> Expr {
    conv(Type::I32, Type::U32, load(MemType::I32, ptr, offset, 4))
}

pub(super) fn load_u8_u32(ptr: Expr, offset: u32) -> Expr {
    conv(Type::U8, Type::U32, load(MemType::U8, ptr, offset, 1))
}

pub(super) fn call_c_op(func_idx: u32, args: Vec<Expr>, ret_local: Option<u32>) -> Op {
    Op::CallC {
        func_idx,
        sig_override: None,
        args,
        sret_dst: None,
        ret_local,
    }
}

pub(super) fn call_c_expr(func_idx: u32, args: Vec<Expr>) -> Expr {
    Expr::CallC {
        func_idx,
        sig_override: None,
        args,
    }
}

// ---- Inline NaN-boxing helpers (NJVM-IR, zero FFI) ----

pub(super) fn box_i32_expr(v_i32: Expr) -> Expr {
    let low = conv(Type::U32, Type::U64, conv(Type::I32, Type::U32, v_i32));
    bin(BinaryOp::Or, c_u64(TAG_INT32), low, Type::U64)
}

pub(super) fn box_u32_expr(v_u32: Expr) -> Expr {
    // if v <= 0x7FFF_FFFF -> TAG_INT32 | v as u64 else box_f64(v as f64)
    let is_smi = bin(BinaryOp::Le, v_u32.clone(), c_u32(0x7FFF_FFFF), Type::U32);
    let smi = bin(
        BinaryOp::Or,
        c_u64(TAG_INT32),
        conv(Type::U32, Type::U64, v_u32.clone()),
        Type::U64,
    );
    let fbits = bitcast(Type::F64, Type::U64, conv(Type::U32, Type::F64, v_u32));
    sel(is_smi, smi, fbits)
}

pub(super) fn box_f64_expr(v_f64: Expr) -> Expr {
    // bits = bitcast<f64->u64>(v); (bits >= BOXED_MIN) ? CANON_NAN_BITS : bits
    // Prefer `FnBuilder::emit_box_f64_into` to avoid duplicate bitcast lowering.
    let bits = bitcast(Type::F64, Type::U64, v_f64);
    let is_boxed_nan = bin(BinaryOp::Ge, bits.clone(), c_u64(BOXED_MIN), Type::U64);
    sel(is_boxed_nan, c_u64(CANON_NAN_BITS), bits)
}

pub(super) fn box_bool_expr(v_i32: Expr) -> Expr {
    let nz = bin(BinaryOp::Ne, v_i32, c_i32(0), Type::I32);
    sel(nz, c_u64(VAL_TRUE), c_u64(VAL_FALSE))
}

pub(super) fn raw_double_expr(bits_u64: Expr) -> Expr {
    bitcast(Type::U64, Type::F64, bits_u64)
}

pub(super) fn val_hi16(v_u64: Expr) -> Expr {
    bin(BinaryOp::Shr, v_u64, c_u64(48), Type::U64)
}

pub(super) fn is_tag_hi(v_u64: Expr, tag_hi: u64) -> Expr {
    bin(BinaryOp::Eq, val_hi16(v_u64), c_u64(tag_hi), Type::U64)
}

pub(super) fn is_int32_val(v_u64: Expr) -> Expr {
    is_tag_hi(v_u64, TAG_INT32_HI)
}

pub(super) fn is_f64_val(v_u64: Expr) -> Expr {
    bin(BinaryOp::Lt, v_u64, c_u64(BOXED_MIN), Type::U64)
}

/// Computes `tachyon_elem_cap(elog: u32) -> u32`:
/// `if elog == 0xFF { 0 } else { (((2 | (elog >> 7)) << (elog & 0x7F)) >> 1) as u32 }`
pub(super) fn elem_cap_nonzero_expr(elog_u32: Expr) -> Expr {
    let elog64 = conv(Type::U32, Type::U64, elog_u32);
    let mant = bin(
        BinaryOp::Or,
        c_u64(2),
        bin(BinaryOp::Shr, elog64.clone(), c_u64(7), Type::U64),
        Type::U64,
    );
    let shift = bin(BinaryOp::And, elog64, c_u64(0x7F), Type::U64);
    let cap64 = bin(
        BinaryOp::Shr,
        bin(BinaryOp::Shl, mant, shift, Type::U64),
        c_u64(1),
        Type::U64,
    );
    conv(Type::U64, Type::U32, cap64)
}

pub(super) fn elem_cap_expr(elog_u32: Expr) -> Expr {
    let is_empty = bin(BinaryOp::Eq, elog_u32.clone(), c_u32(0xFF), Type::U32);
    sel(is_empty, c_u32(0), elem_cap_nonzero_expr(elog_u32))
}

/// Reads `heap_view` pointer from `cx` (`*(cx + CX_HEAP_VIEW)`).
pub(super) fn load_heap_view(cx: Expr) -> Expr {
    load(MemType::Ptr, cx, CX_HEAP_VIEW, 8)
}

/// Per-function NJVM-IR builder with locals, labels, and a single per-call stack frame.
pub(super) struct FnBuilder {
    pub(super) params: Vec<Type>,
    pub(super) results: Vec<Type>,
    pub(super) locals: Vec<Type>,
    pub(super) body: Vec<Op>,
    next_label: LabelId,
    /// Optional local index holding the base pointer of `__wcc_frame_<N>`.
    frame_local: Option<u32>,
    /// Next aligned offset inside the per-call stack frame.
    frame_cursor: u32,
}

impl FnBuilder {
    pub(super) fn new(params: Vec<Type>, results: Vec<Type>) -> Self {
        Self {
            params,
            results,
            locals: Vec::new(),
            body: Vec::new(),
            next_label: 0,
            frame_local: None,
            frame_cursor: 0,
        }
    }

    pub(super) fn add_local(&mut self, ty: Type) -> u32 {
        let idx = (self.params.len() + self.locals.len()) as u32;
        self.locals.push(ty);
        idx
    }

    pub(super) fn fresh_label(&mut self) -> LabelId {
        let id = self.next_label;
        self.next_label += 1;
        id
    }

    pub(super) fn emit(&mut self, op: Op) {
        self.body.push(op);
    }

    pub(super) fn emit_label(&mut self, id: LabelId) {
        self.body.push(Op::Label {
            id,
            params: Vec::new(),
        });
    }

    /// Reserves `size` bytes aligned to `align` in the function's per-call stack frame,
    /// returning the byte offset from the frame base.
    pub(super) fn alloc_frame_slot(&mut self, size: u32, align: u32) -> u32 {
        if self.frame_local.is_none() {
            let l = self.add_local(Type::Ptr);
            self.frame_local = Some(l);
        }
        let a = align.max(1);
        let rem = self.frame_cursor % a;
        if rem != 0 {
            self.frame_cursor += a - rem;
        }
        let off = self.frame_cursor;
        self.frame_cursor += size.max(1);
        off
    }

    /// Returns a `Type::Ptr` expression pointing at `frame_base + offset`.
    pub(super) fn frame_ptr(&self, offset: u32) -> Expr {
        let base = lget(self.frame_local.expect("frame_local must be allocated"));
        ptr_add_const(base, offset)
    }

    /// Finalizes the function, prepending the leading `__wcc_frame_<N>` binding if any
    /// stack slots were allocated.
    pub(super) fn finish(mut self, mb: &mut super::abi::ModuleBuilder) -> njvm_ir::Function {
        if let Some(frame_local) = self.frame_local {
            let aligned_size = self.frame_cursor.div_ceil(16).max(1) * 16;
            let gid = mb.intern_frame_global(aligned_size);
            self.body.insert(
                0,
                Op::LocalSet {
                    idx: frame_local,
                    val: Expr::ExternGlobalAddr(gid),
                },
            );
        }
        njvm_ir::Function {
            params: self.params,
            results: self.results,
            locals: self.locals,
            body: self.body,
        }
    }

    /// Emits inline shadow root frame push:
    /// `head = *(cx + 0); frame.prev = *head; frame.slots = slots_ptr; frame.count = count; frame._pad = 0; *head = frame;`
    pub(super) fn emit_shadow_push(
        &mut self,
        cx_local: u32,
        frame_off: u32,
        slots_off: u32,
        initial_count: u32,
    ) {
        let head_ptr = self.add_local(Type::Ptr);
        self.emit(lset(
            head_ptr,
            load(MemType::Ptr, lget(cx_local), CX_SHADOW_HEAD, 8),
        ));
        let prev = load(MemType::Ptr, lget(head_ptr), 0, 8);
        let fptr = self.frame_ptr(frame_off);
        self.emit(store(MemType::Ptr, fptr.clone(), prev, ROOT_FRAME_PREV, 8));
        self.emit(store(
            MemType::Ptr,
            fptr.clone(),
            self.frame_ptr(slots_off),
            ROOT_FRAME_SLOTS,
            8,
        ));
        self.emit(store(
            MemType::I32,
            fptr.clone(),
            c_u32(initial_count),
            ROOT_FRAME_COUNT,
            4,
        ));
        self.emit(store(
            MemType::I32,
            fptr.clone(),
            c_u32(0),
            ROOT_FRAME_COUNT + 4,
            4,
        ));
        self.emit(store(MemType::Ptr, lget(head_ptr), fptr, 0, 8));
    }

    /// Emits inline shadow root frame pop:
    /// `head = *(cx + 0); *head = frame.prev;`
    pub(super) fn emit_shadow_pop(&mut self, cx_local: u32, frame_off: u32) {
        let head_ptr = load(MemType::Ptr, lget(cx_local), CX_SHADOW_HEAD, 8);
        let prev = load(MemType::Ptr, self.frame_ptr(frame_off), ROOT_FRAME_PREV, 8);
        self.emit(store(MemType::Ptr, head_ptr, prev, 0, 8));
    }

    /// Emits inline upvalue get (zero FFI, matches `tachyon_upvalue_get_inline`).
    pub(super) fn emit_upvalue_get(&mut self, cx_local: u32, slot: u32, dst_u64: u32) {
        let done = self.fresh_label();
        self.emit(lset(dst_u64, c_u64(VAL_UNDEFINED)));
        let eid = self.add_local(Type::U32);
        let hv = self.add_local(Type::Ptr);
        self.emit(lset(eid, load_u32(lget(cx_local), CX_ENV_OBJ)));
        self.emit(lset(hv, load_heap_view(lget(cx_local))));
        let objs_len = load_u32(lget(hv), HV_OBJECTS_LEN);
        self.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(eid), objs_len, Type::U32),
            target: done,
        });
        let objs_ptr = load(MemType::Ptr, lget(hv), HV_OBJECTS_PTR, 8);
        let hdr = self.add_local(Type::Ptr);
        self.emit(lset(
            hdr,
            ptr_elem_u32(objs_ptr, lget(eid), u64::from(OBJ_HDR_SIZE)),
        ));
        let slog = self.add_local(Type::U32);
        self.emit(lset(slog, load_u8_u32(lget(hdr), OBJ_HDR_SLOTS_LOG)));
        // cap = 1 << slog for valid slog < 32 (0xFF means no slots).
        self.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(slog), c_u32(32), Type::U32),
            target: done,
        });
        if slot > 0 {
            let min_log = 32 - slot.leading_zeros();
            self.emit(Op::JmpIf {
                cond: bin(BinaryOp::Lt, lget(slog), c_u32(min_log), Type::U32),
                target: done,
            });
        }
        let sstart = load_u32(lget(hdr), OBJ_HDR_SLOTS_START);
        let vals_ptr = load(MemType::Ptr, lget(hv), HV_VALUES_PTR, 8);
        let idx = if slot == 0 {
            sstart
        } else {
            bin(BinaryOp::Add, sstart, c_u32(slot), Type::U32)
        };
        self.emit(lset(dst_u64, load_u64(ptr_elem_u32(vals_ptr, idx, 8), 0)));
        self.emit_label(done);
    }

    /// Emits inline upvalue set (zero FFI, matches `tachyon_upvalue_set_inline`).
    pub(super) fn emit_upvalue_set(&mut self, cx_local: u32, slot: u32, val_u64: Expr) {
        let done = self.fresh_label();
        let eid = self.add_local(Type::U32);
        let hv = self.add_local(Type::Ptr);
        self.emit(lset(eid, load_u32(lget(cx_local), CX_ENV_OBJ)));
        self.emit(lset(hv, load_heap_view(lget(cx_local))));
        let objs_len = load_u32(lget(hv), HV_OBJECTS_LEN);
        self.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(eid), objs_len, Type::U32),
            target: done,
        });
        let objs_ptr = load(MemType::Ptr, lget(hv), HV_OBJECTS_PTR, 8);
        let hdr = self.add_local(Type::Ptr);
        self.emit(lset(
            hdr,
            ptr_elem_u32(objs_ptr, lget(eid), u64::from(OBJ_HDR_SIZE)),
        ));
        let slog = self.add_local(Type::U32);
        self.emit(lset(slog, load_u8_u32(lget(hdr), OBJ_HDR_SLOTS_LOG)));
        self.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ge, lget(slog), c_u32(32), Type::U32),
            target: done,
        });
        if slot > 0 {
            let min_log = 32 - slot.leading_zeros();
            self.emit(Op::JmpIf {
                cond: bin(BinaryOp::Lt, lget(slog), c_u32(min_log), Type::U32),
                target: done,
            });
        }
        let sstart = load_u32(lget(hdr), OBJ_HDR_SLOTS_START);
        let vals_ptr = load(MemType::Ptr, lget(hv), HV_VALUES_PTR, 8);
        let idx = if slot == 0 {
            sstart
        } else {
            bin(BinaryOp::Add, sstart, c_u32(slot), Type::U32)
        };
        self.emit(store(
            MemType::I64,
            ptr_elem_u32(vals_ptr, idx, 8),
            val_u64,
            0,
            8,
        ));
        self.emit_label(done);
    }

    /// Boxes an `F64` value into `dst_u64` with a single `bitcast(F64->U64)` so x86-64
    /// does not emit two `movq %xmm, %rax` instructions.
    pub(super) fn emit_box_f64_into(&mut self, v_f64: Expr, dst_u64: u32) {
        let bits = self.add_local(Type::U64);
        self.emit(lset(bits, bitcast(Type::F64, Type::U64, v_f64)));
        let is_boxed_nan = bin(BinaryOp::Ge, lget(bits), c_u64(BOXED_MIN), Type::U64);
        self.emit(lset(
            dst_u64,
            sel(is_boxed_nan, c_u64(CANON_NAN_BITS), lget(bits)),
        ));
    }

    /// Emits `if status_local != STATUS_OK { goto err_target; }`.
    pub(super) fn emit_check_status(&mut self, st_local: u32, err_target: LabelId) {
        self.emit(Op::JmpIf {
            cond: bin(BinaryOp::Ne, lget(st_local), c_i32(STATUS_OK), Type::I32),
            target: err_target,
        });
    }
}
