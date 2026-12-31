//! Structured IR statements and builder constructors.

use tachyon_frontend::TypedArrayKind;

use super::expr::Expr;
use super::types::{
    DenseAxpyHint, Effects, HoistedContainer, HoistedObject, LabelId, LocalId, PropKey,
    SafepointId, ShapeSlotHint, SoaId, StringId,
};

/// Kind of coroutine suspension point.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SuspendKind {
    /// `await expr` (suspends until the awaited Promise settles).
    Await,
    /// `yield expr` (yields a value from a generator or async generator).
    Yield,
}

/// One `case` arm inside a structured `Switch` statement.
#[derive(Clone, Debug, PartialEq)]
pub struct SwitchCase {
    pub test: Expr,
    pub body: Vec<Stmt>,
}

/// Statement node with OR-merged side-effect bitmask.
#[derive(Clone, Debug, PartialEq)]
pub struct Stmt {
    pub kind: StmtKind,
    pub fx: Effects,
}

/// Structured statement kinds.
#[derive(Clone, Debug, PartialEq)]
pub enum StmtKind {
    Expr(Expr),
    AssignLocal {
        local: LocalId,
        value: Expr,
    },
    AssignGlobal {
        name: StringId,
        value: Expr,
        safepoint: Option<SafepointId>,
    },
    AssignUpvalue {
        slot: u32,
        value: Expr,
    },
    PropSet {
        object: Expr,
        key: PropKey,
        value: Expr,
        shape_hint: Option<ShapeSlotHint>,
        safepoint: Option<SafepointId>,
    },
    ElemSet {
        container: Expr,
        index: Expr,
        value: Expr,
        typed: Option<TypedArrayKind>,
        safepoint: Option<SafepointId>,
    },
    Block {
        label: Option<LabelId>,
        body: Vec<Stmt>,
    },
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Option<Vec<Stmt>>,
    },
    Loop {
        label: Option<LabelId>,
        cond: Option<Expr>,
        update: Option<Vec<Stmt>>,
        body: Vec<Stmt>,
        hoisted_containers: Vec<HoistedContainer>,
        hoisted_objects: Vec<HoistedObject>,
        dense_axpy: Option<DenseAxpyHint>,
    },
    Switch {
        label: Option<LabelId>,
        subject: Expr,
        cases: Vec<SwitchCase>,
        default_body: Option<Vec<Stmt>>,
        /// Source-order index into `cases` where the `default:` clause appeared
        /// (0..=cases.len()). Used for accurate JS fallthrough semantics.
        default_index: Option<usize>,
    },
    Break {
        label: Option<LabelId>,
    },
    Continue {
        label: Option<LabelId>,
    },
    Return {
        value: Option<Expr>,
    },
    Try {
        try_body: Vec<Stmt>,
        catch_local: Option<LocalId>,
        catch_body: Option<Vec<Stmt>>,
        finally_body: Option<Vec<Stmt>>,
    },
    Throw {
        value: Expr,
        safepoint: Option<SafepointId>,
    },
    /// Write unboxed F64 `value` into field `field` at `index` of an escape-analyzed SoA buffer.
    SoaSet {
        soa: SoaId,
        index: Expr,
        field: u32,
        value: Expr,
    },
    /// Coroutine suspension point (`await` or `yield`).
    /// Suspends with `value`, then on resumption assigns the resumed input value into `result_local`.
    Suspend {
        kind: SuspendKind,
        value: Expr,
        result_local: LocalId,
        state_id: u32,
    },
}

fn stmts_fx(stmts: &[Stmt]) -> Effects {
    stmts.iter().fold(Effects::NONE, |acc, s| acc | s.fx)
}

impl Stmt {
    #[must_use]
    pub fn expr(expr: Expr) -> Self {
        let fx = expr.fx;
        Self {
            kind: StmtKind::Expr(expr),
            fx,
        }
    }

    #[must_use]
    pub fn assign_local(local: LocalId, value: Expr) -> Self {
        let fx = Effects::WRITE_LOCAL | value.fx;
        Self {
            kind: StmtKind::AssignLocal { local, value },
            fx,
        }
    }

    #[must_use]
    pub fn assign_global(name: StringId, value: Expr) -> Self {
        let fx = Effects::WRITE_MEM | Effects::CALL | value.fx;
        Self {
            kind: StmtKind::AssignGlobal {
                name,
                value,
                safepoint: None,
            },
            fx,
        }
    }

    #[must_use]
    pub fn assign_upvalue(slot: u32, value: Expr) -> Self {
        let fx = Effects::WRITE_MEM | value.fx;
        Self {
            kind: StmtKind::AssignUpvalue { slot, value },
            fx,
        }
    }

    #[must_use]
    pub fn prop_set(object: Expr, key: PropKey, value: Expr) -> Self {
        let fx = Effects::WRITE_MEM | Effects::CALL | object.fx | key.fx() | value.fx;
        Self {
            kind: StmtKind::PropSet {
                object,
                key,
                value,
                shape_hint: None,
                safepoint: None,
            },
            fx,
        }
    }

    #[must_use]
    pub fn elem_set(
        container: Expr,
        index: Expr,
        value: Expr,
        typed: Option<TypedArrayKind>,
    ) -> Self {
        let mut fx = Effects::WRITE_MEM | container.fx | index.fx | value.fx;
        if typed.is_none() {
            fx |= Effects::CALL;
        }
        Self {
            kind: StmtKind::ElemSet {
                container,
                index,
                value,
                typed,
                safepoint: None,
            },
            fx,
        }
    }

    #[must_use]
    pub fn block(label: Option<LabelId>, body: Vec<Self>) -> Self {
        let fx = stmts_fx(&body);
        Self {
            kind: StmtKind::Block { label, body },
            fx,
        }
    }

    #[must_use]
    pub fn if_stmt(cond: Expr, then_body: Vec<Self>, else_body: Option<Vec<Self>>) -> Self {
        let mut fx = cond.fx | stmts_fx(&then_body);
        if let Some(eb) = &else_body {
            fx |= stmts_fx(eb);
        }
        Self {
            kind: StmtKind::If {
                cond,
                then_body,
                else_body,
            },
            fx,
        }
    }

    #[must_use]
    pub fn loop_stmt(
        label: Option<LabelId>,
        cond: Option<Expr>,
        update: Option<Vec<Self>>,
        body: Vec<Self>,
    ) -> Self {
        let mut fx = stmts_fx(&body);
        if let Some(c) = &cond {
            fx |= c.fx;
        }
        if let Some(u) = &update {
            fx |= stmts_fx(u);
        }
        Self {
            kind: StmtKind::Loop {
                label,
                cond,
                update,
                body,
                hoisted_containers: Vec::new(),
                hoisted_objects: Vec::new(),
                dense_axpy: None,
            },
            fx,
        }
    }

    #[must_use]
    pub fn switch_stmt(
        label: Option<LabelId>,
        subject: Expr,
        cases: Vec<SwitchCase>,
        default_body: Option<Vec<Self>>,
        default_index: Option<usize>,
    ) -> Self {
        let mut fx = subject.fx;
        for case in &cases {
            fx |= case.test.fx | stmts_fx(&case.body);
        }
        if let Some(def) = &default_body {
            fx |= stmts_fx(def);
        }
        Self {
            kind: StmtKind::Switch {
                label,
                subject,
                cases,
                default_body,
                default_index,
            },
            fx,
        }
    }

    #[must_use]
    pub const fn break_stmt(label: Option<LabelId>) -> Self {
        Self {
            kind: StmtKind::Break { label },
            fx: Effects::NONE,
        }
    }

    #[must_use]
    pub const fn continue_stmt(label: Option<LabelId>) -> Self {
        Self {
            kind: StmtKind::Continue { label },
            fx: Effects::NONE,
        }
    }

    #[must_use]
    pub fn return_stmt(value: Option<Expr>) -> Self {
        let fx = value.as_ref().map_or(Effects::NONE, |v| v.fx);
        Self {
            kind: StmtKind::Return { value },
            fx,
        }
    }

    #[must_use]
    pub fn try_stmt(
        try_body: Vec<Self>,
        catch_local: Option<LocalId>,
        catch_body: Option<Vec<Self>>,
        finally_body: Option<Vec<Self>>,
    ) -> Self {
        let mut fx = Effects::CALL | stmts_fx(&try_body);
        if let Some(cb) = &catch_body {
            fx |= stmts_fx(cb);
        }
        if let Some(fb) = &finally_body {
            fx |= stmts_fx(fb);
        }
        Self {
            kind: StmtKind::Try {
                try_body,
                catch_local,
                catch_body,
                finally_body,
            },
            fx,
        }
    }

    #[must_use]
    pub fn suspend(kind: SuspendKind, value: Expr, result_local: LocalId, state_id: u32) -> Self {
        Self {
            kind: StmtKind::Suspend {
                kind,
                value,
                result_local,
                state_id,
            },
            fx: Effects::CALL | Effects::READ_MEM | Effects::WRITE_MEM | Effects::WRITE_LOCAL,
        }
    }

    #[must_use]
    pub fn throw_stmt(value: Expr) -> Self {
        let fx = Effects::CALL | value.fx;
        Self {
            kind: StmtKind::Throw {
                value,
                safepoint: None,
            },
            fx,
        }
    }
}

// ---- Build-time constant folding ----
