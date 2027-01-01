//! Direct Wasm32 AOT backend targeting NJVM-IR v2 + `njvm::wasm`.
//!
//! Compiles numeric / linear-memory JS/TS functions from a validated `AotModule`
//! into a standalone WebAssembly (`.wasm`) binary with zero external linker.

use std::collections::HashMap;
use std::fmt;

use njvm_ir::{
    BinaryOp, ConstVal, Export, ExportKind, Expr as NExpr, Function as NFunc, FunctionType, Global,
    GlobalType, Import, ImportKind, InitExpr, MemType, MemoryType, Module as NModule, Op,
    TargetLayout, Type, UnaryOp,
};

use crate::ir::{
    BinOp, ConstLit, Expr, ExprKind, FuncId, LabelId, LocalId, LogicalOp, PropKey, Stmt, StmtKind,
    StringId, UnOp,
};
use crate::lower::lower_source;
use crate::module::{AotFunction, AotModule, FunctionLowering};
use crate::opt::optimize_module;
use tachyon_frontend::{ParseGoal, SourceKind};

/// Errors produced by `Wasm32Backend`.
#[derive(Clone, Debug)]
pub enum WasmBackendError {
    Lower(String),
    Unsupported(String),
    Emit(String),
}

impl fmt::Display for WasmBackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lower(s) => write!(f, "lower error: {s}"),
            Self::Unsupported(s) => write!(f, "unsupported in wasm32 AOT: {s}"),
            Self::Emit(s) => write!(f, "njvm::wasm emit error: {s}"),
        }
    }
}

impl std::error::Error for WasmBackendError {}

/// Configuration for `Wasm32Backend`.
#[derive(Clone, Debug)]
pub struct Wasm32Config {
    /// Initial linear memory size in 64 KiB Wasm pages.
    pub initial_memory_pages: u32,
    /// Optional maximum linear memory size in 64 KiB Wasm pages.
    pub max_memory_pages: Option<u32>,
}

impl Default for Wasm32Config {
    fn default() -> Self {
        Self {
            initial_memory_pages: 32,
            max_memory_pages: Some(256),
        }
    }
}

/// Compile JS/TS source directly to a standalone Wasm32 binary via Tachyon AOT IR + `njvm::wasm`.
pub fn compile_source_to_wasm32(
    filename: &str,
    source: &str,
    source_kind: SourceKind,
    config: &Wasm32Config,
) -> Result<Vec<u8>, WasmBackendError> {
    let mut aot = lower_source(filename, source, source_kind, ParseGoal::Script)
        .map_err(|e| WasmBackendError::Lower(format!("{e:?}")))?;
    optimize_module(&mut aot);
    compile_module_to_wasm32(&aot, config)
}

/// Compile a validated `AotModule` into a standalone Wasm32 binary via `njvm::wasm`.
pub fn compile_module_to_wasm32(
    aot: &AotModule,
    config: &Wasm32Config,
) -> Result<Vec<u8>, WasmBackendError> {
    let mut nmod = NModule::default();
    nmod.target_layout = TargetLayout::wasm32();

    // Import 0: env.log(f64) -> f64 (for Math.log)
    let log_type_idx = nmod.types.len() as u32;
    nmod.types.push(FunctionType {
        params: vec![Type::F64],
        results: vec![Type::F64],
    });
    let log_import_idx = 0u32;
    nmod.imports.push(Import {
        module: "env".to_string(),
        name: "log".to_string(),
        kind: ImportKind::Function(log_type_idx),
    });

    // Export linear memory 0 as "memory"
    nmod.memories.push(MemoryType {
        min: config.initial_memory_pages,
        max: config.max_memory_pages,
        shared: false,
    });
    nmod.exports.push(Export {
        name: "memory".to_string(),
        kind: ExportKind::Memory,
        index: 0,
    });

    // Collect named globals referenced by GlobalGet / AssignGlobal
    let mut global_map: HashMap<StringId, u32> = HashMap::new();
    for func in &aot.functions {
        if let FunctionLowering::Compiled { body, .. } = &func.lowering {
            collect_globals_stmts(body, &mut global_map, &mut nmod);
        }
    }

    // Select compilable non-entry functions (named functions are exported by JS identifier).
    let mut func_idx_map: HashMap<FuncId, u32> = HashMap::new();
    let mut selected: Vec<&AotFunction> = Vec::new();
    for func in &aot.functions {
        if aot.entry_function == Some(func.id) {
            continue;
        }
        let wasm_idx = (nmod.imports.len() + selected.len()) as u32;
        func_idx_map.insert(func.id, wasm_idx);
        selected.push(func);
    }

    for func in &selected {
        let wasm_idx = func_idx_map[&func.id];
        let nfunc = lower_function(aot, func, log_import_idx, &func_idx_map, &global_map)?;
        nmod.functions.push(nfunc);
        if let Some(name) = func.name.as_deref() {
            if !name.is_empty() && !name.starts_with("__") {
                nmod.exports.push(Export {
                    name: name.to_string(),
                    kind: ExportKind::Function,
                    index: wasm_idx,
                });
            }
        }
    }

    njvm::wasm::emit(&nmod).map_err(WasmBackendError::Emit)
}

fn collect_globals_stmts(stmts: &[Stmt], map: &mut HashMap<StringId, u32>, nmod: &mut NModule) {
    for s in stmts {
        match &s.kind {
            StmtKind::AssignGlobal { name, value, .. } => {
                ensure_global(*name, map, nmod);
                collect_globals_expr(value, map, nmod);
            }
            StmtKind::AssignLocal { value, .. } | StmtKind::Expr(value) => {
                collect_globals_expr(value, map, nmod);
            }
            StmtKind::Return { value: Some(e) } => collect_globals_expr(e, map, nmod),
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_globals_expr(cond, map, nmod);
                collect_globals_stmts(then_body, map, nmod);
                if let Some(eb) = else_body {
                    collect_globals_stmts(eb, map, nmod);
                }
            }
            StmtKind::Loop {
                cond, update, body, ..
            } => {
                if let Some(c) = cond {
                    collect_globals_expr(c, map, nmod);
                }
                if let Some(u) = update {
                    collect_globals_stmts(u, map, nmod);
                }
                collect_globals_stmts(body, map, nmod);
            }
            StmtKind::Block { body, .. } => {
                collect_globals_stmts(body, map, nmod);
            }
            _ => {}
        }
    }
}

fn collect_globals_expr(expr: &Expr, map: &mut HashMap<StringId, u32>, nmod: &mut NModule) {
    match &expr.kind {
        ExprKind::GlobalGet { name } => ensure_global(*name, map, nmod),
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Logical { lhs, rhs, .. } => {
            collect_globals_expr(lhs, map, nmod);
            collect_globals_expr(rhs, map, nmod);
        }
        ExprKind::Unary { arg, .. } | ExprKind::Convert { arg, .. } => {
            collect_globals_expr(arg, map, nmod);
        }
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_globals_expr(cond, map, nmod);
            collect_globals_expr(then_expr, map, nmod);
            collect_globals_expr(else_expr, map, nmod);
        }
        ExprKind::CallDirect { args, .. } | ExprKind::CallDynamic { args, .. } => {
            for a in args {
                collect_globals_expr(a, map, nmod);
            }
        }
        _ => {}
    }
}

fn ensure_global(name: StringId, map: &mut HashMap<StringId, u32>, nmod: &mut NModule) {
    if !map.contains_key(&name) {
        let idx = nmod.globals.len() as u32;
        nmod.globals.push(Global {
            ty: GlobalType {
                ty: Type::F64,
                mutable: true,
            },
            init: InitExpr::Const(ConstVal::F64(0.0_f64.to_bits())),
        });
        map.insert(name, idx);
    }
}

struct FnCtx<'a> {
    aot: &'a AotModule,
    log_import_idx: u32,
    func_idx_map: &'a HashMap<FuncId, u32>,
    global_map: &'a HashMap<StringId, u32>,
    local_map: HashMap<LocalId, u32>,
    locals: Vec<Type>,
    next_label: u32,
    loop_labels: HashMap<Option<LabelId>, (u32, u32)>,
    current_loop: Option<(u32, u32)>,
    ops: Vec<Op>,
}

impl<'a> FnCtx<'a> {
    fn new_label(&mut self) -> u32 {
        let id = self.next_label;
        self.next_label += 1;
        id
    }

    fn alloc_local(&mut self, ty: Type, param_count: u32) -> u32 {
        let idx = param_count + self.locals.len() as u32;
        self.locals.push(ty);
        idx
    }

    fn local_idx(&self, id: LocalId) -> Result<u32, WasmBackendError> {
        self.local_map
            .get(&id)
            .copied()
            .ok_or_else(|| WasmBackendError::Unsupported(format!("unknown local {id:?}")))
    }

    fn str_of(&self, id: StringId) -> &str {
        self.aot
            .strings
            .get(id.0 as usize)
            .map(|s| s.as_str())
            .unwrap_or("")
    }

    fn lower_stmts(&mut self, stmts: &[Stmt], param_count: u32) -> Result<(), WasmBackendError> {
        for s in stmts {
            self.lower_stmt(s, param_count)?;
        }
        Ok(())
    }

    fn lower_stmt(&mut self, stmt: &Stmt, param_count: u32) -> Result<(), WasmBackendError> {
        match &stmt.kind {
            StmtKind::AssignLocal { local, value } => {
                let idx = self.local_idx(*local)?;
                let val = self.lower_expr_f64(value, param_count)?;
                self.ops.push(Op::LocalSet { idx, val });
                Ok(())
            }
            StmtKind::AssignGlobal { name, value, .. } => {
                let idx = self.global_map[name];
                let val = self.lower_expr_f64(value, param_count)?;
                self.ops.push(Op::GlobalSet { idx, val });
                Ok(())
            }
            StmtKind::Return { value } => {
                let val = match value {
                    Some(e) => self.lower_expr_f64(e, param_count)?,
                    None => f64_const(0.0),
                };
                self.ops.push(Op::Return { vals: vec![val] });
                Ok(())
            }
            StmtKind::Expr(e) => {
                if self.try_lower_intrinsic_stmt(e, param_count)? {
                    return Ok(());
                }
                let val = self.lower_expr_f64(e, param_count)?;
                let tmp = self.alloc_local(Type::F64, param_count);
                self.ops.push(Op::LocalSet { idx: tmp, val });
                Ok(())
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = self.lower_expr_bool(cond, param_count)?;
                let then_lbl = self.new_label();
                let else_lbl = self.new_label();
                let end_lbl = self.new_label();
                self.ops.push(Op::JmpIf {
                    cond: c,
                    target: then_lbl,
                });
                self.ops.push(Op::Jmp { target: else_lbl });
                self.ops.push(Op::Label {
                    id: then_lbl,
                    params: vec![],
                });
                self.lower_stmts(then_body, param_count)?;
                self.ops.push(Op::Jmp { target: end_lbl });
                self.ops.push(Op::Label {
                    id: else_lbl,
                    params: vec![],
                });
                if let Some(eb) = else_body {
                    self.lower_stmts(eb, param_count)?;
                }
                self.ops.push(Op::Jmp { target: end_lbl });
                self.ops.push(Op::Label {
                    id: end_lbl,
                    params: vec![],
                });
                Ok(())
            }
            StmtKind::Loop {
                label,
                cond,
                update,
                body,
                ..
            } => {
                let head = self.new_label();
                let body_lbl = self.new_label();
                let cont_lbl = if update.is_some() {
                    self.new_label()
                } else {
                    head
                };
                let exit = self.new_label();
                let prev = self.current_loop;
                self.current_loop = Some((cont_lbl, exit));
                if let Some(l) = label {
                    self.loop_labels.insert(Some(*l), (cont_lbl, exit));
                }
                self.ops.push(Op::Jmp { target: head });
                self.ops.push(Op::Label {
                    id: head,
                    params: vec![],
                });
                if let Some(c_expr) = cond {
                    let c = self.lower_expr_bool(c_expr, param_count)?;
                    self.ops.push(Op::JmpIf {
                        cond: c,
                        target: body_lbl,
                    });
                    self.ops.push(Op::Jmp { target: exit });
                    self.ops.push(Op::Label {
                        id: body_lbl,
                        params: vec![],
                    });
                }
                self.lower_stmts(body, param_count)?;
                if let Some(u_stmts) = update {
                    self.ops.push(Op::Jmp { target: cont_lbl });
                    self.ops.push(Op::Label {
                        id: cont_lbl,
                        params: vec![],
                    });
                    self.lower_stmts(u_stmts, param_count)?;
                }
                self.ops.push(Op::Jmp { target: head });
                self.ops.push(Op::Label {
                    id: exit,
                    params: vec![],
                });
                self.current_loop = prev;
                Ok(())
            }
            StmtKind::Block { body, .. } => self.lower_stmts(body, param_count),
            StmtKind::Break { label } => {
                let target = if let Some(l) = label {
                    self.loop_labels.get(&Some(*l)).map(|x| x.1)
                } else {
                    self.current_loop.map(|x| x.1)
                }
                .ok_or_else(|| WasmBackendError::Unsupported("break outside loop".into()))?;
                self.ops.push(Op::Jmp { target });
                Ok(())
            }
            StmtKind::Continue { label } => {
                let target = if let Some(l) = label {
                    self.loop_labels.get(&Some(*l)).map(|x| x.0)
                } else {
                    self.current_loop.map(|x| x.0)
                }
                .ok_or_else(|| WasmBackendError::Unsupported("continue outside loop".into()))?;
                self.ops.push(Op::Jmp { target });
                Ok(())
            }
            other => Err(WasmBackendError::Unsupported(format!("stmt {other:?}"))),
        }
    }

    fn try_lower_intrinsic_stmt(
        &mut self,
        expr: &Expr,
        param_count: u32,
    ) -> Result<bool, WasmBackendError> {
        if let ExprKind::CallDynamic { callee, args, .. } = &expr.kind {
            if let ExprKind::GlobalGet { name } = &callee.kind {
                let fn_name = self.str_of(*name);
                if fn_name == "__wasm_store_u16" && args.len() == 2 {
                    let ptr_f = self.lower_expr_f64(&args[0], param_count)?;
                    let val_f = self.lower_expr_f64(&args[1], param_count)?;
                    let ptr_i32 = NExpr::Convert {
                        from: Type::F64,
                        to: Type::I32,
                        val: Box::new(ptr_f),
                    };
                    let val_i32 = NExpr::Convert {
                        from: Type::F64,
                        to: Type::I32,
                        val: Box::new(val_f),
                    };
                    self.ops.push(Op::Store {
                        ty: MemType::U16,
                        ptr: ptr_i32,
                        val: val_i32,
                        offset: 0,
                        align: 1,
                    });
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    fn lower_expr_bool(
        &mut self,
        expr: &Expr,
        param_count: u32,
    ) -> Result<NExpr, WasmBackendError> {
        match &expr.kind {
            ExprKind::Binary { op, lhs, rhs, .. } if is_cmp_op(*op) => {
                let l = self.lower_expr_f64(lhs, param_count)?;
                let r = self.lower_expr_f64(rhs, param_count)?;
                let bop = match op {
                    BinOp::Eq | BinOp::JsEq | BinOp::JsStrictEq => BinaryOp::Eq,
                    BinOp::Ne => BinaryOp::Ne,
                    BinOp::Lt | BinOp::JsLt => BinaryOp::Lt,
                    BinOp::Le | BinOp::JsLe => BinaryOp::Le,
                    BinOp::Gt | BinOp::JsGt => BinaryOp::Gt,
                    BinOp::Ge | BinOp::JsGe => BinaryOp::Ge,
                    _ => unreachable!(),
                };
                Ok(NExpr::Binary {
                    op: bop,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                    ty: Type::F64,
                })
            }
            ExprKind::Unary {
                op: UnOp::Not, arg, ..
            } => {
                let b = self.lower_expr_bool(arg, param_count)?;
                Ok(NExpr::Binary {
                    op: BinaryOp::Eq,
                    lhs: Box::new(b),
                    rhs: Box::new(i32_const(0)),
                    ty: Type::I32,
                })
            }
            ExprKind::Logical { op, lhs, rhs } => {
                let res = self.alloc_local(Type::I32, param_count);
                let l = self.lower_expr_bool(lhs, param_count)?;
                let rhs_lbl = self.new_label();
                let short_lbl = self.new_label();
                let end_lbl = self.new_label();
                match op {
                    LogicalOp::And => {
                        self.ops.push(Op::JmpIf {
                            cond: l,
                            target: rhs_lbl,
                        });
                        self.ops.push(Op::Jmp { target: short_lbl });
                        self.ops.push(Op::Label {
                            id: short_lbl,
                            params: vec![],
                        });
                        self.ops.push(Op::LocalSet {
                            idx: res,
                            val: i32_const(0),
                        });
                        self.ops.push(Op::Jmp { target: end_lbl });
                        self.ops.push(Op::Label {
                            id: rhs_lbl,
                            params: vec![],
                        });
                        let r = self.lower_expr_bool(rhs, param_count)?;
                        self.ops.push(Op::LocalSet { idx: res, val: r });
                        self.ops.push(Op::Jmp { target: end_lbl });
                        self.ops.push(Op::Label {
                            id: end_lbl,
                            params: vec![],
                        });
                    }
                    LogicalOp::Or => {
                        self.ops.push(Op::JmpIf {
                            cond: l,
                            target: short_lbl,
                        });
                        self.ops.push(Op::Jmp { target: rhs_lbl });
                        self.ops.push(Op::Label {
                            id: short_lbl,
                            params: vec![],
                        });
                        self.ops.push(Op::LocalSet {
                            idx: res,
                            val: i32_const(1),
                        });
                        self.ops.push(Op::Jmp { target: end_lbl });
                        self.ops.push(Op::Label {
                            id: rhs_lbl,
                            params: vec![],
                        });
                        let r = self.lower_expr_bool(rhs, param_count)?;
                        self.ops.push(Op::LocalSet { idx: res, val: r });
                        self.ops.push(Op::Jmp { target: end_lbl });
                        self.ops.push(Op::Label {
                            id: end_lbl,
                            params: vec![],
                        });
                    }
                }
                Ok(NExpr::LocalGet(res))
            }
            _ => {
                let v = self.lower_expr_f64(expr, param_count)?;
                Ok(NExpr::Binary {
                    op: BinaryOp::Ne,
                    lhs: Box::new(v),
                    rhs: Box::new(f64_const(0.0)),
                    ty: Type::F64,
                })
            }
        }
    }

    fn lower_expr_f64(&mut self, expr: &Expr, param_count: u32) -> Result<NExpr, WasmBackendError> {
        match &expr.kind {
            ExprKind::Const(c) => Ok(match c {
                ConstLit::I32(i) => f64_const(*i as f64),
                ConstLit::U32(u) => f64_const(*u as f64),
                ConstLit::F64(f) => f64_const(*f),
                ConstLit::Bool(b) => f64_const(if *b { 1.0 } else { 0.0 }),
                ConstLit::Null | ConstLit::Undefined => f64_const(0.0),
                other => return Err(WasmBackendError::Unsupported(format!("const {other:?}"))),
            }),
            ExprKind::Local(id) => Ok(NExpr::LocalGet(self.local_idx(*id)?)),
            ExprKind::GlobalGet { name } => Ok(NExpr::GlobalGet(self.global_map[name])),
            ExprKind::PropGet { object, key, .. } => {
                if let ExprKind::GlobalGet { name } = &object.kind {
                    if self.str_of(*name) == "Math" {
                        if let PropKey::Named(prop) = key {
                            return match self.str_of(*prop) {
                                "LN2" => Ok(f64_const(std::f64::consts::LN_2)),
                                "PI" => Ok(f64_const(std::f64::consts::PI)),
                                "E" => Ok(f64_const(std::f64::consts::E)),
                                other => {
                                    Err(WasmBackendError::Unsupported(format!("Math.{other}")))
                                }
                            };
                        }
                    }
                }
                Err(WasmBackendError::Unsupported(format!("PropGet {expr:?}")))
            }
            ExprKind::Convert { arg, .. } => self.lower_expr_f64(arg, param_count),
            ExprKind::Unary { op, arg, .. } => {
                let v = self.lower_expr_f64(arg, param_count)?;
                match op {
                    UnOp::Neg => Ok(NExpr::Unary {
                        op: UnaryOp::Neg,
                        val: Box::new(v),
                        ty: Type::F64,
                    }),
                    UnOp::Abs => Ok(NExpr::Unary {
                        op: UnaryOp::Abs,
                        val: Box::new(v),
                        ty: Type::F64,
                    }),
                    UnOp::Floor => Ok(NExpr::Unary {
                        op: UnaryOp::Floor,
                        val: Box::new(v),
                        ty: Type::F64,
                    }),
                    UnOp::Ceil => Ok(NExpr::Unary {
                        op: UnaryOp::Ceil,
                        val: Box::new(v),
                        ty: Type::F64,
                    }),
                    UnOp::Trunc => Ok(NExpr::Unary {
                        op: UnaryOp::Trunc,
                        val: Box::new(v),
                        ty: Type::F64,
                    }),
                    UnOp::Sqrt => Ok(NExpr::Unary {
                        op: UnaryOp::Sqrt,
                        val: Box::new(v),
                        ty: Type::F64,
                    }),
                    UnOp::JsToNumber => Ok(v),
                    UnOp::JsTruthy => {
                        let b = self.lower_expr_bool(arg, param_count)?;
                        Ok(NExpr::Convert {
                            from: Type::I32,
                            to: Type::F64,
                            val: Box::new(b),
                        })
                    }
                    UnOp::Not => {
                        let b = self.lower_expr_bool(arg, param_count)?;
                        let inv = NExpr::Binary {
                            op: BinaryOp::Eq,
                            lhs: Box::new(b),
                            rhs: Box::new(i32_const(0)),
                            ty: Type::I32,
                        };
                        Ok(NExpr::Convert {
                            from: Type::I32,
                            to: Type::F64,
                            val: Box::new(inv),
                        })
                    }
                    other => Err(WasmBackendError::Unsupported(format!("unary {other:?}"))),
                }
            }
            ExprKind::Binary { op, lhs, rhs, .. } => {
                if is_cmp_op(*op) {
                    let b = self.lower_expr_bool(expr, param_count)?;
                    return Ok(NExpr::Convert {
                        from: Type::I32,
                        to: Type::F64,
                        val: Box::new(b),
                    });
                }
                let l = self.lower_expr_f64(lhs, param_count)?;
                let r = self.lower_expr_f64(rhs, param_count)?;
                match op {
                    BinOp::Add | BinOp::JsAdd => Ok(f64_bin(BinaryOp::Add, l, r)),
                    BinOp::Sub => Ok(f64_bin(BinaryOp::Sub, l, r)),
                    BinOp::Mul => Ok(f64_bin(BinaryOp::Mul, l, r)),
                    BinOp::Div => Ok(f64_bin(BinaryOp::Div, l, r)),
                    BinOp::Rem => {
                        let a_loc = self.alloc_local(Type::F64, param_count);
                        let b_loc = self.alloc_local(Type::F64, param_count);
                        self.ops.push(Op::LocalSet { idx: a_loc, val: l });
                        self.ops.push(Op::LocalSet { idx: b_loc, val: r });
                        let q = f64_bin(
                            BinaryOp::Div,
                            NExpr::LocalGet(a_loc),
                            NExpr::LocalGet(b_loc),
                        );
                        let tq = NExpr::Unary {
                            op: UnaryOp::Trunc,
                            val: Box::new(q),
                            ty: Type::F64,
                        };
                        Ok(f64_bin(
                            BinaryOp::Sub,
                            NExpr::LocalGet(a_loc),
                            f64_bin(BinaryOp::Mul, tq, NExpr::LocalGet(b_loc)),
                        ))
                    }
                    other => Err(WasmBackendError::Unsupported(format!("binary {other:?}"))),
                }
            }
            ExprKind::Select {
                cond,
                then_expr,
                else_expr,
            } => {
                let c = self.lower_expr_bool(cond, param_count)?;
                let t = self.lower_expr_f64(then_expr, param_count)?;
                let e = self.lower_expr_f64(else_expr, param_count)?;
                Ok(NExpr::Select {
                    cond: Box::new(c),
                    then_val: Box::new(t),
                    else_val: Box::new(e),
                })
            }
            ExprKind::Logical { .. } => {
                let b = self.lower_expr_bool(expr, param_count)?;
                Ok(NExpr::Convert {
                    from: Type::I32,
                    to: Type::F64,
                    val: Box::new(b),
                })
            }
            ExprKind::CallDirect { func, args, .. } => {
                let target = self.func_idx_map.get(func).copied().ok_or_else(|| {
                    WasmBackendError::Unsupported(format!("unknown func {func:?}"))
                })?;
                let mut nargs = Vec::with_capacity(args.len());
                for a in args {
                    nargs.push(self.lower_expr_f64(a, param_count)?);
                }
                Ok(NExpr::Call {
                    func_idx: target,
                    args: nargs,
                })
            }
            ExprKind::CallDynamic {
                callee,
                args,
                known_callee,
                ..
            } => {
                if let Some(fid) = known_callee {
                    let target = self.func_idx_map.get(fid).copied().ok_or_else(|| {
                        WasmBackendError::Unsupported(format!("unknown func {fid:?}"))
                    })?;
                    let mut nargs = Vec::with_capacity(args.len());
                    for a in args {
                        nargs.push(self.lower_expr_f64(a, param_count)?);
                    }
                    return Ok(NExpr::Call {
                        func_idx: target,
                        args: nargs,
                    });
                }
                if let ExprKind::PropGet { object, key, .. } = &callee.kind {
                    if let ExprKind::GlobalGet { name } = &object.kind {
                        if self.str_of(*name) == "Math" {
                            if let PropKey::Named(prop) = key {
                                let method = self.str_of(*prop).to_string();
                                return self.lower_math_call(&method, args, param_count);
                            }
                        }
                    }
                }
                Err(WasmBackendError::Unsupported(format!(
                    "CallDynamic {callee:?}"
                )))
            }
            other => Err(WasmBackendError::Unsupported(format!("expr {other:?}"))),
        }
    }

    fn lower_math_call(
        &mut self,
        method: &str,
        args: &[Expr],
        param_count: u32,
    ) -> Result<NExpr, WasmBackendError> {
        match (method, args.len()) {
            ("sqrt", 1) => Ok(NExpr::Unary {
                op: UnaryOp::Sqrt,
                val: Box::new(self.lower_expr_f64(&args[0], param_count)?),
                ty: Type::F64,
            }),
            ("abs", 1) => Ok(NExpr::Unary {
                op: UnaryOp::Abs,
                val: Box::new(self.lower_expr_f64(&args[0], param_count)?),
                ty: Type::F64,
            }),
            ("floor", 1) => Ok(NExpr::Unary {
                op: UnaryOp::Floor,
                val: Box::new(self.lower_expr_f64(&args[0], param_count)?),
                ty: Type::F64,
            }),
            ("ceil", 1) => Ok(NExpr::Unary {
                op: UnaryOp::Ceil,
                val: Box::new(self.lower_expr_f64(&args[0], param_count)?),
                ty: Type::F64,
            }),
            ("max", 2) => Ok(f64_bin(
                BinaryOp::Max,
                self.lower_expr_f64(&args[0], param_count)?,
                self.lower_expr_f64(&args[1], param_count)?,
            )),
            ("min", 2) => Ok(f64_bin(
                BinaryOp::Min,
                self.lower_expr_f64(&args[0], param_count)?,
                self.lower_expr_f64(&args[1], param_count)?,
            )),
            ("log", 1) => Ok(NExpr::Call {
                func_idx: self.log_import_idx,
                args: vec![self.lower_expr_f64(&args[0], param_count)?],
            }),
            _ => Err(WasmBackendError::Unsupported(format!(
                "Math.{method}/{}",
                args.len()
            ))),
        }
    }
}

fn lower_function(
    aot: &AotModule,
    func: &AotFunction,
    log_import_idx: u32,
    func_idx_map: &HashMap<FuncId, u32>,
    global_map: &HashMap<StringId, u32>,
) -> Result<NFunc, WasmBackendError> {
    let body = match &func.lowering {
        FunctionLowering::Compiled { body, .. } => body,
        FunctionLowering::Fallback { reason } => {
            return Err(WasmBackendError::Unsupported(format!(
                "fallback function: {reason}"
            )));
        }
    };
    let param_count = func.params.len() as u32;
    let params = vec![Type::F64; func.params.len()];
    let mut local_map = HashMap::new();
    for (i, p) in func.params.iter().enumerate() {
        local_map.insert(*p, i as u32);
    }
    let mut locals = Vec::new();
    for decl in &func.locals {
        if !local_map.contains_key(&decl.id) {
            let idx = param_count + locals.len() as u32;
            local_map.insert(decl.id, idx);
            locals.push(Type::F64);
        }
    }

    let mut ctx = FnCtx {
        aot,
        log_import_idx,
        func_idx_map,
        global_map,
        local_map,
        locals,
        next_label: 1,
        loop_labels: HashMap::new(),
        current_loop: None,
        ops: vec![Op::Label {
            id: 0,
            params: vec![],
        }],
    };

    ctx.lower_stmts(body, param_count)?;
    if !matches!(ctx.ops.last(), Some(Op::Return { .. })) {
        ctx.ops.push(Op::Return {
            vals: vec![f64_const(0.0)],
        });
    }

    Ok(NFunc {
        params,
        results: vec![Type::F64],
        locals: ctx.locals,
        body: ctx.ops,
    })
}

fn is_cmp_op(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Eq
            | BinOp::JsEq
            | BinOp::JsStrictEq
            | BinOp::Ne
            | BinOp::Lt
            | BinOp::JsLt
            | BinOp::Le
            | BinOp::JsLe
            | BinOp::Gt
            | BinOp::JsGt
            | BinOp::Ge
            | BinOp::JsGe
    )
}

fn f64_const(v: f64) -> NExpr {
    NExpr::Const {
        ty: Type::F64,
        val: ConstVal::F64(v.to_bits()),
    }
}

fn i32_const(v: i32) -> NExpr {
    NExpr::Const {
        ty: Type::I32,
        val: ConstVal::I32(v),
    }
}

fn f64_bin(op: BinaryOp, lhs: NExpr, rhs: NExpr) -> NExpr {
    NExpr::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        ty: Type::F64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_valid_wasm32_for_mandelbrot_kernel() {
        let src = r#"
var KEEP = 256;
var viewWidth = 0;
var viewHeight = 0;
var viewCx = 0;
var viewCy = 0;
var viewScale = 0;
var viewMaxIter = 0;
var viewFirstStep = 0;
var totalIterations = 0;

function setView(width, height, cx, cy, span, maxIter, firstStep) {
  viewWidth = width;
  viewHeight = height;
  viewCx = cx;
  viewCy = cy;
  viewScale = span / width;
  viewMaxIter = maxIter;
  viewFirstStep = firstStep;
  totalIterations = 0;
  return 0;
}

function getIterations() {
  return totalIterations;
}

function shade(n, m) {
  var smooth = n + 1 - Math.log(Math.log(m) / 2) / Math.LN2;
  var f = (Math.sqrt(Math.max(0, smooth)) * 0.45) % 1;
  return 1 + Math.floor((1 - Math.abs(2 * f - 1)) * 254);
}

function renderBand(step, y0, rows) {
  var w = viewWidth;
  var h = viewHeight;
  var maxIter = viewMaxIter;
  var scale = viewScale;
  var coarse = step * 2;
  var ptr = 0;
  var y = y0;
  while (y < y0 + rows && y < h) {
    var ci = viewCy + (y - h / 2) * scale;
    var oldRow = step < viewFirstStep && y % coarse === 0;
    var x = 0;
    while (x < w) {
      if (oldRow && x % coarse === 0) {
        __wasm_store_u16(ptr, KEEP);
      } else {
        var cr = viewCx + (x - w / 2) * scale;
        var zr = 0;
        var zi = 0;
        var zr2 = 0;
        var zi2 = 0;
        var n = 0;
        while (n < maxIter && zr2 + zi2 <= 256) {
          zi = 2 * zr * zi + ci;
          zr = zr2 - zi2 + cr;
          zr2 = zr * zr;
          zi2 = zi * zi;
          n = n + 1;
        }
        totalIterations = totalIterations + n;
        var c = n === maxIter ? 0 : shade(n, zr2 + zi2);
        __wasm_store_u16(ptr, c);
      }
      ptr = ptr + 2;
      x = x + step;
    }
    y = y + step;
  }
  return ptr / 2;
}
"#;
        let bytes = compile_source_to_wasm32(
            "mandelbrot.js",
            src,
            SourceKind::JavaScript,
            &Wasm32Config::default(),
        )
        .expect("wasm32 emit should succeed");
        assert_eq!(&bytes[..4], b"\0asm");
        assert!(bytes.len() > 100);
    }
}
