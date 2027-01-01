//! Lowering from tsrs AST + `TachyonMetadata` into `AotModule`.
//!
//! Functions using features not yet supported by AOT (async, generators, `with`,
//! direct `eval`, complex destructuring, etc.) are cleanly marked
//! `FunctionLowering::Fallback` so the runtime dispatches them to the interpreter
//! while sibling functions remain AOT-compiled.

mod expr;
mod helpers;
mod multi;
mod stmt;

pub use multi::{
    ModuleGraph, ModuleInput, MultiModuleMetadata, lower_modules, lower_modules_direct,
    topo_sort_modules,
};

use std::collections::HashMap;

use tachyon_frontend::syntax::{BindingPattern, BindingPatternKind, Function, Program, Statement};
use tachyon_frontend::{
    BindingMetadata, ConstValue, Diagnostic, ParseGoal, SourceKind, TachyonMetadata, TsTypeHint,
    TypedArrayKind,
};

use crate::ir::{Expr, ExprKind, FuncId, LabelId, LocalId, PropKey, Stmt, StmtKind, ValType};
use crate::module::{
    AotFunction, AotModule, FallbackReason, FunctionLowering, LocalDecl, UpvalueDecl,
};
use crate::rooting;

use helpers::{
    binding_val_type, coerce_expr, collect_referenced_globals_stmts, primitive_to_val_type,
    ts_hint_to_val_type,
};

/// Parse, analyze via `tachyon-frontend` in a single pass (zero erasure, zero re-parse),
/// lower to AOT IR, and run safepoint rooting.
pub fn lower_source(
    filename: &str,
    source: &str,
    kind: SourceKind,
    goal: ParseGoal,
) -> Result<AotModule, Diagnostic> {
    Ok(lower_direct(filename, source, kind, goal)?.1)
}

use std::borrow::Cow;

/// Single-pass lowering returning both `TachyonMetadata` (including struct layouts and GPU
/// kernel specs) and the lowered `AotModule` without emitting JS or re-parsing.
pub fn lower_direct(
    filename: &str,
    source: &str,
    kind: SourceKind,
    goal: ParseGoal,
) -> Result<(TachyonMetadata, AotModule), Diagnostic> {
    tachyon_frontend::with_direct_program(filename, source, kind, goal, |view, metadata| {
        let mut l = ModuleLowerer::new(metadata);
        let entry = l.lower_top_level(
            view.function_headers(),
            |i| Cow::Owned(view.function_at(i)),
            view.non_functions().map(Cow::Owned),
        );
        finish(l, entry)
    })
}

#[allow(dead_code)]
pub(crate) fn lower_with_source<'s>(
    filename: &str,
    source: &'s str,
    kind: SourceKind,
    goal: ParseGoal,
) -> Result<(Cow<'s, str>, AotModule), Diagnostic> {
    let (metadata, module) = lower_direct(filename, source, kind, goal)?;
    let needs_fallback = module.functions.iter().any(|f| !f.is_compiled())
        || !metadata.struct_layouts.is_empty()
        || !metadata.gpu_kernels.is_empty()
        || !metadata.gpu_shared_vars.is_empty()
        || source.contains("tachyon:unsafe")
        || source.contains("tachyon:gpu");
    let code = if needs_fallback {
        Cow::Owned(tachyon_frontend::lower(filename, source, kind, goal)?.code)
    } else {
        Cow::Borrowed(source)
    };
    Ok((code, module))
}

/// Lower an already-parsed tsrs `Program` and its `TachyonMetadata` into an `AotModule`.
#[must_use]
pub fn lower_program(program: &Program, metadata: &TachyonMetadata) -> AotModule {
    let mut lowerer = ModuleLowerer::new(metadata);
    let headers = program
        .body
        .iter()
        .enumerate()
        .filter_map(|(i, s)| match s {
            Statement::FunctionDeclaration(f) => Some((i, f.id.as_ref()?.name.as_str(), f.span)),
            _ => None,
        });
    let entry_id = lowerer.lower_top_level(
        headers,
        |i| match &program.body[i] {
            Statement::FunctionDeclaration(f) => Cow::Borrowed(f.as_ref()),
            _ => unreachable!(),
        },
        program
            .body
            .iter()
            .filter(|s| !matches!(s, Statement::FunctionDeclaration(_)))
            .map(Cow::Borrowed),
    );
    finish(lowerer, entry_id)
}
fn finish(mut lowerer: ModuleLowerer<'_>, entry_id: FuncId) -> AotModule {
    lowerer.module.entry_function = Some(entry_id);
    propagate_fallback_closure_targets(&mut lowerer.module);
    crate::opt::optimize_module(&mut lowerer.module);
    rooting::analyze_module(&mut lowerer.module);
    lowerer.module
}

/// A compiled function may only build closures over functions that have a C
/// entry point. When it closes over a fallback function, demote it to
/// `Fallback` so the interpreter runs it (the hybrid path re-enters compiled
/// named functions through the AOT bindings). Repeat to a fixpoint since a
/// demoted function can demote its own callers.
fn propagate_fallback_closure_targets(module: &mut AotModule) {
    loop {
        let mut demote = Vec::new();
        for func in &module.functions {
            let FunctionLowering::Compiled { body, .. } = &func.lowering else {
                continue;
            };
            let mut targets = Vec::new();
            collect_closure_targets_stmts(body, &mut targets);
            for target in targets {
                let is_compiled = module
                    .functions
                    .get(target.0 as usize)
                    .is_some_and(AotFunction::is_compiled);
                if !is_compiled {
                    demote.push(func.id);
                    break;
                }
            }
        }
        if demote.is_empty() {
            return;
        }
        for id in demote {
            let func = &mut module.functions[id.0 as usize];
            func.lowering = FunctionLowering::Fallback {
                reason: FallbackReason::ClosureOverFallback,
            };
        }
    }
}

fn collect_closure_targets_stmts(stmts: &[Stmt], out: &mut Vec<FuncId>) {
    for stmt in stmts {
        collect_closure_targets_stmt(stmt, out);
    }
}

fn collect_closure_targets_stmt(stmt: &Stmt, out: &mut Vec<FuncId>) {
    match &stmt.kind {
        StmtKind::Expr(expr)
        | StmtKind::AssignLocal { value: expr, .. }
        | StmtKind::AssignGlobal { value: expr, .. }
        | StmtKind::AssignUpvalue { value: expr, .. }
        | StmtKind::Return { value: Some(expr) }
        | StmtKind::Throw { value: expr, .. } => collect_closure_targets_expr(expr, out),
        StmtKind::SoaSet { index, value, .. } => {
            collect_closure_targets_expr(index, out);
            collect_closure_targets_expr(value, out);
        }
        StmtKind::PropSet {
            object, key, value, ..
        } => {
            collect_closure_targets_expr(object, out);
            if let PropKey::Computed(k) = key {
                collect_closure_targets_expr(k, out);
            }
            collect_closure_targets_expr(value, out);
        }
        StmtKind::ElemSet {
            container,
            index,
            value,
            ..
        } => {
            collect_closure_targets_expr(container, out);
            collect_closure_targets_expr(index, out);
            collect_closure_targets_expr(value, out);
        }
        StmtKind::Block { body, .. } => collect_closure_targets_stmts(body, out),
        StmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            collect_closure_targets_expr(cond, out);
            collect_closure_targets_stmts(then_body, out);
            if let Some(else_body) = else_body {
                collect_closure_targets_stmts(else_body, out);
            }
        }
        StmtKind::Loop {
            cond, update, body, ..
        } => {
            if let Some(cond) = cond {
                collect_closure_targets_expr(cond, out);
            }
            if let Some(update) = update {
                collect_closure_targets_stmts(update, out);
            }
            collect_closure_targets_stmts(body, out);
        }
        StmtKind::Switch {
            subject,
            cases,
            default_body,
            ..
        } => {
            collect_closure_targets_expr(subject, out);
            for case in cases {
                collect_closure_targets_expr(&case.test, out);
                collect_closure_targets_stmts(&case.body, out);
            }
            if let Some(default_body) = default_body {
                collect_closure_targets_stmts(default_body, out);
            }
        }
        StmtKind::Try {
            try_body,
            catch_body,
            finally_body,
            ..
        } => {
            collect_closure_targets_stmts(try_body, out);
            if let Some(catch_body) = catch_body {
                collect_closure_targets_stmts(catch_body, out);
            }
            if let Some(finally_body) = finally_body {
                collect_closure_targets_stmts(finally_body, out);
            }
        }
        StmtKind::Suspend { value, .. } => collect_closure_targets_expr(value, out),
        StmtKind::Break { .. } | StmtKind::Continue { .. } | StmtKind::Return { value: None } => {}
    }
}

fn collect_closure_targets_expr(expr: &Expr, out: &mut Vec<FuncId>) {
    match &expr.kind {
        ExprKind::Const(_)
        | ExprKind::Local(_)
        | ExprKind::GlobalGet { .. }
        | ExprKind::UpvalueGet { .. }
        | ExprKind::This => {}
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_closure_targets_expr(lhs, out);
            collect_closure_targets_expr(rhs, out);
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Convert { arg, .. }
        | ExprKind::NewTypedArray { arg, .. }
        | ExprKind::LenGet { container: arg } => collect_closure_targets_expr(arg, out),
        ExprKind::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_closure_targets_expr(cond, out);
            collect_closure_targets_expr(then_expr, out);
            collect_closure_targets_expr(else_expr, out);
        }
        ExprKind::Logical { lhs, rhs, .. } => {
            collect_closure_targets_expr(lhs, out);
            collect_closure_targets_expr(rhs, out);
        }
        ExprKind::NewObj { values, .. } => {
            for v in values {
                collect_closure_targets_expr(v, out);
            }
        }
        ExprKind::NewArray { elements, .. } => {
            for e in elements {
                collect_closure_targets_expr(e, out);
            }
        }
        ExprKind::PropGet { object, key, .. } => {
            collect_closure_targets_expr(object, out);
            if let PropKey::Computed(k) = key {
                collect_closure_targets_expr(k, out);
            }
        }
        ExprKind::ElemGet {
            container, index, ..
        } => {
            collect_closure_targets_expr(container, out);
            collect_closure_targets_expr(index, out);
        }
        ExprKind::CallDirect { args, .. } | ExprKind::CallAbi { args, .. } => {
            for a in args {
                collect_closure_targets_expr(a, out);
            }
        }
        ExprKind::CallDynamic {
            callee,
            this_arg,
            args,
            ..
        } => {
            collect_closure_targets_expr(callee, out);
            if let Some(t) = this_arg {
                collect_closure_targets_expr(t, out);
            }
            for a in args {
                collect_closure_targets_expr(a, out);
            }
        }
        ExprKind::MakeClosure { func, captures, .. } => {
            out.push(*func);
            for c in captures {
                collect_closure_targets_expr(c, out);
            }
        }
        ExprKind::ArrayHoCall {
            array,
            callback,
            captures,
            init,
            ..
        } => {
            out.push(*callback);
            collect_closure_targets_expr(array, out);
            for c in captures {
                collect_closure_targets_expr(c, out);
            }
            if let Some(i) = init {
                collect_closure_targets_expr(i, out);
            }
        }
        ExprKind::ArrayPush1 { array, value, .. } => {
            collect_closure_targets_expr(array, out);
            collect_closure_targets_expr(value, out);
        }
        ExprKind::StrCharCodeAt { string, index, .. } => {
            collect_closure_targets_expr(string, out);
            collect_closure_targets_expr(index, out);
        }
        ExprKind::ArrayFilterMapReduce {
            array,
            filter_cb,
            filter_caps,
            map_cb,
            map_caps,
            reduce_cb,
            reduce_caps,
            init,
            ..
        } => {
            out.push(*filter_cb);
            out.push(*map_cb);
            out.push(*reduce_cb);
            collect_closure_targets_expr(array, out);
            for c in filter_caps
                .iter()
                .chain(map_caps.iter())
                .chain(reduce_caps.iter())
            {
                collect_closure_targets_expr(c, out);
            }
            collect_closure_targets_expr(init, out);
        }
        ExprKind::ArrayFilterLen {
            array,
            filter_cb,
            filter_caps,
            ..
        } => {
            out.push(*filter_cb);
            collect_closure_targets_expr(array, out);
            for c in filter_caps {
                collect_closure_targets_expr(c, out);
            }
        }
        ExprKind::RawMemLoad { ptr, offset, .. } => {
            collect_closure_targets_expr(ptr, out);
            collect_closure_targets_expr(offset, out);
        }
        ExprKind::RawMemStore {
            ptr, offset, value, ..
        } => {
            collect_closure_targets_expr(ptr, out);
            collect_closure_targets_expr(offset, out);
            collect_closure_targets_expr(value, out);
        }
        ExprKind::NumStrLen { value, .. } => collect_closure_targets_expr(value, out),
        ExprKind::NumStrCharCodeAt { value, index, .. } => {
            collect_closure_targets_expr(value, out);
            collect_closure_targets_expr(index, out);
        }
        ExprKind::SoaPush { fields, .. } => {
            for f in fields {
                collect_closure_targets_expr(f, out);
            }
        }
        ExprKind::SoaGet { index, .. } => collect_closure_targets_expr(index, out),
        ExprKind::SoaReset { .. } | ExprKind::SoaLen { .. } => {}
    }
}

struct BindingIndex<'a> {
    bindings: &'a [BindingMetadata],
    // Frontend symbol IDs are dense. External callers of lower_program may
    // supply sparse IDs, so retain the original lookup in that case.
    sparse: Option<HashMap<u32, &'a BindingMetadata>>,
    names: std::cell::OnceCell<NameIndex<'a>>,
}
struct NameIndex<'a> {
    by_name_span: HashMap<(&'a str, u32, u32), &'a BindingMetadata>,
    by_name_unique: HashMap<&'a str, Option<&'a BindingMetadata>>,
}

impl<'a> BindingIndex<'a> {
    fn build(metadata: &'a TachyonMetadata) -> Self {
        let bindings = &metadata.bindings;
        let sparse = (!bindings
            .iter()
            .enumerate()
            .all(|(i, b)| i == b.symbol_id as usize))
        .then(|| bindings.iter().map(|b| (b.symbol_id, b)).collect());
        Self {
            bindings,
            sparse,
            names: Default::default(),
        }
    }
    fn names(&self) -> &NameIndex<'a> {
        self.names.get_or_init(|| {
            let metadata = self;
            let mut by_name_span = HashMap::with_capacity(metadata.bindings.len());
            let mut by_name_unique: HashMap<&'a str, Option<&'a BindingMetadata>> = HashMap::new();
            for b in metadata.bindings {
                by_name_span.insert((b.name.as_str(), b.span.start, b.span.end), b);
                by_name_unique
                    .entry(b.name.as_str())
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some(b));
            }
            NameIndex {
                by_name_span,
                by_name_unique,
            }
        })
    }

    fn lookup(
        &self,
        name: &str,
        span: tachyon_frontend::syntax::Span,
        sym_id: Option<u32>,
    ) -> Option<&'a BindingMetadata> {
        if let Some(id) = sym_id
            && let Some(b) = match &self.sparse {
                Some(index) => index.get(&id).copied(),
                None => self.bindings.get(id as usize),
            }
        {
            return Some(b);
        }
        if let Some(b) = self.names().by_name_span.get(&(name, span.start, span.end)) {
            return Some(*b);
        }
        self.names().by_name_unique.get(name).and_then(|opt| *opt)
    }
}

#[derive(Clone)]
pub(super) struct OuterScope {
    locals: HashMap<String, (LocalId, ValType)>,
}

pub(super) struct ModuleLowerer<'a> {
    returns: HashMap<(u32, u32), ValType>,
    bindings: BindingIndex<'a>,
    module: AotModule,
    named_funcs: HashMap<String, (FuncId, ValType)>,
    pub(super) imported_consts: HashMap<String, ConstValue>,
    pub(super) imported_slots: HashMap<String, crate::ir::StringId>,
    pub(super) module_slot_renames: HashMap<String, crate::ir::StringId>,
    pub(super) static_imports: std::collections::HashSet<String>,
    pub(super) pre_hoisted_funcs: HashMap<String, FuncId>,
}

impl<'a> ModuleLowerer<'a> {
    fn new(metadata: &'a TachyonMetadata) -> Self {
        Self::new_with_module(metadata, AotModule::new())
    }

    pub(super) fn new_with_module(metadata: &'a TachyonMetadata, module: AotModule) -> Self {
        Self {
            returns: metadata
                .functions
                .iter()
                .filter_map(|f| {
                    let span = metadata.nodes.get(f.node_id.0 as usize)?.span;
                    Some((
                        (span.start, span.end),
                        f.return_type.as_ref().map_or_else(
                            || primitive_to_val_type(f.inferred_return_type),
                            ts_hint_to_val_type,
                        ),
                    ))
                })
                .collect(),
            bindings: BindingIndex::build(metadata),
            module,
            named_funcs: HashMap::new(),
            imported_consts: HashMap::new(),
            imported_slots: HashMap::new(),
            module_slot_renames: HashMap::new(),
            static_imports: std::collections::HashSet::new(),
            pre_hoisted_funcs: HashMap::new(),
        }
    }

    pub(super) fn is_static_import(&self, specifier: &str) -> bool {
        self.static_imports.contains(specifier)
    }

    pub(super) fn global_sid(&mut self, name: &str) -> crate::ir::StringId {
        if let Some(&sid) = self.imported_slots.get(name) {
            return sid;
        }
        if let Some(&sid) = self.module_slot_renames.get(name) {
            return sid;
        }
        self.module.intern_string(name)
    }

    pub(super) fn alloc_func_slot(&mut self, name: Option<String>, return_type: ValType) -> FuncId {
        let id = FuncId(self.module.functions.len() as u32);
        self.module.functions.push(AotFunction {
            id,
            name,
            params: Vec::new(),
            locals: Vec::new(),
            upvalues: Vec::new(),
            soa_arrays: Vec::new(),
            return_type,
            coroutine: crate::module::CoroutineKind::None,
            lowering: FunctionLowering::Compiled {
                body: Vec::new(),
                safepoints: Vec::new(),
            },
        });
        id
    }

    fn lower_top_level<'p>(
        &mut self,
        headers: impl Iterator<Item = (usize, &'p str, tachyon_frontend::syntax::Span)>,
        function: impl Fn(usize) -> Cow<'p, Function>,
        statements: impl Iterator<Item = Cow<'p, Statement>>,
    ) -> FuncId {
        let entry_id = self.alloc_func_slot(Some("<entry>".to_owned()), ValType::JsVal);
        let mut hoisted = Vec::new();
        for (i, name, span) in headers {
            let ty = self.infer_func_return_type(span);
            let fid = self.alloc_func_slot(Some(name.to_owned()), ty);
            self.named_funcs.insert(name.to_owned(), (fid, ty));
            hoisted.push((fid, i, name));
        }
        for &(fid, i, name) in &hoisted {
            self.lower_function_into(fid, &function(i), &[]);
            let actual_ret = self.module.functions[fid.0 as usize].return_type;
            self.named_funcs.insert(name.to_owned(), (fid, actual_ret));
        }
        let mut shared_globals = std::collections::HashSet::new();
        for f in self.module.functions.iter().skip(1) {
            if let FunctionLowering::Compiled { body, .. } = &f.lowering {
                collect_referenced_globals_stmts(body, &self.module.strings, &mut shared_globals);
            }
        }

        let mut fn_ctx = FnLowerer::new(entry_id, ValType::JsVal, Vec::new());
        fn_ctx.shared_globals = shared_globals;
        let mut body = Vec::new();
        let mut fallback: Option<FallbackReason> = None;

        // A top-level function declaration is a property of the global object
        // in a script, and the lowered function bodies read it through
        // `GlobalGet`. Assign the closure to the global so `add.bind(..)` or
        // passing `add` as a value sees the function.
        for (fid, _, name) in hoisted {
            let sid = self.module.intern_string(name);
            body.push(Stmt::assign_global(
                sid,
                Expr::make_closure(fid, Vec::new()),
            ));
        }

        for stmt in statements {
            match fn_ctx.lower_stmt(self, &stmt) {
                Ok(mut stmts) => body.append(&mut stmts),
                Err(reason) => {
                    fallback = Some(reason);
                    break;
                }
            }
        }

        let entry_fn = &mut self.module.functions[entry_id.0 as usize];
        entry_fn.params = fn_ctx.params;
        entry_fn.locals = fn_ctx.locals;
        entry_fn.upvalues = fn_ctx.upvalues;
        entry_fn.lowering = match fallback {
            Some(reason) => FunctionLowering::Fallback { reason },
            None => FunctionLowering::Compiled {
                body,
                safepoints: Vec::new(),
            },
        };

        entry_id
    }

    pub(super) fn infer_func_return_type(&self, span: tachyon_frontend::syntax::Span) -> ValType {
        self.returns
            .get(&(span.start, span.end))
            .copied()
            .unwrap_or(ValType::JsVal)
    }

    pub(super) fn lower_function_into(
        &mut self,
        func_id: FuncId,
        func: &Function,
        outer_scopes: &[OuterScope],
    ) -> Vec<(String, ValType)> {
        let coro_kind = match (func.r#async, func.generator) {
            (false, false) => crate::module::CoroutineKind::None,
            (false, true) => crate::module::CoroutineKind::Generator,
            (true, false) => crate::module::CoroutineKind::Async,
            (true, true) => crate::module::CoroutineKind::AsyncGenerator,
        };
        if coro_kind.is_coroutine() {
            // Coroutine functions always return JsVal (Promise or Generator/AsyncGenerator object)
            // and their internal return value is always JsVal.
            self.module.functions[func_id.0 as usize].return_type = ValType::JsVal;
            self.module.functions[func_id.0 as usize].coroutine = coro_kind;
        }
        let ret_ty = self.module.functions[func_id.0 as usize].return_type;
        let mut fn_ctx = FnLowerer::new(func_id, ret_ty, outer_scopes.to_vec());
        fn_ctx.coroutine = coro_kind;

        if func.params.rest.is_some() {
            self.module.functions[func_id.0 as usize].lowering = FunctionLowering::Fallback {
                reason: FallbackReason::UnsupportedPattern("rest parameter".to_owned()),
            };
            return Vec::new();
        }
        for param in &func.params.items {
            if let Err(reason) = fn_ctx.declare_param(self, &param.pattern) {
                self.module.functions[func_id.0 as usize].lowering =
                    FunctionLowering::Fallback { reason };
                return Vec::new();
            }
        }

        let Some(body_ast) = &func.body else {
            self.module.functions[func_id.0 as usize].lowering = FunctionLowering::Fallback {
                reason: FallbackReason::UnsupportedSyntax("function without body".to_owned()),
            };
            return Vec::new();
        };

        if stmt::block_has_tdz_closure_risk(&body_ast.statements) {
            self.module.functions[func_id.0 as usize].lowering = FunctionLowering::Fallback {
                reason: FallbackReason::UnsupportedSyntax(
                    "closure before lexical declaration (TDZ)".to_owned(),
                ),
            };
            return Vec::new();
        }

        let mut body = Vec::new();
        let mut fallback = None;
        for stmt in &body_ast.statements {
            match fn_ctx.lower_stmt(self, stmt) {
                Ok(mut stmts) => body.append(&mut stmts),
                Err(reason) => {
                    fallback = Some(reason);
                    break;
                }
            }
        }

        let captures = fn_ctx.captured_outer_names;
        if coro_kind.is_coroutine() && !fn_ctx.upvalues.is_empty() && fallback.is_none() {
            fallback = Some(match coro_kind {
                crate::module::CoroutineKind::Generator
                | crate::module::CoroutineKind::AsyncGenerator => FallbackReason::GeneratorFunction,
                _ => FallbackReason::AsyncFunction,
            });
        }
        let slot = &mut self.module.functions[func_id.0 as usize];
        slot.params = fn_ctx.params;
        slot.locals = fn_ctx.locals;
        slot.upvalues = fn_ctx.upvalues;
        slot.lowering = match fallback {
            Some(reason) => FunctionLowering::Fallback { reason },
            None => FunctionLowering::Compiled {
                body,
                safepoints: Vec::new(),
            },
        };
        captures
    }

    pub(super) fn lower_arrow_into(
        &mut self,
        func_id: FuncId,
        arrow: &tachyon_frontend::syntax::ArrowFunctionExpression,
        outer_scopes: &[OuterScope],
    ) -> Vec<(String, ValType)> {
        let coro_kind = if arrow.r#async {
            self.module.functions[func_id.0 as usize].return_type = ValType::JsVal;
            self.module.functions[func_id.0 as usize].coroutine =
                crate::module::CoroutineKind::Async;
            crate::module::CoroutineKind::Async
        } else {
            crate::module::CoroutineKind::None
        };
        if arrow.params.rest.is_some() {
            self.module.functions[func_id.0 as usize].lowering = FunctionLowering::Fallback {
                reason: FallbackReason::UnsupportedPattern("rest parameter".to_owned()),
            };
            return Vec::new();
        }
        let ret_ty = self.module.functions[func_id.0 as usize].return_type;
        let mut fn_ctx = FnLowerer::new(func_id, ret_ty, outer_scopes.to_vec());
        fn_ctx.coroutine = coro_kind;
        for param in &arrow.params.items {
            if let Err(reason) = fn_ctx.declare_param(self, &param.pattern) {
                self.module.functions[func_id.0 as usize].lowering =
                    FunctionLowering::Fallback { reason };
                return Vec::new();
            }
        }

        let mut body = Vec::new();
        let mut fallback = None;
        if arrow.expression {
            if let Some(Statement::ExpressionStatement(es)) = arrow.body.statements.first() {
                match fn_ctx.lower_expr(self, &es.expression) {
                    Ok(expr) => {
                        fn_ctx.drain_pending(&mut body);
                        let coerced = coerce_expr(expr, ret_ty);
                        body.push(Stmt::return_stmt(Some(coerced)));
                    }
                    Err(reason) => fallback = Some(reason),
                }
            }
        } else {
            for stmt in &arrow.body.statements {
                match fn_ctx.lower_stmt(self, stmt) {
                    Ok(mut stmts) => body.append(&mut stmts),
                    Err(reason) => {
                        fallback = Some(reason);
                        break;
                    }
                }
            }
        }

        let captures = fn_ctx.captured_outer_names;
        if coro_kind.is_coroutine() && !fn_ctx.upvalues.is_empty() && fallback.is_none() {
            fallback = Some(FallbackReason::AsyncFunction);
        }
        let slot = &mut self.module.functions[func_id.0 as usize];
        slot.params = fn_ctx.params;
        slot.locals = fn_ctx.locals;
        slot.upvalues = fn_ctx.upvalues;
        slot.lowering = match fallback {
            Some(reason) => FunctionLowering::Fallback { reason },
            None => FunctionLowering::Compiled {
                body,
                safepoints: Vec::new(),
            },
        };
        captures
    }
}

pub(super) struct FnLowerer {
    pub(super) _func_id: FuncId,
    pub(super) return_type: ValType,
    pub(super) params: Vec<LocalId>,
    pub(super) locals: Vec<LocalDecl>,
    pub(super) local_by_name: HashMap<String, LocalId>,
    pub(super) const_values: HashMap<String, ConstValue>,
    pub(super) typed_arrays: HashMap<LocalId, TypedArrayKind>,
    pub(super) known_arrays: HashMap<LocalId, bool>,
    pub(super) outer_scopes: Vec<OuterScope>,
    pub(super) upvalues: Vec<UpvalueDecl>,
    pub(super) upvalue_by_name: HashMap<String, (u32, ValType)>,
    pub(super) captured_outer_names: Vec<(String, ValType)>,
    pub(super) labels: HashMap<String, LabelId>,
    pub(super) next_label: u32,
    pub(super) shared_globals: std::collections::HashSet<String>,
    pub(super) coroutine: crate::module::CoroutineKind,
    pub(super) next_suspend_state: u32,
    pub(super) pending_stmts: Vec<Stmt>,
}

impl FnLowerer {
    fn new(func_id: FuncId, return_type: ValType, outer_scopes: Vec<OuterScope>) -> Self {
        Self {
            _func_id: func_id,
            return_type,
            params: Vec::new(),
            locals: Vec::new(),
            local_by_name: HashMap::new(),
            const_values: HashMap::new(),
            typed_arrays: HashMap::new(),
            known_arrays: HashMap::new(),
            outer_scopes,
            upvalues: Vec::new(),
            upvalue_by_name: HashMap::new(),
            captured_outer_names: Vec::new(),
            labels: HashMap::new(),
            next_label: 0,
            shared_globals: std::collections::HashSet::new(),
            coroutine: crate::module::CoroutineKind::None,
            next_suspend_state: 1,
            pending_stmts: Vec::new(),
        }
    }

    pub(super) fn alloc_temp(&mut self, prefix: &str, ty: ValType) -> LocalId {
        let id = LocalId(self.locals.len() as u32);
        let name = format!("__{prefix}_{}", id.0);
        self.locals.push(LocalDecl {
            id,
            name,
            ty,
            is_param: false,
            symbol_id: None,
        });
        id
    }

    pub(super) fn drain_pending(&mut self, out: &mut Vec<Stmt>) {
        if !self.pending_stmts.is_empty() {
            out.append(&mut self.pending_stmts);
        }
    }

    fn alloc_local(
        &mut self,
        name: String,
        ty: ValType,
        is_param: bool,
        symbol_id: Option<u32>,
    ) -> LocalId {
        let id = LocalId(self.locals.len() as u32);
        self.locals.push(LocalDecl {
            id,
            name: name.clone(),
            ty,
            is_param,
            symbol_id,
        });
        self.local_by_name.insert(name, id);
        if is_param {
            self.params.push(id);
        }
        id
    }

    fn declare_param(
        &mut self,
        module_ctx: &ModuleLowerer<'_>,
        pattern: &BindingPattern,
    ) -> Result<LocalId, FallbackReason> {
        match &pattern.kind {
            BindingPatternKind::BindingIdentifier(ident) => {
                let name = ident.name.to_string();
                let sym = ident.symbol_id.get().map(|s| s.index() as u32);
                let meta = module_ctx.bindings.lookup(&name, ident.span, sym);
                let ty = meta.map_or(ValType::JsVal, binding_val_type);
                let id = self.alloc_local(name, ty, true, sym);
                if let Some(m) = meta {
                    if let Some(TsTypeHint::TypedArray(kind)) = &m.ts_type {
                        self.typed_arrays.insert(id, *kind);
                    } else if matches!(m.ts_type, Some(TsTypeHint::Array(_))) {
                        self.known_arrays.insert(id, true);
                    }
                }
                Ok(id)
            }
            _ => Err(FallbackReason::UnsupportedPattern(
                "destructured or default parameter".to_owned(),
            )),
        }
    }

    fn resolve_upvalue(&mut self, name: &str) -> Option<(u32, ValType)> {
        if let Some(&existing) = self.upvalue_by_name.get(name) {
            return Some(existing);
        }
        for scope in self.outer_scopes.iter().rev() {
            if let Some(&(outer_id, ty)) = scope.locals.get(name) {
                let slot = self.upvalues.len() as u32;
                self.upvalues.push(UpvalueDecl {
                    slot,
                    name: name.to_owned(),
                    ty,
                    is_readonly: false,
                });
                self.upvalue_by_name.insert(name.to_owned(), (slot, ty));
                let _ = outer_id;
                self.captured_outer_names.push((name.to_owned(), ty));
                return Some((slot, ty));
            }
        }
        None
    }

    /// Turns a callee's captured names into capture expressions in this
    /// function's frame: a local, this function's own upvalue, or a global.
    fn capture_exprs(
        &mut self,
        m: &mut ModuleLowerer<'_>,
        captures: Vec<(String, ValType)>,
    ) -> Vec<Expr> {
        captures
            .into_iter()
            .map(|(name, _ty)| {
                if let Some(&lid) = self.local_by_name.get(&name) {
                    let ty = self.locals[lid.0 as usize].ty;
                    return Expr::local(lid, ty);
                }
                if let Some((slot, ty)) = self.resolve_upvalue(&name) {
                    return Expr::upvalue_get(slot, ty);
                }
                let sid = m.module.intern_string(name.as_str());
                Expr::global_get(sid)
            })
            .collect()
    }

    fn child_outer_scopes(&self) -> Vec<OuterScope> {
        let mut scopes = self.outer_scopes.clone();
        let mut cur = HashMap::new();
        for (name, &id) in &self.local_by_name {
            cur.insert(name.clone(), (id, self.locals[id.0 as usize].ty));
        }
        scopes.push(OuterScope { locals: cur });
        scopes
    }
}
