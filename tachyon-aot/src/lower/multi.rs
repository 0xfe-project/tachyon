//! Multi-module AOT lowering: compile-time topological initialization ordering,
//! cross-module static Direct Call linking, `const` export folding & direct slot reads
//! (zero `__esm` closures/getters), dynamic `import()` preservation, and cross-module
//! `//@tachyon struct` / `//@tachyon kernel` metadata propagation.

use std::collections::{HashMap, HashSet};

use tachyon_frontend::syntax::{
    BindingPatternKind, Declaration, ExportDefaultDeclarationKind, ImportDeclarationSpecifier,
    ImportOrExportKind, ModuleExportName, Statement, VariableDeclarationKind,
};
use tachyon_frontend::{
    ConstValue, Diagnostic, ParseGoal, SourceKind, StructLayout, TachyonMetadata,
};

use crate::ir::{Expr, FuncId, Stmt, StringId, ValType};
use crate::module::{AotModule, FallbackReason, FunctionLowering};

use super::helpers::collect_referenced_globals_stmts;
use super::{FnLowerer, ModuleLowerer, finish};

/// A single source module in a multi-module AOT compilation graph.
#[derive(Clone, Debug)]
pub struct ModuleInput {
    pub id: String,
    pub filename: String,
    pub source: String,
    pub kind: SourceKind,
}

/// Complete multi-module compilation graph.
#[derive(Clone, Debug)]
pub struct ModuleGraph {
    /// Entry module ID (must exist in `modules`).
    pub entry: String,
    /// Map of module ID -> `ModuleInput`.
    pub modules: HashMap<String, ModuleInput>,
    /// Static import resolution map: `(importer_module_id, specifier) -> target_module_id`.
    /// Specifiers not present in this map (e.g. `"tachyon:unsafe"`, `"tachyon:gpu"`,
    /// or external/builtin modules) are preserved as runtime `tachyon_import_module_raw` calls.
    pub resolutions: HashMap<(String, String), String>,
}

/// Aggregated metadata produced by `lower_modules_direct`.
#[derive(Clone, Debug)]
pub struct MultiModuleMetadata {
    /// Topologically sorted module IDs (dependencies first, entry last).
    pub init_order: Vec<String>,
    /// Per-module `TachyonMetadata` in `init_order`.
    pub module_metadata: Vec<(String, TachyonMetadata)>,
    /// Merged `StructLayout`s across all modules in `init_order`.
    pub all_structs: Vec<StructLayout>,
}

#[derive(Clone, Debug)]
enum ExportBinding {
    Func { fid: FuncId, ret_ty: ValType },
    Const(ConstValue),
    Slot(StringId),
}

/// Lower a multi-module graph into a single unified `AotModule`.
pub fn lower_modules(graph: &ModuleGraph) -> Result<AotModule, Diagnostic> {
    Ok(lower_modules_direct(graph)?.1)
}

/// Single-pass multi-module lowering returning both `MultiModuleMetadata` and the unified `AotModule`.
pub fn lower_modules_direct(
    graph: &ModuleGraph,
) -> Result<(MultiModuleMetadata, AotModule), Diagnostic> {
    if !graph.modules.contains_key(&graph.entry) {
        return Err(Diagnostic {
            message: format!("entry module '{}' not found in ModuleGraph", graph.entry),
            filename: graph.entry.clone(),
            span: None,
            line: 1,
            column: 1,
        });
    }

    let init_order = topo_sort_modules(graph);
    let mut unified = AotModule::new();
    let entry_id = alloc_func_slot_in(&mut unified, Some("<entry>".to_owned()), ValType::JsVal);

    let mut module_exports: HashMap<String, HashMap<String, ExportBinding>> = HashMap::new();
    let mut all_structs: Vec<StructLayout> = Vec::new();
    let mut module_metadata: Vec<(String, TachyonMetadata)> = Vec::with_capacity(init_order.len());
    let mut init_fids: Vec<FuncId> = Vec::with_capacity(init_order.len());

    for (mod_idx, mod_id) in init_order.iter().enumerate() {
        let input = &graph.modules[mod_id];
        let mut static_imports: HashSet<String> = HashSet::new();
        for ((imp_mod, spec), target) in &graph.resolutions {
            if imp_mod == mod_id && graph.modules.contains_key(target) {
                static_imports.insert(spec.clone());
            }
        }

        let mut mod_exports: HashMap<String, ExportBinding> = HashMap::new();
        let mut init_fid_out = FuncId(0);

        let (meta, updated_unified) = tachyon_frontend::with_direct_program_with_structs(
            &input.filename,
            &input.source,
            input.kind,
            ParseGoal::Module,
            &all_structs,
            |view, metadata| {
                let mut lowerer =
                    ModuleLowerer::new_with_module(metadata, std::mem::take(&mut unified));
                lowerer.static_imports = static_imports.clone();

                let mut stmts: Vec<Statement> = Vec::new();
                let mut top_funcs: Vec<(usize, String, tachyon_frontend::syntax::Span)> =
                    Vec::new();
                for (i, name, span) in view.function_headers() {
                    top_funcs.push((i, name.to_owned(), span));
                }
                for s in view.non_functions() {
                    stmts.push(s);
                }

                // 1. Wire static imports from already-lowered dependency modules.
                for stmt in &stmts {
                    if let Statement::ImportDeclaration(imp) = stmt {
                        if imp.import_kind == ImportOrExportKind::Type {
                            continue;
                        }
                        let spec = imp.source.value.as_str();
                        let Some(target_id) =
                            graph.resolutions.get(&(mod_id.clone(), spec.to_owned()))
                        else {
                            continue;
                        };
                        let Some(target_exports) = module_exports.get(target_id) else {
                            continue;
                        };
                        if let Some(specifiers) = &imp.specifiers {
                            for sp in specifiers {
                                match sp {
                                    ImportDeclarationSpecifier::ImportSpecifier(s) => {
                                        let imported = export_name_str(&s.imported);
                                        let local = s.local.name.as_str();
                                        bind_import(
                                            &mut lowerer,
                                            local,
                                            target_exports.get(imported),
                                        );
                                    }
                                    ImportDeclarationSpecifier::ImportDefaultSpecifier(d) => {
                                        let local = d.local.name.as_str();
                                        bind_import(
                                            &mut lowerer,
                                            local,
                                            target_exports.get("default"),
                                        );
                                    }
                                    ImportDeclarationSpecifier::ImportNamespaceSpecifier(_) => {}
                                }
                            }
                        }
                    }
                }

                // 2. Allocate slots for top-level functions (plain & exported).
                let mut hoisted: Vec<(FuncId, String, tachyon_frontend::syntax::Function)> =
                    Vec::new();
                for (i, name, span) in &top_funcs {
                    let ty = lowerer.infer_func_return_type(*span);
                    let mangled = format!("__m{mod_idx}__{name}");
                    let fid = lowerer.alloc_func_slot(Some(mangled), ty);
                    lowerer.named_funcs.insert(name.clone(), (fid, ty));
                    hoisted.push((fid, name.clone(), view.function_at(*i)));
                }
                for stmt in &stmts {
                    match stmt {
                        Statement::ExportNamedDeclaration(exp)
                            if exp.export_kind != ImportOrExportKind::Type
                                && exp.source.is_none() =>
                        {
                            if let Some(Declaration::FunctionDeclaration(func)) = &exp.declaration
                                && let Some(id) = &func.id
                            {
                                let name = id.name.to_string();
                                let ty = lowerer.infer_func_return_type(func.span);
                                let mangled = format!("__m{mod_idx}__{name}");
                                let fid = lowerer.alloc_func_slot(Some(mangled), ty);
                                lowerer.named_funcs.insert(name.clone(), (fid, ty));
                                lowerer.pre_hoisted_funcs.insert(name.clone(), fid);
                                hoisted.push((fid, name.clone(), (**func).clone()));
                                mod_exports.insert(name, ExportBinding::Func { fid, ret_ty: ty });
                            }
                        }
                        Statement::ExportDefaultDeclaration(exp) => {
                            if let ExportDefaultDeclarationKind::FunctionDeclaration(func) =
                                &exp.declaration
                            {
                                let name = func
                                    .id
                                    .as_ref()
                                    .map(|i| i.name.to_string())
                                    .unwrap_or_else(|| "default".to_owned());
                                let ty = lowerer.infer_func_return_type(func.span);
                                let mangled = format!("__m{mod_idx}__{name}");
                                let fid = lowerer.alloc_func_slot(Some(mangled), ty);
                                if func.id.is_some() {
                                    lowerer.named_funcs.insert(name.clone(), (fid, ty));
                                    lowerer.pre_hoisted_funcs.insert(name.clone(), fid);
                                }
                                hoisted.push((fid, name, (**func).clone()));
                                mod_exports.insert(
                                    "default".to_owned(),
                                    ExportBinding::Func { fid, ret_ty: ty },
                                );
                            }
                        }
                        _ => {}
                    }
                }

                // 3. Discover exported variables/constants and allocate module-scoped slots.
                let mut exported_var_names: HashSet<String> = HashSet::new();
                for stmt in &stmts {
                    match stmt {
                        Statement::ExportNamedDeclaration(exp)
                            if exp.export_kind != ImportOrExportKind::Type =>
                        {
                            if let Some(src) = &exp.source {
                                if let Some(target_id) = graph
                                    .resolutions
                                    .get(&(mod_id.clone(), src.value.to_string()))
                                    && let Some(target_exports) = module_exports.get(target_id)
                                {
                                    for sp in &exp.specifiers {
                                        let local_n = export_name_str(&sp.local);
                                        let exp_n = export_name_str(&sp.exported);
                                        if let Some(b) = target_exports.get(local_n) {
                                            mod_exports.insert(exp_n.to_owned(), b.clone());
                                        }
                                    }
                                }
                            } else if let Some(Declaration::VariableDeclaration(vd)) =
                                &exp.declaration
                            {
                                for decl in &vd.declarations {
                                    if let BindingPatternKind::BindingIdentifier(ident) =
                                        &decl.id.kind
                                    {
                                        let name = ident.name.to_string();
                                        let sym = ident.symbol_id.get().map(|s| s.index() as u32);
                                        let slot_sid = lowerer
                                            .module
                                            .intern_string(&format!("__m{mod_idx}__{name}"));
                                        lowerer.module_slot_renames.insert(name.clone(), slot_sid);
                                        exported_var_names.insert(name.clone());

                                        let known_const =
                                            if vd.kind == VariableDeclarationKind::Const {
                                                lowerer
                                                    .bindings
                                                    .lookup(&name, ident.span, sym)
                                                    .and_then(|bm| {
                                                        (!bm.mutated)
                                                            .then(|| bm.known_value.clone())
                                                            .flatten()
                                                    })
                                            } else {
                                                None
                                            };
                                        if let Some(cv) = known_const {
                                            mod_exports.insert(name, ExportBinding::Const(cv));
                                        } else {
                                            mod_exports.insert(name, ExportBinding::Slot(slot_sid));
                                        }
                                    }
                                }
                            } else {
                                for sp in &exp.specifiers {
                                    let local_n = export_name_str(&sp.local);
                                    let exp_n = export_name_str(&sp.exported);
                                    if let Some(&(fid, ret_ty)) = lowerer.named_funcs.get(local_n) {
                                        mod_exports.insert(
                                            exp_n.to_owned(),
                                            ExportBinding::Func { fid, ret_ty },
                                        );
                                    } else {
                                        let slot_sid = lowerer
                                            .module
                                            .intern_string(&format!("__m{mod_idx}__{local_n}"));
                                        lowerer
                                            .module_slot_renames
                                            .insert(local_n.to_owned(), slot_sid);
                                        exported_var_names.insert(local_n.to_owned());
                                        mod_exports.insert(
                                            exp_n.to_owned(),
                                            ExportBinding::Slot(slot_sid),
                                        );
                                    }
                                }
                            }
                        }
                        Statement::ExportDefaultDeclaration(exp) => {
                            if let ExportDefaultDeclarationKind::Expression(_) = &exp.declaration {
                                let slot_sid = lowerer
                                    .module
                                    .intern_string(&format!("__m{mod_idx}__default"));
                                lowerer
                                    .module_slot_renames
                                    .insert("default".to_owned(), slot_sid);
                                mod_exports
                                    .insert("default".to_owned(), ExportBinding::Slot(slot_sid));
                            }
                        }
                        _ => {}
                    }
                }

                // 4. Lower all hoisted function bodies.
                for (fid, name, func) in &hoisted {
                    lowerer.lower_function_into(*fid, func, &[]);
                    let actual_ret = lowerer.module.functions[fid.0 as usize].return_type;
                    lowerer.named_funcs.insert(name.clone(), (*fid, actual_ret));
                    if let Some(ExportBinding::Func { ret_ty, .. }) = mod_exports.get_mut(name) {
                        *ret_ty = actual_ret;
                    }
                }

                // 5. Collect globals referenced by this module's functions + exported vars.
                let mut shared_globals = exported_var_names;
                for (fid, _, _) in &hoisted {
                    if let FunctionLowering::Compiled { body, .. } =
                        &lowerer.module.functions[fid.0 as usize].lowering
                    {
                        collect_referenced_globals_stmts(
                            body,
                            &lowerer.module.strings,
                            &mut shared_globals,
                        );
                    }
                }
                for stmt in &stmts {
                    if let Statement::VariableDeclaration(vd) = stmt {
                        for decl in &vd.declarations {
                            if let BindingPatternKind::BindingIdentifier(ident) = &decl.id.kind {
                                let name = ident.name.to_string();
                                if shared_globals.contains(&name)
                                    && !lowerer.module_slot_renames.contains_key(&name)
                                {
                                    let slot_sid = lowerer
                                        .module
                                        .intern_string(&format!("__m{mod_idx}__{name}"));
                                    lowerer.module_slot_renames.insert(name, slot_sid);
                                }
                            }
                        }
                    }
                }

                // 6. Lower module init function.
                let init_fid = lowerer.alloc_func_slot(
                    Some(format!("__mod_init_{mod_idx}")),
                    ValType::JsVal,
                );
                init_fid_out = init_fid;

                let mut fn_ctx = FnLowerer::new(init_fid, ValType::JsVal, Vec::new());
                fn_ctx.shared_globals = shared_globals;
                let mut body = Vec::new();
                let mut fallback: Option<FallbackReason> = None;

                for (fid, name, _) in &hoisted {
                    if fn_ctx.shared_globals.contains(name)
                        || lowerer.module_slot_renames.contains_key(name)
                    {
                        let sid = lowerer.global_sid(name);
                        body.push(Stmt::assign_global(
                            sid,
                            Expr::make_closure(*fid, Vec::new()),
                        ));
                    }
                }

                for stmt in &stmts {
                    match fn_ctx.lower_stmt(&mut lowerer, stmt) {
                        Ok(mut s) => body.append(&mut s),
                        Err(reason) => {
                            fallback = Some(reason);
                            break;
                        }
                    }
                }

                let init_fn = &mut lowerer.module.functions[init_fid.0 as usize];
                init_fn.params = fn_ctx.params;
                init_fn.locals = fn_ctx.locals;
                init_fn.upvalues = fn_ctx.upvalues;
                init_fn.lowering = match fallback {
                    Some(reason) => FunctionLowering::Fallback { reason },
                    None => FunctionLowering::Compiled {
                        body,
                        safepoints: Vec::new(),
                    },
                };

                lowerer.module
            },
        )?;

        unified = updated_unified;
        init_fids.push(init_fid_out);
        for s in &meta.struct_layouts {
            if !all_structs.iter().any(|existing| existing.name == s.name) {
                all_structs.push(s.clone());
            }
        }
        module_exports.insert(mod_id.clone(), mod_exports);
        module_metadata.push((mod_id.clone(), meta));
    }

    // 7. Build unified `<entry>` calling each module init function in topological order.
    let mut entry_body = Vec::with_capacity(init_fids.len());
    for (idx, &fid) in init_fids.iter().enumerate() {
        let call = Expr::call_direct(fid, Vec::new(), ValType::JsVal);
        if idx + 1 == init_fids.len() {
            entry_body.push(Stmt::return_stmt(Some(call)));
        } else {
            entry_body.push(Stmt::expr(call));
        }
    }
    unified.functions[entry_id.0 as usize].lowering = FunctionLowering::Compiled {
        body: entry_body,
        safepoints: Vec::new(),
    };

    let empty_meta = TachyonMetadata::default();
    let lowerer = ModuleLowerer::new_with_module(&empty_meta, unified);
    let final_module = finish(lowerer, entry_id);

    Ok((
        MultiModuleMetadata {
            init_order,
            module_metadata,
            all_structs,
        },
        final_module,
    ))
}

fn bind_import(lowerer: &mut ModuleLowerer<'_>, local: &str, binding: Option<&ExportBinding>) {
    match binding {
        Some(ExportBinding::Func { fid, ret_ty }) => {
            lowerer.named_funcs.insert(local.to_owned(), (*fid, *ret_ty));
        }
        Some(ExportBinding::Const(cv)) => {
            lowerer.imported_consts.insert(local.to_owned(), cv.clone());
        }
        Some(ExportBinding::Slot(sid)) => {
            lowerer.imported_slots.insert(local.to_owned(), *sid);
        }
        None => {}
    }
}

fn export_name_str(name: &ModuleExportName) -> &str {
    match name {
        ModuleExportName::IdentifierName(n) => n.name.as_str(),
        ModuleExportName::IdentifierReference(n) => n.name.as_str(),
        ModuleExportName::StringLiteral(s) => s.value.as_str(),
    }
}

fn alloc_func_slot_in(
    module: &mut AotModule,
    name: Option<String>,
    return_type: ValType,
) -> FuncId {
    let id = FuncId(module.functions.len() as u32);
    module.functions.push(crate::module::AotFunction {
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

/// Post-order DFS topological sort from `graph.entry`, returning dependencies before dependents.
pub fn topo_sort_modules(graph: &ModuleGraph) -> Vec<String> {
    let mut visited = HashSet::new();
    let mut visiting = HashSet::new();
    let mut order = Vec::new();

    fn dfs(
        id: &str,
        graph: &ModuleGraph,
        visited: &mut HashSet<String>,
        visiting: &mut HashSet<String>,
        order: &mut Vec<String>,
    ) {
        if visited.contains(id) || visiting.contains(id) {
            return;
        }
        visiting.insert(id.to_owned());
        let mut deps: Vec<(String, String)> = graph
            .resolutions
            .iter()
            .filter_map(|((importer, spec), target)| {
                if importer == id && graph.modules.contains_key(target) {
                    Some((spec.clone(), target.clone()))
                } else {
                    None
                }
            })
            .collect();
        deps.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, target) in deps {
            dfs(&target, graph, visited, visiting, order);
        }
        visiting.remove(id);
        visited.insert(id.to_owned());
        order.push(id.to_owned());
    }

    dfs(&graph.entry, graph, &mut visited, &mut visiting, &mut order);
    order
}
