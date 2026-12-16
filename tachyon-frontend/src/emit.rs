//! One-file TS/JSX emit. No file system lookup or project-wide type checking.
use super::{Diagnostic, SourceKind, SourceSpan, position};
use std::sync::{Arc, Mutex};
use tsrs_compiler::{Context, EmitOnly, EmitOptions, ProgramOptions, WriteFileData};
use tsrs_core::{CompilerOptions, JsxEmit, ModuleKind, P, ScriptTarget, Tristate, tspath};

// Standalone scripts with only erasable types do not need a compiler host or checker.
fn erase_script(path: &str, source: &str, options: &CompilerOptions) -> Option<String> {
    use tsrs_ast::{Kind, Node, SourceFileParseOptions};
    use tsrs_transformers::{
        chain::TransformOptions, resolver::ReferenceResolverRef, tstransforms,
    };
    fn needs_resolver(node: P<Node>) -> bool {
        matches!(
            node.kind(),
            Kind::EnumDeclaration
                | Kind::ModuleDeclaration
                | Kind::Constructor
                | Kind::ImportEqualsDeclaration
                | Kind::Decorator
                | Kind::ExportAssignment
        ) || node.for_each_child(&mut needs_resolver)
    }
    let file = tsrs_parser::parse_source_file(
        SourceFileParseOptions {
            file_name: path.to_owned(),
            ..Default::default()
        },
        source,
        tsrs_core::ScriptKind::TS,
    );
    if !file.diagnostics().is_empty()
        || file.external_module_indicator().is_some()
        || needs_resolver(file.as_node())
    {
        return None;
    }
    let compiler_options = P::new(options.clone());
    let context = tsrs_printer::new_emit_context();
    let transform = TransformOptions {
        context,
        compiler_options,
        resolver: ReferenceResolverRef::Plain(tsrs_binder::new_reference_resolver(
            compiler_options,
            Default::default(),
        )),
        emit_resolver: None,
        get_emit_module_format_of_file: std::rc::Rc::new(|_| ModuleKind::ES_NEXT),
        content_mapper_extension_rewrites: vec![],
        content_mapper_extension_for_file_name: None,
        use_case_sensitive_file_names: true,
    };
    let js = tstransforms::new_type_eraser_transformer(&transform)?.transform_source_file(file);
    let mut printer = tsrs_printer::new_printer(
        tsrs_printer::PrinterOptions {
            remove_comments: true,
            target: ScriptTarget::ES_NEXT,
            ..Default::default()
        },
        Default::default(),
        Some(context),
    );
    Some(printer.emit_source_file(js))
}

#[allow(unsafe_code)]
pub(super) fn javascript(
    filename: &str,
    source: &str,
    kind: SourceKind,
) -> Result<String, Diagnostic> {
    let path = match kind {
        SourceKind::JavaScript => return Ok(source.to_owned()),
        SourceKind::TypeScript => "/input.ts",
        SourceKind::Jsx => "/input.jsx",
        SourceKind::Tsx => "/input.tsx",
    };
    let error = |message: String, span: Option<SourceSpan>| {
        let (line, column) = position(source, span.map_or(0, |s| s.start as usize));
        Diagnostic {
            filename: filename.to_owned(),
            message,
            span,
            line,
            column,
        }
    };
    let region = tsrs_core::arena::Region::new(1 << 20);
    let _scope = region.enter();
    let options = CompilerOptions {
        target: ScriptTarget::ES_NEXT,
        module: ModuleKind::ES_NEXT,
        jsx: JsxEmit::REACT,
        jsx_factory: "h".into(),
        jsx_fragment_factory: "Fragment".into(),
        verbatim_module_syntax: Tristate::True,
        remove_comments: Tristate::True,
        allow_js: Tristate::True,
        no_lib: Tristate::True,
        no_resolve: Tristate::True,
        no_check: Tristate::True,
        suppress_output_path_check: Tristate::True,
        ..Default::default()
    };
    if kind == SourceKind::TypeScript
        && let Some(text) = erase_script(path, source, &options)
    {
        return Ok(text);
    }
    let fs = Arc::new(tsrs_vfs::vfstest::from_map([(path, source)], true));
    let host = tsrs_compiler::new_compiler_host("/", fs, "/", None, None, None);
    let config = tsrs_tsoptions::new_parsed_command_line(
        P::new(options),
        vec![path.into()],
        vec![],
        tspath::ComparePathsOptions::default(),
    );
    let mut opts = ProgramOptions::new(P::new(config), host);
    opts.skip_module_resolution = true;
    opts.single_threaded = Tristate::True;
    let ctx = Context::default();
    let program = tsrs_compiler::new_program(&ctx, opts).map_err(|e| error(e.to_string(), None))?;
    let result = (|| {
        let diagnostics = program.get_syntactic_diagnostics(&ctx, program.get_source_file(path));
        if let Some(d) = diagnostics.first() {
            return Err(error(
                d.localize(),
                d.pos()
                    .zip(d.end())
                    .map(|(start, end)| SourceSpan { start, end }),
            ));
        }
        let output = Mutex::new(None);
        let write = |_: &str, text: &str, _: &mut WriteFileData| {
            *output.lock().unwrap() = Some(text.to_owned());
            Ok(())
        };
        let emitted = program
            .emit(
                &ctx,
                &EmitOptions {
                    target_source_files: None,
                    emit_only: EmitOnly::EmitAll,
                    force_emit: false,
                    write_file: Some(&write),
                },
            )
            .ok_or_else(|| error("tsrs emit cancelled".into(), None))?;
        if let Some(d) = emitted.diagnostics.first() {
            return Err(error(
                d.localize(),
                d.pos()
                    .zip(d.end())
                    .map(|(start, end)| SourceSpan { start, end }),
            ));
        }
        output
            .into_inner()
            .unwrap()
            .ok_or_else(|| error("tsrs emitted no JavaScript".into(), None))
    })();
    // SAFETY: one fresh program, never updated or shared. Only owned strings and offsets escape.
    unsafe { tsrs_compiler::free_unshared_program(program) };
    result
}
