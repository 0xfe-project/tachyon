//! One-file TS/JSX emit. No file system lookup or project-wide type checking.
use super::{Diagnostic, SourceKind, SourceSpan, position};
use std::sync::{Arc, Mutex};
use tsrs_compiler::{Context, EmitOnly, EmitOptions, ProgramOptions, WriteFileData};
use tsrs_core::{CompilerOptions, JsxEmit, ModuleKind, P, ScriptTarget, Tristate, tspath};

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
