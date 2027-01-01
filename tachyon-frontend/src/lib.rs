//! Parse, check and bind tsrs syntax while the per-request arena is alive.
// Exclusive totals in ns: parser, binder, checks, metadata, projection, emit, shared preorder.
#[cfg(feature = "phase-timing")]
thread_local! { static TIMES: std::cell::Cell<[u128;7]> = const {std::cell::Cell::new([0;7])}; }
#[cfg(feature = "phase-timing")]
pub fn take_phase_times() -> [u128; 7] {
    TIMES.take()
}
macro_rules! phase {
    ($slot:expr,$e:expr) => {{
        #[cfg(feature = "phase-timing")]
        let start = std::time::Instant::now();
        let result = $e;
        #[cfg(feature = "phase-timing")]
        {
            let mut t = $crate::TIMES.get();
            t[$slot] += start.elapsed().as_nanos();
            $crate::TIMES.set(t);
        }
        result
    }};
}
mod analysis;
mod checks;
mod emit;
pub mod gpu;
mod metadata;
mod project;
pub mod struct_layout;
pub use project::ProgramView;
pub mod syntax;
pub use gpu::{
    GpuDiagnosticError, GpuElementType, GpuKernelSpec, GpuParamSpec, GpuParamType, GpuScalarType,
    GpuSharedSpec, collect_gpu_metadata_checked, parse_kernel_directive, parse_shared_directive,
};
pub use metadata::{
    BindingMetadata, ConstValue, FunctionTypeMetadata, NodeId, NodeMetadata, ParamTypeMetadata,
    PrimitiveType, SourceSpan, TachyonMetadata, TsTypeHint, TypedArrayKind,
};
pub use struct_layout::{
    FnSigSpec, SigType, StructFieldLayout, StructFieldType, StructLayout, StructLayoutError,
    StructRepr, parse_field_type_expr, parse_fn_sig, parse_repr_clause, parse_sig_type,
};
use tsrs_ast::{SourceFile, SourceFileParseOptions};
use tsrs_core::{P, ScriptKind};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceKind {
    JavaScript,
    TypeScript,
    Jsx,
    Tsx,
}

impl SourceKind {
    #[must_use]
    pub fn from_filename(filename: &str) -> Self {
        let path = filename.split(['?', '#']).next().unwrap_or(filename);
        match path.rsplit('.').next().unwrap_or_default() {
            "ts" | "mts" | "cts" => Self::TypeScript,
            "tsx" => Self::Tsx,
            "jsx" => Self::Jsx,
            _ => Self::JavaScript,
        }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParseGoal {
    Script,
    Module,
    Eval,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum JsxRuntime {
    /// Classic JSX runtime (`h(tag, props, ...children)` and `Fragment`).
    #[default]
    Classic,
    /// Automatic JSX runtime (`_jsx` / `_jsxs` / `_Fragment` imported from `import_source`).
    Automatic { import_source: String },
}

impl JsxRuntime {
    #[must_use]
    pub fn automatic(import_source: impl Into<String>) -> Self {
        Self::Automatic {
            import_source: import_source.into(),
        }
    }

    #[must_use]
    pub fn react_automatic() -> Self {
        Self::automatic("react/jsx-runtime")
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Diagnostic {
    pub filename: String,
    pub message: String,
    pub span: Option<SourceSpan>,
    pub line: usize,
    pub column: usize,
}

impl std::fmt::Display for Diagnostic {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{}:{}:{}: {}",
            self.filename, self.line, self.column, self.message
        )
    }
}

impl std::error::Error for Diagnostic {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoweredSource {
    /// Exact input for JS, transformed plain JS for TS/JSX/TSX.
    pub code: String,
    pub metadata: TachyonMetadata,
    pub transformed: bool,
}

/// QuickJS's lexer only treats ASCII CR/LF as line terminators inside block
/// comments, whereas ECMAScript also treats U+2028 and U+2029 as line
/// terminators there. Replacing U+2028/U+2029 inside /* ... */ with three
/// ASCII spaces preserves exact UTF-8 byte offsets.
fn sanitize_comments(source: &str, script: bool) -> Option<String> {
    if !(script && (source.contains("<!--") || source.contains("-->")))
        && !source.contains('\u{2028}')
        && !source.contains('\u{2029}')
    {
        return None;
    }
    let bytes = source.as_bytes();
    let mut out: Option<Vec<u8>> = None;
    let mut i = 0usize;
    let mut in_block = false;
    let mut in_line = false;
    let mut quote: u8 = 0;
    let mut line_start = true;
    while i < bytes.len() {
        if bytes[i] == b'\n' || bytes[i] == b'\r' {
            line_start = true;
        }
        if in_block {
            if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                in_block = false;
                i += 2;
                continue;
            }
            if i + 2 < bytes.len()
                && bytes[i] == 0xE2
                && bytes[i + 1] == 0x80
                && (bytes[i + 2] == 0xA8 || bytes[i + 2] == 0xA9)
            {
                let buf = out.get_or_insert_with(|| bytes.to_vec());
                buf[i] = b' ';
                buf[i + 1] = b' ';
                buf[i + 2] = b' ';
                i += 3;
                continue;
            }
            i += 1;
            continue;
        }
        if in_line {
            if bytes[i] == b'\n' || bytes[i] == b'\r' {
                in_line = false;
            }
            i += 1;
            continue;
        }
        if quote != 0 {
            line_start = false;
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if bytes[i] == quote {
                quote = 0;
            }
            i += 1;
            continue;
        }
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            in_block = true;
            i += 2;
            continue;
        }
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            in_line = true;
            i += 2;
            continue;
        }
        if script
            && (bytes[i..].starts_with(b"<!--") || (line_start && bytes[i..].starts_with(b"-->")))
        {
            out.get_or_insert_with(|| bytes.to_vec())[i..i + 2].copy_from_slice(b"//");
            in_line = true;
            i += 2;
            continue;
        }
        if !bytes[i].is_ascii_whitespace() {
            line_start = false;
        }
        if bytes[i] == b'\'' || bytes[i] == b'"' || bytes[i] == 0x60 {
            quote = bytes[i];
        }
        i += 1;
    }
    out.map(|buf| String::from_utf8(buf).expect("valid utf8"))
}

fn position(source: &str, offset: usize) -> (usize, usize) {
    let offset = offset.min(source.len());
    let (mut line, mut column) = (1, 1);
    for (at, character) in source.char_indices() {
        if at >= offset {
            break;
        }
        if character == '\n' {
            line += 1;
            column = 1;
        } else {
            column += 1;
        }
    }
    (line, column)
}

// Avoid decoding a rune at every node when already on an ASCII token.
// Comments, conflict markers, hashbangs and Unicode use the scanner.
#[inline]
fn token_start(source: &str, mut pos: u32) -> u32 {
    let bytes = source.as_bytes();
    while let Some(&b) = bytes.get(pos as usize) {
        match b {
            b' ' | 9..=13 => pos += 1,
            b'/' | b'<' | b'|' | b'=' | b'>' | b'#' | 128..=255 => {
                return tsrs_scanner::skip_trivia(source, pos);
            }
            _ => break,
        }
    }
    pos
}
fn parse(source: &str, kind: SourceKind) -> P<SourceFile> {
    let (name, script_kind) = match kind {
        SourceKind::JavaScript => ("/input.js", ScriptKind::JS),
        SourceKind::TypeScript => ("/input.ts", ScriptKind::TS),
        SourceKind::Jsx => ("/input.jsx", ScriptKind::JSX),
        SourceKind::Tsx => ("/input.tsx", ScriptKind::TSX),
    };
    tsrs_parser::parse_source_file(
        SourceFileParseOptions {
            file_name: name.into(),
            ..Default::default()
        },
        source,
        script_kind,
    )
}
use std::borrow::Cow;
fn prepare<'a, T>(
    filename: &str,
    source: &'a str,
    kind: SourceKind,
    goal: ParseGoal,
    jsx: &JsxRuntime,
    stack: bool,
    visitor: Option<impl FnOnce(ProgramView<'_>, &TachyonMetadata) -> T>,
) -> Result<(Cow<'a, str>, TachyonMetadata, Option<T>), Diagnostic> {
    prepare_inner(filename, source, kind, goal, jsx, stack, &[], visitor)
}

#[allow(clippy::too_many_arguments)]
fn prepare_inner<'a, T>(
    filename: &str,
    source: &'a str,
    kind: SourceKind,
    goal: ParseGoal,
    jsx: &JsxRuntime,
    stack: bool,
    external_structs: &[StructLayout],
    visitor: Option<impl FnOnce(ProgramView<'_>, &TachyonMetadata) -> T>,
) -> Result<(Cow<'a, str>, TachyonMetadata, Option<T>), Diagnostic> {
    // This request owns every tsrs object. No cross-region lookups are needed.
    let region = tsrs_core::arena::Region::new_scratch(65536);
    let _scope = region.enter();
    let sanitized = sanitize_comments(
        source,
        kind == SourceKind::JavaScript && goal != ParseGoal::Module,
    );
    let text = sanitized.as_deref().unwrap_or(source);
    let mut file = phase!(0, parse(text, kind));
    if kind == SourceKind::JavaScript
        && goal != ParseGoal::Module
        && (!file.diagnostics().is_empty() || text.contains("let\n") || text.contains("let\r"))
        && let Some(recovered) = checks::recover(file, text)
    {
        file = phase!(0, parse(&recovered, kind));
    }

    let transformed = kind != SourceKind::JavaScript;
    if transformed && let Some(d) = file.diagnostics().first() {
        let span = d
            .pos()
            .zip(d.end())
            .map(|(start, end)| SourceSpan { start, end });
        let (line, column) = position(source, span.map_or(0, |s| s.start as usize));
        return Err(Diagnostic {
            message: d.localize(),
            filename: filename.into(),
            span,
            line,
            column,
        });
    }
    let (mut metadata, symbols) =
        analysis::run(file, source, filename, goal, !transformed, true, false)?;
    metadata.transformed = transformed;
    if transformed {
        metadata.struct_layouts = struct_layout::collect_struct_layouts_checked_with_external(source, file, external_structs)
            .map_err(|err| {
                let (line, column) = position(source, err.offset);
                Diagnostic {
                    message: err.message,
                    filename: filename.into(),
                    span: Some(SourceSpan {
                        start: err.offset as u32,
                        end: err.offset as u32,
                    }),
                    line,
                    column,
                }
            })?;
        let mut all_structs = external_structs.to_vec();
        for s in &metadata.struct_layouts {
            if !all_structs.iter().any(|e| e.name == s.name) {
                all_structs.push(s.clone());
            }
        }
        let (gpu_kernels, gpu_shared_vars) =
            gpu::collect_gpu_metadata_checked(source, file, &all_structs).map_err(
                |err| {
                    let (line, column) = position(source, err.offset);
                    Diagnostic {
                        message: err.message,
                        filename: filename.into(),
                        span: Some(SourceSpan {
                            start: err.offset as u32,
                            end: err.offset as u32,
                        }),
                        line,
                        column,
                    }
                },
            )?;
        metadata.gpu_kernels = gpu_kernels;
        metadata.gpu_shared_vars = gpu_shared_vars;
    }
    let (code, cuts) = if transformed {
        let reuse = visitor.is_some()
            && kind == SourceKind::TypeScript
            && goal == ParseGoal::Script
            && sanitized.is_none()
            && metadata.struct_layouts.is_empty()
            && metadata.gpu_kernels.is_empty()
            && metadata.gpu_shared_vars.is_empty();
        let (js, cuts) = phase!(
            5,
            emit::javascript(
                filename,
                source,
                kind,
                file,
                reuse,
                jsx,
                &metadata.struct_layouts,
                &metadata.gpu_kernels,
                &metadata.gpu_shared_vars,
            )
        )?;
        (Cow::Owned(js), cuts)
    } else {
        (Cow::Borrowed(source), None)
    };
    let Some(visitor) = visitor else {
        return Ok((code, metadata, None));
    };
    // On any early error use the emitted parser to preserve diagnostic precedence and offsets.
    let result = if let Some(cuts) = cuts.as_deref()
        && phase!(2, checks::emitted(file, filename, source, goal)).is_ok()
    {
        let empty = rustc_hash::FxHashMap::default();
        let view = ProgramView::from_tree(
            file,
            &code,
            if stack { &empty } else { &symbols },
            source,
            cuts,
        );
        drop(_scope);
        visitor(view, &metadata)
    } else if !transformed {
        let view = ProgramView::new(file, source, &symbols);
        drop(_scope);
        visitor(view, &metadata)
    } else {
        let js = phase!(0, parse(&code, SourceKind::JavaScript));
        if stack {
            phase!(2, checks::emitted(js, filename, &code, goal))?;
            let empty = rustc_hash::FxHashMap::default();
            let view = ProgramView::new(js, &code, &empty);
            drop(_scope);
            let result = visitor(view, &metadata);
            return Ok((code, metadata, Some(result)));
        }
        let (output, mut mapping) = analysis::run(js, &code, filename, goal, true, true, true)?;
        // Generated helpers have no source binding. Match repeated declarations in lexical order.
        if metadata
            .bindings
            .iter()
            .map(|b| &b.name)
            .ne(output.bindings.iter().map(|b| &b.name))
        {
            let mut names = rustc_hash::FxHashMap::<_, std::collections::VecDeque<_>>::default();
            for b in &metadata.bindings {
                names.entry(&b.name).or_default().push_back(b.symbol_id);
            }
            let remap: rustc_hash::FxHashMap<_, _> = output
                .bindings
                .iter()
                .filter_map(|b| Some((b.symbol_id, names.get_mut(&b.name)?.pop_front()?)))
                .collect();
            mapping.retain(|_, id| {
                if let Some(mapped) = remap.get(id) {
                    *id = *mapped;
                    true
                } else {
                    false
                }
            });
        }
        let view = ProgramView::new(js, &code, &mapping);
        drop(_scope);
        visitor(view, &metadata)
    };
    Ok((code, metadata, Some(result)))
}
/// Single-pass, zero-erasure entry point for AOT lowering.
///
/// Parses `source` once with `tsrs`, runs semantic analysis + struct/GPU metadata
/// collection once, and projects `ProgramView` directly from the first-pass AST
/// without emitting erased JS or re-parsing. Callers that need erased JS for
/// interpreter fallback (e.g. `eval`/`with`) can invoke `lower()` lazily on demand.
pub fn with_direct_program<T>(
    filename: &str,
    source: &str,
    kind: SourceKind,
    goal: ParseGoal,
    visitor: impl FnOnce(ProgramView<'_>, &TachyonMetadata) -> T,
) -> Result<(TachyonMetadata, T), Diagnostic> {
    with_direct_program_with_structs(filename, source, kind, goal, &[], visitor)
}

/// Single-pass, zero-erasure entry point with externally imported `//@tachyon struct` layouts.
pub fn with_direct_program_with_structs<T>(
    filename: &str,
    source: &str,
    kind: SourceKind,
    goal: ParseGoal,
    external_structs: &[StructLayout],
    visitor: impl FnOnce(ProgramView<'_>, &TachyonMetadata) -> T,
) -> Result<(TachyonMetadata, T), Diagnostic> {
    let region = tsrs_core::arena::Region::new_scratch(65536);
    let _scope = region.enter();
    let sanitized = sanitize_comments(
        source,
        kind == SourceKind::JavaScript && goal != ParseGoal::Module,
    );
    let text = sanitized.as_deref().unwrap_or(source);
    let mut file = phase!(0, parse(text, kind));
    if kind == SourceKind::JavaScript
        && goal != ParseGoal::Module
        && (!file.diagnostics().is_empty() || text.contains("let\n") || text.contains("let\r"))
        && let Some(recovered) = checks::recover(file, text)
    {
        file = phase!(0, parse(&recovered, kind));
    }

    let transformed = kind != SourceKind::JavaScript;
    if transformed && let Some(d) = file.diagnostics().first() {
        let span = d
            .pos()
            .zip(d.end())
            .map(|(start, end)| SourceSpan { start, end });
        let (line, column) = position(source, span.map_or(0, |s| s.start as usize));
        return Err(Diagnostic {
            message: d.localize(),
            filename: filename.into(),
            span,
            line,
            column,
        });
    }
    let (mut metadata, symbols) =
        analysis::run(file, source, filename, goal, !transformed, true, false)?;
    metadata.transformed = transformed;
    let mut all_structs: Vec<StructLayout> = external_structs.to_vec();
    if transformed {
        metadata.struct_layouts = struct_layout::collect_struct_layouts_checked_with_external(
            source,
            file,
            external_structs,
        )
            .map_err(|err| {
                let (line, column) = position(source, err.offset);
                Diagnostic {
                    message: err.message,
                    filename: filename.into(),
                    span: Some(SourceSpan {
                        start: err.offset as u32,
                        end: err.offset as u32,
                    }),
                    line,
                    column,
                }
            })?;
        all_structs.extend(metadata.struct_layouts.iter().cloned());
        let (gpu_kernels, gpu_shared_vars) =
            gpu::collect_gpu_metadata_checked(source, file, &all_structs).map_err(
                |err| {
                    let (line, column) = position(source, err.offset);
                    Diagnostic {
                        message: err.message,
                        filename: filename.into(),
                        span: Some(SourceSpan {
                            start: err.offset as u32,
                            end: err.offset as u32,
                        }),
                        line,
                        column,
                    }
                },
            )?;
        metadata.gpu_kernels = gpu_kernels;
        metadata.gpu_shared_vars = gpu_shared_vars;
    }
    let view = ProgramView::with_structs(file, text, &symbols, &all_structs);
    drop(_scope);
    let result = visitor(view, &metadata);
    Ok((metadata, result))
}

/// Consume projected statements while the underlying syntax arena is alive.
pub fn with_program<'a, T>(
    filename: &str,
    source: &'a str,
    kind: SourceKind,
    goal: ParseGoal,
    visitor: impl FnOnce(ProgramView<'_>, &TachyonMetadata) -> T,
) -> Result<(Cow<'a, str>, TachyonMetadata, T), Diagnostic> {
    with_program_with_jsx(filename, source, kind, goal, &JsxRuntime::Classic, visitor)
}
/// Consume projected statements using an explicit JSX runtime mode.
pub fn with_program_with_jsx<'a, T>(
    filename: &str,
    source: &'a str,
    kind: SourceKind,
    goal: ParseGoal,
    jsx: &JsxRuntime,
    visitor: impl FnOnce(ProgramView<'_>, &TachyonMetadata) -> T,
) -> Result<(Cow<'a, str>, TachyonMetadata, T), Diagnostic> {
    let (code, metadata, result) =
        prepare(filename, source, kind, goal, jsx, false, Some(visitor))?;
    Ok((code, metadata, result.unwrap()))
}
/// Stack IR resolves names independently. Emitted JS has no projected IDs;
/// the source metadata still includes all symbols and type information.
pub fn with_stack_program<T>(
    filename: &str,
    source: &str,
    kind: SourceKind,
    goal: ParseGoal,
    visitor: impl FnOnce(ProgramView<'_>, &TachyonMetadata) -> T,
) -> Result<(TachyonMetadata, T), Diagnostic> {
    let (_, metadata, result) = prepare(
        filename,
        source,
        kind,
        goal,
        &JsxRuntime::Classic,
        true,
        Some(visitor),
    )?;
    Ok((metadata, result.unwrap()))
}
/// Return execution syntax and its exact backing text for source-sensitive lowering.
pub fn execution_source(
    filename: &str,
    source: &str,
    kind: SourceKind,
    goal: ParseGoal,
) -> Result<(LoweredSource, syntax::Program), Diagnostic> {
    execution_source_with_jsx(filename, source, kind, goal, &JsxRuntime::Classic)
}
/// Return execution syntax and its exact backing text using an explicit JSX runtime mode.
pub fn execution_source_with_jsx(
    filename: &str,
    source: &str,
    kind: SourceKind,
    goal: ParseGoal,
    jsx: &JsxRuntime,
) -> Result<(LoweredSource, syntax::Program), Diagnostic> {
    let (code, metadata, program) =
        with_program_with_jsx(filename, source, kind, goal, jsx, |v, _| v.into_program())?;
    Ok((
        LoweredSource {
            code: code.into_owned(),
            transformed: metadata.transformed,
            metadata,
        },
        program,
    ))
}
pub fn with_ast<T>(
    filename: &str,
    source: &str,
    kind: SourceKind,
    goal: ParseGoal,
    visitor: impl FnOnce(&syntax::Program, TachyonMetadata) -> T,
) -> Result<T, Diagnostic> {
    let (output, program) = execution_source(filename, source, kind, goal)?;
    Ok(visitor(&program, output.metadata))
}
pub fn lower(
    filename: &str,
    source: &str,
    kind: SourceKind,
    goal: ParseGoal,
) -> Result<LoweredSource, Diagnostic> {
    lower_with_jsx(filename, source, kind, goal, &JsxRuntime::Classic)
}
pub fn lower_with_jsx(
    filename: &str,
    source: &str,
    kind: SourceKind,
    goal: ParseGoal,
    jsx: &JsxRuntime,
) -> Result<LoweredSource, Diagnostic> {
    let (code, metadata, _) = prepare(
        filename,
        source,
        kind,
        goal,
        jsx,
        false,
        None::<fn(ProgramView, &TachyonMetadata)>,
    )?;
    Ok(LoweredSource {
        code: code.into_owned(),
        transformed: metadata.transformed,
        metadata,
    })
}

pub fn lower_with_structs(
    filename: &str,
    source: &str,
    kind: SourceKind,
    goal: ParseGoal,
    external_structs: &[StructLayout],
) -> Result<LoweredSource, Diagnostic> {
    let (code, metadata, _) = prepare_inner(
        filename,
        source,
        kind,
        goal,
        &JsxRuntime::Classic,
        false,
        external_structs,
        None::<fn(ProgramView, &TachyonMetadata)>,
    )?;
    Ok(LoweredSource {
        code: code.into_owned(),
        transformed: metadata.transformed,
        metadata,
    })
}
/// wasm32 smoke entry: it exercises Parser, Semantic, metadata and TS lowering.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn tachyon_frontend_wasm_probe() -> u32 {
    lower(
        "probe.ts",
        "const answer: number = 40 + 2;",
        SourceKind::TypeScript,
        ParseGoal::Script,
    )
    .map_or(0, |output| output.metadata.nodes.len() as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn javascript_preserves_exact_source_and_collects_bindings() {
        let source = "function f( x ){const y=x+1;return y}\n";
        let output = lower(
            "fixture.js",
            source,
            SourceKind::JavaScript,
            ParseGoal::Script,
        )
        .unwrap();
        assert_eq!(output.code, source);
        assert!(!output.transformed);
        assert!(
            output
                .metadata
                .bindings
                .iter()
                .any(|binding| binding.name == "f")
        );
        assert!(
            output
                .metadata
                .bindings
                .iter()
                .any(|binding| binding.name == "y")
        );
        output.metadata.validate(source.len()).unwrap();
    }

    #[test]
    fn typescript_erases_types_but_keeps_runtime_values() {
        let output = lower(
            "fixture.ts",
            "interface Gone { x: number }\nexport const n: number = 42;",
            SourceKind::TypeScript,
            ParseGoal::Module,
        )
        .unwrap();
        assert!(output.transformed);
        assert!(!output.code.contains("interface"));
        assert!(!output.code.contains(": number"));
        assert!(output.code.contains("42"));
    }

    #[test]
    fn jsx_and_tsx_use_the_explicit_classic_runtime() {
        for (filename, kind) in [("x.jsx", SourceKind::Jsx), ("x.tsx", SourceKind::Tsx)] {
            let source = if kind == SourceKind::Tsx {
                "const x: any = <div id=\"a\">text</div>;"
            } else {
                "const x = <div id=\"a\">text</div>;"
            };
            let output = lower(filename, source, kind, ParseGoal::Script).unwrap();
            assert!(output.code.contains("h("), "{}", output.code);
            assert!(!output.code.contains("<div"));
        }
    }

    #[test]
    fn automatic_jsx_emits_jsx_jsxs_fragment_and_key() {
        let source = r#"
            type Props = { title: string; items: string[] };
            export function Card({ title, items }: Props) {
                return (
                    <>
                        <div className="card" key="main" disabled>
                            <h1>{title}</h1>
                            <span data-id="x" />
                        </div>
                        <p>hello</p>
                    </>
                );
            }
        "#;
        let output = lower_with_jsx(
            "Card.tsx",
            source,
            SourceKind::Tsx,
            ParseGoal::Module,
            &JsxRuntime::react_automatic(),
        )
        .unwrap();
        assert!(
            output.code.starts_with(
                concat!(r#"import { jsx as _jsx, jsxs as _jsxs, Fragment as _Fragment } from "react/jsx-runtime";"#, "
")
            ),
            "{}",
            output.code
        );
        assert!(
            output.code.contains(r#"_jsxs(_Fragment, {children:["#),
            "{}",
            output.code
        );
        assert!(
            output
                .code
                .contains(r#"_jsxs("div", {"className":"card","disabled":true,children:["#),
            "{}",
            output.code
        );
        assert!(output.code.contains(r#"}, "main")"#), "{}", output.code);
        assert!(
            output.code.contains(r#"_jsx("h1", {children:(title)})"#),
            "{}",
            output.code
        );
        assert!(
            output.code.contains(r#"_jsx("span", {"data-id":"x"})"#),
            "{}",
            output.code
        );
        assert!(
            output.code.contains(r#"_jsx("p", {children:"hello"})"#),
            "{}",
            output.code
        );
        assert!(!output.code.contains("h("), "{}", output.code);
    }

    #[test]
    fn automatic_jsx_custom_import_source_and_spread_key_order() {
        let source = r#"
            export const a = <div {...p} key="k1" />;
            export const b = <div key="k2" {...p} />;
        "#;
        let output = lower_with_jsx(
            "comp.tsx",
            source,
            SourceKind::Tsx,
            ParseGoal::Module,
            &JsxRuntime::automatic("preact/jsx-runtime"),
        )
        .unwrap();
        assert!(
            output.code.starts_with(concat!(
                r#"import { jsx as _jsx } from "preact/jsx-runtime";"#,
                "
"
            )),
            "{}",
            output.code
        );
        // Spread before key -> key extracted as 3rd argument
        assert!(
            output.code.contains(r#"_jsx("div", {...(p)}, "k1")"#),
            "{}",
            output.code
        );
        // Spread after key -> key kept inside props object so spread can override it
        assert!(
            output.code.contains(r#"_jsx("div", {"key":"k2",...(p)})"#),
            "{}",
            output.code
        );
    }

    #[test]
    fn automatic_jsx_skips_import_when_no_jsx_present() {
        let output = lower_with_jsx(
            "plain.tsx",
            "export const x: number = 42;",
            SourceKind::Tsx,
            ParseGoal::Module,
            &JsxRuntime::react_automatic(),
        )
        .unwrap();
        assert!(!output.code.contains("jsx-runtime"), "{}", output.code);
        assert!(output.code.contains("42"), "{}", output.code);
    }

    #[test]
    fn with_direct_program_handles_module_tsx_struct_and_kernel_in_one_pass() {
        let src = r#"
            import { helper, type OnlyType } from "./dep";
            //@tachyon struct
            export interface Vec2 { x: number; y: number; }
            //@tachyon kernel workgroup(64, 1, 1)
            export function scale(a: number): void {}
            export const view: OnlyType = <div id="root"><span>{helper(1)}</span></div>;
        "#;
        let (meta, stmt_count) = with_direct_program(
            "view.tsx",
            src,
            SourceKind::Tsx,
            ParseGoal::Module,
            |view, m| {
                assert_eq!(m.struct_layouts.len(), 1);
                assert_eq!(m.struct_layouts[0].name, "Vec2");
                assert_eq!(m.gpu_kernels.len(), 1);
                assert_eq!(m.gpu_kernels[0].name, "scale");
                let stmts: Vec<_> = view.statements().collect();
                assert!(!stmts.is_empty());
                stmts.len()
            },
        )
        .unwrap();
        assert!(meta.transformed);
        assert!(stmt_count >= 4);
    }

    #[test]
    fn emitted_module_preserves_value_imports_and_classic_fragments() {
        let output = lower(
            "view.tsx",
            r#"import { unused, type T } from "./dep"; export const view: T = <><span /></>;"#,
            SourceKind::Tsx,
            ParseGoal::Module,
        )
        .unwrap();
        assert!(output.code.contains("unused"), "{}", output.code);
        assert!(!output.code.contains("type T"));
        assert!(output.code.contains("h(Fragment"), "{}", output.code);
        assert!(!output.code.contains("require("));
    }

    #[test]
    fn diagnostics_have_stable_one_based_positions() {
        let error = lower(
            "bad.js",
            "const x = 1;\nlet = ;",
            SourceKind::JavaScript,
            ParseGoal::Script,
        )
        .unwrap_err();
        assert_eq!(error.filename, "bad.js");
        assert_eq!(error.line, 2);
        assert!(error.column >= 1);
        assert!(error.span.is_some());
    }

    #[test]
    fn extracts_ts_primitive_array_and_typed_array_hints() {
        let source = r#"
            const n: number = 1;
            const b: boolean = true;
            const s: string = "ok";
            const arr1: number[] = [1, 2];
            const arr2: Array<string> = ["a"];
            const arr3: ReadonlyArray<boolean> = [true];
            const arr4: readonly number[] = [3];
            const i8: Int8Array = new Int8Array(1);
            const u8: Uint8Array = new Uint8Array(1);
            const u8c: Uint8ClampedArray = new Uint8ClampedArray(1);
            const i16: Int16Array = new Int16Array(1);
            const u16: Uint16Array = new Uint16Array(1);
            const i32a: Int32Array = new Int32Array(1);
            const u32a: Uint32Array = new Uint32Array(1);
            const f32a: Float32Array = new Float32Array(1);
            const f64a: Float64Array = new Float64Array(1);
            const bi64: BigInt64Array = new BigInt64Array(1);
            const bu64: BigUint64Array = new BigUint64Array(1);
            const dynVal: any = 0;
        "#;
        let output = lower(
            "types.ts",
            source,
            SourceKind::TypeScript,
            ParseGoal::Script,
        )
        .unwrap();
        let meta = &output.metadata;
        meta.validate(source.len()).unwrap();

        let hint = |name: &str| -> Option<TsTypeHint> {
            meta.bindings
                .iter()
                .find(|b| b.name == name)
                .and_then(|b| b.ts_type.clone())
        };

        assert_eq!(hint("n"), Some(TsTypeHint::Number));
        assert_eq!(hint("b"), Some(TsTypeHint::Boolean));
        assert_eq!(hint("s"), Some(TsTypeHint::String));
        assert_eq!(
            hint("arr1"),
            Some(TsTypeHint::Array(Some(Box::new(TsTypeHint::Number))))
        );
        assert_eq!(
            hint("arr2"),
            Some(TsTypeHint::Array(Some(Box::new(TsTypeHint::String))))
        );
        assert_eq!(
            hint("arr3"),
            Some(TsTypeHint::Array(Some(Box::new(TsTypeHint::Boolean))))
        );
        assert_eq!(
            hint("arr4"),
            Some(TsTypeHint::Array(Some(Box::new(TsTypeHint::Number))))
        );
        assert_eq!(
            hint("i8"),
            Some(TsTypeHint::TypedArray(TypedArrayKind::Int8))
        );
        assert_eq!(
            hint("u8"),
            Some(TsTypeHint::TypedArray(TypedArrayKind::Uint8))
        );
        assert_eq!(
            hint("u8c"),
            Some(TsTypeHint::TypedArray(TypedArrayKind::Uint8Clamped))
        );
        assert_eq!(
            hint("i16"),
            Some(TsTypeHint::TypedArray(TypedArrayKind::Int16))
        );
        assert_eq!(
            hint("u16"),
            Some(TsTypeHint::TypedArray(TypedArrayKind::Uint16))
        );
        assert_eq!(
            hint("i32a"),
            Some(TsTypeHint::TypedArray(TypedArrayKind::Int32))
        );
        assert_eq!(
            hint("u32a"),
            Some(TsTypeHint::TypedArray(TypedArrayKind::Uint32))
        );
        assert_eq!(
            hint("f32a"),
            Some(TsTypeHint::TypedArray(TypedArrayKind::Float32))
        );
        assert_eq!(
            hint("f64a"),
            Some(TsTypeHint::TypedArray(TypedArrayKind::Float64))
        );
        assert_eq!(
            hint("bi64"),
            Some(TsTypeHint::TypedArray(TypedArrayKind::BigInt64))
        );
        assert_eq!(
            hint("bu64"),
            Some(TsTypeHint::TypedArray(TypedArrayKind::BigUint64))
        );
        assert_eq!(hint("dynVal"), None);
    }

    #[test]
    fn extracts_function_param_and_return_type_hints() {
        let source = r#"
            function dot(a: Float64Array, b: Float64Array, scale: number = 1, ...rest: number[]): number {
                return scale;
            }
            const isReady = (flag?: boolean): boolean => Boolean(flag);
        "#;
        let output = lower("fn.ts", source, SourceKind::TypeScript, ParseGoal::Script).unwrap();
        let meta = &output.metadata;
        meta.validate(source.len()).unwrap();

        let dot_sym = meta
            .bindings
            .iter()
            .find(|b| b.name == "dot")
            .unwrap()
            .symbol_id;
        let dot_fn = meta.function_by_symbol(dot_sym).unwrap();
        assert_eq!(dot_fn.return_type, Some(TsTypeHint::Number));
        assert_eq!(dot_fn.params.len(), 4);
        assert_eq!(
            dot_fn.params[0].ts_type,
            Some(TsTypeHint::TypedArray(TypedArrayKind::Float64))
        );
        assert_eq!(
            dot_fn.params[1].ts_type,
            Some(TsTypeHint::TypedArray(TypedArrayKind::Float64))
        );
        assert_eq!(dot_fn.params[2].ts_type, Some(TsTypeHint::Number));
        assert!(dot_fn.params[2].optional);
        assert!(!dot_fn.params[2].rest);
        assert!(dot_fn.params[3].rest);
        assert_eq!(
            dot_fn.params[3].ts_type,
            Some(TsTypeHint::Array(Some(Box::new(TsTypeHint::Number))))
        );

        let a_sym = dot_fn.params[0].symbol_id.unwrap();
        assert_eq!(
            meta.binding_by_symbol(a_sym).unwrap().ts_type,
            Some(TsTypeHint::TypedArray(TypedArrayKind::Float64))
        );

        let ready_sym = meta
            .bindings
            .iter()
            .find(|b| b.name == "isReady")
            .unwrap()
            .symbol_id;
        let ready_fn = meta.function_by_symbol(ready_sym).unwrap();
        assert_eq!(ready_fn.return_type, Some(TsTypeHint::Boolean));
        assert_eq!(ready_fn.params.len(), 1);
        assert!(ready_fn.params[0].optional);
        assert_eq!(ready_fn.params[0].ts_type, Some(TsTypeHint::Boolean));
    }

    #[test]
    fn folds_immutable_const_bindings_and_skips_mutated_or_dynamic_variables() {
        let source = r#"
            const a = 10;
            const b = a * 2 + 5;
            const neg = -a;
            const mask = (1 << 4) | 3;
            const flag = b === 25 && !false;
            const label = "v" + b;
            const tpl = `n=${a}`;
            const pick = flag ? 7 : 9;
            const nothing = null;
            const undef = void 0;

            let mutable = 10;
            mutable = 20;
            let unmutatedLet = 42;
            const fromMutable = mutable + 1;
            const fromCall = Math.random();

            function withEval() {
                const hidden = 99;
                eval("hidden");
                return hidden;
            }
        "#;
        let output = lower("fold.js", source, SourceKind::JavaScript, ParseGoal::Script).unwrap();
        let meta = &output.metadata;
        meta.validate(source.len()).unwrap();

        let known = |name: &str| -> Option<ConstValue> {
            meta.bindings
                .iter()
                .find(|b| b.name == name)
                .and_then(|b| b.known_value.clone())
        };

        assert_eq!(known("a"), Some(ConstValue::Number(10.0)));
        assert_eq!(known("b"), Some(ConstValue::Number(25.0)));
        assert_eq!(known("neg"), Some(ConstValue::Number(-10.0)));
        assert_eq!(known("mask"), Some(ConstValue::Number(19.0)));
        assert_eq!(known("flag"), Some(ConstValue::Boolean(true)));
        assert_eq!(known("label"), Some(ConstValue::String("v25".to_owned())));
        assert_eq!(known("tpl"), Some(ConstValue::String("n=10".to_owned())));
        assert_eq!(known("pick"), Some(ConstValue::Number(7.0)));
        assert_eq!(known("nothing"), Some(ConstValue::Null));
        assert_eq!(known("undef"), Some(ConstValue::Undefined));

        assert_eq!(known("mutable"), None);
        assert_eq!(known("unmutatedLet"), None);
        assert_eq!(known("fromMutable"), None);
        assert_eq!(known("fromCall"), None);
        assert_eq!(known("hidden"), None);
    }

    #[test]
    fn tracks_local_primitive_types_across_assignments_and_returns() {
        let source = r#"
            function compute(n: number): number {
                let sum = 0;
                for (let i = 0; i < n; i = (i + 1) | 0) {
                    sum = (sum + i) | 0;
                }
                return sum;
            }
            function widening() {
                let a = 1;
                let b = a;
                a = 1.5;
                let counter = 0;
                counter++;
                let mixed = 1;
                mixed = "oops";
                const negZero = -0;
                return a + b + counter;
            }
        "#;
        let output = lower("prim.ts", source, SourceKind::TypeScript, ParseGoal::Script).unwrap();
        let meta = &output.metadata;
        meta.validate(source.len()).unwrap();

        let local_ty = |name: &str| -> PrimitiveType {
            meta.bindings
                .iter()
                .find(|b| b.name == name)
                .unwrap()
                .local_type
        };

        assert_eq!(local_ty("n"), PrimitiveType::JsVal);
        assert_eq!(local_ty("sum"), PrimitiveType::I32);
        assert_eq!(local_ty("i"), PrimitiveType::I32);
        assert_eq!(local_ty("a"), PrimitiveType::F64);
        assert_eq!(local_ty("b"), PrimitiveType::F64);
        assert_eq!(local_ty("counter"), PrimitiveType::F64);
        assert_eq!(local_ty("mixed"), PrimitiveType::JsVal);
        assert_eq!(local_ty("negZero"), PrimitiveType::F64);

        let compute_sym = meta
            .bindings
            .iter()
            .find(|b| b.name == "compute")
            .unwrap()
            .symbol_id;
        assert_eq!(
            meta.function_by_symbol(compute_sym)
                .unwrap()
                .inferred_return_type,
            PrimitiveType::I32
        );
        let widening_sym = meta
            .bindings
            .iter()
            .find(|b| b.name == "widening")
            .unwrap()
            .symbol_id;
        assert_eq!(
            meta.function_by_symbol(widening_sym)
                .unwrap()
                .inferred_return_type,
            PrimitiveType::F64
        );
    }

    #[test]
    fn preserves_symbol_id_association_after_typescript_transform() {
        use crate::syntax::{BindingPatternKind, Statement};

        let source = r#"
            interface VeryLongTypeThatShiftsAllOffsets { a: number; b: string; c: boolean; }
            type Alias = VeryLongTypeThatShiftsAllOffsets;
            const factor: number = 6 * 7;
            function scale(input: Int32Array, k: number): number {
                let acc: number = 0;
                acc = (acc + k) | 0;
                return acc;
            }
        "#;

        let verified = with_ast(
            "shifted.ts",
            source,
            SourceKind::TypeScript,
            ParseGoal::Script,
            |program, metadata| {
                assert!(metadata.transformed);
                let mut found_factor = false;
                let mut found_scale = false;
                for stmt in &program.body {
                    match stmt {
                        Statement::VariableDeclaration(decl) => {
                            for d in &decl.declarations {
                                if let BindingPatternKind::BindingIdentifier(ident) = &d.id.kind
                                    && ident.name == "factor"
                                {
                                    let sym = ident.symbol_id.get().unwrap().index() as u32;
                                    let binding = metadata.binding_by_symbol(sym).unwrap();
                                    assert_eq!(binding.name, "factor");
                                    assert_eq!(binding.ts_type, Some(TsTypeHint::Number));
                                    assert_eq!(binding.known_value, Some(ConstValue::Number(42.0)));
                                    assert_eq!(binding.local_type, PrimitiveType::I32);
                                    found_factor = true;
                                }
                            }
                        }
                        Statement::FunctionDeclaration(func) => {
                            if let Some(id) = &func.id
                                && id.name == "scale"
                            {
                                let sym = id.symbol_id.get().unwrap().index() as u32;
                                let fn_meta = metadata.function_by_symbol(sym).unwrap();
                                assert_eq!(fn_meta.return_type, Some(TsTypeHint::Number));
                                assert_eq!(fn_meta.inferred_return_type, PrimitiveType::I32);
                                assert_eq!(fn_meta.params.len(), 2);
                                assert_eq!(
                                    fn_meta.params[0].ts_type,
                                    Some(TsTypeHint::TypedArray(TypedArrayKind::Int32))
                                );
                                if let BindingPatternKind::BindingIdentifier(p0) =
                                    &func.params.items[0].pattern.kind
                                {
                                    let p0_sym = p0.symbol_id.get().unwrap().index() as u32;
                                    assert_eq!(fn_meta.params[0].symbol_id, Some(p0_sym));
                                    assert_eq!(
                                        metadata.binding_by_symbol(p0_sym).unwrap().ts_type,
                                        Some(TsTypeHint::TypedArray(TypedArrayKind::Int32))
                                    );
                                }
                                found_scale = true;
                            }
                        }
                        _ => {}
                    }
                }
                found_factor && found_scale
            },
        )
        .unwrap();
        assert!(verified);
    }
}

#[test]
fn stack_and_owned_execution_agree_on_emitted_errors() {
    for source in [
        "const x:number=1;\n++(1);",
        "function f(a:number){return 1;}\nimport.meta = 0;",
        "const x:number=1;\nasync function g(a=await 1){}",
    ] {
        let kind = SourceKind::TypeScript;
        let goal = ParseGoal::Script;
        let owned = execution_source("case.ts", source, kind, goal)
            .err()
            .unwrap();
        let stack = with_stack_program("case.ts", source, kind, goal, |_, _| ()).unwrap_err();
        assert_eq!(owned, stack);
    }
}
#[test]
fn ascii_trivia_matches_scanner() {
    for suffix in [
        "x",
        "\u{a0}a",
        "\u{2028}x",
        "/* a */ x",
        "// x\ny",
        "#!x",
        "<<<<<<< a",
        "=",
        "*",
        "#",
        "",
    ] {
        for prefix in ["", "  ", "\r\n\t"] {
            let text = format!("{prefix}{suffix}");
            assert_eq!(token_start(&text, 0), tsrs_scanner::skip_trivia(&text, 0));
        }
    }
}

#[test]
fn erasure_preserves_generated_ranges_and_falls_back_for_rewrites() {
    use syntax::GetSpan;
    for (source, direct) in [
        (
            "function sum(n:number):number{let t:number=0;for(let i=0;i<n;i++)t+=i;return t;} sum(4);",
            true,
        ),
        (include_str!("../../benches/tachyon/nbody.ts"), true),
        (include_str!("../../benches/tachyon/fib.ts"), true),
        ("interface X {p:number}\nconst v:X={p:2};v.p;", true),
        ("interface X {p:number}\nconst v:X={p:2};X;", false),
        ("const x:number=(1 as number);", false),
        ("declare const a:number; const b:number=1;", false),
        ("function f<T>(x:T):T{return x;}", false),
        ("function f(x?:number){return x;}", false),
        ("const x: number = 3; const y = x!;", false),
    ] {
        let spans = |v: ProgramView<'_>| v.statements().map(|s| s.span()).collect::<Vec<_>>();
        let (code, _, ranges) = with_program(
            "test.ts",
            source,
            SourceKind::TypeScript,
            ParseGoal::Script,
            |v, _| {
                assert_eq!(v.reuses_typescript(), direct, "{source}");
                spans(v)
            },
        )
        .unwrap();
        let (_, _, expected) = with_program(
            "test.js",
            &code,
            SourceKind::JavaScript,
            ParseGoal::Script,
            |v, _| spans(v),
        )
        .unwrap();
        assert_eq!(ranges, expected);
    }
}
