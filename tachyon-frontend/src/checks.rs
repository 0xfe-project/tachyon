//! Syntactic diagnostics, before execution syntax projection.
use super::*;
mod context;
mod expr;
pub(crate) use expr::expression_error;
mod modules;
mod stmt;
pub(crate) fn check(
    file: P<SourceFile>,
    filename: &str,
    source: &str,
    goal: ParseGoal,
    issue: Option<(u32, u32, String)>,
    preorder: &[P<tsrs_ast::Node>],
) -> Result<(), Diagnostic> {
    let error = |start: u32, end: u32, message: String| {
        let (line, column) = position(source, start as usize);
        Diagnostic {
            filename: filename.into(),
            line,
            column,
            span: Some(SourceSpan { start, end }),
            message,
        }
    };
    if let Some((s, e, msg)) = context::validate(file, source, goal, preorder)
        .or_else(|| modules::validate(file, source, goal, preorder))
        .or_else(|| expr::validate(file, source, goal))
    {
        return Err(error(s, e, msg));
    }
    if let Some((s, e, msg)) = issue.or_else(|| stmt::validate(file, source, goal)) {
        return Err(error(s, e, msg));
    }
    if let Some(d) = file
        .diagnostics()
        .iter()
        .chain(file.js_diagnostics())
        .find(|d| {
            !matches!(d.code(), 1121 | 1487..=1489)
                || goal == ParseGoal::Module
                || strict_at(file.as_node(), source, d.pos().unwrap_or(0))
        })
    {
        let start = d.pos().unwrap_or(0);
        let rest = source.get(start as usize..).unwrap_or_default();
        let word = rest
            .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_' && ch != '$')
            .next()
            .unwrap_or_default();
        let prefix = source[..start as usize].trim_end();
        let msg = d.localize();
        let msg = match msg.as_str() {
            "';' expected." | "Variable declaration not allowed at this location." => {
                "expecting ';'".into()
            }
            _ if matches!(d.code(), 1260 | 1389)
                && rest
                    .split(|c: char| c.is_whitespace() || matches!(c, ';' | ':' | '='))
                    .next()
                    .unwrap_or("")
                    .contains('\\') =>
            {
                let name = file
                    .statements()
                    .nodes()
                    .iter()
                    .find(|n| n.kind() == tsrs_ast::Kind::DebuggerStatement);
                if name.is_some() {
                    "'debugger' is a reserved identifier".into()
                } else {
                    msg
                }
            }
            "Unterminated string literal." => "unexpected end of string".into(),
            _ if prefix.ends_with("var") => "variable name expected".into(),
            _ if prefix.ends_with("let") || prefix.ends_with("debugger") => "expecting ';'".into(),
            _ if matches!(
                word,
                "debugger"
                    | "if"
                    | "for"
                    | "return"
                    | "instanceof"
                    | "do"
                    | "while"
                    | "break"
                    | "continue"
                    | "switch"
                    | "throw"
                    | "try"
                    | "with"
            ) =>
            {
                return Err(error(
                    start,
                    start + word.len() as u32,
                    format!("unexpected token in expression: '{word}'"),
                ));
            }
            _ => msg,
        };
        return Err(error(start, d.end().unwrap_or(start), msg));
    }
    for &n in file.statements().nodes() {
        use tsrs_ast::Kind;
        if goal != ParseGoal::Module
            && (n.modifier_flags().contains(tsrs_ast::ModifierFlags::Export)
                || matches!(
                    n.kind(),
                    Kind::ExportAssignment | Kind::ImportDeclaration | Kind::ExportDeclaration
                ))
        {
            let start = tsrs_scanner::skip_trivia(source, n.pos().source_offset().unwrap_or(0));
            return Err(error(
                start,
                start + 6,
                format!(
                    "unexpected token in expression: '{}'",
                    if n.kind() == Kind::ImportDeclaration {
                        "import"
                    } else {
                        "export"
                    }
                ),
            ));
        }
    }
    Ok(())
}

fn strict_at(n: P<tsrs_ast::Node>, source: &str, pos: u32) -> bool {
    use tsrs_ast::Kind as K;
    if n.pos().source_offset().is_none_or(|p| p > pos)
        || n.end().source_offset().is_none_or(|p| p < pos)
    {
        return false;
    }
    if matches!(n.kind(), K::ClassDeclaration | K::ClassExpression) {
        return true;
    }
    if n.kind() == K::SourceFile
        || n.kind() == K::Block
            && n.parent().is_some_and(|p| {
                matches!(
                    p.kind(),
                    K::FunctionDeclaration
                        | K::ArrowFunction
                        | K::FunctionExpression
                        | K::MethodDeclaration
                        | K::GetAccessor
                        | K::SetAccessor
                        | K::Constructor
                )
            })
    {
        for &s in n.statements() {
            if s.kind() != K::ExpressionStatement {
                break;
            }
            let Some(lit) = s.expression().filter(|e| e.kind() == K::StringLiteral) else {
                break;
            };
            let start =
                tsrs_scanner::skip_trivia(source, lit.pos().source_offset().unwrap_or_default());
            if matches!(
                source.get(start as usize..lit.end().source_offset().unwrap_or_default() as usize),
                Some("'use strict'" | "\"use strict\"")
            ) {
                return true;
            }
        }
    }
    n.for_each_child(&mut |child| strict_at(child, source, pos))
}

/// TypeScript treats contextual let as a declaration in certain statement
/// slots and propagates NoIn into arrays. Reparse only affected tokens,
/// preserving byte positions; projection recovers the original text.
pub(super) fn recover(file: P<SourceFile>, text: &str) -> Option<String> {
    let mut out = None;
    for diag in file.diagnostics() {
        let pos = diag.pos()? as usize;
        if diag.code() == 1134
            && text[pos..].starts_with('=')
            && let Some(prefix) = text[..pos].trim_end().strip_suffix("let")
            && prefix.trim_end().ends_with('(')
        {
            let i = prefix.len();
            out.get_or_insert_with(|| text.to_owned())
                .replace_range(i..i + 3, "l$t");
        }
        if diag.code() == 1005
            && text.get(pos..pos + 2) == Some("in")
            && diag.localize() == "',' expected."
            && stmt::inside_array(file.as_node(), pos as u32)
        {
            out.get_or_insert_with(|| text.to_owned())
                .replace_range(pos..pos + 2, "< ");
        }
        if text.get(pos..pos + 10) == Some("instanceof")
            && let Some(prefix) = text[..pos].trim_end().strip_suffix("await")
            && prefix
                .chars()
                .next_back()
                .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_' && c != '$')
        {
            let i = prefix.len();
            out.get_or_insert_with(|| text.to_owned())
                .replace_range(i..i + 5, "aw$it");
        }
    }
    fn visit(n: P<tsrs_ast::Node>, text: &str, out: &mut Option<String>) {
        use tsrs_ast::Kind as K;
        if n.kind() == K::VariableStatement
            && n.parent().is_some_and(|p| {
                matches!(
                    p.kind(),
                    K::IfStatement
                        | K::WhileStatement
                        | K::ForStatement
                        | K::DoStatement
                        | K::WithStatement
                        | K::LabeledStatement
                )
            })
        {
            let i = tsrs_scanner::skip_trivia(text, n.pos().source_offset().unwrap_or_default())
                as usize;
            if text[i..].starts_with("let\n") || text[i..].starts_with("let\r") {
                out.get_or_insert_with(|| text.to_owned())
                    .replace_range(i..i + 3, "l$t");
            }
        }
        n.for_each_child(&mut |c| {
            visit(c, text, out);
            false
        });
    }
    if text.contains("let\n") || text.contains("let\r") {
        visit(file.as_node(), text, &mut out);
    }
    out
}

// The Stack IR resolver binds emitted JS itself. Keep exactly the same preorder
// and diagnostic precedence without constructing a second metadata graph.
pub(super) fn emitted(
    file: P<SourceFile>,
    filename: &str,
    source: &str,
    goal: ParseGoal,
) -> Result<(), Diagnostic> {
    let mut todo = vec![file.as_node()];
    let mut issue = None;
    let mut nodes = Vec::with_capacity(file.node_count.get());
    while let Some(n) = todo.pop() {
        nodes.push(n);
        if issue.is_none() {
            issue = expression_error(n, source);
        }
        let base = todo.len();
        n.for_each_child(&mut |child| {
            todo.push(child);
            false
        });
        todo[base..].reverse();
    }
    check(file, filename, source, goal, issue, &nodes)
}
