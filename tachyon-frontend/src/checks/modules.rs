//! Import expressions and module-only early errors.
use super::*;
use tsrs_ast::{Kind as K, Node};

type Issue = (u32, u32, String);

pub(super) fn validate(file: P<SourceFile>, source: &str, goal: ParseGoal) -> Option<Issue> {
    let module = goal == ParseGoal::Module;
    let start =
        |n: P<Node>| tsrs_scanner::skip_trivia(source, n.pos().source_offset().unwrap_or(0));
    if let Some(d) = file.diagnostics().first() {
        let pos = d.pos()?;
        let end = d.end().unwrap_or(pos);
        let token = source.get(pos as usize..end as usize)?;
        // An invalid body or parameter list cannot supersede an earlier duplicate header.
        if module {
            let mut functions = std::collections::HashSet::new();
            for &stmt in file.statements().nodes() {
                if start(stmt) > pos {
                    break;
                }
                if stmt.kind() == K::FunctionDeclaration
                    && let Some(name) = stmt.name()
                    && name.kind() == K::Identifier
                    && !name.text().is_empty()
                    && !functions.insert(name.text())
                {
                    let header = tsrs_scanner::skip_trivia(source, name.end().source_offset()?);
                    if header <= pos {
                        return Some((
                            header,
                            header,
                            "invalid redefinition of global identifier in module code".into(),
                        ));
                    }
                }
            }
        }
        match d.code() {
            1478 => return Some((pos, end, "identifier expected".into())),
            1109 if token == "import" => {
                let next = tsrs_scanner::skip_trivia(source, end);
                return Some((next, next, "expecting '('".into()));
            }
            1109 if module && matches!(token, "var" | "const" | "let") => {
                return Some((
                    pos,
                    end,
                    format!("unexpected token in expression: '{token}'"),
                ));
            }
            _ => {}
        }
    }
    if !module && !source.contains("import") && !source.contains('\\') {
        return None;
    }
    fn visit(n: P<Node>, source: &str, module: bool) -> Option<Issue> {
        let start = |node: P<Node>| {
            tsrs_scanner::skip_trivia(source, node.pos().source_offset().unwrap_or(0))
        };
        match n.kind() {
            K::ImportKeyword if n.end().source_offset()? - start(n) > 6 => {
                return Some((
                    start(n),
                    n.end().source_offset()?,
                    "'import' is a reserved identifier".into(),
                ));
            }
            K::MetaProperty
                if n.as_meta_property().keyword_token == K::ImportKeyword
                    && tsrs_ast::is_assignment_target(n) =>
            {
                return Some((
                    start(n),
                    n.end().source_offset()?,
                    "invalid assignment left-hand side".into(),
                ));
            }
            K::ImportAttribute if n.as_import_attribute().value.kind() != K::StringLiteral => {
                return Some((start(n), n.end().source_offset()?, "string expected".into()));
            }
            K::LabeledStatement if module && n.label()?.text() == "await" => {
                let label = n.label()?;
                let end = label.end().source_offset()?;
                if end - start(label) > 5 {
                    return Some((start(label), end, "'await' is a reserved identifier".into()));
                }
                let colon = tsrs_scanner::skip_trivia(source, end);
                return Some((
                    colon,
                    colon + 1,
                    "unexpected token in expression: ':'".into(),
                ));
            }
            _ => {}
        }
        let mut issue = None;
        n.for_each_child(&mut |child| {
            issue = visit(child, source, module);
            issue.is_some()
        });
        issue
    }
    if !module && !source.contains("import") && !source.contains("\\u") {
        return None;
    }
    visit(file.as_node(), source, module)
}
