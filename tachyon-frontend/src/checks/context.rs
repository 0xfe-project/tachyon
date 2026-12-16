//! Contextual keywords are interpreted in their enclosing lexical context.
use super::*;
use tsrs_ast::{Kind as K, ModifierFlags as M};
type N = P<tsrs_ast::Node>;
type Failure = Option<(u32, u32, String)>;
#[derive(Default, Clone, Copy)]
struct Context {
    asynchronous: bool,
    generator: bool,
    strict: bool,
    parameter: bool,
    static_block: bool,
    arrow_parent: Option<(bool, bool)>,
}
fn start(n: N, s: &str) -> u32 {
    tsrs_scanner::skip_trivia(s, n.pos().source_offset().unwrap_or_default())
}
fn raw(n: N, s: &str) -> &str {
    s.get(start(n, s) as usize..n.end().source_offset().unwrap_or_default() as usize)
        .unwrap_or_default()
}
fn strict(list: &[N]) -> bool {
    list.iter()
        .take_while(|n| {
            n.kind() == K::ExpressionStatement
                && n.expression().is_some_and(|v| v.kind() == K::StringLiteral)
        })
        .any(|n| n.expression().unwrap().text() == "use strict")
}
pub(super) fn validate(
    file: P<SourceFile>,
    source: &str,
    goal: ParseGoal,
    preorder: &[N],
) -> Failure {
    if !source.contains("await")
        && !source.contains("async")
        && !source.contains("yield")
        && !source.contains("\\u")
    {
        return None;
    }
    // tsrs sometimes recovers a contextual parameter as a call argument.
    if let Some(d) = file.diagnostics().first() {
        let p = d.pos()?;
        let token = source.get(p as usize..)?;
        let prefix = source[..p as usize].trim_end();
        if prefix.ends_with("async")
            && (token.starts_with("yield") || token.starts_with("await"))
            && token[5..].trim_start().starts_with("=>")
        {
            let message = if prefix[..prefix.len() - 5].trim_end().ends_with('=') {
                "expecting ','"
            } else {
                "expecting ';'"
            };
            return Some((p, p + 5, message.into()));
        }
        if token.starts_with("in") && d.localize() == "'of' expected." {
            return Some((p, p + 2, "'for await' loop should be used with 'of'".into()));
        }
        if token.starts_with("=>")
            && let Some(list) = source[..p as usize].trim_end().strip_suffix(')')
            && let Some((before, word)) = list.rsplit_once('(')
            && before.trim_end().ends_with("async")
            && matches!(word.trim(), "yield" | "await")
        {
            return Some((
                before.len() as u32 + 1,
                p - 1,
                "missing formal parameter".into(),
            ));
        }
    }
    // Escapes may occur only in strings. Rule out every node kind that can
    // raise a context error before building the nested async/generator state.
    if !preorder.iter().any(|n| match n.kind() {
        K::ForOfStatement
        | K::ForInStatement
        | K::MethodDeclaration
        | K::Constructor
        | K::GetAccessor
        | K::SetAccessor
        | K::AwaitExpression
        | K::YieldExpression => true,
        K::Identifier => matches!(n.text(), "yield" | "await"),
        _ => false,
    }) {
        return None;
    }
    let module = goal == ParseGoal::Module;
    let root = Context {
        strict: module || strict(file.statements().nodes()),
        asynchronous: module,
        ..Default::default()
    };
    visit(file.as_node(), K::SourceFile, source, root)
}
fn visit(n: N, parent: K, s: &str, mut cx: Context) -> Failure {
    let fail = |v: N, msg: &str| {
        Some((
            start(v, s),
            v.end().source_offset().unwrap_or_default(),
            msg.to_owned(),
        ))
    };
    match n.kind() {
        K::ClassDeclaration | K::ClassExpression => cx.strict = true,
        K::ClassStaticBlockDeclaration => cx.static_block = true,
        K::ForOfStatement | K::ForInStatement => {
            let head = n.as_for_in_or_of_statement();
            if let Some(token) = head.await_modifier {
                if n.kind() != K::ForOfStatement {
                    return fail(token, "'for await' loop should be used with 'of'");
                }
                if !cx.asynchronous || raw(token, s) != "await" {
                    return fail(token, "expecting '('");
                }
                if head.initializer.kind() == K::VariableDeclarationList
                    && head
                        .initializer
                        .as_variable_declaration_list()
                        .declarations
                        .nodes()
                        .iter()
                        .any(|v| v.initializer().is_some())
                {
                    return fail(head.initializer, "invalid for-of initializer");
                }
            } else if n.kind() == K::ForOfStatement && raw(head.initializer, s) == "async" {
                return fail(
                    head.initializer,
                    "'for of' expression cannot start with 'async'",
                );
            }
        }
        K::FunctionDeclaration
        | K::FunctionExpression
        | K::ArrowFunction
        | K::MethodDeclaration
        | K::Constructor
        | K::GetAccessor
        | K::SetAccessor => {
            let a = n.modifier_flags().contains(M::Async);
            let g = match n.kind() {
                K::FunctionExpression => n.as_function_expression().asterisk_token(),
                K::FunctionDeclaration => n.as_function_declaration().asterisk_token(),
                K::MethodDeclaration => n.as_method_declaration().asterisk_token(),
                _ => None,
            }
            .is_some();
            if (n.kind() == K::Constructor && !n.modifier_flags().contains(M::Static)
                || matches!(n.kind(), K::GetAccessor | K::SetAccessor))
                && a
            {
                return fail(n, "invalid method name");
            }
            if let Some(name) = n.name().filter(|v| v.kind() == K::Identifier) {
                let text = name.text();
                match n.kind() {
                    K::FunctionDeclaration
                        if text == "yield" && (cx.generator || cx.strict)
                            || text == "await" && cx.asynchronous =>
                    {
                        return fail(name, "function name expected");
                    }
                    K::FunctionExpression
                        if text == "yield"
                            && (cx.strict || g && (!cx.generator || raw(name, s) != "yield")) =>
                    {
                        return fail(name, "'yield' is a reserved identifier");
                    }
                    K::FunctionExpression
                        if text == "await"
                            && a
                            && (!cx.asynchronous || raw(name, s) != "await") =>
                    {
                        return fail(name, "'await' is a reserved identifier");
                    }
                    K::MethodDeclaration
                        if g && text == "async"
                            && !s[tsrs_scanner::skip_trivia(s, name.end().source_offset()?)
                                as usize..]
                                .starts_with('(') =>
                    {
                        return fail(name, "invalid property name");
                    }
                    K::MethodDeclaration
                        if matches!(parent, K::ClassDeclaration | K::ClassExpression) =>
                    {
                        let st = n.modifier_flags().contains(M::Static);
                        if st && text == "prototype" || !st && text == "constructor" && (g || a) {
                            return fail(name, "invalid method name");
                        }
                    }
                    _ => {}
                }
            }
            let arrow = n.kind() == K::ArrowFunction;
            for &p in n.parameters() {
                if let Some(id) = p.name().filter(|v| v.kind() == K::Identifier) {
                    let word = id.text();
                    if !matches!(word, "yield" | "await") {
                        continue;
                    }
                    let before = s.get(start(n, s) as usize..start(id, s) as usize)?;
                    let single = arrow && a && !before.contains('(');
                    let (outer_async, outer_generator) = cx
                        .arrow_parent
                        .filter(|_| single && cx.parameter)
                        .unwrap_or_default();
                    let inherited = arrow
                        && match word {
                            "await" => cx.asynchronous || cx.static_block || outer_async,
                            _ => cx.generator || outer_generator,
                        };
                    if inherited
                        || word == "yield" && (g || cx.strict)
                        || word == "await" && a && !single
                    {
                        if arrow && !a && word == "await" && before.is_empty() {
                            let pos = tsrs_scanner::skip_trivia(s, id.end().source_offset()?);
                            return Some((
                                pos,
                                pos + 2,
                                "unexpected token in expression: '=>'".into(),
                            ));
                        }
                        if single {
                            return fail(
                                id,
                                if cx.parameter {
                                    "expecting ','"
                                } else {
                                    "expecting ';'"
                                },
                            );
                        }
                        if raw(id, s) != word {
                            return fail(id, &format!("'{word}' is a reserved identifier"));
                        }
                        return fail(id, "missing formal parameter");
                    }
                }
            }
            cx = Context {
                asynchronous: a,
                arrow_parent: arrow.then_some((cx.asynchronous || cx.static_block, cx.generator)),
                generator: g,
                strict: cx.strict
                    || n.body()
                        .is_some_and(|b| b.kind() == K::Block && strict(b.statements())),
                ..Default::default()
            };
        }
        K::Parameter => cx.parameter = true,
        K::AwaitExpression if cx.parameter && cx.asynchronous => {
            return fail(n, "await in default expression");
        }
        K::YieldExpression if cx.parameter && cx.generator => {
            return fail(n, "yield in default expression");
        }
        K::Identifier
            if n.text() == "yield"
                && (cx.generator || cx.strict)
                && matches!(
                    parent,
                    K::VoidExpression
                        | K::BinaryExpression
                        | K::ShorthandPropertyAssignment
                        | K::VariableDeclaration
                ) =>
        {
            return fail(n, "unexpected token in expression: 'yield'");
        }
        _ => {}
    }
    let mut failure = None;
    n.for_each_child(&mut |child| {
        failure = visit(child, n.kind(), s, cx);
        failure.is_some()
    });
    failure
}
