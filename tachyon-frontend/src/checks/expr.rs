//! ECMAScript expression restrictions not enforced by the TypeScript parser.
use super::*;
use tsrs_ast::{Kind as K, NodeFlags};
type Node = P<tsrs_ast::Node>;
type Issue = (u32, u32, String);
fn bounds(n: Node, source: &str) -> (u32, u32) {
    let end = n.end().source_offset().unwrap_or_default();
    (
        tsrs_scanner::skip_trivia(source, n.pos().source_offset().unwrap_or(end)).min(end),
        end,
    )
}
fn text(n: Node, source: &str) -> &str {
    let (a, b) = bounds(n, source);
    source.get(a as usize..b as usize).unwrap_or_default()
}
fn target(mut n: Node, pattern: bool) -> bool {
    while n.kind() == K::ParenthesizedExpression {
        let Some(child) = n.expression() else {
            return false;
        };
        n = child;
    }
    !n.flags().contains(NodeFlags::OptionalChain)
        && (matches!(
            n.kind(),
            K::Identifier | K::PropertyAccessExpression | K::ElementAccessExpression
        ) || pattern
            && matches!(
                n.kind(),
                K::ArrayLiteralExpression | K::ObjectLiteralExpression
            ))
}
fn invalid_pattern(n: Node, source: &str) -> Option<Issue> {
    let elements = match n.kind() {
        K::ArrayLiteralExpression => n.elements(),
        K::ObjectLiteralExpression => n.as_object_literal_expression().properties.nodes(),
        _ => return None,
    };
    for (i, &item) in elements.iter().enumerate() {
        let (start, end) = bounds(item, source);
        let err = |msg: &str| Some((start, end, msg.to_string()));
        let mut leaf = match item.kind() {
            K::OmittedExpression => continue,
            K::SpreadElement | K::SpreadAssignment => {
                if i + 1 != elements.len() {
                    return err("rest element must be the last one");
                }
                let value = item.expression()?;
                if value.pos() == value.end() {
                    return err("missing binding pattern...");
                }
                if value.kind() == K::BinaryExpression
                    && value.as_binary_expression().operator_token.kind() == K::EqualsToken
                {
                    return err("rest element cannot have a default value");
                }
                value
            }
            K::ShorthandPropertyAssignment => item.name()?,
            K::PropertyAssignment => item.initializer()?,
            _ => item,
        };
        if leaf.kind() == K::BinaryExpression
            && leaf.as_binary_expression().operator_token.kind() == K::EqualsToken
        {
            leaf = leaf.as_binary_expression().left;
        }
        if !target(leaf, true) {
            return err("invalid destructuring target");
        }
        if leaf.kind() == K::Identifier && matches!(leaf.text(), "eval" | "arguments") {
            let mut root = n;
            while let Some(p) = root.parent() {
                root = p;
            }
            if super::strict_at(root, source, start) {
                return err("invalid destructuring target");
            }
        }
        if let Some(issue) = invalid_pattern(leaf, source) {
            return Some(issue);
        }
    }
    None
}
fn logical(k: K) -> bool {
    matches!(k, K::AmpersandAmpersandToken | K::BarBarToken)
}
pub(crate) fn expression_error(n: Node, source: &str) -> Option<Issue> {
    let issue = |node, msg: &str| {
        let (start, end) = bounds(node, source);
        Some((start, end, msg.into()))
    };
    if let Some(message) = super::stmt::check_node(n) {
        return issue(n, message);
    }
    match n.kind() {
        K::BinaryExpression => {
            let b = n.as_binary_expression();
            let op = b.operator_token.kind();
            if tsrs_ast::is_assignment_operator(op) && !target(b.left, op == K::EqualsToken) {
                return issue(b.right(), "invalid assignment left-hand side");
            }
            if op == K::EqualsToken
                && let Some(issue) = invalid_pattern(b.left, source)
            {
                return Some(issue);
            }
            if logical(op) || op == K::QuestionQuestionToken {
                for child in [b.left, b.right()] {
                    if child.kind() == K::BinaryExpression {
                        let other = child.as_binary_expression().operator_token.kind();
                        if (logical(op) && other == K::QuestionQuestionToken)
                            || (logical(other) && op == K::QuestionQuestionToken)
                        {
                            return issue(
                                b.operator_token,
                                "cannot mix '??' with '&&' or '||' without parentheses",
                            );
                        }
                    }
                }
            }
        }
        K::ForInStatement | K::ForOfStatement => {
            let i = n.as_for_in_or_of_statement().initializer;
            if let Some(issue) = invalid_pattern(i, source) {
                return Some(issue);
            }
            if i.kind() != K::VariableDeclarationList && !target(i, true) {
                return issue(i, "invalid assignment left-hand side");
            }
        }
        K::PrefixUnaryExpression | K::PostfixUnaryExpression => {
            let (op, operand) = if n.kind() == K::PrefixUnaryExpression {
                let u = n.as_prefix_unary_expression();
                (u.operator, u.operand)
            } else {
                let u = n.as_postfix_unary_expression();
                (u.operator, u.operand)
            };
            if matches!(op, K::PlusPlusToken | K::MinusMinusToken) && !target(operand, false) {
                return issue(operand, "invalid increment/decrement operand");
            }
        }
        K::MetaProperty => {
            let m = n.as_meta_property();
            if m.keyword_token == K::NewKeyword && text(m.name, source) != "target" {
                return issue(m.name, "expecting target");
            }
        }
        K::PrivateIdentifier => {
            if let Some(p) = n.parent()
                && !matches!(
                    p.kind(),
                    K::PropertyAccessExpression
                        | K::PropertyDeclaration
                        | K::MethodDeclaration
                        | K::GetAccessor
                        | K::SetAccessor
                )
                && !(p.kind() == K::BinaryExpression
                    && p.as_binary_expression().operator_token.kind() == K::InKeyword
                    && p.as_binary_expression().left == n)
            {
                return issue(
                    n,
                    &format!("unexpected token in expression: '{}'", text(n, source)),
                );
            }
        }
        K::CallExpression => {
            if n.expression().is_some_and(|e| e.kind() == K::ImportKeyword) {
                let args = n.arguments();
                if args.is_empty() {
                    let (_, end) = bounds(n, source);
                    return Some((
                        end.saturating_sub(1),
                        end,
                        "unexpected token in expression: ')'".into(),
                    ));
                }
                for &arg in args {
                    if arg.kind() == K::SpreadElement {
                        return issue(arg, "unexpected token in expression: '...'");
                    }
                }
                if args.len() > 2 {
                    return issue(args[2], "expecting ')'");
                }
            }
        }
        K::ArrayBindingPattern | K::ObjectBindingPattern => {
            let elements = n.elements();
            for (i, &el) in elements.iter().enumerate() {
                if el.kind() != K::BindingElement {
                    continue;
                }
                let be = el.as_binding_element();
                if be.dot_dot_dot_token().is_some() {
                    if i + 1 != elements.len() {
                        return issue(el, "rest element must be the last one");
                    }
                    let (_, el_end) = bounds(el, source);
                    let next = tsrs_scanner::skip_trivia(source, el_end) as usize;
                    if source.as_bytes().get(next) == Some(&b',') {
                        return issue(el, "rest element must be the last one");
                    }
                    if let Some(init) = be.initializer() {
                        let name = be.name()?;
                        let (_, name_end) = bounds(name, source);
                        let eq_pos = tsrs_scanner::skip_trivia(source, name_end);
                        if name.kind() == K::Identifier {
                            return Some((
                                eq_pos,
                                bounds(init, source).1,
                                "rest element must be the last one".into(),
                            ));
                        }
                        return issue(name, "rest element cannot have a default value");
                    }
                }
            }
        }
        K::FunctionDeclaration
        | K::FunctionExpression
        | K::ArrowFunction
        | K::MethodDeclaration
        | K::Constructor
        | K::GetAccessor
        | K::SetAccessor => {
            let params = n.parameters();
            for (i, &p) in params.iter().enumerate() {
                let decl = p.as_parameter_declaration();
                if decl.dot_dot_dot_token().is_some() {
                    if i + 1 != params.len() {
                        return issue(p, "rest element must be the last one");
                    }
                    let (_, p_end) = bounds(p, source);
                    let next = tsrs_scanner::skip_trivia(source, p_end) as usize;
                    if source.as_bytes().get(next) == Some(&b',') {
                        return issue(p, "rest element must be the last one");
                    }
                    if decl.initializer().is_some() {
                        return issue(p, "rest element cannot have a default value");
                    }
                }
            }
        }
        K::ClassDeclaration | K::ClassExpression => {
            let mut names = std::collections::HashMap::new();
            for &member in n.members() {
                let Some(key) = member.name() else { continue };
                if key.kind() != K::PrivateIdentifier {
                    continue;
                }
                let mask = match member.kind() {
                    K::GetAccessor => 1,
                    K::SetAccessor => 2,
                    _ => 3,
                };
                let flags = names.entry(key.text()).or_insert(0);
                if *flags & mask != 0 {
                    return issue(key, "private class field is already defined");
                }
                *flags |= mask;
            }
        }
        _ => {}
    }
    None
}
// TypeScript unconditionally rejects legacy numbers and escapes. In JS this
// depends on the enclosing directive prologue, including directives *after*
// the literal. Backticks never allow these escapes in untagged templates.
fn allows_legacy(n: Node, source: &str, offset: u32) -> bool {
    let (start, end) = bounds(n, source);
    if offset < start || offset >= end {
        return false;
    }
    if matches!(n.kind(), K::NumericLiteral | K::StringLiteral) {
        return true;
    }
    n.for_each_child(&mut |child| allows_legacy(child, source, offset))
}
pub(super) fn validate(file: P<SourceFile>, source: &str, _goal: ParseGoal) -> Option<Issue> {
    for d in file.diagnostics() {
        let start = d.pos().unwrap_or_default();
        let end = d.end().unwrap_or(start);
        if d.code() == 17006 {
            return Some((
                start,
                end,
                "unparenthesized unary expression can't appear on the left-hand side of '**'"
                    .into(),
            ));
        }
        if !matches!(d.code(), 1121 | 1487..=1489) {
            break;
        }
        if allows_legacy(file.as_node(), source, start) {
            continue;
        }
        if matches!(d.code(), 1487 | 1488) {
            return Some((
                start,
                end,
                "malformed escape sequence in string literal".into(),
            ));
        }
        return Some((start, end, d.localize()));
    }
    None
}
