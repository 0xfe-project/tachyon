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
fn logical(k: K) -> bool {
    matches!(k, K::AmpersandAmpersandToken | K::BarBarToken)
}
fn expression_error(n: Node, source: &str) -> Option<Issue> {
    let issue = |node, msg: &str| {
        let (start, end) = bounds(node, source);
        Some((start, end, msg.into()))
    };
    match n.kind() {
        K::BinaryExpression => {
            let b = n.as_binary_expression();
            let op = b.operator_token.kind();
            if tsrs_ast::is_assignment_operator(op) && !target(b.left, op == K::EqualsToken) {
                return issue(b.right(), "invalid assignment left-hand side");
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
    let mut result = None;
    n.for_each_child(&mut |child| {
        result = expression_error(child, source);
        result.is_some()
    });
    result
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
    expression_error(file.as_node(), source)
}
