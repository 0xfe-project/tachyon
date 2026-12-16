//! ECMAScript statement boundaries and object-literal cover grammar.
use super::*;
use tsrs_ast::{Kind as K, Node, NodeFlags};
type N = P<Node>;

// A shorthand initializer is valid only if its containing object becomes
// an assignment pattern (possibly nested in other patterns).
fn in_pattern(mut n: N) -> bool {
    while let Some(parent) = n.parent() {
        match parent.kind() {
            K::ObjectLiteralExpression | K::ArrayLiteralExpression | K::ParenthesizedExpression => {
            }
            K::PropertyAssignment if parent.initializer() == Some(n) => {}
            K::BinaryExpression => {
                let b = parent.as_binary_expression();
                return b.left == n && b.operator_token.kind() == K::EqualsToken;
            }
            K::ForInStatement | K::ForOfStatement => return parent.initializer() == Some(n),
            _ => return false,
        }
        n = parent;
    }
    false
}

fn check_node(n: N) -> Option<&'static str> {
    match n.kind() {
        K::VariableStatement
            if matches!(
                n.parent()?.kind(),
                K::IfStatement
                    | K::ForStatement
                    | K::ForInStatement
                    | K::ForOfStatement
                    | K::WhileStatement
                    | K::DoStatement
                    | K::WithStatement
                    | K::LabeledStatement
            ) =>
        {
            let flags = n.as_variable_statement().declaration_list.flags();
            if flags.contains(NodeFlags::Const) || flags.contains(NodeFlags::Let) {
                return Some("lexical declarations can't appear in single-statement context");
            }
        }
        K::ShorthandPropertyAssignment
            if n.as_shorthand_property_assignment()
                .object_assignment_initializer()
                .is_some()
                && !in_pattern(n) =>
        {
            return Some("invalid shorthand property initializer");
        }
        K::PrivateIdentifier
            if n.parent()?.name() == Some(n)
                && n.parent()?.parent()?.kind() == K::ObjectLiteralExpression =>
        {
            return Some("invalid property name");
        }
        _ => {}
    }
    None
}

pub(super) fn validate(
    file: P<SourceFile>,
    source: &str,
    _goal: ParseGoal,
) -> Option<(u32, u32, String)> {
    if let Some(d) = file.diagnostics().first() {
        let start = d.pos()?;
        let end = d.end().unwrap_or(start);
        let token = source.get(start as usize..end as usize)?;
        let message = match d.localize().as_str() {
            "'case' or 'default' expected." => "invalid switch statement".into(),
            "':' expected." => "expecting ':'".into(),
            "'try' expected." | "Expression expected." if !token.is_empty() => {
                format!("unexpected token in expression: '{token}'")
            }
            "',' expected." if inside_array(file.as_node(), start) => "expecting ']'".into(),
            _ => return None,
        };
        return Some((start, end, message));
    }
    visit(file.as_node(), source)
}
fn visit(n: N, source: &str) -> Option<(u32, u32, String)> {
    if let Some(message) = check_node(n) {
        let start = tsrs_scanner::skip_trivia(source, n.pos().source_offset()?);
        return Some((start, n.end().source_offset()?, message.into()));
    }
    let mut error = None;
    n.for_each_child(&mut |child| {
        error = visit(child, source);
        error.is_some()
    });
    error
}
pub(super) fn inside_array(n: N, off: u32) -> bool {
    if n.pos().source_offset().is_none_or(|p| p > off)
        || n.end().source_offset().is_none_or(|p| p <= off)
    {
        return false;
    }
    n.kind() == K::ArrayLiteralExpression || n.for_each_child(&mut |child| inside_array(child, off))
}
