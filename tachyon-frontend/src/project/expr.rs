//! Translate expressions without retaining references into the tsrs arena.
use super::*;
use Expression as E;

impl Project<'_> {
    pub(super) fn expr(&self, n: N) -> Expression {
        let inner = self.expr_node(n);
        if !n.flags().contains(tsrs_ast::NodeFlags::OptionalChain) {
            return inner;
        }
        let expression = match inner {
            E::CallExpression(x) => ChainElement::CallExpression(x),
            E::StaticMemberExpression(x) => ChainElement::StaticMemberExpression(x),
            E::ComputedMemberExpression(x) => ChainElement::ComputedMemberExpression(x),
            E::PrivateFieldExpression(x) => ChainElement::PrivateFieldExpression(x),
            other => return other,
        };
        E::ChainExpression(Box::new(ChainExpression {
            span: self.span(n),
            expression,
        }))
    }
    fn expr_node(&self, n: N) -> Expression {
        use Kind as K;
        match n.kind() {
            K::Identifier => return E::Identifier(Box::new(self.reference(n))),
            K::NumericLiteral => return E::NumericLiteral(Box::new(self.number_literal(n))),
            K::StringLiteral => return E::StringLiteral(Box::new(self.text_literal(n))),
            K::BinaryExpression => return self.binary(n),
            _ => {}
        }
        let span = self.span(n);
        match n.kind() {
            K::BigIntLiteral => E::BigIntLiteral(Box::new(BigIntLiteral {
                span,
                value: n.text().trim_end_matches('n').replace('_', ""),
            })),
            K::RegularExpressionLiteral => {
                let raw = self.raw(n);
                let (text, suffix) = raw
                    .strip_prefix('/')
                    .unwrap_or(raw)
                    .rsplit_once('/')
                    .unwrap_or((raw, ""));
                let mut flags = 0u8;
                for b in suffix.bytes() {
                    let Some(i) = b"dgimsuvy".iter().position(|&x| x == b) else {
                        return E::Unsupported(Box::new(Unsupported { span }));
                    };
                    if flags & (1 << i) != 0 {
                        return E::Unsupported(Box::new(Unsupported { span }));
                    }
                    flags |= 1 << i;
                }
                E::RegExpLiteral(Box::new(RegExpLiteral {
                    span,
                    regex: Regex {
                        pattern: RegexPattern { text: text.into() },
                        flags: RegExpFlags(flags),
                    },
                }))
            }
            K::TrueKeyword | K::FalseKeyword => E::BooleanLiteral(Box::new(BooleanLiteral {
                span,
                value: n.kind() == K::TrueKeyword,
            })),
            K::NullKeyword => E::NullLiteral(Box::new(NullLiteral { span })),
            K::ThisKeyword => E::ThisExpression(Box::new(ThisExpression { span })),
            K::SuperKeyword => E::Super(Box::new(Super { span })),
            K::FunctionExpression => E::FunctionExpression(Box::new(self.function(n))),
            K::ArrowFunction => E::ArrowFunctionExpression(Box::new(self.arrow(n))),
            K::ClassExpression => E::ClassExpression(Box::new(self.class(n))),
            K::ParenthesizedExpression => {
                E::ParenthesizedExpression(Box::new(ParenthesizedExpression {
                    span,
                    expression: self.expr(n.expression().unwrap()),
                }))
            }
            K::AsExpression
            | K::NonNullExpression
            | K::TypeAssertionExpression
            | K::SatisfiesExpression => self.expr(n.expression().unwrap()),

            K::ConditionalExpression => {
                let c = n.as_conditional_expression();
                E::ConditionalExpression(Box::new(ConditionalExpression {
                    span,
                    test: self.expr(c.condition),
                    consequent: self.expr(c.when_true),
                    alternate: self.expr(c.when_false),
                }))
            }
            K::TypeOfExpression | K::VoidExpression | K::DeleteExpression => {
                let operator = match n.kind() {
                    K::TypeOfExpression => UnaryOperator::Typeof,
                    K::VoidExpression => UnaryOperator::Void,
                    _ => UnaryOperator::Delete,
                };
                E::UnaryExpression(Box::new(UnaryExpression {
                    span,
                    operator,
                    argument: self.expr(n.expression().unwrap()),
                }))
            }
            K::PrefixUnaryExpression | K::PostfixUnaryExpression => {
                let prefix = n.kind() == K::PrefixUnaryExpression;
                let (op, arg) = if prefix {
                    let u = n.as_prefix_unary_expression();
                    (u.operator, u.operand)
                } else {
                    let u = n.as_postfix_unary_expression();
                    (u.operator, u.operand)
                };
                if matches!(op, K::PlusPlusToken | K::MinusMinusToken) {
                    let operator = if op == K::PlusPlusToken {
                        UpdateOperator::Increment
                    } else {
                        UpdateOperator::Decrement
                    };
                    E::UpdateExpression(Box::new(UpdateExpression {
                        span,
                        operator,
                        prefix,
                        argument: self.simple_target(arg),
                    }))
                } else {
                    let operator = match op {
                        K::MinusToken => UnaryOperator::UnaryNegation,
                        K::PlusToken => UnaryOperator::UnaryPlus,
                        K::ExclamationToken => UnaryOperator::LogicalNot,
                        _ => UnaryOperator::BitwiseNot,
                    };
                    E::UnaryExpression(Box::new(UnaryExpression {
                        span,
                        operator,
                        argument: self.expr(arg),
                    }))
                }
            }
            K::AwaitExpression => E::AwaitExpression(Box::new(AwaitExpression {
                span,
                argument: self.expr(n.expression().unwrap()),
            })),
            K::YieldExpression => E::YieldExpression(Box::new(YieldExpression {
                span,
                argument: n.expression().map(|x| self.expr(x)),
                delegate: n.as_yield_expression().asterisk_token.is_some(),
            })),
            K::PropertyAccessExpression => {
                let m = n.as_property_access_expression();
                let object = self.expr_node(m.expression);
                let optional = n.question_dot_token().is_some();
                if m.name.kind() == K::PrivateIdentifier {
                    E::PrivateFieldExpression(Box::new(PrivateFieldExpression {
                        span,
                        optional,
                        object,
                        field: self.private_key(m.name),
                    }))
                } else {
                    E::StaticMemberExpression(Box::new(StaticMemberExpression {
                        span,
                        optional,
                        object,
                        property: IdentifierName {
                            span: self.span(m.name),
                            name: m.name.text().into(),
                        },
                    }))
                }
            }
            K::ElementAccessExpression => {
                let m = n.as_element_access_expression();
                E::ComputedMemberExpression(Box::new(ComputedMemberExpression {
                    span,
                    optional: n.question_dot_token().is_some(),
                    object: self.expr_node(m.expression),
                    expression: self.expr(m.argument_expression),
                }))
            }
            K::MetaProperty => {
                let m = n.as_meta_property();
                let keyword = if m.keyword_token == K::NewKeyword {
                    "new"
                } else {
                    "import"
                };
                E::MetaProperty(Box::new(MetaProperty {
                    span,
                    meta: IdentifierName {
                        span: Span::new(span.start, span.start + keyword.len() as u32),
                        name: keyword.into(),
                    },
                    property: IdentifierName {
                        span: self.span(m.name),
                        name: m.name.text().into(),
                    },
                }))
            }
            K::CallExpression | K::NewExpression => {
                let callee = n.expression().unwrap();
                if callee.kind() == K::ImportKeyword {
                    let Some(&src) = n.arguments().first() else {
                        return E::Unsupported(Box::new(Unsupported { span }));
                    };
                    return E::ImportExpression(Box::new(ImportExpression {
                        span,
                        source: self.expr(src),
                        options: n.arguments().get(1).map(|&x| self.expr(x)),
                    }));
                }
                let arguments = n
                    .arguments()
                    .iter()
                    .map(|&arg| {
                        if arg.kind() == K::SpreadElement {
                            Argument::SpreadElement(Box::new(self.spread_expr(arg)))
                        } else {
                            Argument::Expression(self.expr(arg))
                        }
                    })
                    .collect();
                let callee = self.expr_node(callee);
                if n.kind() == K::NewExpression {
                    E::NewExpression(Box::new(NewExpression {
                        span,
                        callee,
                        arguments,
                    }))
                } else {
                    E::CallExpression(Box::new(CallExpression {
                        span,
                        callee,
                        arguments,
                        optional: n.question_dot_token().is_some(),
                    }))
                }
            }
            K::ArrayLiteralExpression => {
                let elements = n
                    .elements()
                    .iter()
                    .map(|&el| match el.kind() {
                        K::SpreadElement => {
                            ArrayExpressionElement::SpreadElement(Box::new(self.spread_expr(el)))
                        }
                        K::OmittedExpression => {
                            ArrayExpressionElement::Elision(Box::new(Elision {
                                span: self.span(el),
                            }))
                        }
                        _ => ArrayExpressionElement::Expression(self.expr(el)),
                    })
                    .collect();
                E::ArrayExpression(Box::new(ArrayExpression { span, elements }))
            }
            K::ObjectLiteralExpression => {
                let properties = n
                    .as_object_literal_expression()
                    .properties
                    .nodes()
                    .iter()
                    .map(|&p| self.object_entry(p))
                    .collect();
                E::ObjectExpression(Box::new(ObjectExpression { span, properties }))
            }
            K::NoSubstitutionTemplateLiteral | K::TemplateExpression => {
                E::TemplateLiteral(Box::new(self.template_expr(n)))
            }
            K::TaggedTemplateExpression => {
                let t = n.as_tagged_template_expression();
                E::TaggedTemplateExpression(Box::new(TaggedTemplateExpression {
                    span,
                    tag: self.expr(t.tag),
                    quasi: self.template_expr(t.template),
                }))
            }
            _ => E::Unsupported(Box::new(Unsupported { span })),
        }
    }
    fn binary(&self, n: N) -> Expression {
        use Kind as K;
        let span = self.span(n);
        let b = n.as_binary_expression();
        let op = b.operator_token.kind();
        if op == K::CommaToken {
            let mut parts = Vec::new();
            let mut next = n;
            while next.kind() == K::BinaryExpression
                && next.as_binary_expression().operator_token.kind() == K::CommaToken
            {
                let bin = next.as_binary_expression();
                parts.push(bin.right());
                next = bin.left;
            }
            parts.push(next);
            let expressions = parts.into_iter().rev().map(|p| self.expr(p)).collect();
            return E::SequenceExpression(Box::new(SequenceExpression { span, expressions }));
        }
        let right = self.expr(b.right());
        if op == K::InKeyword && b.left.kind() == K::PrivateIdentifier {
            return E::PrivateInExpression(Box::new(PrivateInExpression {
                span,
                left: self.private_key(b.left),
                right,
            }));
        }
        let assignment = match op {
            K::PlusEqualsToken => Some(AssignmentOperator::Addition),
            K::MinusEqualsToken => Some(AssignmentOperator::Subtraction),
            K::AsteriskEqualsToken => Some(AssignmentOperator::Multiplication),
            K::AsteriskAsteriskEqualsToken => Some(AssignmentOperator::Exponential),
            K::SlashEqualsToken => Some(AssignmentOperator::Division),
            K::PercentEqualsToken => Some(AssignmentOperator::Remainder),
            K::LessThanLessThanEqualsToken => Some(AssignmentOperator::ShiftLeft),
            K::GreaterThanGreaterThanEqualsToken => Some(AssignmentOperator::ShiftRight),
            K::GreaterThanGreaterThanGreaterThanEqualsToken => {
                Some(AssignmentOperator::ShiftRightZeroFill)
            }
            K::AmpersandEqualsToken => Some(AssignmentOperator::BitwiseAnd),
            K::BarEqualsToken => Some(AssignmentOperator::BitwiseOR),
            K::CaretEqualsToken => Some(AssignmentOperator::BitwiseXOR),
            K::AmpersandAmpersandEqualsToken => Some(AssignmentOperator::LogicalAnd),
            K::BarBarEqualsToken => Some(AssignmentOperator::LogicalOr),
            K::QuestionQuestionEqualsToken => Some(AssignmentOperator::LogicalNullish),
            K::EqualsToken => Some(AssignmentOperator::Assign),
            _ => None,
        };
        if let Some(operator) = assignment {
            return E::AssignmentExpression(Box::new(AssignmentExpression {
                span,
                left: self.target(b.left),
                operator,
                right,
            }));
        }
        let left = self.expr(b.left);
        let logical = match op {
            K::AmpersandAmpersandToken => Some(LogicalOperator::And),
            K::BarBarToken => Some(LogicalOperator::Or),
            K::QuestionQuestionToken => Some(LogicalOperator::Coalesce),
            _ => None,
        };
        if let Some(operator) = logical {
            return E::LogicalExpression(Box::new(LogicalExpression {
                span,
                left,
                operator,
                right,
            }));
        }
        let operator = match op {
            K::PlusToken => BinaryOperator::Addition,
            K::MinusToken => BinaryOperator::Subtraction,
            K::AsteriskToken => BinaryOperator::Multiplication,
            K::AsteriskAsteriskToken => BinaryOperator::Exponential,
            K::SlashToken => BinaryOperator::Division,
            K::PercentToken => BinaryOperator::Remainder,
            K::LessThanLessThanToken => BinaryOperator::ShiftLeft,
            K::GreaterThanGreaterThanToken => BinaryOperator::ShiftRight,
            K::GreaterThanGreaterThanGreaterThanToken => BinaryOperator::ShiftRightZeroFill,
            K::AmpersandToken => BinaryOperator::BitwiseAnd,
            K::BarToken => BinaryOperator::BitwiseOR,
            K::CaretToken => BinaryOperator::BitwiseXOR,
            K::EqualsEqualsToken => BinaryOperator::Equality,
            K::ExclamationEqualsToken => BinaryOperator::Inequality,
            K::EqualsEqualsEqualsToken => BinaryOperator::StrictEquality,
            K::ExclamationEqualsEqualsToken => BinaryOperator::StrictInequality,
            K::LessThanToken if self.raw(b.operator_token) == "i" => BinaryOperator::In,
            K::LessThanToken => BinaryOperator::LessThan,
            K::GreaterThanToken => BinaryOperator::GreaterThan,
            K::LessThanEqualsToken => BinaryOperator::LessEqualThan,
            K::GreaterThanEqualsToken => BinaryOperator::GreaterEqualThan,
            K::InKeyword => BinaryOperator::In,
            K::InstanceOfKeyword => BinaryOperator::Instanceof,
            _ => return E::Unsupported(Box::new(Unsupported { span })),
        };
        E::BinaryExpression(Box::new(BinaryExpression {
            span,
            left,
            operator,
            right,
        }))
    }
    fn number_literal(&self, n: N) -> NumericLiteral {
        let span = self.span(n);
        let text = &self.source[span.start as usize..span.end as usize];
        let value = n.text().parse().unwrap_or_else(|_| {
            let raw = text.replace('_', "");
            let (digits, base) = match raw.get(..2) {
                Some("0x" | "0X") => (&raw[2..], 16),
                Some("0b" | "0B") => (&raw[2..], 2),
                Some("0o" | "0O") => (&raw[2..], 8),
                _ => return raw.parse().unwrap_or(f64::NAN),
            };
            digits.chars().fold(0.0, |v, c| {
                v * f64::from(base) + f64::from(c.to_digit(base).unwrap_or(0))
            })
        });
        NumericLiteral {
            span,
            value,
            raw: Some(text.into()),
        }
    }
    fn text_literal(&self, n: N) -> StringLiteral {
        let span = self.span(n);
        StringLiteral {
            span,
            value: n.text().into(),
            raw: Some(self.source[span.start as usize..span.end as usize].into()),
            lone_surrogates: false,
        }
    }
    fn private_key(&self, n: N) -> PrivateIdentifier {
        PrivateIdentifier {
            span: self.span(n),
            name: n.text().trim_start_matches('#').into(),
        }
    }
    pub(super) fn key(&self, n: N) -> PropertyKey {
        match n.kind() {
            Kind::ComputedPropertyName => {
                PropertyKey::Expression(Box::new(self.expr(n.expression().unwrap())))
            }
            Kind::PrivateIdentifier => {
                PropertyKey::PrivateIdentifier(Box::new(self.private_key(n)))
            }
            Kind::NumericLiteral => PropertyKey::NumericLiteral(Box::new(self.number_literal(n))),
            Kind::StringLiteral => PropertyKey::StringLiteral(Box::new(self.text_literal(n))),
            Kind::BigIntLiteral => PropertyKey::Expression(Box::new(self.expr(n))),
            _ => PropertyKey::StaticIdentifier(Box::new(IdentifierName {
                span: self.span(n),
                name: n.text().into(),
            })),
        }
    }
    fn spread_expr(&self, n: N) -> SpreadElement {
        SpreadElement {
            span: self.span(n),
            argument: self.expr(n.expression().unwrap()),
        }
    }
    fn object_entry(&self, n: N) -> ObjectPropertyKind {
        if n.kind() == Kind::SpreadAssignment {
            return ObjectPropertyKind::SpreadProperty(Box::new(self.spread_expr(n)));
        }
        let name = n.name().unwrap();
        let computed = name.kind() == Kind::ComputedPropertyName;
        let key = self.key(name);
        let shorthand = n.kind() == Kind::ShorthandPropertyAssignment;
        let method = n.kind() == Kind::MethodDeclaration;
        let kind = match n.kind() {
            Kind::GetAccessor => PropertyKind::Get,
            Kind::SetAccessor => PropertyKind::Set,
            _ => PropertyKind::Init,
        };
        let value = if shorthand {
            self.expr(name)
        } else if n.kind() == Kind::PropertyAssignment {
            self.expr(n.initializer().unwrap())
        } else {
            E::FunctionExpression(Box::new(self.function(n)))
        };
        ObjectPropertyKind::ObjectProperty(Box::new(ObjectProperty {
            span: self.span(n),
            key,
            kind,
            method,
            shorthand,
            computed,
            value,
        }))
    }
    fn template_expr(&self, n: N) -> TemplateLiteral {
        let quasi = |q: N| {
            let flags = match q.kind() {
                Kind::TemplateHead => q.as_template_head().template_flags(),
                Kind::TemplateMiddle => q.as_template_middle().template_flags(),
                Kind::TemplateTail => q.as_template_tail().template_flags(),
                _ => q.as_no_substitution_template_literal().template_flags(),
            };
            let cooked = (!flags.contains(tsrs_ast::TokenFlags::ContainsInvalidEscape))
                .then(|| q.text().to_string());
            let token = self.raw(q);
            let end = if matches!(q.kind(), Kind::TemplateHead | Kind::TemplateMiddle) {
                2
            } else {
                1
            };
            let raw = token
                .get(1..token.len().saturating_sub(end))
                .unwrap_or_default()
                .replace("\r\n", "\n")
                .replace('\r', "\n");
            TemplateElement {
                span: self.span(q),
                value: TemplateValue { raw, cooked },
            }
        };
        let mut expressions = Vec::new();
        let mut quasis = Vec::new();
        if n.kind() == Kind::TemplateExpression {
            let template = n.as_template_expression();
            quasis.push(quasi(template.head));
            for part in template.template_spans.nodes() {
                let part = part.as_template_span();
                expressions.push(self.expr(part.expression));
                quasis.push(quasi(part.literal));
            }
        } else {
            quasis.push(quasi(n));
        }
        TemplateLiteral {
            span: self.span(n),
            quasis,
            expressions,
        }
    }
    pub(super) fn simple_target(&self, n: N) -> SimpleAssignmentTarget {
        use SimpleAssignmentTarget as T;
        match n.kind() {
            Kind::ParenthesizedExpression => self.simple_target(n.expression().unwrap()),
            Kind::Identifier => T::AssignmentTargetIdentifier(Box::new(self.reference(n))),
            Kind::PropertyAccessExpression | Kind::ElementAccessExpression => match self.expr(n) {
                E::StaticMemberExpression(x) => T::StaticMemberExpression(x),
                E::ComputedMemberExpression(x) => T::ComputedMemberExpression(x),
                E::PrivateFieldExpression(x) => T::PrivateFieldExpression(x),
                _ => T::Unsupported(Box::new(Unsupported { span: self.span(n) })),
            },
            _ => T::Unsupported(Box::new(Unsupported { span: self.span(n) })),
        }
    }
    fn target_default(&self, n: N) -> AssignmentTargetMaybeDefault {
        use AssignmentTargetMaybeDefault as D;
        match n.kind() {
            Kind::BinaryExpression
                if n.as_binary_expression().operator_token.kind() == Kind::EqualsToken =>
            {
                let bin = n.as_binary_expression();
                D::AssignmentTargetWithDefault(Box::new(AssignmentTargetWithDefault {
                    span: self.span(n),
                    binding: self.target(bin.left),
                    init: self.expr(bin.right()),
                }))
            }
            Kind::ArrayLiteralExpression | Kind::ObjectLiteralExpression => {
                D::Pattern(Box::new(self.target(n)))
            }
            _ => D::Simple(Box::new(self.simple_target(n))),
        }
    }
    pub(super) fn target(&self, n: N) -> AssignmentTarget {
        use AssignmentTarget as T;
        use SimpleAssignmentTarget as S;
        let span = self.span(n);
        let rest_target = |node: N| AssignmentTargetRest {
            span: self.span(node),
            target: self.target(node.expression().unwrap()),
        };
        let mut rest = None;
        match n.kind() {
            Kind::ParenthesizedExpression => self.target(n.expression().unwrap()),
            Kind::ArrayLiteralExpression => {
                let mut elements = Vec::new();
                for &el in n.elements() {
                    match el.kind() {
                        Kind::SpreadElement => rest = Some(rest_target(el)),
                        Kind::OmittedExpression => elements.push(None),
                        _ => elements.push(Some(self.target_default(el))),
                    }
                }
                T::ArrayAssignmentTarget(Box::new(ArrayAssignmentTarget {
                    span,
                    elements,
                    rest,
                }))
            }
            Kind::ObjectLiteralExpression => {
                let mut properties = Vec::new();
                for &p in n.as_object_literal_expression().properties.nodes() {
                    let span = self.span(p);
                    match p.kind() {
                        Kind::SpreadAssignment => rest = Some(rest_target(p)),
                        Kind::ShorthandPropertyAssignment => {
                            let binding = self.reference(p.name().unwrap());
                            let init = p
                                .as_shorthand_property_assignment()
                                .object_assignment_initializer
                                .get()
                                .map(|x| self.expr(x));
                            properties.push(
                                AssignmentTargetProperty::AssignmentTargetPropertyIdentifier(
                                    Box::new(AssignmentTargetPropertyIdentifier {
                                        span,
                                        binding,
                                        init,
                                    }),
                                ),
                            );
                        }
                        Kind::PropertyAssignment => {
                            let key = p.name().unwrap();
                            let computed = key.kind() == Kind::ComputedPropertyName;
                            let name = self.key(key);
                            let binding = self.target_default(p.initializer().unwrap());
                            properties.push(
                                AssignmentTargetProperty::AssignmentTargetPropertyProperty(
                                    Box::new(AssignmentTargetPropertyProperty {
                                        span,
                                        name,
                                        binding,
                                        computed,
                                    }),
                                ),
                            );
                        }
                        _ => return T::Unsupported(Box::new(Unsupported { span })),
                    }
                }
                T::ObjectAssignmentTarget(Box::new(ObjectAssignmentTarget {
                    span,
                    properties,
                    rest,
                }))
            }
            _ => match self.simple_target(n) {
                S::AssignmentTargetIdentifier(x) => T::AssignmentTargetIdentifier(x),
                S::StaticMemberExpression(x) => T::StaticMemberExpression(x),
                S::ComputedMemberExpression(x) => T::ComputedMemberExpression(x),
                S::PrivateFieldExpression(x) => T::PrivateFieldExpression(x),
                S::Unsupported(x) => T::Unsupported(x),
            },
        }
    }
}
