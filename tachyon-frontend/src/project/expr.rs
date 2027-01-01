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
                if n.kind() == K::CallExpression
                    && !self.structs.is_empty()
                    && !n.type_arguments().is_empty()
                    && let Some(lowered) = self.try_project_unsafe_generic_call(n, span)
                {
                    return lowered;
                }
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
            K::JsxElement | K::JsxSelfClosingElement | K::JsxFragment => self.jsx_expr(n),
            _ => E::Unsupported(Box::new(Unsupported { span })),
        }
    }
    fn synth_str(&self, span: Span, s: &str) -> Expression {
        E::StringLiteral(Box::new(StringLiteral {
            span,
            value: s.into(),
            raw: Some(format!("{s:?}").as_str().into()),
            lone_surrogates: false,
        }))
    }
    fn synth_num(&self, span: Span, v: f64) -> Expression {
        E::NumericLiteral(Box::new(NumericLiteral {
            span,
            value: v,
            raw: None,
        }))
    }
    fn synth_bool(&self, span: Span, v: bool) -> Expression {
        E::BooleanLiteral(Box::new(BooleanLiteral { span, value: v }))
    }
    fn synth_prop(&self, span: Span, key: &str, value: Expression) -> ObjectPropertyKind {
        ObjectPropertyKind::ObjectProperty(Box::new(ObjectProperty {
            span,
            key: PropertyKey::StaticIdentifier(Box::new(IdentifierName {
                span,
                name: key.into(),
            })),
            kind: PropertyKind::Init,
            method: false,
            shorthand: false,
            computed: false,
            value,
        }))
    }
    fn synth_field_type_expr(
        &self,
        span: Span,
        ty: &crate::struct_layout::StructFieldType,
    ) -> Expression {
        use crate::struct_layout::StructFieldType as SFT;
        let scalar = |tag: &str, size: u32, align: u32| {
            E::ObjectExpression(Box::new(ObjectExpression {
                span,
                properties: vec![
                    self.synth_prop(span, "kind", self.synth_str(span, "scalar")),
                    self.synth_prop(span, "tag", self.synth_str(span, tag)),
                    self.synth_prop(span, "size", self.synth_num(span, f64::from(size))),
                    self.synth_prop(span, "align", self.synth_num(span, f64::from(align))),
                ],
            }))
        };
        match ty {
            SFT::I8 => scalar("i8", 1, 1),
            SFT::U8 => scalar("u8", 1, 1),
            SFT::I16 => scalar("i16", 2, 2),
            SFT::U16 => scalar("u16", 2, 2),
            SFT::I32 => scalar("i32", 4, 4),
            SFT::U32 => scalar("u32", 4, 4),
            SFT::I64 => scalar("i64", 8, 8),
            SFT::U64 => scalar("u64", 8, 8),
            SFT::F32 => scalar("f32", 4, 4),
            SFT::F64 => scalar("f64", 8, 8),
            SFT::Bool => scalar("bool", 1, 1),
            SFT::Ptr => scalar("ptr", 8, 8),
            SFT::TypedPtr(target) => E::ObjectExpression(Box::new(ObjectExpression {
                span,
                properties: vec![
                    self.synth_prop(span, "kind", self.synth_str(span, "ptr")),
                    self.synth_prop(span, "target", self.synth_str(span, target)),
                    self.synth_prop(span, "size", self.synth_num(span, 8.0)),
                    self.synth_prop(span, "align", self.synth_num(span, 8.0)),
                ],
            })),
            SFT::FnPtr => scalar("fnptr", 8, 8),
            SFT::TypedFnPtr(sig) => {
                let dsl = sig.to_dsl();
                E::ObjectExpression(Box::new(ObjectExpression {
                    span,
                    properties: vec![
                        self.synth_prop(span, "kind", self.synth_str(span, "fnptr")),
                        self.synth_prop(span, "sig", self.synth_str(span, &dsl)),
                        self.synth_prop(span, "size", self.synth_num(span, 8.0)),
                        self.synth_prop(span, "align", self.synth_num(span, 8.0)),
                    ],
                }))
            }
            SFT::Struct(name) => {
                if let Some(sub) = self.structs.iter().find(|s| s.name == *name) {
                    E::ObjectExpression(Box::new(ObjectExpression {
                        span,
                        properties: vec![
                            self.synth_prop(span, "kind", self.synth_str(span, "struct")),
                            self.synth_prop(span, "layout", self.synth_layout_expr(span, sub)),
                        ],
                    }))
                } else {
                    E::ObjectExpression(Box::new(ObjectExpression {
                        span,
                        properties: vec![
                            self.synth_prop(span, "kind", self.synth_str(span, "struct")),
                            self.synth_prop(span, "name", self.synth_str(span, name)),
                        ],
                    }))
                }
            }
            SFT::FixedArray(elem, len) => E::ObjectExpression(Box::new(ObjectExpression {
                span,
                properties: vec![
                    self.synth_prop(span, "kind", self.synth_str(span, "array")),
                    self.synth_prop(span, "len", self.synth_num(span, f64::from(*len))),
                    self.synth_prop(span, "elem", self.synth_field_type_expr(span, elem)),
                ],
            })),
        }
    }
    fn synth_layout_expr(
        &self,
        span: Span,
        layout: &crate::struct_layout::StructLayout,
    ) -> Expression {
        let fields = layout
            .fields
            .iter()
            .map(|f| {
                ArrayExpressionElement::Expression(E::ObjectExpression(Box::new(
                    ObjectExpression {
                        span,
                        properties: vec![
                            self.synth_prop(span, "name", self.synth_str(span, &f.name)),
                            self.synth_prop(
                                span,
                                "offset",
                                self.synth_num(span, f64::from(f.offset)),
                            ),
                            self.synth_prop(span, "size", self.synth_num(span, f64::from(f.size))),
                            self.synth_prop(
                                span,
                                "align",
                                self.synth_num(span, f64::from(f.align)),
                            ),
                            self.synth_prop(span, "type", self.synth_str(span, &f.ty.tag_name())),
                            self.synth_prop(span, "spec", self.synth_field_type_expr(span, &f.ty)),
                        ],
                    },
                )))
            })
            .collect();
        E::ObjectExpression(Box::new(ObjectExpression {
            span,
            properties: vec![
                self.synth_prop(span, "name", self.synth_str(span, &layout.name)),
                self.synth_prop(span, "size", self.synth_num(span, f64::from(layout.size))),
                self.synth_prop(span, "align", self.synth_num(span, f64::from(layout.align))),
                self.synth_prop(span, "packed", self.synth_bool(span, layout.repr.packed)),
                self.synth_prop(
                    span,
                    "fields",
                    E::ArrayExpression(Box::new(ArrayExpression {
                        span,
                        elements: fields,
                    })),
                ),
            ],
        }))
    }
    fn synth_method_call(
        &self,
        span: Span,
        recv: Expression,
        method: &str,
        args: Vec<Expression>,
    ) -> Expression {
        E::CallExpression(Box::new(CallExpression {
            span,
            callee: E::StaticMemberExpression(Box::new(StaticMemberExpression {
                span,
                object: recv,
                property: IdentifierName {
                    span,
                    name: method.into(),
                },
                optional: false,
            })),
            arguments: args.into_iter().map(Argument::Expression).collect(),
            optional: false,
        }))
    }
    fn try_project_unsafe_generic_call(&self, n: N, span: Span) -> Option<Expression> {
        use Kind as K;
        let callee = n.expression()?;
        if callee.kind() != K::PropertyAccessExpression {
            return None;
        }
        let pa = callee.as_property_access_expression();
        let recv_name = self.raw(pa.expression).trim();
        if recv_name != "unsafe" && recv_name != "tachyonUnsafe" {
            return None;
        }
        let method = pa.name.text();
        let first_ta = *n.type_arguments().first()?;
        let tname = self.raw(first_ta).trim();
        let layout = self.structs.iter().find(|s| s.name == tname)?;
        let args = n.arguments();
        let recv_expr = || self.expr_node(pa.expression);
        match method {
            "sizeof" if args.is_empty() => Some(self.synth_num(span, f64::from(layout.size))),
            "alignof" if args.is_empty() => Some(self.synth_num(span, f64::from(layout.align))),
            "offsetof" if args.len() == 1 => {
                let raw = self.raw(args[0]).trim();
                let fname = raw.trim_matches(['"', '\'', '`']);
                let field = layout.field(fname)?;
                Some(self.synth_num(span, f64::from(field.offset)))
            }
            "layout" if args.is_empty() => {
                let desc = self.synth_layout_expr(span, layout);
                Some(self.synth_method_call(span, recv_expr(), "_layout", vec![desc]))
            }
            "alloc" if args.is_empty() => Some(self.synth_method_call(
                span,
                recv_expr(),
                "alloc",
                vec![
                    self.synth_num(span, f64::from(layout.size)),
                    self.synth_num(span, f64::from(layout.align)),
                ],
            )),
            "alloc" if args.len() == 1 => {
                let count = self.expr(args[0]);
                let total = E::BinaryExpression(Box::new(BinaryExpression {
                    span,
                    left: self.synth_num(span, f64::from(layout.size)),
                    operator: BinaryOperator::Multiplication,
                    right: count,
                }));
                Some(self.synth_method_call(
                    span,
                    recv_expr(),
                    "alloc",
                    vec![total, self.synth_num(span, f64::from(layout.align))],
                ))
            }
            "allocArray" if args.len() == 1 => {
                let len = self.expr(args[0]);
                let desc = self.synth_layout_expr(span, layout);
                Some(self.synth_method_call(span, recv_expr(), "_allocArray", vec![desc, len]))
            }
            "cast" if args.len() == 1 => {
                let ptr = self.expr(args[0]);
                let desc = self.synth_layout_expr(span, layout);
                Some(self.synth_method_call(span, recv_expr(), "_cast", vec![ptr, desc]))
            }
            "castArray" if args.len() == 2 => {
                let ptr = self.expr(args[0]);
                let len = self.expr(args[1]);
                let desc = self.synth_layout_expr(span, layout);
                Some(self.synth_method_call(span, recv_expr(), "_castArray", vec![ptr, desc, len]))
            }
            "castPtr" if args.len() == 1 => Some(self.expr(args[0])),
            "readField" if args.len() == 2 => {
                let ptr = self.expr(args[0]);
                let raw = self.raw(args[1]).trim();
                let fname = raw.trim_matches(['"', '\'', '`']);
                let field = layout.field(fname)?;
                let reader = match field.ty {
                    crate::struct_layout::StructFieldType::I8 => "readI8",
                    crate::struct_layout::StructFieldType::U8 => "readU8",
                    crate::struct_layout::StructFieldType::I16 => "readI16",
                    crate::struct_layout::StructFieldType::U16 => "readU16",
                    crate::struct_layout::StructFieldType::I32 => "readI32",
                    crate::struct_layout::StructFieldType::U32 => "readU32",
                    crate::struct_layout::StructFieldType::I64 => "readI64",
                    crate::struct_layout::StructFieldType::U64 => "readU64",
                    crate::struct_layout::StructFieldType::F32 => "readF32",
                    crate::struct_layout::StructFieldType::F64 => "readF64",
                    crate::struct_layout::StructFieldType::Bool => "readBool",
                    crate::struct_layout::StructFieldType::Ptr
                    | crate::struct_layout::StructFieldType::TypedPtr(_)
                    | crate::struct_layout::StructFieldType::FnPtr
                    | crate::struct_layout::StructFieldType::TypedFnPtr(_) => "readPtr",
                    crate::struct_layout::StructFieldType::Struct(_)
                    | crate::struct_layout::StructFieldType::FixedArray(_, _) => return None,
                };
                Some(self.synth_method_call(
                    span,
                    recv_expr(),
                    reader,
                    vec![ptr, self.synth_num(span, f64::from(field.offset))],
                ))
            }
            "writeField" if args.len() == 3 => {
                let ptr = self.expr(args[0]);
                let raw = self.raw(args[1]).trim();
                let fname = raw.trim_matches(['"', '\'', '`']);
                let field = layout.field(fname)?;
                let val = self.expr(args[2]);
                let writer = match field.ty {
                    crate::struct_layout::StructFieldType::I8 => "writeI8",
                    crate::struct_layout::StructFieldType::U8 => "writeU8",
                    crate::struct_layout::StructFieldType::I16 => "writeI16",
                    crate::struct_layout::StructFieldType::U16 => "writeU16",
                    crate::struct_layout::StructFieldType::I32 => "writeI32",
                    crate::struct_layout::StructFieldType::U32 => "writeU32",
                    crate::struct_layout::StructFieldType::I64 => "writeI64",
                    crate::struct_layout::StructFieldType::U64 => "writeU64",
                    crate::struct_layout::StructFieldType::F32 => "writeF32",
                    crate::struct_layout::StructFieldType::F64 => "writeF64",
                    crate::struct_layout::StructFieldType::Bool => "writeBool",
                    crate::struct_layout::StructFieldType::Ptr
                    | crate::struct_layout::StructFieldType::TypedPtr(_)
                    | crate::struct_layout::StructFieldType::FnPtr
                    | crate::struct_layout::StructFieldType::TypedFnPtr(_) => "writePtr",
                    crate::struct_layout::StructFieldType::Struct(_)
                    | crate::struct_layout::StructFieldType::FixedArray(_, _) => return None,
                };
                Some(self.synth_method_call(
                    span,
                    recv_expr(),
                    writer,
                    vec![ptr, self.synth_num(span, f64::from(field.offset)), val],
                ))
            }
            _ => None,
        }
    }
    fn jsx_expr(&self, n: N) -> Expression {
        use Kind as K;
        let span = self.span(n);
        let (tag, attributes, children) = match n.kind() {
            K::JsxElement => {
                let e = n.as_jsx_element();
                let open = e.opening_element.as_jsx_opening_element();
                (
                    Some(open.tag_name),
                    Some(open.attributes),
                    e.children.nodes(),
                )
            }
            K::JsxSelfClosingElement => {
                let open = n.as_jsx_self_closing_element();
                (Some(open.tag_name), Some(open.attributes), &[][..])
            }
            _ => (None, None, n.as_jsx_fragment().children.nodes()),
        };
        let tag_expr = match tag {
            None => E::Identifier(Box::new(IdentifierReference {
                span,
                name: "Fragment".into(),
                reference_id: Default::default(),
            })),
            Some(id) => {
                let tag_span = self.span(id);
                let key = self.raw(id);
                if !key.contains('.')
                    && (key.starts_with(|c: char| c.is_ascii_lowercase())
                        || key.contains(['-', ':']))
                {
                    E::StringLiteral(Box::new(StringLiteral {
                        span: tag_span,
                        value: key.into(),
                        raw: Some(format!("{key:?}").as_str().into()),
                        lone_surrogates: false,
                    }))
                } else {
                    self.expr(id)
                }
            }
        };
        let mut props = Vec::new();
        if let Some(attrs) = attributes {
            attrs.for_each_child(&mut |a| {
                let aspan = self.span(a);
                if a.kind() == K::JsxSpreadAttribute {
                    props.push(ObjectPropertyKind::SpreadProperty(Box::new(
                        SpreadElement {
                            span: aspan,
                            argument: self.expr(a.as_jsx_spread_attribute().expression),
                        },
                    )));
                } else {
                    let attr = a.as_jsx_attribute();
                    let key_str = self.raw(attr.name);
                    let key = PropertyKey::StringLiteral(Box::new(StringLiteral {
                        span: self.span(attr.name),
                        value: key_str.into(),
                        raw: Some(format!("{key_str:?}").as_str().into()),
                        lone_surrogates: false,
                    }));
                    let value = match attr.initializer {
                        None => E::BooleanLiteral(Box::new(BooleanLiteral {
                            span: aspan,
                            value: true,
                        })),
                        Some(v) => match v.kind() {
                            K::JsxExpression => match v.as_jsx_expression().expression {
                                Some(e) => self.expr(e),
                                None => E::Identifier(Box::new(IdentifierReference {
                                    span: self.span(v),
                                    name: "undefined".into(),
                                    reference_id: Default::default(),
                                })),
                            },
                            K::StringLiteral => E::StringLiteral(Box::new(self.text_literal(v))),
                            _ => self.expr(v),
                        },
                    };
                    props.push(ObjectPropertyKind::ObjectProperty(Box::new(
                        ObjectProperty {
                            span: aspan,
                            key,
                            kind: PropertyKind::Init,
                            method: false,
                            shorthand: false,
                            computed: false,
                            value,
                        },
                    )));
                }
                false
            });
        }
        let props_expr = if props.is_empty() {
            E::NullLiteral(Box::new(NullLiteral { span }))
        } else {
            E::ObjectExpression(Box::new(ObjectExpression {
                span,
                properties: props,
            }))
        };
        let mut arguments = Vec::with_capacity(2 + children.len());
        arguments.push(Argument::Expression(tag_expr));
        arguments.push(Argument::Expression(props_expr));
        for &c in children {
            let cspan = self.span(c);
            match c.kind() {
                K::JsxText => {
                    let raw = self.raw(c);
                    let mut lines = raw.lines().enumerate().peekable();
                    let mut parts = Vec::new();
                    while let Some((i, line)) = lines.next() {
                        let line = if i > 0 { line.trim_start() } else { line };
                        let line = if lines.peek().is_some() || raw.ends_with('\n') {
                            line.trim_end()
                        } else {
                            line
                        };
                        if !line.is_empty() {
                            parts.push(line);
                        }
                    }
                    if parts.is_empty() {
                        continue;
                    }
                    let joined = parts.join(" ");
                    arguments.push(Argument::Expression(E::StringLiteral(Box::new(
                        StringLiteral {
                            span: cspan,
                            raw: Some(format!("{joined:?}").as_str().into()),
                            value: joined.as_str().into(),
                            lone_surrogates: false,
                        },
                    ))));
                }
                K::JsxExpression => {
                    if let Some(e) = c.as_jsx_expression().expression {
                        arguments.push(Argument::Expression(self.expr(e)));
                    }
                }
                _ => arguments.push(Argument::Expression(self.jsx_expr(c))),
            }
        }
        E::CallExpression(Box::new(CallExpression {
            span,
            callee: E::Identifier(Box::new(IdentifierReference {
                span,
                name: "h".into(),
                reference_id: Default::default(),
            })),
            arguments,
            optional: false,
        }))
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
