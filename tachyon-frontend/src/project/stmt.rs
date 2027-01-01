//! Convert TypeScript statement nodes into owned executable syntax.
use super::*;
use tsrs_ast::{ModifierFlags, NodeFlags};
impl Project<'_> {
    pub(super) fn directives(&self, nodes: &[N]) -> Vec<Directive> {
        nodes
            .iter()
            .map_while(|&n| {
                if n.kind() != Kind::ExpressionStatement {
                    return None;
                }
                let value = n.expression()?;
                if value.kind() != Kind::StringLiteral {
                    return None;
                }
                let Expression::StringLiteral(s) = self.expr(value) else {
                    return None;
                };
                let raw = self.raw(value);
                let directive = raw
                    .get(1..raw.len().saturating_sub(1))
                    .unwrap_or_default()
                    .to_owned();
                Some(Directive {
                    span: self.span(n),
                    expression: *s,
                    directive,
                })
            })
            .collect()
    }
    fn statements(&self, nodes: &[N]) -> Vec<Statement> {
        nodes.iter().map(|&n| self.stmt(n)).collect()
    }
    pub(super) fn block(&self, n: N) -> BlockStatement {
        BlockStatement {
            span: self.span(n),
            body: self.statements(n.statements()),
        }
    }
    pub(super) fn stmt(&self, n: N) -> Statement {
        let span = self.span(n);
        let argument = || self.expr(n.expression().unwrap());
        let body = || self.stmt(n.statement());
        let label = || {
            n.label().map(|id| IdentifierName {
                span: self.span(id),
                name: id.text().into(),
            })
        };
        if n.modifier_flags().contains(ModifierFlags::Ambient) {
            return Statement::EmptyStatement(Box::new(EmptyStatement { span }));
        }
        match n.kind() {
            Kind::InterfaceDeclaration
            | Kind::TypeAliasDeclaration
            | Kind::IndexSignature
            | Kind::NotEmittedStatement => {
                Statement::EmptyStatement(Box::new(EmptyStatement { span }))
            }
            Kind::ImportDeclaration | Kind::ExportDeclaration | Kind::ExportAssignment => {
                self.module_stmt(n)
            }
            Kind::VariableStatement | Kind::ClassDeclaration | Kind::FunctionDeclaration
                if n.modifier_flags().contains(ModifierFlags::Export) =>
            {
                if n.kind() == Kind::FunctionDeclaration && n.body().is_none() {
                    Statement::EmptyStatement(Box::new(EmptyStatement { span }))
                } else {
                    self.module_stmt(n)
                }
            }
            Kind::VariableStatement => Statement::VariableDeclaration(Box::new(self.variable(n))),
            Kind::FunctionDeclaration if n.body().is_none() => {
                Statement::EmptyStatement(Box::new(EmptyStatement { span }))
            }
            Kind::FunctionDeclaration => Statement::FunctionDeclaration(Box::new(self.function(n))),
            Kind::ClassDeclaration => Statement::ClassDeclaration(Box::new(self.class(n))),
            Kind::Block => Statement::BlockStatement(Box::new(self.block(n))),
            Kind::EmptyStatement => Statement::EmptyStatement(Box::new(EmptyStatement { span })),
            Kind::DebuggerStatement => {
                Statement::DebuggerStatement(Box::new(DebuggerStatement { span }))
            }
            Kind::ExpressionStatement => {
                Statement::ExpressionStatement(Box::new(ExpressionStatement {
                    span,
                    expression: argument(),
                }))
            }
            Kind::ThrowStatement => Statement::ThrowStatement(Box::new(ThrowStatement {
                span,
                argument: argument(),
            })),
            Kind::ReturnStatement => Statement::ReturnStatement(Box::new(ReturnStatement {
                span,
                argument: n.expression().map(|v| self.expr(v)),
            })),
            Kind::BreakStatement => Statement::BreakStatement(Box::new(BreakStatement {
                span,
                label: label(),
            })),
            Kind::ContinueStatement => Statement::ContinueStatement(Box::new(ContinueStatement {
                span,
                label: label(),
            })),
            Kind::LabeledStatement => Statement::LabeledStatement(Box::new(LabeledStatement {
                span,
                label: label().unwrap(),
                body: body(),
            })),
            Kind::WithStatement => Statement::WithStatement(Box::new(WithStatement {
                span,
                object: argument(),
                body: body(),
            })),
            Kind::WhileStatement => Statement::WhileStatement(Box::new(WhileStatement {
                span,
                test: argument(),
                body: body(),
            })),
            Kind::DoStatement => Statement::DoWhileStatement(Box::new(DoWhileStatement {
                span,
                test: argument(),
                body: body(),
            })),
            Kind::IfStatement => {
                let s = n.as_if_statement();
                Statement::IfStatement(Box::new(IfStatement {
                    span,
                    test: argument(),
                    consequent: self.stmt(s.then_statement),
                    alternate: s.else_statement.map(|v| self.stmt(v)),
                }))
            }
            Kind::ForStatement => {
                let s = n.as_for_statement();
                let init = s.initializer.map(|i| {
                    if i.kind() == Kind::VariableDeclarationList {
                        ForStatementInit::VariableDeclaration(Box::new(self.variable(i)))
                    } else {
                        ForStatementInit::Expression(Box::new(self.expr(i)))
                    }
                });
                Statement::ForStatement(Box::new(ForStatement {
                    span,
                    init,
                    test: s.condition.map(|v| self.expr(v)),
                    update: s.incrementor.map(|v| self.expr(v)),
                    body: body(),
                }))
            }
            Kind::ForInStatement | Kind::ForOfStatement => {
                let s = n.as_for_in_or_of_statement();
                let i = s.initializer;
                let left = if i.kind() == Kind::VariableDeclarationList {
                    ForStatementLeft::VariableDeclaration(Box::new(self.variable(i)))
                } else {
                    match self.target(i) {
                        AssignmentTarget::AssignmentTargetIdentifier(v) => {
                            ForStatementLeft::AssignmentTargetIdentifier(v)
                        }
                        AssignmentTarget::StaticMemberExpression(v) => {
                            ForStatementLeft::StaticMemberExpression(v)
                        }
                        AssignmentTarget::ComputedMemberExpression(v) => {
                            ForStatementLeft::ComputedMemberExpression(v)
                        }
                        AssignmentTarget::ArrayAssignmentTarget(v) => {
                            ForStatementLeft::ArrayAssignmentTarget(v)
                        }
                        AssignmentTarget::ObjectAssignmentTarget(v) => {
                            ForStatementLeft::ObjectAssignmentTarget(v)
                        }
                        _ => ForStatementLeft::Unsupported(Box::new(self.span(i))),
                    }
                };
                if n.kind() == Kind::ForOfStatement {
                    Statement::ForOfStatement(Box::new(ForOfStatement {
                        span,
                        left,
                        right: argument(),
                        body: body(),
                        r#await: s.await_modifier.is_some(),
                    }))
                } else {
                    Statement::ForInStatement(Box::new(ForInStatement {
                        span,
                        left,
                        right: argument(),
                        body: body(),
                    }))
                }
            }
            Kind::SwitchStatement => {
                let cases = n
                    .as_switch_statement()
                    .case_block
                    .as_case_block()
                    .clauses
                    .nodes()
                    .iter()
                    .map(|&c| SwitchCase {
                        span: self.span(c),
                        test: (c.kind() == Kind::CaseClause)
                            .then(|| self.expr(c.as_case_clause().expression)),
                        consequent: self.statements(c.statements()),
                    })
                    .collect();
                Statement::SwitchStatement(Box::new(SwitchStatement {
                    span,
                    discriminant: argument(),
                    cases,
                }))
            }
            Kind::TryStatement => {
                let s = n.as_try_statement();
                let handler = s.catch_clause.map(|h| {
                    let c = h.as_catch_clause();
                    CatchClause {
                        span: self.span(h),
                        param: c.variable_declaration.map(|d| CatchParameter {
                            span: self.span(d),
                            pattern: self.binding(d.name().unwrap()),
                        }),
                        body: self.block(c.block),
                    }
                });
                Statement::TryStatement(Box::new(TryStatement {
                    span,
                    block: self.block(s.try_block),
                    handler,
                    finalizer: s.finally_block.map(|v| self.block(v)),
                }))
            }
            _ if n.flags().contains(NodeFlags::Reparsed) => {
                Statement::EmptyStatement(Box::new(EmptyStatement { span }))
            }
            _ => Statement::Unsupported(Box::new(span)),
        }
    }
    pub(super) fn variable(&self, n: N) -> VariableDeclaration {
        let list = if n.kind() == Kind::VariableStatement {
            n.as_variable_statement().declaration_list
        } else {
            n
        };
        let flags = list.flags();
        let kind = if flags.contains(NodeFlags::AwaitUsing) {
            VariableDeclarationKind::AwaitUsing
        } else if flags.contains(NodeFlags::Using) {
            VariableDeclarationKind::Using
        } else if flags.contains(NodeFlags::Const) {
            VariableDeclarationKind::Const
        } else if flags.contains(NodeFlags::Let) {
            VariableDeclarationKind::Let
        } else {
            VariableDeclarationKind::Var
        };
        let declarations = list
            .as_variable_declaration_list()
            .declarations
            .nodes()
            .iter()
            .map(|&d| VariableDeclarator {
                span: self.span(d),
                id: self.binding(d.name().unwrap()),
                init: d.initializer().map(|v| self.expr(v)),
            })
            .collect();
        VariableDeclaration {
            span: self.span(n),
            kind,
            declarations,
        }
    }
    fn initialized_pattern(&self, n: N) -> BindingPattern {
        let left = self.binding(n.name().unwrap());
        let Some(init) = n.initializer() else {
            return left;
        };
        let span = Span {
            start: left.span.start,
            end: self.span(init).end,
        };
        BindingPattern {
            span,
            kind: BindingPatternKind::AssignmentPattern(Box::new(AssignmentPattern {
                span,
                left,
                right: self.expr(init),
            })),
        }
    }
    pub(super) fn binding(&self, n: N) -> BindingPattern {
        let span = self.span(n);
        let kind = if matches!(
            n.kind(),
            Kind::ArrayBindingPattern | Kind::ObjectBindingPattern
        ) {
            let mut elements = Vec::new();
            let mut properties = Vec::new();
            let mut rest = None;
            for &e in n.elements() {
                if e.kind() == Kind::OmittedExpression || e.name().is_none() {
                    elements.push(None);
                    continue;
                }
                let b = e.as_binding_element();
                if b.dot_dot_dot_token().is_some() {
                    rest = Some(BindingRestElement {
                        span: self.span(e),
                        argument: self.binding(e.name().unwrap()),
                    });
                    continue;
                }
                let value = self.initialized_pattern(e);
                if n.kind() == Kind::ArrayBindingPattern {
                    elements.push(Some(value));
                } else {
                    let prop = e.property_name();
                    let k = prop.or_else(|| e.name()).unwrap();
                    properties.push(BindingProperty {
                        span: self.span(e),
                        key: self.key(k),
                        value,
                        computed: k.kind() == Kind::ComputedPropertyName,
                        shorthand: prop.is_none(),
                    });
                }
            }
            if n.kind() == Kind::ArrayBindingPattern {
                BindingPatternKind::ArrayPattern(Box::new(ArrayPattern {
                    span,
                    elements,
                    rest,
                }))
            } else {
                BindingPatternKind::ObjectPattern(Box::new(ObjectPattern {
                    span,
                    properties,
                    rest,
                }))
            }
        } else {
            BindingPatternKind::BindingIdentifier(Box::new(self.ident(n)))
        };
        BindingPattern { span, kind }
    }

    fn formal_parameters(&self, n: N) -> FormalParameters {
        let mut items = Vec::with_capacity(n.parameters().len());
        let mut rest = None;
        for &p in n.parameters() {
            if p.name()
                .is_some_and(|id| id.kind() == Kind::Identifier && id.text() == "this")
            {
                continue;
            }
            let span = self.span(p);
            if p.as_parameter_declaration().dot_dot_dot_token().is_some() {
                rest = Some(BindingRestElement {
                    span,
                    argument: self.binding(p.name().unwrap()),
                });
            } else {
                items.push(FormalParameter {
                    span,
                    pattern: self.initialized_pattern(p),
                });
            }
        }
        let mut span = self.span(n);
        if let Some(&first) = n.parameters().first() {
            let start = self.span(first).start;
            let prefix = self
                .raw(n)
                .get(..(start.saturating_sub(span.start)) as usize)
                .unwrap_or_default();
            span.start = prefix.rfind('(').map_or(start, |i| span.start + i as u32);
        }
        FormalParameters { span, items, rest }
    }
    fn function_block(&self, b: N) -> FunctionBody {
        let list = b.statements();
        let directives = self.directives(list);
        let statements = self.statements(&list[directives.len()..]);
        FunctionBody {
            span: self.span(b),
            directives,
            statements,
        }
    }
    pub(super) fn function(&self, n: N) -> Function {
        let generator = match n.kind() {
            Kind::FunctionExpression => n.as_function_expression().asterisk_token(),
            Kind::FunctionDeclaration => n.as_function_declaration().asterisk_token(),
            Kind::MethodDeclaration => n.as_method_declaration().asterisk_token(),
            _ => None,
        }
        .is_some();
        let id = if matches!(
            n.kind(),
            Kind::FunctionExpression | Kind::FunctionDeclaration
        ) {
            n.name().map(|v| self.ident(v))
        } else {
            None
        };
        let r#type = if n.kind() == Kind::FunctionDeclaration {
            FunctionType::FunctionDeclaration
        } else {
            FunctionType::FunctionExpression
        };
        Function {
            span: self.span(n),
            r#type,
            id,
            generator,
            r#async: n.modifier_flags().contains(ModifierFlags::Async),
            params: self.formal_parameters(n),
            body: n.body().map(|b| self.function_block(b)),
        }
    }
    pub(super) fn arrow(&self, n: N) -> ArrowFunctionExpression {
        let b = n.body().unwrap();
        let expression = b.kind() != Kind::Block;
        let body = if expression {
            let span = self.span(b);
            FunctionBody {
                span,
                directives: vec![],
                statements: vec![Statement::ExpressionStatement(Box::new(
                    ExpressionStatement {
                        span,
                        expression: self.expr(b),
                    },
                ))],
            }
        } else {
            self.function_block(b)
        };
        ArrowFunctionExpression {
            span: self.span(n),
            r#async: n.modifier_flags().contains(ModifierFlags::Async),
            params: self.formal_parameters(n),
            body,
            expression,
        }
    }
    pub(super) fn class(&self, n: N) -> Class {
        let span = self.span(n);
        let id = n.name().map(|v| self.ident(v));
        let super_class = tsrs_ast::get_class_extends_heritage_element(n)
            .and_then(|v| v.expression())
            .map(|v| self.expr(v));
        let body = n
            .members()
            .iter()
            .filter_map(|&m| {
                let span = self.span(m);
                if m.kind() == Kind::ClassStaticBlockDeclaration {
                    return Some(ClassElement::StaticBlock(Box::new(StaticBlock {
                        span,
                        body: self
                            .statements(m.as_class_static_block_declaration().body.statements()),
                    })));
                }
                if !matches!(
                    m.kind(),
                    Kind::Constructor
                        | Kind::MethodDeclaration
                        | Kind::GetAccessor
                        | Kind::SetAccessor
                        | Kind::PropertyDeclaration
                ) {
                    return None;
                }
                let r#static = m.modifier_flags().contains(ModifierFlags::Static);
                let (key, computed) = if m.kind() == Kind::Constructor {
                    let start = span.start;
                    let key_span = Span {
                        start,
                        end: start + 11,
                    };
                    (
                        PropertyKey::StaticIdentifier(Box::new(IdentifierName {
                            span: key_span,
                            name: "constructor".into(),
                        })),
                        false,
                    )
                } else {
                    let name = m.name()?;
                    (self.key(name), name.kind() == Kind::ComputedPropertyName)
                };
                if m.kind() == Kind::PropertyDeclaration {
                    return Some(ClassElement::PropertyDefinition(Box::new(
                        PropertyDefinition {
                            span,
                            key,
                            computed,
                            r#static,
                            value: m.initializer().map(|v| self.expr(v)),
                        },
                    )));
                }
                let kind = match m.kind() {
                    Kind::Constructor => MethodDefinitionKind::Constructor,
                    Kind::GetAccessor => MethodDefinitionKind::Get,
                    Kind::SetAccessor => MethodDefinitionKind::Set,
                    _ => MethodDefinitionKind::Method,
                };
                Some(ClassElement::MethodDefinition(Box::new(MethodDefinition {
                    span,
                    key,
                    computed,
                    r#static,
                    kind,
                    value: Box::new(self.function(m)),
                })))
            })
            .collect();
        Class {
            span,
            id,
            super_class,
            body: ClassBody { span, body },
        }
    }
}
