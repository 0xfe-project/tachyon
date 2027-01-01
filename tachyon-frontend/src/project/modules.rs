//! Preserve import/export name roles, request attributes and declaration boundaries.
use super::*;

impl Project<'_> {
    // tsrs includes export modifiers in declaration spans. The observable
    // source of a function/class begins after those tokens (before async).
    fn export_body_start(&self, n: N) -> u32 {
        let mut start = self.span(n).start;
        n.for_each_child(&mut |child| {
            if !matches!(child.kind(), Kind::ExportKeyword | Kind::DefaultKeyword) {
                return true;
            }
            start = tsrs_scanner::skip_trivia(self.source, self.span(child).end);
            false
        });
        start
    }
    fn exported_function(&self, n: N) -> Function {
        let mut function = self.function(n);
        function.span.start = self.export_body_start(n);
        function
    }
    fn exported_class(&self, n: N) -> Class {
        let mut class = self.class(n);
        class.span.start = self.export_body_start(n);
        class
    }
    fn module_literal(&self, node: N) -> StringLiteral {
        let raw = self.raw(node);
        StringLiteral {
            span: self.span(node),
            value: if node.kind() == Kind::StringLiteral {
                node.text().into()
            } else {
                raw.into()
            },
            raw: Some(raw.into()),
            lone_surrogates: false,
        }
    }
    fn module_ident(&self, node: N) -> IdentifierName {
        IdentifierName {
            span: self.span(node),
            name: if node.kind() == Kind::Identifier {
                node.text().into()
            } else {
                self.raw(node).into()
            },
        }
    }
    fn module_name(&self, node: N, local: bool) -> ModuleExportName {
        match node.kind() {
            Kind::StringLiteral => {
                ModuleExportName::StringLiteral(Box::new(self.module_literal(node)))
            }
            Kind::Identifier if local => {
                ModuleExportName::IdentifierReference(Box::new(self.reference(node)))
            }
            _ => ModuleExportName::IdentifierName(Box::new(self.module_ident(node))),
        }
    }
    fn module_attributes(&self, attrs: N) -> Box<WithClause> {
        let with_entries = attrs
            .as_import_attributes()
            .attributes
            .nodes()
            .iter()
            .map(|&n| {
                let attr = n.as_import_attribute();
                let name = attr.name.unwrap_or(n);
                let key = if name.kind() == Kind::StringLiteral {
                    ImportAttributeKey::StringLiteral(Box::new(self.module_literal(name)))
                } else {
                    ImportAttributeKey::Identifier(Box::new(self.module_ident(name)))
                };
                ImportAttribute {
                    span: self.span(n),
                    key,
                    value: self.module_literal(attr.value),
                }
            })
            .collect();
        Box::new(WithClause {
            span: self.span(attrs),
            with_entries,
        })
    }
    fn import_specifiers(&self, node: N) -> Vec<ImportDeclarationSpecifier> {
        let clause = node.as_import_clause();
        let mut specs = Vec::new();
        if let Some(name) = clause.name {
            specs.push(ImportDeclarationSpecifier::ImportDefaultSpecifier(
                Box::new(ImportLocal {
                    span: self.span(name),
                    local: self.ident(name),
                }),
            ));
        }
        if let Some(bindings) = clause.named_bindings {
            if bindings.kind() == Kind::NamespaceImport {
                let name = bindings.as_namespace_import().name();
                specs.push(ImportDeclarationSpecifier::ImportNamespaceSpecifier(
                    Box::new(ImportLocal {
                        span: self.span(bindings),
                        local: self.ident(name),
                    }),
                ));
            } else {
                for &item in bindings.as_named_imports().elements.nodes() {
                    if item.is_type_only() {
                        continue;
                    }
                    let spec = item.as_import_specifier();
                    specs.push(ImportDeclarationSpecifier::ImportSpecifier(Box::new(
                        ImportSpecifier {
                            span: self.span(item),
                            imported: self
                                .module_name(spec.property_name().unwrap_or(spec.name()), false),
                            local: self.ident(spec.name()),
                        },
                    )));
                }
            }
        }
        specs
    }
    pub(super) fn module_stmt(&self, n: N) -> Statement {
        let span = self.span(n);
        match n.kind() {
            Kind::ImportDeclaration => {
                let decl = n.as_import_declaration();
                let phase = decl
                    .import_clause
                    .map(|c| c.as_import_clause().phase_modifier());
                Statement::ImportDeclaration(Box::new(ImportDeclaration {
                    span,
                    phase: matches!(phase, Some(Kind::DeferKeyword | Kind::SourceKeyword))
                        .then_some(span),
                    import_kind: if phase == Some(Kind::TypeKeyword) {
                        ImportOrExportKind::Type
                    } else {
                        ImportOrExportKind::Value
                    },
                    source: self.module_literal(decl.module_specifier),
                    with_clause: decl.attributes().map(|attrs| self.module_attributes(attrs)),
                    specifiers: decl.import_clause.map(|c| self.import_specifiers(c)),
                }))
            }
            Kind::ExportDeclaration => {
                let decl = n.as_export_declaration();
                let with_clause = decl.attributes.map(|attrs| self.module_attributes(attrs));
                if let Some(spec) = decl.module_specifier
                    && decl
                        .export_clause
                        .is_none_or(|c| c.kind() == Kind::NamespaceExport)
                {
                    return Statement::ExportAllDeclaration(Box::new(ExportAllDeclaration {
                        span,
                        source: self.module_literal(spec),
                        with_clause,
                        exported: decl
                            .export_clause
                            .map(|c| self.module_name(c.as_namespace_export().name(), false)),
                    }));
                }
                let source = decl.module_specifier.map(|s| self.module_literal(s));
                let mut specifiers = Vec::new();
                if let Some(clause) = decl
                    .export_clause
                    .filter(|c| c.kind() == Kind::NamedExports)
                {
                    for &item in clause.as_named_exports().elements.nodes() {
                        if item.is_type_only() {
                            continue;
                        }
                        let spec = item.as_export_specifier();
                        specifiers.push(ExportSpecifier {
                            span: self.span(item),
                            local: self.module_name(
                                spec.property_name.unwrap_or(spec.name),
                                source.is_none(),
                            ),
                            exported: self.module_name(spec.name, false),
                        });
                    }
                }
                Statement::ExportNamedDeclaration(Box::new(ExportNamedDeclaration {
                    span,
                    export_kind: if decl.is_type_only {
                        ImportOrExportKind::Type
                    } else {
                        ImportOrExportKind::Value
                    },
                    declaration: None,
                    specifiers,
                    source,
                    with_clause,
                }))
            }
            Kind::ExportAssignment => {
                Statement::ExportDefaultDeclaration(Box::new(ExportDefaultDeclaration {
                    span,
                    declaration: ExportDefaultDeclarationKind::Expression(Box::new(
                        self.expr(n.as_export_assignment().expression()),
                    )),
                }))
            }
            _ if tsrs_ast::has_modifier(n, tsrs_ast::ModifierFlags::Default) => {
                let declaration = match n.kind() {
                    Kind::FunctionDeclaration => ExportDefaultDeclarationKind::FunctionDeclaration(
                        Box::new(self.exported_function(n)),
                    ),
                    Kind::ClassDeclaration => ExportDefaultDeclarationKind::ClassDeclaration(
                        Box::new(self.exported_class(n)),
                    ),
                    _ => ExportDefaultDeclarationKind::Expression(Box::new(self.expr(n))),
                };
                Statement::ExportDefaultDeclaration(Box::new(ExportDefaultDeclaration {
                    span,
                    declaration,
                }))
            }
            _ => {
                let declaration = match n.kind() {
                    Kind::FunctionDeclaration => {
                        Declaration::FunctionDeclaration(Box::new(self.exported_function(n)))
                    }
                    Kind::ClassDeclaration => {
                        Declaration::ClassDeclaration(Box::new(self.exported_class(n)))
                    }
                    _ => Declaration::VariableDeclaration(Box::new(self.variable(n))),
                };
                Statement::ExportNamedDeclaration(Box::new(ExportNamedDeclaration {
                    span,
                    export_kind: ImportOrExportKind::Value,
                    declaration: Some(declaration),
                    specifiers: Vec::new(),
                    source: None,
                    with_clause: None,
                }))
            }
        }
    }
}
