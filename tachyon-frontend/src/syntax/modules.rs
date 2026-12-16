//! Module requests and bindings retain token spans for runtime UTF-16 decoding.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportOrExportKind {
    Value,
    Type,
}

#[derive(Debug, Clone)]
pub struct ImportDeclaration {
    pub span: Span,
    pub phase: Option<Span>,
    pub import_kind: ImportOrExportKind,
    pub source: StringLiteral,
    pub with_clause: Option<Box<WithClause>>,
    pub specifiers: Option<Vec<ImportDeclarationSpecifier>>,
}

#[derive(Debug, Clone)]
pub enum ImportDeclarationSpecifier {
    ImportDefaultSpecifier(Box<ImportLocal>),
    ImportNamespaceSpecifier(Box<ImportLocal>),
    ImportSpecifier(Box<ImportSpecifier>),
}

#[derive(Debug, Clone)]
pub struct ImportLocal {
    pub span: Span,
    pub local: BindingIdentifier,
}
#[derive(Debug, Clone)]
pub struct ImportSpecifier {
    pub span: Span,
    pub imported: ModuleExportName,
    pub local: BindingIdentifier,
}

#[derive(Debug, Clone)]
pub struct WithClause {
    pub span: Span,
    pub with_entries: Vec<ImportAttribute>,
}
#[derive(Debug, Clone)]
pub struct ImportAttribute {
    pub span: Span,
    pub key: ImportAttributeKey,
    pub value: StringLiteral,
}
#[derive(Debug, Clone)]
pub enum ImportAttributeKey {
    Identifier(Box<IdentifierName>),
    StringLiteral(Box<StringLiteral>),
}

#[derive(Debug, Clone)]
pub struct ExportAllDeclaration {
    pub span: Span,
    pub exported: Option<ModuleExportName>,
    pub source: StringLiteral,
    pub with_clause: Option<Box<WithClause>>,
}

#[derive(Debug, Clone)]
pub struct ExportNamedDeclaration {
    pub span: Span,
    pub export_kind: ImportOrExportKind,
    pub declaration: Option<Declaration>,
    pub specifiers: Vec<ExportSpecifier>,
    pub source: Option<StringLiteral>,
    pub with_clause: Option<Box<WithClause>>,
}

#[derive(Debug, Clone)]
pub struct ExportSpecifier {
    pub span: Span,
    pub local: ModuleExportName,
    pub exported: ModuleExportName,
}

#[derive(Debug, Clone)]
pub struct ExportDefaultDeclaration {
    pub span: Span,
    pub declaration: ExportDefaultDeclarationKind,
}
#[derive(Debug, Clone)]
pub enum ExportDefaultDeclarationKind {
    FunctionDeclaration(Box<Function>),
    ClassDeclaration(Box<Class>),
    Expression(Box<Expression>),
}
impl ExportDefaultDeclarationKind {
    pub fn as_expression(&self) -> Option<&Expression> {
        match self {
            Self::Expression(expr) => Some(expr),
            _ => None,
        }
    }
}
impl GetSpan for ExportDefaultDeclarationKind {
    fn span(&self) -> Span {
        match self {
            Self::FunctionDeclaration(f) => f.span,
            Self::ClassDeclaration(c) => c.span,
            Self::Expression(expr) => expr.span(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum ModuleExportName {
    IdentifierName(Box<IdentifierName>),
    IdentifierReference(Box<IdentifierReference>),
    StringLiteral(Box<StringLiteral>),
}
impl GetSpan for ModuleExportName {
    fn span(&self) -> Span {
        match self {
            Self::IdentifierName(n) => n.span,
            Self::IdentifierReference(n) => n.span,
            Self::StringLiteral(s) => s.span,
        }
    }
}
impl GetSpan for ImportDeclarationSpecifier {
    fn span(&self) -> Span {
        match self {
            Self::ImportDefaultSpecifier(n) | Self::ImportNamespaceSpecifier(n) => n.span,
            Self::ImportSpecifier(s) => s.span,
        }
    }
}
impl GetSpan for ImportAttributeKey {
    fn span(&self) -> Span {
        match self {
            Self::Identifier(n) => n.span,
            Self::StringLiteral(s) => s.span,
        }
    }
}
