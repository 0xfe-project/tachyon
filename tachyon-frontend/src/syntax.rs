//! Owned execution syntax shared by the stack and native code generators.
//! No region pointer or compiler host escapes the frontend.
use std::cell::Cell;
mod expr;
mod modules;
mod stmt;
pub use crate::SourceSpan as Span;
pub use expr::*;
pub use modules::*;
pub use stmt::*;
impl Span {
    pub fn new(start: u32, end: u32) -> Self {
        Self { start, end }
    }
}
pub trait GetSpan {
    fn span(&self) -> Span;
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SymbolId(pub u32);
impl SymbolId {
    pub fn index(self) -> usize {
        self.0 as usize
    }
}
pub struct Program {
    pub span: Span,
    pub directives: Vec<Directive>,
    pub body: Vec<Statement>,
}
#[derive(Debug, Clone)]
pub struct BindingIdentifier {
    pub span: Span,
    pub name: String,
    pub symbol_id: Cell<Option<SymbolId>>,
}
#[derive(Debug, Clone)]
pub struct IdentifierReference {
    pub span: Span,
    pub name: String,
    pub reference_id: Cell<Option<SymbolId>>,
}
#[derive(Debug, Clone)]
pub struct IdentifierName {
    pub span: Span,
    pub name: String,
}
#[derive(Debug, Clone)]
pub struct PrivateIdentifier {
    pub span: Span,
    pub name: String,
}

macro_rules! spanned { ($($ty:ty),* $(,)?) => {$(impl GetSpan for $ty {fn span(&self)->Span {self.span}})*} }
spanned!(
    Program,
    BindingIdentifier,
    IdentifierReference,
    IdentifierName,
    PrivateIdentifier,
    NumericLiteral,
    BooleanLiteral,
    StringLiteral,
    BigIntLiteral,
    RegExpLiteral,
    NullLiteral,
    Super,
    ThisExpression,
    BinaryExpression,
    LogicalExpression,
    AssignmentExpression,
    UpdateExpression,
    UnaryExpression,
    ConditionalExpression,
    SequenceExpression,
    ParenthesizedExpression,
    StaticMemberExpression,
    ComputedMemberExpression,
    PrivateFieldExpression,
    PrivateInExpression,
    CallExpression,
    NewExpression,
    MetaProperty,
    ImportExpression,
    AwaitExpression,
    YieldExpression,
    TemplateLiteral,
    TaggedTemplateExpression,
    ArrayExpression,
    ObjectExpression,
    ChainExpression,
    Unsupported,
    TemplateElement,
    ObjectProperty,
    SpreadElement,
    Elision,
    ArrayAssignmentTarget,
    ObjectAssignmentTarget,
    AssignmentTargetRest,
    AssignmentTargetPropertyIdentifier,
    AssignmentTargetPropertyProperty,
    AssignmentTargetWithDefault,
    ImportDeclaration,
    ImportLocal,
    ImportSpecifier,
    WithClause,
    ImportAttribute,
    ExportAllDeclaration,
    ExportNamedDeclaration,
    ExportSpecifier,
    ExportDefaultDeclaration,
    Directive,
    ExpressionStatement,
    BlockStatement,
    EmptyStatement,
    DebuggerStatement,
    IfStatement,
    WhileStatement,
    DoWhileStatement,
    ReturnStatement,
    ThrowStatement,
    BreakStatement,
    ContinueStatement,
    LabeledStatement,
    WithStatement,
    ForStatement,
    ForInStatement,
    ForOfStatement,
    SwitchStatement,
    SwitchCase,
    TryStatement,
    CatchClause,
    CatchParameter,
    VariableDeclaration,
    VariableDeclarator,
    BindingPattern,
    AssignmentPattern,
    ArrayPattern,
    ObjectPattern,
    BindingProperty,
    BindingRestElement,
    Function,
    FunctionBody,
    FormalParameters,
    FormalParameter,
    ArrowFunctionExpression,
    Class,
    ClassBody,
    StaticBlock,
    MethodDefinition,
    PropertyDefinition
);
