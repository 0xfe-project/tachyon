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
    pub name: TokenText,
    pub symbol_id: Cell<Option<SymbolId>>,
}
#[derive(Debug, Clone)]
pub struct IdentifierReference {
    pub span: Span,
    pub name: TokenText,
    pub reference_id: Cell<Option<SymbolId>>,
}
#[derive(Debug, Clone)]
pub struct IdentifierName {
    pub span: Span,
    pub name: TokenText,
}
#[derive(Debug, Clone)]
pub struct PrivateIdentifier {
    pub span: Span,
    pub name: TokenText,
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

/// Execution syntax outlives the parser arena. Keep short UTF-8 tokens inline
/// rather than allocating a separate String for each occurrence.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct TokenText(Storage);
#[derive(Clone, PartialEq, Eq, Hash)]
enum Storage {
    Inline(u8, [u8; 22]),
    Long(Box<str>),
}
impl From<&str> for TokenText {
    fn from(text: &str) -> Self {
        let mut bytes = [0; 22];
        if text.len() > bytes.len() {
            return Self(Storage::Long(text.into()));
        }
        bytes[..text.len()].copy_from_slice(text.as_bytes());
        Self(Storage::Inline(text.len() as u8, bytes))
    }
}
impl TokenText {
    pub fn as_str(&self) -> &str {
        match &self.0 {
            Storage::Long(text) => text,
            Storage::Inline(n, bytes) => {
                std::str::from_utf8(&bytes[..*n as usize]).expect("copied UTF-8 token")
            }
        }
    }
}
impl std::ops::Deref for TokenText {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}
impl std::fmt::Debug for TokenText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_str(), f)
    }
}
impl std::fmt::Display for TokenText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}
impl PartialEq<&str> for TokenText {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

#[test]
fn inline_tokens_preserve_utf8_and_debug_text() {
    for s in [
        "",
        "\0",
        "é雪",
        "abcdefghijklmnopqrstuv",
        "abcdefghijklmnopqrstuvw",
        "雪雪雪雪雪雪雪雪",
    ] {
        let token = TokenText::from(s);
        assert_eq!(token.as_str(), s);
        assert_eq!(format!("{token:?}"), format!("{s:?}"));
        assert_eq!(token, token.clone());
    }
    assert!(std::mem::size_of::<TokenText>() <= 24);
}
