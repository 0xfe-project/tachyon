use super::*;
#[derive(Debug, Clone)]
pub struct Directive {
    pub span: Span,
    pub directive: String,
    pub expression: StringLiteral,
}
#[derive(Debug, Clone)]
pub struct ExpressionStatement {
    pub span: Span,
    pub expression: Expression,
}
#[derive(Debug, Clone)]
pub struct BlockStatement {
    pub span: Span,
    pub body: Vec<Statement>,
}
#[derive(Debug, Clone)]
pub struct EmptyStatement {
    pub span: Span,
}
#[derive(Debug, Clone)]
pub struct DebuggerStatement {
    pub span: Span,
}
#[derive(Debug, Clone)]
pub struct IfStatement {
    pub span: Span,
    pub test: Expression,
    pub consequent: Statement,
    pub alternate: Option<Statement>,
}
#[derive(Debug, Clone)]
pub struct WhileStatement {
    pub span: Span,
    pub test: Expression,
    pub body: Statement,
}
#[derive(Debug, Clone)]
pub struct DoWhileStatement {
    pub span: Span,
    pub test: Expression,
    pub body: Statement,
}
#[derive(Debug, Clone)]
pub struct ReturnStatement {
    pub span: Span,
    pub argument: Option<Expression>,
}
#[derive(Debug, Clone)]
pub struct ThrowStatement {
    pub span: Span,
    pub argument: Expression,
}
#[derive(Debug, Clone)]
pub struct BreakStatement {
    pub span: Span,
    pub label: Option<IdentifierName>,
}
#[derive(Debug, Clone)]
pub struct ContinueStatement {
    pub span: Span,
    pub label: Option<IdentifierName>,
}
#[derive(Debug, Clone)]
pub struct LabeledStatement {
    pub span: Span,
    pub label: IdentifierName,
    pub body: Statement,
}
#[derive(Debug, Clone)]
pub struct WithStatement {
    pub span: Span,
    pub object: Expression,
    pub body: Statement,
}
#[derive(Debug, Clone)]
pub struct ForStatement {
    pub span: Span,
    pub init: Option<ForStatementInit>,
    pub test: Option<Expression>,
    pub update: Option<Expression>,
    pub body: Statement,
}
#[derive(Debug, Clone)]
pub struct ForInStatement {
    pub span: Span,
    pub left: ForStatementLeft,
    pub right: Expression,
    pub body: Statement,
}
#[derive(Debug, Clone)]
pub struct ForOfStatement {
    pub span: Span,
    pub left: ForStatementLeft,
    pub right: Expression,
    pub body: Statement,
    pub r#await: bool,
}
#[derive(Debug, Clone)]
pub struct SwitchStatement {
    pub span: Span,
    pub discriminant: Expression,
    pub cases: Vec<SwitchCase>,
}
#[derive(Debug, Clone)]
pub struct SwitchCase {
    pub span: Span,
    pub test: Option<Expression>,
    pub consequent: Vec<Statement>,
}
#[derive(Debug, Clone)]
pub struct TryStatement {
    pub span: Span,
    pub block: BlockStatement,
    pub handler: Option<CatchClause>,
    pub finalizer: Option<BlockStatement>,
}
#[derive(Debug, Clone)]
pub struct CatchClause {
    pub span: Span,
    pub param: Option<CatchParameter>,
    pub body: BlockStatement,
}
#[derive(Debug, Clone)]
pub struct CatchParameter {
    pub span: Span,
    pub pattern: BindingPattern,
}
#[derive(Debug, Clone)]
pub struct VariableDeclaration {
    pub span: Span,
    pub kind: VariableDeclarationKind,
    pub declarations: Vec<VariableDeclarator>,
}
#[derive(Debug, Clone)]
pub struct VariableDeclarator {
    pub span: Span,
    pub id: BindingPattern,
    pub init: Option<Expression>,
}
#[derive(Debug, Clone)]
pub struct BindingPattern {
    pub span: Span,
    pub kind: BindingPatternKind,
}
#[derive(Debug, Clone)]
pub struct AssignmentPattern {
    pub span: Span,
    pub left: BindingPattern,
    pub right: Expression,
}
#[derive(Debug, Clone)]
pub struct ArrayPattern {
    pub span: Span,
    pub elements: Vec<Option<BindingPattern>>,
    pub rest: Option<BindingRestElement>,
}
#[derive(Debug, Clone)]
pub struct ObjectPattern {
    pub span: Span,
    pub properties: Vec<BindingProperty>,
    pub rest: Option<BindingRestElement>,
}
#[derive(Debug, Clone)]
pub struct BindingProperty {
    pub span: Span,
    pub key: PropertyKey,
    pub value: BindingPattern,
    pub computed: bool,
    pub shorthand: bool,
}
#[derive(Debug, Clone)]
pub struct BindingRestElement {
    pub span: Span,
    pub argument: BindingPattern,
}
#[derive(Debug, Clone)]
pub struct Function {
    pub span: Span,
    pub r#type: FunctionType,
    pub id: Option<BindingIdentifier>,
    pub generator: bool,
    pub r#async: bool,
    pub params: FormalParameters,
    pub body: Option<FunctionBody>,
}
#[derive(Debug, Clone)]
pub struct FunctionBody {
    pub span: Span,
    pub directives: Vec<Directive>,
    pub statements: Vec<Statement>,
}
#[derive(Debug, Clone)]
pub struct FormalParameters {
    pub span: Span,
    pub items: Vec<FormalParameter>,
    pub rest: Option<BindingRestElement>,
}
#[derive(Debug, Clone)]
pub struct FormalParameter {
    pub span: Span,
    pub pattern: BindingPattern,
}
#[derive(Debug, Clone)]
pub struct ArrowFunctionExpression {
    pub span: Span,
    pub expression: bool,
    pub r#async: bool,
    pub params: FormalParameters,
    pub body: FunctionBody,
}
#[derive(Debug, Clone)]
pub struct Class {
    pub span: Span,
    pub id: Option<BindingIdentifier>,
    pub super_class: Option<Expression>,
    pub body: ClassBody,
}
#[derive(Debug, Clone)]
pub struct ClassBody {
    pub span: Span,
    pub body: Vec<ClassElement>,
}
#[derive(Debug, Clone)]
pub struct StaticBlock {
    pub span: Span,
    pub body: Vec<Statement>,
}
#[derive(Debug, Clone)]
pub struct MethodDefinition {
    pub span: Span,
    pub key: PropertyKey,
    pub computed: bool,
    pub r#static: bool,
    pub kind: MethodDefinitionKind,
    pub value: Box<Function>,
}
#[derive(Debug, Clone)]
pub struct PropertyDefinition {
    pub span: Span,
    pub key: PropertyKey,
    pub computed: bool,
    pub r#static: bool,
    pub value: Option<Expression>,
}
#[derive(Debug, Clone)]
pub enum Statement {
    ExpressionStatement(Box<ExpressionStatement>),
    BlockStatement(Box<BlockStatement>),
    EmptyStatement(Box<EmptyStatement>),
    DebuggerStatement(Box<DebuggerStatement>),
    IfStatement(Box<IfStatement>),
    WhileStatement(Box<WhileStatement>),
    DoWhileStatement(Box<DoWhileStatement>),
    ReturnStatement(Box<ReturnStatement>),
    ThrowStatement(Box<ThrowStatement>),
    BreakStatement(Box<BreakStatement>),
    ContinueStatement(Box<ContinueStatement>),
    LabeledStatement(Box<LabeledStatement>),
    WithStatement(Box<WithStatement>),
    ForStatement(Box<ForStatement>),
    ForInStatement(Box<ForInStatement>),
    ForOfStatement(Box<ForOfStatement>),
    SwitchStatement(Box<SwitchStatement>),
    TryStatement(Box<TryStatement>),
    VariableDeclaration(Box<VariableDeclaration>),
    ClassDeclaration(Box<Class>),
    FunctionDeclaration(Box<Function>),
    ImportDeclaration(Box<ImportDeclaration>),
    ExportDefaultDeclaration(Box<ExportDefaultDeclaration>),
    ExportNamedDeclaration(Box<ExportNamedDeclaration>),
    ExportAllDeclaration(Box<ExportAllDeclaration>),
    Unsupported(Box<Span>),
}
impl GetSpan for Statement {
    fn span(&self) -> Span {
        match self {
            Self::ExpressionStatement(value) => value.span(),
            Self::BlockStatement(value) => value.span(),
            Self::EmptyStatement(value) => value.span(),
            Self::DebuggerStatement(value) => value.span(),
            Self::IfStatement(value) => value.span(),
            Self::WhileStatement(value) => value.span(),
            Self::DoWhileStatement(value) => value.span(),
            Self::ReturnStatement(value) => value.span(),
            Self::ThrowStatement(value) => value.span(),
            Self::BreakStatement(value) => value.span(),
            Self::ContinueStatement(value) => value.span(),
            Self::LabeledStatement(value) => value.span(),
            Self::WithStatement(value) => value.span(),
            Self::ForStatement(value) => value.span(),
            Self::ForInStatement(value) => value.span(),
            Self::ForOfStatement(value) => value.span(),
            Self::SwitchStatement(value) => value.span(),
            Self::TryStatement(value) => value.span(),
            Self::VariableDeclaration(value) => value.span(),
            Self::ClassDeclaration(value) => value.span(),
            Self::FunctionDeclaration(value) => value.span(),
            Self::ImportDeclaration(value) => value.span(),
            Self::ExportDefaultDeclaration(value) => value.span(),
            Self::ExportNamedDeclaration(value) => value.span(),
            Self::ExportAllDeclaration(value) => value.span(),
            Self::Unsupported(value) => **value,
        }
    }
}
#[derive(Debug, Clone)]
pub enum Declaration {
    VariableDeclaration(Box<VariableDeclaration>),
    ClassDeclaration(Box<Class>),
    FunctionDeclaration(Box<Function>),
}
impl GetSpan for Declaration {
    fn span(&self) -> Span {
        match self {
            Self::VariableDeclaration(value) => value.span(),
            Self::ClassDeclaration(value) => value.span(),
            Self::FunctionDeclaration(value) => value.span(),
        }
    }
}
#[derive(Debug, Clone)]
pub enum ClassElement {
    MethodDefinition(Box<MethodDefinition>),
    PropertyDefinition(Box<PropertyDefinition>),
    StaticBlock(Box<StaticBlock>),
}
impl GetSpan for ClassElement {
    fn span(&self) -> Span {
        match self {
            Self::MethodDefinition(value) => value.span(),
            Self::PropertyDefinition(value) => value.span(),
            Self::StaticBlock(value) => value.span(),
        }
    }
}
#[derive(Debug, Clone)]
pub enum BindingPatternKind {
    ArrayPattern(Box<ArrayPattern>),
    ObjectPattern(Box<ObjectPattern>),
    AssignmentPattern(Box<AssignmentPattern>),
    BindingIdentifier(Box<BindingIdentifier>),
}
impl GetSpan for BindingPatternKind {
    fn span(&self) -> Span {
        match self {
            Self::ArrayPattern(value) => value.span(),
            Self::ObjectPattern(value) => value.span(),
            Self::AssignmentPattern(value) => value.span(),
            Self::BindingIdentifier(value) => value.span(),
        }
    }
}
#[derive(Debug, Clone)]
pub enum ForStatementInit {
    VariableDeclaration(Box<VariableDeclaration>),
    Expression(Box<Expression>),
}
impl GetSpan for ForStatementInit {
    fn span(&self) -> Span {
        match self {
            Self::VariableDeclaration(value) => value.span(),
            Self::Expression(value) => value.span(),
        }
    }
}
#[derive(Debug, Clone)]
pub enum ForStatementLeft {
    VariableDeclaration(Box<VariableDeclaration>),
    AssignmentTargetIdentifier(Box<IdentifierReference>),
    StaticMemberExpression(Box<StaticMemberExpression>),
    ComputedMemberExpression(Box<ComputedMemberExpression>),
    ArrayAssignmentTarget(Box<ArrayAssignmentTarget>),
    ObjectAssignmentTarget(Box<ObjectAssignmentTarget>),
    Unsupported(Box<Span>),
}
impl GetSpan for ForStatementLeft {
    fn span(&self) -> Span {
        match self {
            Self::VariableDeclaration(value) => value.span(),
            Self::AssignmentTargetIdentifier(value) => value.span(),
            Self::StaticMemberExpression(value) => value.span(),
            Self::ComputedMemberExpression(value) => value.span(),
            Self::ArrayAssignmentTarget(value) => value.span(),
            Self::ObjectAssignmentTarget(value) => value.span(),
            Self::Unsupported(value) => **value,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FunctionType {
    FunctionExpression,
    FunctionDeclaration,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VariableDeclarationKind {
    Var,
    Let,
    Const,
    Using,
    AwaitUsing,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MethodDefinitionKind {
    Constructor,
    Get,
    Set,
    Method,
}
impl ForStatementInit {
    pub fn as_expression(&self) -> Option<&Expression> {
        if let Self::Expression(expr) = self {
            Some(expr)
        } else {
            None
        }
    }
}
