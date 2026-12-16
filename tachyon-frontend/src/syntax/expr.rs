//! Expression forms shared by the bytecode and native lowerers.
use super::*;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOperator {
    Addition,
    Subtraction,
    Multiplication,
    Division,
    Remainder,
    Exponential,
    ShiftLeft,
    ShiftRight,
    ShiftRightZeroFill,
    BitwiseOR,
    BitwiseXOR,
    BitwiseAnd,
    Equality,
    Inequality,
    StrictEquality,
    StrictInequality,
    LessThan,
    GreaterThan,
    LessEqualThan,
    GreaterEqualThan,
    In,
    Instanceof,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssignmentOperator {
    Addition,
    Subtraction,
    Multiplication,
    Division,
    Remainder,
    Exponential,
    ShiftLeft,
    ShiftRight,
    ShiftRightZeroFill,
    BitwiseOR,
    BitwiseXOR,
    BitwiseAnd,
    Assign,
    LogicalAnd,
    LogicalOr,
    LogicalNullish,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogicalOperator {
    And,
    Or,
    Coalesce,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOperator {
    UnaryNegation,
    UnaryPlus,
    LogicalNot,
    BitwiseNot,
    Delete,
    Void,
    Typeof,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateOperator {
    Increment,
    Decrement,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropertyKind {
    Init,
    Get,
    Set,
}
#[derive(Debug, Clone)]
pub struct NumericLiteral {
    pub span: Span,
    pub value: f64,
    pub raw: Option<String>,
}
#[derive(Debug, Clone)]
pub struct BooleanLiteral {
    pub span: Span,
    pub value: bool,
}
#[derive(Debug, Clone)]
pub struct StringLiteral {
    pub span: Span,
    pub value: String,
    pub raw: Option<String>,
    pub lone_surrogates: bool,
}
#[derive(Debug, Clone)]
pub struct BigIntLiteral {
    pub span: Span,
    pub value: String,
}
#[derive(Debug, Clone)]
pub struct RegExpLiteral {
    pub span: Span,
    pub regex: Regex,
}
#[derive(Debug, Clone)]
pub struct NullLiteral {
    pub span: Span,
}
#[derive(Debug, Clone)]
pub struct Super {
    pub span: Span,
}
#[derive(Debug, Clone)]
pub struct ThisExpression {
    pub span: Span,
}
#[derive(Debug, Clone)]
pub struct BinaryExpression {
    pub span: Span,
    pub left: Expression,
    pub operator: BinaryOperator,
    pub right: Expression,
}
#[derive(Debug, Clone)]
pub struct LogicalExpression {
    pub span: Span,
    pub left: Expression,
    pub operator: LogicalOperator,
    pub right: Expression,
}
#[derive(Debug, Clone)]
pub struct AssignmentExpression {
    pub span: Span,
    pub left: AssignmentTarget,
    pub operator: AssignmentOperator,
    pub right: Expression,
}
#[derive(Debug, Clone)]
pub struct UpdateExpression {
    pub span: Span,
    pub argument: SimpleAssignmentTarget,
    pub operator: UpdateOperator,
    pub prefix: bool,
}
#[derive(Debug, Clone)]
pub struct UnaryExpression {
    pub span: Span,
    pub operator: UnaryOperator,
    pub argument: Expression,
}
#[derive(Debug, Clone)]
pub struct ConditionalExpression {
    pub span: Span,
    pub test: Expression,
    pub consequent: Expression,
    pub alternate: Expression,
}
#[derive(Debug, Clone)]
pub struct SequenceExpression {
    pub span: Span,
    pub expressions: Vec<Expression>,
}
#[derive(Debug, Clone)]
pub struct ParenthesizedExpression {
    pub span: Span,
    pub expression: Expression,
}
#[derive(Debug, Clone)]
pub struct StaticMemberExpression {
    pub span: Span,
    pub object: Expression,
    pub property: IdentifierName,
    pub optional: bool,
}
#[derive(Debug, Clone)]
pub struct ComputedMemberExpression {
    pub span: Span,
    pub object: Expression,
    pub expression: Expression,
    pub optional: bool,
}
#[derive(Debug, Clone)]
pub struct PrivateFieldExpression {
    pub span: Span,
    pub object: Expression,
    pub field: PrivateIdentifier,
    pub optional: bool,
}
#[derive(Debug, Clone)]
pub struct PrivateInExpression {
    pub span: Span,
    pub left: PrivateIdentifier,
    pub right: Expression,
}
#[derive(Debug, Clone)]
pub struct CallExpression {
    pub span: Span,
    pub callee: Expression,
    pub arguments: Vec<Argument>,
    pub optional: bool,
}
#[derive(Debug, Clone)]
pub struct NewExpression {
    pub span: Span,
    pub callee: Expression,
    pub arguments: Vec<Argument>,
}
#[derive(Debug, Clone)]
pub struct MetaProperty {
    pub span: Span,
    pub meta: IdentifierName,
    pub property: IdentifierName,
}
#[derive(Debug, Clone)]
pub struct ImportExpression {
    pub span: Span,
    pub source: Expression,
    pub options: Option<Expression>,
}
#[derive(Debug, Clone)]
pub struct AwaitExpression {
    pub span: Span,
    pub argument: Expression,
}
#[derive(Debug, Clone)]
pub struct YieldExpression {
    pub span: Span,
    pub argument: Option<Expression>,
    pub delegate: bool,
}
#[derive(Debug, Clone)]
pub struct TemplateLiteral {
    pub span: Span,
    pub quasis: Vec<TemplateElement>,
    pub expressions: Vec<Expression>,
}
#[derive(Debug, Clone)]
pub struct TaggedTemplateExpression {
    pub span: Span,
    pub tag: Expression,
    pub quasi: TemplateLiteral,
}
#[derive(Debug, Clone)]
pub struct ArrayExpression {
    pub span: Span,
    pub elements: Vec<ArrayExpressionElement>,
}
#[derive(Debug, Clone)]
pub struct ObjectExpression {
    pub span: Span,
    pub properties: Vec<ObjectPropertyKind>,
}
#[derive(Debug, Clone)]
pub struct ChainExpression {
    pub span: Span,
    pub expression: ChainElement,
}
#[derive(Debug, Clone)]
pub struct Unsupported {
    pub span: Span,
}
#[derive(Debug, Clone)]
pub struct TemplateElement {
    pub span: Span,
    pub value: TemplateValue,
}
#[derive(Debug, Clone)]
pub struct ObjectProperty {
    pub span: Span,
    pub key: PropertyKey,
    pub kind: PropertyKind,
    pub method: bool,
    pub shorthand: bool,
    pub computed: bool,
    pub value: Expression,
}
#[derive(Debug, Clone)]
pub struct SpreadElement {
    pub span: Span,
    pub argument: Expression,
}
#[derive(Debug, Clone)]
pub struct Elision {
    pub span: Span,
}
#[derive(Debug, Clone)]
pub struct ArrayAssignmentTarget {
    pub span: Span,
    pub elements: Vec<Option<AssignmentTargetMaybeDefault>>,
    pub rest: Option<AssignmentTargetRest>,
}
#[derive(Debug, Clone)]
pub struct ObjectAssignmentTarget {
    pub span: Span,
    pub properties: Vec<AssignmentTargetProperty>,
    pub rest: Option<AssignmentTargetRest>,
}
#[derive(Debug, Clone)]
pub struct AssignmentTargetRest {
    pub span: Span,
    pub target: AssignmentTarget,
}
#[derive(Debug, Clone)]
pub struct AssignmentTargetPropertyIdentifier {
    pub span: Span,
    pub binding: IdentifierReference,
    pub init: Option<Expression>,
}
#[derive(Debug, Clone)]
pub struct AssignmentTargetPropertyProperty {
    pub span: Span,
    pub name: PropertyKey,
    pub binding: AssignmentTargetMaybeDefault,
    pub computed: bool,
}
#[derive(Debug, Clone)]
pub struct AssignmentTargetWithDefault {
    pub span: Span,
    pub binding: AssignmentTarget,
    pub init: Expression,
}
#[derive(Debug, Clone)]
pub enum Expression {
    NumericLiteral(Box<NumericLiteral>),
    BooleanLiteral(Box<BooleanLiteral>),
    StringLiteral(Box<StringLiteral>),
    BigIntLiteral(Box<BigIntLiteral>),
    RegExpLiteral(Box<RegExpLiteral>),
    NullLiteral(Box<NullLiteral>),
    Super(Box<Super>),
    ThisExpression(Box<ThisExpression>),
    BinaryExpression(Box<BinaryExpression>),
    LogicalExpression(Box<LogicalExpression>),
    AssignmentExpression(Box<AssignmentExpression>),
    UpdateExpression(Box<UpdateExpression>),
    UnaryExpression(Box<UnaryExpression>),
    ConditionalExpression(Box<ConditionalExpression>),
    SequenceExpression(Box<SequenceExpression>),
    ParenthesizedExpression(Box<ParenthesizedExpression>),
    StaticMemberExpression(Box<StaticMemberExpression>),
    ComputedMemberExpression(Box<ComputedMemberExpression>),
    PrivateFieldExpression(Box<PrivateFieldExpression>),
    PrivateInExpression(Box<PrivateInExpression>),
    CallExpression(Box<CallExpression>),
    NewExpression(Box<NewExpression>),
    MetaProperty(Box<MetaProperty>),
    ImportExpression(Box<ImportExpression>),
    AwaitExpression(Box<AwaitExpression>),
    YieldExpression(Box<YieldExpression>),
    TemplateLiteral(Box<TemplateLiteral>),
    TaggedTemplateExpression(Box<TaggedTemplateExpression>),
    ArrayExpression(Box<ArrayExpression>),
    ObjectExpression(Box<ObjectExpression>),
    ChainExpression(Box<ChainExpression>),
    Unsupported(Box<Unsupported>),
    Identifier(Box<IdentifierReference>),
    FunctionExpression(Box<Function>),
    ClassExpression(Box<Class>),
    ArrowFunctionExpression(Box<ArrowFunctionExpression>),
}
impl GetSpan for Expression {
    fn span(&self) -> Span {
        match self {
            Self::NumericLiteral(x) => x.span(),
            Self::BooleanLiteral(x) => x.span(),
            Self::StringLiteral(x) => x.span(),
            Self::BigIntLiteral(x) => x.span(),
            Self::RegExpLiteral(x) => x.span(),
            Self::NullLiteral(x) => x.span(),
            Self::Super(x) => x.span(),
            Self::ThisExpression(x) => x.span(),
            Self::BinaryExpression(x) => x.span(),
            Self::LogicalExpression(x) => x.span(),
            Self::AssignmentExpression(x) => x.span(),
            Self::UpdateExpression(x) => x.span(),
            Self::UnaryExpression(x) => x.span(),
            Self::ConditionalExpression(x) => x.span(),
            Self::SequenceExpression(x) => x.span(),
            Self::ParenthesizedExpression(x) => x.span(),
            Self::StaticMemberExpression(x) => x.span(),
            Self::ComputedMemberExpression(x) => x.span(),
            Self::PrivateFieldExpression(x) => x.span(),
            Self::PrivateInExpression(x) => x.span(),
            Self::CallExpression(x) => x.span(),
            Self::NewExpression(x) => x.span(),
            Self::MetaProperty(x) => x.span(),
            Self::ImportExpression(x) => x.span(),
            Self::AwaitExpression(x) => x.span(),
            Self::YieldExpression(x) => x.span(),
            Self::TemplateLiteral(x) => x.span(),
            Self::TaggedTemplateExpression(x) => x.span(),
            Self::ArrayExpression(x) => x.span(),
            Self::ObjectExpression(x) => x.span(),
            Self::ChainExpression(x) => x.span(),
            Self::Unsupported(x) => x.span(),
            Self::Identifier(x) => x.span(),
            Self::FunctionExpression(x) => x.span(),
            Self::ClassExpression(x) => x.span(),
            Self::ArrowFunctionExpression(x) => x.span(),
        }
    }
}
#[derive(Debug, Clone)]
pub enum PropertyKey {
    StaticIdentifier(Box<IdentifierName>),
    PrivateIdentifier(Box<PrivateIdentifier>),
    StringLiteral(Box<StringLiteral>),
    NumericLiteral(Box<NumericLiteral>),
    Expression(Box<Expression>),
}
impl GetSpan for PropertyKey {
    fn span(&self) -> Span {
        match self {
            Self::StaticIdentifier(x) => x.span(),
            Self::PrivateIdentifier(x) => x.span(),
            Self::StringLiteral(x) => x.span(),
            Self::NumericLiteral(x) => x.span(),
            Self::Expression(x) => x.span(),
        }
    }
}
impl PropertyKey {
    pub fn as_expression(&self) -> Option<&Expression> {
        if let Self::Expression(x) = self {
            Some(x)
        } else {
            None
        }
    }
}
#[derive(Debug, Clone)]
pub enum ObjectPropertyKind {
    ObjectProperty(Box<ObjectProperty>),
    SpreadProperty(Box<SpreadElement>),
}
impl GetSpan for ObjectPropertyKind {
    fn span(&self) -> Span {
        match self {
            Self::ObjectProperty(x) => x.span(),
            Self::SpreadProperty(x) => x.span(),
        }
    }
}
#[derive(Debug, Clone)]
pub enum ArrayExpressionElement {
    Elision(Box<Elision>),
    SpreadElement(Box<SpreadElement>),
    Expression(Box<Expression>),
}
impl GetSpan for ArrayExpressionElement {
    fn span(&self) -> Span {
        match self {
            Self::Elision(x) => x.span(),
            Self::SpreadElement(x) => x.span(),
            Self::Expression(x) => x.span(),
        }
    }
}
impl ArrayExpressionElement {
    pub fn as_expression(&self) -> Option<&Expression> {
        if let Self::Expression(x) = self {
            Some(x)
        } else {
            None
        }
    }
}
#[derive(Debug, Clone)]
pub enum Argument {
    SpreadElement(Box<SpreadElement>),
    Expression(Box<Expression>),
}
impl GetSpan for Argument {
    fn span(&self) -> Span {
        match self {
            Self::SpreadElement(x) => x.span(),
            Self::Expression(x) => x.span(),
        }
    }
}
impl Argument {
    pub fn as_expression(&self) -> Option<&Expression> {
        if let Self::Expression(x) = self {
            Some(x)
        } else {
            None
        }
    }
}
#[derive(Debug, Clone)]
pub enum ChainElement {
    StaticMemberExpression(Box<StaticMemberExpression>),
    ComputedMemberExpression(Box<ComputedMemberExpression>),
    PrivateFieldExpression(Box<PrivateFieldExpression>),
    CallExpression(Box<CallExpression>),
}
impl GetSpan for ChainElement {
    fn span(&self) -> Span {
        match self {
            Self::StaticMemberExpression(x) => x.span(),
            Self::ComputedMemberExpression(x) => x.span(),
            Self::PrivateFieldExpression(x) => x.span(),
            Self::CallExpression(x) => x.span(),
        }
    }
}
#[derive(Debug, Clone)]
pub enum AssignmentTarget {
    StaticMemberExpression(Box<StaticMemberExpression>),
    ComputedMemberExpression(Box<ComputedMemberExpression>),
    PrivateFieldExpression(Box<PrivateFieldExpression>),
    AssignmentTargetIdentifier(Box<IdentifierReference>),
    ArrayAssignmentTarget(Box<ArrayAssignmentTarget>),
    ObjectAssignmentTarget(Box<ObjectAssignmentTarget>),
    Unsupported(Box<Unsupported>),
}
impl GetSpan for AssignmentTarget {
    fn span(&self) -> Span {
        match self {
            Self::StaticMemberExpression(x) => x.span(),
            Self::ComputedMemberExpression(x) => x.span(),
            Self::PrivateFieldExpression(x) => x.span(),
            Self::AssignmentTargetIdentifier(x) => x.span(),
            Self::ArrayAssignmentTarget(x) => x.span(),
            Self::ObjectAssignmentTarget(x) => x.span(),
            Self::Unsupported(x) => x.span(),
        }
    }
}
#[derive(Debug, Clone)]
pub enum SimpleAssignmentTarget {
    StaticMemberExpression(Box<StaticMemberExpression>),
    ComputedMemberExpression(Box<ComputedMemberExpression>),
    PrivateFieldExpression(Box<PrivateFieldExpression>),
    AssignmentTargetIdentifier(Box<IdentifierReference>),
    Unsupported(Box<Unsupported>),
}
impl GetSpan for SimpleAssignmentTarget {
    fn span(&self) -> Span {
        match self {
            Self::StaticMemberExpression(x) => x.span(),
            Self::ComputedMemberExpression(x) => x.span(),
            Self::PrivateFieldExpression(x) => x.span(),
            Self::AssignmentTargetIdentifier(x) => x.span(),
            Self::Unsupported(x) => x.span(),
        }
    }
}
#[derive(Debug, Clone)]
pub enum AssignmentTargetProperty {
    AssignmentTargetPropertyIdentifier(Box<AssignmentTargetPropertyIdentifier>),
    AssignmentTargetPropertyProperty(Box<AssignmentTargetPropertyProperty>),
}
impl GetSpan for AssignmentTargetProperty {
    fn span(&self) -> Span {
        match self {
            Self::AssignmentTargetPropertyIdentifier(x) => x.span(),
            Self::AssignmentTargetPropertyProperty(x) => x.span(),
        }
    }
}
#[derive(Debug, Clone)]
pub enum AssignmentTargetMaybeDefault {
    AssignmentTargetWithDefault(Box<AssignmentTargetWithDefault>),
    Simple(Box<SimpleAssignmentTarget>),
    Pattern(Box<AssignmentTarget>),
}
impl GetSpan for AssignmentTargetMaybeDefault {
    fn span(&self) -> Span {
        match self {
            Self::AssignmentTargetWithDefault(x) => x.span(),
            Self::Simple(x) => x.span(),
            Self::Pattern(x) => x.span(),
        }
    }
}
impl AssignmentTargetMaybeDefault {
    pub fn as_simple_assignment_target(&self) -> Option<&SimpleAssignmentTarget> {
        if let Self::Simple(x) = self {
            Some(x)
        } else {
            None
        }
    }
}
#[derive(Debug, Clone)]
pub struct TemplateValue {
    pub raw: String,
    pub cooked: Option<String>,
}
#[derive(Debug, Clone)]
pub struct Regex {
    pub pattern: RegexPattern,
    pub flags: RegExpFlags,
}
#[derive(Debug, Clone)]
pub struct RegexPattern {
    pub text: String,
}
#[derive(Debug, Clone, Copy)]
pub struct RegExpFlags(pub u8);
impl RegExpFlags {
    pub const D: Self = Self(1 << 0);
    pub const G: Self = Self(1 << 1);
    pub const I: Self = Self(1 << 2);
    pub const M: Self = Self(1 << 3);
    pub const S: Self = Self(1 << 4);
    pub const U: Self = Self(1 << 5);
    pub const V: Self = Self(1 << 6);
    pub const Y: Self = Self(1 << 7);
    pub fn contains(self, flag: Self) -> bool {
        self.0 & flag.0 != 0
    }
}
