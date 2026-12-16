//! Owned metadata derived while the bound tsrs tree is alive.
use crate::metadata::*;
use PrimitiveType::{F64, I32, JsVal};
use rustc_hash::FxHashMap as HashMap;
use tsrs_ast::{Kind as K, NodeFlags};
use tsrs_core::P;
type N = P<tsrs_ast::Node>;

fn span(source: &str, n: N) -> SourceSpan {
    let end = n
        .end()
        .source_offset()
        .unwrap_or(0)
        .min(source.len() as u32);
    let start = crate::token_start(source, n.pos().source_offset().unwrap_or(end)).min(end);
    SourceSpan { start, end }
}
fn kind(n: N) -> &'static str {
    match n.kind() {
        K::SourceFile => "Program",
        K::Identifier if tsrs_ast::is_declaration_name(n) => "BindingIdentifier",
        K::Identifier => "IdentifierReference",
        K::FunctionExpression | K::FunctionDeclaration => "Function",
        K::ArrowFunction => "ArrowFunctionExpression",
        K::VariableStatement => "VariableDeclaration",
        K::VariableDeclaration => "VariableDeclarator",
        K::ExpressionStatement => "ExpressionStatement",
        K::Block => "BlockStatement",
        K::ReturnStatement => "ReturnStatement",
        K::IfStatement => "IfStatement",
        K::CallExpression => "CallExpression",
        K::NumericLiteral => "NumericLiteral",
        K::StringLiteral => "StringLiteral",
        K::TrueKeyword | K::FalseKeyword => "BooleanLiteral",
        K::NullKeyword => "NullLiteral",
        K::BigIntLiteral => "BigIntLiteral",
        K::RegularExpressionLiteral => "RegExpLiteral",
        K::TemplateExpression | K::NoSubstitutionTemplateLiteral => "TemplateLiteral",
        K::BinaryExpression if tsrs_ast::is_assignment_expression(n, false) => {
            "AssignmentExpression"
        }
        K::BinaryExpression
            if matches!(
                n.as_binary_expression().operator_token().kind(),
                K::AmpersandAmpersandToken | K::BarBarToken | K::QuestionQuestionToken
            ) =>
        {
            "LogicalExpression"
        }
        K::BinaryExpression => "BinaryExpression",
        K::PrefixUnaryExpression => "UnaryExpression",
        K::ObjectLiteralExpression => "ObjectExpression",
        K::ArrayLiteralExpression => "ArrayExpression",
        K::NewExpression => "NewExpression",
        K::PropertyAccessExpression | K::ElementAccessExpression => "MemberExpression",
        _ => "Other",
    }
}
fn function(n: N) -> bool {
    matches!(
        n.kind(),
        K::FunctionDeclaration
            | K::FunctionExpression
            | K::ArrowFunction
            | K::MethodDeclaration
            | K::Constructor
            | K::GetAccessor
            | K::SetAccessor
    )
}
fn is_binding(n: N) -> bool {
    matches!(
        n.kind(),
        K::FunctionDeclaration
            | K::FunctionExpression
            | K::VariableDeclaration
            | K::Parameter
            | K::BindingElement
            | K::ClassDeclaration
            | K::ClassExpression
            | K::ImportSpecifier
            | K::ImportClause
            | K::NamespaceImport
            | K::ImportEqualsDeclaration
            | K::EnumDeclaration
            | K::ModuleDeclaration
            | K::InterfaceDeclaration
            | K::TypeAliasDeclaration
    )
}
fn hint(n: N) -> Option<TsTypeHint> {
    use TsTypeHint as T;
    use TypedArrayKind as A;
    Some(match n.kind() {
        K::NumberKeyword => T::Number,
        K::BooleanKeyword => T::Boolean,
        K::StringKeyword => T::String,
        K::BigIntKeyword => T::BigInt,
        K::NullKeyword => T::Null,
        K::UndefinedKeyword => T::Undefined,
        K::VoidKeyword => T::Void,
        K::SymbolKeyword => T::Symbol,
        K::ObjectKeyword => T::Object,
        K::TypeOperator if n.as_type_operator_node().operator() == K::ReadonlyKeyword => {
            return hint(n.type_node()?);
        }
        K::ParenthesizedType => return hint(n.type_node()?),
        K::LiteralType => match n.as_literal_type_node().literal().kind() {
            K::NullKeyword => T::Null,
            K::NumericLiteral => T::Number,
            K::StringLiteral => T::String,
            K::TrueKeyword | K::FalseKeyword => T::Boolean,
            K::BigIntLiteral => T::BigInt,
            _ => return None,
        },
        K::ArrayType => T::Array(hint(n.as_array_type_node().element_type()).map(Box::new)),
        K::TypeReference => {
            let name = n.as_type_reference_node().type_name();
            if name.kind() != K::Identifier {
                return None;
            }
            T::TypedArray(match name.text() {
                "Array" | "ReadonlyArray" => {
                    return Some(T::Array(
                        n.type_arguments()
                            .first()
                            .copied()
                            .and_then(hint)
                            .map(Box::new),
                    ));
                }
                "Int8Array" => A::Int8,
                "Uint8Array" => A::Uint8,
                "Uint8ClampedArray" => A::Uint8Clamped,
                "Int16Array" => A::Int16,
                "Uint16Array" => A::Uint16,
                "Int32Array" => A::Int32,
                "Uint32Array" => A::Uint32,
                "Float32Array" => A::Float32,
                "Float64Array" => A::Float64,
                "BigInt64Array" => A::BigInt64,
                "BigUint64Array" => A::BigUint64,
                _ => return None,
            })
        }
        _ => return None,
    })
}

// Each binder locals table establishes a lexical scope. Resolve references through
// these tables, not spelling alone: closures and shadowing share the same index.
#[derive(Default)]
struct Scope {
    parent: Option<usize>,
    dynamic: bool,
    own_eval: bool,
    nested_eval: bool,
    first: [Option<(&'static str, u32)>; 2],
    names: HashMap<&'static str, u32>,
}
impl Scope {
    fn insert(&mut self, name: &'static str, id: u32) -> bool {
        for item in &mut self.first {
            match item {
                Some((key, old)) if *key == name => {
                    *old = id;
                    return true;
                }
                None => {
                    *item = Some((name, id));
                    return false;
                }
                _ => {}
            }
        }
        self.names.insert(name, id).is_some()
    }
    fn lookup(&self, name: &str) -> Option<u32> {
        for &(key, id) in self.first.iter().flatten() {
            if key == name {
                return Some(id);
            }
        }
        self.names.get(name).copied()
    }
}
#[derive(Default)]
struct Analysis {
    conflict: bool,
    issue: Option<(u32, u32, String)>,
    meta: TachyonMetadata,
    scopes: Vec<Scope>,
    nodes: Vec<N>,
    symbols: HashMap<usize, u32>,
    ids: HashMap<u32, u32>,
}
impl Analysis {
    fn visit<const LIGHT: bool>(&mut self, source: &str, root: N, check: bool) -> bool {
        // Keep the preorder stack off the host stack for deep binary chains.
        let mut todo = Vec::with_capacity(16);
        todo.push((root, 0));
        while let Some((n, outer)) = todo.pop() {
            if LIGHT && !simple(n) {
                return false;
            }
            if check && self.issue.is_none() {
                self.issue = crate::checks::expression_error(n, source);
            }
            let scope = self.record::<LIGHT>(source, n, outer);
            let base = todo.len();
            n.for_each_child(&mut |child| {
                todo.push((child, scope));
                false
            });
            todo[base..].reverse();
        }
        !LIGHT || !self.conflict
    }
    fn record<const LIGHT: bool>(&mut self, source: &str, n: N, outer: usize) -> usize {
        let scope = if n.kind() != K::SourceFile
            && ((if LIGHT {
                (n.kind() == K::CatchClause && n.as_catch_clause().variable_declaration().is_some())
                    || block_scope(n)
                    || n.kind() == K::ForStatement
                        && n.initializer()
                            .is_some_and(|i| i.kind() == K::VariableDeclarationList)
            } else {
                n.locals().is_some()
            }) || function(n)
                || n.kind() == K::WithStatement)
        {
            let idx = self.scopes.len();
            self.scopes.push(Scope {
                parent: Some(outer),
                dynamic: n.kind() == K::WithStatement || self.scopes[outer].dynamic,
                ..Scope::default()
            });
            idx
        } else {
            outer
        };
        if n.kind() == K::CallExpression
            && n.expression()
                .is_some_and(|e| e.kind() == K::Identifier && e.text() == "eval")
        {
            self.scopes[scope].own_eval = true;
            let mut current = Some(scope);
            while let Some(idx) = current {
                self.scopes[idx].nested_eval = true;
                current = self.scopes[idx].parent;
            }
        }
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(n);
        self.meta.nodes.push(NodeMetadata {
            id,
            kind: kind(n),
            span: span(source, n),
            scope_id: Some(scope as u32),
        });
        if is_binding(n)
            && let Some(name) = n.name().filter(|x| x.kind() == K::Identifier)
        {
            let sym = if LIGHT {
                None
            } else {
                n.local_symbol().or_else(|| n.symbol())
            };
            let target = if matches!(n.kind(), K::FunctionExpression | K::ClassExpression) {
                scope
            } else {
                outer
            };
            let range = span(source, name);
            let sid = sym
                .and_then(|s| self.symbols.get(&s.addr()).copied())
                .unwrap_or_else(|| {
                    let sid = self.meta.bindings.len() as u32;
                    self.meta.bindings.push(BindingMetadata {
                        symbol_id: sid,
                        name: name.text().to_owned(),
                        span: range,
                        scope_id: target as u32,
                        declaration_node_id: id.0,
                        mutated: false,
                        ts_type: if matches!(n.kind(), K::VariableDeclaration | K::Parameter) {
                            n.type_node().and_then(hint)
                        } else {
                            None
                        },
                        known_value: None,
                        local_type: JsVal,
                    });
                    sid
                });
            if !LIGHT {
                for s in [n.symbol(), n.local_symbol()].into_iter().flatten() {
                    self.symbols.insert(s.addr(), sid);
                }
            }
            if self.scopes[target].insert(name.text(), sid) {
                self.conflict = true;
            }
            self.ids.insert(range.start, sid);
        }
        scope
    }
    fn resolve(&self, n: N, scope: usize) -> Option<u32> {
        let mut parent = if self.symbols.is_empty() {
            None
        } else {
            n.parent()
        };
        while let Some(p) = parent {
            if let Some(s) = p.locals().and_then(|t| t.lookup(n.text())) {
                return self.symbols.get(&s.addr()).copied();
            }
            if p.kind() == K::FunctionExpression && p.name().is_some_and(|x| x.text() == n.text()) {
                return p
                    .symbol()
                    .and_then(|s| self.symbols.get(&s.addr()).copied());
            }
            parent = p.parent();
        }
        let mut cur = Some(scope);
        while let Some(i) = cur {
            if let Some(id) = self.scopes[i].lookup(n.text()) {
                return Some(id);
            }
            cur = self.scopes[i].parent;
        }
        None
    }
}
// Only use lexical tables for syntax whose declaration containers are unambiguous.
// All other trees (including hoisted block vars, merged scopes, merged declarations and modules)
// go to the upstream binder before resolution. The parser already links parents.
fn declaration_container(n: N) -> bool {
    n.kind() == K::SourceFile || (n.kind() == K::Block && n.parent().is_some_and(function))
}
// On the simple path only direct lexical variable declarations can create block locals.
fn block_scope(n: N) -> bool {
    n.kind() == K::Block
        && !n.parent().is_some_and(function)
        && n.statements()
            .iter()
            .any(|stmt| stmt.kind() == K::VariableStatement)
}
fn simple(n: N) -> bool {
    match n.kind() {
        K::SourceFile
        | K::EndOfFile
        | K::Identifier
        | K::NumericLiteral
        | K::StringLiteral
        | K::TrueKeyword
        | K::FalseKeyword
        | K::NullKeyword
        | K::NumberKeyword
        | K::BooleanKeyword
        | K::StringKeyword
        | K::VariableStatement
        | K::ForStatement
        | K::WhileStatement
        | K::IfStatement
        | K::ReturnStatement
        | K::ExpressionStatement
        | K::CallExpression
        | K::ParenthesizedExpression
        | K::PrefixUnaryExpression
        | K::PostfixUnaryExpression
        | K::ConditionalExpression
        | K::BinaryExpression
        | K::PropertyAccessExpression
        | K::ElementAccessExpression
        | K::EmptyStatement
        | K::BreakStatement
        | K::ContinueStatement => true,
        K::TryStatement
        | K::CatchClause
        | K::ThrowStatement
        | K::DeleteExpression
        | K::TypeOfExpression
        | K::BigIntLiteral
        | K::ArrayLiteralExpression
        | K::OmittedExpression => true,
        K::Block
        | K::ObjectLiteralExpression
        | K::PropertyAssignment
        | K::ArrayType
        | K::TypeReference
        | K::PropertySignature => true,
        K::InterfaceDeclaration => {
            n.parent().is_some_and(|p| p.kind() == K::SourceFile) && n.type_parameters().is_empty()
        }
        K::FunctionExpression | K::ArrowFunction => n.name().is_none(),
        K::VariableDeclarationList => n.parent().is_some_and(|p| match p.kind() {
            K::ForStatement => n.flags().intersects(NodeFlags::Let | NodeFlags::Const),
            K::VariableStatement => p.parent().is_some_and(|q| {
                declaration_container(q)
                    || q.kind() == K::Block
                        && n.flags().intersects(NodeFlags::Let | NodeFlags::Const)
            }),
            _ => false,
        }),
        K::FunctionDeclaration => {
            n.parent().is_some_and(declaration_container) && n.name().is_some()
        }
        K::Parameter | K::VariableDeclaration => {
            n.name().is_some_and(|id| id.kind() == K::Identifier)
        }
        K::QuestionToken | K::ColonToken => n
            .parent()
            .is_some_and(|p| p.kind() == K::ConditionalExpression),
        _ => n.parent().is_some_and(|p| {
            p.kind() == K::BinaryExpression && p.as_binary_expression().operator_token == n
        }),
    }
}
impl Analysis {
    fn new(file: P<tsrs_ast::SourceFile>) -> Self {
        let mut a = Self::default();
        let size = file.node_count.get();
        let count = file.identifier_count.get();
        a.scopes.push(Scope::default());
        a.nodes.reserve(size);
        a.meta.nodes.reserve(size);
        a.ids.reserve(count);
        a.meta.bindings.reserve(count / 2);
        a
    }
}
#[cfg(test)]
fn analyze(file: P<tsrs_ast::SourceFile>, source: &str) -> (TachyonMetadata, HashMap<u32, u32>) {
    run(
        file,
        source,
        "",
        crate::ParseGoal::Script,
        false,
        false,
        false,
    )
    .unwrap()
}
pub(crate) fn run(
    file: P<tsrs_ast::SourceFile>,
    source: &str,
    filename: &str,
    goal: crate::ParseGoal,
    check: bool,
    light: bool,
    mapping_only: bool,
) -> Result<(TachyonMetadata, HashMap<u32, u32>), crate::Diagnostic> {
    let mut a = Analysis::new(file);
    if !(light
        && goal == crate::ParseGoal::Script
        && file.diagnostics().is_empty()
        && phase!(6, a.visit::<true>(source, file.as_node(), check)))
    {
        phase!(1, tsrs_binder::bind_source_file(file));
        if !a.nodes.is_empty() {
            a = Analysis::new(file);
        }
        a.symbols.reserve(file.symbol_count());
        phase!(6, a.visit::<false>(source, file.as_node(), check));
    }
    if check {
        phase!(
            2,
            crate::checks::check(file, filename, source, goal, a.issue.take(), &a.nodes)
        )?;
    }
    Ok(phase!(3, finish(a, mapping_only, source)))
}
fn finish(
    mut a: Analysis,
    mapping_only: bool,
    source: &str,
) -> (TachyonMetadata, HashMap<u32, u32>) {
    let mut writes = Vec::new();
    let mut functions = Vec::new();
    for (i, &n) in a.nodes.iter().enumerate() {
        let info = &a.meta.nodes[i];
        let scope = info.scope_id.unwrap() as usize;
        if function(n) {
            functions.push((n, info.id, scope));
        }
        if n.kind() != K::Identifier {
            continue;
        }
        let start = info.span.start;
        if a.ids.contains_key(&start) {
            continue;
        }
        if let Some(parent) = n.parent()
            && parent.name() == Some(n)
            && matches!(
                parent.kind(),
                K::PropertyAccessExpression
                    | K::PropertyAssignment
                    | K::MethodDeclaration
                    | K::PropertyDeclaration
            )
        {
            continue;
        }
        let Some(id) = a.resolve(n, scope) else {
            continue;
        };

        a.ids.insert(start, id);
        if let Some(w) = tsrs_ast::get_assignment_target(n) {
            a.meta.bindings[id as usize].mutated = true;
            writes.push((id as usize, w));
        }
    }
    if mapping_only {
        return (a.meta, a.ids);
    }
    let mut types = vec![None; a.meta.bindings.len()];
    let mut inits = Vec::new();
    for (i, b) in a.meta.bindings.iter_mut().enumerate() {
        let decl = a.nodes[b.declaration_node_id as usize];
        let scope = &a.scopes[b.scope_id as usize];
        let immutable = decl
            .parent()
            .is_some_and(|p| p.flags().contains(NodeFlags::Const));
        if decl.kind() != K::VariableDeclaration
            || scope.dynamic
            || scope.own_eval
            || (scope.nested_eval && !immutable)
        {
            types[i] = Some(JsVal);
            continue;
        }
        if let Some(init) = decl.initializer() {
            let constant = !b.mutated && immutable;
            inits.push((i, init, constant))
        } else {
            types[i] = Some(JsVal)
        }
    }
    let mut values = vec![None; types.len()];
    let flow = Flow {
        ids: &a.ids,
        source,
    };
    for &(i, n, constant) in &inits {
        if constant {
            values[i] = flow.fold(n, &values, 0);
            a.meta.bindings[i].known_value = values[i].clone();
        }
    }
    // Widen every write monotonically until the dependencies stabilize.
    for _ in 0..=types.len().saturating_mul(2) {
        let mut changed = false;
        for &(i, n, _) in &inits {
            let ty = values[i]
                .as_ref()
                .map_or_else(|| flow.infer(n, &types, 0), const_value_primitive_type);
            changed |= join_slot(&mut types[i], ty)
        }
        for &(i, w) in &writes {
            let ty = match w.kind() {
                K::BinaryExpression if w.as_binary_expression().left().kind() == K::Identifier => {
                    flow.infer(w, &types, 0)
                }
                K::PrefixUnaryExpression | K::PostfixUnaryExpression => F64,
                _ => JsVal,
            };
            changed |= join_slot(&mut types[i], ty)
        }
        if !changed {
            break;
        }
    }
    for (b, ty) in a.meta.bindings.iter_mut().zip(&types) {
        b.local_type = ty.unwrap_or(JsVal)
    }
    for (n, node_id, scope) in functions {
        let symbol = |n: N| n.name().and_then(|name| flow.id(name).map(|i| i as u32));
        let symbol_id = symbol(n).or_else(|| {
            n.parent()
                .filter(|p| p.kind() == K::VariableDeclaration)
                .and_then(symbol)
        });
        let params = n
            .parameters()
            .iter()
            .map(|&p| ParamTypeMetadata {
                symbol_id: symbol(p),
                name: p
                    .name()
                    .filter(|x| x.kind() == K::Identifier)
                    .map(|x| x.text().to_owned()),
                ts_type: p.type_node().and_then(hint),
                optional: p.question_token().is_some() || p.initializer().is_some(),
                rest: p.as_parameter_declaration().dot_dot_dot_token().is_some(),
            })
            .collect();
        let inferred_return_type = n.body().map_or(JsVal, |body| {
            if body.kind() != K::Block {
                flow.infer(body, &types, 0)
            } else if guaranteed(body) {
                let mut ty = None;
                flow.returns(body, &types, &mut ty);
                ty.unwrap_or(JsVal)
            } else {
                JsVal
            }
        });
        a.meta.functions.push(FunctionTypeMetadata {
            node_id,
            scope_id: Some(scope as u32),
            symbol_id,
            params,
            return_type: n.type_node().and_then(hint),
            inferred_return_type,
        });
    }
    (a.meta, a.ids)
}
fn guaranteed(n: N) -> bool {
    match n.kind() {
        K::ReturnStatement | K::ThrowStatement => true,
        K::Block => n.statements().iter().copied().any(guaranteed),
        K::IfStatement => {
            let stmt = n.as_if_statement();
            guaranteed(stmt.then_statement()) && stmt.else_statement().is_some_and(guaranteed)
        }
        _ => false,
    }
}
struct Flow<'a> {
    ids: &'a HashMap<u32, u32>,
    source: &'a str,
}
impl Flow<'_> {
    fn id(&self, n: N) -> Option<usize> {
        self.ids
            .get(&span(self.source, n).start)
            .map(|&i| i as usize)
    }
    fn returns(&self, n: N, types: &[Option<PrimitiveType>], ty: &mut Option<PrimitiveType>) {
        if function(n) {
            return;
        }
        if n.kind() == K::ReturnStatement {
            join_slot(
                ty,
                n.expression().map_or(JsVal, |e| self.infer(e, types, 0)),
            );
            return;
        }
        n.for_each_child(&mut |c| {
            self.returns(c, types, ty);
            false
        });
    }
    fn infer(&self, n: N, types: &[Option<PrimitiveType>], depth: usize) -> PrimitiveType {
        if depth >= 32 {
            return JsVal;
        }
        let infer = |e| self.infer(e, types, depth + 1);
        match n.kind() {
            K::Identifier => self.id(n).and_then(|idx| types[idx]).unwrap_or(JsVal),
            K::NumericLiteral => n.text().parse().map_or(JsVal, number_primitive_type),
            K::ParenthesizedExpression
            | K::AsExpression
            | K::SatisfiesExpression
            | K::NonNullExpression
            | K::TypeAssertionExpression => n.expression().map_or(JsVal, infer),
            K::PrefixUnaryExpression => {
                let u = n.as_prefix_unary_expression();
                match u.operator() {
                    K::TildeToken => I32,
                    K::PlusToken if infer(u.operand()) == I32 => I32,
                    K::MinusToken if u.operand().kind() == K::NumericLiteral => u
                        .operand()
                        .text()
                        .parse::<f64>()
                        .map_or(F64, |x| number_primitive_type(-x)),
                    K::PlusToken | K::MinusToken | K::PlusPlusToken | K::MinusMinusToken => F64,
                    _ => JsVal,
                }
            }
            K::PostfixUnaryExpression => F64,
            K::BinaryExpression => {
                let b = n.as_binary_expression();
                match b.operator_token().kind() {
                    K::CommaToken | K::EqualsToken => infer(b.right()),
                    K::BarToken
                    | K::BarEqualsToken
                    | K::AmpersandToken
                    | K::AmpersandEqualsToken
                    | K::CaretToken
                    | K::CaretEqualsToken
                    | K::LessThanLessThanToken
                    | K::LessThanLessThanEqualsToken
                    | K::GreaterThanGreaterThanToken
                    | K::GreaterThanGreaterThanEqualsToken => I32,
                    K::GreaterThanGreaterThanGreaterThanToken
                    | K::GreaterThanGreaterThanGreaterThanEqualsToken
                    | K::MinusToken
                    | K::MinusEqualsToken
                    | K::AsteriskToken
                    | K::AsteriskEqualsToken
                    | K::SlashToken
                    | K::SlashEqualsToken
                    | K::PercentToken
                    | K::PercentEqualsToken
                    | K::AsteriskAsteriskToken
                    | K::AsteriskAsteriskEqualsToken => F64,
                    K::PlusToken | K::PlusEqualsToken
                        if infer(b.left()) != JsVal && infer(b.right()) != JsVal =>
                    {
                        F64
                    }
                    _ => JsVal,
                }
            }
            K::ConditionalExpression => {
                let c = n.as_conditional_expression();
                infer(c.when_true()).join(infer(c.when_false()))
            }
            _ => JsVal,
        }
    }
    fn fold(&self, n: N, values: &[Option<ConstValue>], depth: usize) -> Option<ConstValue> {
        use ConstValue as V;
        if depth >= 32 {
            return None;
        }
        let fold = |e| self.fold(e, values, depth + 1);
        Some(match n.kind() {
            K::Identifier => return values[self.id(n)?].clone(),
            K::TrueKeyword | K::FalseKeyword => V::Boolean(n.kind() == K::TrueKeyword),
            K::NullKeyword => V::Null,
            K::StringLiteral | K::NoSubstitutionTemplateLiteral => V::String(n.text().to_owned()),
            K::NumericLiteral => V::Number(n.text().parse().ok()?),
            K::ParenthesizedExpression
            | K::AsExpression
            | K::SatisfiesExpression
            | K::NonNullExpression
            | K::TypeAssertionExpression => return fold(n.expression()?),
            K::VoidExpression => {
                fold(n.expression()?)?;
                V::Undefined
            }
            K::PrefixUnaryExpression => {
                let u = n.as_prefix_unary_expression();
                let v = fold(u.operand())?;
                match u.operator() {
                    K::TildeToken => V::Number(f64::from(!js_to_int32(const_value_to_number(&v)?))),
                    K::PlusToken => V::Number(const_value_to_number(&v)?),
                    K::MinusToken => V::Number(-const_value_to_number(&v)?),
                    K::ExclamationToken => V::Boolean(!const_value_to_bool(&v)),
                    _ => return None,
                }
            }
            K::ConditionalExpression => {
                let c = n.as_conditional_expression();
                return fold(if const_value_to_bool(&fold(c.condition())?) {
                    c.when_true()
                } else {
                    c.when_false()
                });
            }
            K::TemplateExpression => {
                let t = n.as_template_expression();
                let mut out = t.head().text().to_owned();
                for &x in t.template_spans().nodes() {
                    out.push_str(&const_value_to_string(&fold(x.expression()?)?)?);
                    out.push_str(x.as_template_span().literal().text())
                }
                V::String(out)
            }
            K::BinaryExpression => {
                let b = n.as_binary_expression();
                let l = fold(b.left())?;
                let op = b.operator_token().kind();
                match op {
                    K::AmpersandAmpersandToken if !const_value_to_bool(&l) => l,
                    K::BarBarToken if const_value_to_bool(&l) => l,
                    K::QuestionQuestionToken if !matches!(l, V::Null | V::Undefined) => l,
                    K::AmpersandAmpersandToken | K::BarBarToken | K::QuestionQuestionToken => {
                        fold(b.right())?
                    }
                    _ => return eval_binary(op, &l, &fold(b.right())?),
                }
            }
            _ => return None,
        })
    }
}
fn eval_binary(op: K, lhs: &ConstValue, rhs: &ConstValue) -> Option<ConstValue> {
    match op {
        K::PlusToken => match (lhs, rhs) {
            (ConstValue::String(a), b) => {
                let mut s = a.clone();
                s.push_str(&const_value_to_string(b)?);
                Some(ConstValue::String(s))
            }
            (a, ConstValue::String(b)) => {
                let mut s = const_value_to_string(a)?;
                s.push_str(b);
                Some(ConstValue::String(s))
            }
            _ => Some(ConstValue::Number(
                const_value_to_number(lhs)? + const_value_to_number(rhs)?,
            )),
        },
        K::MinusToken => Some(ConstValue::Number(
            const_value_to_number(lhs)? - const_value_to_number(rhs)?,
        )),
        K::AsteriskToken => Some(ConstValue::Number(
            const_value_to_number(lhs)? * const_value_to_number(rhs)?,
        )),
        K::SlashToken => Some(ConstValue::Number(
            const_value_to_number(lhs)? / const_value_to_number(rhs)?,
        )),
        K::PercentToken => Some(ConstValue::Number(
            const_value_to_number(lhs)? % const_value_to_number(rhs)?,
        )),
        K::AsteriskAsteriskToken => {
            let a = const_value_to_number(lhs)?;
            let b = const_value_to_number(rhs)?;
            // Match ECMAScript Math.pow edge case: (±1)**±Infinity is NaN (Rust returns 1.0).
            let res = if a.abs() == 1.0 && b.is_infinite() {
                f64::NAN
            } else {
                a.powf(b)
            };
            Some(ConstValue::Number(res))
        }
        K::BarToken => {
            let a = js_to_int32(const_value_to_number(lhs)?);
            let b = js_to_int32(const_value_to_number(rhs)?);
            Some(ConstValue::Number(f64::from(a | b)))
        }
        K::AmpersandToken => {
            let a = js_to_int32(const_value_to_number(lhs)?);
            let b = js_to_int32(const_value_to_number(rhs)?);
            Some(ConstValue::Number(f64::from(a & b)))
        }
        K::CaretToken => {
            let a = js_to_int32(const_value_to_number(lhs)?);
            let b = js_to_int32(const_value_to_number(rhs)?);
            Some(ConstValue::Number(f64::from(a ^ b)))
        }
        K::LessThanLessThanToken => {
            let a = js_to_int32(const_value_to_number(lhs)?);
            let b = js_to_uint32(const_value_to_number(rhs)?) & 0x1f;
            Some(ConstValue::Number(f64::from(a.wrapping_shl(b))))
        }
        K::GreaterThanGreaterThanToken => {
            let a = js_to_int32(const_value_to_number(lhs)?);
            let b = js_to_uint32(const_value_to_number(rhs)?) & 0x1f;
            Some(ConstValue::Number(f64::from(a.wrapping_shr(b))))
        }
        K::GreaterThanGreaterThanGreaterThanToken => {
            let a = js_to_uint32(const_value_to_number(lhs)?);
            let b = js_to_uint32(const_value_to_number(rhs)?) & 0x1f;
            Some(ConstValue::Number(f64::from(a.wrapping_shr(b))))
        }
        K::EqualsEqualsEqualsToken => Some(ConstValue::Boolean(strict_eq(lhs, rhs))),
        K::ExclamationEqualsEqualsToken => Some(ConstValue::Boolean(!strict_eq(lhs, rhs))),
        K::LessThanToken => eval_rel(lhs, rhs, |a, b| a < b, |a, b| a < b),
        K::LessThanEqualsToken => eval_rel(lhs, rhs, |a, b| a <= b, |a, b| a <= b),
        K::GreaterThanToken => eval_rel(lhs, rhs, |a, b| a > b, |a, b| a > b),
        K::GreaterThanEqualsToken => eval_rel(lhs, rhs, |a, b| a >= b, |a, b| a >= b),
        _ => None,
    }
}

fn strict_eq(lhs: &ConstValue, rhs: &ConstValue) -> bool {
    match (lhs, rhs) {
        (ConstValue::Number(a), ConstValue::Number(b)) => *a == *b,
        (ConstValue::Boolean(a), ConstValue::Boolean(b)) => a == b,
        (ConstValue::String(a), ConstValue::String(b)) => a == b,
        (ConstValue::Null, ConstValue::Null) | (ConstValue::Undefined, ConstValue::Undefined) => {
            true
        }
        _ => false,
    }
}

fn eval_rel(
    lhs: &ConstValue,
    rhs: &ConstValue,
    num_cmp: impl FnOnce(f64, f64) -> bool,
    str_cmp: impl FnOnce(&str, &str) -> bool,
) -> Option<ConstValue> {
    match (lhs, rhs) {
        (ConstValue::String(a), ConstValue::String(b)) => Some(ConstValue::Boolean(str_cmp(a, b))),
        _ => {
            let a = const_value_to_number(lhs)?;
            let b = const_value_to_number(rhs)?;
            Some(ConstValue::Boolean(num_cmp(a, b)))
        }
    }
}

fn const_value_to_bool(val: &ConstValue) -> bool {
    match val {
        ConstValue::Number(n) => *n != 0.0 && !n.is_nan(),
        ConstValue::Boolean(b) => *b,
        ConstValue::String(s) => !s.is_empty(),
        ConstValue::Null | ConstValue::Undefined => false,
    }
}

fn const_value_to_number(val: &ConstValue) -> Option<f64> {
    match val {
        ConstValue::Number(n) => Some(*n),
        ConstValue::Boolean(b) => Some(if *b { 1.0 } else { 0.0 }),
        ConstValue::Null => Some(0.0),
        ConstValue::Undefined => Some(f64::NAN),
        ConstValue::String(_) => None,
    }
}

fn const_value_to_string(val: &ConstValue) -> Option<String> {
    match val {
        ConstValue::String(s) => Some(s.clone()),
        ConstValue::Boolean(b) => Some(if *b { "true" } else { "false" }.to_owned()),
        ConstValue::Null => Some("null".to_owned()),
        ConstValue::Undefined => Some("undefined".to_owned()),
        ConstValue::Number(n) => {
            if n.is_nan() {
                Some("NaN".to_owned())
            } else if n.is_infinite() {
                Some(
                    if n.is_sign_negative() {
                        "-Infinity"
                    } else {
                        "Infinity"
                    }
                    .to_owned(),
                )
            } else if *n == 0.0 {
                Some("0".to_owned())
            } else if n.fract() == 0.0 && n.abs() <= 9_007_199_254_740_991.0 {
                Some(format!("{}", *n as i64))
            } else {
                // Defer fractional/exponential float formatting to runtime for exact ECMA-262 compliance.
                None
            }
        }
    }
}

fn js_to_uint32(n: f64) -> u32 {
    if !n.is_finite() || n == 0.0 {
        return 0;
    }
    let int = n.trunc();
    let modulo = int.rem_euclid(4_294_967_296.0);
    modulo as u32
}

fn js_to_int32(n: f64) -> i32 {
    js_to_uint32(n) as i32
}

fn is_i32_number(n: f64) -> bool {
    n.is_finite()
        && n.fract() == 0.0
        && n >= f64::from(i32::MIN)
        && n <= f64::from(i32::MAX)
        && !(n == 0.0 && n.is_sign_negative())
}

fn number_primitive_type(n: f64) -> PrimitiveType {
    if is_i32_number(n) {
        PrimitiveType::I32
    } else {
        PrimitiveType::F64
    }
}

fn const_value_primitive_type(val: &ConstValue) -> PrimitiveType {
    match val {
        ConstValue::Number(n) => number_primitive_type(*n),
        _ => PrimitiveType::JsVal,
    }
}

fn join_slot(slot: &mut Option<PrimitiveType>, incoming: PrimitiveType) -> bool {
    let next = match *slot {
        None => incoming,
        Some(cur) => cur.join(incoming),
    };
    if *slot != Some(next) {
        *slot = Some(next);
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resolves_shadowed_names_and_writes_by_binder_identity() {
        let source =
            "let x = 0; function f(x) { function g(){x++;} { const x = 42; return x; } } x;";
        let region = tsrs_core::arena::Region::new(1 << 20);
        let _scope = region.enter();
        let file = tsrs_parser::parse_source_file(
            tsrs_ast::SourceFileParseOptions {
                file_name: "/shadow.js".to_owned(),
                ..Default::default()
            },
            source,
            tsrs_core::ScriptKind::JS,
        );
        tsrs_binder::bind_source_file(file);
        let (metadata, ids) = analyze(file, source);
        let x: Vec<_> = source
            .match_indices('x')
            .map(|(i, _)| ids[&(i as u32)])
            .collect();
        assert_eq!(x[0], x[5]);
        assert_eq!(x[1], x[2]);
        assert_eq!(x[3], x[4]);
        assert_ne!(x[0], x[1]);
        assert_ne!(x[1], x[3]);
        assert!(metadata.binding_by_symbol(x[1]).unwrap().mutated);
        assert!(!metadata.binding_by_symbol(x[0]).unwrap().mutated);
        assert_eq!(
            metadata.binding_by_symbol(x[3]).unwrap().known_value,
            Some(ConstValue::Number(42.0))
        );
    }
}

#[test]
fn lexical_path_matches_bound_tree() {
    for source in [
        include_str!("../../apps/cli/tests/oracle/cases/array/concat.js"),
        include_str!("../../benches/tachyon/nbody.ts"),
        include_str!("../../benches/tachyon/fib.ts"),
        "let x=0;{let x=1;{const y=x;x=y;}}x;",
        "if(true){var x=1;}x;",
        "let x=0;for(let i=0;i<3;i++){let x=i; while(x){const y=x; x--;}}",
        "const a={p:1};{let b={q:a.p};b.q;}",
        "function f(){try{throw 1;}catch(e){let x=e;return x;}}",
        "function outer(){var f=function(y){try{return y()}catch(e){return e;}};return f;}",
        "function f(x){let y=0;for(let i=0;i<x;i++)y+=i*i;return y;} const z=f(1);",
        "let x=1;function f(a){function g(){x+=a;return x;}return g();}",
        "let x=1;let x=2;",
        "function f(a,a){return a;}",
        "for(let i=0;i<4;i++) print(i);",
        "function f(a){let x=0;eval('x++');return x;}",
        "function f(x:number):number{return x+1;}",
    ] {
        let region = tsrs_core::arena::Region::new(65536);
        let _scope = region.enter();
        let kind = if source.contains(":number")
            || source.contains(": number")
            || source.contains("interface ")
        {
            crate::SourceKind::TypeScript
        } else {
            crate::SourceKind::JavaScript
        };
        let get = |light| {
            run(
                crate::parse(source, kind),
                source,
                "test",
                crate::ParseGoal::Script,
                kind == crate::SourceKind::JavaScript,
                light,
                false,
            )
            .unwrap()
        };
        let (a, ai) = get(true);
        let (b, bi) = get(false);
        assert_eq!(ai, bi, "{source}");
        assert_eq!(format!("{a:?}"), format!("{b:?}"), "{source}");
    }
}
