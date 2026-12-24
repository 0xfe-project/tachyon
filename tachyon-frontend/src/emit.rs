//! Single-file TypeScript and classic JSX emission using byte ranges from the parsed tree.
use super::{Diagnostic, SourceKind};
use tsrs_ast::{Kind as K, ModifierFlags as M, Node, SourceFile};
use tsrs_core::P;
type N = P<Node>;
fn pos(n: N) -> usize {
    n.pos().source_offset().unwrap_or_default() as usize
}
fn end(n: N) -> usize {
    n.end().source_offset().unwrap_or_default() as usize
}
struct Edits<'a> {
    source: &'a str,
    direct: bool,
    structs: &'a [crate::struct_layout::StructLayout],
    changes: Vec<(usize, usize, String)>,
}
pub(super) fn javascript(
    _filename: &str,
    source: &str,
    _kind: SourceKind,
    file: P<SourceFile>,
    reuse: bool,
    structs: &[crate::struct_layout::StructLayout],
) -> Result<(String, Option<Vec<(u32, u32)>>), Diagnostic> {
    let mut edits = Edits {
        source,
        structs,
        changes: Vec::new(),
        direct: reuse && structs.is_empty() && !source.contains(['\\', '\u{2028}', '\u{2029}']) && !source.contains("/*"),
    };
    for &s in file.statements().nodes() {
        edits.visit(s)
    }
    if edits.direct {
        edits.changes.sort_by_key(|e| e.0);
    }
    let mut cuts = None;
    // Removing a type-only name must not change the resolution of a value reference.
    if edits.direct
        && let Some(&first) = file.statements().nodes().first()
        && first.kind() == K::InterfaceDeclaration
        && let Some(name) = first.name()
    {
        let mut rest = end(first);
        for &(a, b, _) in edits.changes.iter().skip(1) {
            if a < rest || source[rest..a].contains(name.text()) {
                edits.direct = false;
                break;
            }
            rest = b;
        }
        edits.direct &= !source[rest..].contains(name.text());
    }
    if edits.direct && !edits.changes.is_empty() {
        let mut removed = 0;
        let mut last = 0;
        let mut offsets = vec![];
        for &(start, end, ref replacement) in &edits.changes {
            if start < last || !replacement.is_empty() || start >= end {
                return Ok((edits.render(0, source.len()), None));
            }
            removed += end - start;
            last = end;
            offsets.push((end as u32, removed as u32));
        }
        cuts = Some(offsets);
    }
    Ok((edits.render(0, source.len()), cuts))
}
impl<'a> Edits<'a> {
    fn start(&self, n: N) -> usize {
        tsrs_scanner::skip_trivia(self.source, pos(n) as u32) as usize
    }
    fn text(&self, n: N) -> &'a str {
        &self.source[self.start(n)..end(n)]
    }
    fn render(mut self, mut at: usize, stop: usize) -> String {
        self.changes.sort_by_key(|e| (e.0, std::cmp::Reverse(e.1)));
        let mut out = String::with_capacity(stop - at);
        for (start, finish, replacement) in self.changes {
            if start < at || finish > stop {
                continue;
            }
            out.push_str(&self.source[at..start]);
            out.push_str(&replacement);
            at = finish;
        }
        out.push_str(&self.source[at..stop]);
        out
    }
    fn nested(&self, n: N) -> String {
        let mut edits = Self {
            source: self.source,
            changes: vec![],
            direct: false,
            structs: self.structs,
        };
        edits.visit(n);
        edits.render(self.start(n), end(n))
    }
    fn try_lower_unsafe_generic_call(&mut self, n: N) -> bool {
        let Some(callee) = n.expression() else {
            return false;
        };
        if callee.kind() != K::PropertyAccessExpression {
            return false;
        }
        let pa = callee.as_property_access_expression();
        let recv = self.text(pa.expression).trim();
        if recv != "unsafe" && recv != "tachyonUnsafe" {
            return false;
        }
        let method = pa.name.text();
        let type_args = n.type_arguments();
        let Some(&first_ta) = type_args.first() else {
            return false;
        };
        let tname = self.text(first_ta).trim();
        let Some(layout) = self.structs.iter().find(|s| s.name == tname) else {
            return false;
        };
        let args = n.arguments();
        match method {
            "sizeof" if args.is_empty() => {
                self.replace(n, layout.size.to_string());
                true
            }
            "alignof" if args.is_empty() => {
                self.replace(n, layout.align.to_string());
                true
            }
            "offsetof" if args.len() == 1 => {
                let raw = self.text(args[0]).trim();
                let fname = raw.trim_matches(|c| c == '"' || c == '\'' || c == '`');
                let Some(field) = layout.field(fname) else {
                    return false;
                };
                self.replace(n, field.offset.to_string());
                true
            }
            "cast" if args.len() == 1 => {
                let ptr_js = self.nested(args[0]);
                let mut desc_fields = String::new();
                for (i, f) in layout.fields.iter().enumerate() {
                    if i > 0 {
                        desc_fields.push(',');
                    }
                    desc_fields.push_str(&format!(
                        "{}:{{offset:{},size:{},type:{:?}}}",
                        f.name,
                        f.offset,
                        f.size,
                        f.ty.tag_name()
                    ));
                }
                self.replace(
                    n,
                    format!(
                        "{recv}._cast({ptr_js},{{name:{:?},size:{},align:{},fields:{{{desc_fields}}}}})",
                        layout.name, layout.size, layout.align
                    ),
                );
                true
            }
            "readField" if args.len() == 2 => {
                let ptr_js = self.nested(args[0]);
                let raw = self.text(args[1]).trim();
                let fname = raw.trim_matches(|c| c == '"' || c == '\'' || c == '`');
                let Some(field) = layout.field(fname) else {
                    return false;
                };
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
                    crate::struct_layout::StructFieldType::Ptr => "readPtr",
                    crate::struct_layout::StructFieldType::Struct(_) => return false,
                };
                self.replace(n, format!("{recv}.{reader}({ptr_js}, {})", field.offset));
                true
            }
            "writeField" if args.len() == 3 => {
                let ptr_js = self.nested(args[0]);
                let raw = self.text(args[1]).trim();
                let fname = raw.trim_matches(|c| c == '"' || c == '\'' || c == '`');
                let Some(field) = layout.field(fname) else {
                    return false;
                };
                let val_js = self.nested(args[2]);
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
                    crate::struct_layout::StructFieldType::Ptr => "writePtr",
                    crate::struct_layout::StructFieldType::Struct(_) => return false,
                };
                self.replace(
                    n,
                    format!("{recv}.{writer}({ptr_js}, {}, {val_js})", field.offset),
                );
                true
            }
            _ => false,
        }
    }
    fn remove(&mut self, a: usize, b: usize) {
        self.changes.push((a, b, String::new()));
    }
    fn replace(&mut self, n: N, text: String) {
        self.changes.push((self.start(n), end(n), text));
    }
    fn angles(&mut self, nodes: &[N]) {
        if let (Some(&first), Some(&last)) = (nodes.first(), nodes.last())
            && let Some(a) = self.source[..pos(first)].rfind('<')
            && let Some(b) = self.source[end(last)..].find('>')
        {
            self.remove(a, end(last) + b + 1);
        }
    }
    // Only reuse syntax when deletion leaves exactly the same expression grammar.
    // No type assertions, generics, contextual keywords, modifiers or ASI-sensitive edits.
    fn reusable(&self, n: N) -> bool {
        match n.kind() {
            K::InterfaceDeclaration => {
                n.parent().is_some_and(|p| {
                    p.kind() == K::SourceFile
                        && p.as_source_file().statements().nodes().first() == Some(&n)
                }) && self.source[end(n)..].starts_with(['\r', '\n'])
            }
            K::VariableDeclaration | K::Parameter | K::FunctionDeclaration => {
                if !n
                    .name()
                    .is_some_and(|id| id.kind() == K::Identifier && id.text() != "this")
                    || n.kind() == K::FunctionDeclaration
                        && (n.body().is_none() || !n.type_parameters().is_empty())
                {
                    return false;
                }
                if let Some(t) = n.type_node() {
                    let mut base = t;
                    while base.kind() == K::ArrayType {
                        base = base.as_array_type_node().element_type();
                    }
                    if !(matches!(
                        base.kind(),
                        K::NumberKeyword | K::BooleanKeyword | K::StringKeyword
                    ) || base.kind() == K::TypeReference
                        && base.as_type_reference_node().type_name().kind() == K::Identifier
                        && base.type_arguments().is_empty())
                    {
                        return false;
                    }
                    let Some(colon) = self.source[..pos(t)].rfind(':') else {
                        return false;
                    };
                    let before = self.source[..colon].trim_end();
                    if n.kind() == K::FunctionDeclaration {
                        if !before.ends_with(')') {
                            return false;
                        }
                    } else if before.len() != end(n.name().unwrap()) {
                        return false;
                    }
                    if self.source[colon..end(t)].contains(['\n', '\r', '/'])
                        || !self.source[end(t)..]
                            .trim_start()
                            .starts_with(['=', ',', ')', ';', '{'])
                    {
                        return false;
                    }
                }
                true
            }
            K::Identifier => !matches!(
                n.text(),
                "await"
                    | "yield"
                    | "async"
                    | "interface"
                    | "declare"
                    | "using"
                    | "let"
                    | "as"
                    | "satisfies"
            ),
            K::NumericLiteral => {
                !self.text(n).starts_with('0')
                    || self.text(n).len() == 1
                    || self.text(n).starts_with("0.")
            }
            K::CallExpression => n.type_arguments().is_empty(),
            K::VariableStatement
            | K::VariableDeclarationList
            | K::ForStatement
            | K::Block
            | K::ExpressionStatement
            | K::ReturnStatement
            | K::IfStatement
            | K::WhileStatement
            | K::BinaryExpression
            | K::PrefixUnaryExpression
            | K::PostfixUnaryExpression
            | K::ParenthesizedExpression
            | K::ConditionalExpression
            | K::PropertyAccessExpression
            | K::ElementAccessExpression
            | K::TrueKeyword
            | K::FalseKeyword
            | K::StringLiteral
            | K::NullKeyword
            | K::ArrayLiteralExpression
            | K::ObjectLiteralExpression
            | K::PropertyAssignment => true,
            K::QuestionToken | K::ColonToken => n
                .parent()
                .is_some_and(|p| p.kind() == K::ConditionalExpression),
            _ => n.parent().is_some_and(|p| {
                p.kind() == K::BinaryExpression && p.as_binary_expression().operator_token == n
            }),
        }
    }
    fn visit(&mut self, n: N) {
        if self.direct && !self.reusable(n) {
            self.direct = false;
        }
        let k = n.kind();
        if matches!(
            k,
            K::InterfaceDeclaration
                | K::TypeAliasDeclaration
                | K::IndexSignature
                | K::NotEmittedStatement
        ) || n.modifier_flags().contains(M::Ambient)
            || k == K::PropertyDeclaration && n.modifier_flags().contains(M::Abstract)
            || matches!(
                k,
                K::FunctionDeclaration
                    | K::MethodDeclaration
                    | K::Constructor
                    | K::GetAccessor
                    | K::SetAccessor
            ) && n.body().is_none()
            || k == K::ImportDeclaration && n.import_clause().is_some_and(|c| c.is_type_only())
            || k == K::ExportDeclaration && n.is_type_only()
            || k == K::HeritageClause && n.as_heritage_clause().token == K::ImplementsKeyword
        {
            self.direct &= k == K::InterfaceDeclaration;
            self.remove(self.start(n), end(n));
            return;
        }
        match k {
            K::JsxElement | K::JsxSelfClosingElement | K::JsxFragment => {
                self.replace(n, self.jsx(n));
                return;
            }
            K::ModuleDeclaration | K::EnumDeclaration => {
                self.replace(n, self.namespace(n, false));
                return;
            }
            K::NamedImports | K::NamedExports => {
                let names = n
                    .elements()
                    .iter()
                    .filter(|s| !s.is_type_only())
                    .map(|&s| self.text(s))
                    .collect::<Vec<_>>();
                self.replace(n, format!("{{ {} }}", names.join(", ")));
                return;
            }
            K::AsExpression
            | K::SatisfiesExpression
            | K::NonNullExpression
            | K::TypeAssertionExpression => {
                if let Some(e) = n.expression() {
                    self.remove(self.start(n), self.start(e));
                    self.remove(end(e), end(n));
                    self.visit(e)
                }
                return;
            }
            K::ClassDeclaration
            | K::ClassExpression
            | K::FunctionDeclaration
            | K::FunctionExpression
            | K::ArrowFunction
            | K::MethodDeclaration => self.angles(n.type_parameters()),
            K::CallExpression => {
                if !self.structs.is_empty()
                    && !n.type_arguments().is_empty()
                    && self.try_lower_unsafe_generic_call(n)
                {
                    return;
                }
                self.angles(n.type_arguments());
            }
            K::NewExpression
            | K::TaggedTemplateExpression
            | K::ExpressionWithTypeArguments => self.angles(n.type_arguments()),
            K::Parameter if n.name().is_some_and(|s| self.text(s) == "this") => {
                let after = tsrs_scanner::skip_trivia(self.source, end(n) as u32) as usize;
                self.remove(
                    self.start(n),
                    if self.source[after..].starts_with(',') {
                        after + 1
                    } else {
                        end(n)
                    },
                );
                return;
            }
            K::Constructor => {
                let mut props = String::new();
                for &p in n.parameters() {
                    if p.modifier_flags().intersects(M::ParameterPropertyModifier)
                        && let Some(id) = p.name()
                    {
                        let name = self.text(id);
                        props.push_str(&format!("this.{name}={name};"));
                    }
                }
                if !props.is_empty()
                    && let Some(body) = n.body()
                {
                    let mut at = self.start(body) + 1;
                    for &s in body.statements() {
                        if s.kind() == K::ExpressionStatement
                            && let Some(e) = s.expression()
                            && e.kind() == K::CallExpression
                            && e.expression().is_some_and(|c| c.kind() == K::SuperKeyword)
                        {
                            at = end(s);
                            props.insert(0, ';');
                            break;
                        }
                    }
                    self.changes.push((at, at, props));
                }
            }
            _ => {}
        }
        let annotation = if matches!(
            k,
            K::Parameter
                | K::PropertyDeclaration
                | K::VariableDeclaration
                | K::FunctionDeclaration
                | K::FunctionExpression
                | K::MethodDeclaration
                | K::GetAccessor
                | K::SetAccessor
                | K::ArrowFunction
        ) {
            n.type_node()
        } else {
            None
        };
        if let Some(t) = annotation
            && let Some(colon) = self.source[..pos(t)].rfind(':')
        {
            self.remove(colon, end(t));
        }
        n.for_each_child(&mut |child| {
            if child.kind() == K::TypeParameter {
                self.direct = false;
            }
            if annotation == Some(child) || child.kind() == K::TypeParameter {
                return false;
            }
            if matches!(
                child.kind(),
                K::PrivateKeyword
                    | K::ProtectedKeyword
                    | K::ReadonlyKeyword
                    | K::PublicKeyword
                    | K::OverrideKeyword
                    | K::AbstractKeyword
            ) || matches!(
                k,
                K::Parameter
                    | K::MethodDeclaration
                    | K::PropertyDeclaration
                    | K::VariableDeclaration
            ) && matches!(child.kind(), K::QuestionToken | K::ExclamationToken)
            {
                self.direct = false;
                self.remove(self.start(child), end(child));
            } else {
                self.visit(child)
            }
            false
        });
    }
    fn namespace(&self, n: N, inner: bool) -> String {
        let Some(id) = n.name() else {
            return String::new();
        };
        let name = self.text(id);
        let export = if !inner && n.modifier_flags().contains(M::Export) {
            "export "
        } else {
            ""
        };
        let mut out = format!("{export}var {name}; (function({name}){{");
        if n.kind() == K::EnumDeclaration {
            let mut prev = None;
            let mut members = std::collections::HashSet::new();
            for &m in n.members() {
                let Some(key) = m.name() else { continue };
                let value = key.text();
                let mut string = false;
                let init = if let Some(e) = m.initializer() {
                    string = e.kind() == K::StringLiteral;
                    let mut sub = Self {
                        source: self.source,
                        changes: vec![],
                        direct: false,
                        structs: self.structs,
                    };
                    sub.visit(e);
                    fn qualify(
                        node: N,
                        known: &std::collections::HashSet<String>,
                        name: &str,
                        sub: &mut Edits<'_>,
                    ) {
                        if node.kind() == K::Identifier && known.contains(node.text()) {
                            sub.replace(node, format!("{name}.{}", node.text()));
                            return;
                        }
                        if node.kind() == K::PropertyAccessExpression {
                            if let Some(e) = node.expression() {
                                qualify(e, known, name, sub)
                            }
                            return;
                        }
                        node.for_each_child(&mut |c| {
                            qualify(c, known, name, sub);
                            false
                        });
                    }
                    qualify(e, &members, name, &mut sub);
                    sub.render(self.start(e), end(e))
                } else {
                    prev.map_or_else(|| "0".into(), |p: String| format!("{name}[{p:?}]+1"))
                };
                let assignment = format!("{name}[{value:?}]={init}");
                if string {
                    out.push_str(&format!("{assignment};"))
                } else {
                    out.push_str(&format!("{name}[{assignment}]={value:?};"))
                }
                prev = Some(value.to_string());
                members.insert(value.to_string());
            }
        } else if let Some(body) = n.body() {
            let list = if body.kind() == K::ModuleBlock {
                body.statements()
            } else {
                std::slice::from_ref(&body)
            };
            for &s in list {
                let exported =
                    s.modifier_flags().contains(M::Export) || body.kind() != K::ModuleBlock;
                let js = if matches!(s.kind(), K::EnumDeclaration | K::ModuleDeclaration) {
                    self.namespace(s, true)
                } else {
                    self.nested(s)
                };
                if js.is_empty() {
                    continue;
                }
                out.push_str(js.strip_prefix("export").unwrap_or(&js));
                out.push_str(";\n");
                if exported {
                    let mut publish = |id: N| {
                        let key = self.text(id);
                        out.push_str(&format!("{name}.{key}={key};"));
                    };
                    if s.kind() == K::VariableStatement {
                        for &d in s
                            .as_variable_statement()
                            .declaration_list
                            .as_variable_declaration_list()
                            .declarations
                            .nodes()
                        {
                            if let Some(id) = d.name() {
                                publish(id)
                            }
                        }
                    } else if let Some(id) = s.name() {
                        publish(id)
                    }
                }
            }
        }
        out.push_str(&format!("}})({name}||({name}={{}}));"));
        out
    }
    fn jsx(&self, n: N) -> String {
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
        let tag = tag.map_or_else(
            || "Fragment".to_owned(),
            |id| {
                let key = self.text(id);
                if !key.contains('.')
                    && (key.starts_with(|c: char| c.is_ascii_lowercase())
                        || key.contains(['-', ':']))
                {
                    format!("{key:?}")
                } else {
                    key.to_owned()
                }
            },
        );
        let mut props = Vec::new();
        if let Some(attrs) = attributes {
            attrs.for_each_child(&mut |a| {
                if a.kind() == K::JsxSpreadAttribute {
                    props.push(format!(
                        "...({})",
                        self.nested(a.as_jsx_spread_attribute().expression)
                    ))
                } else {
                    let attr = a.as_jsx_attribute();
                    let key = self.text(attr.name);
                    let value = attr.initializer.map_or_else(
                        || "true".into(),
                        |v| match v.kind() {
                            K::JsxExpression => v.as_jsx_expression().expression.map_or_else(
                                || "undefined".into(),
                                |e| format!("({})", self.nested(e)),
                            ),
                            K::StringLiteral => quote(v.text()),
                            _ => self.nested(v),
                        },
                    );
                    props.push(format!("{key:?}:{value}"))
                }
                false
            });
        }
        let props = if props.is_empty() {
            "null".to_owned()
        } else {
            format!("{{{}}}", props.join(","))
        };
        let mut out = format!("h({tag}, {props}");
        for &c in children {
            let child = match c.kind() {
                K::JsxText => {
                    let text = &self.source[pos(c)..end(c)];
                    let mut lines = text.lines().enumerate().peekable();
                    let mut parts = vec![];
                    while let Some((i, line)) = lines.next() {
                        let line = if i > 0 { line.trim_start() } else { line };
                        let line = if lines.peek().is_some() || text.ends_with('\n') {
                            line.trim_end()
                        } else {
                            line
                        };
                        if !line.is_empty() {
                            parts.push(line)
                        }
                    }
                    if parts.is_empty() {
                        continue;
                    }
                    quote(&parts.join(" "))
                }
                K::JsxExpression => {
                    let Some(e) = c.as_jsx_expression().expression else {
                        continue;
                    };
                    format!("({})", self.nested(e))
                }
                _ => self.jsx(c),
            };
            out.push_str(", ");
            out.push_str(&child)
        }
        out.push(')');
        out
    }
}
fn quote(text: &str) -> String {
    let mut decoded = String::with_capacity(text.len());
    for (i, part) in text.split('&').enumerate() {
        if i == 0 {
            decoded.push_str(part);
            continue;
        }
        if let Some((entity, rest)) = part.split_once(';') {
            let symbol = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some('\u{a0}'),
                "copy" => Some('©'),
                "reg" => Some('®'),
                _ => entity
                    .strip_prefix('#')
                    .and_then(|num| {
                        if let Some(hex) = num.strip_prefix(['x', 'X']) {
                            u32::from_str_radix(hex, 16).ok()
                        } else {
                            num.parse().ok()
                        }
                    })
                    .and_then(char::from_u32),
            };
            if let Some(c) = symbol {
                decoded.push(c);
                decoded.push_str(rest);
                continue;
            }
        }
        decoded.push('&');
        decoded.push_str(part);
    }
    format!("{decoded:?}")
}
