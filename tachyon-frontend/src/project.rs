//! Project a bound tsrs file onto Tachyon execution syntax.
use super::syntax::*;
use rustc_hash::FxHashMap as HashMap;
use tsrs_ast::Kind;
use tsrs_core::P;
type N = P<tsrs_ast::Node>;
mod expr;
mod modules;
mod stmt;
struct Project<'a> {
    source: &'a str,
    symbols: &'a HashMap<u32, u32>,
}
impl Project<'_> {
    fn span(&self, n: N) -> Span {
        let end = n.end().source_offset().unwrap_or_default();
        let start =
            tsrs_scanner::skip_trivia(self.source, n.pos().source_offset().unwrap_or(end)).min(end);
        Span { start, end }
    }
    fn raw(&self, n: N) -> &str {
        let s = self.span(n);
        &self.source[s.start as usize..s.end as usize]
    }
    fn ident(&self, n: N) -> BindingIdentifier {
        let span = self.span(n);
        BindingIdentifier {
            span,
            name: n.text().to_owned(),
            symbol_id: self.symbols.get(&span.start).copied().map(SymbolId).into(),
        }
    }
    fn reference(&self, n: N) -> IdentifierReference {
        let span = self.span(n);
        IdentifierReference {
            span,
            name: if n.text() == "l$t" && self.raw(n) == "let" {
                "let".into()
            } else {
                n.text().to_owned()
            },
            reference_id: self.symbols.get(&span.start).copied().map(SymbolId).into(),
        }
    }
}
/// A scoped view: arena nodes stay private and cannot escape the visitor.
pub struct ProgramView<'a> {
    p: Project<'a>,
    nodes: &'a [N],
    pub directives: Vec<Directive>,
}
impl<'a> ProgramView<'a> {
    pub(super) fn new(
        file: P<tsrs_ast::SourceFile>,
        source: &'a str,
        symbols: &'a HashMap<u32, u32>,
    ) -> Self {
        let p = Project { source, symbols };
        let nodes = file.statements().nodes();
        let directives = phase!(4, p.directives(nodes));
        Self {
            p,
            nodes: &nodes[directives.len()..],
            directives,
        }
    }
    pub fn source(&self) -> &str {
        self.p.source
    }
    pub fn statements(&self) -> impl ExactSizeIterator<Item = Statement> + '_ {
        self.nodes.iter().map(|&n| phase!(4, self.p.stmt(n)))
    }
    /// Read hoist information without projecting any function bodies.
    pub fn function_headers(&self) -> impl Iterator<Item = (usize, &str, Span)> + '_ {
        self.nodes.iter().enumerate().filter_map(|(i, &n)| {
            if !hoisted(n) {
                return None;
            }
            Some((i, n.name()?.text(), self.p.span(n)))
        })
    }
    pub fn function_at(&self, index: usize) -> Function {
        let n = self.nodes[index];
        assert!(hoisted(n));
        phase!(4, self.p.function(n))
    }
    pub fn non_functions(&self) -> impl Iterator<Item = Statement> + '_ {
        self.nodes
            .iter()
            .filter(|&&n| !hoisted(n))
            .map(|&n| phase!(4, self.p.stmt(n)))
    }
    pub(super) fn into_program(self) -> Program {
        Program {
            span: Span::new(0, self.source().len() as u32),
            body: self.statements().collect(),
            directives: self.directives,
        }
    }
}
fn hoisted(n: N) -> bool {
    n.kind() == Kind::FunctionDeclaration
        && !n.modifier_flags().contains(tsrs_ast::ModifierFlags::Export)
}
