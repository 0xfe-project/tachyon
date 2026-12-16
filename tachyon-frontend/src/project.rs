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
pub(super) fn program(
    file: P<tsrs_ast::SourceFile>,
    source: &str,
    symbols: &HashMap<u32, u32>,
) -> Program {
    let p = Project { source, symbols };
    let nodes = file.statements().nodes();
    let directives = p.directives(nodes);
    let body = nodes
        .iter()
        .skip(directives.len())
        .map(|&n| p.stmt(n))
        .collect();
    Program {
        span: Span::new(0, source.len() as u32),
        directives,
        body,
    }
}
