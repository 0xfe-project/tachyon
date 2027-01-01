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
    original: &'a str,
    cuts: &'a [(u32, u32)],
    cursor: std::cell::Cell<usize>,
    symbols: &'a HashMap<u32, u32>,
    structs: &'a [crate::struct_layout::StructLayout],
}
impl Project<'_> {
    fn translated(&self, p: u32) -> u32 {
        // Most child nodes share the parent's erasure interval. Large jumps
        // (including hoisted functions) still use logarithmic lookup.
        let mut i = self.cursor.get();
        if i > 0 && self.cuts[i - 1].0 > p || i < self.cuts.len() && self.cuts[i].0 <= p {
            i = self.cuts.partition_point(|&(end, _)| end <= p);
            self.cursor.set(i);
        }
        if i == 0 { p } else { p - self.cuts[i - 1].1 }
    }
    fn original_span(&self, n: N) -> Span {
        let end = n.end().source_offset().unwrap_or_default();
        let start =
            crate::token_start(self.original, n.pos().source_offset().unwrap_or(end)).min(end);
        Span { start, end }
    }
    fn translate(&self, s: Span) -> Span {
        if self.cuts.is_empty() {
            return s;
        }
        Span::new(self.translated(s.start), self.translated(s.end))
    }
    fn span(&self, n: N) -> Span {
        self.translate(self.original_span(n))
    }
    fn raw(&self, n: N) -> &str {
        let s = self.span(n);
        &self.source[s.start as usize..s.end as usize]
    }
    fn ident(&self, n: N) -> BindingIdentifier {
        let span = self.original_span(n);
        BindingIdentifier {
            span: self.translate(span),
            name: n.text().into(),
            symbol_id: self.symbols.get(&span.start).copied().map(SymbolId).into(),
        }
    }
    fn reference(&self, n: N) -> IdentifierReference {
        let span = self.original_span(n);
        IdentifierReference {
            span: self.translate(span),
            name: if n.text() == "l$t" && self.raw(n) == "let" {
                "let".into()
            } else if n.text() == "aw$it" && self.raw(n) == "await" {
                "await".into()
            } else {
                n.text().into()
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
        Self::from_tree_with_structs(file, source, symbols, source, &[], &[])
    }
    pub(super) fn with_structs(
        file: P<tsrs_ast::SourceFile>,
        source: &'a str,
        symbols: &'a HashMap<u32, u32>,
        structs: &'a [crate::struct_layout::StructLayout],
    ) -> Self {
        Self::from_tree_with_structs(file, source, symbols, source, &[], structs)
    }
    pub(super) fn from_tree(
        file: P<tsrs_ast::SourceFile>,
        source: &'a str,
        symbols: &'a HashMap<u32, u32>,
        original: &'a str,
        cuts: &'a [(u32, u32)],
    ) -> Self {
        Self::from_tree_with_structs(file, source, symbols, original, cuts, &[])
    }
    fn from_tree_with_structs(
        file: P<tsrs_ast::SourceFile>,
        source: &'a str,
        symbols: &'a HashMap<u32, u32>,
        original: &'a str,
        cuts: &'a [(u32, u32)],
        structs: &'a [crate::struct_layout::StructLayout],
    ) -> Self {
        let p = Project {
            source,
            symbols,
            original,
            cuts,
            cursor: std::cell::Cell::new(0),
            structs,
        };
        let nodes = file.statements().nodes();
        let nodes = if !cuts.is_empty()
            && nodes
                .first()
                .is_some_and(|n| n.kind() == Kind::InterfaceDeclaration)
        {
            &nodes[1..]
        } else {
            nodes
        };
        let directives = phase!(4, p.directives(nodes));
        Self {
            p,
            nodes: &nodes[directives.len()..],
            directives,
        }
    }
    #[cfg(test)]
    pub(crate) fn reuses_typescript(&self) -> bool {
        !self.p.cuts.is_empty()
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
        && !n
            .modifier_flags()
            .contains(tsrs_ast::ModifierFlags::Ambient)
        && n.body().is_some()
}
