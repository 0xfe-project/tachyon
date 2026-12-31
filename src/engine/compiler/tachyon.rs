//! tsrs diagnostic conversion. Stack IR lowering lives in parser::tsrs.

use crate::engine::api::error::Error;
use crate::source::{SourceLocation, SourceSpan};

pub(super) fn diagnostic_error(diagnostic: tachyon_frontend::Diagnostic) -> Error {
    if diagnostic.message
        == "unparenthesized unary expression can't appear on the left-hand side of '**'"
    {
        return Error::new(
            crate::engine::api::error::ErrorKind::Syntax,
            diagnostic.message,
        );
    }
    let start = SourceLocation::new(
        diagnostic.span.map_or(0, |span| span.start as usize),
        diagnostic.line as u32,
        diagnostic.column as u32,
    );
    let end = SourceLocation::new(
        diagnostic
            .span
            .map_or(start.byte_offset, |span| span.end as usize),
        diagnostic.line as u32,
        diagnostic.column as u32,
    );
    Error::syntax(diagnostic.message, SourceSpan::new(start, end))
}
