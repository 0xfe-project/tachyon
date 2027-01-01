//! String records: flat, or a rope.
//!
//! The flat representation is canonical: a string whose code units all fit
//! in one byte is always `OneByte`, so two records with equal content have
//! equal representations. A rope is a concatenation of two strings that
//! flattens on the first use of its units ([`super::Heap::string`]); its
//! length and width are known without flattening.

use alloc::{boxed::Box, rc::Rc, string::String, vec::Vec};
use core::cell::{Cell, OnceCell};

use super::arena::Record;
use super::object::NONE;

/// Inline storage capacity for short one-byte strings (fits inside the existing
/// 16-byte `Box<[u8]>` payload of `StringRepr` with zero heap allocation).
pub const INLINE_MAX: usize = 15;

/// Minimum length for zero-copy sliced one-byte string views (shorter slices
/// fit directly in `StringRepr::Inline` with zero heap allocation).
pub const SLICE_MIN_LEN: usize = 16;

#[derive(Clone, Debug)]
pub enum StringRepr {
    /// Short one-byte string stored inline (0..=15 bytes, zero malloc).
    Inline([u8; INLINE_MAX], u8),
    /// Heap-allocated one-byte buffer, reference-counted so `SlicedOneByte`
    /// views can share it without copying.
    OneByte(Rc<[u8]>),
    /// Zero-copy slice `buf[start..start + len]` over a shared one-byte buffer.
    SlicedOneByte {
        buf: Rc<[u8]>,
        start: u32,
        len: u32,
    },
    TwoByte(Box<[u16]>),
}

impl PartialEq for StringRepr {
    fn eq(&self, other: &Self) -> bool {
        match (self.as_one_byte(), other.as_one_byte()) {
            (Some(a), Some(b)) => a == b,
            (None, None) => match (self, other) {
                (StringRepr::TwoByte(a), StringRepr::TwoByte(b)) => a == b,
                _ => false,
            },
            _ => false,
        }
    }
}

impl Eq for StringRepr {}

impl StringRepr {
    #[inline]
    pub fn from_one_byte_slice(bytes: &[u8]) -> StringRepr {
        if bytes.len() <= INLINE_MAX {
            let mut buf = [0u8; INLINE_MAX];
            buf[..bytes.len()].copy_from_slice(bytes);
            StringRepr::Inline(buf, bytes.len() as u8)
        } else {
            StringRepr::OneByte(bytes.into())
        }
    }

    /// Returns a zero-copy `SlicedOneByte` view for one-byte slices >= `SLICE_MIN_LEN`
    /// when the backing buffer isn't disproportionately huge; falls back to inline or
    /// compact copy otherwise.
    #[inline]
    pub fn slice_one_byte(&self, start: usize, end: usize) -> Option<StringRepr> {
        let slice_len = end - start;
        match self {
            StringRepr::Inline(buf, _) => Some(StringRepr::from_one_byte_slice(&buf[start..end])),
            StringRepr::OneByte(buf) => {
                if slice_len <= INLINE_MAX {
                    Some(StringRepr::from_one_byte_slice(&buf[start..end]))
                } else if slice_len >= SLICE_MIN_LEN
                    && (buf.len() <= 64 * 1024 || slice_len.saturating_mul(8) >= buf.len())
                {
                    Some(StringRepr::SlicedOneByte {
                        buf: Rc::clone(buf),
                        start: start as u32,
                        len: slice_len as u32,
                    })
                } else {
                    Some(StringRepr::from_one_byte_slice(&buf[start..end]))
                }
            }
            StringRepr::SlicedOneByte {
                buf, start: base, ..
            } => {
                let abs_start = *base as usize + start;
                let abs_end = abs_start + slice_len;
                if slice_len <= INLINE_MAX {
                    Some(StringRepr::from_one_byte_slice(&buf[abs_start..abs_end]))
                } else if slice_len >= SLICE_MIN_LEN
                    && (buf.len() <= 64 * 1024 || slice_len.saturating_mul(8) >= buf.len())
                {
                    Some(StringRepr::SlicedOneByte {
                        buf: Rc::clone(buf),
                        start: abs_start as u32,
                        len: slice_len as u32,
                    })
                } else {
                    Some(StringRepr::from_one_byte_slice(&buf[abs_start..abs_end]))
                }
            }
            StringRepr::TwoByte(_) => None,
        }
    }

    #[inline]
    pub fn as_one_byte(&self) -> Option<&[u8]> {
        match self {
            StringRepr::Inline(buf, len) => Some(&buf[..usize::from(*len)]),
            StringRepr::OneByte(bytes) => Some(bytes),
            StringRepr::SlicedOneByte { buf, start, len } => {
                let s = *start as usize;
                Some(&buf[s..s + *len as usize])
            }
            StringRepr::TwoByte(_) => None,
        }
    }

    pub fn from_text(text: &str) -> StringRepr {
        if text.is_ascii() {
            return StringRepr::from_one_byte_slice(text.as_bytes());
        }
        let units: Vec<u16> = text.encode_utf16().collect();
        StringRepr::from_units(&units)
    }

    pub fn from_units(units: &[u16]) -> StringRepr {
        if units.iter().all(|&unit| unit <= 0xFF) {
            if units.len() <= INLINE_MAX {
                let mut buf = [0u8; INLINE_MAX];
                for (dst, &u) in buf.iter_mut().zip(units.iter()) {
                    *dst = u as u8;
                }
                StringRepr::Inline(buf, units.len() as u8)
            } else {
                StringRepr::OneByte(units.iter().map(|&unit| unit as u8).collect())
            }
        } else {
            StringRepr::TwoByte(units.into())
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            StringRepr::Inline(_, len) => usize::from(*len),
            StringRepr::OneByte(bytes) => bytes.len(),
            StringRepr::SlicedOneByte { len, .. } => *len as usize,
            StringRepr::TwoByte(units) => units.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn unit(&self, index: usize) -> u16 {
        match self {
            StringRepr::Inline(buf, _) => u16::from(buf[index]),
            StringRepr::OneByte(bytes) => u16::from(bytes[index]),
            StringRepr::SlicedOneByte { buf, start, .. } => u16::from(buf[*start as usize + index]),
            StringRepr::TwoByte(units) => units[index],
        }
    }

    pub fn units(&self) -> impl Iterator<Item = u16> + '_ {
        (0..self.len()).map(|index| self.unit(index))
    }

    #[inline]
    pub fn content_bytes(&self) -> usize {
        match self {
            StringRepr::Inline(_, _) | StringRepr::SlicedOneByte { .. } => 0,
            StringRepr::OneByte(bytes) => bytes.len(),
            StringRepr::TwoByte(units) => units.len() * 2,
        }
    }

    /// Lossy conversion for diagnostics and tests.
    pub fn to_rust_string(&self) -> String {
        match self {
            StringRepr::Inline(buf, len) => buf[..usize::from(*len)]
                .iter()
                .map(|&byte| char::from(byte))
                .collect(),
            StringRepr::OneByte(bytes) => bytes.iter().map(|&byte| char::from(byte)).collect(),
            StringRepr::SlicedOneByte { buf, start, len } => buf
                [*start as usize..*start as usize + *len as usize]
                .iter()
                .map(|&byte| char::from(byte))
                .collect(),
            StringRepr::TwoByte(units) => String::from_utf16_lossy(units),
        }
    }

    /// The canonical array index (`0 ..= 2^32 - 2`) this string spells, if any.
    pub fn array_index(&self) -> Option<u32> {
        array_index(self.len(), self.units())
    }

    pub fn content_hash(&self) -> u32 {
        content_hash(self.units())
    }
}

/// The canonical array index (`0 ..= 2^32 - 2`) that `len` units spell, if any.
pub fn array_index(len: usize, mut units: impl Iterator<Item = u16>) -> Option<u32> {
    if len == 0 || len > 10 {
        return None;
    }
    let first = units.next()?;
    if first == u16::from(b'0') {
        return (len == 1).then_some(0);
    }
    let mut value: u64 = 0;
    for unit in core::iter::once(first).chain(units) {
        let digit = unit
            .checked_sub(u16::from(b'0'))
            .filter(|digit| *digit <= 9)?;
        value = value * 10 + u64::from(digit);
    }
    (value < u64::from(u32::MAX)).then_some(value as u32)
}

pub fn content_hash(units: impl Iterator<Item = u16>) -> u32 {
    let mut hash: u32 = 0x811C_9DC5;
    for unit in units {
        hash = (hash ^ u32::from(unit)).wrapping_mul(0x0100_0193);
    }
    hash
}

/// What keeps an atom alive besides its holders.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AtomKeep {
    /// Nothing: it lives while a value, shape or unit names it.
    Weak,
    /// On `Heap::held_atoms`, until its compilation ends
    /// ([`super::AtomMode::Hold`]).
    Held,
    /// The heap's lifetime ([`super::AtomMode::Pin`]).
    Pinned,
}

pub struct StringRecord {
    /// The units; unset while the record is an unflattened rope (whose
    /// halves are in `Heap::ropes`).
    flat: OnceCell<StringRepr>,
    len: u32,
    one_byte: bool,
    born_rope: bool,
    /// Computed on first use; 0 means not yet computed.
    hash: Cell<u32>,
    pub is_atom: bool,
    /// What keeps an atom alive besides its holders.
    pub keep: AtomKeep,
    /// For atoms spelling an array index too large for an immediate
    /// `PropertyKey`: that index, else [`NONE`].
    pub array_index: u32,
}

const _: () = assert!(size_of::<StringRecord>() <= 48);

impl StringRecord {
    pub fn new(repr: StringRepr) -> Self {
        let len = repr.len() as u32;
        let one_byte = repr.as_one_byte().is_some();
        StringRecord {
            flat: OnceCell::from(repr),
            len,
            one_byte,
            born_rope: false,
            hash: Cell::new(0),
            is_atom: false,
            keep: AtomKeep::Weak,
            array_index: NONE,
        }
    }

    /// A rope `len` units long; the heap records its halves.
    pub fn rope(len: u32, one_byte: bool) -> Self {
        StringRecord {
            flat: OnceCell::new(),
            len,
            one_byte,
            born_rope: true,
            hash: Cell::new(0),
            is_atom: false,
            keep: AtomKeep::Weak,
            array_index: NONE,
        }
    }

    /// The units. A rope reached through [`super::Heap::string`] is flat.
    #[inline]
    pub fn repr(&self) -> &StringRepr {
        self.flat.get().expect("a flattened string")
    }

    pub(crate) fn flat(&self) -> Option<&StringRepr> {
        self.flat.get()
    }

    pub(crate) fn set_flat(&self, repr: StringRepr) {
        let _ = self.flat.set(repr);
    }

    /// The bytes a flattened rope holds, which the heap counts (the arena
    /// counted the rope as empty).
    pub(crate) fn flattened_rope_bytes(&self) -> usize {
        match self.flat.get() {
            Some(flat) if self.born_rope => flat.content_bytes(),
            _ => 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn is_one_byte(&self) -> bool {
        self.one_byte
    }

    pub fn hash(&self) -> u32 {
        let cached = self.hash.get();
        if cached != 0 {
            return cached;
        }
        let hash = self.repr().content_hash().max(1);
        self.hash.set(hash);
        hash
    }
}

impl Record for StringRecord {
    fn vacant() -> Self {
        StringRecord::new(StringRepr::Inline([0; INLINE_MAX], 0))
    }

    fn extra_bytes(&self) -> usize {
        match self.flat.get() {
            Some(flat) if !self.born_rope => flat.content_bytes(),
            _ => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn representation_is_canonical() {
        assert_eq!(
            StringRepr::from_text("abc"),
            StringRepr::OneByte(b"abc".to_vec().into())
        );
        assert_eq!(
            StringRepr::from_text("caf\u{e9}"),
            StringRepr::from_units(&[99, 97, 102, 0xE9])
        );
        assert!(matches!(
            StringRepr::from_text("\u{3b1}"),
            StringRepr::TwoByte(_)
        ));
        assert_eq!(StringRepr::from_text("\u{1F600}").len(), 2);
        assert_eq!(
            StringRepr::from_text("\u{3b1}x").to_rust_string(),
            "\u{3b1}x"
        );
    }

    #[test]
    fn array_index_is_canonical_u32_below_max() {
        let index = |text: &str| StringRepr::from_text(text).array_index();
        assert_eq!(index("0"), Some(0));
        assert_eq!(index("10"), Some(10));
        assert_eq!(index("4294967294"), Some(u32::MAX - 1));
        assert_eq!(index("4294967295"), None);
        assert_eq!(index("01"), None);
        assert_eq!(index(""), None);
        assert_eq!(index("-1"), None);
        assert_eq!(index("99999999999"), None);
    }

    #[test]
    fn sliced_one_byte_shares_backing_buffer_without_copy() {
        let base =
            StringRepr::from_text("abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ");
        assert!(matches!(base, StringRepr::OneByte(_)));
        let sliced = base.slice_one_byte(4, 28).unwrap();
        assert!(matches!(
            sliced,
            StringRepr::SlicedOneByte {
                start: 4,
                len: 24,
                ..
            }
        ));
        assert_eq!(sliced.as_one_byte().unwrap(), b"efghijklmnopqrstuvwxyz01");
        let sub = sliced.slice_one_byte(2, 20).unwrap();
        assert!(matches!(
            sub,
            StringRepr::SlicedOneByte {
                start: 6,
                len: 18,
                ..
            }
        ));
        assert_eq!(sub.as_one_byte().unwrap(), b"ghijklmnopqrstuvwx");
        let tiny = sub.slice_one_byte(1, 5).unwrap();
        assert!(matches!(tiny, StringRepr::Inline(_, 4)));
        assert_eq!(tiny.as_one_byte().unwrap(), b"hijk");
    }
}
