//! Fast path for \`JSON.parse(text)\` without a reviver.
//!
//! Operates directly on one-byte Latin-1 input without transcoding to \`Vec<u16>\`,
//! uses SWAR string scanning, zero-allocation integer & decimal float parsing,
//! a per-parse property-key cache backed by \`AtomMode::Hold\`, one-shot dense
//! array allocation, and shape-guided one-shot object allocation.

use alloc::vec::Vec;

use crate::PropertyKey;
use crate::heap::atom::KeyKind;
use crate::heap::object::ObjectKind;
use crate::heap::{AtomMode, HeapError};
use crate::runtime::Intrinsic;
use crate::shape::PropertyFlags;
use crate::value::{ObjectId, ShapeId, Value};
use crate::vm::object as internal;
use crate::vm::{Cx, Throw, error, number, ops};

use super::json::MAX_DEPTH;

pub(super) enum FastParseOutcome {
    Done(Value),
    Bail,
}

enum FastErr {
    Bail,
    Throw(Throw),
}

impl From<Throw> for FastErr {
    fn from(t: Throw) -> Self {
        FastErr::Throw(t)
    }
}

const KEY_CACHE_SIZE: usize = 64;

#[derive(Clone, Copy)]
struct KeyCacheEntry {
    hash: u32,
    start: u32,
    len: u32,
    key: PropertyKey,
}

impl KeyCacheEntry {
    const EMPTY: Self = KeyCacheEntry {
        hash: 0,
        start: 0,
        len: 0,
        key: PropertyKey::from_raw(0),
    };
}

const POW10: [f64; 16] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];

struct FastParser<'a> {
    input: &'a [u8],
    cursor: usize,
    obj_proto: ObjectId,
    arr_proto: ObjectId,
    key_cache: [KeyCacheEntry; KEY_CACHE_SIZE],
}

pub(super) fn try_parse(cx: &mut Cx<'_>, text_id: crate::value::StringId) -> Result<FastParseOutcome, Throw> {
    let repr = cx.heap.string(text_id).repr();
    let Some(bytes) = repr.as_one_byte() else {
        return Ok(FastParseOutcome::Bail);
    };
    let len = bytes.len();
    if len <= 256 {
        let mut stack_buf = [0u8; 256];
        stack_buf[..len].copy_from_slice(bytes);
        run_parser(cx, &stack_buf[..len])
    } else if len <= 4096 {
        let mut stack_buf = [0u8; 4096];
        stack_buf[..len].copy_from_slice(bytes);
        run_parser(cx, &stack_buf[..len])
    } else {
        let owned = bytes.to_vec();
        run_parser(cx, &owned)
    }
}

fn run_parser(cx: &mut Cx<'_>, input: &[u8]) -> Result<FastParseOutcome, Throw> {
    let obj_proto = cx.realm.intrinsic(Intrinsic::ObjectPrototype);
    let arr_proto = cx.realm.intrinsic(Intrinsic::ArrayPrototype);

    let root_mark = cx.heap.roots().mark();
    let held_mark = cx.heap.held_atoms_mark();
    let prev_mode = cx.heap.set_atom_mode(AtomMode::Hold);

    let mut parser = FastParser {
        input,
        cursor: 0,
        obj_proto,
        arr_proto,
        key_cache: [KeyCacheEntry::EMPTY; KEY_CACHE_SIZE],
    };

    let result = parser.document(cx);

    cx.heap.set_atom_mode(prev_mode);
    cx.heap.release_held_atoms(held_mark);

    match result {
        Ok(value) => {
            cx.heap.roots().truncate(root_mark);
            cx.heap.roots().push(value);
            Ok(FastParseOutcome::Done(value))
        }
        Err(FastErr::Bail) => {
            cx.heap.roots().truncate(root_mark);
            Ok(FastParseOutcome::Bail)
        }
        Err(FastErr::Throw(t)) => {
            cx.heap.roots().truncate(root_mark);
            Err(t)
        }
    }
}

#[inline(always)]
fn hash_bytes(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for &b in bytes {
        h = (h ^ u32::from(b)).wrapping_mul(0x0100_0193);
    }
    if h == 0 { 1 } else { h }
}

#[inline(always)]
fn word_has_str_special(w: u64) -> u64 {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const LT20: u64 = 0x2020_2020_2020_2020;
    const QUOTE: u64 = LO * (b'"' as u64);
    const SLASH: u64 = LO * (0x5cu64);

    let has_ctrl = w.wrapping_sub(LT20) & !w & HI;
    let q = w ^ QUOTE;
    let has_quote = q.wrapping_sub(LO) & !q & HI;
    let s = w ^ SLASH;
    let has_slash = s.wrapping_sub(LO) & !s & HI;
    has_ctrl | has_quote | has_slash
}

impl<'a> FastParser<'a> {
    #[inline(always)]
    fn skip_space(&mut self) {
        let input = self.input;
        let len = input.len();
        let mut i = self.cursor;
        while i < len {
            let b = input[i];
            if b == b' ' || b == 0x0a || b == 0x0d || b == 0x09 {
                i += 1;
            } else {
                break;
            }
        }
        self.cursor = i;
    }

    fn document(&mut self, cx: &mut Cx<'_>) -> Result<Value, FastErr> {
        let val = self.value(cx, 0)?;
        self.skip_space();
        if self.cursor != self.input.len() {
            return Err(FastErr::Bail);
        }
        Ok(val)
    }

    #[inline]
    fn value(&mut self, cx: &mut Cx<'_>, depth: usize) -> Result<Value, FastErr> {
        self.skip_space();
        let Some(&b) = self.input.get(self.cursor) else {
            return Err(FastErr::Bail);
        };
        if depth > MAX_DEPTH {
            return Err(FastErr::Bail);
        }
        match b {
            b'{' => {
                if !cx.heap.vm.enter_native() {
                    return Err(FastErr::Bail);
                }
                let res = self.object(cx, depth);
                cx.heap.vm.leave_native();
                res
            }
            b'[' => {
                if !cx.heap.vm.enter_native() {
                    return Err(FastErr::Bail);
                }
                let res = self.array(cx, depth);
                cx.heap.vm.leave_native();
                res
            }
            b'"' => self.string_value(cx),
            b'-' | b'0'..=b'9' => self.number(),
            b't' => {
                if self.input[self.cursor..].starts_with(b"true") {
                    self.cursor += 4;
                    Ok(Value::TRUE)
                } else {
                    Err(FastErr::Bail)
                }
            }
            b'f' => {
                if self.input[self.cursor..].starts_with(b"false") {
                    self.cursor += 5;
                    Ok(Value::FALSE)
                } else {
                    Err(FastErr::Bail)
                }
            }
            b'n' => {
                if self.input[self.cursor..].starts_with(b"null") {
                    self.cursor += 4;
                    Ok(Value::NULL)
                } else {
                    Err(FastErr::Bail)
                }
            }
            _ => Err(FastErr::Bail),
        }
    }

    fn object(&mut self, cx: &mut Cx<'_>, depth: usize) -> Result<Value, FastErr> {
        self.cursor += 1; // '{'
        self.skip_space();
        if self.input.get(self.cursor) == Some(&b'}') {
            self.cursor += 1;
            let obj = cx
                .heap
                .alloc_object(ObjectKind::Ordinary, Some(self.obj_proto), 0)
                .map_err(|e| FastErr::Throw(error::heap_error(cx, e)))?;
            return Ok(Value::object(obj));
        }

        // Speculative shape-guided one-shot construction: collect (key, val) while
        // following existing shape transitions. Values are pushed to the root stack
        // so GC can run safely during nested value parsing.
        let start_epoch = cx.heap.aot_view.shape_epoch();
        let mut cur_shape: Option<ShapeId> = Some(cx.heap.root_shape(Some(self.obj_proto), ObjectKind::Ordinary));
        let mark = cx.heap.roots().mark();
        let mut keys_inline = [PropertyKey::from_raw(0); 16];
        let mut vals_inline = [Value::UNDEFINED; 16];
        let mut keys_overflow: Vec<PropertyKey> = Vec::new();
        let mut vals_overflow: Vec<Value> = Vec::new();
        let mut count: usize = 0;

        loop {
            self.skip_space();
            if self.input.get(self.cursor) != Some(&b'"') {
                cx.heap.roots().truncate(mark);
                return Err(FastErr::Bail);
            }
            let (key, next_shape) = self.property_key_with_hint(cx, cur_shape, start_epoch)?;
            self.skip_space();
            if self.input.get(self.cursor) != Some(&b':') {
                cx.heap.roots().truncate(mark);
                return Err(FastErr::Bail);
            }
            self.cursor += 1;

            let val = self.value(cx, depth + 1)?;
            if val.is_heap() {
                cx.heap.roots().push(val);
            }

            if count < 16 {
                keys_inline[count] = key;
                vals_inline[count] = val;
            } else {
                keys_overflow.push(key);
                vals_overflow.push(val);
            }
            count += 1;

            cur_shape = if let Some(ns) = next_shape {
                if cx.heap.aot_view.shape_epoch() == start_epoch { Some(ns) } else { None }
            } else if let Some(sid) = cur_shape {
                if matches!(key.kind(), KeyKind::Index(_)) || cx.heap.aot_view.shape_epoch() != start_epoch {
                    None
                } else {
                    cx.heap.shape(sid).transitions.find(key, PropertyFlags::DEFAULT)
                }
            } else {
                None
            };

            self.skip_space();
            match self.input.get(self.cursor) {
                Some(&b',') => {
                    self.cursor += 1;
                }
                Some(&b'}') => {
                    self.cursor += 1;
                    break;
                }
                _ => {
                    cx.heap.roots().truncate(mark);
                    return Err(FastErr::Bail);
                }
            }
        }

        if count <= 16 {
            if let Some(final_shape) = cur_shape {
                if let Some(obj) = cx
                    .heap
                    .alloc_object_with_cached_shape(final_shape, start_epoch, &vals_inline[..count])
                    .map_err(|e| FastErr::Throw(error::heap_error(cx, e)))?
                {
                    cx.heap.roots().truncate(mark);
                    return Ok(Value::object(obj));
                }
            }
            let obj = cx
                .heap
                .alloc_object(ObjectKind::Ordinary, Some(self.obj_proto), count as u32)
                .map_err(|e| FastErr::Throw(error::heap_error(cx, e)))?;
            cx.heap.roots().push(Value::object(obj));
            for i in 0..count {
                let k = keys_inline[i];
                let v = vals_inline[i];
                if matches!(k.kind(), KeyKind::Index(_)) {
                    internal::create_data_property(cx, obj, k, v)?;
                } else {
                    match cx.heap.add_property(obj, k, PropertyFlags::DEFAULT, v) {
                        Ok(()) => {}
                        Err(HeapError::DuplicateKey) => {
                            internal::create_data_property(cx, obj, k, v)?;
                        }
                        Err(e) => return Err(FastErr::Throw(error::heap_error(cx, e))),
                    }
                }
            }
            cx.heap.roots().truncate(mark);
            return Ok(Value::object(obj));
        }

        // Larger objects (> 16 properties)
        let mut vals = Vec::with_capacity(count);
        vals.extend_from_slice(&vals_inline);
        vals.extend_from_slice(&vals_overflow);
        if let Some(final_shape) = cur_shape {
            if let Some(obj) = cx
                .heap
                .alloc_object_with_cached_shape(final_shape, start_epoch, &vals)
                .map_err(|e| FastErr::Throw(error::heap_error(cx, e)))?
            {
                cx.heap.roots().truncate(mark);
                return Ok(Value::object(obj));
            }
        }
        let obj = cx
            .heap
            .alloc_object(ObjectKind::Ordinary, Some(self.obj_proto), count as u32)
            .map_err(|e| FastErr::Throw(error::heap_error(cx, e)))?;
        cx.heap.roots().push(Value::object(obj));
        for i in 0..count {
            let k = if i < 16 { keys_inline[i] } else { keys_overflow[i - 16] };
            let v = vals[i];
            if matches!(k.kind(), KeyKind::Index(_)) {
                internal::create_data_property(cx, obj, k, v)?;
            } else {
                match cx.heap.add_property(obj, k, PropertyFlags::DEFAULT, v) {
                    Ok(()) => {}
                    Err(HeapError::DuplicateKey) => {
                        internal::create_data_property(cx, obj, k, v)?;
                    }
                    Err(e) => return Err(FastErr::Throw(error::heap_error(cx, e))),
                }
            }
        }
        cx.heap.roots().truncate(mark);
        Ok(Value::object(obj))
    }

    fn array(&mut self, cx: &mut Cx<'_>, depth: usize) -> Result<Value, FastErr> {
        self.cursor += 1; // '['
        self.skip_space();
        if self.input.get(self.cursor) == Some(&b']') {
            self.cursor += 1;
            let array = cx
                .heap
                .alloc_array_from_slice(Some(self.arr_proto), &[])
                .map_err(|e| FastErr::Throw(error::heap_error(cx, e)))?;
            return Ok(Value::object(array));
        }

        let mark = cx.heap.roots().mark();
        let mut vals_inline = [Value::UNDEFINED; 16];
        let mut vals_overflow: Vec<Value> = Vec::new();
        let mut count: usize = 0;
        loop {
            let val = self.value(cx, depth + 1)?;
            if val.is_heap() {
                cx.heap.roots().push(val);
            }
            if count < 16 {
                vals_inline[count] = val;
            } else {
                vals_overflow.push(val);
            }
            count += 1;

            self.skip_space();
            match self.input.get(self.cursor) {
                Some(&b',') => {
                    self.cursor += 1;
                }
                Some(&b']') => {
                    self.cursor += 1;
                    break;
                }
                _ => {
                    cx.heap.roots().truncate(mark);
                    return Err(FastErr::Bail);
                }
            }
        }

        let array = if count <= 16 {
            cx.heap
                .alloc_array_from_slice(Some(self.arr_proto), &vals_inline[..count])
                .map_err(|e| FastErr::Throw(error::heap_error(cx, e)))?
        } else {
            let mut vals = Vec::with_capacity(count);
            vals.extend_from_slice(&vals_inline);
            vals.extend_from_slice(&vals_overflow);
            cx.heap
                .alloc_array_from_slice(Some(self.arr_proto), &vals)
                .map_err(|e| FastErr::Throw(error::heap_error(cx, e)))?
        };
        cx.heap.roots().truncate(mark);
        Ok(Value::object(array))
    }

    #[inline]
    fn scan_plain_string(&mut self) -> Result<Option<(usize, usize)>, FastErr> {
        let input = self.input;
        let len = input.len();
        let start = self.cursor + 1;
        let mut i = start;

        while i + 8 <= len {
            let w = u64::from_ne_bytes([
                input[i], input[i + 1], input[i + 2], input[i + 3],
                input[i + 4], input[i + 5], input[i + 6], input[i + 7],
            ]);
            if word_has_str_special(w) == 0 {
                i += 8;
                continue;
            }
            break;
        }

        while i < len {
            let b = input[i];
            if b == b'"' {
                self.cursor = i + 1;
                return Ok(Some((start, i)));
            }
            if b == 0x5c {
                return Ok(None);
            }
            if b < 0x20 {
                return Err(FastErr::Bail);
            }
            i += 1;
        }
        Err(FastErr::Bail)
    }

    #[inline]
    fn property_key_with_hint(
        &mut self,
        cx: &mut Cx<'_>,
        cur_shape: Option<ShapeId>,
        start_epoch: u32,
    ) -> Result<(PropertyKey, Option<ShapeId>), FastErr> {
        if let Some((start, end)) = self.scan_plain_string()? {
            let slice = &self.input[start..end];
            // Monomorphic shape transition prediction: compare key bytes directly
            // without hashing or atom-table lookup.
            if let Some(sid) = cur_shape
                && cx.heap.aot_view.shape_epoch() == start_epoch
                && let Some((expected_key, next_shape)) =
                    cx.heap.shape(sid).transitions.single_transition(PropertyFlags::DEFAULT)
                && let KeyKind::String(expected_str) = expected_key.kind()
                && cx.heap.string(expected_str).repr().as_one_byte() == Some(slice)
            {
                return Ok((expected_key, Some(next_shape)));
            }
            let hash = hash_bytes(slice);
            let slot = (hash as usize) & (KEY_CACHE_SIZE - 1);
            let entry = self.key_cache[slot];
            if entry.hash == hash
                && entry.len as usize == slice.len()
                && &self.input[entry.start as usize..(entry.start + entry.len) as usize] == slice
            {
                return Ok((entry.key, None));
            }
            let key = cx
                .heap
                .property_key_latin1(slice)
                .map_err(|e| FastErr::Throw(error::heap_error(cx, e)))?;
            if start <= u32::MAX as usize && slice.len() <= u32::MAX as usize {
                self.key_cache[slot] = KeyCacheEntry {
                    hash,
                    start: start as u32,
                    len: slice.len() as u32,
                    key,
                };
            }
            return Ok((key, None));
        }
        let key = match self.unescape_string()? {
            Unescaped::Latin1(bytes) => cx
                .heap
                .property_key_latin1(&bytes)
                .map_err(|e| FastErr::Throw(error::heap_error(cx, e)))?,
            Unescaped::Utf16(units) => cx
                .heap
                .property_key_units(&units)
                .map_err(|e| FastErr::Throw(error::heap_error(cx, e)))?,
        };
        Ok((key, None))
    }

    #[allow(dead_code)]
    #[inline]
    fn property_key(&mut self, cx: &mut Cx<'_>) -> Result<PropertyKey, FastErr> {
        if let Some((start, end)) = self.scan_plain_string()? {
            let slice = &self.input[start..end];
            let hash = hash_bytes(slice);
            let slot = (hash as usize) & (KEY_CACHE_SIZE - 1);
            let entry = self.key_cache[slot];
            if entry.hash == hash
                && entry.len as usize == slice.len()
                && &self.input[entry.start as usize..(entry.start + entry.len) as usize] == slice
            {
                return Ok(entry.key);
            }
            let key = cx
                .heap
                .property_key_latin1(slice)
                .map_err(|e| FastErr::Throw(error::heap_error(cx, e)))?;
            if start <= u32::MAX as usize && slice.len() <= u32::MAX as usize {
                self.key_cache[slot] = KeyCacheEntry {
                    hash,
                    start: start as u32,
                    len: slice.len() as u32,
                    key,
                };
            }
            return Ok(key);
        }
        match self.unescape_string()? {
            Unescaped::Latin1(bytes) => cx
                .heap
                .property_key_latin1(&bytes)
                .map_err(|e| FastErr::Throw(error::heap_error(cx, e))),
            Unescaped::Utf16(units) => cx
                .heap
                .property_key_units(&units)
                .map_err(|e| FastErr::Throw(error::heap_error(cx, e))),
        }
    }

    #[inline]
    fn string_value(&mut self, cx: &mut Cx<'_>) -> Result<Value, FastErr> {
        if let Some((start, end)) = self.scan_plain_string()? {
            let id = cx
                .heap
                .alloc_latin1(&self.input[start..end])
                .map_err(|e| FastErr::Throw(error::heap_error(cx, e)))?;
            return Ok(Value::string(id));
        }
        match self.unescape_string()? {
            Unescaped::Latin1(bytes) => cx
                .heap
                .alloc_latin1(&bytes)
                .map(Value::string)
                .map_err(|e| FastErr::Throw(error::heap_error(cx, e))),
            Unescaped::Utf16(units) => Ok(ops::alloc_units(cx, &units)?),
        }
    }

    #[cold]
    fn unescape_string(&mut self) -> Result<Unescaped, FastErr> {
        self.cursor += 1; // opening '"'
        let input = self.input;
        let len = input.len();
        let mut bytes = Vec::with_capacity(32);
        let mut units: Option<Vec<u16>> = None;

        while self.cursor < len {
            let b = input[self.cursor];
            self.cursor += 1;
            match b {
                b'"' => {
                    return Ok(match units {
                        Some(u) => Unescaped::Utf16(u),
                        None => Unescaped::Latin1(bytes),
                    });
                }
                0x00..=0x1f => return Err(FastErr::Bail),
                0x5c => {
                    if self.cursor >= len {
                        return Err(FastErr::Bail);
                    }
                    let esc = input[self.cursor];
                    self.cursor += 1;
                    let code: u16 = match esc {
                        b'"' => b'"' as u16,
                        0x5c => 0x5cu16,
                        b'/' => b'/' as u16,
                        b'b' => 0x08,
                        b'f' => 0x0c,
                        b'n' => 0x0a,
                        b'r' => 0x0d,
                        b't' => 0x09,
                        b'u' => {
                            if self.cursor + 4 > len {
                                return Err(FastErr::Bail);
                            }
                            let mut val = 0u16;
                            for _ in 0..4 {
                                let d = hex_digit(input[self.cursor]).ok_or(FastErr::Bail)?;
                                self.cursor += 1;
                                val = (val << 4) | u16::from(d);
                            }
                            val
                        }
                        _ => return Err(FastErr::Bail),
                    };
                    if let Some(u) = &mut units {
                        u.push(code);
                    } else if code <= 0xff {
                        bytes.push(code as u8);
                    } else {
                        let mut u = Vec::with_capacity(bytes.len() + 16);
                        u.extend(bytes.iter().map(|&c| u16::from(c)));
                        u.push(code);
                        units = Some(u);
                    }
                }
                _ => {
                    if let Some(u) = &mut units {
                        u.push(u16::from(b));
                    } else {
                        bytes.push(b);
                    }
                }
            }
        }
        Err(FastErr::Bail)
    }

    #[inline]
    fn number(&mut self) -> Result<Value, FastErr> {
        let input = self.input;
        let len = input.len();
        let start = self.cursor;
        let mut i = start;

        let negative = if input[i] == b'-' {
            i += 1;
            true
        } else {
            false
        };

        if i >= len {
            return Err(FastErr::Bail);
        }

        let mut mantissa: u64 = 0;
        let mut sig_digits: usize = 0;

        match input[i] {
            b'0' => {
                i += 1;
                if i < len && input[i].is_ascii_digit() {
                    return Err(FastErr::Bail);
                }
            }
            b'1'..=b'9' => {
                while i < len {
                    let b = input[i];
                    if b.is_ascii_digit() {
                        if sig_digits < 18 {
                            mantissa = mantissa * 10 + u64::from(b - b'0');
                        }
                        sig_digits += 1;
                        i += 1;
                    } else {
                        break;
                    }
                }
            }
            _ => return Err(FastErr::Bail),
        }

        let next = input.get(i).copied().unwrap_or(0);
        if next != b'.' && next != b'e' && next != b'E' {
            self.cursor = i;
            if sig_digits <= 18 {
                if !negative {
                    if mantissa <= i32::MAX as u64 {
                        return Ok(Value::int32(mantissa as i32));
                    }
                    if mantissa <= 9_007_199_254_740_992 {
                        return Ok(Value::number(mantissa as f64));
                    }
                } else {
                    if mantissa == 0 {
                        return Ok(Value::number(-0.0));
                    }
                    if mantissa <= 2_147_483_648 {
                        return Ok(Value::int32((mantissa as i64).wrapping_neg() as i32));
                    }
                    if mantissa <= 9_007_199_254_740_992 {
                        return Ok(Value::number(-(mantissa as f64)));
                    }
                }
            }
            let text = core::str::from_utf8(&input[start..i]).map_err(|_| FastErr::Bail)?;
            let parsed = text.parse::<f64>().map_err(|_| FastErr::Bail)?;
            return Ok(number::number(parsed));
        }

        // Fractional part
        let mut frac_digits: usize = 0;
        if i < len && input[i] == b'.' {
            i += 1;
            let frac_start = i;
            while i < len {
                let b = input[i];
                if b.is_ascii_digit() {
                    if sig_digits + frac_digits < 16 {
                        mantissa = mantissa * 10 + u64::from(b - b'0');
                    }
                    frac_digits += 1;
                    i += 1;
                } else {
                    break;
                }
            }
            if i == frac_start {
                return Err(FastErr::Bail);
            }
        }

        // Fast exact IEEE-754 decimal float (no exponent, total digits <= 15).
        let has_exp = i < len && (input[i] == b'e' || input[i] == b'E');
        if !has_exp && sig_digits + frac_digits <= 15 && frac_digits < POW10.len() {
            self.cursor = i;
            let val = (mantissa as f64) / POW10[frac_digits];
            return Ok(number::number(if negative { -val } else { val }));
        }

        if has_exp {
            i += 1;
            if i < len && (input[i] == b'+' || input[i] == b'-') {
                i += 1;
            }
            let exp_start = i;
            while i < len && input[i].is_ascii_digit() {
                i += 1;
            }
            if i == exp_start {
                return Err(FastErr::Bail);
            }
        }

        self.cursor = i;
        let text = core::str::from_utf8(&input[start..i]).map_err(|_| FastErr::Bail)?;
        let parsed = text.parse::<f64>().map_err(|_| FastErr::Bail)?;
        Ok(number::number(parsed))
    }
}

enum Unescaped {
    Latin1(Vec<u8>),
    Utf16(Vec<u16>),
}

#[inline]
fn hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
