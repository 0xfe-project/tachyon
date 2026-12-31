//! Fast path for \`JSON.stringify(value)\` without replacer or indentation.
//!
//! Takes the reusable Latin-1 output buffer and GC-cleared shape cache out of
//! \`Heap\` for the duration of the call so traversal borrows \`Heap\` immutably:
//! dense arrays iterate \`&[Value]\` directly and ordinary objects index their
//! slot slice once per object with packed pre-quoted key bytes.

use alloc::vec::Vec;
use core::fmt;

use crate::heap::Heap;
use crate::heap::atom::KeyKind;
use crate::heap::object::{ObjectKind, flags};
use crate::runtime::{Intrinsic, Names};
use crate::shape::PropertyFlags;
use crate::value::{Kind, ObjectId, ShapeId, StringId, Value};
use crate::vm::{Cx, Throw, error, number, ops};

pub(super) enum FastOutcome {
    Done(Value),
    Bail,
}

struct StackFmtBuf {
    buf: [u8; 48],
    len: usize,
}

impl fmt::Write for StackFmtBuf {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        let end = self.len + bytes.len();
        if end > self.buf.len() {
            return Err(fmt::Error);
        }
        self.buf[self.len..end].copy_from_slice(bytes);
        self.len = end;
        Ok(())
    }
}

const DEC_DIGITS_LUT: &[u8; 200] = b"0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

#[inline(always)]
fn format_i64_buf(n: i64, buf: &mut [u8]) -> &[u8] {
    let neg = n < 0;
    let mut v = n.unsigned_abs();
    let mut pos = buf.len();
    while v >= 100 {
        let rem = ((v % 100) as usize) * 2;
        v /= 100;
        pos -= 2;
        buf[pos] = DEC_DIGITS_LUT[rem];
        buf[pos + 1] = DEC_DIGITS_LUT[rem + 1];
    }
    if v < 10 {
        pos -= 1;
        buf[pos] = b'0' + (v as u8);
    } else {
        let rem = (v as usize) * 2;
        pos -= 2;
        buf[pos] = DEC_DIGITS_LUT[rem];
        buf[pos + 1] = DEC_DIGITS_LUT[rem + 1];
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    &buf[pos..]
}

#[inline(always)]
fn push_i32(out: &mut Vec<u8>, n: i32) {
    let mut buf = [0u8; 16];
    let slice = format_i64_buf(i64::from(n), &mut buf);
    out.extend_from_slice(slice);
}

#[inline]
fn push_f64(out: &mut Vec<u8>, n: f64) {
    if !n.is_finite() {
        out.extend_from_slice(b"null");
        return;
    }
    if n == 0.0 {
        out.push(b'0');
        return;
    }
    let abs = n.abs();
    if crate::float::fract(n) == 0.0 && abs < 9_007_199_254_740_992.0 {
        let mut buf = [0u8; 24];
        let slice = format_i64_buf(n as i64, &mut buf);
        out.extend_from_slice(slice);
        return;
    }
    if abs < 1e12 {
        let s10 = abs * 10.0;
        if crate::float::fract(s10) == 0.0 && (s10 / 10.0) == abs {
            let v = s10 as u64;
            if n < 0.0 {
                out.push(b'-');
            }
            let mut buf = [0u8; 24];
            out.extend_from_slice(format_i64_buf((v / 10) as i64, &mut buf));
            out.push(b'.');
            out.push(b'0' + (v % 10) as u8);
            return;
        }
        let s100 = abs * 100.0;
        if crate::float::fract(s100) == 0.0 && (s100 / 100.0) == abs {
            let v = s100 as u64;
            let frac = (v % 100) as usize;
            let r10 = crate::float::trunc(s10 + 0.5);
            if !frac.is_multiple_of(10) && (r10 / 10.0) != abs {
                if n < 0.0 {
                    out.push(b'-');
                }
                let mut buf = [0u8; 24];
                out.extend_from_slice(format_i64_buf((v / 100) as i64, &mut buf));
                out.push(b'.');
                out.push(DEC_DIGITS_LUT[frac * 2]);
                out.push(DEC_DIGITS_LUT[frac * 2 + 1]);
                return;
            }
        }
    }
    if (1e-6..1e21).contains(&abs) {
        let mut fbuf = StackFmtBuf {
            buf: [0u8; 48],
            len: 0,
        };
        if fmt::write(&mut fbuf, format_args!("{n}")).is_ok() {
            let bytes = &fbuf.buf[..fbuf.len];
            if !bytes.contains(&b'e') && !bytes.contains(&b'E') {
                out.extend_from_slice(bytes);
                return;
            }
        }
    }
    let text = number::to_string(n);
    out.extend_from_slice(text.as_bytes());
}

#[inline(always)]
fn word_needs_escape(w: u64) -> u64 {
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

#[inline]
fn quote_latin1_into(out: &mut Vec<u8>, bytes: &[u8]) {
    out.reserve(bytes.len() + 2);
    out.push(b'"');
    let len = bytes.len();
    let mut i = 0usize;
    let mut chunk_start = 0usize;

    while i + 8 <= len {
        let w = u64::from_ne_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        if word_needs_escape(w) == 0 {
            i += 8;
            continue;
        }
        let end = i + 8;
        while i < end {
            let b = bytes[i];
            if b < 0x20 || b == b'"' || b == 0x5c {
                if chunk_start < i {
                    out.extend_from_slice(&bytes[chunk_start..i]);
                }
                push_escaped_byte(out, b);
                i += 1;
                chunk_start = i;
            } else {
                i += 1;
            }
        }
    }

    while i < len {
        let b = bytes[i];
        if b < 0x20 || b == b'"' || b == 0x5c {
            if chunk_start < i {
                out.extend_from_slice(&bytes[chunk_start..i]);
            }
            push_escaped_byte(out, b);
            i += 1;
            chunk_start = i;
        } else {
            i += 1;
        }
    }

    if chunk_start < len {
        out.extend_from_slice(&bytes[chunk_start..len]);
    }
    out.push(b'"');
}

#[cold]
fn push_escaped_byte(out: &mut Vec<u8>, b: u8) {
    match b {
        0x08 => out.extend_from_slice(&[0x5c, b'b']),
        0x09 => out.extend_from_slice(&[0x5c, b't']),
        0x0a => out.extend_from_slice(&[0x5c, b'n']),
        0x0c => out.extend_from_slice(&[0x5c, b'f']),
        0x0d => out.extend_from_slice(&[0x5c, b'r']),
        b'"' => out.extend_from_slice(&[0x5c, b'"']),
        0x5c => out.extend_from_slice(&[0x5c, 0x5c]),
        _ => {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            out.extend_from_slice(&[
                0x5c,
                b'u',
                b'0',
                b'0',
                HEX[(b >> 4) as usize],
                HEX[(b & 0x0f) as usize],
            ]);
        }
    }
}

struct CycleStack {
    inline: [ObjectId; 16],
    len: usize,
    overflow: Vec<ObjectId>,
}

impl CycleStack {
    #[inline(always)]
    fn new() -> Self {
        CycleStack {
            inline: [ObjectId::from_index(0); 16],
            len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline(always)]
    fn contains(&self, obj: ObjectId) -> bool {
        if self.inline[..self.len].contains(&obj) {
            return true;
        }
        !self.overflow.is_empty() && self.overflow.contains(&obj)
    }

    #[inline(always)]
    fn push(&mut self, obj: ObjectId) {
        if self.len < 16 {
            self.inline[self.len] = obj;
            self.len += 1;
        } else {
            self.overflow.push(obj);
        }
    }

    #[inline(always)]
    fn pop(&mut self) {
        if !self.overflow.is_empty() {
            self.overflow.pop();
        } else {
            self.len -= 1;
        }
    }
}

type ShapeCacheEntry = (ShapeId, Option<ObjectId>, Vec<(Vec<u8>, u32)>);

struct FastStringifier {
    out: Vec<u8>,
    stack: CycleStack,
    shape_cache: Vec<ShapeCacheEntry>,
    obj_proto: ObjectId,
    arr_proto: ObjectId,
    to_json_key: crate::PropertyKey,
}

const FAST_MAX_DEPTH: usize = 64;
const MAX_CACHED_SHAPES: usize = 64;

enum SerializeResult {
    Written,
    Omitted,
    Bail,
    Circular,
}

pub(super) fn try_stringify(cx: &mut Cx<'_>, value: Value) -> Result<FastOutcome, Throw> {
    match value.kind() {
        Kind::Undefined | Kind::Symbol => return Ok(FastOutcome::Done(Value::UNDEFINED)),
        Kind::Null => {
            let s = cx
                .heap
                .alloc_latin1(b"null")
                .map_err(|e| error::heap_error(cx, e))?;
            return Ok(FastOutcome::Done(Value::string(s)));
        }
        Kind::Bool => {
            let bytes: &[u8] = if value == Value::TRUE {
                b"true"
            } else {
                b"false"
            };
            let s = cx
                .heap
                .alloc_latin1(bytes)
                .map_err(|e| error::heap_error(cx, e))?;
            return Ok(FastOutcome::Done(Value::string(s)));
        }
        Kind::Int32 => {
            let mut tmp = [0u8; 16];
            let slice = format_i64_buf(i64::from(value.as_int32().unwrap()), &mut tmp);
            let s = cx
                .heap
                .alloc_latin1(slice)
                .map_err(|e| error::heap_error(cx, e))?;
            return Ok(FastOutcome::Done(Value::string(s)));
        }
        Kind::Number => {
            let mut out = core::mem::take(&mut cx.heap.json_stringify_buf);
            out.clear();
            push_f64(&mut out, value.as_f64().unwrap());
            let res = cx
                .heap
                .alloc_latin1(&out)
                .map(Value::string)
                .map_err(|e| error::heap_error(cx, e));
            if out.capacity() <= 65_536 {
                out.clear();
                cx.heap.json_stringify_buf = out;
            }
            return Ok(FastOutcome::Done(res?));
        }
        Kind::String => {
            let sid = value.as_string().unwrap();
            if cx.heap.string(sid).repr().as_one_byte().is_none() {
                return Ok(FastOutcome::Bail);
            }
            let mut out = core::mem::take(&mut cx.heap.json_stringify_buf);
            out.clear();
            let bytes = cx.heap.string(sid).repr().as_one_byte().unwrap();
            quote_latin1_into(&mut out, bytes);
            let res = cx
                .heap
                .alloc_latin1(&out)
                .map(Value::string)
                .map_err(|e| error::heap_error(cx, e));
            if out.capacity() <= 65_536 {
                out.clear();
                cx.heap.json_stringify_buf = out;
            }
            return Ok(FastOutcome::Done(res?));
        }
        Kind::BigInt | Kind::Empty => return Ok(FastOutcome::Bail),
        Kind::Object => {
            if ops::is_callable(cx.heap, value) {
                return Ok(FastOutcome::Done(Value::UNDEFINED));
            }
        }
    }

    let obj_proto = cx.realm.intrinsic(Intrinsic::ObjectPrototype);
    let arr_proto = cx.realm.intrinsic(Intrinsic::ArrayPrototype);
    let to_json_key = Names::key(cx.realm.names.to_json);
    if cx.heap.prototype_of(obj_proto).is_some()
        || cx.heap.lookup_own(obj_proto, to_json_key).is_some()
        || cx.heap.prototype_of(arr_proto) != Some(obj_proto)
        || cx.heap.lookup_own(arr_proto, to_json_key).is_some()
    {
        return Ok(FastOutcome::Bail);
    }

    let mut out = core::mem::take(&mut cx.heap.json_stringify_buf);
    out.clear();
    if out.capacity() < 256 {
        out.reserve(256);
    }
    let shape_cache = core::mem::take(&mut cx.heap.json_shape_cache);
    let mut s = FastStringifier {
        out,
        stack: CycleStack::new(),
        shape_cache,
        obj_proto,
        arr_proto,
        to_json_key,
    };

    let outcome = s.serialize_value(cx.heap, value, 0);
    cx.heap.json_shape_cache = s.shape_cache;
    let res = match outcome {
        SerializeResult::Written => {
            let v = cx
                .heap
                .alloc_latin1(&s.out)
                .map(Value::string)
                .map_err(|e| error::heap_error(cx, e))?;
            Ok(FastOutcome::Done(v))
        }
        SerializeResult::Omitted => Ok(FastOutcome::Done(Value::UNDEFINED)),
        SerializeResult::Bail => Ok(FastOutcome::Bail),
        SerializeResult::Circular => Err(error::type_error(cx, "circular reference")),
    };
    if s.out.capacity() <= 65_536 {
        s.out.clear();
        cx.heap.json_stringify_buf = s.out;
    }
    res
}

#[inline(always)]
fn write_string(out: &mut Vec<u8>, heap: &Heap, sid: StringId) -> bool {
    if let Some(bytes) = heap.string(sid).repr().as_one_byte() {
        quote_latin1_into(out, bytes);
        true
    } else {
        false
    }
}

impl FastStringifier {
    #[inline(always)]
    fn serialize_value(&mut self, heap: &Heap, value: Value, depth: usize) -> SerializeResult {
        match value.kind() {
            Kind::Null => {
                self.out.extend_from_slice(b"null");
                SerializeResult::Written
            }
            Kind::Bool => {
                self.out.extend_from_slice(if value == Value::TRUE {
                    b"true"
                } else {
                    b"false"
                });
                SerializeResult::Written
            }
            Kind::Int32 => {
                push_i32(&mut self.out, value.as_int32().unwrap());
                SerializeResult::Written
            }
            Kind::Number => {
                push_f64(&mut self.out, value.as_f64().unwrap());
                SerializeResult::Written
            }
            Kind::String => {
                if write_string(&mut self.out, heap, value.as_string().unwrap()) {
                    SerializeResult::Written
                } else {
                    SerializeResult::Bail
                }
            }
            Kind::Undefined | Kind::Symbol => SerializeResult::Omitted,
            Kind::BigInt | Kind::Empty => SerializeResult::Bail,
            Kind::Object => {
                let obj = value.as_object().unwrap();
                let header = *heap.header(obj);
                if header.has(flags::CALLABLE) {
                    return SerializeResult::Omitted;
                }
                if depth >= FAST_MAX_DEPTH {
                    return SerializeResult::Bail;
                }
                match header.kind {
                    ObjectKind::Ordinary => {
                        self.serialize_object(heap, obj, header.shape, header, depth)
                    }
                    ObjectKind::Array => self.serialize_array(heap, obj, header.shape, depth),
                    _ => SerializeResult::Bail,
                }
            }
        }
    }

    fn serialize_array(
        &mut self,
        heap: &Heap,
        obj: ObjectId,
        shape_id: ShapeId,
        depth: usize,
    ) -> SerializeResult {
        let shape = heap.shape(shape_id);
        if shape.prototype != Some(self.arr_proto) {
            return SerializeResult::Bail;
        }
        if shape.count > 0 && heap.lookup_own(obj, self.to_json_key).is_some() {
            return SerializeResult::Bail;
        }
        let Some(elems) = heap.dense_array_elements(obj) else {
            return SerializeResult::Bail;
        };
        if self.stack.contains(obj) {
            return SerializeResult::Circular;
        }
        self.stack.push(obj);
        self.out.push(b'[');
        for (i, &elem) in elems.iter().enumerate() {
            if elem.is_empty() {
                self.stack.pop();
                return SerializeResult::Bail;
            }
            if i > 0 {
                self.out.push(b',');
            }
            match self.serialize_value(heap, elem, depth + 1) {
                SerializeResult::Written => {}
                SerializeResult::Omitted => self.out.extend_from_slice(b"null"),
                other => {
                    self.stack.pop();
                    return other;
                }
            }
        }
        self.out.push(b']');
        self.stack.pop();
        SerializeResult::Written
    }

    #[inline]
    fn get_or_build_shape(&mut self, heap: &Heap, shape_id: ShapeId) -> Option<usize> {
        for (pos, (sid, proto, _)) in self.shape_cache.iter().enumerate() {
            if *sid == shape_id && (*proto == Some(self.obj_proto) || proto.is_none()) {
                return Some(pos);
            }
        }
        self.build_shape_slow(heap, shape_id)
    }

    #[cold]
    fn build_shape_slow(&mut self, heap: &Heap, shape_id: ShapeId) -> Option<usize> {
        let shape = heap.shape(shape_id);
        if shape.is_dictionary() {
            return None;
        }
        let proto = shape.prototype;
        if proto != Some(self.obj_proto) && proto.is_some() {
            return None;
        }
        let raw_entries = heap.shape_entries(shape_id);
        let mut entries = Vec::with_capacity(raw_entries.len());
        for (key, pflags, slot) in raw_entries {
            if key == self.to_json_key || pflags.has(PropertyFlags::ACCESSOR) {
                return None;
            }
            match key.kind() {
                KeyKind::Index(_) => return None,
                KeyKind::Symbol(_) => continue,
                KeyKind::String(sid) => {
                    let rec = heap.string(sid);
                    if rec.array_index != crate::heap::object::NONE {
                        return None;
                    }
                    if !pflags.has(PropertyFlags::ENUMERABLE) {
                        continue;
                    }
                    let bytes = rec.repr().as_one_byte()?;
                    let mut quoted = Vec::with_capacity(bytes.len() + 3);
                    quote_latin1_into(&mut quoted, bytes);
                    quoted.push(b':');
                    entries.push((quoted, slot));
                }
            }
        }
        if self.shape_cache.len() >= MAX_CACHED_SHAPES {
            self.shape_cache.clear();
        }
        let idx = self.shape_cache.len();
        self.shape_cache.push((shape_id, proto, entries));
        Some(idx)
    }

    fn serialize_object(
        &mut self,
        heap: &Heap,
        obj: ObjectId,
        shape_id: ShapeId,
        header: crate::heap::object::ObjectHeader,
        depth: usize,
    ) -> SerializeResult {
        if header.has(flags::DICTIONARY | flags::SPARSE) || header.elements().len > 0 {
            return SerializeResult::Bail;
        }
        let Some(cache_idx) = self.get_or_build_shape(heap, shape_id) else {
            return SerializeResult::Bail;
        };
        if self.stack.contains(obj) {
            return SerializeResult::Circular;
        }
        self.stack.push(obj);
        self.out.push(b'{');
        let slots = heap.object_slots_slice(obj);
        let entry_count = self.shape_cache[cache_idx].2.len();
        let mut any = false;
        for i in 0..entry_count {
            let slot = self.shape_cache[cache_idx].2[i].1;
            let val = slots[slot as usize];
            match val.kind() {
                Kind::Undefined | Kind::Symbol => continue,
                Kind::Object if heap.header(val.as_object().unwrap()).has(flags::CALLABLE) => {
                    continue;
                }
                _ => {}
            }
            let rollback = self.out.len();
            if any {
                self.out.push(b',');
            }
            self.out
                .extend_from_slice(&self.shape_cache[cache_idx].2[i].0);
            match self.serialize_value(heap, val, depth + 1) {
                SerializeResult::Written => {
                    any = true;
                }
                SerializeResult::Omitted => {
                    self.out.truncate(rollback);
                }
                other => {
                    self.stack.pop();
                    return other;
                }
            }
        }
        self.out.push(b'}');
        self.stack.pop();
        SerializeResult::Written
    }
}
