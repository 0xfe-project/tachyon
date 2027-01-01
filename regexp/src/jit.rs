#![allow(unsafe_code)]
//! Optional NJVM native JIT fast path for simple backtrack-free ASCII regular expressions.
//!
//! Compiles eligible linear ASCII regex programs (no captures beyond group 0,
//! no backreferences/lookarounds/sticky/unicode) into a native host function
//! via `njvm::compile_artifact` + `jit_core::LoadedArtifact` and caches the
//! compiled entry per `CompiledRegExp` pointer.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use std::sync::{Arc, OnceLock};

use codegen_core::{OptimizationLevel, TargetSpec};
use jit_core::{FnResolver, LoadedArtifact};
use njvm_ir::{BinaryOp, Expr, Function, MemType, Module, Op, Type};

use crate::compiler::CompiledRegExp;
use crate::executor::RegExpMatch;
use crate::opcode::Instruction;
use crate::RegExpFlags;

/// Native signature: `fn(ptr: *const u8, len: u64, start: u64, out_end: *mut u64) -> i64`.
/// Returns match start index (>= 0) and writes match end to `*out_end`, or returns -1 on no match.
type JitRegexFn = unsafe extern "C" fn(*const u8, u64, u64, *mut u64) -> i64;

pub struct JitProgram {
    _artifact: LoadedArtifact,
    entry: JitRegexFn,
}

// Safety: LoadedArtifact owns immutable executable code pages and JitRegexFn is a pure function pointer.
unsafe impl Send for JitProgram {}
unsafe impl Sync for JitProgram {}

#[derive(Clone, Debug)]
enum Step {
    Byte(u8),
    ByteCaseInsensitive(u8),
    Dot,
}

fn host_target() -> Option<TargetSpec> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        Some(TargetSpec::linux_x86_64_native())
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        Some(TargetSpec::linux_arm64_native())
    }
    #[cfg(not(any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "aarch64")
    )))]
    {
        None
    }
}

fn extract_linear_ascii(program: &CompiledRegExp) -> Option<Vec<Step>> {
    let flags = program.flags();
    if flags.contains(RegExpFlags::STICKY)
        || flags.is_unicode()
        || flags.contains(RegExpFlags::DOT_ALL)
        || program.capture_count() != 1
    {
        return None;
    }
    let insns = program.instructions();
    if insns.len() < 3 {
        return None;
    }
    if !matches!(insns.first(), Some(Instruction::SaveStart { capture: 0 })) {
        return None;
    }
    if !matches!(insns.last(), Some(Instruction::Match)) {
        return None;
    }
    if !matches!(
        insns.get(insns.len() - 2),
        Some(Instruction::SaveEnd { capture: 0 })
    ) {
        return None;
    }
    let body = &insns[1..insns.len() - 2];
    if body.is_empty() || body.len() > 64 {
        return None;
    }
    let mut steps = Vec::with_capacity(body.len());
    for insn in body {
        match insn {
            Instruction::Char { value, ignore_case } if *value < 128 => {
                let b = *value as u8;
                if *ignore_case && b.is_ascii_alphabetic() {
                    steps.push(Step::ByteCaseInsensitive(b.to_ascii_lowercase()));
                } else {
                    steps.push(Step::Byte(b));
                }
            }
            Instruction::Dot => steps.push(Step::Dot),
            _ => return None,
        }
    }
    Some(steps)
}

#[inline]
fn c_u64(v: u64) -> Expr {
    Expr::Const {
        ty: Type::U64,
        val: njvm_ir::ConstVal::I64(v as i64),
    }
}

#[inline]
fn c_i64(v: i64) -> Expr {
    Expr::Const {
        ty: Type::I64,
        val: njvm_ir::ConstVal::I64(v),
    }
}

#[inline]
fn bin(op: BinaryOp, lhs: Expr, rhs: Expr, ty: Type) -> Expr {
    Expr::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        ty,
    }
}

fn compile_linear_ascii(steps: &[Step]) -> Option<JitProgram> {
    let target = host_target()?;
    let mlen = steps.len() as u64;

    // Params: 0=ptr (Ptr), 1=len (U64), 2=start (U64), 3=out_end (Ptr)
    // Locals: 4=pos (U64), 5=limit (U64), 6=ch (U64)
    let ptr_p = 0u32;
    let len_p = 1u32;
    let start_p = 2u32;
    let out_end_p = 3u32;
    let pos_l = 4u32;
    let limit_l = 5u32;
    let ch_l = 6u32;

    let lbl_loop = 0u32;
    let lbl_next = 1u32;
    let lbl_nomatch = 2u32;

    let mut body = Vec::new();
    // If len < mlen => nomatch
    body.push(Op::JmpIf {
        cond: bin(BinaryOp::Lt, Expr::LocalGet(len_p), c_u64(mlen), Type::U64),
        target: lbl_nomatch,
    });
    // limit = len - mlen
    body.push(Op::LocalSet {
        idx: limit_l,
        val: bin(BinaryOp::Sub, Expr::LocalGet(len_p), c_u64(mlen), Type::U64),
    });
    // pos = start
    body.push(Op::LocalSet {
        idx: pos_l,
        val: Expr::LocalGet(start_p),
    });

    body.push(Op::Label {
        id: lbl_loop,
        params: Vec::new(),
    });
    // If pos > limit => nomatch
    body.push(Op::JmpIf {
        cond: bin(
            BinaryOp::Gt,
            Expr::LocalGet(pos_l),
            Expr::LocalGet(limit_l),
            Type::U64,
        ),
        target: lbl_nomatch,
    });

    for (i, step) in steps.iter().enumerate() {
        let addr = bin(
            BinaryOp::Add,
            Expr::LocalGet(ptr_p),
            bin(BinaryOp::Add, Expr::LocalGet(pos_l), c_u64(i as u64), Type::U64),
            Type::Ptr,
        );
        let byte_val = Expr::Convert {
            from: Type::U32,
            to: Type::U64,
            val: Box::new(Expr::Load {
                ty: MemType::U8,
                ptr: Box::new(addr),
                offset: 0,
                align: 1,
            }),
        };
        body.push(Op::LocalSet {
            idx: ch_l,
            val: byte_val,
        });
        match *step {
            Step::Byte(b) => {
                body.push(Op::JmpIf {
                    cond: bin(BinaryOp::Ne, Expr::LocalGet(ch_l), c_u64(u64::from(b)), Type::U64),
                    target: lbl_next,
                });
            }
            Step::ByteCaseInsensitive(lower) => {
                let folded = bin(BinaryOp::Or, Expr::LocalGet(ch_l), c_u64(0x20), Type::U64);
                body.push(Op::JmpIf {
                    cond: bin(BinaryOp::Ne, folded, c_u64(u64::from(lower)), Type::U64),
                    target: lbl_next,
                });
            }
            Step::Dot => {
                body.push(Op::JmpIf {
                    cond: bin(BinaryOp::Eq, Expr::LocalGet(ch_l), c_u64(10), Type::U64),
                    target: lbl_next,
                });
                body.push(Op::JmpIf {
                    cond: bin(BinaryOp::Eq, Expr::LocalGet(ch_l), c_u64(13), Type::U64),
                    target: lbl_next,
                });
            }
        }
    }

    // Match: *out_end = pos + mlen; return pos as i64
    body.push(Op::Store {
        ty: MemType::I64,
        ptr: Expr::LocalGet(out_end_p),
        val: bin(BinaryOp::Add, Expr::LocalGet(pos_l), c_u64(mlen), Type::U64),
        offset: 0,
        align: 8,
    });
    body.push(Op::Return {
        vals: vec![Expr::Convert {
            from: Type::U64,
            to: Type::I64,
            val: Box::new(Expr::LocalGet(pos_l)),
        }],
    });

    // Next: pos += 1; jmp loop
    body.push(Op::Label {
        id: lbl_next,
        params: Vec::new(),
    });
    body.push(Op::LocalSet {
        idx: pos_l,
        val: bin(BinaryOp::Add, Expr::LocalGet(pos_l), c_u64(1), Type::U64),
    });
    body.push(Op::Jmp { target: lbl_loop });

    // No match: return -1
    body.push(Op::Label {
        id: lbl_nomatch,
        params: Vec::new(),
    });
    body.push(Op::Return {
        vals: vec![c_i64(-1)],
    });

    let func = Function {
        params: vec![Type::Ptr, Type::U64, Type::U64, Type::Ptr],
        results: vec![Type::I64],
        locals: vec![Type::U64, Type::U64, Type::U64],
        body,
    };

    let mut module = Module::default();
    module.functions.push(func);
    module.exports.push(njvm_ir::Export { name: String::from("re_jit_match"), kind: njvm_ir::ExportKind::Function, index: 0 });

    let artifact = njvm::compile_artifact(target, &module, OptimizationLevel::O2, None).ok()?;
    let resolver = FnResolver(|_: &codegen_core::ExternSymbol| None);
    let loaded = LoadedArtifact::load(&artifact, &resolver).ok()?;
    let addr = loaded.symbol_addr("re_jit_match")?;
    let entry: JitRegexFn = unsafe { core::mem::transmute(addr) };
    Some(JitProgram {
        _artifact: loaded,
        entry,
    })
}

/// Per-`CompiledRegExp` JIT cache cell. Tied to the program's lifetime so
/// arena/slot reuse can never suffer from pointer-address ABA collisions.
#[derive(Default)]
pub(crate) struct JitCacheCell {
    cell: OnceLock<Option<Arc<JitProgram>>>,
}

impl Clone for JitCacheCell {
    fn clone(&self) -> Self {
        Self {
            cell: OnceLock::new(),
        }
    }
}

impl core::fmt::Debug for JitCacheCell {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("JitCacheCell")
    }
}

impl PartialEq for JitCacheCell {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for JitCacheCell {}

/// Attempts to execute `program` on a Latin-1 byte slice using the per-program NJVM JIT cache.
/// Returns `Some(match_opt)` if handled by the JIT, or `None` to fall back to the interpreter.
pub(crate) fn try_execute_latin1(
    program: &CompiledRegExp,
    input: &[u8],
    start: usize,
) -> Option<Option<RegExpMatch>> {
    if start > input.len() {
        return Some(None);
    }
    let jit = program
        .jit_cache()
        .cell
        .get_or_init(|| {
            extract_linear_ascii(program)
                .and_then(|steps| compile_linear_ascii(&steps))
                .map(Arc::new)
        })
        .as_ref()?;

    let mut out_end: u64 = 0;
    let pos = unsafe {
        (jit.entry)(
            input.as_ptr(),
            input.len() as u64,
            start as u64,
            &mut out_end as *mut u64,
        )
    };
    if pos < 0 {
        Some(None)
    } else {
        Some(Some(RegExpMatch::from_bounds(
            pos as usize,
            out_end as usize,
        )))
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;
    use crate::{ScratchCache, compile, execute_latin1_with_interrupt};

    #[test]
    fn jit_matches_linear_ascii_and_case_insensitive() {
        let pat: Vec<u16> = "foo.bar".encode_utf16().collect();
        let re = compile(&pat, &[]).unwrap();
        let scratch = ScratchCache::new();
        let hay = b"0123456789abcdef_fooXbar_tail";
        let m = execute_latin1_with_interrupt(&scratch, &re, hay, 0, || false)
            .unwrap()
            .expect("match");
        assert_eq!(m.capture(0), Some(&(17..24)));

        let pat_i: Vec<u16> = "HeLLo".encode_utf16().collect();
        let flags_i: Vec<u16> = "i".encode_utf16().collect();
        let re_i = compile(&pat_i, &flags_i).unwrap();
        let hay_i = b"prefix_padding___hElLo___suffix";
        let m_i = execute_latin1_with_interrupt(&scratch, &re_i, hay_i, 0, || false)
            .unwrap()
            .expect("ci match");
        assert_eq!(m_i.capture(0), Some(&(17..22)));

        let miss = execute_latin1_with_interrupt(&scratch, &re_i, b"no_match_anywhere_here", 0, || false)
            .unwrap();
        assert!(miss.is_none());
    }

    #[test]
    fn jit_cache_has_no_aba_on_slot_reuse() {
        let scratch = ScratchCache::new();
        let pat_a: Vec<u16> = "alpha123".encode_utf16().collect();
        let pat_b: Vec<u16> = "omega999".encode_utf16().collect();
        // Reuse the exact same memory address via in-place overwrite.
        let mut slot = compile(&pat_a, &[]).unwrap();
        let addr_before = (&slot as *const crate::CompiledRegExp) as usize;
        let hay_a = b"0123456789abcdef_alpha123_end";
        let m1 = execute_latin1_with_interrupt(&scratch, &slot, hay_a, 0, || false)
            .unwrap()
            .expect("alpha match");
        assert_eq!(m1.capture(0), Some(&(17..25)));

        // Overwrite the same memory address with a different pattern.
        slot = compile(&pat_b, &[]).unwrap();
        let addr_after = (&slot as *const crate::CompiledRegExp) as usize;
        assert_eq!(addr_before, addr_after);
        let miss_a = execute_latin1_with_interrupt(&scratch, &slot, hay_a, 0, || false).unwrap();
        assert!(miss_a.is_none(), "stale JIT code must not match after slot reuse");
        let hay_b = b"0123456789abcdef_omega999_end";
        let m2 = execute_latin1_with_interrupt(&scratch, &slot, hay_b, 0, || false)
            .unwrap()
            .expect("omega match");
        assert_eq!(m2.capture(0), Some(&(17..25)));
    }
}
