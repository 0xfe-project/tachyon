#![allow(dead_code)]
//! ABI layout constants, extern C runtime declarations, and static section builders
//! for `NjvmBackend`.

use std::collections::HashMap;

use codegen_core::StaticDataInput;
use njvm_ir::{AbiType, CallCSig, ExternFunc, ExternGlobal, Module, Type};

use crate::ir::ValType;

// ---- NaN-boxing constants (must match tachyon_core::value::Value) ----

pub(super) const VAL_UNDEFINED: u64 = 0xFFFA_0000_0000_0001;
pub(super) const VAL_NULL: u64 = 0xFFFA_0000_0000_0002;
pub(super) const VAL_FALSE: u64 = 0xFFFA_0000_0000_0000;
pub(super) const VAL_TRUE: u64 = 0xFFFA_0000_0000_0004;
pub(super) const VAL_EMPTY: u64 = 0xFFFA_0000_0000_0003;

pub(super) const BOXED_MIN: u64 = 0xFFF9_0000_0000_0000;
pub(super) const TAG_INT32: u64 = 0xFFF9_0000_0000_0000;
pub(super) const TAG_INT32_HI: u64 = 0xFFF9;
pub(super) const TAG_OBJECT: u64 = 0xFFFB_0000_0000_0000;
pub(super) const TAG_OBJECT_HI: u64 = 0xFFFB;
pub(super) const TAG_STRING_HI: u64 = 0xFFFC;
pub(super) const CANON_NAN_BITS: u64 = 0x7FF8_0000_0000_0000;
pub(super) const SHAPE_NONE: u32 = 0xFFFF_FFFF;

pub(super) const STATUS_OK: i32 = 0;

// ---- Struct layout offsets (asserted at compile-time in core/src/aot.rs) ----

pub(super) const ROOT_FRAME_SIZE: u32 = 24;
pub(super) const ROOT_FRAME_PREV: u32 = 0;
pub(super) const ROOT_FRAME_SLOTS: u32 = 8;
pub(super) const ROOT_FRAME_COUNT: u32 = 16;

pub(super) const CX_SHADOW_HEAD: u32 = 0;
pub(super) const CX_HEAP_VIEW: u32 = 8;
pub(super) const CX_ENV_OBJ: u32 = 16;
pub(super) const CX_CALLEE_OBJ: u32 = 20;

pub(super) const OBJ_HDR_SIZE: u32 = 20;
pub(super) const OBJ_HDR_SHAPE: u32 = 0;
pub(super) const OBJ_HDR_SLOTS_START: u32 = 4;
pub(super) const OBJ_HDR_ELEMENTS_START: u32 = 8;
pub(super) const OBJ_HDR_PAYLOAD: u32 = 12;
pub(super) const OBJ_HDR_SLOTS_LOG: u32 = 16;
pub(super) const OBJ_HDR_ELEMENTS_LOG: u32 = 17;
pub(super) const OBJ_HDR_KIND: u32 = 18;
pub(super) const OBJ_HDR_FLAGS: u32 = 19;

pub(super) const CLOSURE_SLOT_SIZE: u32 = 32;
pub(super) const CLOSURE_SLOT_ID: u32 = 0;
pub(super) const CLOSURE_SLOT_ENV: u32 = 4;
pub(super) const CLOSURE_SLOT_ENTRY: u32 = 8;
pub(super) const CLOSURE_SLOT_ENV_SLOTS_START: u32 = 16;
pub(super) const CLOSURE_SLOT_ENV_SLOTS_CAP: u32 = 20;

pub(super) const STR_ENTRY_SIZE: u32 = 32;
pub(super) const STR_ENTRY_BYTES_PTR: u32 = 0;
pub(super) const STR_ENTRY_LEN: u32 = 8;
pub(super) const STR_ENTRY_IS_INLINE: u32 = 12;
pub(super) const STR_ENTRY_INLINE_BYTES: u32 = 13;

pub(super) const HV_OBJECTS_PTR: u32 = 0;
pub(super) const HV_OBJECTS_LEN: u32 = 8;
pub(super) const HV_SHAPE_EPOCH: u32 = 12;
pub(super) const HV_VALUES_PTR: u32 = 16;
pub(super) const HV_VALUES_LEN: u32 = 24;
pub(super) const HV_DEFAULT_ARRAY_SHAPE: u32 = 28;
pub(super) const HV_ARRAY_PROTO_ID: u32 = 32;
pub(super) const HV_ARRAY_PUSH_SLOT: u32 = 36;
pub(super) const HV_ARRAY_PUSH_FN: u32 = 40;
pub(super) const HV_CLOSURES: u32 = 48;
pub(super) const HV_STRINGS_PTR: u32 = 56;
pub(super) const HV_STRINGS_LEN: u32 = 64;
pub(super) const HV_STR_PROTO_ID: u32 = 68;
pub(super) const HV_STR_CHAR_CODE_AT_SLOT: u32 = 72;
pub(super) const HV_STR_CHAR_CODE_AT_FN: u32 = 80;
pub(super) const HV_PROTO_EPOCH: u32 = 88;
pub(super) const HV_BUMP_OBJ_BASE: u32 = 96;
pub(super) const HV_BUMP_OBJ_CUR: u32 = 100;
pub(super) const HV_BUMP_OBJ_END: u32 = 104;
pub(super) const HV_BUMP_VAL_BASE: u32 = 108;
pub(super) const HV_BUMP_VAL_CUR: u32 = 112;
pub(super) const HV_BUMP_VAL_END: u32 = 116;
pub(super) const HV_OBJECTS_LIVE_PTR: u32 = 120;

pub(super) const PROP_IC_SIZE: u32 = 40;
pub(super) const PROP_IC_EPOCH: u32 = 0;
pub(super) const PROP_IC_SHAPES: u32 = 8;
pub(super) const PROP_IC_SLOTS: u32 = 24;

pub(super) const SOA_INLINE_CAP: u32 = 128;
pub(super) const SOA_BUF_SIZE: u32 = 32;
pub(super) const SOA_DATA: u32 = 0;
pub(super) const SOA_LEN: u32 = 8;
pub(super) const SOA_CAP: u32 = 12;
pub(super) const SOA_FIELDS: u32 = 16;
pub(super) const SOA_INLINE_PTR: u32 = 24;

pub(super) fn val_type_to_njvm(ty: ValType) -> Option<Type> {
    match ty {
        ValType::None => None,
        ValType::I32 => Some(Type::I32),
        ValType::U32 => Some(Type::U32),
        ValType::F64 => Some(Type::F64),
        ValType::JsVal => Some(Type::U64),
        ValType::Ptr => Some(Type::Ptr),
    }
}

pub(super) fn val_type_to_abi(ty: ValType) -> AbiType {
    match ty {
        ValType::None => AbiType::Void,
        ValType::I32 => AbiType::I32,
        ValType::U32 => AbiType::U32,
        ValType::F64 => AbiType::F64,
        ValType::JsVal => AbiType::U64,
        ValType::Ptr => AbiType::Ptr,
    }
}

/// Manages extern C signatures, extern functions, and static data sections
/// for an `njvm_ir::Module`.
pub(super) struct ModuleBuilder {
    pub(super) module: Module,
    sig_map: HashMap<CallCSig, u32>,
    extern_fn_map: HashMap<String, u32>,
    extern_global_map: HashMap<String, u32>,
    pub(super) rodata_bytes: Vec<u8>,
    pub(super) rodata_syms: Vec<(String, u64)>,
    pub(super) data_bytes: Vec<u8>,
    pub(super) data_syms: Vec<(String, u64)>,
    pub(super) bss_len: u64,
    pub(super) bss_syms: Vec<(String, u64)>,
    pub(super) extra_sections: Vec<StaticDataInput>,
    /// Index of the indirect call signature for `tachyon_aot_entry_fn`.
    pub(super) aot_entry_sig: u32,
}

impl ModuleBuilder {
    pub(super) fn new(layout: njvm_ir::TargetLayout) -> Self {
        let mut module = Module::new();
        module.target_layout = layout;
        let mut b = Self {
            module,
            sig_map: HashMap::new(),
            extern_fn_map: HashMap::new(),
            extern_global_map: HashMap::new(),
            rodata_bytes: Vec::new(),
            rodata_syms: Vec::new(),
            data_bytes: Vec::new(),
            data_syms: Vec::new(),
            bss_len: 0,
            bss_syms: Vec::new(),
            extra_sections: Vec::new(),
            aot_entry_sig: 0,
        };
        b.aot_entry_sig = b.intern_sig(
            vec![
                AbiType::Ptr,
                AbiType::U64,
                AbiType::Ptr,
                AbiType::U64,
                AbiType::Ptr,
            ],
            AbiType::I32,
        );
        b
    }

    pub(super) fn intern_sig(&mut self, params: Vec<AbiType>, ret: AbiType) -> u32 {
        let sig = CallCSig {
            params,
            ret,
            fixed_args: None,
        };
        if let Some(&id) = self.sig_map.get(&sig) {
            return id;
        }
        let id = self.module.call_c_sigs.len() as u32;
        self.module.call_c_sigs.push(sig.clone());
        self.sig_map.insert(sig, id);
        id
    }

    pub(super) fn intern_extern_fn(
        &mut self,
        name: &str,
        params: Vec<AbiType>,
        ret: AbiType,
    ) -> u32 {
        if let Some(&id) = self.extern_fn_map.get(name) {
            return id;
        }
        let sig = self.intern_sig(params, ret);
        let id = self.module.extern_funcs.len() as u32;
        self.module.extern_funcs.push(ExternFunc {
            name: name.to_owned(),
            sig,
            noreturn: false,
        });
        self.extern_fn_map.insert(name.to_owned(), id);
        id
    }

    /// Declares or retrieves a per-call stack frame reservation symbol `__wcc_frame_<size>`.
    pub(super) fn intern_frame_global(&mut self, size: u32) -> u32 {
        debug_assert!(size > 0 && size.is_multiple_of(16));
        let name = format!("__wcc_frame_{size}");
        if let Some(&id) = self.extern_global_map.get(&name) {
            return id;
        }
        let id = self.module.extern_globals.len() as u32;
        self.module.extern_globals.push(ExternGlobal {
            name: name.clone(),
            ty: Type::U8,
            mutable: true,
            size,
            align: 16,
        });
        self.extern_global_map.insert(name, id);
        id
    }

    /// Allocates bytes in `.rodata` (NUL-terminated for safety) and binds a symbol to it.
    pub(super) fn add_rodata(&mut self, name: String, bytes: &[u8], align: usize) -> u32 {
        let a = align.max(1);
        let pad = (a - (self.rodata_bytes.len() % a)) % a;
        self.rodata_bytes.resize(self.rodata_bytes.len() + pad, 0);
        let offset = self.rodata_bytes.len() as u64;
        self.rodata_bytes.extend_from_slice(bytes);
        self.rodata_bytes.push(0); // trailing NUL
        self.rodata_syms.push((name.clone(), offset));
        let id = self.module.extern_globals.len() as u32;
        self.module.extern_globals.push(ExternGlobal {
            name: name.clone(),
            ty: Type::U8,
            mutable: false,
            size: (bytes.len() + 1) as u32,
            align: a as u32,
        });
        self.extern_global_map.insert(name, id);
        id
    }

    /// Allocates initialized mutable bytes in `.data` and binds a symbol to it.
    pub(super) fn add_data(&mut self, name: String, bytes: &[u8], align: usize) -> u32 {
        let a = align.max(1);
        let pad = (a - (self.data_bytes.len() % a)) % a;
        self.data_bytes.resize(self.data_bytes.len() + pad, 0);
        let offset = self.data_bytes.len() as u64;
        self.data_bytes.extend_from_slice(bytes);
        self.data_syms.push((name.clone(), offset));
        let id = self.module.extern_globals.len() as u32;
        self.module.extern_globals.push(ExternGlobal {
            name: name.clone(),
            ty: Type::U8,
            mutable: true,
            size: bytes.len().max(1) as u32,
            align: a as u32,
        });
        self.extern_global_map.insert(name, id);
        id
    }

    /// Allocates zero-initialized mutable storage in `.bss` and binds a symbol to it.
    pub(super) fn add_bss(&mut self, name: String, size: u32, align: u32) -> u32 {
        let a = u64::from(align.max(1));
        let rem = self.bss_len % a;
        if rem != 0 {
            self.bss_len += a - rem;
        }
        let offset = self.bss_len;
        let alloc_size = size.max(1);
        self.bss_len += u64::from(alloc_size);
        self.bss_syms.push((name.clone(), offset));
        let id = self.module.extern_globals.len() as u32;
        self.module.extern_globals.push(ExternGlobal {
            name: name.clone(),
            ty: Type::U8,
            mutable: true,
            size: alloc_size,
            align: align.max(1),
        });
        self.extern_global_map.insert(name, id);
        id
    }

    /// Allocates a dedicated PIE-safe `.rodata.__njvm_gpu_<sym>` section (align 8) holding a
    /// 40-byte `njvm_gpu_desc_t` at offset 0 (`__njvm_gpu_desc_<sym>`) followed inline by the
    /// single-platform shader blob at offset 40 (`__njvm_gpu_blob_<sym>`).
    pub(super) fn add_gpu_kernel_section(&mut self, sym_name: &str, bytes: Vec<u8>) -> u32 {
        let sec_name = format!(".rodata.__njvm_gpu_{sym_name}");
        let desc_sym = format!("__njvm_gpu_desc_{sym_name}");
        let blob_sym = format!("__njvm_gpu_blob_{sym_name}");
        let total_len = bytes.len() as u32;
        let sec = StaticDataInput::rodata(sec_name, 8, bytes, Some(desc_sym.clone()))
            .with_symbol(blob_sym, njvm::gpu_embed::NJVM_GPU_DESC_SIZE as u64);
        self.extra_sections.push(sec);
        let id = self.module.extern_globals.len() as u32;
        self.module.extern_globals.push(ExternGlobal {
            name: desc_sym.clone(),
            ty: Type::U8,
            mutable: false,
            size: total_len,
            align: 8,
        });
        self.extern_global_map.insert(desc_sym, id);
        id
    }

    /// Builds the `Vec<StaticDataInput>` for `njvm::compile_artifact_with_sections`.
    pub(super) fn build_static_sections(&self) -> Vec<StaticDataInput> {
        let mut sections = Vec::new();
        if !self.rodata_bytes.is_empty() && !self.rodata_syms.is_empty() {
            let mut ro = StaticDataInput::rodata(".rodata", 8, self.rodata_bytes.clone(), None);
            for (name, off) in &self.rodata_syms {
                ro = ro.with_symbol(name.clone(), *off);
            }
            sections.push(ro);
        }
        if !self.data_bytes.is_empty() && !self.data_syms.is_empty() {
            let mut da = StaticDataInput::data(".data", 8, self.data_bytes.clone(), None);
            for (name, off) in &self.data_syms {
                da = da.with_symbol(name.clone(), *off);
            }
            sections.push(da);
        }
        if self.bss_len > 0 && !self.bss_syms.is_empty() {
            let mut bss = StaticDataInput::bss(".bss", 8, self.bss_len, None);
            for (name, off) in &self.bss_syms {
                bss = bss.with_symbol(name.clone(), *off);
            }
            sections.push(bss);
        }
        sections.extend(self.extra_sections.iter().cloned());
        sections
    }

    // ---- Common Tachyon ABI runtime function interns ----

    pub(super) fn fn_const_string(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_const_string_raw",
            vec![AbiType::Ptr, AbiType::Ptr, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_get_global(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_get_global_raw",
            vec![AbiType::Ptr, AbiType::Ptr, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_set_global(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_set_global_raw",
            vec![AbiType::Ptr, AbiType::Ptr, AbiType::U64, AbiType::U64],
            AbiType::I32,
        )
    }

    pub(super) fn fn_get_prop(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_get_prop",
            vec![AbiType::Ptr, AbiType::U64, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_set_prop(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_set_prop",
            vec![AbiType::Ptr, AbiType::U64, AbiType::U64, AbiType::U64],
            AbiType::I32,
        )
    }

    pub(super) fn fn_prop_get_slow(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_prop_get_slow_raw",
            vec![
                AbiType::Ptr,
                AbiType::U64,
                AbiType::Ptr,
                AbiType::U64,
                AbiType::Ptr,
                AbiType::Ptr,
            ],
            AbiType::I32,
        )
    }

    pub(super) fn fn_prop_set_slow(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_prop_set_slow_raw",
            vec![
                AbiType::Ptr,
                AbiType::U64,
                AbiType::Ptr,
                AbiType::U64,
                AbiType::U64,
                AbiType::Ptr,
            ],
            AbiType::I32,
        )
    }

    pub(super) fn fn_get_elem(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_get_elem",
            vec![AbiType::Ptr, AbiType::U64, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_set_elem(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_set_elem",
            vec![AbiType::Ptr, AbiType::U64, AbiType::U64, AbiType::U64],
            AbiType::I32,
        )
    }

    pub(super) fn fn_len_get(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_len_get",
            vec![AbiType::Ptr, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_new_array(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_new_array",
            vec![AbiType::Ptr, AbiType::Ptr, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_coro_create(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_coro_create",
            vec![
                AbiType::Ptr,
                AbiType::U32,
                AbiType::Ptr,
                AbiType::U32,
                AbiType::Ptr,
                AbiType::U64,
                AbiType::Ptr,
            ],
            AbiType::I32,
        )
    }

    pub(super) fn fn_coro_get_state(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_coro_get_state",
            vec![AbiType::Ptr, AbiType::U64],
            AbiType::U32,
        )
    }

    pub(super) fn fn_coro_set_state(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_coro_set_state",
            vec![AbiType::Ptr, AbiType::U64, AbiType::U32],
            AbiType::Void,
        )
    }

    pub(super) fn fn_coro_get_slot(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_coro_get_slot",
            vec![AbiType::Ptr, AbiType::U64, AbiType::U32],
            AbiType::U64,
        )
    }

    pub(super) fn fn_coro_set_slot(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_coro_set_slot",
            vec![AbiType::Ptr, AbiType::U64, AbiType::U32, AbiType::U64],
            AbiType::Void,
        )
    }

    pub(super) fn fn_gen_next_prepare(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_gen_next_prepare",
            vec![
                AbiType::Ptr,
                AbiType::U64,
                AbiType::Ptr,
                AbiType::Ptr,
                AbiType::Ptr,
                AbiType::Ptr,
            ],
            AbiType::I32,
        )
    }

    pub(super) fn fn_is_pristine_promise_resolve(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_is_pristine_promise_resolve",
            vec![AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_coro_complete(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_coro_complete",
            vec![AbiType::Ptr, AbiType::U64],
            AbiType::Void,
        )
    }

    pub(super) fn fn_gen_next_unboxed_slow(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_gen_next_unboxed_slow",
            vec![
                AbiType::Ptr,
                AbiType::U64,
                AbiType::U64,
                AbiType::U32,
                AbiType::Ptr,
                AbiType::Ptr,
            ],
            AbiType::I32,
        )
    }

    pub(super) fn fn_new_array_sized(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_new_array_sized",
            vec![AbiType::Ptr, AbiType::U32, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_new_object_lit_cached(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_new_object_lit_cached",
            vec![
                AbiType::Ptr,
                AbiType::Ptr,
                AbiType::Ptr,
                AbiType::U64,
                AbiType::Ptr,
                AbiType::Ptr,
                AbiType::Ptr,
            ],
            AbiType::I32,
        )
    }

    pub(super) fn fn_call(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_call",
            vec![
                AbiType::Ptr,
                AbiType::U64,
                AbiType::U64,
                AbiType::Ptr,
                AbiType::U64,
                AbiType::Ptr,
            ],
            AbiType::I32,
        )
    }

    pub(super) fn fn_construct(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_construct",
            vec![
                AbiType::Ptr,
                AbiType::U64,
                AbiType::Ptr,
                AbiType::U64,
                AbiType::Ptr,
            ],
            AbiType::I32,
        )
    }

    pub(super) fn fn_make_closure(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_make_closure",
            vec![
                AbiType::Ptr,
                AbiType::Ptr,
                AbiType::Ptr,
                AbiType::U64,
                AbiType::Ptr,
            ],
            AbiType::I32,
        )
    }

    pub(super) fn fn_make_coro_closure(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_make_coro_closure",
            vec![
                AbiType::Ptr,
                AbiType::Ptr,
                AbiType::U32,
                AbiType::Ptr,
                AbiType::U64,
                AbiType::Ptr,
            ],
            AbiType::I32,
        )
    }

    pub(super) fn fn_make_env(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_make_env",
            vec![AbiType::Ptr, AbiType::Ptr, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_add(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_add",
            vec![AbiType::Ptr, AbiType::U64, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_eq(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_eq",
            vec![AbiType::Ptr, AbiType::U64, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_strict_eq(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_strict_eq",
            vec![AbiType::Ptr, AbiType::U64, AbiType::U64],
            AbiType::U8,
        )
    }

    pub(super) fn fn_cmp(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_cmp",
            vec![
                AbiType::Ptr,
                AbiType::I32,
                AbiType::U64,
                AbiType::U64,
                AbiType::Ptr,
            ],
            AbiType::I32,
        )
    }

    pub(super) fn fn_to_boolean(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_to_boolean",
            vec![AbiType::Ptr, AbiType::U64],
            AbiType::U8,
        )
    }

    pub(super) fn fn_to_number(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_to_number",
            vec![AbiType::Ptr, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_typeof(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_typeof",
            vec![AbiType::Ptr, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_throw(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_throw",
            vec![AbiType::Ptr, AbiType::U64],
            AbiType::I32,
        )
    }

    pub(super) fn fn_take_exception(&mut self) -> u32 {
        self.intern_extern_fn("tachyon_take_exception", vec![AbiType::Ptr], AbiType::U64)
    }

    pub(super) fn fn_array_push1(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_array_push1",
            vec![AbiType::Ptr, AbiType::U64, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_array_fast_buf(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_array_fast_buf",
            vec![AbiType::Ptr, AbiType::U64, AbiType::Ptr, AbiType::Ptr],
            AbiType::U8,
        )
    }

    pub(super) fn fn_ta_fast_buf(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_ta_fast_buf",
            vec![AbiType::Ptr, AbiType::U64, AbiType::Ptr, AbiType::Ptr],
            AbiType::U8,
        )
    }

    pub(super) fn fn_array_method_buf(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_array_method_buf",
            vec![
                AbiType::Ptr,
                AbiType::U64,
                AbiType::U32,
                AbiType::Ptr,
                AbiType::Ptr,
            ],
            AbiType::U8,
        )
    }

    pub(super) fn fn_json_parse_1(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_json_parse_1",
            vec![AbiType::Ptr, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_json_stringify_1(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_json_stringify_1",
            vec![AbiType::Ptr, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_str_char_code_at(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_str_char_code_at",
            vec![AbiType::Ptr, AbiType::U64, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_to_i32_slow(&mut self) -> u32 {
        self.intern_extern_fn("tachyon_to_i32_slow", vec![AbiType::F64], AbiType::I32)
    }

    pub(super) fn fn_js_round(&mut self) -> u32 {
        self.intern_extern_fn("tachyon_js_round", vec![AbiType::F64], AbiType::F64)
    }

    pub(super) fn fn_fmod(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_fmod",
            vec![AbiType::F64, AbiType::F64],
            AbiType::F64,
        )
    }

    pub(super) fn fn_i32_dec_len(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_i32_dec_len",
            vec![AbiType::F64, AbiType::Ptr],
            AbiType::U8,
        )
    }

    pub(super) fn fn_i32_dec_char_code_at(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_i32_dec_char_code_at",
            vec![AbiType::Ptr, AbiType::F64, AbiType::F64, AbiType::Ptr],
            AbiType::U8,
        )
    }

    pub(super) fn fn_soa_grow(&mut self) -> u32 {
        self.intern_extern_fn("tachyon_soa_grow", vec![AbiType::Ptr], AbiType::Void)
    }

    pub(super) fn fn_soa_free(&mut self) -> u32 {
        self.intern_extern_fn("tachyon_soa_free", vec![AbiType::Ptr], AbiType::Void)
    }

    pub(super) fn fn_rt_new(&mut self) -> u32 {
        self.intern_extern_fn("tachyon_rt_new", vec![AbiType::U32], AbiType::Ptr)
    }

    pub(super) fn fn_rt_free(&mut self) -> u32 {
        self.intern_extern_fn("tachyon_rt_free", vec![AbiType::Ptr], AbiType::Void)
    }

    pub(super) fn fn_gpu_install(&mut self) -> u32 {
        self.intern_extern_fn("tachyon_gpu_install", vec![AbiType::Ptr], AbiType::Void)
    }

    pub(super) fn fn_gpu_register_desc(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_gpu_register_desc",
            vec![AbiType::Ptr, AbiType::Ptr, AbiType::U64, AbiType::Ptr],
            AbiType::Void,
        )
    }

    pub(super) fn fn_rt_new_aot(&mut self) -> u32 {
        self.intern_extern_fn("tachyon_rt_new_aot", vec![AbiType::Ptr], AbiType::Ptr)
    }

    pub(super) fn fn_rt_free_aot(&mut self) -> u32 {
        self.intern_extern_fn("tachyon_rt_free_aot", vec![AbiType::Ptr], AbiType::Void)
    }

    pub(super) fn fn_rt_run_aot_entry(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_rt_run_aot_entry",
            vec![AbiType::Ptr, AbiType::Ptr, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_rt_run_main_raw(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_rt_run_main_raw",
            vec![
                AbiType::Ptr,
                AbiType::Ptr,
                AbiType::Ptr,
                AbiType::U64,
                AbiType::Ptr,
                AbiType::U64,
                AbiType::I32,
                AbiType::Ptr,
            ],
            AbiType::I32,
        )
    }

    pub(super) fn fn_import_module_raw(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_import_module_raw",
            vec![AbiType::Ptr, AbiType::Ptr, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }

    pub(super) fn fn_dynamic_import_raw(&mut self) -> u32 {
        self.intern_extern_fn(
            "tachyon_dynamic_import_raw",
            vec![AbiType::Ptr, AbiType::U64, AbiType::U64, AbiType::Ptr],
            AbiType::I32,
        )
    }
}
