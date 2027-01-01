//! Target-independent mid-end optimization passes over `AotModule`.
//!
//! All AOT optimizations live here before `AotBackend::emit`, so both
//! `NjvmBackend` and any future `AotBackend` implementations inherit them.

pub mod builtin_fastpath;
pub mod closure_opt;
pub mod const_globals;
pub mod escape;
pub mod inline;
pub mod int_arith;
pub mod int_loop;
pub mod licm_rle;
pub mod loop_hoist;
pub mod scalar_unbox;
pub mod scan_link;
pub mod shape_prop;
pub mod soa_escape;

use crate::module::AotModule;

/// Runs the default mid-end optimization pipeline on `module`.
pub fn optimize_module(module: &mut AotModule) {
    const_globals::run(module);
    closure_opt::run(module);
    builtin_fastpath::run(module);
    inline::run(module);
    escape::run(module);
    soa_escape::run(module);
    scan_link::run(module);
    scalar_unbox::run(module);
    int_loop::run(module);
    int_arith::run(module);
    shape_prop::run(module);
    licm_rle::run(module);
    loop_hoist::run(module);
}
