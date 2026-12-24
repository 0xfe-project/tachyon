//! Target-independent mid-end optimization passes over `AotModule`.
//!
//! All AOT optimizations live here before `AotBackend::emit`, so both
//! `CBackend` and future backends (e.g. `NjvmBackend`) inherit them.

pub mod builtin_fastpath;
pub mod closure_opt;
pub mod loop_hoist;
pub mod scalar_unbox;
pub mod shape_prop;

use crate::module::AotModule;

/// Runs the default mid-end optimization pipeline on `module`.
pub fn optimize_module(module: &mut AotModule) {
    closure_opt::run(module);
    builtin_fastpath::run(module);
    scalar_unbox::run(module);
    shape_prop::run(module);
    loop_hoist::run(module);
}
