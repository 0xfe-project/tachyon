//! Target-independent mid-end optimization passes over `AotModule`.
//!
//! All AOT optimizations live here before `AotBackend::emit`, so both
//! `CBackend` and future backends (e.g. `NjvmBackend`) inherit them.

pub mod builtin_fastpath;
pub mod loop_hoist;
pub mod shape_prop;

use crate::module::AotModule;

/// Runs the default mid-end optimization pipeline on `module`.
pub fn optimize_module(module: &mut AotModule) {
    builtin_fastpath::run(module);
    shape_prop::run(module);
    loop_hoist::run(module);
}
