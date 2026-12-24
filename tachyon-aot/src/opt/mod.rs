//! Target-independent mid-end optimization passes over `AotModule`.
//!
//! All AOT optimizations live here before `AotBackend::emit`, so both
//! `CBackend` and future backends (e.g. `NjvmBackend`) inherit them.

use crate::module::AotModule;

/// Runs the default mid-end optimization pipeline on `module`.
pub fn optimize_module(_module: &mut AotModule) {}
