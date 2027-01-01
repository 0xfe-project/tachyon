//! Tachyon GPU compute compiler and layered runtime.
//!
//! - `feature = "runtime"`: thin host dispatch runtime (`tachyon:gpu`, `tachyonGpu`,
//!   `GpuBuffer`, in-process `njvm-gpu-rt` dispatch) with zero NJVM compiler dependencies.
//! - `feature = "jit"` (default): on-demand TypeScript `//@tachyon kernel` ->
//!   NJVM-IR (`Gpu64`) -> single-platform SPIR-V 1.5 / native Metal MSL 3.x compiler.

#[cfg(feature = "jit")]
pub mod lower;
#[cfg(feature = "runtime")]
pub mod runtime;

#[cfg(feature = "jit")]
pub use lower::{
    CompiledGpuModule, CompiledKernel, GpuTargetFormat, compile_ts_gpu_kernel,
    compile_ts_gpu_module, compile_ts_gpu_module_for_format, compile_ts_gpu_module_with_structs,
};
#[cfg(feature = "runtime")]
pub use runtime::{GpuRuntime, gpu_available, install_gpu_module, njvm_gpu_desc_t};
