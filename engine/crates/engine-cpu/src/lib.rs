//! engine-cpu: the explicit node–beam solver's production Slang kernels, compiled to
//! native C++ (engine-slang-build `cpp_layout`) and replayed on the CPU with the shared
//! plan (`engine_exec::explicit_plan`), as engine-cuda replays them on CUDA. No GPU,
//! driver or emulator: for development, tests and debugging on machines without a GPU.
//! Not for timing the GPU.
//!
//! See `engine/docs/measurements/slang-on-cpu.md` for what it is for and what it costs.

mod explicit;
pub use explicit::{set_lane_shuffle, CpuExplicitBeams, CpuSnapshot};

pub mod table {
    /// One explicit-beams module built for the CPU.
    pub struct CpuKernel {
        /// The plan module (`engine_exec::explicit_plan::MODULES` or a split path's).
        pub name: &'static str,
        pub entry: &'static str,
        /// Runs one lane (None: the build left the module out,
        /// `ENGINE_CPU_EXPLICIT_MODULES`).
        pub run: Option<unsafe extern "C" fn(*mut core::ffi::c_void, *mut core::ffi::c_void)>,
        /// Zeroes the module's groupshared variables (the runtime calls it at the start of
        /// each workgroup, as WGSL zero-initializes workgroup memory).
        pub reset: Option<unsafe extern "C" fn()>,
        pub threads: [u32; 3],
        /// The kernel has workgroup barriers (its lanes run as fibers).
        pub barriers: bool,
        /// Groupshared variables, shared by the workgroup's lanes.
        pub groupshared: u32,
        pub params_bytes: u32,
        /// (byte offset in the globals, bytes 8|16, plan binding, element bytes)
        pub binds: &'static [(u32, u32, u32, u32)],
    }
    include!(concat!(env!("OUT_DIR"), "/cpu_explicit_kernels.rs"));
}
pub use table::{CpuKernel, BUILD_SECONDS, CPU_EXPLICIT_KERNELS};
