//! Every kernel the World runs is in the CUDA library, and each buffer its code reads has its
//! number in the WGSL built from the same source (that is how the CUDA device knows which
//! buffer is which). No GPU.
#![cfg(feature = "cuda")]

use engine_gpu::cuda::{wgsl_bindings, Library};
use engine_kernel_manifest::world;
use engine_webgpu::WebGpuWorld;

#[test]
fn every_world_kernel_has_its_buffers_in_the_wgsl() {
    let library = Library::get().unwrap();
    let mut seen = 0;
    let mut check = |module: &str, entry: &str, wgsl: &str| {
        let (_, kernel) = library.find(module, Some(entry)).unwrap_or_else(|e| panic!("{e:#}"));
        let names = wgsl_bindings(wgsl);
        for f in &kernel.fields {
            assert!(names.iter().any(|n| n.0 == f.name), "{module}.{entry}: {} is in no binding of the WGSL", f.name);
        }
        seen += 1;
    };
    for (name, wgsl) in WebGpuWorld::direct_shaders() {
        check(name, name, wgsl);
    }
    for m in world::MODULES {
        for entry in m.entries {
            check(m.name, entry, engine_webgpu::module(m.name).text());
        }
    }
    assert!(seen >= world::ENTRIES.len(), "{seen} of {} kernels", world::ENTRIES.len());
}
