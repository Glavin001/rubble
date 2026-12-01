//! The pages' warm-up (`docs/measurements/first-load-peaks.md`): the World's kernels a
//! browser host compiles with `createComputePipelineAsync` before the first step, as the
//! descriptors [`super::LazyKernel::build`] creates, then builds as cache hits. Read-only
//! until [`WgpuSim::prewarm_specs`] builds them.

use super::{bindings_of, Bind, LazyKernel, WgpuSim};
use std::sync::Arc;

/// A World kernel's bind group layout entries, from its WGSL's bindings.
pub(super) fn layout_entries(binds: &[Bind]) -> Vec<wgpu::BindGroupLayoutEntry> {
    let mut entries = Vec::new();
    for b in binds {
        let dynamic = b.index == 22;
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: b.index,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if b.uniform {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage { read_only: false }
                },
                has_dynamic_offset: dynamic,
                min_binding_size: if dynamic {
                    std::num::NonZeroU64::new(16)
                } else {
                    None
                },
            },
            count: None,
        });
    }
    entries
}

impl WgpuSim {
    /// For a browser host that compiles ahead with `createComputePipelineAsync` before the
    /// first step (the pages' warm-up, `first-load-peaks.md`): every kernel of this world
    /// not built yet that is in `groups` or, with `core`, in no feature group, as (name,
    /// WGSL, bind group layout entries): the descriptor [`LazyKernel::build`] creates (one
    /// entry point, this layout), so its later synchronous creation is a cache hit.
    /// Read-only: nothing is built here.
    pub fn unbuilt_specs(
        &self,
        groups: crate::KernelGroups,
        core: bool,
    ) -> Vec<(String, String, Vec<wgpu::BindGroupLayoutEntry>)> {
        let any_group = crate::KernelGroups(0x1ff);
        let mut out: Vec<(String, String, Vec<wgpu::BindGroupLayoutEntry>)> = self
            .pipes
            .iter()
            .filter(|(name, p)| {
                p.kernel.pipeline.get().is_none()
                    && (groups.covers(name) || (core && !any_group.covers(name)))
            })
            .map(|(name, p)| {
                (
                    name.clone(),
                    p.kernel.wgsl.clone(),
                    layout_entries(&bindings_of(&p.kernel.wgsl)),
                )
            })
            .collect();
        out.sort_by(|a, b| a.1.len().cmp(&b.1.len()).then(a.0.cmp(&b.0)));
        out
    }

    /// Build now (synchronously; a cache hit after [`Self::unbuilt_specs`] were compiled
    /// ahead) every kernel [`Self::unbuilt_specs`] lists. Returns how many were built.
    pub fn prewarm_specs(&self, groups: crate::KernelGroups, core: bool) -> usize {
        let any_group = crate::KernelGroups(0x1ff);
        let todo: Vec<(String, Arc<LazyKernel>)> = self
            .pipes
            .iter()
            .filter(|(name, p)| {
                p.kernel.pipeline.get().is_none()
                    && (groups.covers(name) || (core && !any_group.covers(name)))
            })
            .map(|(name, p)| (name.clone(), p.kernel.clone()))
            .collect();
        for (name, kernel) in &todo {
            kernel.build(&self.device, name);
        }
        todo.len()
    }
}
