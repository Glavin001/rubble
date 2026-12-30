//! NVIDIA CUDA as a wgpu device.
//!
//! World, the stress solver, the scorecard, the films and their tests are written once,
//! against wgpu: Apple Metal and WebGPU are wgpu's own backends, and this crate is the third,
//! through wgpu's `custom` interface. [`open`] gives a `wgpu::Device` and `wgpu::Queue`
//! whose buffers are CUDA memory and whose dispatches launch the CUDA build of the same
//! Slang kernel (`library.rs`; the WGSL a caller hands over says which binding is which
//! global). It holds no physics and no scene: a kernel or World feature added for one
//! platform runs here unchanged, or fails by name.
//!
//! What differs, and why:
//! - An indirect dispatch has no CUDA launch: the kernel's second entry reads the counts on
//!   the GPU (`grid_stride_entry`). `RUBBLE_CUDA_INDIRECT=host` reads them back instead,
//!   the plain way, to compare.
//! - Buffer accesses are not bounds-checked, where WebGPU's are: a kernel that strays faults
//!   (`ENGINE_CUDA_SYNC=1` names it) instead of reading zero.
//! - It only computes: a texture, a render pass or a surface panics by name.
//!
//! `RUBBLE_CUDA_PROFILE=1` prints every kernel's GPU time when the device closes.

mod driver;
mod library;
mod objects;

pub use library::{wgsl_bindings, Library};

use anyhow::{ensure, Context as _, Result};
use driver::{lock, Driver};
use objects::*;
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;
use wgpu::custom::*;

/// What a device's objects share.
#[derive(Debug)]
struct Shared {
    driver: Driver,
    errors: Mutex<Errors>,
    timestamps: bool,
    /// The newest moment of the device's clock ([`Moment`]).
    clock: Mutex<Option<Arc<Moment>>>,
}

#[derive(Default)]
struct Errors {
    /// Each thread's open scopes, innermost last: what it catches, and the first it caught.
    scopes: HashMap<ThreadId, Vec<(wgpu::ErrorFilter, Option<wgpu::Error>)>>,
    handler: Option<Arc<dyn wgpu::UncapturedErrorHandler>>,
}

impl std::fmt::Debug for Errors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} threads with error scopes", self.scopes.len())
    }
}

impl Shared {
    fn raise(&self, filter: wgpu::ErrorFilter, error: wgpu::Error) {
        let handler = {
            let mut e = lock(&self.errors);
            if let Some(s) = e.scopes.get_mut(&std::thread::current().id()).and_then(|s| s.iter_mut().rev().find(|s| s.0 == filter)) {
                s.1.get_or_insert(error);
                return;
            }
            e.handler.clone()
        };
        match handler {
            Some(h) => h(error),
            None => panic!("wgpu error on the CUDA device: {error}"),
        }
    }

    fn invalid(&self, description: String) {
        self.raise(wgpu::ErrorFilter::Validation, wgpu::Error::Validation { source: description.clone().into(), description });
    }

    /// The value, or its error raised as wgpu raises them.
    fn check<T>(&self, r: Result<T>) -> Option<T> {
        r.map_err(|e| self.invalid(format!("{e:#}"))).ok()
    }

    /// Of the driver's work: a failure there is no caller's mistake.
    fn ran<T>(&self, r: Result<T>) -> Option<T> {
        r.map_err(|e| {
            let description = format!("{e:#}");
            self.raise(wgpu::ErrorFilter::Internal, wgpu::Error::Internal { source: description.clone().into(), description });
        })
        .ok()
    }
}

fn only_computes(what: &str) -> ! {
    panic!("{what}: the CUDA device only computes (run the simulation on it and draw on a rendering device)")
}

/// The machine's first NVIDIA GPU as a wgpu device. `timestamps`: with timestamp queries.
/// An error without a driver, a GPU or a kernel library: never another device instead.
pub fn open(timestamps: bool) -> Result<(wgpu::AdapterInfo, wgpu::Device, wgpu::Queue)> {
    let shared = Arc::new(Shared { driver: Driver::open()?, errors: Default::default(), timestamps, clock: Default::default() });
    let device = Device(shared.clone());
    Ok((device.adapter_info(), wgpu::Device::from_custom(device), wgpu::Queue::from_custom(Queue(shared))))
}

#[derive(Debug)]
struct Device(Arc<Shared>);
#[derive(Debug)]
struct Queue(Arc<Shared>);

/// A pipeline that could not be made: its error is raised, a dispatch of it is another.
#[derive(Debug)]
struct Broken;
impl ComputePipelineInterface for Broken {
    fn get_bind_group_layout(&self, _: u32) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(Layout(Default::default()))
    }
}

/// So is a bind group.
#[derive(Debug)]
struct BrokenGroup;
impl BindGroupInterface for BrokenGroup {}

impl Device {
    fn pipeline(&self, desc: &wgpu::ComputePipelineDescriptor<'_>) -> Result<Pipeline> {
        let module = desc.module.as_custom::<Module>().expect("a module of this CUDA device");
        ensure!(desc.compilation_options.constants.is_empty(), "{}: override constants are not built for CUDA", module.name);
        let library = self.0.driver.library;
        let (name, entry) = library.find(&module.name, desc.entry_point)?;
        let kernel = self.0.driver.kernel(&module.name, name, entry)?;
        let slots = entry
            .fields
            .iter()
            .map(|f| {
                let b = module.bindings.iter().find(|b| b.0 == f.name).with_context(|| format!("{}: the WGSL has no binding for {}", kernel.name, f.name))?;
                Ok((f.offset, f.bytes, b.1, b.2, f.name.clone()))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut groups: Vec<Vec<(u32, bool)>> = Vec::new();
        for s in &slots {
            groups.resize(groups.len().max(s.2 as usize + 1), Vec::new());
            groups[s.2 as usize].push((s.3, false));
        }
        Ok(Pipeline { kernel, slots: Arc::new(slots), groups: Arc::new(groups) })
    }
}

impl DeviceInterface for Device {
    fn features(&self) -> wgpu::Features {
        if self.0.timestamps {
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES
        } else {
            wgpu::Features::empty()
        }
    }

    fn limits(&self) -> wgpu::Limits {
        let bytes = self.0.driver.memory_bytes;
        wgpu::Limits {
            max_buffer_size: bytes,
            max_storage_buffer_binding_size: bytes,
            max_uniform_buffer_binding_size: 1 << 16,
            max_bindings_per_bind_group: 1000,
            max_storage_buffers_per_shader_stage: 512,
            max_uniform_buffers_per_shader_stage: 64,
            // Every buffer together (Metal allows 29, wgpu's default is 28).
            max_buffers_and_acceleration_structures_per_shader_stage: 512 + 64,
            max_dynamic_uniform_buffers_per_pipeline_layout: 64,
            max_dynamic_storage_buffers_per_pipeline_layout: 64,
            max_compute_workgroup_storage_size: 48 << 10,
            max_compute_invocations_per_workgroup: 1024,
            max_compute_workgroup_size_x: 1024,
            max_compute_workgroup_size_y: 1024,
            max_compute_workgroup_size_z: 64,
            ..wgpu::Limits::default()
        }
    }

    fn adapter_info(&self) -> wgpu::AdapterInfo {
        // wgpu has no name for this backend; `driver` says it.
        let mut info = wgpu::AdapterInfo::new(wgpu::DeviceType::DiscreteGpu, wgpu::Backend::Noop);
        info.name = self.0.driver.name.clone();
        info.vendor = 0x10de;
        info.driver = "CUDA".into();
        info.driver_info = self.0.driver.version.clone() + if self.0.driver.library.checked { ", every index checked" } else { "" };
        info
    }

    fn create_shader_module(&self, desc: wgpu::ShaderModuleDescriptor<'_>, _: wgpu::ShaderRuntimeChecks) -> DispatchShaderModule {
        let bindings = match &desc.source {
            wgpu::ShaderSource::Wgsl(s) => wgsl_bindings(s),
            _ => Vec::new(),
        };
        DispatchShaderModule::custom(Module { name: desc.label.unwrap_or("(no label)").into(), bindings: Arc::new(bindings) })
    }

    unsafe fn create_shader_module_passthrough(&self, _: &wgpu::ShaderModuleDescriptorPassthrough<'_>) -> DispatchShaderModule {
        only_computes("a passed-through shader")
    }

    fn create_bind_group_layout(&self, desc: &wgpu::BindGroupLayoutDescriptor<'_>) -> DispatchBindGroupLayout {
        let of = |e: &wgpu::BindGroupLayoutEntry| match e.ty {
            wgpu::BindingType::Buffer { has_dynamic_offset, .. } => (e.binding, has_dynamic_offset),
            _ => only_computes("a texture or sampler binding"),
        };
        DispatchBindGroupLayout::custom(Layout(Arc::new(desc.entries.iter().map(of).collect())))
    }

    fn create_bind_group(&self, desc: &wgpu::BindGroupDescriptor<'_>) -> DispatchBindGroup {
        match self.0.check(Group::new(desc)) {
            Some(g) => DispatchBindGroup::custom(g),
            None => DispatchBindGroup::custom(BrokenGroup),
        }
    }

    fn create_pipeline_layout(&self, _: &wgpu::PipelineLayoutDescriptor<'_>) -> DispatchPipelineLayout {
        DispatchPipelineLayout::custom(Layouts)
    }

    fn create_compute_pipeline(&self, desc: &wgpu::ComputePipelineDescriptor<'_>) -> DispatchComputePipeline {
        let made = self.pipeline(desc).with_context(|| format!("the CUDA pipeline {:?}", desc.label.unwrap_or("")));
        match self.0.check(made) {
            Some(p) => DispatchComputePipeline::custom(p),
            None => DispatchComputePipeline::custom(Broken),
        }
    }

    fn create_buffer(&self, desc: &wgpu::BufferDescriptor<'_>) -> DispatchBuffer {
        match Buf::new(self.0.clone(), desc) {
            Ok(b) => DispatchBuffer::custom(CudaBuffer(Arc::new(b))),
            Err(e) => {
                let source = format!("buffer {:?}: {e:#}", desc.label.unwrap_or(""));
                eprintln!("{source}");
                self.0.raise(wgpu::ErrorFilter::OutOfMemory, wgpu::Error::OutOfMemory { source: source.into() });
                // A scope caught it: the caller has its error; the buffer stays empty.
                let empty = wgpu::BufferDescriptor { size: 0, ..desc.clone() };
                DispatchBuffer::custom(CudaBuffer(Arc::new(Buf::new(self.0.clone(), &empty).expect("no memory at all"))))
            }
        }
    }

    fn create_query_set(&self, desc: &wgpu::QuerySetDescriptor<'_>) -> DispatchQuerySet {
        ensure_timestamps(desc);
        DispatchQuerySet::custom(Queries(Arc::new(QuerySet::new(self.0.clone(), desc.count).unwrap_or_else(|e| panic!("{e:#}")))))
    }

    fn create_command_encoder(&self, _: &wgpu::CommandEncoderDescriptor<'_>) -> DispatchCommandEncoder {
        DispatchCommandEncoder::custom(Encoder { shared: self.0.clone(), commands: Default::default() })
    }

    fn set_device_lost_callback(&self, _: BoxDeviceLostCallback) {}

    fn on_uncaptured_error(&self, handler: Arc<dyn wgpu::UncapturedErrorHandler>) {
        lock(&self.0.errors).handler = Some(handler);
    }

    fn push_error_scope(&self, filter: wgpu::ErrorFilter) -> u32 {
        let mut e = lock(&self.0.errors);
        let s = e.scopes.entry(std::thread::current().id()).or_default();
        s.push((filter, None));
        s.len() as u32 - 1
    }

    fn pop_error_scope(&self, index: u32) -> Pin<Box<dyn PopErrorScopeFuture>> {
        let caught = lock(&self.0.errors).scopes.get_mut(&std::thread::current().id()).and_then(|s| {
            let at = index as usize;
            (at < s.len()).then(|| s.remove(at).1).flatten()
        });
        Box::pin(std::future::ready(caught))
    }

    fn poll(&self, poll: wgpu::wgt::PollType<u64>) -> Result<wgpu::PollStatus, wgpu::PollError> {
        let (waited, r) = match poll {
            wgpu::wgt::PollType::Poll => (false, self.0.driver.poll()),
            // Waits as long as it takes: the driver has no wait with an end.
            wgpu::wgt::PollType::Wait { submission_index, .. } => (true, self.0.driver.wait(submission_index)),
        };
        match (self.0.ran(r), waited) {
            (Some(true), _) => Ok(wgpu::PollStatus::QueueEmpty),
            (Some(false), true) => Ok(wgpu::PollStatus::WaitSucceeded),
            (Some(false), false) => Ok(wgpu::PollStatus::Poll),
            (None, _) => Err(wgpu::PollError::Timeout),
        }
    }

    fn get_internal_counters(&self) -> wgpu::InternalCounters {
        Default::default()
    }
    fn generate_allocator_report(&self) -> Option<wgpu::AllocatorReport> {
        None
    }
    fn destroy(&self) {}
    unsafe fn start_graphics_debugger_capture(&self) {}
    unsafe fn stop_graphics_debugger_capture(&self) {}

    fn create_render_pipeline(&self, _: &wgpu::RenderPipelineDescriptor<'_>) -> DispatchRenderPipeline {
        only_computes("a render pipeline")
    }
    fn create_mesh_pipeline(&self, _: &wgpu::MeshPipelineDescriptor<'_>) -> DispatchRenderPipeline {
        only_computes("a mesh pipeline")
    }
    unsafe fn create_pipeline_cache(&self, _: &wgpu::PipelineCacheDescriptor<'_>) -> DispatchPipelineCache {
        only_computes("a pipeline cache")
    }
    fn create_texture(&self, _: &wgpu::TextureDescriptor<'_>) -> DispatchTexture {
        only_computes("a texture")
    }
    fn create_external_texture(&self, _: &wgpu::ExternalTextureDescriptor<'_>, _: &[&wgpu::TextureView]) -> DispatchExternalTexture {
        only_computes("a texture")
    }
    fn create_blas(&self, _: &wgpu::CreateBlasDescriptor<'_>, _: wgpu::BlasGeometrySizeDescriptors) -> (Option<u64>, DispatchBlas) {
        only_computes("ray tracing")
    }
    fn create_tlas(&self, _: &wgpu::CreateTlasDescriptor<'_>) -> DispatchTlas {
        only_computes("ray tracing")
    }
    fn create_sampler(&self, _: &wgpu::SamplerDescriptor<'_>) -> DispatchSampler {
        only_computes("a sampler")
    }
    fn create_render_bundle_encoder(&self, _: &wgpu::RenderBundleEncoderDescriptor<'_>) -> DispatchRenderBundleEncoder {
        only_computes("a render bundle")
    }
}

fn ensure_timestamps(desc: &wgpu::QuerySetDescriptor<'_>) {
    if !matches!(desc.ty, wgpu::QueryType::Timestamp) {
        only_computes("a query other than a timestamp");
    }
}

impl QueueInterface for Queue {
    fn write_buffer(&self, buffer: &DispatchBuffer, offset: u64, data: &[u8]) {
        let b = buf(buffer);
        if self.0.check(b.within("a write", offset, data.len() as u64).and_then(|()| {
            ensure!(b.writable(), "a write to {b:?}, made without COPY_DST");
            Ok(())
        })).is_some() {
            self.0.ran(self.0.driver.write(b.ptr() + offset, data));
        }
    }

    fn create_staging_buffer(&self, size: wgpu::BufferSize) -> Option<DispatchQueueWriteBuffer> {
        Some(DispatchQueueWriteBuffer::custom(Staging(vec![0; size.get() as usize].into())))
    }

    fn validate_write_buffer(&self, buffer: &DispatchBuffer, offset: u64, size: wgpu::BufferSize) -> Option<()> {
        self.0.check(buf(buffer).within("a write", offset, size.get()))
    }

    fn write_staging_buffer(&self, buffer: &DispatchBuffer, offset: u64, staging: &DispatchQueueWriteBuffer) {
        self.write_buffer(buffer, offset, &staging.as_custom::<Staging>().expect("this device's").0);
    }

    fn submit(&self, buffers: &mut dyn Iterator<Item = DispatchCommandBuffer>) -> u64 {
        let mut run = || -> Result<u64> {
            for b in &mut *buffers {
                for c in &b.as_custom::<Recorded>().expect("commands of this CUDA device").0 {
                    c.run(&self.0.driver)?;
                }
            }
            self.0.driver.submitted()
        };
        // Finished work's buffers go back as new work comes in.
        let r = run().and_then(|n| self.0.driver.poll().map(|_| n));
        self.0.ran(r).unwrap_or(0)
    }

    fn get_timestamp_period(&self) -> f32 {
        1.0
    }

    fn on_submitted_work_done(&self, callback: BoxSubmittedWorkDoneCallback) {
        self.0.driver.when_done(callback);
    }

    fn write_texture(&self, _: wgpu::TexelCopyTextureInfo<'_>, _: &[u8], _: wgpu::TexelCopyBufferLayout, _: wgpu::Extent3d) {
        only_computes("a texture")
    }
    fn compact_blas(&self, _: &DispatchBlas) -> (Option<u64>, DispatchBlas) {
        only_computes("ray tracing")
    }
    fn present(&self, _: &DispatchSurfaceOutputDetail) {
        only_computes("a surface")
    }
}
