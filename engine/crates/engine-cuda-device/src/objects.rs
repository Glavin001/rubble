//! Buffers, bind groups, pipelines and recorded commands.

use crate::driver::{lock, Driver, Grid, Kernel, Memory, Ptr, Raw};
use crate::Shared;
use anyhow::{ensure, Result};
use cudarc::driver::sys;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use wgpu::custom::*;

pub struct Buf {
    shared: Arc<Shared>,
    memory: Option<Memory>,
    pub size: u64,
    usage: wgpu::BufferUsages,
    label: String,
    /// The host's side of a device buffer made mapped, until `unmap` sends it.
    staged: Mutex<Option<Box<[u8]>>>,
}

#[derive(Clone, Debug)]
pub struct CudaBuffer(pub Arc<Buf>);

impl std::fmt::Debug for Buf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({} bytes)", self.label, self.size)
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        if let Some(m) = self.memory.take() {
            self.shared.driver.free(m);
        }
    }
}

impl Buf {
    pub fn new(shared: Arc<Shared>, desc: &wgpu::BufferDescriptor<'_>) -> Result<Buf> {
        let host = desc.usage.intersects(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::MAP_WRITE);
        let memory = shared.driver.alloc((desc.size.max(4) as usize).next_multiple_of(16), host)?;
        let staged = (desc.mapped_at_creation && !host).then(|| vec![0; desc.size as usize].into_boxed_slice());
        Ok(Buf { shared, memory: Some(memory), size: desc.size, usage: desc.usage, label: desc.label.unwrap_or("a buffer").into(), staged: Mutex::new(staged) })
    }

    pub fn ptr(&self) -> Ptr {
        match self.memory.as_ref().expect("alive") {
            Memory::Device(p) => *p,
            Memory::Host(p) => p.0 as Ptr,
        }
    }

    fn host(&self) -> Option<*mut u8> {
        match self.memory.as_ref().expect("alive") {
            Memory::Device(_) => None,
            Memory::Host(p) => Some(p.0 as *mut u8),
        }
    }

    pub fn within(&self, what: &str, at: u64, bytes: u64) -> Result<()> {
        ensure!(at.checked_add(bytes).is_some_and(|e| e <= self.size), "{what}: {bytes} bytes at {at} of {self:?}");
        Ok(())
    }
}

pub fn buf(b: &DispatchBuffer) -> &Arc<Buf> {
    &b.as_custom::<CudaBuffer>().expect("a buffer of this CUDA device").0
}

impl BufferInterface for CudaBuffer {
    fn map_async(&self, _: wgpu::MapMode, _: Range<u64>, callback: BufferMapCallback) {
        let mappable = self.0.host().is_some();
        if !mappable {
            self.0.shared.invalid(format!("{:?} is mapped, but was made without MAP_READ or MAP_WRITE", self.0));
        }
        self.0.shared.driver.when_done(Box::new(move || callback(mappable.then_some(()).ok_or(wgpu::BufferAsyncError))));
    }

    fn get_mapped_range(&self, r: Range<u64>) -> Result<DispatchBufferMappedRange, wgpu::MapRangeError> {
        self.0.within("a mapped range", r.start, r.end - r.start).unwrap_or_else(|e| panic!("{e}"));
        let base = self.0.host().unwrap_or_else(|| lock(&self.0.staged).as_mut().unwrap_or_else(|| panic!("{:?} is not mapped", self.0)).as_mut_ptr());
        // SAFETY: in bounds; the buffer (kept by the range) owns the memory until `unmap`.
        let at = unsafe { base.add(r.start as usize) };
        Ok(DispatchBufferMappedRange::custom(Mapped { at: Raw(at), len: (r.end - r.start) as usize, _keep: self.0.clone() }))
    }

    fn unmap(&self) {
        if let Some(data) = lock(&self.0.staged).take() {
            self.0.shared.check(self.0.shared.driver.write(self.0.ptr(), &data));
        }
    }

    /// The memory goes back when the last use is dropped.
    fn destroy(&self) {}
}

#[derive(Debug)]
struct Mapped {
    at: Raw<*mut u8>,
    len: usize,
    _keep: Arc<Buf>,
}

impl BufferMappedRangeInterface for Mapped {
    fn len(&self) -> usize {
        self.len
    }
    unsafe fn read_slice(&self) -> &[u8] {
        std::slice::from_raw_parts(self.at.0, self.len)
    }
    unsafe fn write_slice(&mut self) -> wgpu::WriteOnly<'_, [u8]> {
        wgpu::WriteOnly::from_mut(std::slice::from_raw_parts_mut(self.at.0, self.len))
    }
}

#[derive(Debug)]
pub struct Staging(pub Box<[u8]>);

impl QueueWriteBufferInterface for Staging {
    fn len(&self) -> usize {
        self.0.len()
    }
    unsafe fn write_slice(&mut self) -> wgpu::WriteOnly<'_, [u8]> {
        wgpu::WriteOnly::from_mut(&mut self.0)
    }
}

/// A shader module: which kernels (its label), and its WGSL's names for the bindings.
#[derive(Debug)]
pub struct Module {
    pub name: String,
    pub bindings: Arc<Vec<(String, u32, u32)>>,
}

impl ShaderModuleInterface for Module {
    fn get_compilation_info(&self) -> std::pin::Pin<Box<dyn ShaderCompilationInfoFuture>> {
        Box::pin(std::future::ready(wgpu::CompilationInfo { messages: Vec::new() }))
    }
}

/// The bindings a layout holds: number, and whether an offset is given at dispatch.
#[derive(Clone, Debug)]
pub struct Layout(pub Arc<Vec<(u32, bool)>>);
impl BindGroupLayoutInterface for Layout {}

#[derive(Debug)]
pub struct Layouts;
impl PipelineLayoutInterface for Layouts {}

#[derive(Debug)]
pub struct Bound {
    binding: u32,
    /// Its place among the group's dynamic offsets.
    dynamic: Option<usize>,
    at: u64,
    size: u64,
    buf: Arc<Buf>,
}

#[derive(Clone, Debug)]
pub struct Group(pub Arc<Vec<Bound>>);
impl BindGroupInterface for Group {}

impl Group {
    pub fn new(desc: &wgpu::BindGroupDescriptor<'_>) -> Result<Group> {
        let layout = &desc.layout.as_custom::<Layout>().expect("a layout of this CUDA device").0;
        let mut dynamic: Vec<u32> = layout.iter().filter(|b| b.1).map(|b| b.0).collect();
        dynamic.sort_unstable();
        let mut bound = Vec::new();
        for e in desc.entries {
            ensure!(layout.iter().any(|b| b.0 == e.binding), "bind group {:?}: binding {} is not in its layout", desc.label, e.binding);
            let wgpu::BindingResource::Buffer(b) = &e.resource else { anyhow::bail!("bind group {:?}: binding {} is not a buffer (this device only computes)", desc.label, e.binding) };
            let buf = &b.buffer.as_custom::<CudaBuffer>().expect("a buffer of this CUDA device").0;
            let size = b.size.map_or(buf.size.saturating_sub(b.offset), |s| s.get());
            buf.within(&format!("binding {} of {:?}", e.binding, desc.label), b.offset, size)?;
            bound.push(Bound { binding: e.binding, dynamic: dynamic.iter().position(|&d| d == e.binding), at: b.offset, size, buf: buf.clone() });
        }
        ensure!(bound.len() == layout.len(), "bind group {:?}: {} of {} bindings given", desc.label, bound.len(), layout.len());
        Ok(Group(Arc::new(bound)))
    }
}

/// A kernel and where its globals come from.
#[derive(Clone, Debug)]
pub struct Pipeline {
    pub kernel: Arc<Kernel>,
    /// `(offset, bytes, group, binding, name)` of each global.
    pub slots: Arc<Vec<(usize, usize, u32, u32, String)>>,
    /// The groups' bindings, for a pipeline made without a layout.
    pub groups: Arc<Vec<Vec<(u32, bool)>>>,
}

impl ComputePipelineInterface for Pipeline {
    fn get_bind_group_layout(&self, index: u32) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(Layout(Arc::new(self.groups.get(index as usize).cloned().unwrap_or_default())))
    }
}

/// A moment on the stream and its time on the device's clock (nanoseconds). The driver only
/// counts between two events, in 32-bit milliseconds: every time is counted from a recent one,
/// so that a long run's stay exact, and all of them from the device's first, so that two query
/// sets' compare (a frame's end with the next one's start).
#[derive(Debug)]
pub struct Moment {
    event: Raw<sys::CUevent>,
    ns: f64,
}

impl Shared {
    /// This moment. Waits for the stream: the driver has a time once it is reached.
    fn moment(&self) -> Result<Arc<Moment>> {
        let mut event = None;
        self.driver.stamp(&mut event)?;
        self.driver.sync()?;
        let event = event.expect("stamped");
        let mut last = lock(&self.clock);
        let ns = last.as_ref().map_or(Ok(0.0), |l| Ok::<_, anyhow::Error>(l.ns + self.driver.between(l.event, event)?))?;
        let now = Arc::new(Moment { event, ns });
        if let Some(l) = last.replace(now.clone()) {
            self.forget(l);
        }
        Ok(now)
    }

    fn forget(&self, m: Arc<Moment>) {
        if let Some(m) = Arc::into_inner(m) {
            self.driver.drop_event(m.event);
        }
    }
}

pub struct QuerySet {
    driver: Arc<Shared>,
    /// The events, and the moment before all of them that their times are counted from.
    inner: Mutex<(Vec<Option<Raw<sys::CUevent>>>, Option<Arc<Moment>>)>,
}

#[derive(Clone, Debug)]
pub struct Queries(pub Arc<QuerySet>);

impl std::fmt::Debug for QuerySet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "timestamps")
    }
}

impl Drop for QuerySet {
    fn drop(&mut self) {
        let mut q = lock(&self.inner);
        q.0.iter().flatten().for_each(|&e| self.driver.driver.drop_event(e));
        if let Some(m) = q.1.take() {
            self.driver.forget(m);
        }
    }
}

impl QuerySet {
    pub fn new(shared: Arc<Shared>, count: u32) -> Result<QuerySet> {
        let start = shared.moment()?;
        Ok(QuerySet { driver: shared, inner: Mutex::new((vec![None; count as usize], Some(start))) })
    }

    /// The times of `queries` in nanoseconds (WebGPU's 0 for one never written). Waits for the
    /// stream: only a caller that measures resolves timestamps.
    fn times(&self, queries: Range<u32>) -> Result<Vec<u64>> {
        self.driver.driver.sync()?;
        let mut q = lock(&self.inner);
        let start = q.1.clone().expect("made with the set");
        let out = queries
            .map(|i| q.0[i as usize].map_or(Ok(0), |e| Ok((start.ns + self.driver.driver.between(start.event, e)?) as u64)))
            .collect::<Result<_>>()?;
        q.1 = Some(self.driver.moment()?);
        self.driver.forget(start);
        Ok(out)
    }
}

impl QuerySetInterface for Queries {
    fn destroy(&self) {}
}

fn queries(q: &DispatchQuerySet) -> Arc<QuerySet> {
    q.as_custom::<Queries>().expect("a query set of this CUDA device").0.clone()
}

#[derive(Debug)]
pub enum Command {
    Copy { from: Arc<Buf>, from_at: u64, to: Arc<Buf>, to_at: u64, bytes: u64 },
    Clear { buf: Arc<Buf>, at: u64, bytes: u64 },
    /// `counts`: the buffer an indirect grid points into.
    Launch { kernel: Arc<Kernel>, bank: Box<[u8]>, grid: Grid, _counts: Option<Arc<Buf>>, _groups: Vec<Option<Group>> },
    Stamp { set: Arc<QuerySet>, query: u32 },
    Resolve { set: Arc<QuerySet>, queries: Range<u32>, to: Arc<Buf>, at: u64 },
}

impl Command {
    pub fn run(&self, d: &Driver) -> Result<()> {
        match self {
            Command::Copy { from, from_at, to, to_at, bytes } => d.copy(to.ptr() + to_at, from.ptr() + from_at, *bytes as usize),
            Command::Clear { buf, at, bytes } => d.clear(buf.ptr() + at, *bytes as usize),
            Command::Launch { kernel, bank, grid, .. } => d.launch(kernel, bank, grid),
            Command::Stamp { set, query } => d.stamp(&mut lock(&set.inner).0[*query as usize]),
            Command::Resolve { set, queries, to, at } => {
                let bytes: Vec<u8> = set.times(queries.clone())?.iter().flat_map(|t| t.to_le_bytes()).collect();
                d.write(to.ptr() + at, &bytes)
            }
        }
    }
}

type Commands = Arc<Mutex<Vec<Command>>>;

#[derive(Debug)]
pub struct Encoder {
    pub shared: Arc<Shared>,
    pub commands: Commands,
}

#[derive(Debug)]
pub struct Recorded(pub Vec<Command>);
impl CommandBufferInterface for Recorded {}

impl Encoder {
    fn push(&self, c: Command) {
        lock(&self.commands).push(c);
    }
}

impl CommandEncoderInterface for Encoder {
    fn copy_buffer_to_buffer(&self, source: &DispatchBuffer, from_at: u64, destination: &DispatchBuffer, to_at: u64, size: Option<u64>) {
        let (from, to) = (buf(source).clone(), buf(destination).clone());
        let bytes = size.unwrap_or(from.size.saturating_sub(from_at));
        if self.shared.check(from.within("a copy's source", from_at, bytes).and(to.within("a copy's destination", to_at, bytes))).is_some() {
            self.push(Command::Copy { from, from_at, to, to_at, bytes });
        }
    }

    fn clear_buffer(&self, buffer: &DispatchBuffer, at: u64, size: Option<u64>) {
        let buf = buf(buffer).clone();
        let bytes = size.unwrap_or(buf.size.saturating_sub(at));
        if self.shared.check(buf.within("a clear", at, bytes)).is_some() && bytes > 0 {
            self.push(Command::Clear { buf, at, bytes });
        }
    }

    fn begin_compute_pass(&self, desc: &wgpu::ComputePassDescriptor<'_>) -> DispatchComputePass {
        let mut end = None;
        if let Some(t) = &desc.timestamp_writes {
            let set = t.query_set.as_custom::<Queries>().expect("a query set of this CUDA device").0.clone();
            if let Some(query) = t.beginning_of_pass_write_index {
                self.push(Command::Stamp { set: set.clone(), query });
            }
            end = t.end_of_pass_write_index.map(|query| (set, query));
        }
        DispatchComputePass::custom(Pass { shared: self.shared.clone(), commands: self.commands.clone(), pipeline: None, groups: Vec::new(), end })
    }

    fn finish(&mut self) -> DispatchCommandBuffer {
        DispatchCommandBuffer::custom(Recorded(std::mem::take(&mut *lock(&self.commands))))
    }

    fn write_timestamp(&self, q: &DispatchQuerySet, query: u32) {
        self.push(Command::Stamp { set: queries(q), query });
    }

    fn resolve_query_set(&self, q: &DispatchQuerySet, first: u32, count: u32, destination: &DispatchBuffer, at: u64) {
        let to = buf(destination).clone();
        if self.shared.check(to.within("a query resolve", at, count as u64 * 8)).is_some() {
            self.push(Command::Resolve { set: queries(q), queries: first..first + count, to, at });
        }
    }

    fn insert_debug_marker(&self, _: &str) {}
    fn push_debug_group(&self, _: &str) {}
    fn pop_debug_group(&self) {}

    /// The stream orders everything.
    fn transition_resources<'a>(&mut self, _: &mut dyn Iterator<Item = wgpu::wgt::BufferTransition<&'a DispatchBuffer>>, _: &mut dyn Iterator<Item = wgpu::wgt::TextureTransition<&'a DispatchTexture>>) {}

    fn copy_buffer_to_texture(&self, _: wgpu::TexelCopyBufferInfo<'_>, _: wgpu::TexelCopyTextureInfo<'_>, _: wgpu::Extent3d) {
        crate::only_computes("a texture copy")
    }
    fn copy_texture_to_buffer(&self, _: wgpu::TexelCopyTextureInfo<'_>, _: wgpu::TexelCopyBufferInfo<'_>, _: wgpu::Extent3d) {
        crate::only_computes("a texture copy")
    }
    fn copy_texture_to_texture(&self, _: wgpu::TexelCopyTextureInfo<'_>, _: wgpu::TexelCopyTextureInfo<'_>, _: wgpu::Extent3d) {
        crate::only_computes("a texture copy")
    }
    fn begin_render_pass(&self, _: &wgpu::RenderPassDescriptor<'_>) -> DispatchRenderPass {
        crate::only_computes("a render pass")
    }
    fn clear_texture(&self, _: &DispatchTexture, _: &wgpu::ImageSubresourceRange) {
        crate::only_computes("a texture")
    }
    fn mark_acceleration_structures_built<'a>(&self, _: &mut dyn Iterator<Item = &'a wgpu::Blas>, _: &mut dyn Iterator<Item = &'a wgpu::Tlas>) {
        crate::only_computes("ray tracing")
    }
    fn build_acceleration_structures<'a>(&self, _: &mut dyn Iterator<Item = &'a wgpu::BlasBuildEntry<'a>>, _: &mut dyn Iterator<Item = &'a wgpu::Tlas>) {
        crate::only_computes("ray tracing")
    }
}

#[derive(Debug)]
struct Pass {
    shared: Arc<Shared>,
    commands: Commands,
    pipeline: Option<Pipeline>,
    groups: Vec<Option<(Group, Vec<u32>)>>,
    /// The timestamp at its end.
    end: Option<(Arc<QuerySet>, u32)>,
}

impl Drop for Pass {
    fn drop(&mut self) {
        if let Some((set, query)) = self.end.take() {
            lock(&self.commands).push(Command::Stamp { set, query });
        }
    }
}

impl Pass {
    /// The pipeline's globals filled from the groups set: a pointer each, and where the
    /// kernel takes one the count of its words (no kernel reads it).
    fn bank(&self) -> Result<(Arc<Kernel>, Box<[u8]>)> {
        let Some(p) = &self.pipeline else { anyhow::bail!("a dispatch without a pipeline") };
        let mut bank = vec![0u8; p.kernel.globals_bytes].into_boxed_slice();
        for (offset, bytes, group, binding, name) in p.slots.iter() {
            let found = self.groups.get(*group as usize).and_then(Option::as_ref).and_then(|(g, offsets)| g.0.iter().find(|b| b.binding == *binding).map(|b| (b, offsets)));
            let Some((b, offsets)) = found else { anyhow::bail!("{}: nothing bound at group {group} binding {binding} ({name})", p.kernel.name) };
            let more = match b.dynamic {
                Some(i) => *offsets.get(i).ok_or_else(|| anyhow::anyhow!("{}: no dynamic offset for {name}", p.kernel.name))? as u64,
                None => 0,
            };
            b.buf.within(name, b.at + more, b.size)?;
            bank[*offset..offset + 8].copy_from_slice(&(b.buf.ptr() + b.at + more).to_le_bytes());
            if *bytes == 16 {
                bank[offset + 8..offset + 16].copy_from_slice(&(b.size / 4).to_le_bytes());
            }
        }
        Ok((p.kernel.clone(), bank))
    }

    fn launch(&self, grid: Grid, counts: Option<Arc<Buf>>) {
        if let Some((kernel, bank)) = self.shared.check(self.bank()) {
            let groups = self.groups.iter().map(|g| g.as_ref().map(|g| g.0.clone())).collect();
            lock(&self.commands).push(Command::Launch { kernel, bank, grid, _counts: counts, _groups: groups });
        }
    }
}

impl ComputePassInterface for Pass {
    fn set_pipeline(&mut self, pipeline: &DispatchComputePipeline) {
        // A pipeline that failed was reported where it was made.
        self.pipeline = pipeline.as_custom::<Pipeline>().cloned();
    }

    fn set_bind_group(&mut self, index: u32, group: Option<&DispatchBindGroup>, offsets: &[u32]) {
        let index = index as usize;
        self.groups.resize(self.groups.len().max(index + 1), None);
        self.groups[index] = group.and_then(|g| g.as_custom::<Group>()).map(|g| (g.clone(), offsets.to_vec()));
    }

    fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        if x.max(y).max(z) > MAX_GROUPS {
            self.shared.check::<()>(Err(anyhow::anyhow!("a dispatch of {x} x {y} x {z} workgroups: at most {MAX_GROUPS} each way")));
        } else if x > 0 && y > 0 && z > 0 {
            self.launch(Grid::Groups([x, y, z]), None);
        }
    }

    fn dispatch_workgroups_indirect(&mut self, b: &DispatchBuffer, at: u64) {
        let b = buf(b);
        if self.shared.check(b.within("indirect counts", at, 12)).is_some() {
            self.launch(Grid::Counts(b.ptr() + at), Some(b.clone()));
        }
    }

    fn write_timestamp(&mut self, q: &DispatchQuerySet, query: u32) {
        lock(&self.commands).push(Command::Stamp { set: queries(q), query });
    }

    fn set_immediates(&mut self, _: u32, _: &[u8]) {
        crate::only_computes("immediates")
    }
    fn begin_pipeline_statistics_query(&mut self, _: &DispatchQuerySet, _: u32) {
        crate::only_computes("pipeline statistics")
    }
    fn end_pipeline_statistics_query(&mut self) {}
    fn insert_debug_marker(&mut self, _: &str) {}
    fn push_debug_group(&mut self, _: &str) {}
    fn pop_debug_group(&mut self) {}
    fn transition_resources<'a>(&mut self, _: &mut dyn Iterator<Item = wgpu::wgt::BufferTransition<&'a DispatchBuffer>>, _: &mut dyn Iterator<Item = wgpu::wgt::TextureTransition<&'a DispatchTextureView>>) {}
}

/// WebGPU's `maxComputeWorkgroupsPerDimension`. Counts a kernel wrote that are past it run
/// nothing, there and here (`build.rs`, and `driver.rs` when the host reads them).
pub const MAX_GROUPS: u32 = 65535;

impl Buf {
    pub fn writable(&self) -> bool {
        self.usage.contains(wgpu::BufferUsages::COPY_DST)
    }
}
