//! Reads that resolve later (a GPU copy and `mapAsync`), never waiting in place.

use crate::WebWorld;
use wasm_bindgen::prelude::*;

/// Floats per body in [`WebWorld::read_bodies`].
pub const BODY_READ_STRIDE: usize = 14;

#[wasm_bindgen]
impl WebWorld {
    /// The GPU state of body slots `slots` as the queue leaves it, resolved once
    /// the copy is mapped: per slot [`BODY_READ_STRIDE`] floats, the solver-frame
    /// (centre of mass) position xyz, rotation xyzw, linear velocity xyz,
    /// angular velocity xyz and 1 if awake. For checks and occasional reads; the
    /// per-frame path is [`WebWorld::poll`]. The copy is submitted before this
    /// returns (the state after the work submitted so far, not a step taken next
    /// in the same task); only the mapping is awaited.
    #[wasm_bindgen(js_name = readBodies)]
    pub fn read_bodies(&self, slots: Vec<u32>) -> js_sys::Promise {
        let device = self.world.device();
        let source = self.world.sim().body_buffer();
        let record = std::mem::size_of::<engine_schema::BodyState>() as u64;
        let n = slots.len().max(1) as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readBodies"),
            size: n * record,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        for (k, &s) in slots.iter().enumerate() {
            enc.copy_buffer_to_buffer(
                source,
                u64::from(s) * record,
                &staging,
                k as u64 * record,
                record,
            );
        }
        self.world.queue().submit([enc.finish()]);
        wasm_bindgen_futures::future_to_promise(async move {
            let (tx, rx) = futures_channel::oneshot::channel();
            staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            rx.await
                .map_err(|_| crate::err("readBodies: map dropped"))?
                .map_err(|e| crate::err(format!("readBodies: {e}")))?;
            let mut out = Vec::with_capacity(slots.len() * BODY_READ_STRIDE);
            {
                let data = staging.slice(..).get_mapped_range().expect("mapped");
                for k in 0..slots.len() {
                    let b: engine_schema::BodyState =
                        bytemuck::pod_read_unaligned(&data[k * record as usize..][..record as usize]);
                    out.extend_from_slice(&b.position);
                    out.extend_from_slice(&b.orientation);
                    out.extend_from_slice(&b.linear_vel);
                    out.extend_from_slice(&b.angular_vel);
                    let asleep = b.flags & engine_schema::BodyFlags::Sleeping as u32 != 0;
                    out.push(if asleep { 0.0 } else { 1.0 });
                }
            }
            staging.unmap();
            Ok(js_sys::Float32Array::from(out.as_slice()).into())
        })
    }
}

#[wasm_bindgen]
impl WebWorld {
    /// The GPU state of `bodies` as the queue leaves it (after the work submitted so far),
    /// resolved once the copy is mapped: per body its **body origin** pose (as
    /// `bodyTransform`, `createBody` and a frame's moves give it), the velocities of its
    /// centre of mass, and whether it is awake. Never waits in place. For checks, picking
    /// and occasional reads; the per-frame path is [`WebWorld::poll`].
    #[wasm_bindgen(js_name = readBodyStates, unchecked_return_type = "Promise<BodyStateRead[]>")]
    pub fn read_body_states(
        &self,
        #[wasm_bindgen(unchecked_param_type = "BodyId[]")] bodies: Vec<f64>,
    ) -> Result<js_sys::Promise, JsValue> {
        let mut centers = Vec::with_capacity(bodies.len());
        for b in &bodies {
            let id = rubble::BodyId::from_bits(crate::api::bits(*b));
            centers.push((id.index(), crate::api::res(self.world.body_pose_offset(id))?));
        }
        let device = self.world.device();
        let source = self.world.sim().body_buffer();
        let record = std::mem::size_of::<engine_schema::BodyState>() as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readBodyStates"),
            size: (centers.len().max(1) as u64) * record,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        for (k, (slot, _)) in centers.iter().enumerate() {
            enc.copy_buffer_to_buffer(source, u64::from(*slot) * record, &staging, k as u64 * record, record);
        }
        self.world.queue().submit([enc.finish()]);
        Ok(wasm_bindgen_futures::future_to_promise(async move {
            map_read(&staging).await?;
            let mut out = Vec::with_capacity(centers.len());
            {
                let data = staging.slice(..).get_mapped_range().expect("mapped");
                for (k, (_, offset)) in centers.iter().enumerate() {
                    let b: engine_schema::BodyState =
                        bytemuck::pod_read_unaligned(&data[k * record as usize..][..record as usize]);
                    // The record is the solver's pose (centre of mass and its axes); the
                    // origin is record × offset (`World::body_pose_offset`).
                    let q = glam::Quat::from_array(b.orientation);
                    let origin = glam::Vec3::from(b.position) + q * glam::Vec3::from(offset.position);
                    let rotation = (q * glam::Quat::from_array(offset.rotation)).normalize();
                    out.push(rubble::BodyStateRead {
                        transform: rubble::Transform::new(origin.to_array(), rotation.to_array()),
                        linear_velocity: b.linear_vel,
                        angular_velocity: b.angular_vel,
                        awake: b.flags & engine_schema::BodyFlags::Sleeping as u32 == 0,
                    });
                }
            }
            staging.unmap();
            crate::api::to_js(&out)
        }))
    }
}

/// Map a MAP_READ buffer whose copy is submitted, awaited (never blocking).
pub(crate) async fn map_read(buffer: &wgpu::Buffer) -> Result<(), JsValue> {
    let (tx, rx) = futures_channel::oneshot::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    rx.await
        .map_err(|_| crate::err("map dropped"))?
        .map_err(|e| crate::err(format!("map: {e}")))
}

/// Copies of `(buffer, byte offset, byte size)` ranges, back to back, resolved
/// once mapped as one `Uint32Array` (sizes are multiples of 4).
pub(crate) fn read_ranges(world: &rubble::World, ranges: Vec<(wgpu::Buffer, u64, u64)>) -> js_sys::Promise {
    read_ranges_with(world, ranges, |words| Ok(js_sys::Uint32Array::from(words.as_slice()).into()))
}

/// [`read_ranges`], the words handed to `decode` once mapped; resolves to what
/// it returns.
pub(crate) fn read_ranges_with(
    world: &rubble::World,
    ranges: Vec<(wgpu::Buffer, u64, u64)>,
    decode: impl FnOnce(Vec<u32>) -> Result<JsValue, JsValue> + 'static,
) -> js_sys::Promise {
    read_ranges_on(world.device().clone(), world.queue().clone(), ranges, decode)
}

/// [`read_ranges_with`] on any device and queue (the explicit solver's buffers).
///
/// The copy is submitted before this returns, so the read holds the state after
/// exactly the work submitted so far (a frame submitted next, in the same task,
/// is not in it); only the mapping is awaited.
pub(crate) fn read_ranges_on(
    device: wgpu::Device,
    queue: wgpu::Queue,
    ranges: Vec<(wgpu::Buffer, u64, u64)>,
    decode: impl FnOnce(Vec<u32>) -> Result<JsValue, JsValue> + 'static,
) -> js_sys::Promise {
    let total: u64 = ranges.iter().map(|r| r.2).sum();
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readRanges"),
        size: total.max(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    let mut at = 0;
    for (b, offset, size) in &ranges {
        if *size > 0 {
            enc.copy_buffer_to_buffer(b, *offset, &staging, at, *size);
        }
        at += size;
    }
    queue.submit([enc.finish()]);
    wasm_bindgen_futures::future_to_promise(async move {
        let (tx, rx) = futures_channel::oneshot::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        rx.await
            .map_err(|_| crate::err("read: map dropped"))?
            .map_err(|e| crate::err(format!("read: {e}")))?;
        let words: Vec<u32> = {
            let data = staging.slice(..).get_mapped_range().expect("mapped");
            bytemuck::pod_collect_to_vec(&data[..total as usize])
        };
        staging.unmap();
        decode(words)
    })
}
