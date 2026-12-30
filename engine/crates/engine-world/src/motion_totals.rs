//! What the moving bodies add up to after each step, measured where they are
//! (`slang/kernels/motion_totals.slang`): the momentum and energy a hit is checked against,
//! without reading every body back.

use super::*;

/// Every moving body together after a step ([`World::set_motion_totals`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MotionTotals {
    /// Bodies counted: those with a finite mass (kg), asleep or awake.
    pub bodies: u32,
    pub mass: f32,
    /// Σ m v (kg m/s).
    pub momentum: [f32; 3],
    /// ½ Σ (m v² + ω·Iω) (J).
    pub kinetic_energy: f32,
    /// The largest |v| (m/s).
    pub fastest: f32,
}

/// A record of `gTotals`: momentum, mass, kinetic energy, fastest, bodies, padding.
const RECORD: u64 = 32;
const FAN_IN: u32 = 64;

impl MotionTotals {
    pub(crate) fn read(bytes: &[u8]) -> Self {
        let f: [f32; 8] = bytemuck::pod_read_unaligned(&bytes[..RECORD as usize]);
        Self { momentum: [f[0], f[1], f[2]], mass: f[3], kinetic_energy: f[4], fastest: f[5], bodies: f[6].to_bits() }
    }
}

/// The levels of the sum over `count` bodies: `[count, from, to, bodies]` each (the kernel's
/// `Level`). The last one leaves the whole's totals in record 0.
fn levels(count: u32) -> Vec<[u32; 4]> {
    let mut out = Vec::new();
    let (mut n, mut from, mut next) = (count, 0, 1);
    loop {
        let sums = n.div_ceil(FAN_IN).max(1);
        let to = if sums == 1 { 0 } else { next };
        out.push([n, from, to, u32::from(out.is_empty())]);
        if sums == 1 {
            return out;
        }
        (n, from, next) = (sums, to, next + sums);
    }
}

pub(crate) struct Totaller {
    totals: wgpu::Buffer,
    /// A level's parameters and its bindings, for the most bodies the world holds.
    levels: Vec<(wgpu::Buffer, wgpu::BindGroup)>,
    pipeline: wgpu::ComputePipeline,
}

impl Totaller {
    fn new(sim: &WgpuSim) -> Self {
        let device = sim.device();
        let pipeline = engine_webgpu::module("motion_totals").pipeline(device, "motion_totals");
        let most = levels(sim.capacity().max_bodies);
        let records: u32 = 1 + most.iter().map(|l| l[0].div_ceil(FAN_IN)).sum::<u32>();
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let totals = buffer("motion totals", u64::from(records) * RECORD, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let levels = most
            .iter()
            .map(|_| {
                let params = buffer("motion totals level", 16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("motion totals"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: sim.body_buffer().as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: totals.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: params.as_entire_binding() },
                    ],
                });
                (params, group)
            })
            .collect();
        Self { totals, levels, pipeline }
    }

    /// Adds up the bodies as they are at this point of `enc`; the copy that reads it back.
    pub fn encode(&self, sim: &WgpuSim, enc: &mut wgpu::CommandEncoder) -> readback::Extra<'_, Extra> {
        for (level, (params, group)) in levels(sim.body_count()).iter().zip(&self.levels) {
            sim.queue().write_buffer(params, 0, bytemuck::cast_slice(level));
            // (A pass each: a level reads what the one below wrote.)
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("motion_totals"), timestamp_writes: None });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(level[0].div_ceil(FAN_IN * 64).max(1), 1, 1);
        }
        readback::Extra { kind: Extra::MotionTotals, buffer: &self.totals, offset: 0, size: RECORD }
    }
}

impl World {
    /// From the next step on, each frame of a step that ran carries `Frame::motion_totals`:
    /// the mass, momentum and kinetic energy of every body that can move, added up on the GPU.
    pub fn set_motion_totals(&mut self, on: bool) {
        match on {
            false => self.motion_totals = None,
            true if self.motion_totals.is_none() => self.motion_totals = Some(Totaller::new(&self.sim)),
            true => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::levels;

    #[test]
    fn every_level_reads_what_the_one_below_wrote() {
        for n in [0, 1, 64, 65, 4096, 4097, 262_144, 262_145, 1_000_000] {
            let l = levels(n);
            assert_eq!((l[0][0], l[0][3]), (n, 1));
            assert_eq!(l.last().unwrap()[2], 0, "{n}: the whole's totals are record 0");
            for w in l.windows(2) {
                assert_eq!(w[1][0], w[0][0].div_ceil(64), "{n}");
                assert_eq!(w[1][1], w[0][2], "{n}");
                assert!(w[1][2] == 0 || w[1][2] >= w[0][2] + w[1][0], "{n}: levels overlap");
            }
        }
    }
}
