//! The GPU fracture's change log (`shaders/fracture_log.slang`): each frame that broke a bond
//! appends what changed (broken bonds, chunks that changed body, body slots whose frame
//! changed), stamped with its step, to a ring the host acknowledges. A host reads it instead of
//! every chunk's body, bond and frame; entries wait until acknowledged, so one that skipped
//! frames' readbacks still finds every change in step order, and an overflow (more unread
//! changes than a section holds) is flagged for one full read.

use crate::fracture::{Base, FractureTables, FrameRecord};
use crate::gpu::{Binding, Gpu, Kernel};
use crate::shaders;

// The log's parameters, buffers and binding slots as data live in stress-layout
// (`fracture_log_setup`); this host makes, binds and dispatches them.
use stress_layout::fracture_setup::NONE;
use stress_layout::fracture_log_setup::{self as setup, Bind, Buffer, LogParams, BOND_WORDS, CHUNK_WORDS, FRAME_WORDS, HEADER};

/// The log module's binding slots (`stress_layout::fracture_log_setup::BINDINGS`).
const BINDINGS: [Binding; 5] = {
    let mut out = [Binding::Uniform; 5];
    let mut i = 0;
    while i < 5 {
        out[i] = match setup::BINDINGS[i].access() {
            stress_layout::fracture_setup::Access::Uniform => Binding::Uniform,
            stress_layout::fracture_setup::Access::Read => Binding::Storage,
            stress_layout::fracture_setup::Access::ReadWrite => Binding::StorageRw,
        };
        i += 1;
    }
    out
};

/// How far a host has read each section (bonds, chunks, frames): entry counts since the start.
pub type LogCursor = [u32; 3];

/// The changes in a log copy since a cursor, in step order (within a step, by index).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LogEntries {
    /// (bond, step).
    pub bonds: Vec<(u32, u32)>,
    /// (chunk, new body, step).
    pub chunks: Vec<(u32, u32, u32)>,
    /// (body slot, step, frame).
    pub frames: Vec<(u32, u32, crate::fracture::FrameRecord)>,
    /// Some entries were not kept: read the state in full.
    pub overflow: bool,
    /// Where these end (the cursor to acknowledge).
    pub cursor: LogCursor,
}

pub struct FractureLog {
    params: LogParams,
    params_buf: wgpu::Buffer,
    track: wgpu::Buffer,
    pub buffer: wgpu::Buffer,
    kernels: [Kernel; 3],
    bind: wgpu::BindGroup,
    /// The cursor last acknowledged: an unchanged one is not written again.
    acked: std::sync::Mutex<Option<LogCursor>>,
}

impl FractureLog {
    /// A log over `work` and `frames` (`fracture.slang`'s), starting from the state `t`
    /// describes.
    pub fn new(
        gpu: &Gpu,
        layout: crate::fracture::Layout,
        work: &wgpu::Buffer,
        frames: &wgpu::Buffer,
        t: &FractureTables,
    ) -> FractureLog {
        let (params, specs) = setup::setup(&layout, t.bond_count(), &t.chunk_body, &t.frames);
        // Every buffer as the set-up describes it, in `Buffer::ALL` order.
        let [params_buf, track, buffer] = [Buffer::Params, Buffer::Track, Buffer::Log].map(|b| crate::fracture::make(gpu, specs.iter().find(|s| s.buf == b).expect("a log buffer")));
        let kernels = ["log_bonds", "log_chunks", "log_frames"]
            .map(|k| gpu.compute(&shaders::FRACTURE_LOG, k, &BINDINGS));
        // The slots in `stress_layout::fracture_log_setup::BINDINGS` order.
        let slots: [&wgpu::Buffer; 5] = std::array::from_fn(|i| match setup::BINDINGS[i] {
            Bind::FractureWork => work,
            Bind::FractureFrames => frames,
            b => match b.own().expect("the log's own") {
                Buffer::Params => &params_buf,
                Buffer::Track => &track,
                Buffer::Log => &buffer,
            },
        });
        let bind = gpu.bind(&kernels[0].group, &slots);
        FractureLog {
            params,
            params_buf,
            track,
            buffer,
            kernels,
            bind,
            acked: std::sync::Mutex::new(None),
        }
    }

    /// Diagnostic (the set-up's check): every buffer the log owns, by its set-up id
    /// (`stress_layout::fracture_log_setup::Buffer::ALL` order).
    #[doc(hidden)]
    pub fn owned_buffers(&self) -> Vec<(Buffer, &wgpu::Buffer)> {
        vec![(Buffer::Params, &self.params_buf), (Buffer::Track, &self.track), (Buffer::Log, &self.buffer)]
    }

    /// What a placement (`GpuFracture::append`) wrote is no change to log: its bonds intact,
    /// its chunks on their bodies, its slots at their frames.
    pub(crate) fn placed(&self, gpu: &Gpu, at: Base, t: &FractureTables, frames: &[(u32, FrameRecord)]) {
        self.seen(gpu, at.bond, &vec![1u32; t.bond_count() as usize]);
        self.seen(gpu, self.params.bond_count + at.chunk, &t.chunk_body);
        for (slot, frame) in frames {
            self.seen(gpu, self.params.bond_count + self.params.chunk_count + 8 * slot, bytemuck::cast_slice(frame));
        }
    }

    /// Nor is what a retired one leaves (`GpuFracture::retire`).
    pub(crate) fn freed(&self, gpu: &Gpu, at: Base, chunks: u32, bonds: u32) {
        self.seen(gpu, at.bond, &vec![0u32; bonds as usize]);
        self.seen(gpu, self.params.bond_count + at.chunk, &vec![NONE; chunks as usize]);
    }

    fn seen(&self, gpu: &Gpu, word: u32, state: &[u32]) {
        if !state.is_empty() {
            gpu.write_buffer(&self.track, 4 * u64::from(word), bytemuck::cast_slice(state));
        }
    }

    /// The log's bytes (one readback copy of the whole ring).
    pub fn bytes(&self) -> u64 {
        self.buffer.size()
    }

    /// Record the frame's log after its split, sized by the fracture's gate (`args`: bonds,
    /// chunks, bodies at `arg` words 3 apart).
    pub fn record(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        args: &wgpu::Buffer,
        arg_bonds: u64,
        arg_chunks: u64,
        arg_bodies: u64,
    ) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for (k, arg) in self.kernels.iter().zip([arg_bonds, arg_chunks, arg_bodies]) {
            pass.set_pipeline(&k.pipeline);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups_indirect(args, 12 * arg);
        }
    }

    /// One of the log's entries (`log_bonds`, `log_chunks`, `log_frames`) over the
    /// workgroups at `offset` of `args`, in the plan's pass (`stress_layout::plan::log`).
    pub(crate) fn indirect(&self, pass: &mut wgpu::ComputePass<'_>, entry: &str, args: &wgpu::Buffer, offset: u64) {
        let i = ["log_bonds", "log_chunks", "log_frames"].iter().position(|e| *e == entry).expect("fracture log entry");
        pass.set_pipeline(&self.kernels[i].pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.dispatch_workgroups_indirect(args, offset);
    }

    /// The changes in a copy of the log (`bytes`) since `read`.
    pub fn decode(&self, bytes: &[u8], read: LogCursor) -> LogEntries {
        let w: &[u32] = bytemuck::cast_slice(bytes);
        let p = &self.params;
        let cursor = [w[0], w[1], w[2]];
        let caps = [p.cap_bonds, p.cap_chunks, p.cap_frames];
        let mut out = LogEntries {
            overflow: w[3] != 0,
            cursor,
            ..Default::default()
        };
        let bases = [
            HEADER,
            HEADER + BOND_WORDS * p.cap_bonds,
            HEADER + BOND_WORDS * p.cap_bonds + CHUNK_WORDS * p.cap_chunks,
        ];
        for s in 0..3 {
            let unread = cursor[s].wrapping_sub(read[s]);
            if unread > caps[s] {
                out.overflow = true;
            }
            for i in 0..unread.min(caps[s]) {
                let at = (read[s].wrapping_add(i) % caps[s]) as usize;
                match s {
                    0 => {
                        let e = bases[0] as usize + BOND_WORDS as usize * at;
                        out.bonds.push((w[e], w[e + 1]));
                    }
                    1 => {
                        let e = bases[1] as usize + CHUNK_WORDS as usize * at;
                        out.chunks.push((w[e], w[e + 1], w[e + 2]));
                    }
                    _ => {
                        let e = bases[2] as usize + FRAME_WORDS as usize * at;
                        let f = |k: usize| [0, 1, 2, 3].map(|c| f32::from_bits(w[e + k + c]));
                        out.frames.push((w[e], w[e + 1], [f(2), f(6)]));
                    }
                }
            }
        }
        out.bonds.sort_unstable_by_key(|&(j, s)| (s, j));
        out.chunks.sort_unstable_by_key(|&(c, _, s)| (s, c));
        out.frames.sort_unstable_by_key(|&(b, s, _)| (s, b));
        out
    }

    /// Acknowledge everything up to `cursor` (and clear an overflow the host has handled with a
    /// full read): the GPU may reuse those entries.
    pub fn acknowledge(&self, gpu: &Gpu, cursor: LogCursor, clear_overflow: bool) {
        let mut acked = self.acked.lock().unwrap();
        if *acked == Some(cursor) && !clear_overflow {
            return;
        }
        *acked = Some(cursor);
        gpu.write_buffer(&self.buffer, 16, bytemuck::cast_slice(&cursor));
        if clear_overflow {
            gpu.write_buffer(&self.buffer, 12, bytemuck::bytes_of(&0u32));
        }
    }
}
