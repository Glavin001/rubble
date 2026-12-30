//! `CudaFractureWorld`: the fracture world on CUDA (feature `stress`): the rigid step
//! ([`CudaSim`]) and the fracture stage ([`CudaFracture`]: the contact ingest, the frame,
//! its split and log, the in-step contact fracture) in one context on one stream, a frame
//! in stress-rubble `ThresholdWorld::step_frame`'s order:
//!
//! 1. the host's writes (where the step's contact rows are, the frame's state off its
//!    sequence, the quiet gate's streak, the host's breaks), queued before the launches as
//!    the wgpu host's queue writes land before its submission;
//! 2. the ingest's frame start (the bodies as they are);
//! 3. the rigid step, with the in-step contact fracture at the plan's phase when the
//!    profile has one (`step_submit_with`);
//! 4. the ingest of the step's contact rows and their merge;
//! 5. the fracture frame;
//! 6. the fracture's counters and the engine's into pinned memory behind an event,
//!    adopted by a later frame (one frame late when the caller waits each frame). No
//!    stream synchronise in a frame.
//!
//! [`CudaFractureWorld::from_portable`] makes one from a portable fracture world
//! (`stress_layout::portable`, written on the Mac by stress-rubble `fracture_fixture`),
//! with the file's drive: the merge and the frame behind the quiet gate (`gated`, the
//! World's path: steps 4 and 5 as one list, `Cmd::IngestMerge` placing the merge) and the
//! host's breaks before given frames.
//!
//! With chunk crushing the status ring also brings back each frame's crush events
//! ([`CudaFractureWorld::take_crush_events`]). [`CudaFractureWorld::enable_profile`] times
//! each frame's launches ([`FrameProfile`]).

use crate::fracture_host::CudaFracture;
use crate::CudaSim;
use cudarc::driver::{result, sys};
use engine_exec::ExecError;
use engine_schema::{AvbdParams, StepCounters};
use std::collections::VecDeque;
use std::ffi::c_void;
use stress_layout::fracture::Counters;
use stress_layout::portable::{world as names, Portable};
use stress_layout::{fracture_log_setup as log_setup, ingest_setup, plan};

fn backend(e: cudarc::driver::DriverError) -> ExecError {
    ExecError::Backend(format!("CUDA: {e:?}"))
}

/// A status ring slot: pinned memory a frame's words are copied to, the event behind them.
struct Slot {
    host: *mut u8,
    event: sys::CUevent,
    frame: u64,
}

const RING: usize = 3;

/// What the status ring last brought back (a frame or more late).
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStatus {
    /// Frames run when it was read.
    pub frame: u64,
    pub fracture: Counters,
    pub engine: StepCounters,
}

pub struct CudaFractureWorld {
    // Before `sim`: dropped first, while the context and stream (the rigid host's) live.
    pub fracture: CudaFracture,
    pub sim: CudaSim,
    /// The engine's parameters each frame.
    pub frame_params: AvbdParams,
    pub frame_dt: f64,
    /// The rigid plan's phase the in-step contact fracture runs at.
    pub phase: String,
    pub frame: u64,
    slots: Vec<Slot>,
    in_flight: VecDeque<usize>,
    pub last: FrameStatus,
    /// Each timed frame's start and end events.
    timing: Option<Vec<(sys::CUevent, sys::CUevent)>>,
    /// Host waits a frame took because every ring slot was in flight.
    pub ring_waits: u64,
    /// The merge and the frame behind the quiet gate (`Drive::gated`).
    pub gated: bool,
    /// The host's breaks, each before its frame (`portable::world::HostBreak`).
    pub host_breaks: Vec<names::HostBreak>,
    /// The host's events the frames take (`world.host_calls`).
    pub host_calls: Vec<names::HostCall>,
    /// The crush events the ring brought back (frame, the event words), oldest first.
    crush_events: Vec<(u64, Vec<u32>)>,
    /// Profiling: the frame's event before its rigid step, and the launches queued before
    /// the frame (rigid, fracture).
    profile: Option<(Option<sys::CUevent>, u64, u64)>,
}

/// A profiled frame's GPU time: the rigid step's phases (the in-step contact fracture's
/// launches inside the phase after `"warm"`), the fracture stage's launches by group and
/// kernel, and the launches queued.
#[derive(Clone, Debug, Default)]
pub struct FrameProfile {
    pub rigid: Vec<(&'static str, f64)>,
    pub kernels: Vec<crate::fracture_profile::KernelTime>,
    pub rigid_launches: u64,
    pub fracture_launches: u64,
}

const COUNTER_BYTES: usize = std::mem::size_of::<StepCounters>();

impl CudaFractureWorld {
    pub fn new(
        sim: CudaSim,
        fracture: CudaFracture,
        frame_params: AvbdParams,
        frame_dt: f64,
        phase: String,
    ) -> Result<Self, ExecError> {
        unsafe { result::ctx::set_current(sim.ctx) }.map_err(backend)?;
        let (_, _, fracture_bytes) = fracture.counters_at();
        let events = fracture.crush_events_at().map_or(0, |e| e.2 as usize);
        let mut slots = Vec::with_capacity(RING);
        for _ in 0..RING {
            let host = unsafe { result::malloc_host(fracture_bytes + COUNTER_BYTES + events, 0) }
                .map_err(backend)? as *mut u8;
            let event =
                result::event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).map_err(backend)?;
            slots.push(Slot {
                host,
                event,
                frame: 0,
            });
        }
        Ok(CudaFractureWorld {
            fracture,
            sim,
            frame_params,
            frame_dt,
            phase,
            frame: 0,
            slots,
            in_flight: VecDeque::new(),
            last: FrameStatus::default(),
            timing: None,
            ring_waits: 0,
            gated: false,
            host_breaks: Vec::new(),
            host_calls: Vec::new(),
            crush_events: Vec::new(),
            profile: None,
        })
    }

    /// The world a portable fracture world holds: its rigid scene ([`CudaSim::from_rigid`]:
    /// contacts start cold), the engine's settings, the fracture's, the log's and the
    /// ingest's buffers as they were at the moment.
    pub fn from_portable(p: &Portable) -> anyhow::Result<Self> {
        let f = FractureFixture::read(p)?;
        let blob = |name: &str| p.get(&format!("rigid.{name}")).unwrap_or(&[]);
        // Canonical contacts: the ingest and the in-step contact fracture read the rows as
        // engine-schema `Contact` records (the wgpu host's default storage).
        let mut sim = CudaSim::from_rigid(&f.rigid, &blob, true)?;
        sim.set_plan_hints(f.record.plan_contacts, f.record.plan_colors);
        let solver = f
            .solver
            .as_ref()
            .map(|(specs, params, r)| (&specs[..], *params, *r));
        let fracture = CudaFracture::new(&sim, &f.setup, &f.log, f.dims, &f.ingest, solver)
            .map_err(|x| anyhow::anyhow!("{x}"))?;
        let mut w = Self::new(sim, fracture, f.frame_params, f.record.frame_dt, f.phase)
            .map_err(|x| anyhow::anyhow!("{x}"))?;
        w.gated = f.drive.gated != 0;
        w.host_breaks = f.host_breaks;
        w.host_calls = f.host_calls;
        Ok(w)
    }

    /// The crush events read back since the last call (frame, the event words), oldest
    /// first.
    pub fn take_crush_events(&mut self) -> Vec<(u64, Vec<u32>)> {
        std::mem::take(&mut self.crush_events)
    }

    /// Time the next frames launch by launch ([`Self::frame_profile`]).
    pub fn enable_profile(&mut self) {
        self.sim.set_profiling(true);
        self.fracture.profile = Some(crate::fracture_profile::LaunchTimes::new());
        self.profile = Some((None, self.sim.launches, self.fracture.launches));
    }

    /// The last frame's profile (waits): call after each profiled frame.
    pub fn frame_profile(&mut self) -> Result<FrameProfile, ExecError> {
        self.wait()?;
        let Some((start, rigid0, fracture0)) = self.profile.as_mut() else {
            return Ok(FrameProfile::default());
        };
        let (start, rigid0, fracture0) = (start.take(), *rigid0, *fracture0);
        let rigid = match start {
            Some(start) => self.sim.phase_ms(start)?,
            None => Vec::new(),
        };
        let kernels = match self.fracture.profile.as_mut() {
            Some(p) => p.take()?,
            None => Vec::new(),
        };
        let out = FrameProfile {
            rigid,
            kernels,
            rigid_launches: self.sim.launches - rigid0,
            fracture_launches: self.fracture.launches - fracture0,
        };
        self.profile = Some((None, self.sim.launches, self.fracture.launches));
        Ok(out)
    }

    fn group(&mut self, g: &'static str) {
        if let Some(p) = self.fracture.profile.as_mut() {
            p.group = g;
        }
    }

    /// Time the next frames on the stream ([`Self::frame_ms`]).
    pub fn enable_timing(&mut self) {
        self.timing.get_or_insert_with(Vec::new);
    }

    fn stamp(&self) -> Result<sys::CUevent, ExecError> {
        let e = result::event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).map_err(backend)?;
        unsafe { result::event::record(e, self.sim.stream) }.map_err(backend)?;
        Ok(e)
    }

    /// Queue one frame (does not wait, unless every ring slot is in flight: then for the
    /// oldest). An error a read of an earlier frame found (a rigid overflow, a fracture
    /// error bit) is returned here, a frame or more late.
    pub fn step_frame(&mut self) -> Result<(), ExecError> {
        unsafe { result::ctx::set_current(self.sim.ctx) }.map_err(backend)?;
        self.adopt(false)?;
        let start = match self.timing {
            Some(_) => Some(self.stamp()?),
            None => None,
        };
        self.sim.set_params(self.frame_params);
        // 0. The host's breaks before this frame (written with the frame's own writes).
        let breaks = names::breaks_before(&self.host_breaks, self.frame as u32);
        if !breaks.is_empty() {
            self.fracture.break_bonds_sparse(&breaks);
        }
        self.fracture.host_calls_before(&self.host_calls, self.frame as u32)?;
        // 1. The host's writes, before the frame's launches: the in-step contact fracture's
        // rows (this step's half of the contacts), then the frame's own. `step_submit`
        // counts every call, so the frame's step is the next count.
        let contact = self
            .fracture
            .contact_fracture(self.sim.next_contact_offset())?;
        let step = self.sim.steps_done.wrapping_add(1);
        let frame = self.fracture.frame(step, self.gated)?;
        // 2. The ingest's frame start.
        let dims = self.fracture.dims;
        self.group("ingest");
        self.fracture
            .replay(&plan::ingest::begin_frame(&dims), None)?;
        // 3. The rigid step, the contact fracture within it.
        self.group("contact");
        if self.profile.is_some() {
            let start = self.stamp()?;
            self.profile.as_mut().expect("profile").0 = Some(start);
        }
        match contact {
            Some(cmds) => {
                let fracture = &mut self.fracture;
                let hooked = self
                    .sim
                    .step_submit_with(&self.phase, &mut |_| fracture.replay(&cmds, None))?;
                if !hooked && self.sim.last_step_ran() {
                    return Err(ExecError::Backend(format!(
                        "the rigid plan has no phase {:?} for the in-step contact fracture",
                        self.phase
                    )));
                }
            }
            None => self.sim.step_submit()?,
        }
        // 4. Its contact rows ingested and merged; 5. the frame. Gated: the merge where the
        // frame's list places it (`Cmd::IngestMerge`, one substep, no own rows).
        let rows = self.sim.last_contact_offset();
        self.group("ingest");
        self.fracture.replay(
            &plan::ingest::substep(&dims, rows, 0, self.frame_dt as f32, false),
            None,
        )?;
        if self.gated {
            self.group("frame");
            self.fracture.replay(&frame, Some((1, None)))?;
        } else {
            self.fracture.replay(
                &plan::ingest::merge(&dims, plan::ingest::record_count(&dims, 1, None), None),
                None,
            )?;
            self.group("frame");
            self.fracture.replay(&frame, None)?;
        }
        self.frame += 1;
        // 6. The status words.
        self.read_status()?;
        if let Some(start) = start {
            let end = self.stamp()?;
            self.timing.as_mut().expect("timing").push((start, end));
        }
        Ok(())
    }

    fn read_status(&mut self) -> Result<(), ExecError> {
        if self.in_flight.len() == RING {
            let oldest = *self.in_flight.front().expect("in flight");
            unsafe { result::event::synchronize(self.slots[oldest].event) }.map_err(backend)?;
            self.ring_waits += 1;
            self.adopt(false)?;
        }
        let k = (0..RING)
            .find(|k| !self.in_flight.contains(k))
            .expect("a free slot");
        let (atom, at, bytes) = self.fracture.counters_at();
        let host = self.slots[k].host;
        let stream = self.sim.stream;
        let before = match self.fracture.profile.as_mut() {
            Some(p) => Some(p.mark(stream)?),
            None => None,
        };
        let (counters, _) = self
            .sim
            .buffer(engine_exec::rigid_plan::COUNTERS_BINDING as usize);
        unsafe {
            let dst = |o: usize, n: usize| std::slice::from_raw_parts_mut(host.add(o), n);
            result::memcpy_dtoh_async(dst(0, bytes), atom.ptr + at, stream).map_err(backend)?;
            result::memcpy_dtoh_async(dst(bytes, COUNTER_BYTES), counters, stream)
                .map_err(backend)?;
            if let Some((rw, at, n)) = self.fracture.crush_events_at() {
                result::memcpy_dtoh_async(
                    dst(bytes + COUNTER_BYTES, n as usize),
                    rw.ptr + at,
                    stream,
                )
                .map_err(backend)?;
            }
            result::event::record(self.slots[k].event, stream).map_err(backend)?;
        }
        if let (Some(p), Some(a)) = (self.fracture.profile.as_mut(), before) {
            let b = p.mark(stream)?;
            p.group = "readback";
            p.copied("status ring copy", a, b);
        }
        self.slots[k].frame = self.frame;
        self.in_flight.push_back(k);
        Ok(())
    }

    /// Adopt, oldest first, the reads that have arrived (`all`: every one; the caller has
    /// waited for the stream).
    fn adopt(&mut self, all: bool) -> Result<(), ExecError> {
        let (_, _, bytes) = self.fracture.counters_at();
        let events = self.fracture.crush_events_at().map_or(0, |e| e.2 as usize);
        let mut failed = None;
        while let Some(&k) = self.in_flight.front() {
            if !all && unsafe { result::event::query(self.slots[k].event) }.is_err() {
                break;
            }
            self.in_flight.pop_front();
            let raw = unsafe {
                std::slice::from_raw_parts(self.slots[k].host, bytes + COUNTER_BYTES + events)
            };
            let words: Vec<u32> = raw[..bytes]
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect();
            let engine: StepCounters =
                bytemuck::pod_read_unaligned(&raw[bytes..bytes + COUNTER_BYTES]);
            let fracture = Counters::from_words(&words);
            let frame = self.slots[k].frame;
            // This frame's crush events (as many as it counted, at most the room).
            let n = (fracture.crush_events as usize).min(events / 96);
            if n > 0 {
                let at = bytes + COUNTER_BYTES;
                let w: Vec<u32> = raw[at..at + 96 * n]
                    .chunks_exact(4)
                    .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
                    .collect();
                self.crush_events.push((frame, w));
            }
            if engine.overflow_flags != 0 {
                failed.get_or_insert(format!(
                    "frame {frame}: the rigid step overflowed (flags 0x{:x})",
                    engine.overflow_flags
                ));
            }
            if fracture.error != 0 {
                failed.get_or_insert(format!(
                    "frame {frame}: fracture error bits 0x{:x}",
                    fracture.error
                ));
            }
            if frame >= self.last.frame {
                self.last = FrameStatus {
                    frame,
                    fracture,
                    engine,
                };
            }
        }
        match failed {
            Some(e) => Err(ExecError::Backend(e)),
            None => Ok(()),
        }
    }

    /// Block until every queued frame has run and adopt its status.
    pub fn wait(&mut self) -> Result<FrameStatus, ExecError> {
        unsafe { result::ctx::set_current(self.sim.ctx) }.map_err(backend)?;
        unsafe { result::stream::synchronize(self.sim.stream) }.map_err(backend)?;
        self.adopt(true)?;
        Ok(self.last)
    }

    /// GPU milliseconds of each timed frame (waits); timing restarts empty.
    pub fn frame_ms(&mut self) -> Result<Vec<f64>, ExecError> {
        self.wait()?;
        let mut out = Vec::new();
        for (a, b) in self.timing.as_mut().map(std::mem::take).unwrap_or_default() {
            out.push(f64::from(
                unsafe { result::event::elapsed(a, b) }.map_err(backend)?,
            ));
            unsafe {
                let _ = result::event::destroy(a);
                let _ = result::event::destroy(b);
            }
        }
        Ok(out)
    }
}

impl Drop for CudaFractureWorld {
    fn drop(&mut self) {
        unsafe {
            if result::ctx::set_current(self.sim.ctx).is_err() {
                return;
            }
            let _ = result::stream::synchronize(self.sim.stream);
            for (a, b) in self.timing.take().unwrap_or_default() {
                let _ = result::event::destroy(a);
                let _ = result::event::destroy(b);
            }
            for s in &self.slots {
                let _ = result::event::destroy(s.event);
                let _ = result::free_host(s.host as *mut c_void);
            }
        }
    }
}

/// A portable fracture world's contents (CPU only: no device).
pub struct FractureFixture {
    pub rigid: engine_exec::world_portable::RigidHeader,
    pub frame_params: AvbdParams,
    pub record: names::Record,
    pub setup: stress_layout::fracture_setup::Setup,
    pub log: Vec<stress_layout::fracture_setup::BufferSpec<log_setup::Buffer>>,
    pub ingest: Vec<stress_layout::fracture_setup::BufferSpec<ingest_setup::Buffer>>,
    pub dims: plan::ingest::Dims,
    pub phase: String,
    /// How the frames are driven (absent from the file: the defaults) and the host's breaks.
    pub drive: names::Drive,
    pub host_breaks: Vec<names::HostBreak>,
    /// The host's events the frames take (`world.host_calls`).
    pub host_calls: Vec<names::HostCall>,
    /// The stress solver in the fracture's frame (`blast_gpu`): its buffers, its frame's
    /// parameters cold and warm, its list's options.
    pub solver: Option<(
        Vec<stress_layout::fracture_setup::BufferSpec<stress_layout::blast_setup::Buffer>>,
        [stress_layout::blast_setup::Params; 2],
        names::SolverRecord,
    )>,
}

impl FractureFixture {
    pub fn read(p: &Portable) -> anyhow::Result<Self> {
        let e = |s: String| anyhow::anyhow!("{s}");
        let rigid = serde_json::from_slice(p.blob(names::RIGID_HEADER).map_err(e)?)?;
        for name in names::RIGID {
            anyhow::ensure!(
                p.get(&format!("rigid.{name}")).is_some(),
                "no blob rigid.{name}"
            );
        }
        let record: names::Record = p.pod(names::RECORD).map_err(e)?;
        let setup = p.setup(names::FRACTURE).map_err(e)?;
        anyhow::ensure!(
            setup.params.cs_sweeps == record.contact_sweeps,
            "the fracture's contact sweeps ({}) are not the world's ({})",
            setup.params.cs_sweeps,
            record.contact_sweeps
        );
        // A file of another layout of the shared words: its kernels would read past the end.
        let (has, need) = (
            setup
                .buffer(stress_layout::fracture_setup::Buffer::Atom)
                .size,
            4 * setup.layout.atom_words() as u64,
        );
        anyhow::ensure!(
            has >= need,
            "the fracture's words take {has} bytes, this build's layout {need}: write the file again"
        );
        let d: [u32; 4] = p.pod(names::INGEST_DIMS).map_err(e)?;
        Ok(FractureFixture {
            rigid,
            frame_params: p.pod(names::FRAME_PARAMS).map_err(e)?,
            record,
            setup,
            log: p
                .specs(
                    names::LOG,
                    &log_setup::Buffer::ALL,
                    "fracture log (portable)",
                )
                .map_err(e)?,
            ingest: p
                .specs(
                    names::INGEST,
                    &ingest_setup::Buffer::ALL,
                    "ingest (portable)",
                )
                .map_err(e)?,
            dims: plan::ingest::Dims {
                max_rows: d[0],
                max_substeps: d[1],
                max_bodies: d[2],
                chunk_count: d[3],
            },
            phase: String::from_utf8(p.blob(names::PHASE).map_err(e)?.to_vec())?,
            drive: match p.get(names::DRIVE) {
                Some(_) => p.pod(names::DRIVE).map_err(e)?,
                None => names::Drive::default(),
            },
            host_breaks: match p.get(names::HOST_BREAKS) {
                Some(_) => p.pods(names::HOST_BREAKS).map_err(e)?,
                None => Vec::new(),
            },
            host_calls: match p.get(names::HOST_CALLS) {
                Some(_) => p.pods(names::HOST_CALLS).map_err(e)?,
                None => Vec::new(),
            },
            solver: match p.get(&format!("{}.count", names::SOLVER)) {
                None => None,
                Some(_) => {
                    let specs = p
                        .specs_present(
                            names::SOLVER,
                            &stress_layout::blast_setup::Buffer::ALL,
                            "stress solver (portable)",
                        )
                        .map_err(e)?;
                    let params: Vec<stress_layout::blast_setup::Params> =
                        p.pods(names::SOLVER_PARAMS).map_err(e)?;
                    anyhow::ensure!(
                        params.len() == 2,
                        "{}: {} records, two expected",
                        names::SOLVER_PARAMS,
                        params.len()
                    );
                    Some((
                        specs,
                        [params[0], params[1]],
                        p.pod(names::SOLVER_RECORD).map_err(e)?,
                    ))
                }
            },
        })
    }

    /// Without a device: every bank the stage would fill from this fixture's buffers (each
    /// at an address of its own, its own size) resolves ([`crate::fracture_host::Buffers::banks`]),
    /// and the first frame's lists (the in-step contact fracture's, the ingest's, the
    /// frame's) as a host would make them. The banks' count and the lists' commands.
    pub fn check(&self) -> anyhow::Result<(usize, usize)> {
        use crate::fracture_host::{Buffers, DevBuf, Engine};
        let mut at = 0u64;
        let mut fake = |bytes: u64| {
            at += bytes.max(16).next_multiple_of(256);
            DevBuf {
                ptr: at,
                bytes: bytes.max(16),
            }
        };
        let fracture = self.setup.buffers.iter().map(|s| fake(s.size)).collect();
        let log = self.log.iter().map(|s| fake(s.size)).collect();
        let ingest = self.ingest.iter().map(|s| fake(s.size)).collect();
        let sizes = engine_exec::rigid_plan::buffer_sizes(&self.rigid.capacity, false, false);
        let rigid = |slot: u32| sizes[slot as usize];
        use engine_exec::rigid_host::{BODIES_BINDING, COLLIDERS_BINDING, CONTACTS_BINDING, SCRATCH_BINDING};
        use engine_exec::rigid_plan::COUNTERS_BINDING;
        let engine = Engine {
            bodies: fake(rigid(BODIES_BINDING)),
            colliders: fake(rigid(COLLIDERS_BINDING)),
            contacts: fake(rigid(CONTACTS_BINDING)),
            counters: fake(rigid(COUNTERS_BINDING)),
            scratch: fake(rigid(SCRATCH_BINDING)),
        };
        let solver = self.solver.as_ref().map(|(specs, ..)| {
            stress_layout::blast_setup::Buffer::ALL
                .iter()
                .map(|&x| specs.iter().find(|s| s.buf == x).map(|s| s.size))
                .collect::<Vec<_>>()
        });
        let solver = solver.map(|sizes| sizes.into_iter().map(|s| s.map(&mut fake)).collect());
        let b = Buffers {
            fracture,
            log,
            ingest,
            ingest_params: fake(32),
            engine,
            solver,
        };
        let opts = match &self.solver {
            Some((specs, params, r)) => {
                Some(r.opts_of(specs, params).map_err(|e| anyhow::anyhow!("{e}"))?)
            }
            None => None,
        };
        let banks = b.banks(opts.as_ref()).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut state = stress_layout::fracture_writes::FrameState::default();
        let (l, prm) = (&self.setup.layout, &self.setup.params);
        let mut cmds = 0;
        if let Some(o) = stress_layout::fracture_writes::contact_opts(
            prm,
            l,
            state.contact_events(l),
            false,
            true,
        ) {
            cmds += plan::contact_fracture(&o).len();
        }
        cmds += plan::ingest::begin_frame(&self.dims).len()
            + plan::ingest::substep(&self.dims, 0, 0, self.record.frame_dt as f32, false).len();
        cmds += plan::ingest::merge(
            &self.dims,
            plan::ingest::record_count(&self.dims, 1, None),
            None,
        )
        .len();
        if let Some(o) = &opts {
            cmds += plan::solver::frame(o).len();
        }
        let host = stress_layout::fracture_writes::FrameHost {
            gated: self.drive.gated != 0,
            solver: opts.is_some(),
            stress_view: false,
            force_view: false,
            events: state.frame_events(l),
            host_breaks: 0,
            timed: false,
            split: true,
            host: Default::default(),
        };
        cmds += plan::frame(&stress_layout::fracture_writes::frame_opts(
            prm,
            l,
            &self.setup.crush,
            host,
        ))
        .len();
        Ok((banks, cmds))
    }
}
