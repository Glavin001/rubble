//! `CpuExplicitBeams`: CPU host of the explicit node–beam solver.
//!
//! The same Slang kernels (`slang/kernels/explicit_beams.slang`, Slang → C++ by build.rs),
//! the same buffer contents ([`ExplicitUpload`]) and the same frame schedule
//! (`engine_exec::explicit_plan::schedule::frame`) as the WebGPU and CUDA hosts: this
//! file only owns memory, fills each module's globals (the CUDA layout: a pointer, or a
//! pointer and an element count) and runs the launches in order from the calling thread
//! (each launch's workgroups on `RUBBLE_CPU_THREADS` OS threads, runtime.cpp).
//! An indirect launch reads its workgroup counts from memory directly.

use engine_exec::explicit_plan::schedule::{
    self, ArgBuf, Grid, Op, FLEET_ARGS_BYTES, SELF_ARGS_BYTES,
};
use engine_exec::explicit_plan::{
    self as plan, Cmd, CouplingCapacity, ExplicitLayout, ExplicitUpload, FramePlanner, GpuBeam,
    Kernel, PlannerState, BIND_ARGS, BIND_COUNT, BIND_PARAMS, PARAM_STRIDE,
};
use engine_exec::ExecError;
use engine_softbody::explicit_beams::ExplicitBeams;
use glam::Vec3;
use std::collections::HashMap;
use std::ffi::c_void;
use std::time::Instant;

use crate::table::{CpuKernel, CPU_EXPLICIT_KERNELS};

type LaneFn = unsafe extern "C" fn(*mut c_void, *mut c_void);

extern "C" {
    fn rubble_cpu_dispatch(
        f: LaneFn,
        reset: unsafe extern "C" fn(),
        gx: u32,
        gy: u32,
        gz: u32,
        tx: u32,
        ty: u32,
        tz: u32,
        globals: *mut c_void,
        fibers: i32,
    ) -> u64;
    fn rubble_cpu_set_shuffle(seed: u64);
}

/// Resume a workgroup's lanes in a random order at every barrier, on this thread, from
/// now on (`None`: in lane order). A kernel whose results depend on the order of its
/// lanes between barriers (a race on a GPU) then gives different results run to run.
pub fn set_lane_shuffle(seed: Option<u64>) {
    unsafe { rubble_cpu_set_shuffle(seed.unwrap_or(0)) }
}

/// Host memory for a binding: 8-byte aligned words, `bytes` long.
#[derive(Clone)]
struct Buf {
    words: Vec<u64>,
    bytes: usize,
}

impl Buf {
    fn new(bytes: &[u8]) -> Self {
        let mut words = vec![0u64; bytes.len().div_ceil(8).max(1)];
        bytemuck::cast_slice_mut::<u64, u8>(&mut words)[..bytes.len()].copy_from_slice(bytes);
        Self {
            words,
            bytes: bytes.len(),
        }
    }
    fn zeroed(bytes: usize) -> Self {
        Self {
            words: vec![0u64; bytes.div_ceil(8).max(1)],
            bytes,
        }
    }
    fn as_bytes(&self) -> &[u8] {
        &bytemuck::cast_slice::<u64, u8>(&self.words)[..self.bytes]
    }
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut bytemuck::cast_slice_mut::<u64, u8>(&mut self.words)[..self.bytes]
    }
    fn ptr(&mut self) -> *mut u8 {
        self.words.as_mut_ptr() as *mut u8
    }
}

/// Where a launch's kernel comes from: the plan's ([`Kernel`]) or a split path's module.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Key {
    Plan(Kernel),
    Split(String),
}

pub struct CpuExplicitBeams {
    layout: ExplicitLayout,
    planner: FramePlanner,
    bufs: Vec<Buf>,
    arg_bufs: HashMap<ArgBuf, Buf>,
    group_split: bool,
    group_split_tests: bool,
    self_split: bool,
    wide_list: bool,
    wide_fused: bool,
    vv_grid: bool,
    wheels_bodies: bool,
    status_due: bool,
    /// Kernel launches run, and barriers some lanes reached after others had returned.
    pub launches: u64,
    pub uneven_barriers: u64,
    /// Per launch kind: (name, seconds, launches) while [`Self::set_phase_timing`] is on.
    phase: Option<HashMap<String, (f64, u32)>>,
}

/// Every binding's bytes and the planner's state ([`CpuExplicitBeams::snapshot`]).
pub struct CpuSnapshot {
    bufs: Vec<Vec<u8>>,
    planner: PlannerState,
    words: Vec<u32>,
}

fn module_table(name: &str) -> Result<&'static CpuKernel, ExecError> {
    let t = CPU_EXPLICIT_KERNELS
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| ExecError::Backend(format!("CPU: explicit module {name} not built")))?;
    if t.run.is_none() {
        return Err(ExecError::Backend(format!(
            "CPU: explicit module {name} was left out of this build (ENGINE_CPU_EXPLICIT_MODULES)"
        )));
    }
    Ok(t)
}

impl CpuExplicitBeams {
    /// Upload `vehicles` (their current state).
    pub fn new(vehicles: &[ExplicitBeams]) -> anyhow::Result<Self> {
        Self::with_settings(vehicles, None, None)
    }

    pub fn with_settings(
        vehicles: &[ExplicitBeams],
        cap: Option<CouplingCapacity>,
        sleep: Option<engine_softbody::explicit_sleep::VehicleSleep>,
    ) -> anyhow::Result<Self> {
        let upload = ExplicitUpload::with_sleep(vehicles, cap, sleep);
        let bindings = (0..BIND_COUNT as u32).map(|b| upload.bytes(b)).collect();
        Self::from_parts(upload.layout, bindings)
    }

    fn from_parts(layout: ExplicitLayout, bindings: Vec<Vec<u8>>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            bindings.len() == BIND_COUNT,
            "{} bindings, not {BIND_COUNT}",
            bindings.len()
        );
        let wheels_bodies = layout.drive.is_some_and(|d| {
            let at = d.header as usize * 16;
            bindings[plan::BIND_MISC as usize]
                .get(at..at + 4)
                .is_some_and(|w| u32::from_le_bytes(w.try_into().unwrap()) & 2 != 0)
        });
        let bufs = bindings.iter().map(|b| Buf::new(b)).collect();
        let mut arg_bufs = HashMap::new();
        for (buf, bytes) in [
            (ArgBuf::SelfSplit, SELF_ARGS_BYTES),
            (ArgBuf::Fleet1, FLEET_ARGS_BYTES),
            (ArgBuf::Fleet2, FLEET_ARGS_BYTES),
            (ArgBuf::Spare1, FLEET_ARGS_BYTES),
            (ArgBuf::Spare2, FLEET_ARGS_BYTES),
            (ArgBuf::Surf, schedule::SURF_ARGS_BYTES),
            (ArgBuf::Wide, plan::vv_wide::WIDE_ARGS_BYTES),
        ] {
            arg_bufs.insert(buf, Buf::zeroed(bytes as usize));
        }
        let mut planner = FramePlanner::new(&layout);
        planner.set_surface_fast(schedule::surface_fast_default());
        planner.set_surface_fast_contact(schedule::surface_fast_contact_default(true));
        planner.set_vv_wide(plan::vv_wide::vv_wide_default(true));
        Ok(Self {
            layout,
            planner,
            bufs,
            arg_bufs,
            group_split: false,
            group_split_tests: true,
            self_split: plan::perf_bits::self_split_default(),
            wide_list: plan::perf_bits::wide_list_default(),
            wide_fused: plan::perf_bits::wide_fused_default(),
            vv_grid: true,
            wheels_bodies,
            status_due: false,
            launches: 0,
            uneven_barriers: 0,
            phase: None,
        })
    }

    pub fn layout(&self) -> &ExplicitLayout {
        &self.layout
    }
    pub fn set_vehicle_contact(&mut self, on: bool) {
        self.planner.set_vehicle_contact(on);
    }
    pub fn set_wide(&mut self, on: bool) -> bool {
        self.planner.set_wide(on)
    }
    pub fn set_group_split(&mut self, on: bool) {
        self.group_split = on;
    }

    /// Time every launch by kind until turned off ([`Self::phase_times`]).
    pub fn set_phase_timing(&mut self, on: bool) {
        self.phase = on.then(HashMap::new);
    }

    /// Seconds and launches per kind since timing was turned on, largest first.
    pub fn phase_times(&self) -> Vec<(String, f64, u32)> {
        let mut v: Vec<_> = self
            .phase
            .iter()
            .flatten()
            .map(|(k, (s, n))| (k.clone(), *s, *n))
            .collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    /// Run one frame of `steps` steps (the plan's launches), to the end.
    pub fn frame(&mut self, steps: u32) -> Result<(), ExecError> {
        if self.layout.spans.is_empty() || steps == 0 {
            return Ok(());
        }
        let ready = |_: &str| true;
        if self.wheels_bodies {
            let f = self.planner.perf_flags();
            self.planner
                .set_perf_flags(f & !schedule::WHEELS_AHEAD_FLAGS);
        }
        let sw = schedule::Switches {
            group_split: self.group_split,
            group_split_tests: self.group_split_tests,
            self_split: self.self_split,
            wide_list: self.wide_list,
            wide_fused: self.wide_fused,
            wheels_bodies: self.wheels_bodies,
            vv_grid: self.vv_grid,
            group_apart: schedule::group_apart_default(),
            current: true,
            ablate: false,
            debug: false,
            wide_allowed: true,
            aero: self.layout.aero,
            lanes: self.layout.lanes,
            vehicles: self.layout.spans.len(),
            level_want: 0,
            self_split_skip: 0,
            ready: &ready,
        };
        let frame = schedule::frame(&mut self.planner, &sw, steps);
        let params = self.bufs[BIND_PARAMS as usize].as_bytes_mut();
        params[..frame.params.len()].copy_from_slice(&frame.params);
        let (aero, lanes, surface) = (self.layout.aero, self.layout.lanes, self.layout.surface);
        for l in &frame.launches {
            match l.op {
                Op::Cmd(Cmd::Dispatch {
                    kernel,
                    groups,
                    param_copy,
                }) => {
                    let name = kernel.module_for(aero, lanes, surface).to_string();
                    self.launch(
                        &Key::Plan(kernel),
                        &name,
                        (groups, 1, 1),
                        param_copy,
                        [None, None],
                    )?;
                }
                Op::Cmd(Cmd::Indirect { kernel, offset }) => {
                    let name = kernel.module_for(aero, lanes, surface).to_string();
                    let g = self.counts(ArgBuf::Plan, offset);
                    self.launch(&Key::Plan(kernel), &name, g, 0, [None, None])?;
                }
                Op::Cmd(Cmd::Copy {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                }) => {
                    let (src, dst, so, d, n) = (
                        src as usize,
                        dst as usize,
                        src_offset as usize,
                        dst_offset as usize,
                        size as usize,
                    );
                    if src == dst {
                        self.bufs[src].as_bytes_mut().copy_within(so..so + n, d);
                    } else {
                        let tmp = self.bufs[src].as_bytes()[so..so + n].to_vec();
                        self.bufs[dst].as_bytes_mut()[d..d + n].copy_from_slice(&tmp);
                    }
                }
                ref op => {
                    let sl = schedule::split_launch(op, aero, lanes, &frame.kind)
                        .expect("a split path launch");
                    let g = match sl.grid {
                        Grid::Groups(n) => (n, 1, 1),
                        Grid::Indirect(buf, offset) => self.counts(buf, offset),
                    };
                    self.launch(
                        &Key::Split(sl.module.clone()),
                        &sl.module,
                        g,
                        sl.copy,
                        [sl.binding10, sl.binding11],
                    )?;
                }
            }
        }
        if self.planner.status_due() {
            self.status_due = true;
        }
        Ok(())
    }

    fn arg_buf_mut(&mut self, buf: ArgBuf) -> &mut Buf {
        match buf {
            ArgBuf::Plan => &mut self.bufs[BIND_ARGS as usize],
            b => self.arg_bufs.get_mut(&b).expect("an argument buffer"),
        }
    }

    /// An indirect launch's workgroups, read where the kernels wrote them.
    fn counts(&mut self, buf: ArgBuf, offset: u64) -> (u32, u32, u32) {
        let b = self.arg_buf_mut(buf).as_bytes();
        let w = |i: usize| {
            let at = offset as usize + 4 * i;
            u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
        };
        (w(0), w(1), w(2))
    }

    fn launch(
        &mut self,
        key: &Key,
        name: &str,
        groups: (u32, u32, u32),
        param_copy: u32,
        args: [Option<ArgBuf>; 2],
    ) -> Result<(), ExecError> {
        if groups.0 == 0 || groups.1 == 0 || groups.2 == 0 {
            return Ok(());
        }
        let t = module_table(name)?;
        // The globals: (pointer, element count) or a bare pointer per global.
        let mut bank = vec![0u64; (t.params_bytes as usize).div_ceil(8)];
        for &(offset, size, slot, stride) in t.binds {
            let (ptr, bytes) = if slot == BIND_PARAMS {
                let b = &mut self.bufs[BIND_PARAMS as usize];
                (
                    unsafe { b.ptr().add((u64::from(param_copy) * PARAM_STRIDE) as usize) },
                    0,
                )
            } else if (10..12).contains(&slot) && args[(slot - 10) as usize].is_some() {
                let b = self.arg_buf_mut(args[(slot - 10) as usize].unwrap());
                (b.ptr(), b.bytes)
            } else if (slot as usize) < self.bufs.len() {
                let b = &mut self.bufs[slot as usize];
                (b.ptr(), b.bytes)
            } else {
                (std::ptr::null_mut(), 0)
            };
            bank[offset as usize / 8] = ptr as u64;
            if size == 16 {
                bank[offset as usize / 8 + 1] = (bytes / stride.max(1) as usize) as u64;
            }
        }
        let run = t.run.expect("a built module");
        let start = self.phase.as_ref().map(|_| Instant::now());
        let uneven = unsafe {
            rubble_cpu_dispatch(
                run,
                t.reset.expect("a built module"),
                groups.0,
                groups.1,
                groups.2,
                t.threads[0],
                t.threads[1],
                t.threads[2],
                bank.as_mut_ptr() as *mut c_void,
                i32::from(t.barriers),
            )
        };
        self.uneven_barriers += uneven;
        self.launches += 1;
        if let (Some(s), Some(p)) = (start, self.phase.as_mut()) {
            let k = match key {
                Key::Plan(k) => format!("{k:?}"),
                Key::Split(m) => m.clone(),
            };
            let e = p.entry(k).or_insert((0.0, 0));
            e.0 += s.elapsed().as_secs_f64();
            e.1 += 1;
        }
        Ok(())
    }

    /// The frame's end: the status checks the GPU hosts make at a wait (loop caps,
    /// contact errors) and the contact plan's groups for the wide frame.
    pub fn wait(&mut self) -> Result<(), ExecError> {
        if self.planner.vv_wide() {
            let groups = plan::vv_wide::plan_groups_of_two(&self.download::<u32>(BIND_ARGS));
            self.planner.set_vv_wide_seen(groups);
        }
        if std::mem::take(&mut self.status_due) {
            let acc = self.download::<i32>(plan::BIND_ACC);
            self.layout
                .kernel_status(&acc)
                .map_err(ExecError::Backend)?;
        }
        Ok(())
    }

    fn download<T: bytemuck::Pod>(&self, b: u32) -> Vec<T> {
        let bytes = self.bufs[b as usize].as_bytes();
        let n = bytes.len() / std::mem::size_of::<T>();
        bytes
            .chunks_exact(std::mem::size_of::<T>())
            .take(n)
            .map(bytemuck::pod_read_unaligned)
            .collect()
    }

    pub fn snapshot(&mut self) -> Result<CpuSnapshot, ExecError> {
        self.wait()?;
        Ok(CpuSnapshot {
            bufs: self.bufs.iter().map(|b| b.as_bytes().to_vec()).collect(),
            planner: self.planner.state(),
            words: self.planner.words.to_vec(),
        })
    }

    pub fn restore(&mut self, s: &CpuSnapshot) -> Result<(), ExecError> {
        for (b, bytes) in s.bufs.iter().enumerate() {
            self.bufs[b] = Buf::new(bytes);
        }
        self.planner.restore(s.planner);
        self.planner.words.copy_from_slice(&s.words);
        self.status_due = false;
        Ok(())
    }

    /// The solver's state as words for bit-for-bit comparisons
    /// ([`engine_exec::explicit_plan::state_words`], as the GPU hosts').
    pub fn state_words(&mut self) -> Result<Vec<(&'static str, Vec<u32>)>, ExecError> {
        self.wait()?;
        let d = |b: u32| self.download::<u32>(b);
        Ok(plan::state_words(
            &self.layout,
            &self.planner.words,
            d(plan::BIND_NODES),
            &d(plan::BIND_BEAMS),
            &d(plan::BIND_ACC),
            d(plan::BIND_GROUPS),
            d(plan::BIND_MISC),
            &d(plan::BIND_NEXT),
        ))
    }

    /// Diagnostics: binding `b`'s words as they are now.
    #[doc(hidden)]
    pub fn buffer_words(&self, b: u32) -> Vec<u32> {
        self.download(b)
    }

    /// Diagnostics: overwrites binding `b`'s words (as many as given).
    #[doc(hidden)]
    pub fn set_buffer_words(&mut self, b: u32, words: &[u32]) {
        let bytes = self.bufs[b as usize].as_bytes_mut();
        for (i, w) in words.iter().enumerate().take(bytes.len() / 4) {
            bytes[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    /// Per vehicle, node positions.
    pub fn positions(&mut self) -> Result<Vec<Vec<Vec3>>, ExecError> {
        self.wait()?;
        Ok(self.layout.positions(
            &self.download(plan::BIND_NODES),
            &self.download(plan::BIND_MISC),
        ))
    }

    /// Per vehicle, every beam's broken flag and rest length.
    pub fn beams(&mut self) -> Result<Vec<Vec<GpuBeam>>, ExecError> {
        self.wait()?;
        Ok(self.layout.beams(&self.download(plan::BIND_BEAMS)))
    }
}
