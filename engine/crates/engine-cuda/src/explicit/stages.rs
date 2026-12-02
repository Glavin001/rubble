//! The frame's launches ([`CudaExplicitBeams::run_launches`], moved here from explicit.rs
//! unchanged) and two MEASUREMENTS ONLY (docs/measurements/substep-stages.md), off unless
//! a tool asks for them and never in a production path:
//!
//! - [`CudaExplicitBeams::census`]: every launch of a window of two substeps, each one
//!   replayed alone from the exact state the frame gives it (its time as is, launched
//!   twice, with zero workgroups, at its exact grid, and with its workgroups walked twice
//!   when the build has the `rubble_reps` measurement patch), the words it writes, and
//!   which launches of the window it depends on: replayed from an edited state (an earlier
//!   launch's writes undone, or a later one's applied), a launch whose own writes change
//!   reads the other (read after write, write after read); two that write one word are
//!   ordered (write after write). The dependency graph of the window, its depth and its
//!   critical path follow. Exact for that state; another state may add edges.
//! - [`CudaExplicitBeams::set_streams`]: the frame's launches on several CUDA streams,
//!   each waiting only for the launches the census found it depends on (by its place in
//!   the substep), the launches of two substeps back, and the last launch of its own
//!   module (a module's bank of globals is rewritten between launches). The kernels and
//!   their inputs do not change, only when they run: the replay's state compare proves
//!   bit for bit. The bound of what a schedule with one dispatch per dependency level
//!   could give.

use super::{CudaExplicitBeams, Key, Launch};
use crate::backend;
use cudarc::driver::{result, sys};
use engine_exec::explicit_plan::schedule::{self, ArgBuf, FrameKind, Grid, GroupOp, Op, SelfDispatch};
use engine_exec::explicit_plan::{Cmd, Kernel, BIND_COUNT};
use engine_exec::ExecError;
use std::collections::{HashMap, HashSet};
use std::ffi::CString;

/// Measurement state (none unless a census or the streams bound ran).
#[derive(Default)]
pub(super) struct Stages {
    streams: Option<Streams>,
    pattern: Option<Pattern>,
    /// Measurement: launches whose label is this run twice (`twice`) or with their
    /// workgroups walked twice (`reps2`, the `rubble_reps` patch).
    variant: Option<(&'static str, String)>,
}

/// Which launches a launch waits for, by its key in its substep: (substeps back, key).
/// Keys whose dependencies on the substep before were seen (`cross`).
#[derive(Default, Clone)]
struct Pattern {
    deps: HashMap<String, HashSet<(i64, String, &'static str)>>,
    cross: HashSet<String>,
}

struct Streams {
    side: Vec<sys::CUstream>,
    events: Vec<sys::CUevent>,
    start: sys::CUevent,
}

impl Drop for Streams {
    fn drop(&mut self) {
        unsafe {
            for &e in self.events.iter().chain(std::iter::once(&self.start)) {
                let _ = result::event::destroy(e);
            }
            for &s in &self.side {
                let _ = result::stream::destroy(s);
            }
        }
    }
}

/// What one launch runs.
enum Resolved {
    Copy { src: u32, src_offset: u64, dst: u32, dst_offset: u64, size: u64 },
    Kernel { key: Key, grid: Launch, copy: u32, args: [Option<ArgBuf>; 2], spec: Grid, dirty: bool },
}

/// A launch's name in its frame: substep (-1 before the first), key (label, module and
/// its occurrence in the substep), label, module.
struct Named {
    sub: i64,
    key: String,
    label: String,
    module: String,
    kernel: bool,
}

/// A buffer word a launch changed: (buffer, word, before, after).
type Write = (usize, usize, u32, u32);

static TRACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

const NAMES: [&str; 18] = [
    "params", "static", "lists", "nodes", "beams", "acc", "groups", "misc", "next", "table", "args", "selfargs",
    "fleet1", "fleet2", "spare1", "spare2", "surfargs", "wideargs",
];
const ARG_BUFS: [ArgBuf; 7] =
    [ArgBuf::SelfSplit, ArgBuf::Fleet1, ArgBuf::Fleet2, ArgBuf::Spare1, ArgBuf::Spare2, ArgBuf::Surf, ArgBuf::Wide];

fn buf_index(b: ArgBuf) -> usize {
    match b {
        ArgBuf::Plan => 10,
        other => 11 + ARG_BUFS.iter().position(|x| *x == other).expect("an argument buffer"),
    }
}

impl CudaExplicitBeams {
    /// The frame's schedule (the planner's commands and the split paths' launches).
    pub(super) fn plan_frame(&mut self, steps: u32) -> schedule::Frame {
        let ready = |_: &str| true;
        // Wheels that see bodies leave out the schedules that run rays ahead.
        if self.wheels_bodies {
            let f = self.planner.perf_flags();
            self.planner.set_perf_flags(f & !schedule::WHEELS_AHEAD_FLAGS);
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
            // (No level reports read on this host yet: the levels run in their groups'
            // workgroups, the same results.)
            level_want: 0,
            self_split_skip: 0,
            ready: &ready,
        };
        schedule::frame(&mut self.planner, &sw, steps)
    }

    /// The frame's launches in order on the stream (or, measurement, on several:
    /// [`Self::set_streams`]).
    pub(super) fn run_launches(&mut self, frame: &schedule::Frame) -> Result<(), ExecError> {
        if self.stages.streams.is_some() && self.device_indirect {
            let mut st = self.stages.streams.take().expect("checked");
            let r = self.run_streams(&mut st, frame);
            self.stages.streams = Some(st);
            return r;
        }
        let variant = self.stages.variant.clone();
        let names = if variant.is_some() { self.names(frame) } else { Vec::new() };
        for (i, l) in frame.launches.iter().enumerate() {
            match &variant {
                Some((how, label)) if names[i].label == *label => {
                    if *how == "twice" {
                        self.run_one(&l.op, &frame.kind)?;
                        self.run_one(&l.op, &frame.kind)?;
                    } else {
                        let key = Key::Split(names[i].module.clone());
                        self.reps_async(&key, 2)?;
                        self.run_one(&l.op, &frame.kind)?;
                        self.reps_async(&key, 1)?;
                    }
                }
                _ => self.run_one(&l.op, &frame.kind)?,
            }
        }
        Ok(())
    }

    /// MEASUREMENT ONLY (time; results differ unless the kernel is idempotent): every
    /// launch labelled `label` run twice in a row (`how` "twice") or with its workgroups
    /// walked twice in one launch ("reps2": a build with tools/substep-stages/reps.diff).
    pub fn set_stage_variant(&mut self, how: &'static str, label: Option<String>) {
        self.stages.variant = label.map(|l| (how, l));
    }

    /// `rubble_reps` of `key`'s module, queued on the stream (fails without the patch).
    fn reps_async(&mut self, key: &Key, n: u32) -> Result<(), ExecError> {
        self.load(key)?;
        let module = self.kernels[key].module;
        let (ptr, _) = unsafe { result::module::get_global(module, CString::new("rubble_reps").expect("name")) }
            .map_err(|e| ExecError::Backend(format!("reps2 needs tools/substep-stages/reps.diff: {e:?}")))?;
        unsafe { result::memcpy_htod_async(ptr, &n.to_le_bytes(), self.stream) }.map_err(backend)
    }

    fn resolve(&mut self, op: &Op, kind: &FrameKind) -> Result<Resolved, ExecError> {
        let (aero, lanes) = (self.layout.aero, self.layout.lanes);
        Ok(match *op {
            Op::Cmd(Cmd::Dispatch { kernel, groups, param_copy }) => Resolved::Kernel {
                key: Key::Plan(kernel),
                grid: Launch::Groups((groups, 1, 1)),
                copy: param_copy,
                args: [None, None],
                spec: Grid::Groups(groups),
                // The contact plan's passes and vehicle sleep's awake list write the
                // plan's arguments (the frames that follow read them).
                dirty: matches!(kernel, Kernel::Vv(_) | Kernel::Sleep),
            },
            Op::Cmd(Cmd::Indirect { kernel, offset }) => {
                let grid = self.indirect(Key::Plan(kernel), ArgBuf::Plan, offset)?;
                let spec = Grid::Indirect(ArgBuf::Plan, offset);
                Resolved::Kernel { key: Key::Plan(kernel), grid, copy: 0, args: [None, None], spec, dirty: false }
            }
            Op::Cmd(Cmd::Copy { src, src_offset, dst, dst_offset, size }) => {
                Resolved::Copy { src, src_offset, dst, dst_offset, size }
            }
            ref op => {
                let sl = schedule::split_launch(op, aero, lanes, kind).expect("a split path launch");
                let key = Key::Split(sl.module);
                let grid = match sl.grid {
                    Grid::Groups(n) => Launch::Groups((n, 1, 1)),
                    Grid::Indirect(buf, offset) => self.indirect(key.clone(), buf, offset)?,
                };
                // (A split path's kernels write the arguments of the dispatches after
                // them: the groups', the fleet's, self split's.)
                Resolved::Kernel { key, grid, copy: sl.copy, args: [sl.binding10, sl.binding11], spec: sl.grid, dirty: true }
            }
        })
    }

    fn run_one(&mut self, op: &Op, kind: &FrameKind) -> Result<(), ExecError> {
        match self.resolve(op, kind)? {
            Resolved::Copy { src, src_offset, dst, dst_offset, size } => unsafe {
                result::memcpy_dtod_async(
                    self.bufs[dst as usize] + dst_offset,
                    self.bufs[src as usize] + src_offset,
                    size as usize,
                    self.stream,
                )
                .map_err(backend)
            },
            Resolved::Kernel { key, grid, copy, args, dirty, .. } => {
                self.launch(key, grid, copy, args)?;
                if dirty {
                    self.args_dirty = true;
                }
                Ok(())
            }
        }
    }

    /// Every launch's substep and key (the census's and the streams' names).
    fn names(&self, frame: &schedule::Frame) -> Vec<Named> {
        let (aero, lanes, surface) = (self.layout.aero, self.layout.lanes, self.layout.surface);
        let mut sub = -1i64;
        let mut seen: HashMap<(i64, String), u32> = HashMap::new();
        frame
            .launches
            .iter()
            .map(|l| {
                match l.op {
                    Op::Group(GroupOp::SelfMember(s)) | Op::Group(GroupOp::Member(s)) => sub = i64::from(s),
                    Op::SelfOne(SelfDispatch::Step { copy, .. }) | Op::SelfOne(SelfDispatch::List { copy, .. }) => sub = i64::from(copy),
                    _ => {}
                }
                let (label, module, kernel) = match l.op {
                    Op::Cmd(Cmd::Dispatch { kernel, .. }) | Op::Cmd(Cmd::Indirect { kernel, .. }) => {
                        (kernel.label().to_string(), kernel.module_for(aero, lanes, surface).to_string(), true)
                    }
                    Op::Cmd(Cmd::Copy { .. }) => ("copy".to_string(), String::new(), false),
                    Op::Group(g) => {
                        let m = schedule::split_launch(&l.op, aero, lanes, &frame.kind).map(|s| s.module).unwrap_or_default();
                        (g.label().to_string(), m, true)
                    }
                    Op::SelfOne(d) => {
                        let m = schedule::split_launch(&l.op, aero, lanes, &frame.kind).map(|s| s.module).unwrap_or_default();
                        (d.label().to_string(), m, true)
                    }
                };
                let base = format!("{label}|{module}");
                let n = seen.entry((sub, base.clone())).or_insert(0);
                *n += 1;
                Named { sub, key: format!("{base}#{n}"), label, module, kernel }
            })
            .collect()
    }

    // ---- measurement: the streams bound ----

    /// MEASUREMENT ONLY: the frame's launches on several CUDA streams by the dependencies
    /// [`Self::learn_streams`] found (off: one stream, the default). Needs indirect
    /// launches read on the GPU.
    pub fn set_streams(&mut self, on: bool) -> Result<(), ExecError> {
        if !on {
            self.wait()?;
            self.stages.streams = None;
            return Ok(());
        }
        if self.stages.streams.is_some() {
            return Ok(());
        }
        assert!(self.stages.pattern.is_some(), "set_streams: learn_streams first");
        self.bind_ctx()?;
        let n: usize = std::env::var("RUBBLE_STAGES_STREAMS").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
        let side = (1..n.max(2))
            .map(|_| result::stream::create(result::stream::StreamKind::NonBlocking).map_err(backend))
            .collect::<Result<Vec<_>, _>>()?;
        let start = result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(backend)?;
        self.stages.streams = Some(Streams { side, events: Vec::new(), start });
        Ok(())
    }

    /// MEASUREMENT ONLY: the census of `windows` (substeps s and s + 1 each) from the
    /// current state, its dependencies kept for [`Self::set_streams`]. The state is
    /// put back afterwards.
    pub fn learn_streams(&mut self, steps: u32, windows: &[u32]) -> Result<(), ExecError> {
        self.census(steps, windows, 3)
    }

    fn run_streams(&mut self, st: &mut Streams, frame: &schedule::Frame) -> Result<(), ExecError> {
        let pattern = self.stages.pattern.clone().expect("learned");
        // Which kinds of dependency the schedule keeps (RUBBLE_STAGES_EDGES, default all
        // three; leaving one out is a measurement of whether it was needed: the replay's
        // state compare decides).
        let kinds_env = std::env::var("RUBBLE_STAGES_EDGES").unwrap_or_else(|_| "raw,war,waw".into());
        let kinds: Vec<&str> = kinds_env.split(',').map(str::trim).collect();
        let names = self.names(frame);
        let n = frame.launches.len();
        while st.events.len() < n {
            st.events.push(result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(backend)?);
        }
        let main = self.stream;
        let ns = 1 + st.side.len();
        let stream = |t: usize| if t == 0 { main } else { st.side[t - 1] };
        unsafe {
            result::event::record(st.start, main).map_err(backend)?;
            for &s in &st.side {
                result::stream::wait_event(s, st.start, sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT).map_err(backend)?;
            }
        }
        let mut on = vec![0usize; n];
        let mut last: Vec<Option<usize>> = vec![None; ns];
        let mut by: HashMap<(i64, &str), usize> = HashMap::new();
        let mut subs: HashMap<i64, Vec<usize>> = HashMap::new();
        let mut module_last: HashMap<&str, usize> = HashMap::new();
        for (i, (l, nm)) in frame.launches.iter().zip(&names).enumerate() {
            let full = nm.sub < 0 || !nm.kernel || !pattern.deps.contains_key(&nm.key);
            let mut deps: Vec<usize> = Vec::new();
            if full {
                deps.extend(last.iter().flatten());
            } else {
                for (d, k, why) in &pattern.deps[&nm.key] {
                    if !kinds.contains(why) {
                        continue;
                    }
                    if let Some(&j) = by.get(&(nm.sub - d, k.as_str())) {
                        deps.push(j);
                    }
                }
                if !pattern.cross.contains(&nm.key) {
                    deps.extend(subs.get(&(nm.sub - 1)).into_iter().flatten());
                }
                deps.extend(subs.get(&(nm.sub - 2)).into_iter().flatten());
                // (Anything before the first substep.)
                deps.extend(subs.get(&-1).into_iter().flatten());
                if let Some(&j) = module_last.get(nm.module.as_str()) {
                    deps.push(j);
                }
            }
            let chosen = if full {
                0
            } else {
                (0..ns)
                    .filter(|&t| last[t].is_some_and(|l| deps.contains(&l)))
                    .max_by_key(|&t| last[t])
                    .or_else(|| (0..ns).min_by_key(|&t| last[t].map_or(-1, |l| l as i64)))
                    .expect("a stream")
            };
            for t in 0..ns {
                if t == chosen {
                    continue;
                }
                if let Some(&j) = deps.iter().filter(|&&j| on[j] == t).max() {
                    unsafe { result::stream::wait_event(stream(chosen), st.events[j], sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT) }
                        .map_err(backend)?;
                }
            }
            self.stream = stream(chosen);
            let r = self.run_one(&l.op, &frame.kind);
            self.stream = main;
            r?;
            unsafe { result::event::record(st.events[i], stream(chosen)) }.map_err(backend)?;
            on[i] = chosen;
            last[chosen] = Some(i);
            by.insert((nm.sub, nm.key.as_str()), i);
            subs.entry(nm.sub).or_default().push(i);
            module_last.insert(nm.module.as_str(), i);
        }
        for t in 1..ns {
            if let Some(j) = last[t] {
                unsafe { result::stream::wait_event(main, st.events[j], sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT) }
                    .map_err(backend)?;
            }
        }
        if std::env::var("RUBBLE_STAGES_TRACE").as_deref() == Ok("1") && !TRACED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let used = (0..ns).filter(|&t| on.contains(&t)).count();
            println!("streams: {n} launches on {used} of {ns} streams");
        }
        Ok(())
    }

    // ---- measurement: the census ----

    fn stage_bufs(&self) -> Vec<(sys::CUdeviceptr, u64)> {
        let mut out: Vec<(sys::CUdeviceptr, u64)> = (0..BIND_COUNT).map(|b| (self.bufs[b], self.sizes[b])).collect();
        out.extend(ARG_BUFS.iter().map(|b| self.arg_bufs[b]));
        out
    }

    fn capture(&self) -> Result<Vec<Vec<u32>>, ExecError> {
        self.bind_ctx()?;
        let mut out = Vec::new();
        for (ptr, bytes) in self.stage_bufs() {
            let mut v = vec![0u32; (bytes / 4) as usize];
            unsafe {
                result::memcpy_dtoh_async(bytemuck::cast_slice_mut::<u32, u8>(&mut v), ptr, self.stream).map_err(backend)?;
            }
            out.push(v);
        }
        unsafe { result::stream::synchronize(self.stream) }.map_err(backend)?;
        Ok(out)
    }

    /// Put `x` on the device where it differs from `mirror` (what the device holds).
    fn put(&self, x: &[Vec<u32>], mirror: &mut [Vec<u32>]) -> Result<(), ExecError> {
        for (b, (ptr, _)) in self.stage_bufs().into_iter().enumerate() {
            if x[b] != mirror[b] {
                unsafe { result::memcpy_htod_async(ptr, bytemuck::cast_slice::<u32, u8>(&x[b]), self.stream) }.map_err(backend)?;
                mirror[b].copy_from_slice(&x[b]);
            }
        }
        unsafe { result::stream::synchronize(self.stream) }.map_err(backend)
    }

    /// GPU milliseconds of what `f` queues (events around it on the stream; waits).
    fn timed(&mut self, f: impl FnOnce(&mut Self) -> Result<(), ExecError>) -> Result<f64, ExecError> {
        let a = result::event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).map_err(backend)?;
        let b = result::event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).map_err(backend)?;
        unsafe { result::event::record(a, self.stream) }.map_err(backend)?;
        f(self)?;
        unsafe { result::event::record(b, self.stream) }.map_err(backend)?;
        unsafe { result::stream::synchronize(self.stream) }.map_err(backend)?;
        let ms = f64::from(unsafe { result::event::elapsed(a, b) }.map_err(backend)?);
        unsafe {
            let _ = result::event::destroy(a);
            let _ = result::event::destroy(b);
        }
        Ok(ms)
    }

    /// The measurement patch's `rubble_reps` (workgroups walked that many times by the
    /// indirect entry); false when this build has no such global.
    fn set_reps(&mut self, key: &Key, n: u32) -> Result<bool, ExecError> {
        self.load(key)?;
        let module = self.kernels[key].module;
        match unsafe { result::module::get_global(module, CString::new("rubble_reps").expect("name")) } {
            Ok((ptr, _)) => {
                unsafe { result::memcpy_htod_sync(ptr, &n.to_le_bytes()) }.map_err(backend)?;
                Ok(true)
            }
            Err(_) => Ok(false),
        }
    }

    /// MEASUREMENT ONLY: the census of each window (substeps s and s + 1) of the next
    /// frame of `steps` steps from the current state; `reps` timings a variant. Prints
    /// `census ...` lines; keeps the dependencies for [`Self::set_streams`]; puts the
    /// state back.
    pub fn census(&mut self, steps: u32, windows: &[u32], reps: u32) -> Result<(), ExecError> {
        let was = self.stages.streams.take();
        let snap = self.snapshot()?;
        let zero = unsafe { result::malloc_sync(16) }.map_err(backend)?;
        unsafe { result::memset_d8_sync(zero, 0, 16) }.map_err(backend)?;
        let mut pattern = self.stages.pattern.take().unwrap_or_default();
        let r = (|| -> Result<(), ExecError> {
            for &w in windows {
                self.census_window(&snap, steps, w, reps.max(1), zero, &mut pattern)?;
            }
            Ok(())
        })();
        unsafe {
            let _ = result::free_sync(zero);
        }
        self.restore(&snap)?;
        self.stages.pattern = Some(pattern);
        self.stages.streams = was;
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn census_window(
        &mut self,
        snap: &super::CudaSnapshot,
        steps: u32,
        w: u32,
        reps: u32,
        zero: sys::CUdeviceptr,
        pattern: &mut Pattern,
    ) -> Result<(), ExecError> {
        let (w0, w1) = (i64::from(w), i64::from(w) + 1);
        self.restore(snap)?;
        let frame = self.plan_frame(steps);
        let names = self.names(&frame);
        let win: Vec<usize> = (0..names.len()).filter(|&i| names[i].sub == w0 || names[i].sub == w1).collect();
        if win.is_empty() {
            println!("census window s{w}: no launches (the frame has {} launches)", names.len());
            return Ok(());
        }
        // 1. Each launch's time in sequence; 1b. the in-sequence variants.
        let seq = self.census_in_sequence(snap, steps)?;
        if std::env::var("RUBBLE_STAGES_SEQ_VARIANTS").as_deref() == Ok("1") {
            self.census_seq_variants(snap, steps, &win, &names)?;
        }
        // 2. The frame again up to the window, then each launch of the window alone.
        self.restore(snap)?;
        let frame = self.plan_frame(steps);
        self.upload_params(&frame)?;
        for l in &frame.launches[..win[0]] {
            self.run_one(&l.op, &frame.kind)?;
        }
        unsafe { result::stream::synchronize(self.stream) }.map_err(backend)?;
        let s0 = self.capture()?;
        let mut mirror = s0.clone();
        let rows = self.census_alone(&frame, &win, &s0, &mut mirror, reps, zero)?;
        let dep = self.census_deps(&frame, &win, &rows, &s0, &mut mirror)?;
        census_report(w, &names, &win, &rows, &seq, &dep, pattern, self.stage_bufs());
        Ok(())
    }

    fn upload_params(&self, frame: &schedule::Frame) -> Result<(), ExecError> {
        unsafe { result::memcpy_htod_async(self.bufs[super::BIND_PARAMS as usize], &frame.params, self.stream) }.map_err(backend)
    }

    /// The census's step 1: the GPU warmed, then the frame with an event pair around each
    /// launch (each one's time in sequence).
    fn census_in_sequence(&mut self, snap: &super::CudaSnapshot, steps: u32) -> Result<Vec<f64>, ExecError> {
        // (The GPU at its working clock first: a T4 left idle runs several times slower.)
        let warm = std::env::var("RUBBLE_STAGES_WARM_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(1000.0f64);
        let t = std::time::Instant::now();
        while t.elapsed().as_secs_f64() * 1e3 < warm {
            self.restore(snap)?;
            for _ in 0..4 {
                self.frame(steps)?;
            }
            self.wait()?;
        }
        self.restore(snap)?;
        let frame = self.plan_frame(steps);
        self.upload_params(&frame)?;
        let mut seq = vec![0.0f64; frame.launches.len()];
        let mut stamps = Vec::new();
        for l in &frame.launches {
            let a = result::event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).map_err(backend)?;
            let b = result::event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).map_err(backend)?;
            unsafe { result::event::record(a, self.stream) }.map_err(backend)?;
            self.run_one(&l.op, &frame.kind)?;
            unsafe { result::event::record(b, self.stream) }.map_err(backend)?;
            stamps.push((a, b));
        }
        unsafe { result::stream::synchronize(self.stream) }.map_err(backend)?;
        for (i, (a, b)) in stamps.into_iter().enumerate() {
            seq[i] = f64::from(unsafe { result::event::elapsed(a, b) }.map_err(backend)?);
            unsafe {
                let _ = result::event::destroy(a);
                let _ = result::event::destroy(b);
            }
        }
        Ok(seq)
    }

    /// The census's step 1b (RUBBLE_STAGES_SEQ_VARIANTS=1).
    fn census_seq_variants(&mut self, snap: &super::CudaSnapshot, steps: u32, win: &[usize], names: &[Named]) -> Result<(), ExecError> {
        // 1b. RUBBLE_STAGES_SEQ_VARIANTS=1: each launch of the window timed in sequence (the
        //     frame queued up to it, no wait) as is (a), with its workgroups walked twice in one
        //     launch (b, the rubble_reps patch), launched twice in a row (c), and as an empty
        //     indirect launch (z): every variant on the launch's exact input.
        {
            let zero_buf = unsafe { result::malloc_sync(16) }.map_err(backend)?;
            unsafe { result::memset_d8_sync(zero_buf, 0, 16) }.map_err(backend)?;
            for &k in win {
                let mut out: Vec<String> = Vec::new();
                for v in ["a", "b", "c", "z"] {
                    let mut times = Vec::new();
                    for _ in 0..3 {
                        self.restore(snap)?;
                        let fr = self.plan_frame(steps);
                        self.upload_params(&fr)?;
                        for l in &fr.launches[..k] {
                            self.run_one(&l.op, &fr.kind)?;
                        }
                        let op = fr.launches[k].op;
                        let kind = fr.kind;
                        let res = self.resolve(&op, &kind)?;
                        let Resolved::Kernel { key, grid, copy, args, .. } = res else { break };
                        if v == "b" && !self.set_reps(&key, 1)? {
                            break;
                        }
                        if v == "b" {
                            self.reps_async(&key, 2)?;
                        }
                        let t = self.timed(|x| match v {
                            "a" | "b" => x.launch(key.clone(), grid, copy, args),
                            "c" => {
                                x.launch(key.clone(), grid, copy, args)?;
                                x.launch(key.clone(), grid, copy, args)
                            }
                            _ => match grid {
                                Launch::Indirect(_) => x.launch(key.clone(), Launch::Indirect(zero_buf), copy, args),
                                Launch::Groups(_) => Ok(()),
                            },
                        })?;
                        if v == "b" {
                            self.reps_async(&key, 1)?;
                        }
                        times.push(t);
                    }
                    if times.is_empty() {
                        out.push(format!("{v} -"));
                    } else {
                        times.sort_by(f64::total_cmp);
                        out.push(format!("{v} {:.1}", times[times.len() / 2] * 1e3));
                    }
                }
                println!("census seqvar s{} {} [{}]: {} us", names[k].sub, names[k].label, names[k].module, out.join(" "));
            }
            unsafe {
                let _ = result::free_sync(zero_buf);
            }
        }
        Ok(())
    }

    /// The census's step 2: each launch of the window alone from its exact state (the
    /// device at the window's start, `s0`), its variants and its writes.
    fn census_alone(
        &mut self,
        frame: &schedule::Frame,
        win: &[usize],
        s0: &[Vec<u32>],
        mirror: &mut Vec<Vec<u32>>,
        reps: u32,
        zero: sys::CUdeviceptr,
    ) -> Result<Vec<Row>, ExecError> {
        let mut cur = s0.to_vec();
        let diff = |a: &[Vec<u32>], b: &[Vec<u32>]| -> Vec<Write> {
            let mut out = Vec::new();
            for (k, (x, y)) in a.iter().zip(b).enumerate() {
                if x != y {
                    out.extend(x.iter().zip(y).enumerate().filter(|(_, (p, q))| p != q).map(|(i, (p, q))| (k, i, *p, *q)));
                }
            }
            out
        };
        let mut rows: Vec<Row> = Vec::new();
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        for &i in win {
            let op = frame.launches[i].op;
            let kind = frame.kind;
            let res = self.resolve(&op, &kind)?;
            let groups = match &res {
                Resolved::Kernel { spec: Grid::Groups(n), .. } => Some(u64::from(*n)),
                Resolved::Kernel { spec: Grid::Indirect(buf, off), .. } => {
                    let v = &cur[buf_index(*buf)];
                    let at = (*off / 4) as usize;
                    Some(u64::from(v[at]) * u64::from(v[at + 1]) * u64::from(v[at + 2]))
                }
                Resolved::Copy { .. } => None,
            };
            // As is, `reps` times from the same state.
            let mut times = Vec::new();
            let mut first: Option<Vec<Vec<u32>>> = None;
            let mut nondet = false;
            let mut unstable: HashSet<(usize, usize)> = HashSet::new();
            for r in 0..reps {
                self.put(&cur, mirror)?;
                times.push(self.timed(|x| x.run_one(&op, &kind))?);
                // (Every run captured: words that differ between runs from one state are
                // the launch's own order-dependent scratch, left out of the dependency
                // tests.)
                let got = self.capture()?;
                mirror.clone_from(&got);
                match &first {
                    None => first = Some(got),
                    Some(f) => {
                        if *f != got {
                            nondet = true;
                            for (b, (x, y)) in f.iter().zip(&got).enumerate() {
                                if x != y {
                                    unstable.extend(x.iter().zip(y).enumerate().filter(|(_, (p, q))| p != q).map(|(i, _)| (b, i)));
                                }
                            }
                        }
                    }
                }
            }
            let after = first.expect("one run");
            let writes = diff(&cur, &after);
            // The device holds what the last timed run left (`mirror` is exact after
            // the last capture; between captures the runs wrote only `writes`' buffers).
            let touched: HashSet<usize> = writes.iter().map(|w| w.0).collect();
            let restore = |x: &mut Self, mirror: &mut Vec<Vec<u32>>| -> Result<(), ExecError> {
                // (A variant may have written the launch's buffers; mark them stale.)
                for &b in &touched {
                    mirror[b].iter_mut().for_each(|v| *v = !*v);
                }
                x.put(&cur, mirror)
            };
            // Launched twice in a row (time only: the second runs on the first's result).
            restore(self, mirror)?;
            let twice = median((0..reps).map(|_| {
                restore(self, mirror)?;
                self.timed(|x| {
                    x.run_one(&op, &kind)?;
                    x.run_one(&op, &kind)
                })
            }).collect::<Result<Vec<_>, _>>()?);
            let (mut zero_t, mut exact_t, mut reps2_t) = (None, None, None);
            if let Resolved::Kernel { key, grid: Launch::Indirect(_), copy, args, spec, .. } = res {
                // The indirect entry with no workgroups: its launch and the counts' read.
                let mut v = Vec::new();
                for _ in 0..reps {
                    restore(self, mirror)?;
                    let k = key.clone();
                    v.push(self.timed(|x| x.launch(k, Launch::Indirect(zero), copy, args))?);
                }
                zero_t = Some(median(v));
                // The plain entry at the exact grid (as a host that read the counts back).
                if let Grid::Indirect(buf, off) = spec {
                    let vv = &cur[buf_index(buf)];
                    let at = (off / 4) as usize;
                    let g = (vv[at], vv[at + 1], vv[at + 2]);
                    if u64::from(g.0) * u64::from(g.1) * u64::from(g.2) > 0 {
                        let mut v = Vec::new();
                        for _ in 0..reps {
                            restore(self, mirror)?;
                            let k = key.clone();
                            v.push(self.timed(|x| x.launch(k, Launch::Groups(g), copy, args))?);
                        }
                        exact_t = Some(median(v));
                    }
                }
                // The measurement patch: every workgroup walked twice in one launch.
                if self.set_reps(&key, 2)? {
                    let mut v = Vec::new();
                    for _ in 0..reps {
                        restore(self, mirror)?;
                        v.push(self.timed(|x| x.run_one(&op, &kind))?);
                    }
                    self.set_reps(&key, 1)?;
                    reps2_t = Some(median(v));
                }
            }
            // Leave the device at the state after this launch.
            for &b in &touched {
                mirror[b].iter_mut().for_each(|v| *v = !*v);
            }
            self.put(&after, mirror)?;
            cur = after;
            rows.push(Row { groups, alone: median(times), twice, zero: zero_t, exact: exact_t, reps2: reps2_t, nondet, writes, unstable });
        }
        Ok(rows)
    }

    /// The census's step 3: read after write (undo j's writes before i), write after read
    /// (apply i's writes before j), write after write (a word both write).
    fn census_deps(
        &mut self,
        frame: &schedule::Frame,
        win: &[usize],
        rows: &[Row],
        s0: &[Vec<u32>],
        mirror: &mut Vec<Vec<u32>>,
    ) -> Result<Vec<Vec<&'static str>>, ExecError> {
        let n = win.len();
        let mut dep = vec![vec![""; n]; n];
        let maps: Vec<HashMap<(usize, usize), u32>> =
            rows.iter().map(|r| r.writes.iter().map(|&(b, i, _, new)| ((b, i), new)).collect()).collect();
        for a in 0..n {
            for c in a + 1..n {
                if rows[a].writes.iter().any(|&(b, i, _, _)| maps[c].contains_key(&(b, i))) {
                    dep[c][a] = "waw";
                }
            }
        }
        // Read after write.
        let mut si = s0.to_vec();
        for c in 0..n {
            for a in 0..c {
                if !dep[c][a].is_empty() || rows[a].writes.is_empty() {
                    continue;
                }
                let undo: Vec<Write> = rows[a].writes.iter().copied().filter(|&(b, i, _, new)| si[b][i] == new).collect();
                if undo.is_empty() {
                    continue;
                }
                for &(b, i, old, _) in &undo {
                    si[b][i] = old;
                }
                if self.differs(&frame.launches[win[c]].op, &frame.kind, &si, mirror, &maps[c], &rows[c].unstable)? {
                    dep[c][a] = "raw";
                }
                for &(b, i, _, new) in &undo {
                    si[b][i] = new;
                }
            }
            for &(b, i, _, new) in &rows[c].writes {
                si[b][i] = new;
            }
        }
        // Write after read.
        let mut sj = s0.to_vec();
        for a in 0..n {
            for c in a + 1..n {
                if !dep[c][a].is_empty() || rows[c].writes.is_empty() {
                    continue;
                }
                let saved: Vec<Write> = rows[c].writes.iter().map(|&(b, i, _, new)| (b, i, sj[b][i], new)).collect();
                for &(b, i, _, new) in &saved {
                    sj[b][i] = new;
                }
                if self.differs(&frame.launches[win[a]].op, &frame.kind, &sj, mirror, &maps[a], &rows[a].unstable)? {
                    dep[c][a] = "war";
                }
                for &(b, i, old, _) in &saved {
                    sj[b][i] = old;
                }
            }
            for &(b, i, _, new) in &rows[a].writes {
                sj[b][i] = new;
            }
        }
        Ok(dep)
    }
    /// Whether launch `op` from state `x` writes other words or values than `want`
    /// (its writes from the frame's own state).
    fn differs(
        &mut self,
        op: &Op,
        kind: &FrameKind,
        x: &[Vec<u32>],
        mirror: &mut Vec<Vec<u32>>,
        want: &HashMap<(usize, usize), u32>,
        unstable: &HashSet<(usize, usize)>,
    ) -> Result<bool, ExecError> {
        self.put(x, mirror)?;
        self.run_one(op, kind)?;
        let got = self.capture()?;
        let mut n = 0usize;
        for (b, (p, q)) in x.iter().zip(&got).enumerate() {
            if p == q {
                continue;
            }
            for (i, (u, v)) in p.iter().zip(q).enumerate() {
                if u != v && !unstable.contains(&(b, i)) {
                    n += 1;
                    if want.get(&(b, i)) != Some(v) {
                        mirror.clone_from_slice(&got);
                        return Ok(true);
                    }
                }
            }
        }
        mirror.clone_from_slice(&got);
        Ok(n != want.keys().filter(|k| !unstable.contains(k)).count())
    }
}

/// One launch of a census window, alone.
struct Row {
    groups: Option<u64>,
    alone: f64,
    twice: f64,
    zero: Option<f64>,
    exact: Option<f64>,
    reps2: Option<f64>,
    nondet: bool,
    writes: Vec<Write>,
    unstable: HashSet<(usize, usize)>,
}

/// The census's steps 4 and 5: the report, and the dependencies kept by key.
#[allow(clippy::too_many_arguments)]
fn census_report(
    w: u32,
    names: &[Named],
    win: &[usize],
    rows: &[Row],
    seq: &[f64],
    dep: &[Vec<&'static str>],
    pattern: &mut Pattern,
    bufs: Vec<(sys::CUdeviceptr, u64)>,
) {
    let (w0, w1) = (i64::from(w), i64::from(w) + 1);
    let n = win.len();
    let frame_sum: f64 = seq.iter().sum();
        let us = |ms: f64| ms * 1e3;
        println!(
            "census window s{w}: {n} launches of {} in the frame (sum in sequence {:.3} ms a frame); buffers {}",
            names.len(),
            frame_sum,
            NAMES.iter().zip(bufs.iter().copied()).map(|(nm, (_, b))| format!("{nm} {:.1}MB", b as f64 / 1e6)).collect::<Vec<_>>().join(", ")
        );
        let mut level = vec![0usize; n];
        let mut cp = vec![0.0f64; n];
        let mut cp_seq = vec![0.0f64; n];
        let mut sub_level = vec![0usize; n];
        for c in 0..n {
            let deps: Vec<usize> = (0..c).filter(|&a| !dep[c][a].is_empty()).collect();
            level[c] = 1 + deps.iter().map(|&a| level[a]).max().unwrap_or(0);
            cp[c] = rows[c].alone + deps.iter().map(|&a| cp[a]).fold(0.0, f64::max);
            cp_seq[c] = seq[win[c]] + deps.iter().map(|&a| cp_seq[a]).fold(0.0, f64::max);
            let same: Vec<usize> = deps.iter().copied().filter(|&a| names[win[a]].sub == names[win[c]].sub).collect();
            sub_level[c] = 1 + same.iter().map(|&a| sub_level[a]).max().unwrap_or(0);
        }
        for (c, row) in rows.iter().enumerate() {
            let nm = &names[win[c]];
            let mut bufs: Vec<(usize, usize, usize, usize)> = Vec::new();
            for &(b, i, _, _) in &row.writes {
                match bufs.iter_mut().find(|x| x.0 == b) {
                    Some(x) => {
                        x.1 += 1;
                        x.2 = x.2.min(i);
                        x.3 = x.3.max(i);
                    }
                    None => bufs.push((b, 1, i, i)),
                }
            }
            let deps: Vec<String> = (0..c).filter(|&a| !dep[c][a].is_empty()).map(|a| format!("L{a}:{}", dep[c][a])).collect();
            let opt = |v: Option<f64>| v.map_or("-".to_string(), |t| format!("{:.1}", us(t)));
            println!(
                "census L{c} s{} {} [{}] groups {} | seq {:.1} alone {:.1} twice {:.1} zero {} exact {} reps2 {} us | level {} sublevel {} | writes {}{} | deps {}",
                nm.sub,
                nm.label,
                nm.module,
                row.groups.map_or("-".into(), |g| g.to_string()),
                us(seq[win[c]]),
                us(row.alone),
                us(row.twice),
                opt(row.zero),
                opt(row.exact),
                opt(row.reps2),
                level[c],
                sub_level[c],
                if bufs.is_empty() { "none".to_string() } else {
                    bufs.iter().map(|(b, k, lo, hi)| format!("{} {k}w [{lo}..{hi}]", NAMES[*b])).collect::<Vec<_>>().join(", ")
                },
                if row.nondet { format!(" ({} words vary run to run)", row.unstable.len()) } else { String::new() },
                if deps.is_empty() { "none".into() } else { deps.join(" ") }
            );
        }
        for s in [w0, w1] {
            let idx: Vec<usize> = (0..n).filter(|&c| names[win[c]].sub == s).collect();
            let sum: f64 = idx.iter().map(|&c| rows[c].alone).sum();
            let sum_seq: f64 = idx.iter().map(|&c| seq[win[c]]).sum();
            let worked = idx.iter().filter(|&&c| rows[c].groups.is_some_and(|g| g > 0)).count();
            let depth = idx.iter().map(|&c| sub_level[c]).max().unwrap_or(0);
            // The substep's own critical path (dependencies inside it).
            let mut cps = vec![0.0f64; n];
            let mut cps_seq = vec![0.0f64; n];
            for &c in &idx {
                let same: Vec<usize> = (0..c).filter(|&a| !dep[c][a].is_empty() && names[win[a]].sub == s).collect();
                cps[c] = rows[c].alone + same.iter().map(|&a| cps[a]).fold(0.0, f64::max);
                cps_seq[c] = seq[win[c]] + same.iter().map(|&a| cps_seq[a]).fold(0.0, f64::max);
            }
            let crit = idx.iter().map(|&c| cps[c]).fold(0.0, f64::max);
            let crit_seq = idx.iter().map(|&c| cps_seq[c]).fold(0.0, f64::max);
            let widths: Vec<usize> = (1..=depth).map(|d| idx.iter().filter(|&&c| sub_level[c] == d).count()).collect();
            println!(
                "census substep s{s}: {} launches ({worked} with workgroups), depth {depth} (widths {widths:?}); alone: sum {:.1} us, critical path {:.1} us; in sequence: sum {:.1} us, critical path {:.1} us",
                idx.len(),
                us(sum),
                us(crit),
                us(sum_seq),
                us(crit_seq)
            );
        }
        let depth = level.iter().max().copied().unwrap_or(0);
        let crit = cp.iter().fold(0.0f64, |a, &b| a.max(b));
        let crit_seq = cp_seq.iter().fold(0.0f64, |a, &b| a.max(b));
        println!(
            "census window s{w}..s{}: depth {depth} of {n} launches; critical path alone {:.1} of {:.1} us, in sequence {:.1} of {:.1} us",
            w + 1,
            us(crit),
            us(rows.iter().map(|r| r.alone).sum::<f64>()),
            us(crit_seq),
            us(win.iter().map(|&i| seq[i]).sum::<f64>())
        );
        // 5. Keep the dependencies by key (the streams bound).
        for c in 0..n {
            let nc = &names[win[c]];
            let set = pattern.deps.entry(nc.key.clone()).or_default();
            for a in (0..c).filter(|&a| !dep[c][a].is_empty()) {
                let na = &names[win[a]];
                set.insert((nc.sub - na.sub, na.key.clone(), dep[c][a]));
            }
            if nc.sub == w1 {
                pattern.cross.insert(nc.key.clone());
            }
        }
}
