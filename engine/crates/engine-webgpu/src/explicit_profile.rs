//! Measurement: an explicit frame with each dispatch in its own timed pass
//! (`ExplicitBeamsGpu::profile_dispatches`), its timestamps decoded per label. Split
//! out so a browser host can map the copy without blocking
//! (`ExplicitBeamsGpu::profile_dispatches_staged`, then [`ProfileStaged::rows`]).

use engine_exec::explicit_plan::schedule::{self, FrameKind, Launch, Op};
use engine_exec::explicit_plan::{self as plan, Cmd};

/// How [`super::ExplicitBeamsGpu::profile_launches`] times a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchTiming {
    /// Every launch its own timed compute pass named by its kernel entry, one command
    /// buffer (Apple GPUs sample timestamps only at pass boundaries).
    Passes = 1,
    /// The same, each pass also in its own command buffer, waited for before the next
    /// is submitted: every launch alone on an idle GPU (a kernel replay's conditions).
    Alone = 2,
}

/// One frame launch by launch ([`super::ExplicitBeamsGpu::profile_launches`]).
#[derive(Clone, Debug)]
pub struct LaunchProfile {
    /// Each launch in order: its kernel entry (the manifest's, as every host names it)
    /// and its GPU ms (`None`: an empty indirect dispatch, nothing stamped).
    pub launches: Vec<(&'static str, Option<f64>)>,
    /// The first pass's begin to the last kept pass's end, ms.
    pub span_ms: f64,
    /// The union of the kept passes' intervals, ms.
    pub busy_ms: f64,
}

/// What one timed pass costs on its own, ms: the estimate a wall split subtracts.
/// Measured on Apple M-series Metal (perf-burn-down.md "The 8-car lab frame in wall
/// time"): a 34-launch class costs about 0.10 ms more in its own passes than inside the
/// frame.
pub const WALL_PASS_COST_MS: f64 = 0.003;

/// The line every per-dispatch profile prints beside its table.
pub const PER_DISPATCH_NOTE: &str = "note: per-dispatch times are isolated-pass times; they overstate one-workgroup launches (no overlap with neighbours). For wall time by class use --ab-wall (PROFILE_SPLIT=wall); see docs/profiling-metal.md";

/// One class of a wall split ([`WallProfile`]).
#[derive(Clone, Debug)]
pub struct WallRow {
    pub class: &'static str,
    /// GPU ms of its kept passes.
    pub ms: f64,
    pub passes: u32,
    pub launches: u32,
    /// Its passes with nothing stamped (their end outside the frame; see `stamped`).
    pub empty: u32,
}

/// One frame by dispatch class ([`super::ExplicitBeamsGpu::profile_wall`]).
#[derive(Clone, Debug)]
pub struct WallProfile {
    /// The classes in first-seen order.
    pub rows: Vec<WallRow>,
    pub passes: u32,
    pub empty: u32,
    /// The first pass's begin to the last kept pass's end, ms.
    pub span_ms: f64,
    /// The union of the kept passes' intervals, ms.
    pub busy_ms: f64,
}

/// A wall split while its frame is encoded ([`super::ExplicitBeamsGpu::profile_wall`]).
pub(super) struct Wall {
    classes: Vec<(&'static str, &'static str)>,
    /// Each timed pass's launches, in order.
    counts: Vec<u32>,
}

/// The encoder's timed pass: a labelled compute pass with its timestamps.
type TimedPass<'a> = dyn FnMut(&mut wgpu::CommandEncoder, &'static str, &mut dyn FnMut(&mut wgpu::ComputePass)) + 'a;

impl Wall {
    /// One run of launches (those between two copies): consecutive launches of one class
    /// in one timed pass, the run's order unchanged.
    pub(super) fn encode(
        &mut self,
        gpu: &super::ExplicitBeamsGpu,
        enc: &mut wgpu::CommandEncoder,
        run: &[Launch],
        alt: Option<&super::AltPipes>,
        timed_pass: &mut TimedPass,
    ) {
        let classes = &self.classes;
        let class = |l: &Launch| {
            let lab = super::op_label(&l.op);
            classes.iter().find(|c| c.0 == lab).map_or(lab, |c| c.1)
        };
        for chunk in run.chunk_by(|a, b| class(a) == class(b)) {
            self.counts.push(chunk.len() as u32);
            timed_pass(enc, class(&chunk[0]), &mut |pass| {
                for l in chunk {
                    gpu.launch(pass, l.op, alt);
                }
            });
        }
    }
}

/// A wall split's classes from `spec`: a preset name, or `label=class|label=class|…`
/// (launch labels as the per-dispatch profile prints them). Presets: `label` (empty: each
/// label its own class) and `split` (the self split and split group frame: car, self
/// walk, self pairs, self rest, levels, front). Strings are leaked: parse once a process.
pub fn wall_classes(spec: &str) -> Vec<(&'static str, &'static str)> {
    const SPLIT: &[(&str, &str)] = &[
        ("explicit self step", "car"),
        ("explicit self walk", "self-walk"),
        ("explicit self pairs", "self-pairs"),
        ("explicit self members' hits", "self-rest"),
        ("explicit self solo hits", "self-rest"),
        ("explicit split levels", "levels"),
        ("explicit levels' plan", "levels"),
        ("explicit levels' snapshot", "levels"),
        ("explicit levels' hits", "levels"),
        ("explicit levels' residuals", "levels"),
        ("explicit levels' end", "levels"),
        ("explicit fleet sorted copy", "front"),
        ("explicit fleet owners' parts", "front"),
        ("explicit fleet triangles, points", "front"),
        ("explicit fleet grids", "front"),
        ("explicit fleet listed prefix", "front"),
        ("explicit fleet walk", "front"),
        ("explicit fleet pairs' prefix", "front"),
        ("explicit fleet pairs", "front"),
        ("explicit fleet throttles", "front"),
        ("explicit fleet scans", "front"),
    ];
    match spec.trim() {
        "" | "1" | "label" => Vec::new(),
        "split" => SPLIT.to_vec(),
        s => s
            .split('|')
            .filter_map(|p| {
                let (l, c) = p.rsplit_once('=')?;
                let leak = |x: &str| -> &'static str { Box::leak(x.trim().to_string().into_boxed_str()) };
                Some((leak(l), leak(c)))
            })
            .collect(),
    }
}

/// The entry point of plan module `name` (its own name when the manifest has no entry).
fn module_entry(name: &'static str) -> &'static str {
    if let Some(m) = plan::MODULES.iter().find(|m| m.name == name) {
        return m.entry;
    }
    plan::surface_split_modules().into_iter().find(|m| m.name == name).map_or(name, |m| m.entry)
}

impl super::ExplicitBeamsGpu {
    /// The kernel entry launch `op` runs (plan commands: their module's entry; the split
    /// paths: [`schedule::split_launch`]): the name CUDA's profiler shows, less its `_gs`.
    pub(super) fn launch_entry(&self, op: &Op, kind: &FrameKind) -> &'static str {
        let (aero, lanes) = (self.layout.aero, self.layout.lanes);
        match op {
            Op::Cmd(Cmd::Dispatch { kernel, .. } | Cmd::Indirect { kernel, .. }) => {
                module_entry(kernel.module_for(aero, lanes, self.layout.surface))
            }
            Op::Cmd(Cmd::Copy { .. }) => "copy",
            op => schedule::split_launch(op, aero, lanes, kind).map_or("(split launch)", |s| s.entry),
        }
    }

    /// Submit what `enc` holds and wait for it, then go on in a new encoder (each launch
    /// alone: the GPU idle before it, as a kernel replay runs it).
    pub(super) fn submit_alone(&self, enc: &mut wgpu::CommandEncoder) {
        let done = std::mem::replace(enc, self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default()));
        self.queue.submit([done.finish()]);
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Measurement only (never in the sim loop's default path): one frame of `steps`
    /// steps as it would run now, timed by [`LaunchTiming`]. The frame advances the fleet
    /// as an ordinary frame does. `None` without timestamp queries or past 2,048 passes.
    /// Waits.
    pub fn profile_launches(&mut self, steps: u32, how: LaunchTiming) -> Option<LaunchProfile> {
        if !self.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) || self.layout.spans.is_empty() || steps == 0 {
            return None;
        }
        const CAP: u32 = 2048;
        let set = self.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("explicit-beams-launch-profile"),
            ty: wgpu::QueryType::Timestamp,
            count: 2 * CAP,
        });
        let buffer = |usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("explicit-beams-launch-profile"),
                size: u64::from(2 * CAP) * 8,
                usage,
                mapped_at_creation: false,
            })
        };
        let resolve = buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
        let staging = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        self.launch_timing = how as u8;
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let (read, labels) = self.encode(&mut enc, steps, None, Some((&set, 0, CAP)));
        self.launch_timing = 0;
        let n = labels.len() as u32;
        if n > 0 {
            enc.resolve_query_set(&set, 0..2 * n, &resolve, 0);
            enc.copy_buffer_to_buffer(&resolve, 0, &staging, 0, u64::from(2 * n) * 8);
        }
        self.queue.submit([enc.finish()]);
        self.frame_submitted(read);
        if n == 0 || n == CAP {
            self.wait();
            return None;
        }
        let period = f64::from(self.queue.get_timestamp_period()) * 1e-6;
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().expect("map").expect("map ok");
        let (launches, span_ms, busy_ms) = {
            let raw = staging.slice(..).get_mapped_range().expect("mapped");
            launches_of(&bytemuck::cast_slice::<u8, u64>(&raw)[..2 * n as usize], &labels, period, how == LaunchTiming::Passes)
        };
        staging.unmap();
        self.wait();
        Some(LaunchProfile { launches, span_ms, busy_ms })
    }

    /// Measurement only (never in the sim loop's default path): one frame of `steps`
    /// steps as it would run now, by dispatch class. Consecutive launches of one class
    /// share one timed pass, in the frame's own order; `classes` maps a launch label to
    /// its class (a label not listed is its own class: [`wall_classes`]). No launch is
    /// added, removed or reordered; the passes only split the frame where the class
    /// changes. Each pass adds about [`WALL_PASS_COST_MS`]. The frame advances the fleet
    /// as an ordinary frame does. `None` without timestamp queries or past 2,048 passes.
    /// Waits.
    pub fn profile_wall(&mut self, steps: u32, classes: &[(&'static str, &'static str)]) -> Option<WallProfile> {
        self.wall = Some(Wall { classes: classes.to_vec(), counts: Vec::new() });
        let p = self.profile_launches(steps, LaunchTiming::Passes);
        let counts = self.wall.take().map(|w| w.counts).unwrap_or_default();
        let p = p?;
        let mut rows: Vec<WallRow> = Vec::new();
        let mut empty = 0u32;
        for ((class, ms), n) in p.launches.iter().zip(counts.iter().chain(std::iter::repeat(&0))) {
            let row = match rows.iter_mut().find(|r| r.class == *class) {
                Some(r) => r,
                None => {
                    rows.push(WallRow { class, ms: 0.0, passes: 0, launches: 0, empty: 0 });
                    rows.last_mut().unwrap()
                }
            };
            row.passes += 1;
            row.launches += n;
            match ms {
                Some(ms) => row.ms += ms,
                None => {
                    row.empty += 1;
                    empty += 1;
                }
            }
        }
        Some(WallProfile { rows, passes: p.launches.len() as u32, empty, span_ms: p.span_ms, busy_ms: p.busy_ms })
    }

    /// The device's adapter: its name and backend (profile reports).
    pub fn adapter_summary(&self) -> String {
        let a = self.device.adapter_info();
        format!("{} ({:?})", a.name, a.backend)
    }
}

/// A profiled frame's timestamps, their copy submitted to a MAP_READ buffer.
pub struct ProfileStaged {
    pub(crate) staging: wgpu::Buffer,
    pub(crate) labels: Vec<&'static str>,
    /// ms a tick.
    pub(crate) period: f64,
}

impl ProfileStaged {
    /// The MAP_READ copy (its copy already submitted).
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.staging
    }

    /// Once [`Self::buffer`] is mapped: per label the GPU ms summed over the frame and
    /// its dispatches, in first-seen order, then the span. Unmaps the buffer.
    pub fn rows(&self) -> (Vec<(&'static str, f64, u32)>, f64) {
        let out = {
            let raw = self.staging.slice(..).get_mapped_range().expect("mapped");
            rows_of(bytemuck::cast_slice(&raw), &self.labels, self.period)
        };
        self.staging.unmap();
        out
    }
}

/// The dispatches' begin and end ticks (two a label) per label, and the span.
pub(crate) fn rows_of(
    ticks: &[u64],
    labels: &[&'static str],
    period: f64,
) -> (Vec<(&'static str, f64, u32)>, f64) {
    // Each pass's interval as [`stamped`] reads it: from the previous pass's end when its
    // own begin was not stamped, none when its end was not either.
    let t0 = ticks[0];
    let at = stamped(ticks, labels.len(), period, true);
    let mut out: Vec<(&'static str, f64, u32)> = Vec::new();
    let (mut end, mut empty) = (t0, 0u32);
    for (label, s) in labels.iter().zip(&at) {
        let Some(s) = s else {
            empty += 1;
            continue;
        };
        end = end.max(s.end);
        let ms = (s.end - s.begin) as f64 * period;
        match out.iter_mut().find(|r| r.0 == *label) {
            Some(r) => {
                r.1 += ms;
                r.2 += 1;
            }
            None => out.push((label, ms, 1)),
        }
    }
    if empty > 0 {
        out.push(("(nothing stamped, untimed)", 0.0, empty));
    }
    (out, (end - t0) as f64 * period)
}

/// A timed pass's interval in ticks ([`stamped`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp {
    begin: u64,
    end: u64,
}

/// The intervals of `n` timed passes (two ticks each), in their order. The passes run one
/// after another, so a pass's work lies between the previous pass's end and its own end.
/// Metal stamps every pass's end, but an indirect dispatch's pass often keeps a stale
/// begin (an earlier pass's begin, or an unwritten slot), whether or not the dispatch had
/// work. A begin before the previous end (or after its own end) is read as the previous
/// end (the interval then also holds one pass boundary, about 1 us). A pass whose
/// end lies outside the frame (before the previous end, or a minute past the first begin)
/// has nothing stamped: `None`. (Until 2026-12 a pass whose interval held a shorter
/// pass's was dropped as an empty dispatch: real indirect work, 0.3–0.6 ms a frame on
/// `pile8` and `headon`, went to "between passes", and a stale begin tied with another
/// pass's begin was kept at its full stale length.) `serial`: the passes share one command
/// buffer; otherwise ([`LaunchTiming::Alone`]) a late begin leaves the pass unstamped.
fn stamped(ticks: &[u64], n: usize, period: f64, serial: bool) -> Vec<Option<Stamp>> {
    let t0 = ticks[0];
    let limit = (60_000.0 / period) as u64;
    let mut prev = t0;
    (0..n)
        .map(|i| {
            let (b, e) = (ticks[2 * i], ticks[2 * i + 1]);
            if e < prev || e - t0 >= limit {
                return None;
            }
            let late = b < prev || b > e;
            let s = Stamp { begin: if late { prev } else { b }, end: e };
            prev = e;
            // (Passes in command buffers of their own, waited for in turn: the previous
            // end is not this pass's start, so a late begin leaves it unstamped.)
            (serial || !late).then_some(s)
        })
        .collect()
}

/// One profiled frame launch by launch (`ExplicitBeamsGpu::profile_launches`): each
/// launch's kernel entry and GPU ms (`None`: nothing stamped, [`stamped`]), the span (the
/// first pass's begin to the last stamped pass's end) and the busy time (the stamped
/// passes' intervals, which follow one another: their sum).
pub(crate) fn launches_of(
    ticks: &[u64],
    labels: &[&'static str],
    period: f64,
    serial: bool,
) -> (Vec<(&'static str, Option<f64>)>, f64, f64) {
    let t0 = ticks[0];
    let at = stamped(ticks, labels.len(), period, serial);
    let mut out = Vec::with_capacity(labels.len());
    let (mut busy, mut end) = (0u64, t0);
    for (label, s) in labels.iter().zip(&at) {
        out.push((*label, s.map(|s| (s.end - s.begin) as f64 * period)));
        if let Some(s) = s {
            busy += s.end - s.begin;
            end = s.end;
        }
    }
    (out, (end - t0) as f64 * period, busy as f64 * period)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_of_reads_stale_begins_from_the_previous_end() {
        // 1 tick = 1 ms. Plain sequence: [0,2], [3,5]: span 5, busy 4.
        let (l, span, busy) = launches_of(&[0, 2, 3, 5], &["x", "y"], 1.0, true);
        assert_eq!(l, vec![("x", Some(2.0)), ("y", Some(2.0))]);
        assert_eq!((span, busy), (5.0, 4.0));
        // Metal's indirect passes (the 2026-12 traces): a real one with a stale begin (an
        // earlier pass's, 0) and its end 20 past the previous; an empty one, stale begin,
        // end one boundary later; a pass with an unwritten end (before the previous end);
        // then a plain pass.
        let ticks = [0, 10, 0, 30, 0, 31, 7, 2, 32, 40];
        let (l, span, busy) = launches_of(&ticks, &["a", "b", "c", "d", "e"], 1.0, true);
        assert_eq!(l, vec![("a", Some(10.0)), ("b", Some(20.0)), ("c", Some(1.0)), ("d", None), ("e", Some(8.0))]);
        assert_eq!((span, busy), (40.0, 39.0));
        // Each pass alone (its own command buffer): a late begin is not read from the
        // previous end.
        let (l, _, busy) = launches_of(&ticks, &["a", "b", "c", "d", "e"], 1.0, false);
        assert_eq!(l, vec![("a", Some(10.0)), ("b", None), ("c", None), ("d", None), ("e", Some(8.0))]);
        assert_eq!(busy, 18.0);
        // A stale begin tied with an earlier pass's begin is not kept at its stale length.
        let (rows, span) = rows_of(&[0, 10, 10, 12, 10, 50], &["a", "b", "c"], 1.0);
        assert_eq!(rows, vec![("a", 10.0, 1), ("b", 2.0, 1), ("c", 38.0, 1)]);
        assert_eq!(span, 50.0);
    }
}
