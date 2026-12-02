//! Measurement: an explicit frame with each dispatch in its own timed pass
//! (`ExplicitBeamsGpu::profile_dispatches`), its timestamps decoded per label. Split
//! out so a browser host can map the copy without blocking
//! (`ExplicitBeamsGpu::profile_dispatches_staged`, then [`ProfileStaged::rows`]).

use engine_exec::explicit_plan::schedule::{self, FrameKind, Op};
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
            launches_of(&bytemuck::cast_slice::<u8, u64>(&raw)[..2 * n as usize], &labels, period)
        };
        staging.unmap();
        self.wait();
        Some(LaunchProfile { launches, span_ms, busy_ms })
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
    // A pass whose indirect dispatch was empty has no work to stamp (Metal: its
    // stamps land on its neighbours' work, or are stale). The passes run one after
    // another, so a real pass's interval never holds another's: a pass outside the
    // frame (from the first begin, at most a minute) or whose interval holds a
    // shorter pass's is counted as an empty dispatch, time 0. (An empty pass with a
    // short interval inside a real one is not caught: the table's "between passes"
    // row goes negative by it.)
    let t0 = ticks[0];
    let keep = kept(ticks, labels.len(), period);
    let mut out: Vec<(&'static str, f64, u32)> = Vec::new();
    let (mut end, mut empty) = (t0, 0u32);
    for (i, label) in labels.iter().enumerate() {
        if !keep[i] {
            empty += 1;
            continue;
        }
        end = end.max(ticks[2 * i + 1]);
        let ms = (ticks[2 * i + 1] - ticks[2 * i]) as f64 * period;
        match out.iter_mut().find(|r| r.0 == *label) {
            Some(r) => {
                r.1 += ms;
                r.2 += 1;
            }
            None => out.push((label, ms, 1)),
        }
    }
    if empty > 0 {
        out.push(("(empty dispatches, untimed)", 0.0, empty));
    }
    (out, (end - t0) as f64 * period)
}

/// Which of `n` timed passes (two ticks each) hold their own work. A pass whose indirect
/// dispatch was empty has no work to stamp (Metal: its stamps land on its neighbours'
/// work, or are stale). The passes run one after another, so a real pass's interval
/// never holds another's: a pass outside the frame (from the first begin, at most a
/// minute) or whose interval holds a shorter pass's is counted as an empty dispatch.
fn kept(ticks: &[u64], n: usize, period: f64) -> Vec<bool> {
    let t0 = ticks[0];
    let limit = (60_000.0 / period) as u64;
    let at = |i: usize| (ticks[2 * i], ticks[2 * i + 1]);
    let inside = |i: usize| {
        let (b, e) = at(i);
        b >= t0 && e >= b && e - t0 < limit
    };
    let mut order: Vec<usize> = (0..n).filter(|&i| inside(i) && at(i).1 > at(i).0).collect();
    order.sort_by_key(|&i| at(i).0);
    let mut keep: Vec<bool> = (0..n).map(inside).collect();
    for (k, &i) in order.iter().enumerate() {
        let (b, e) = at(i);
        // (Sorted by begin: a pass held by i begins at or after b and before e.)
        for &j in order[k + 1..].iter().take_while(|&&j| at(j).0 < e) {
            if at(j).1 <= e && at(j).1 - at(j).0 < e - b {
                keep[i] = false;
                break;
            }
        }
    }
    keep
}

/// One profiled frame launch by launch (`ExplicitBeamsGpu::profile_launches`): each
/// launch's kernel entry and GPU ms (`None`: an empty dispatch, nothing stamped), the
/// span (the first pass's begin to the last kept pass's end) and the busy time (the
/// union of the kept passes' intervals).
pub(crate) fn launches_of(
    ticks: &[u64],
    labels: &[&'static str],
    period: f64,
) -> (Vec<(&'static str, Option<f64>)>, f64, f64) {
    let t0 = ticks[0];
    let keep = kept(ticks, labels.len(), period);
    let mut out = Vec::with_capacity(labels.len());
    let mut spans: Vec<(u64, u64)> = Vec::new();
    for (i, label) in labels.iter().enumerate() {
        if keep[i] {
            let (b, e) = (ticks[2 * i], ticks[2 * i + 1]);
            spans.push((b, e));
            out.push((*label, Some((e - b) as f64 * period)));
        } else {
            out.push((*label, None));
        }
    }
    spans.sort_unstable();
    let (mut busy, mut cur): (u64, Option<(u64, u64)>) = (0, None);
    let mut end = t0;
    for (b, e) in spans {
        end = end.max(e);
        cur = match cur {
            Some((cb, ce)) if b <= ce => Some((cb, ce.max(e))),
            Some((cb, ce)) => {
                busy += ce - cb;
                Some((b, e))
            }
            None => Some((b, e)),
        };
    }
    if let Some((cb, ce)) = cur {
        busy += ce - cb;
    }
    (out, (end - t0) as f64 * period, busy as f64 * period)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_of_keeps_real_passes_and_unions_busy() {
        // 1 tick = 1 ms. A pass whose interval holds a shorter pass's is stale (an empty
        // dispatch's stamps): [0,10] holds [2,3]; then [11,12].
        let (l, span, busy) = launches_of(&[0, 10, 2, 3, 11, 12], &["a", "b", "c"], 1.0);
        assert_eq!(l, vec![("a", None), ("b", Some(1.0)), ("c", Some(1.0))]);
        assert_eq!((span, busy), (12.0, 2.0));
        // Plain sequence: [0,2], [3,5]: span 5, busy 4.
        let (l, span, busy) = launches_of(&[0, 2, 3, 5], &["x", "y"], 1.0);
        assert_eq!(l, vec![("x", Some(2.0)), ("y", Some(2.0))]);
        assert_eq!((span, busy), (5.0, 4.0));
    }
}
