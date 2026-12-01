//! Measurement: an explicit frame with each dispatch in its own timed pass
//! (`ExplicitBeamsGpu::profile_dispatches`), its timestamps decoded per label. Split
//! out so a browser host can map the copy without blocking
//! (`ExplicitBeamsGpu::profile_dispatches_staged`, then [`ProfileStaged::rows`]).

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
    let limit = (60_000.0 / period) as u64;
    let at = |i: usize| (ticks[2 * i], ticks[2 * i + 1]);
    let inside = |i: usize| {
        let (b, e) = at(i);
        b >= t0 && e >= b && e - t0 < limit
    };
    let mut order: Vec<usize> = (0..labels.len())
        .filter(|&i| inside(i) && at(i).1 > at(i).0)
        .collect();
    order.sort_by_key(|&i| at(i).0);
    let mut keep: Vec<bool> = (0..labels.len()).map(inside).collect();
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
