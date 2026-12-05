//! A member's wall along its length, as runs of one gauge each.
//!
//! A pressed member is several sheets nested where it carries most (a B-pillar's outer,
//! reinforcement and inner at its middle, one sheet at its top), so its wall changes along it.
//! One gauge for the whole member (its mass over its area) moves steel from where the member
//! is thick to where it is thin: the twin's A-pillar foot had 466 mm² of section where the
//! measured car has 755, and its body bent there. A member is built as at most [`RUNS`] welded
//! segments instead, each with its own gauge, as a tailored blank or a reinforcement is.

/// At most this many segments a member.
pub const RUNS: usize = 3;
/// Neighbouring runs whose walls differ by less than this share are one run.
pub const SAME: f64 = 0.2;
/// The fewest spans a run has.
pub const LEAST: usize = 2;

/// The runs of a member's stations: (first station, last station, relative wall), each run at
/// least one span, adjacent runs sharing their boundary station. `along` is each station's
/// distance along the path, `wall` its wall (m). The runs are the split into at most [`RUNS`]
/// pieces of least squared wall error (by length), with neighbours closer than [`SAME`] merged.
pub fn runs(along: &[f64], wall: &[f64]) -> Vec<(usize, usize, f64)> {
    runs_most(along, wall, RUNS)
}

/// [`runs`] with at most `most` runs (the fit parameter `wall_runs_most`, default [`RUNS`]).
/// Past three the split is the exact least squared wall error over every split into at most
/// `most` runs of at least [`LEAST`] spans (dynamic programming); three or fewer keep the
/// search below, so a default build is unchanged. A member whose wall changes more often than
/// three runs can follow (a rear rail thin, doubled, thin, reinforced, thin) otherwise has a
/// thin span averaged into a thick run.
pub fn runs_most(along: &[f64], wall: &[f64], most: usize) -> Vec<(usize, usize, f64)> {
    if most > RUNS {
        return runs_dp(along, wall, most);
    }
    let n = along.len();
    if n < 2 || wall.len() != n || wall.iter().any(|w| !(*w > 0.0)) {
        return vec![(0, n.saturating_sub(1), 1.0)];
    }
    // each span's length and mean wall
    let span: Vec<(f64, f64)> = (0..n - 1).map(|i| ((along[i + 1] - along[i]).max(1e-9), 0.5 * (wall[i] + wall[i + 1]))).collect();
    let fit = |a: usize, b: usize| -> (f64, f64) {
        // spans a..b (exclusive): their length-weighted mean and squared error
        let l: f64 = span[a..b].iter().map(|s| s.0).sum();
        let m = span[a..b].iter().map(|s| s.0 * s.1).sum::<f64>() / l;
        (m, span[a..b].iter().map(|s| s.0 * (s.1 - m).powi(2)).sum())
    };
    // (a run is at least LEAST spans: a single span between two walls is the seam between them)
    let s = span.len();
    let mut best = (fit(0, s).1, vec![0, s]);
    for i in LEAST..=s.saturating_sub(LEAST) {
        let e = fit(0, i).1 + fit(i, s).1;
        if e < best.0 {
            best = (e, vec![0, i, s]);
        }
        for j in (i + LEAST..=s.saturating_sub(LEAST)).take_while(|_| RUNS >= 3) {
            let e = fit(0, i).1 + fit(i, j).1 + fit(j, s).1;
            if e < best.0 {
                best = (e, vec![0, i, j, s]);
            }
        }
    }
    let mut cuts = best.1;
    // merge neighbours whose walls are nearly the same
    loop {
        let merge = (1..cuts.len() - 1).find(|&k| {
            let (a, b) = (fit(cuts[k - 1], cuts[k]).0, fit(cuts[k], cuts[k + 1]).0);
            (a - b).abs() < SAME * a.max(b)
        });
        match merge {
            Some(k) => {
                cuts.remove(k);
            }
            None => break,
        }
    }
    let mean = fit(0, s).0;
    cuts.windows(2).map(|w| (w[0], w[1], fit(w[0], w[1]).0 / mean)).collect()
}

/// The split into at most `most` runs of least squared wall error (by length), each at least
/// [`LEAST`] spans, then neighbours within [`SAME`] merged as in [`runs`].
fn runs_dp(along: &[f64], wall: &[f64], most: usize) -> Vec<(usize, usize, f64)> {
    let n = along.len();
    if n < 2 || wall.len() != n || wall.iter().any(|w| !(*w > 0.0)) {
        return vec![(0, n.saturating_sub(1), 1.0)];
    }
    let span: Vec<(f64, f64)> = (0..n - 1).map(|i| ((along[i + 1] - along[i]).max(1e-9), 0.5 * (wall[i] + wall[i + 1]))).collect();
    let fit = |a: usize, b: usize| -> (f64, f64) {
        let l: f64 = span[a..b].iter().map(|s| s.0).sum();
        let m = span[a..b].iter().map(|s| s.0 * s.1).sum::<f64>() / l;
        (m, span[a..b].iter().map(|s| s.0 * (s.1 - m).powi(2)).sum())
    };
    let s = span.len();
    // best[k][j]: the least error of spans 0..j in k runs, and where its last run starts
    let mut best = vec![vec![(f64::INFINITY, 0usize); s + 1]; most + 1];
    best[0][0] = (0.0, 0);
    for k in 1..=most {
        for j in LEAST.min(s)..=s {
            for i in 0..=j.saturating_sub(LEAST.min(s)) {
                if best[k - 1][i].0.is_finite() && (j - i >= LEAST || (i == 0 && j == s)) {
                    let e = best[k - 1][i].0 + fit(i, j).1;
                    if e < best[k][j].0 {
                        best[k][j] = (e, i);
                    }
                }
            }
        }
    }
    let k = (1..=most).filter(|&k| best[k][s].0.is_finite()).min_by(|&a, &b| best[a][s].0.total_cmp(&best[b][s].0)).unwrap_or(1);
    let mut cuts = vec![s];
    let (mut kk, mut j) = (k, s);
    while kk > 0 && j > 0 {
        j = best[kk][j].1;
        kk -= 1;
        cuts.push(j);
    }
    cuts.reverse();
    loop {
        let merge = (1..cuts.len() - 1).find(|&k| {
            let (a, b) = (fit(cuts[k - 1], cuts[k]).0, fit(cuts[k], cuts[k + 1]).0);
            (a - b).abs() < SAME * a.max(b)
        });
        match merge {
            Some(k) => {
                cuts.remove(k);
            }
            None => break,
        }
    }
    let mean = fit(0, s).0;
    cuts.windows(2).map(|w| (w[0], w[1], fit(w[0], w[1]).0 / mean)).collect()
}

/// The member a segment's piece belongs to (`a_pillar_l_s2` is `a_pillar_l`).
pub fn member_of(name: &str) -> &str {
    match name.rfind("_s") {
        Some(i) if name[i + 2..].chars().all(|c| c.is_ascii_digit()) && i + 2 < name.len() => &name[..i],
        _ => name,
    }
}

/// The gap between a member's nested sheets (m; an estimate: a reinforcement sits a few
/// millimetres inside the sheet over it, and spot welds join them).
pub const LAYER_GAP: f64 = 0.005;
/// A nested layer thinner than this share of the thickest is left out (its steel stays in the
/// others, the run's mass is kept).
pub const LAYER_LEAST: f64 = 0.25;

/// A run's nested sheets as shares of its wall, thickest first: each layer's mean gauge over
/// the run's stations (`layers_m`, the fit's measure), those under [`LAYER_LEAST`] of the
/// thickest left out. Nested sheets are kept apart because a section's strength is not its
/// summed gauge: a sheet's buckling load grows as its gauge squared (Winter), so one sheet as
/// thick as two nested ones carries about twice their load.
pub fn nested(lay: &[Vec<f64>]) -> Vec<f64> {
    let n = lay.iter().map(Vec::len).max().unwrap_or(0);
    let g: Vec<f64> = (0..n).map(|j| lay.iter().map(|l| l.get(j).copied().unwrap_or(0.0)).sum::<f64>() / lay.len() as f64).collect();
    let top = g.iter().copied().fold(0.0, f64::max);
    let keep: Vec<f64> = g.into_iter().filter(|&x| top > 0.0 && x >= LAYER_LEAST * top).collect();
    let sum: f64 = keep.iter().sum();
    if sum > 0.0 { keep.iter().map(|x| x / sum).collect() } else { vec![1.0] }
}

/// A section's outline moved `d` towards its centre (point by point).
pub fn inset(ring: &[[f64; 2]], d: f64) -> Vec<[f64; 2]> {
    if d <= 0.0 || ring.is_empty() {
        return ring.to_vec();
    }
    let c = ring.iter().fold([0.0, 0.0], |c, p| [c[0] + p[0], c[1] + p[1]]).map(|x| x / ring.len() as f64);
    ring.iter()
        .map(|p| {
            let (dx, dy) = (p[0] - c[0], p[1] - c[1]);
            let r = dx.hypot(dy);
            let k = if r > 2.0 * d { (r - d) / r } else { 0.5 };
            [c[0] + dx * k, c[1] + dy * k]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kit_wall_runs_split_where_the_wall_changes() {
        let along: Vec<f64> = (0..10).map(|i| i as f64 * 0.1).collect();
        let wall = [1.5e-3, 1.5e-3, 1.5e-3, 1.5e-3, 3.0e-3, 3.0e-3, 3.0e-3, 3.0e-3, 3.0e-3, 3.0e-3];
        let r = runs(&along, &wall);
        assert_eq!(r.len(), 2, "{r:?}");
        assert!(r[0].2 < 1.0 && r[1].2 > 1.0);
        assert_eq!((r[0].1, r[1].0), (r[1].0, r[0].1));
        let flat = runs(&along, &[2e-3; 10]);
        assert_eq!(flat, vec![(0, 9, 1.0)]);
        // a wall thin, doubled, thin, reinforced, thin: three runs average a thin span into a
        // thick one; five follow it, and three by the search keep today's split
        let along: Vec<f64> = (0..21).map(|i| i as f64 * 0.1).collect();
        let w: Vec<f64> = (0..21).map(|i| match i { 4..=7 => 3e-3, 12..=16 => 2.8e-3, _ => 1.5e-3 }).collect();
        assert_eq!(runs_most(&along, &w, 3), runs(&along, &w));
        let five = runs_most(&along, &w, 5);
        assert_eq!(five.len(), 5, "{five:?}");
        assert!(five[2].2 < 1.0 && five[1].2 > 1.0 && five[3].2 > 1.0, "{five:?}");
        assert_eq!(member_of("a_pillar_l_s2"), "a_pillar_l");
        assert_eq!(member_of("sill_l"), "sill_l");
    }

    #[test]
    fn kit_nested_layers_keep_the_wall_and_drop_slivers() {
        // two sheets of 2 and 1 mm and a 0.2 mm sliver (a third sheet on few rays)
        let s = nested(&[vec![2e-3, 1e-3, 0.2e-3], vec![2e-3, 1e-3, 0.2e-3]]);
        assert_eq!(s.len(), 2, "{s:?}");
        assert!((s.iter().sum::<f64>() - 1.0).abs() < 1e-12 && (s[0] / s[1] - 2.0).abs() < 1e-9);
        assert_eq!(nested(&[]), vec![1.0]);
        // an inset outline lies `d` inside a square's corners' radius and keeps its point count
        let sq = [[0.05, 0.05], [-0.05, 0.05], [-0.05, -0.05], [0.05, -0.05]];
        let i = inset(&sq, LAYER_GAP);
        assert_eq!(i.len(), 4);
        assert!((i[0][0].hypot(i[0][1]) - (0.05f64.hypot(0.05) - LAYER_GAP)).abs() < 1e-12);
    }
}

/// A closed member's runs split where its sheets leave a side open (`open_at`: each station's
/// gap, [first outline point, count], from `fit.py` with `FIT_OPEN_AT=1`): a span is open when
/// both its stations are, and an open stretch takes the gap of its station with the widest one.
/// A rail that closes into a box ahead of the axle and opens into a flange behind it is built
/// so, not as one box along its length (a closed cell reads several times the flange's strength).
pub fn open_runs(runs: &[(usize, usize, f64)], gaps: &[Option<[usize; 2]>]) -> Vec<(usize, usize, f64, Option<[usize; 2]>)> {
    let mut out = Vec::new();
    for &(a, b, w) in runs {
        let open = |i: usize| gaps[i].is_some() && gaps[i + 1].is_some();
        let mut i0 = a;
        for i in a..b {
            if i + 1 == b || open(i + 1) != open(i) {
                let gap = if open(i) { (i0..=i + 1).filter_map(|k| gaps[k]).max_by_key(|g| g[1]) } else { None };
                out.push((i0, i + 1, w, gap));
                i0 = i + 1;
            }
        }
    }
    out
}

/// A closed outline opened at a gap: the points from just past the gap round to just before it.
pub fn open_ring(ring: &[[f64; 2]], gap: [usize; 2]) -> Vec<[f64; 2]> {
    let n = ring.len();
    (0..n.saturating_sub(gap[1])).map(|k| ring[(gap[0] + gap[1] + k) % n]).collect()
}
