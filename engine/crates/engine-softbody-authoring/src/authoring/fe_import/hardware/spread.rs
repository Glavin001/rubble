use super::{footprint, Draft};
use glam::DVec3;

/// Up to `n` of `targets` beamed from `f`, spanning three directions (see the module docs).
pub fn spread_pick(
    d: &Draft,
    f: usize,
    targets: &[usize],
    n: usize,
    reach: f64,
    min_len: f64,
) -> Vec<usize> {
    spread_pick_from(d, f, targets, n, reach, min_len, None)
}

/// [`spread_pick`] whose first pick is the one most along `first` per unit length (when
/// given) rather than the nearest.
pub fn spread_pick_from(
    d: &Draft,
    f: usize,
    targets: &[usize],
    n: usize,
    reach: f64,
    min_len: f64,
    first: Option<DVec3>,
) -> Vec<usize> {
    spread_around(d, f, targets, n, reach, min_len, first, None)
}

// Measure the reach of a bracket from its receiver, independently of
// the free length of each connector. Preserve directional support.
pub(super) fn spread_around(
    d: &Draft,
    f: usize,
    targets: &[usize],
    n: usize,
    reach: f64,
    min_len: f64,
    first: Option<DVec3>,
    receiver: Option<DVec3>,
) -> Vec<usize> {
    let pf = d.p(f);
    let mut reach = reach;
    loop {
        let mut cand: Vec<(f64, usize)> = targets
            .iter()
            .filter(|&&t| t != f && !d.has(f, t))
            .map(|&t| (d.p(t).distance(pf), t))
            .filter(|&(l, _)| l >= min_len && l <= reach)
            .collect();
        cand.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        if cand.len() >= n || reach > 1.3 {
            let mut out: Vec<usize> = Vec::new();
            let dir = |t: usize| (d.p(t) - pf).normalize();
            while out.len() < n && out.len() < cand.len() {
                let score = |t: usize, l: f64| -> f64 {
                    let u = dir(t);
                    let s = match out.len() {
                        0 => first.map_or(1.0, |v| u.dot(v).max(0.0)),
                        1 => u.cross(dir(out[0])).length(),
                        _ => {
                            let nrm = dir(out[0]).cross(dir(out[1])).normalize_or_zero();
                            u.dot(nrm).abs()
                        }
                    };
                    s / (0.2 + l) * receiver.map_or(1., |q| footprint(d.p(t).distance(q)))
                };
                let best = cand
                    .iter()
                    .filter(|c| !out.contains(&c.1))
                    .max_by(|a, b| {
                        score(a.1, a.0)
                            .total_cmp(&score(b.1, b.0))
                            .then(b.1.cmp(&a.1))
                    })
                    .map(|c| c.1)
                    .unwrap();
                out.push(best);
            }
            return out;
        }
        reach *= 1.5;
    }
}
