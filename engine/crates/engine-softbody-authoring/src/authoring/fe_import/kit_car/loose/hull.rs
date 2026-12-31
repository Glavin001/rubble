//! The nodes of a part that comes off: rings on its own drawn surface, in bays along its length.
//!
//! **Bays.** Between two nodes a part is one straight rod. A side skirt 1.75 m long with nodes at its
//! ends alone could not bend round a pole: the pole drove its middle in, the plank swung through the
//! cabin, and the sill passed through it between the nodes, where it had nothing to be met by. So no
//! run is longer than a member of the car may have ([`S_N9`]), and every bay gives ([`super::gives`]).
//!
//! **Rings.** Each stands where a cut through the drawing at that place does: a sheet's on its two
//! edges, a body's on the corners of the cut. A sheet alone has no depth to bend with, so behind each of
//! its rings a point with no face stands [`DEPTH`] towards the car. It meets walls and other cars, not its own: where
//! it met nothing, a lamp torn round at 100 km/h had it 0.28 m in the wall.
use super::super::super::members::S_N9;
use super::super::super::summary::FePart;
use glam::{DVec2, DVec3};

/// A cut thinner than this (m) is a sheet's.
const FLAT: f64 = 0.13;
const SMALL: f64 = 0.33;
/// How far (m) the point behind a sheet's ring stands off, and its share of the ring's mass.
const DEPTH: f64 = 0.125;
/// Two points of a ring stand at least this far apart (m): the converter makes no shorter link, and a ring
/// without its links can fold for nothing. A lamp 2 to 10 cm high sagged 12 mm by its own weight.
const APART: f64 = 0.125;
const DEPTH_SHARE: f64 = 0.1;

pub(super) struct Hull {
    pub pts: Vec<DVec3>,
    pub faces: Vec<[usize; 3]>,
    /// Each point's share of the mass.
    pub share: Vec<f64>,
    /// The points of one ring; all of them where the part is one small body.
    pub ring: usize,
    /// How much less than the rest the links to the points behind a sheet hold: its own depth over
    /// theirs, so that it bends at its own section's moment. Nothing where there are none.
    pub behind: Option<f64>,
}

impl Hull {
    /// Whether two points stand on neighbouring rings, or on one.
    pub fn linked(&self, a: usize, b: usize) -> bool {
        (a / self.ring).abs_diff(b / self.ring) <= 1
    }

    pub fn bays(&self) -> usize {
        (self.pts.len() / self.ring).max(2) - 1
    }

    /// Whether a point stands behind the sheet.
    pub fn ghost(&self, i: usize) -> bool {
        self.behind.is_some() && i % self.ring == self.ring - 1
    }
}

/// What the part holds along its length before it gives (N): its sheets' own sections and yield.
/// Nothing for a part whose sheets do not say.
pub(super) fn strength(sheets: &[&FePart], long: f64) -> Option<f64> {
    let all: f64 = sheets.iter().filter_map(|p| Some(p.area_m2? * p.thickness_m? / long * p.mat().yield_pa?)).sum();
    (all > 0.0).then_some(all)
}

/// Where the drawing's triangles pass the plane `axis` = `s`, in the plane's two directions.
fn cut(tris: &[[DVec3; 3]], axis: usize, s: f64) -> Vec<DVec2> {
    let flat = |p: DVec3| DVec2::new(p[(axis + 1) % 3], p[(axis + 2) % 3]);
    let mut out = Vec::new();
    for t in tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let (da, db) = (a[axis] - s, b[axis] - s);
            if da * db < 0.0 {
                out.push(flat(a.lerp(b, da / (da - db))));
            }
        }
    }
    out
}

/// The direction in which points spread most.
fn widest(p: &[DVec2]) -> DVec2 {
    let mid = p.iter().sum::<DVec2>() / p.len() as f64;
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    for q in p.iter().map(|q| *q - mid) {
        (xx, xy, yy) = (xx + q.x * q.x, xy + q.x * q.y, yy + q.y * q.y);
    }
    DVec2::from_angle(0.5 * (2.0 * xy).atan2(xx - yy))
}

fn span(p: &[DVec2], way: DVec2) -> (f64, f64) {
    p.iter().fold((f64::MAX, f64::MIN), |(l, h), q| (l.min(q.dot(way)), h.max(q.dot(way))))
}

/// The frame of the drawing `tris` of a car whose middle is `centre`. The part is `deep` (m) at least.
pub(super) fn frame(tris: &[[DVec3; 3]], centre: DVec3, deep: f64) -> Hull {
    let (lo, hi) = tris.iter().flatten().fold((DVec3::MAX, DVec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
    let size = hi - lo;
    if size.max_element() < SMALL {
        let (mid, half) = ((lo + hi) * 0.5, (size * 0.5).max(DVec3::splat(0.05)));
        let pts = [[-1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]].map(|c| mid + DVec3::from_array(c) * half).to_vec();
        return Hull { pts, faces: vec![[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]], share: vec![0.25; 4], ring: 4, behind: None };
    }
    let long = (0..3).max_by(|&a, &b| size[a].total_cmp(&size[b])).unwrap();
    let bays = (size[long] / S_N9).ceil().max(1.0) as usize;
    let stations: Vec<f64> = (0..=bays).map(|k| lo[long] + size[long] * k as f64 / bays as f64).collect();
    // (an end's section is cut a little way in)
    let inset = 0.02 * size[long];
    let mut cuts: Vec<Vec<DVec2>> = stations.iter().map(|&s| cut(tris, long, s.clamp(lo[long] + inset, hi[long] - inset))).collect();
    let whole = cuts.iter().flatten().copied().collect::<Vec<_>>();
    cuts.iter_mut().filter(|c| c.len() < 3).for_each(|c| *c = whole.clone());
    // One pair of directions for every ring: that in which its cuts are widest, each about its middle.
    let about: Vec<DVec2> = cuts.iter().flat_map(|c| {
        let mid = c.iter().sum::<DVec2>() / c.len() as f64;
        c.iter().map(move |p| *p - mid)
    }).collect();
    let w = widest(&about);
    let n = w.perp();
    let mut thick: Vec<f64> = cuts.iter().map(|c| span(c, n)).map(|(a, b)| b - a).collect();
    thick.sort_by(f64::total_cmp);
    let thick = thick[thick.len() / 2];
    let back = |p: DVec2, s: f64| {
        let mut out = DVec3::ZERO;
        (out[long], out[(long + 1) % 3], out[(long + 2) % 3]) = (s, p.x, p.y);
        out
    };
    let sheet = thick < FLAT;
    let ring = if sheet { 3 } else { 4 };
    let (mut pts, mut share) = (Vec::new(), Vec::new());
    let c2 = DVec2::new(centre[(long + 1) % 3], centre[(long + 2) % 3]);
    let middle = whole.iter().sum::<DVec2>() / whole.len() as f64;
    let inward = if (c2 - middle).dot(n) >= 0.0 { n } else { -n };
    for (k, (c, &s)) in cuts.iter().zip(&stations).enumerate() {
        let part = if k == 0 || k == bays { 0.5 } else { 1.0 } / bays as f64;
        if sheet {
            let by = |a: &&DVec2, b: &&DVec2| a.dot(w).total_cmp(&b.dot(w));
            let ends = [*c.iter().min_by(by).unwrap(), *c.iter().max_by(by).unwrap()];
            let mid = (ends[0] + ends[1]) * 0.5;
            let wide = (ends[1] - ends[0]).length();
            let out = if wide < APART { w * 0.5 * APART } else { (ends[1] - ends[0]) * 0.5 };
            pts.extend([-out, out].map(|x| back(mid + x, s)));
            pts.push(back(mid + inward * DEPTH, s));
            share.extend([(1.0 - DEPTH_SHARE) / 2.0, (1.0 - DEPTH_SHARE) / 2.0, DEPTH_SHARE].map(|x| x * part));
        } else {
            let ((a, b), (d, e)) = (span(c, w), span(c, n));
            pts.extend([(a, d), (b, d), (b, e), (a, e)].map(|(x, y)| back(w * x + n * y, s)));
            share.extend([0.25 * part; 4]);
        }
    }
    let mut faces: Vec<[usize; 3]> = Vec::new();
    for k in 0..bays {
        for i in 0..if sheet { 1 } else { ring } {
            let (a, b) = (k * ring + i, k * ring + (i + 1) % ring);
            faces.extend([[a, b, b + ring], [a, b + ring, a + ring]]);
        }
    }
    if !sheet {
        for first in [0, bays * ring] {
            faces.extend((1..ring - 1).map(|i| [first, first + i, first + i + 1]));
        }
    }
    // Each face looks away from the middle of the part's section, a sheet's away from the car, an end's
    // away from the part.
    let inside = if sheet { back(middle + inward, (lo[long] + hi[long]) * 0.5) } else { back(middle, (lo[long] + hi[long]) * 0.5) };
    for f in &mut faces {
        let [a, b, c] = f.map(|i| pts[i]);
        if (b - a).cross(c - a).dot((a + b + c) / 3.0 - inside) < 0.0 {
            f.swap(1, 2);
        }
    }
    Hull { pts, faces, share, ring, behind: sheet.then_some((thick.max(deep) / (2.0 * DEPTH)).clamp(0.05, 1.0)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The four long walls of a box.
    fn tube(size: DVec3) -> Vec<[DVec3; 3]> {
        let h = size * 0.5;
        let long = (0..3).max_by(|&a, &b| size[a].total_cmp(&size[b])).unwrap();
        let at = |s: f64, k: usize| {
            let mut p = DVec3::ZERO;
            p[long] = s * h[long];
            p[(long + 1) % 3] = [-1.0, 1.0, 1.0, -1.0][k % 4] * h[(long + 1) % 3];
            p[(long + 2) % 3] = [-1.0, -1.0, 1.0, 1.0][k % 4] * h[(long + 2) % 3];
            p
        };
        (0..4).flat_map(|k| [[at(-1.0, k), at(-1.0, k + 1), at(1.0, k + 1)], [at(-1.0, k), at(1.0, k + 1), at(1.0, k)]]).collect()
    }

    #[test]
    fn a_long_part_has_a_ring_on_its_surface_wherever_a_member_would_have_a_node() {
        for (size, ring) in [(DVec3::new(0.18, 0.19, 1.75), 4), (DVec3::new(1.81, 0.01, 0.40), 3)] {
            let h = frame(&tube(size), DVec3::new(0.0, 0.6, 0.0), 0.0);
            assert_eq!(h.ring, ring);
            let long = if size.x > size.z { 0 } else { 2 };
            let step = (h.pts[h.ring] - h.pts[0])[long];
            assert!(step <= S_N9 && step > 0.5 * S_N9, "{step}");
            assert!((h.share.iter().sum::<f64>() - 1.0).abs() < 1e-9);
            for (i, p) in h.pts.iter().enumerate().filter(|(i, _)| !h.ghost(*i)) {
                let out = (p.abs() - size * 0.5).max_element();
                assert!(out.abs() < 1e-6, "point {i} stands {out} m off the surface");
            }
        }
        // (a narrow one's rings are still wide enough for the converter's links)
        let h = frame(&tube(DVec3::new(0.52, 0.03, 0.02)), DVec3::ZERO, 0.0);
        for (i, j) in (0..h.pts.len()).flat_map(|i| (0..i).map(move |j| (i, j))).filter(|&(i, j)| h.linked(i, j)) {
            assert!(h.pts[i].distance(h.pts[j]) > super::super::MIN_BEAM + 1e-3, "{i} {j}");
        }
        let small = DVec3::new(0.2, 0.2, 0.3);
        assert_eq!(frame(&tube(small), DVec3::ZERO, 0.0).bays(), 1);
    }
}
