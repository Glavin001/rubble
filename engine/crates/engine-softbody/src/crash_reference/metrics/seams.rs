//! Seams: where a part held by fastenings (a door, the hood, a bumper) meets the body, and how
//! far the seam has opened at the end.
//!
//! The parts are found from the structure, not from names: the body's graph without its
//! fastenings (beams in a break group) and stops (support beams) falls into pieces; the
//! heaviest is the body, the others are parts. Each part's skin node within [`REACH`] of a body
//! skin node at rest is a seam pair; its opening is how much farther apart the pair is at the
//! end (m; a part torn off opens by its whole flight).

use super::graph;
use crate::explicit_beams::{ExplicitBeams, ExplicitKind};
use glam::Vec3;

/// The farthest (m) a part's skin node may lie from the body's to be on a seam (the reduced
/// cars' nodes lie 0.2-0.5 m apart).
pub const REACH: f32 = 0.25;

#[derive(Clone, Debug, Default)]
pub struct Seams {
    /// (part node, body node, rest distance).
    pairs: Vec<(usize, usize, f32)>,
    /// The part node's position at rest (for `CRASH_SEAM_TRACE`).
    rest: Vec<Vec3>,
}

impl Seams {
    pub fn of(s: &ExplicitBeams, pos: &[Vec3], skin: &[bool]) -> Self {
        let n = pos.len();
        let links = s.beams.iter().filter(|b| !super::beams::is_fastening(b) && super::beams::is_link(b.kind) && !matches!(b.kind, ExplicitKind::Support | ExplicitKind::JbeamSupport)).map(|b| (b.a, b.b));
        let (label, count) = graph::components(n, links);
        let mut mass = vec![0.0f64; count];
        for (i, l) in label.iter().enumerate() {
            mass[*l] += f64::from(s.nodes.get(i).map_or(0.0, |x| x.mass));
        }
        let Some(body) = (0..count).max_by(|&a, &b| mass[a].total_cmp(&mass[b])) else { return Self::default() };
        let on_body: Vec<usize> = (0..n).filter(|&i| label[i] == body && skin[i]).collect();
        let (mut pairs, mut rest) = (Vec::new(), Vec::new());
        for i in (0..n).filter(|&i| label[i] != body && skin[i]) {
            let near = on_body.iter().map(|&j| (pos[i].distance(pos[j]), j)).min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((d, j)) = near.filter(|x| x.0 <= REACH) {
                pairs.push((i, j, d));
                rest.push(pos[i]);
            }
        }
        Self { pairs, rest }
    }

    /// `seam.pairs`, and the opening's median, 90th percentile and largest (m) at `pos`.
    pub fn put(&self, put: &mut dyn FnMut(&str, f64), pos: &[Vec3]) {
        let mut open: Vec<f64> = self.pairs.iter().filter_map(|&(i, j, d)| Some(f64::from(pos.get(i)?.distance(*pos.get(j)?) - d))).collect();
        // CRASH_SEAM_TRACE=1 (off, a measurement): each pair's part and body node, the part
        // node's place at rest and the opening (mm), to stderr
        if std::env::var_os("CRASH_SEAM_TRACE").is_some() {
            for ((&(i, j, _), r), o) in self.pairs.iter().zip(&self.rest).zip(&open) {
                eprintln!("seam {i} {j} at {:.2} {:.2} {:.2} open {:.0}", r.x, r.y, r.z, 1000.0 * o);
            }
        }
        open.sort_by(f64::total_cmp);
        let at = |q: f64| open.get(((open.len() as f64 - 1.0) * q).round().max(0.0) as usize).copied().unwrap_or(0.0);
        put("seam.pairs", open.len() as f64);
        put("seam.open_median", at(0.5));
        put("seam.open_p90", at(0.9));
        put("seam.open_max", at(1.0));
    }
}
