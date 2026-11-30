//! A member's node on its outer wall (rulebook 12.af "What would make one node do both", 12.ah):
//! a body or frame member's station node whose own section has an outer wall (a sill's lower
//! edge, a roof rail, an A-pillar: the part's outer surface passes through the section's cell)
//! stands on the nearest point of that outer surface within the cell, so the node is both the
//! member's and the skin's (one tier, as the census's shells are). A member inside the shell
//! (the floor's, the tunnel, the rear rails) has no outer surface in its cell and keeps its
//! corner. Placement is free (`deciding-tradeoffs` rule 7): the node stays in its own section,
//! no node is added or removed. Only member stations move; a mount's, a hinge's, a latch's, a
//! bolt's and a hub link's seeds are other seeds and never pass through here.
//!
//! Built behind `FE_OUTER_WALL=1` (`reduce::Options::outer_wall`), off by default: with it off
//! every car is byte for byte as before.

use super::nodes::SNAP;
use super::summary::Grid;
use glam::DVec3;

/// The section's reach: its cell grown by this on every side (m), the wall's sheet and the
/// outer samples' pooling ([`super::skin_voxels::VOXEL`] cells, a sample is their mean).
pub const REACH_PAD: f64 = 0.02;

/// The nearest outer sample of `og` to `p` inside the cell `lo`..`hi` grown by
/// [`REACH_PAD`] and on `p`'s own half of the cell along each axis where `p` stands off the
/// middle (a Silverado A-pillar's lower node crossed its 25 cm cell to the upper one's wall,
/// rulebook 12.ah), or `None` when the cell has no outer wall there. A node on the centre plane
/// stays on it: only samples within [`SNAP`] of the plane count, and its `x` is kept.
pub fn place(p: DVec3, lo: DVec3, hi: DVec3, og: &Grid) -> Option<DVec3> {
    let (a, b) = (lo.min(hi) - DVec3::splat(REACH_PAD), lo.max(hi) + DVec3::splat(REACH_PAD));
    let centre = 0.5 * (a + b);
    let r = 0.5 * (b - a).length();
    let mid = p.x.abs() < SNAP;
    let mut best: Option<(f64, u32)> = None;
    og.within(centre, r, |i, _| {
        let q = og.pts[i as usize];
        if q.cmplt(a).any() || q.cmpgt(b).any() || (mid && q.x.abs() >= SNAP) {
            return;
        }
        // the node keeps its own half of the cell where it stands at a wall: a station's lower
        // node stays low and its upper one high, so the truss keeps its depth
        let (c, e) = (0.5 * (lo + hi), (hi - lo).abs());
        if (0..3).any(|k| e[k] > 2.0 * REACH_PAD && (p[k] - c[k]).abs() > 0.25 * e[k] && (q[k] - c[k]) * (p[k] - c[k]) < 0.0) {
            return;
        }
        let d = q.distance(p);
        if best.is_none_or(|(e, j)| d < e || (d == e && i < j)) {
            best = Some((d, i));
        }
    });
    best.map(|(_, i)| {
        let q = og.pts[i as usize];
        if mid { DVec3::new(p.x, q.y, q.z) } else { q }
    })
}

/// What the switch did to one group's member stations (stderr, `FE_OUTER_WALL=1`).
#[derive(Default, Debug)]
pub struct Tally {
    pub stations: usize,
    pub moved: usize,
    pub moved_m: f64,
}

impl Tally {
    pub fn add(&mut self, from: DVec3, to: Option<DVec3>) -> DVec3 {
        self.stations += 1;
        match to {
            Some(q) => {
                self.moved += 1;
                self.moved_m += q.distance(from);
                q
            }
            None => from,
        }
    }
}
