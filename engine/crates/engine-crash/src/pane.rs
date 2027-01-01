//! Glass: sheets that break instead of bending.
//!
//! A brittle sheet springs until its surface is pulled harder than it takes
//! ([`Breaks`](crate::material::Breaks)). One with a layer in it, a windscreen, cracks there and
//! only there. From then on that triangle is as strong as the layer: it stays, bends easily and
//! stays bent, and hands its load to its neighbours, which may crack in turn. So cracks run.
//!
//! One without falls to dice, all of the pane at once: a crack crosses it in less than a
//! millisecond. What it held springs into the dice and is heat. Each of its points then flies on
//! by itself, with the mass it had, so momentum and spin stay exactly what they were. It has no
//! surface any more, but nothing passes through what is left of others: each point still lands on
//! every surface it meets.
//!
//! A shred of metal that is torn through goes in the same way ([`crate::tear`]), by itself.

use crate::frame::{groups, FREE};
use crate::material::Material;
use crate::model::Tri;
use crate::sheet::{Block, Tally};
use crate::simd::L;
use std::collections::{BTreeMap, BTreeSet};

/// A triangle's or an edge's points in order.
pub type Face = [u32; 3];
pub type Edge = [u32; 2];

pub fn face(t: [u32; 3]) -> Face {
    let mut t = t;
    t.sort_unstable();
    t
}
pub fn edges(t: [u32; 3]) -> [Edge; 3] {
    [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]].map(|[a, b]| [a.min(b), a.max(b)])
}

#[derive(Clone, Debug, Default)]
pub struct Panes {
    /// The brittle triangles that are whole: block, lane, the triangle's number, the pull it breaks
    /// at (Pa), and its pane or [`FREE`] if a layer holds it.
    whole: Vec<Lane>,
    /// The triangles of each pane.
    panes: Vec<Vec<u32>>,
    /// The panes that have broken and push once more, and those that have fallen to dice since
    /// contact and joints last heard of it.
    broken: Vec<u32>,
    fallen: Vec<u32>,
    /// The shreds that push once more: block, lane and the triangle's number.
    shreds: Vec<[u32; 3]>,
    /// Which triangles have fallen to dice.
    gone: Vec<bool>,
    /// When each triangle broke (s); never yet if endless.
    pub since: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
struct Lane {
    block: u32,
    lane: u8,
    tri: u32,
    pa: f64,
    pane: u32,
}

/// What was lost with panes that fell to dice.
#[derive(Clone, Debug, Default)]
pub struct Lost {
    pub faces: BTreeSet<Face>,
    /// The edges and points that no triangle has any more.
    pub edges: BTreeSet<Edge>,
    pub points: BTreeSet<u32>,
}

impl Lost {
    pub fn add(&mut self, more: Lost) {
        self.faces.extend(more.faces);
        self.edges.extend(more.edges);
        self.points.extend(more.points);
    }
}

impl Panes {
    /// `metal` is which triangle each lane of the blocks is.
    pub fn new(tris: &[Tri], materials: &[Material], metal: &[u32]) -> Self {
        let mut s = Panes {
            gone: vec![false; tris.len()],
            since: vec![f64::INFINITY; tris.len()],
            ..Default::default()
        };
        // A skin has no material.
        let breaks = |k: u32| materials.get(tris[k as usize].material as usize)?.breaks;
        // Triangles of one part that fall to dice, joined edge to edge.
        let falls = |k: &u32| breaks(*k).is_some_and(|b| b.film == 0.0);
        let mut on: BTreeMap<(u16, Edge), Vec<u32>> = BTreeMap::new();
        for k in (0..tris.len() as u32).filter(falls) {
            let t = &tris[k as usize];
            for e in edges(t.v) {
                on.entry((t.part, e)).or_default().push(k);
            }
        }
        let pairs = on.values().flat_map(|who| who.windows(2));
        s.panes = groups(
            (0..tris.len() as u32).filter(falls),
            pairs.map(|w| [w[0], w[1]]),
        );
        let mut pane = vec![FREE; tris.len()];
        for (n, all) in (0..).zip(&s.panes) {
            all.iter().for_each(|&k| pane[k as usize] = n);
        }
        for (n, &tri) in metal.iter().enumerate() {
            if let Some(b) = breaks(tri) {
                s.whole.push(Lane {
                    block: (n / L) as u32,
                    lane: (n % L) as u8,
                    tri,
                    pa: b.pa,
                    pane: pane[tri as usize],
                });
            }
        }
        s
    }

    /// Whether a triangle has fallen to dice.
    pub fn fell(&self, tri: usize) -> bool {
        self.gone[tri]
    }

    /// One triangle of block `b` goes by itself at the time `now`, when it has pushed once more.
    pub fn shred(&mut self, who: [u32; 3], b: &mut Block, now: f64) {
        b.give_up(who[1] as usize);
        self.since[who[2] as usize] = now;
        self.shreds.push(who);
    }

    /// After the sheets' forces of a step at the time `now`: what broke in the last one falls to
    /// dice, and what is pulled too hard now breaks.
    pub fn look(
        &mut self,
        blocks: &mut [Block],
        materials: &[Material],
        now: f64,
        tally: &mut Tally,
    ) {
        for [b, i, tri] in std::mem::take(&mut self.shreds) {
            let held = blocks[b as usize].shatter(i as usize);
            tally.elastic -= held;
            tally.plastic += held;
            self.gone[tri as usize] = true;
            self.fallen.push(tri);
        }
        if !self.broken.is_empty() {
            let broken = std::mem::take(&mut self.broken);
            self.whole.retain(|t| {
                let falls = t.pane != FREE && broken.contains(&t.pane);
                if falls {
                    let held = blocks[t.block as usize].shatter(t.lane as usize);
                    tally.elastic -= held;
                    tally.plastic += held;
                }
                !falls
            });
            for &t in broken.iter().flat_map(|&p| &self.panes[p as usize]) {
                self.gone[t as usize] = true;
                self.fallen.push(t);
            }
        }
        let since = &mut self.since;
        let broken = &mut self.broken;
        self.whole.retain(|t| {
            let (b, i) = (&mut blocks[t.block as usize], t.lane as usize);
            if b.tension(i) <= t.pa {
                return true;
            }
            if t.pane == FREE {
                b.crack(materials, i);
                since[t.tri as usize] = now;
            } else if !broken.contains(&t.pane) {
                broken.push(t.pane);
            }
            // One that is held by its layer cracks but once.
            t.pane != FREE
        });
        if !broken.is_empty() {
            for t in self.whole.iter().filter(|t| broken.contains(&t.pane)) {
                blocks[t.block as usize].give_up(t.lane as usize);
            }
            for &t in broken.iter().flat_map(|&p| &self.panes[p as usize]) {
                since[t as usize] = now;
            }
        }
    }

    /// What has fallen to dice since this was last asked, of all these triangles.
    pub fn lost(&mut self, tris: &[Tri]) -> Option<Lost> {
        if self.fallen.is_empty() {
            return None;
        }
        let of = |k: &u32| tris[*k as usize].v;
        let mut lost = Lost {
            faces: self.fallen.iter().map(|k| face(of(k))).collect(),
            edges: self.fallen.iter().flat_map(|k| edges(of(k))).collect(),
            points: self.fallen.iter().flat_map(of).collect(),
        };
        self.fallen.clear();
        let had = lost.points.clone();
        for (t, _) in tris.iter().zip(&self.gone).filter(|(_, &gone)| !gone) {
            if t.v.iter().any(|i| had.contains(i)) {
                lost.points.retain(|i| !t.v.contains(i));
                let edges = edges(t.v);
                lost.edges.retain(|e| !edges.contains(e));
            }
        }
        Some(lost)
    }
}
