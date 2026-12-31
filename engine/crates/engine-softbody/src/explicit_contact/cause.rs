//! Why vehicle skins cross (a measurement, `CROSSING_CAUSE=1`; off: nothing is recorded and no
//! result differs, on or off): every step, each edge of one vehicle found through a triangle of
//! another that was not through it the step before, how it got there (a node through a face, or
//! an edge over an edge) and what the discrete contact pass had made of that pair at the step's
//! start. `engine-softbody-lab --example crossing_cause` prints them.

use super::dat::{closest_on_triangle, closest_segments};
use super::residual::Hit;
use super::ExplicitBeamsWorld;
use glam::Vec3;
use std::collections::HashSet;

type Key = (usize, [u32; 2], usize, [u32; 3]);

/// A crossing's first step.
#[derive(Clone, Debug)]
pub struct Crossing {
    pub step: u64,
    /// The edge's vehicle and nodes, the triangle's vehicle and nodes.
    pub edge: (usize, [u32; 2]),
    pub tri: (usize, [u32; 3]),
    /// Another crossing between the two vehicles was there the step before.
    pub after_others: bool,
    /// The features that met: `node-face`, `edge-edge`, or `unseen` (neither on the
    /// straight path of the step).
    pub how: &'static str,
    /// What the contact pass at the step's start had made of the pair.
    pub why: &'static str,
    /// The pair's distance at the step's start (m) and its approach over the step (m).
    pub gap: f32,
    pub approach: f32,
    /// The node came from behind the triangle (its winding's back).
    pub from_behind: bool,
}

/// The record ([`ExplicitBeamsWorld::cause`]).
#[derive(Clone, Debug, Default)]
pub struct Cause {
    pub found: Vec<Crossing>,
    /// Crossings now, and the steps with any.
    pub now: usize,
    pub steps_crossed: u64,
    before: HashSet<Key>,
    x: Vec<Vec<Vec3>>,
    hits: Vec<(usize, Hit)>,
}

impl Cause {
    pub(super) fn from_env() -> Option<Box<Self>> {
        std::env::var("CROSSING_CAUSE")
            .is_ok_and(|v| v == "1")
            .then(Box::default)
    }

    pub(super) fn note(&mut self, a: usize, hits: &[Hit]) {
        self.hits.extend(hits.iter().map(|h| (a, h.clone())));
    }
}

/// Where a point crosses a triangle over the step: its weights, inside, else None.
fn through(p: [Vec3; 2], t: [[Vec3; 3]; 2]) -> bool {
    let d = |k: usize| {
        let n = (t[k][1] - t[k][0])
            .cross(t[k][2] - t[k][0])
            .normalize_or_zero();
        n.dot(p[k] - t[k][0])
    };
    let (d0, d1) = (d(0), d(1));
    if d0 * d1 > 0.0 || d0 == d1 {
        return false;
    }
    let s = d0 / (d0 - d1);
    let l = |x: Vec3, y: Vec3| x + (y - x) * s;
    let (q, c) = (l(p[0], p[1]), [0, 1, 2].map(|j| l(t[0][j], t[1][j])));
    (q - closest_on_triangle(q, c[0], c[1], c[2])).length() < 2.0e-3
}

/// Whether two segments pass each other over the step.
fn pass(e: [[Vec3; 2]; 2], f: [[Vec3; 2]; 2]) -> bool {
    let v = |k: usize| {
        (e[k][1] - e[k][0])
            .cross(f[k][1] - f[k][0])
            .dot(f[k][0] - e[k][0])
    };
    let (v0, v1) = (v(0), v(1));
    if v0 * v1 > 0.0 || v0 == v1 {
        return false;
    }
    let s = v0 / (v0 - v1);
    let l = |x: Vec3, y: Vec3| x + (y - x) * s;
    let (c, d) = closest_segments(
        l(e[0][0], e[1][0]),
        l(e[0][1], e[1][1]),
        l(f[0][0], f[1][0]),
        l(f[0][1], f[1][1]),
    );
    (c - d).length() < 2.0e-3
}

fn same(a: [u32; 3], b: [u32; 3]) -> bool {
    a.iter().all(|x| b.contains(x))
}

impl ExplicitBeamsWorld {
    /// At a contact pass's start: the crossings that are new since the last one.
    pub(super) fn cause_step(&mut self) {
        let Some(mut c) = self.cause.take() else {
            return;
        };
        let x: Vec<Vec<Vec3>> = self
            .vehicles
            .iter()
            .map(|v| v.nodes.iter().map(|n| v.origin + n.pos).collect())
            .collect();
        let mut keys = HashSet::new();
        self.visit_mesh_crossings(|a, e, b, t| {
            keys.insert((a, e, b, t));
        });
        c.now = keys.len();
        c.steps_crossed += u64::from(c.now > 0);
        if c.x.len() == x.len() {
            let mut new: Vec<Key> = keys
                .iter()
                .filter(|k| !c.before.contains(*k))
                .copied()
                .collect();
            new.sort_unstable();
            for (a, e, b, t) in new {
                let after_others = c
                    .before
                    .iter()
                    .any(|k| (k.0 == a && k.2 == b) || (k.0 == b && k.2 == a));
                let mut r = self.cause_of(&c, &x, a, e, b, t);
                r.after_others = after_others;
                c.found.push(r);
            }
        }
        c.before = keys;
        c.x = x;
        c.hits.clear();
        self.cause = Some(c);
    }

    fn cause_of(
        &self,
        c: &Cause,
        x: &[Vec<Vec3>],
        a: usize,
        e: [u32; 2],
        b: usize,
        t: [u32; 3],
    ) -> Crossing {
        let at = |v: usize, i: u32| [c.x[v][i as usize], x[v][i as usize]];
        let tri = [0, 1].map(|k| t.map(|i| at(b, i)[k]));
        let mut r = Crossing {
            step: self.steps,
            edge: (a, e),
            tri: (b, t),
            after_others: false,
            how: "unseen",
            why: "-",
            gap: f32::NAN,
            approach: 0.0,
            from_behind: false,
        };
        for i in e {
            let p = at(a, i);
            if !through(p, tri) {
                continue;
            }
            let n = (tri[0][1] - tri[0][0])
                .cross(tri[0][2] - tri[0][0])
                .normalize_or_zero();
            let near = closest_on_triangle(p[0], tri[0][0], tri[0][1], tri[0][2]);
            let d0 = n.dot(p[0] - tri[0][0]);
            r.how = "node-face";
            r.gap = (p[0] - near).length();
            r.from_behind = d0 < 0.0;
            let n1 = (tri[1][1] - tri[1][0])
                .cross(tri[1][2] - tri[1][0])
                .normalize_or_zero();
            r.approach = (d0 - n1.dot(p[1] - tri[1][0])).abs();
            r.why = self.why_node(c, a, i, b, t, n * d0.signum(), r.gap);
            return r;
        }
        for k in 0..3 {
            let f = [t[k], t[(k + 1) % 3]];
            let (es, fs) = (
                [0, 1].map(|s| e.map(|i| at(a, i)[s])),
                [0, 1].map(|s| f.map(|i| at(b, i)[s])),
            );
            if !pass(es, fs) {
                continue;
            }
            let (p, q) = closest_segments(es[0][0], es[0][1], fs[0][0], fs[0][1]);
            r.how = "edge-edge";
            r.gap = (p - q).length();
            r.approach = r.gap;
            r.why = self.why_edge(c, a, e, b, f, p - q);
            return r;
        }
        r
    }

    fn why_node(
        &self,
        c: &Cause,
        a: usize,
        i: u32,
        b: usize,
        t: [u32; 3],
        side: Vec3,
        gap: f32,
    ) -> &'static str {
        let hit = c
            .hits
            .iter()
            .find(|(o, h)| *o == b && h.b == a && h.kind == 0 && h.h == i && same(h.tri, t));
        if let Some((_, h)) = hit {
            return if h.n.dot(side) < 0.0 {
                "pushed the wrong way"
            } else if h.behind > 0.0 {
                "held, behind the paint"
            } else {
                "held, overrun"
            };
        }
        if !self.vehicles[a].contact_points.contains(&i) {
            return "node is no contact point";
        }
        let k = self.vehicles[b]
            .triangles
            .iter()
            .position(|x| same(x.nodes, t));
        // (A triangle the throttle passed over keeps its idle count until it is tested.)
        if k.is_some_and(|k| self.vehicles[b].contact_throttle[k][1] > 0) {
            return "triangle not tested (throttle)";
        }
        if gap > self.vehicles[b].vv_band() {
            "outside the band"
        } else {
            "in the band, no hit"
        }
    }

    fn why_edge(
        &self,
        c: &Cause,
        a: usize,
        e: [u32; 2],
        b: usize,
        f: [u32; 2],
        apart: Vec3,
    ) -> &'static str {
        if !(self.vehicles[a].edge_contact || self.vehicles[b].edge_contact) {
            return "no edge contact";
        }
        let o = |x: [u32; 2]| [x[0].min(x[1]), x[0].max(x[1])];
        let (e, f, flip) = if a < b {
            (o(e), o(f), 1.0)
        } else {
            (o(f), o(e), -1.0)
        };
        let (lo, hi) = (a.min(b), a.max(b));
        // (`apart` from the higher vehicle's point to the lower's, the hit's normal out of the lower.)
        let out = -apart * flip;
        if let Some((_, h)) = c.hits.iter().find(|(o, h)| {
            *o == lo && h.b == hi && h.kind == 1 && h.tri[..2] == e && [h.h, h.h2] == f
        }) {
            return if h.n.dot(out) < 0.0 {
                "pushed the wrong way"
            } else if h.behind > 0.0 {
                "held, behind the paint"
            } else {
                "held, overrun"
            };
        }
        match self
            .edge_trace
            .as_ref()
            .and_then(|tr| tr.get(&(lo, hi, e[0], e[1], f[0], f[1])))
            .filter(|p| p.0 + 1 == self.steps)
        {
            Some((_, 0)) => "closest at an end",
            Some((_, 1)) => "parallel",
            Some((_, 2)) => "faces turned away",
            Some((_, 3)) => "outside the band",
            Some((_, 4)) => "deeper than the depth limit",
            Some(_) => "hit, other",
            None => "not tested",
        }
    }
}
