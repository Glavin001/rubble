//! A sheet from a panel.

use crate::{Bend, Edge, Home, Lie, Metal, Panel, Round, Sheet};
use glam::Vec3;
use std::collections::BTreeMap;

/// A panel as built is out of flat by about this (m), which tells a buckle which way to go.
pub(crate) const ROUGH: f32 = 2e-4;
/// How much shorter a sheet may be pressed before it buckles, a choice: metal takes far less, which
/// would change nothing to see and be slower to find.
const SLACK: f32 = 0.004;
/// A cell that is a bow as long as itself is this much shorter: the panel, which is rounded, shows that already.
/// (So it is with one of 0.25 m that is bent round half a metre.)
pub(crate) const BOW: f32 = 0.01;
/// How steep folds are once they are packed (rad): the crash solver's take a cell down to 0.27 of its length.
const PACKED: f32 = 1.3;

/// Folds of the half-length h and the slope θ cost 2 M θ/h of bending (M the moment that the sheet yields
/// at) and k h² θ²/24 of springs for each metre, so h³ = 24 M/(k θ). k is that which makes h the half-length of a
/// box's folds (Abramowicz and Jones 1984) once they are packed, and shallow ones are longer.
/// The box's wall is as wide as the panel is broad: what holds a panel is its edges. The frame glued inside a
/// bonnet does not. It folds with it, and the crash solver's, pushed end-on on a mesh of 4 cm, lies in two
/// smooth halves with one crease between them (`engine-crash-lab`'s `bonnet`, `split=2`).
impl Metal {
    /// How stiff it is against bending (N m).
    fn plate(&self) -> f32 {
        self.e * self.thick.powi(3) / (12.0 * (1.0 - self.nu * self.nu))
    }
    /// How stiff the springs are that hold it to its cell (N/m³).
    fn bed(&self, broad: f32) -> f32 {
        let half = 0.983 * (self.thick * broad * broad).cbrt();
        let yields = self.yields * self.thick * self.thick / 4.0;
        24.0 * yields / (half.powi(3) * PACKED)
    }
    /// How stiff it is against being pressed shorter (N/m): it buckles, at the force that folds of that
    /// length take on its bed, when it is shorter by `SLACK`.
    fn press(&self, broad: f32) -> f32 {
        2.0 * (self.plate() * self.bed(broad)).sqrt() / SLACK
    }
}

/// How broad a panel is (m): as a strip as long as it is and of its surface.
fn broad(p: &Panel) -> f32 {
    let far = |x: &[Vec3]| {
        let (lo, hi) = (x.iter()).fold((x[0], x[0]), |(lo, hi), &p| (lo.min(p), hi.max(p)));
        (hi - lo).length().max(1e-3)
    };
    let all: f32 = (p.t.iter())
        .map(|t| t.map(|i| p.x[i as usize]))
        .map(|[a, b, c]| 0.5 * (b - a).cross(c - a).length())
        .sum();
    all / far(&p.x)
}

/// A side by its ends, whichever way round.
pub(crate) fn name(a: u32, b: u32) -> [u32; 2] {
    [a.min(b), a.max(b)]
}

impl Round {
    pub(crate) fn new(points: usize, all: impl Iterator<Item = (u32, u32)> + Clone) -> Self {
        let mut from = vec![0; points + 1];
        all.clone().for_each(|(i, _)| from[i as usize + 1] += 1);
        (0..points).for_each(|i| from[i + 1] += from[i]);
        let mut next = from.clone();
        let mut is = vec![0; from[points] as usize];
        for (i, k) in all {
            is[next[i as usize] as usize] = k;
            next[i as usize] += 1;
        }
        Round { from, is }
    }
    pub(crate) fn at(&self, i: usize) -> &[u32] {
        &self.is[self.from[i] as usize..self.from[i + 1] as usize]
    }
}

/// What the points of two triangles are to be taken by to give their turn: the far corners `a` and
/// `b`, the side `u`, `v`.
fn turn([a, b, u, v]: [Vec3; 4]) -> [f32; 4] {
    let e = v - u;
    let along = |p: Vec3| (p - u).dot(e) / e.length_squared();
    let (s, t) = (along(a), along(b));
    let high = |p: Vec3, s: f32| 1.0 / p.distance(u + e * s).max(1e-3);
    let (h, k) = (high(a, s), high(b, t));
    [-h, -k, (1.0 - s) * h + (1.0 - t) * k, s * h + t * k]
}

/// Which way two triangles look between them.
pub(crate) fn up([a, b, u, v]: [Vec3; 4]) -> Vec3 {
    ((a - u).cross(a - v) + (b - v).cross(b - u)).normalize_or_zero()
}

/// How far out of flat a panel is at a place, about from -1 to 1 and always the same: waves every which
/// way, each `half` of itself long as folds are, and each as high as `stands` tells for its way.
pub(crate) fn waves(p: Vec3, half: f32, stands: impl Fn(Vec3) -> f32) -> f32 {
    const WAYS: usize = 48;
    let (mut sum, mut all) = (0.0, 0.0);
    for k in 0..WAYS {
        // Evenly over a ball, each the golden angle on from the one before.
        let y = 1.0 - (2 * k + 1) as f32 / WAYS as f32;
        let (s, c) = (2.399_963 * k as f32).sin_cos();
        let way = Vec3::new(c * (1.0 - y * y).sqrt(), y, s * (1.0 - y * y).sqrt());
        let high = stands(way);
        sum += high * (std::f32::consts::PI / half * way.dot(p) + 1.7 * (k * k) as f32).sin();
        all += high * high;
    }
    sum / all.max(1e-9).sqrt()
}

impl Sheet {
    pub fn new(p: &Panel) -> Sheet {
        let m = &p.metal;
        let bed = m.bed(broad(p));
        let n = p.x.len();
        let mut s = Sheet {
            x: p.x.clone(),
            t: p.t.clone(),
            torn: Vec::new(),
            metal: *m,
            built: n,
            first: p.x.clone(),
            up: vec![Vec3::ZERO; n],
            edges: Vec::new(),
            bends: Vec::new(),
            round: Default::default(),
            bed: vec![0.0; n],
            room: p.room.clone(),
            home: Vec::new(),
            cage: p.cage.clone(),
            of: Vec::new(),
            parted: Default::default(),
            next: Default::default(),
            at: p.cage.x.clone(),
            turned: p.cage.turned(&p.cage.x),
            lie: Lie::default(),
            wheels: Vec::new(),
            by: Vec::new(),
            far: Vec::new(),
            laid: Default::default(),
            beside: Vec::new(),
            known: Vec::new(),
            drawn: Vec::new(),
            set: vec![false; n],
            half: 0.0,
        };
        s.home = (p.x.iter())
            .map(|&x| Home::new(&p.cage, p.cage.home(x), x))
            .collect();
        let mut sides = BTreeMap::<[u32; 2], Vec<(u32, u32)>>::new();
        for (k, t) in p.t.iter().enumerate() {
            let at = t.map(|i| p.x[i as usize]);
            s.of.push(p.cage.home((at[0] + at[1] + at[2]) / 3.0));
            let up = (at[1] - at[0]).cross(at[2] - at[0]);
            for c in 0..3 {
                let i = t[c] as usize;
                s.up[i] += up;
                s.bed[i] += bed * 0.5 * up.length() / 3.0;
                let side = sides.entry(name(t[c], t[(c + 1) % 3])).or_default();
                side.push((t[(c + 2) % 3], k as u32));
            }
        }
        s.up.iter_mut().for_each(|u| *u = u.normalize_or(Vec3::Y));
        let press = m.press(broad(p));
        for (&[u, v], by) in &sides {
            s.side(p, press, [u, v], by);
        }
        s.meet();
        let mut beside = BTreeMap::<[u32; 2], Vec<u32>>::new();
        for (k, t) in p.cage.t.iter().enumerate() {
            for c in 0..3 {
                let side = beside.entry(name(t[c], t[(c + 1) % 3])).or_default();
                side.push(k as u32);
            }
        }
        let pairs = |by: Vec<u32>| by.windows(2).map(|w| [w[0], w[1]]).collect::<Vec<_>>();
        s.beside = beside.into_values().flat_map(pairs).collect();
        s.laid = s.shape(&s.at);
        s.lie = s.lies(&s.at, &s.turned);
        // As long as the first waves of a sheet on such a bed (Hetényi). A panel cuts waves in space
        // aslant, which makes them longer.
        s.half = std::f32::consts::PI * (m.plate() / bed).powf(0.25) / 1.27;
        s.knows();
        s.drawn = s.draws(&s.at);
        for i in 0..n {
            s.x[i] += s.up[i] * (ROUGH * waves(p.x[i], s.half, |_| 1.0));
        }
        s
    }

    /// One side of its triangles, with the far corner and the number of each that has it.
    fn side(&mut self, p: &Panel, press: f32, [u, v]: [u32; 2], by: &[(u32, u32)]) {
        let m = &p.metal;
        let [a, b] = [u, v].map(|i| p.x[i as usize]);
        let area = |far: u32| {
            0.5 * (a - p.x[far as usize])
                .cross(b - p.x[far as usize])
                .length()
        };
        let both: f32 = by.iter().map(|&(far, _)| area(far)).sum();
        let long = a.distance(b).max(1e-4);
        self.edges.push(Edge {
            v: [u, v],
            t: by[0].1,
            long,
            stiff: press * both / (long * long),
        });
        let &[(c, k), (d, l)] = by else { return };
        let v = [c, d, u, v];
        let x = v.map(|i| p.x[i as usize]);
        let wide = (both / (3.0 * long)).max(1e-4);
        let by = turn(x);
        let way: Vec3 = (0..4).map(|k| x[k] * by[k]).sum();
        let rest = way.dot(up(x));
        self.bends.push(Bend {
            v,
            t: [k, l],
            by,
            stiff: m.plate() * long / wide,
            springs: 3.0 * m.yields / (m.e * m.thick) * wide,
            rest,
            built: rest,
        });
    }

    /// What is at each point, once some have torn.
    pub(crate) fn meet(&mut self) {
        let n = self.x.len();
        let e = self.edges.iter().zip(0..);
        let b = self.bends.iter().zip(0..);
        let t = self.t.iter().zip(0..);
        self.round = [
            Round::new(n, e.flat_map(|(e, k)| e.v.map(|i| (i, k)))),
            Round::new(n, b.flat_map(|(b, k)| b.v.map(|i| (i, k)))),
            Round::new(n, t.flat_map(|(t, k)| t.map(|i| (i, k)))),
        ];
    }

    /// The point that one was when the panel was built.
    pub fn root(&self, i: usize) -> usize {
        root(self.built, &self.torn, i)
    }
}

pub(crate) fn root(built: usize, torn: &[u32], mut i: usize) -> usize {
    while i >= built {
        i = torn[i - built] as usize;
    }
    i
}
