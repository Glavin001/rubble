//! Boxes that are part of a panel, made into the members they are.
//!
//! The Kit has some beams only as shape: the top of the rear panel, which the boot's latch pulls
//! at, is a closed box of 13 by 5 cm pressed from two sheets, and so are the shelf's rear edge,
//! where the lid's hinges sit, and the upper rails beside the engine. Cells far larger than that
//! make one flat sheet of both walls, and it folds under next to nothing: at 56 km/h into a wall
//! the whole tail bent 28 cm forward from its own weight.
//!
//! So where a panel's walls stand across from each other with a gap, it is sliced every few
//! centimetres. Where the slices go right round, that stretch becomes a member with the outline
//! found there, and the rest of the panel stays joined to it as the one piece of metal it is.

use super::net::{Mesh, Seek};
use super::parts::{Join, Part, Parts, Shape, SHORT};
use super::rod::{Rod, Run};
use engine_vehiclegen::kit::{asm::Swept, join::JoinKind, prim, Material};
use glam::{DVec2, DVec3};
use std::collections::BTreeSet;
use std::f64::consts::TAU;

/// Walls no further apart than this are one lapped sheet (m).
const LAPPED: f64 = 0.012;
/// How far apart the slices are, and how finely each is looked at (m).
const STEP: f64 = 0.04;
const DOT: f64 = 0.001;
/// The Kit leaves out patches too narrow for it: a hole in the outline narrower than this share of
/// the box's depth is closed.
const HOLE: f64 = 0.8;
/// Points round an outline.
const ROUND: usize = 64;
/// What is left of a panel within this of its box is the box's own flange (m).
const FLANGE: f64 = 0.05;
/// How far apart the places are that hold the rest to the box (m).
const SEAM: f64 = 0.05;
/// Boxes looked for in one panel.
const MOST: usize = 4;

/// Makes members of the boxes in all metal panels that cells of `cell` cannot show.
pub fn split(of: &mut Parts, cell: f64) {
    for k in 0..of.parts.len() {
        for n in 0..MOST {
            let p = &of.parts[k];
            let steel = !matches!(p.material, Material::Glass | Material::Plastic);
            if p.rigid() || !steel || super::parts::material(&p.material).e < 5e10 {
                break;
            }
            let Some(found) = find(&p.mesh, cell) else {
                break;
            };
            take_out(of, k, n, &found);
        }
    }
}

/// A slice through a box: how far along, its middle there, and how far its outline is from that
/// all round.
struct Slice {
    s: f64,
    middle: DVec2,
    out: Vec<f64>,
}
struct Found {
    /// Where its slices are counted from, the way along it, and across.
    from: DVec3,
    axes: [DVec3; 3],
    slices: Vec<Slice>,
}

impl Found {
    fn flat(&self, p: DVec3) -> (f64, DVec2) {
        let [e, u, v] = self.axes;
        let d = p - self.from;
        (d.dot(e), DVec2::new(d.dot(u), d.dot(v)))
    }
    /// Whether a place is in it or on its wall.
    fn has(&self, p: DVec3) -> bool {
        const WALL: f64 = 0.006;
        let (s, q) = self.flat(p);
        let (first, last) = (&self.slices[0], &self.slices[self.slices.len() - 1]);
        if s < first.s - 0.5 * STEP || s > last.s + 0.5 * STEP {
            return false;
        }
        let k = self.slices.partition_point(|t| t.s < s);
        let k = k.clamp(1, self.slices.len() - 1);
        let (a, b) = (&self.slices[k - 1], &self.slices[k]);
        let f = ((s - a.s) / (b.s - a.s)).clamp(0.0, 1.0);
        let r = q - a.middle.lerp(b.middle, f);
        let i = (r.y.atan2(r.x).rem_euclid(TAU) / TAU * ROUND as f64) as usize % ROUND;
        let j = (i + 1) % ROUND;
        let out = |s: &Slice| s.out[i].max(s.out[j]);
        r.length() < out(a) + (out(b) - out(a)) * f + WALL
    }
    fn swept(&self) -> Swept {
        let [e, u, v] = self.axes;
        let station = |s: &Slice| prim::Station {
            at: self.from + e * s.s + u * s.middle.x + v * s.middle.y,
            u,
            v,
            ring: (0..ROUND)
                .map(|i| (DVec2::from_angle(way(i)) * s.out[i]).to_array())
                .collect(),
        };
        Swept {
            stations: self.slices.iter().map(station).collect(),
            closed: true,
            sheets: 1.0,
        }
    }
    /// How long it is, and the area of its walls.
    fn size(&self) -> (f64, f64) {
        let round = |s: &Slice| {
            let p = |i: usize| DVec2::from_angle(way(i % ROUND)) * s.out[i % ROUND];
            (0..ROUND).map(|i| p(i).distance(p(i + 1))).sum::<f64>()
        };
        let mut all = (0.0, 0.0);
        for w in self.slices.windows(2) {
            let across = w[0].middle.distance(w[1].middle);
            let long = (w[1].s - w[0].s).hypot(across);
            all.0 += long;
            all.1 += 0.5 * long * (round(&w[0]) + round(&w[1]));
        }
        all
    }
}

fn way(i: usize) -> f64 {
    TAU * i as f64 / ROUND as f64
}

/// The longest box of a mesh that is too long to be called a dimple and too shallow for cells of
/// `cell`.
fn find(m: &Mesh, cell: f64) -> Option<Found> {
    let long = SHORT * cell;
    let mut best: Option<(f64, Found)> = None;
    for bunch in bunches(&double(m, 0.5 * cell)) {
        let mut gaps: Vec<f64> = bunch.iter().map(|d| d.gap).collect();
        gaps.sort_by(f64::total_cmp);
        let depth = gaps[gaps.len() / 2];
        let Some(found) = slices(m, &bunch, depth) else {
            continue;
        };
        let size = found.size().0;
        if size > long && best.as_ref().is_none_or(|b| size > b.0) {
            best = Some((size, found));
        }
    }
    best.map(|b| b.1)
}

/// A place on one wall with another across from it.
#[derive(Clone, Copy)]
struct Double {
    at: DVec3,
    area: f64,
    gap: f64,
}

/// Where a mesh has walls across from each other, less than `most` apart.
fn double(m: &Mesh, most: f64) -> Vec<Double> {
    let mut out = Vec::new();
    for (i, &t) in m.t.iter().enumerate() {
        let (n, c) = (m.normal(t), m.corners(t));
        let area = 0.5 * n.length();
        if area < 1e-9 {
            continue;
        }
        let (at, n) = ((c[0] + c[1] + c[2]) / 3.0, n / (2.0 * area));
        let mut gap = f64::MAX;
        for (j, &o) in m.t.iter().enumerate() {
            if i != j {
                if let Some(d) = through(at, n, m.corners(o)) {
                    gap = gap.min(d.abs());
                }
            }
        }
        if gap > LAPPED && gap < most {
            out.push(Double { at, area, gap });
        }
    }
    out
}

/// How far along a line a triangle is that it goes through.
fn through(o: DVec3, d: DVec3, [a, b, c]: [DVec3; 3]) -> Option<f64> {
    let (e, f) = (b - a, c - a);
    let p = d.cross(f);
    let det = e.dot(p);
    if det.abs() < 1e-14 {
        return None;
    }
    let s = o - a;
    let u = s.dot(p) / det;
    let q = s.cross(e);
    let v = d.dot(q) / det;
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0).then(|| f.dot(q) / det)
}

/// Places no further apart than two slices, together.
fn bunches(all: &[Double]) -> Vec<Vec<Double>> {
    let mut left: Vec<Double> = all.to_vec();
    let mut out = Vec::new();
    while let Some(first) = left.pop() {
        let mut bunch = vec![first];
        let mut at = 0;
        while at < bunch.len() {
            let p = bunch[at].at;
            let (near, far) = left
                .into_iter()
                .partition(|d: &Double| d.at.distance(p) < 2.0 * STEP);
            bunch.extend::<Vec<Double>>(near);
            left = far;
            at += 1;
        }
        out.push(bunch);
    }
    out
}

/// The way a bunch of places is longest.
fn longest(of: &[Double], middle: DVec3) -> DVec3 {
    let mut e = DVec3::ONE;
    let far = |d: &&Double| d.at.distance(middle);
    if let Some(d) = of.iter().max_by(|a, b| far(a).total_cmp(&far(b))) {
        e = d.at - middle;
    }
    for _ in 0..50 {
        let one = |d: &Double| (d.at - middle) * (d.at - middle).dot(e) * d.area;
        e = of.iter().map(one).sum::<DVec3>().normalize_or(DVec3::X);
    }
    e
}

/// Slices a mesh across where a bunch of its places has walls `depth` apart, and keeps the longest
/// stretch over which they go right round.
fn slices(m: &Mesh, bunch: &[Double], depth: f64) -> Option<Found> {
    let area: f64 = bunch.iter().map(|d| d.area).sum();
    let from = bunch.iter().map(|d| d.at * d.area).sum::<DVec3>() / area;
    let e = longest(bunch, from);
    let side = if e.y.abs() < 0.8 { DVec3::Y } else { DVec3::X };
    let u = side.reject_from_normalized(e).normalize();
    let mut found = Found {
        from,
        axes: [e, u, e.cross(u)],
        slices: Vec::new(),
    };
    let on: Vec<(f64, DVec2)> = bunch.iter().map(|d| found.flat(d.at)).collect();
    let lo = on.iter().map(|p| p.0).fold(f64::MAX, f64::min);
    let hi = on.iter().map(|p| p.0).fold(f64::MIN, f64::max);
    let flat: Vec<[(f64, DVec2); 3]> =
        m.t.iter()
            .map(|&t| m.corners(t).map(|p| found.flat(p)))
            .collect();
    let mut runs: Vec<Vec<Slice>> = vec![Vec::new()];
    for i in 0..=((hi - lo) / STEP) as usize {
        let s = lo + (i as f64 + 0.5) * STEP;
        let near = on.iter().filter(|p| (p.0 - s).abs() < 2.0 * STEP);
        let (a, b) = near.fold((DVec2::MAX, DVec2::MIN), |r, p| {
            (r.0.min(p.1), r.1.max(p.1))
        });
        let Some((middle, out)) = outline(&cut(&flat, s), a - depth, b + depth, depth) else {
            continue;
        };
        let last = runs.last_mut().expect("there is always one");
        let on = last.last().is_none_or(|l: &Slice| {
            s - l.s < 3.5 * STEP && middle.distance(l.middle) < (s - l.s).max(depth)
        });
        let one = Slice { s, middle, out };
        if on {
            last.push(one);
        } else {
            runs.push(vec![one]);
        }
    }
    let long = |r: &Vec<Slice>| r.last().map_or(0.0, |l| l.s - r[0].s);
    let best = runs
        .into_iter()
        .max_by(|a, b| long(a).total_cmp(&long(b)))?;
    found.slices = best;
    (found.slices.len() > 1).then_some(found)
}

/// Where triangles go through the plane at `s`.
fn cut(flat: &[[(f64, DVec2); 3]], s: f64) -> Vec<[DVec2; 2]> {
    let one = |t: &[(f64, DVec2); 3]| {
        let side = |k: usize| (t[k], t[(k + 1) % 3]);
        let through = (0..3).map(side).filter(|(a, b)| (a.0 < s) != (b.0 < s));
        let at: Vec<DVec2> = through
            .map(|(a, b)| a.1.lerp(b.1, (s - a.0) / (b.0 - a.0)))
            .collect();
        (at.len() == 2).then(|| [at[0], at[1]])
    };
    flat.iter().filter_map(one).collect()
}

/// The outline of what a slice's walls enclose between `lo` and `hi`: its middle, and how far out
/// it is all round. None if they do not close.
///
/// The walls are thickened until holes narrower than [`HOLE`] of the depth are shut. What is then
/// cut off from the outside is the inside, too small by as much as they were thickened.
fn outline(walls: &[[DVec2; 2]], lo: DVec2, hi: DVec2, depth: f64) -> Option<(DVec2, Vec<f64>)> {
    let thick = 0.5 * HOLE * depth;
    let n = ((hi - lo) / DOT).ceil().as_i64vec2();
    let n = (n.x as usize + 1, n.y as usize + 1);
    let at = |i: usize| lo + DVec2::new((i % n.0) as f64, (i / n.0) as f64) * DOT;
    let off = |p: DVec2| {
        let one = |[a, b]: &[DVec2; 2]| {
            let d = *b - *a;
            let f = ((p - *a).dot(d) / d.length_squared().max(1e-18)).clamp(0.0, 1.0);
            (*a + d * f).distance(p)
        };
        walls.iter().map(one).fold(f64::MAX, f64::min)
    };
    // 0: a wall, or outside; 1: not yet known.
    let mut open: Vec<bool> = (0..n.0 * n.1).map(|i| off(at(i)) > thick).collect();
    let mut flood = |from: Vec<usize>| {
        let mut all = from;
        all.retain(|&i| std::mem::replace(&mut open[i], false));
        let mut k = 0;
        while k < all.len() {
            let (x, y) = (all[k] % n.0, all[k] / n.0);
            let next = [
                (x > 0).then(|| all[k] - 1),
                (x + 1 < n.0).then(|| all[k] + 1),
                (y > 0).then(|| all[k] - n.0),
                (y + 1 < n.1).then(|| all[k] + n.0),
            ];
            let next = next.into_iter().flatten();
            all.extend(next.filter(|&i| std::mem::replace(&mut open[i], false)));
            k += 1;
        }
        all
    };
    let rim = |i: &usize| {
        let (x, y) = (i % n.0, i / n.0);
        x == 0 || y == 0 || x + 1 == n.0 || y + 1 == n.1
    };
    flood((0..n.0 * n.1).filter(rim).collect());
    let rooms = (0..n.0 * n.1).map(|i| flood(vec![i]));
    let inside = rooms.max_by_key(Vec::len).filter(|r| r.len() > 30)?;
    let inside: Vec<DVec2> = inside.into_iter().map(at).collect();
    let middle = inside.iter().sum::<DVec2>() / inside.len() as f64;
    // Its hull's sides, moved out again.
    let hull = hull(inside);
    let side = |i: usize| {
        let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
        let n = -(b - a).perp().normalize();
        (n, (a - middle).dot(n) + thick, a.distance(b))
    };
    let mut sides: Vec<(DVec2, f64, f64)> = (0..hull.len()).map(side).collect();
    // The short ones are only the grain of the dots, but for those that cut off a sharp point:
    // without them its two sides would meet far out.
    loop {
        let n = sides.len();
        let blunt = |i: &usize| sides[(i + n - 1) % n].0.dot(sides[(i + 1) % n].0) > -0.2;
        let short = (0..n).filter(|&i| sides[i].2 < 4.0 * DOT && blunt(&i));
        let Some(i) = short.min_by(|&a, &b| sides[a].2.total_cmp(&sides[b].2)) else {
            break;
        };
        sides.remove(i);
    }
    let out = (0..ROUND).map(|i| {
        let d = DVec2::from_angle(way(i));
        let ahead = sides.iter().filter(|s| s.0.dot(d) > 1e-9);
        let one = ahead.map(|s| s.1 / s.0.dot(d));
        one.fold(f64::MAX, f64::min)
    });
    let out: Vec<f64> = out.collect();
    out.iter().all(|&r| r < 1.0).then_some((middle, out))
}

/// The convex hull, anticlockwise.
fn hull(mut p: Vec<DVec2>) -> Vec<DVec2> {
    p.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    let half = |all: &mut dyn Iterator<Item = &DVec2>| {
        let mut h: Vec<DVec2> = Vec::new();
        for &q in all {
            while h.len() > 1
                && (h[h.len() - 1] - h[h.len() - 2]).perp_dot(q - h[h.len() - 1]) <= 0.0
            {
                h.pop();
            }
            h.push(q);
        }
        h.pop();
        h
    };
    let mut out = half(&mut p.iter());
    out.extend(half(&mut p.iter().rev()));
    out
}

/// Takes a box out of a panel, as a member of its own.
fn take_out(of: &mut Parts, k: usize, n: usize, found: &Found) {
    let name = format!("{}_box{}", of.parts[k].name, ["", "_2", "_3", "_4"][n]);
    let is = |p| found.has(p);
    move_out(of, k, name, &is, &found.swept(), found.size().1);
}

/// Makes a member of the triangles of a panel whose middles it `has`, with walls of that area. If
/// little is left of the panel, it becomes the member.
pub fn move_out(
    of: &mut Parts,
    k: usize,
    name: String,
    has: &dyn Fn(DVec3) -> bool,
    swept: &Swept,
    walls: f64,
) {
    let b = of.parts.len();
    let p = &mut of.parts[k];
    let (all, kg) = (p.mesh.area(), p.mass);
    let middle = |t: [u32; 3]| p.mesh.corners(t).into_iter().sum::<DVec3>() / 3.0;
    let (boxed, mut rest): (Vec<_>, Vec<_>) = p.mesh.t.iter().partition(|&&t| has(middle(t)));
    let mesh = |t: Vec<[u32; 3]>| {
        let x = p.mesh.x.clone();
        let mut m = Mesh { x, t };
        m.pack();
        m
    };
    let own = mesh(boxed);
    // Its flanges go with it.
    let near = Seek::new(&own);
    let far = |i: u32| near.near(p.mesh.x[i as usize]).1;
    for scrap in pieces(&rest) {
        if scrap.iter().flatten().all(|&i| far(i) < FLANGE) {
            let scrap: BTreeSet<[u32; 3]> = scrap.into_iter().collect();
            rest.retain(|t| !scrap.contains(t));
        }
    }
    let rest = mesh(rest);
    let gone = 1.0 - rest.area() / all;
    // Little is left where most of it was flanges.
    let whole = rest.area() < 0.2 * all;
    let share = if whole { 1.0 } else { gone };
    let gauge = kg * share / p.material.density() / walls;
    let gauge = gauge.min(p.held.max(p.gauge));
    let run = Run {
        to: 0.0,
        gauge,
        sheets: 1.0,
    };
    let seams = seams(&rest, &own);
    let mut new = Part {
        name,
        role: p.role,
        shape: Shape::Rod(Rod::new(swept, run)),
        material: p.material,
        gauge,
        held: p.held,
        thin: p.thin,
        deep: p.deep,
        mesh: own,
        mass: kg * share,
        even: p.even * share,
        at: Vec::new(),
    };
    if whole {
        new.name = std::mem::take(&mut p.name);
        new.at = std::mem::take(&mut p.at);
        *p = new;
        return;
    }
    (p.mass, p.even, p.mesh) = (p.mass - new.mass, p.even - new.even, rest);
    // Each load and each fastener to whichever it is on.
    let (panel, tube) = (Seek::new(&p.mesh), Seek::new(&new.mesh));
    let on = |q: DVec3| tube.near(q).1 < panel.near(q).1;
    (new.at, p.at) = std::mem::take(&mut p.at).into_iter().partition(|a| on(a.0));
    let mut more = Vec::new();
    for j in of.joins.iter_mut().filter(|j| j.parts.contains(&k)) {
        let (its, left) = std::mem::take(&mut j.points)
            .into_iter()
            .partition(|&q| on(q));
        j.points = left;
        let its: Vec<DVec3> = its;
        if !its.is_empty() {
            more.push(Join {
                parts: j.parts.map(|o| if o == k { b } else { o }),
                points: its,
                ..j.clone()
            });
        }
    }
    of.joins.retain(|j| !j.points.is_empty());
    of.joins.extend(more);
    of.joins.push(Join {
        parts: [k, b],
        kind: JoinKind::Weld,
        points: seams,
        one: true,
    });
    of.parts.push(new);
}

/// Triangles that share points, together.
fn pieces(t: &[[u32; 3]]) -> Vec<Vec<[u32; 3]>> {
    let mut left = t.to_vec();
    let mut out = Vec::new();
    while let Some(first) = left.pop() {
        let (mut all, mut has) = (vec![first], BTreeSet::from(first));
        loop {
            let (more, rest): (Vec<_>, Vec<_>) = left
                .into_iter()
                .partition(|t| t.iter().any(|i| has.contains(i)));
            left = rest;
            if more.is_empty() {
                break;
            }
            has.extend(more.iter().flatten());
            all.extend(more);
        }
        out.push(all);
    }
    out
}

/// Places along the edge of a panel where it goes on into its box.
fn seams(rest: &Mesh, own: &Mesh) -> Vec<DVec3> {
    let near = Seek::new(own);
    let rim = rest.on().into_iter().filter(|e| e.1.len() == 1);
    let ends: BTreeSet<u32> = rim.flat_map(|e| e.0).collect();
    let mut out: Vec<DVec3> = Vec::new();
    for i in ends {
        let p = rest.x[i as usize];
        if near.near(p).1 < LAPPED && out.iter().all(|q| q.distance(p) > SEAM) {
            out.push(p);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slice through a box 10 by 5 cm, turned, with a skirt hanging from a corner; the same with a
    /// 3 cm hole in one wall; and without that wall at all.
    #[test]
    fn a_box_is_told_from_a_channel() {
        let turn = DVec2::from_angle(0.5);
        let p = |x: f64, y: f64| turn.rotate(DVec2::new(x, y));
        let open = [
            [p(-0.05, -0.025), p(0.05, -0.025)],
            [p(0.05, -0.025), p(0.05, 0.025)],
            [p(-0.05, 0.025), p(-0.05, -0.025)],
            [p(0.05, -0.025), p(0.2, -0.05)],
        ];
        let size = DVec2::splat(0.12);
        let of = |top: &[[DVec2; 2]]| outline(&[&open, top].concat(), -size, size, 0.05);
        let off = |top: &[[DVec2; 2]]| {
            let (middle, out) = of(top).expect("it closes");
            let one = |(i, r): (usize, &f64)| {
                let at = middle + DVec2::from_angle(way(i)) * *r;
                let q = DVec2::new(turn.x, -turn.y).rotate(at).abs() - DVec2::new(0.05, 0.025);
                // How far from the rectangle, inside it or out.
                (q.max(DVec2::ZERO).length() + q.max_element().min(0.0)).abs()
            };
            out.iter().enumerate().map(one).fold(0.0, f64::max)
        };
        let whole = off(&[[p(0.05, 0.025), p(-0.05, 0.025)]]);
        assert!(whole < 2.5e-3, "{whole}");
        let holed = off(&[
            [p(0.05, 0.025), p(0.01, 0.025)],
            [p(-0.02, 0.025), p(-0.05, 0.025)],
        ]);
        assert!(holed < 9e-3, "{holed}");
        assert!(of(&[]).is_none());
    }
}
