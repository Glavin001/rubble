//! Parts that stand in each other's way, put right before the run: contact keeps surfaces from
//! crossing and cannot tell where one belongs once they do.
//!
//! Real parts do not overlap, but cells of 15 cm miss the true surfaces by a centimetre or two,
//! which is about how far apart a car's panels are. Sheets are pushed off each other the short
//! way. The skins of members and blocks, which only touch and have no strength of their own, are
//! drawn in from what they poke through; where that is not enough the piece is left out. So is a
//! scrap of sheet that is caught both ways: its mass stays with its corners. What that leaves
//! hanging on nothing goes too, and its mass to the nearest metal.

use super::boxes::trim;
use super::flaps::{self, area, pieces, stays};
use super::weave::{finer, left, unweave, Sides, DRAWN};
use engine_crash::contact::shape::{near, Kind};
use engine_crash::crossing::{standing, within as close_by};
use engine_crash::model::{Anchor, Model, Tri, SKIN};
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

/// How far apart surfaces end up that crossed (m).
const GAP: f64 = 1.5e-3;
/// Air left between the faces of two sheets (m): with less they would rest on each other, or
/// lean on each other at the first tremble.
const AIR: f64 = 0.3e-3;
/// A skin's corners are drawn in by this at a time, and no further than `LEAST` of the way.
const STEP: f64 = 0.92;
const LEAST: f64 = 0.4;

/// What was done, and what could not be.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cleared {
    /// The furthest a sheet's corner was moved (m).
    pub moved: f64,
    pub drawn_in: usize,
    pub left_out: usize,
    /// Triangles of sheet left out, and their area (m²).
    pub scraps: usize,
    pub area: f64,
    /// Triangles of crumbs, of flaps and of what hung on nothing.
    pub loose: usize,
    /// Sheets held again next to a joint whose corner of theirs was left out.
    pub rejoined: usize,
    /// Bodies that got a surface where their weight is, and those there was no room for.
    pub covered: usize,
    pub bare: usize,
}

/// `within`: the middle that each corner of a member's or a block's skin is drawn towards.
/// `least`: the area of a cell of sheet.
pub fn clear(
    m: &mut Model,
    within: &BTreeMap<u32, DVec3>,
    boxes: &[[u32; 8]],
    still: &BTreeSet<u32>,
    least: f64,
) -> Cleared {
    let mut done = Cleared::default();
    let from: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
    let mut x = from.clone();
    apart(m, within, still, &BTreeMap::new(), &mut x);
    let most = DRAWN * (least / flaps::cell(1.0)).sqrt();
    unweave(m, within, still, most, &from, &mut x);
    let far = x.iter().zip(&from).map(|(a, b)| a.distance(*b));
    done.moved = far.fold(0.0, f64::max);
    // What is small already goes whole: its quarters would be crumbs.
    let bad = left(m, within, &x).into_iter().flatten().map(|t| t.v);
    let large = bad.filter(|&t| area(t, &x) > least / 16.0).collect();
    finer(m, large, &mut x);
    scraps(m, within, &x, &mut done);
    loose(m, &x, least, &mut done);
    trim(m, boxes, &mut x);
    draw_in(m, within, &mut x, &mut done);
    for (p, x) in m.points.iter_mut().zip(&x) {
        *p = x.to_array();
    }
    done
}

/// Leaves out the smaller of two sheets' triangles that still cross, the most entangled first.
fn scraps(m: &mut Model, within: &BTreeMap<u32, DVec3>, x: &[DVec3], done: &mut Cleared) {
    let sheet = |t: &Tri| !t.v.iter().any(|i| within.contains_key(i));
    let ids: Vec<usize> = (0..m.tris.len()).filter(|&k| sheet(&m.tris[k])).collect();
    let tris: Vec<[u32; 3]> = ids.iter().map(|&k| m.tris[k].v).collect();
    let thick: Vec<f64> = ids.iter().map(|&k| m.tris[k].thick).collect();
    let mut bad = tangled(&tris, &thick, x);
    let area = |k: u32| area(tris[k as usize], x);
    let mut drop = BTreeSet::new();
    while !bad.is_empty() {
        let mut count: BTreeMap<u32, usize> = BTreeMap::new();
        bad.iter()
            .flatten()
            .filter(|&&k| m.tris[ids[k as usize]].material != SKIN)
            .for_each(|&k| *count.entry(k).or_default() += 1);
        let worth = |k: u32, n: usize| n as f64 / area(k);
        let (&k, _) = count
            .iter()
            .max_by(|a, b| worth(*a.0, *a.1).total_cmp(&worth(*b.0, *b.1)))
            .expect("two wheels stand in each other");
        bad.retain(|p| !p.contains(&k));
        drop.insert(ids[k as usize]);
        done.area += area(k);
        let t = m.tris[ids[k as usize]];
        let kg = area(k) * t.thick * m.materials[t.material as usize].density / 3.0;
        m.lumps.extend(t.v.map(|i| (i, kg)));
    }
    done.scraps = drop.len();
    let mut k = 0;
    m.tris.retain(|_| {
        k += 1;
        !drop.contains(&(k - 1))
    });
}

/// Leaves out crumbs and flaps smaller than `least`, and pieces of sheet that nothing holds.
fn loose(m: &mut Model, x: &[DVec3], least: f64, done: &mut Cleared) {
    let ends = m.mounts.iter().flat_map(|h| h.ends);
    let hung = ends.filter_map(|a| match a {
        Anchor::Point(i) => Some(i),
        Anchor::Body(_) => None,
    });
    let held: BTreeSet<u32> = m.ties.iter().map(|t| t.point).chain(hung).collect();
    let ids: Vec<usize> = (0..m.tris.len())
        .filter(|&k| m.tris[k].material != SKIN)
        .collect();
    let tris: Vec<[u32; 3]> = ids.iter().map(|&k| m.tris[k].v).collect();
    let mut stay = stays(&tris, x, least, &held);
    straps(&tris, x, &held, &mut stay);
    // Of those, the ones that hang together with something held.
    let mut found = held;
    loop {
        let before = found.len();
        for (t, _) in tris.iter().zip(&stay).filter(|s| *s.1) {
            if t.iter().any(|i| found.contains(i)) {
                found.extend(t);
            }
        }
        if found.len() == before {
            break;
        }
    }
    (stay.iter_mut().zip(&tris)).for_each(|(s, t)| *s &= found.contains(&t[0]));
    let mut gone: BTreeMap<u32, f64> = BTreeMap::new();
    let mut kept = BTreeSet::new();
    let mut drop = BTreeSet::new();
    for ((&k, &t), stay) in ids.iter().zip(&tris).zip(stay) {
        if stay {
            kept.extend(t);
            continue;
        }
        drop.insert(k);
        let of = m.tris[k];
        let kg = area(t, x) * of.thick * m.materials[of.material as usize].density / 3.0;
        t.iter().for_each(|&i| *gone.entry(i).or_default() += kg);
        done.area += area(t, x);
    }
    done.loose = drop.len();
    let mut k = 0;
    m.tris.retain(|_| {
        k += 1;
        !drop.contains(&(k - 1))
    });
    for (i, kg) in &mut m.lumps {
        if let Some(more) = gone.get_mut(i) {
            *more += std::mem::take(kg);
        }
    }
    m.lumps.retain(|l| l.1 != 0.0);
    for (i, kg) in gone {
        let far = |k: &u32| x[*k as usize].distance_squared(x[i as usize]);
        let near = kept.iter().min_by(|a, b| far(a).total_cmp(&far(b)));
        m.lumps.push((*near.expect("some sheet is held"), kg));
    }
}

/// A small piece that is held firmly is no crumb, whatever its size: the beam over a windscreen is
/// all small pieces where a coarse roof cuts through it. Firmly is by three corners that are no
/// line, each held by something else.
fn straps(tris: &[[u32; 3]], x: &[DVec3], held: &BTreeSet<u32>, stay: &mut [bool]) {
    let small: Vec<Vec<usize>> = pieces(tris, x)
        .into_iter()
        .map(|p| p.1)
        .filter(|p| !stay[p[0]])
        .collect();
    let mut firm: BTreeSet<u32> = held.clone();
    let kept = tris.iter().zip(&*stay).filter(|s| *s.1);
    firm.extend(kept.flat_map(|s| s.0));
    loop {
        let before = firm.len();
        for p in &small {
            if stay[p[0]] {
                continue;
            }
            let by: BTreeSet<u32> = p.iter().flat_map(|&k| tris[k]).collect();
            let by: Vec<DVec3> = by.intersection(&firm).map(|&i| x[i as usize]).collect();
            if wide(&by) {
                for &k in p {
                    stay[k] = true;
                    firm.extend(tris[k]);
                }
            }
        }
        if firm.len() == before {
            break;
        }
    }
}

/// Whether places are no line: a piece held by them cannot swing about it.
fn wide(at: &[DVec3]) -> bool {
    let Some(&a) = at.first() else {
        return false;
    };
    let far = |p: &&DVec3| p.distance_squared(a);
    let b = *at.iter().max_by(|p, q| far(p).total_cmp(&far(q))).unwrap();
    let long = a.distance(b);
    let off = |p: &DVec3| (*p - a).cross(b - a).length() / long;
    long > 0.0 && at.iter().map(off).fold(0.0, f64::max) > 0.1 * long
}

/// Pushes sheets off each other, and off what can be neither pushed nor drawn in.
///
/// Where it is known which of its `sides` a sheet belongs on, it goes there.
pub fn apart(
    m: &Model,
    within: &BTreeMap<u32, DVec3>,
    still: &BTreeSet<u32>,
    sides: &Sides,
    x: &mut [DVec3],
) {
    let mut firm = vec![false; x.len()];
    still.iter().for_each(|&i| firm[i as usize] = true);
    let (mut tris, mut thick, mut part) = (Vec::new(), Vec::new(), Vec::new());
    for t in &m.tris {
        if t.v.iter().any(|i| within.contains_key(i)) {
            continue;
        }
        if t.material == SKIN {
            t.v.iter().for_each(|&i| firm[i as usize] = true);
        }
        tris.push(t.v);
        thick.push(t.thick);
        part.push(t.part);
    }
    let mut on: BTreeMap<[u32; 2], usize> = BTreeMap::new();
    for t in &tris {
        for c in 0..3 {
            let (a, b) = (t[c], t[(c + 1) % 3]);
            *on.entry([a.min(b), a.max(b)]).or_default() += 1;
        }
    }
    for _ in 0..300 {
        let bad = standing(&tris, x);
        let touch = touching(&tris, &thick, x);
        if bad.is_empty() && touch.is_empty() {
            return;
        }
        for (kind, v, least) in touch {
            let p = v.map(|i| x[i as usize]);
            let n = near(kind, &p);
            let way = if n.gap > 1e-6 { n.n } else { across(kind, &p) };
            let w = [0, 1, 2, 3].map(|k| if firm[v[k] as usize] { 0.0 } else { n.w[k] });
            let give: f64 = w.iter().map(|w| w * w).sum();
            if give > 1e-9 && n.gap < least {
                let by = (least + AIR - n.gap) / give;
                (0..4).for_each(|k| x[v[k] as usize] += way * (w[k] * by));
            }
        }
        for [a, b] in bad {
            for (s, t) in [(a, b), (b, a)] {
                let side = sides.get(&[part[s as usize], part[t as usize]]);
                let (s, t) = (tris[s as usize], tris[t as usize]);
                for c in 0..3 {
                    push(&on, x, &firm, [s[c], s[(c + 1) % 3]], t, side.copied());
                }
            }
        }
    }
}

/// Whether a triangle so thick crosses and touches nothing.
pub fn free(m: &Model, p: &[DVec3; 3], thick: f64) -> bool {
    let (lo, hi) = (p[0].min(p[1]).min(p[2]), p[0].max(p[1]).max(p[2]));
    let (mut tris, mut x, mut thicks) = (vec![[0, 1, 2]], p.to_vec(), vec![thick]);
    for t in &m.tris {
        let c = t.v.map(|i| DVec3::from(m.points[i as usize]));
        let reach = DVec3::splat(0.5 * (thick + t.thick) + AIR);
        let (from, to) = (c[0].min(c[1]).min(c[2]), c[0].max(c[1]).max(c[2]));
        if (from - reach).cmple(hi).all() && (to + reach).cmpge(lo).all() {
            let n = x.len() as u32;
            tris.push([n, n + 1, n + 2]);
            thicks.push(t.thick);
            x.extend(c);
        }
    }
    (1..tris.len()).all(|k| {
        let two = [tris[0], tris[k]];
        standing(&two, &x).is_empty() && touching(&two, &[thick, thicks[k]], &x).is_empty()
    })
}

/// Points on triangles and sides on sides, nearer than what is left alone.
fn touching(tris: &[[u32; 3]], thick: &[f64], x: &[DVec3]) -> Vec<(Kind, [u32; 4], f64)> {
    let mut out = Vec::new();
    let most = thick.iter().fold(0.0f64, |a, &b| a.max(b));
    close_by(tris, x, most + AIR, |a, b| {
        let least = 0.5 * (thick[a as usize] + thick[b as usize]) + AIR;
        let near =
            |&(kind, v): &(Kind, [u32; 4])| near(kind, &v.map(|i| x[i as usize])).gap < least;
        let all = pairs(tris[a as usize], tris[b as usize]).into_iter();
        out.extend(all.filter(near).map(|(kind, v)| (kind, v, least)));
    });
    out
}
/// Pairs of triangles that cross or touch.
fn tangled(tris: &[[u32; 3]], thick: &[f64], x: &[DVec3]) -> Vec<[u32; 2]> {
    let mut out = standing(tris, x);
    // What the pushing could not quite part may rest there, but not nearly touch.
    let touch = |k: u32| 0.25 * thick[k as usize];
    let most = thick.iter().fold(0.0f64, |a, &b| a.max(b));
    close_by(tris, x, most, |a, b| {
        let all = pairs(tris[a as usize], tris[b as usize]).into_iter();
        let mut gaps = all.map(|(kind, v)| near(kind, &v.map(|i| x[i as usize])).gap);
        if gaps.any(|g| g < touch(a) + touch(b)) {
            out.push([a, b]);
        }
    });
    out
}
/// Every point of one and triangle of the other, and side and side, that share nothing.
fn pairs(p: [u32; 3], q: [u32; 3]) -> Vec<(Kind, [u32; 4])> {
    let mut out = Vec::new();
    for c in 0..3 {
        for (p, q) in [(p, q), (q, p)] {
            if !q.contains(&p[c]) {
                out.push((Kind::Face, [p[c], q[0], q[1], q[2]]));
            }
        }
        for d in 0..3 {
            let (e, f) = ([p[c], p[(c + 1) % 3]], [q[d], q[(d + 1) % 3]]);
            if !e.contains(&f[0]) && !e.contains(&f[1]) {
                out.push((Kind::Edge, [e[0], e[1], f[0], f[1]]));
            }
        }
    }
    out
}
/// The way to part two things that touch.
fn across(kind: Kind, p: &[DVec3; 4]) -> DVec3 {
    let n = match kind {
        Kind::Face => (p[2] - p[1]).cross(p[3] - p[1]),
        Kind::Edge => (p[1] - p[0]).cross(p[3] - p[2]),
    };
    n.normalize_or(DVec3::Y)
}

/// If side `e` goes through triangle `t`, moves both the short way until it does not, or to the
/// `side` of it that it belongs on (1 along its normal, −1 against it).
fn push(
    on: &BTreeMap<[u32; 2], usize>,
    x: &mut [DVec3],
    firm: &[bool],
    e: [u32; 2],
    t: [u32; 3],
    side: Option<f64>,
) {
    if e.iter().any(|i| t.contains(i)) {
        return;
    }
    let [a, b] = e.map(|i| x[i as usize]);
    let c = t.map(|i| x[i as usize]);
    let n = (c[1] - c[0]).cross(c[2] - c[0]).normalize_or_zero();
    let (u, v) = ((a - c[0]).dot(n), (b - c[0]).dot(n));
    if u * v >= 0.0 {
        return;
    }
    let share = |p: DVec3| -> [f64; 3] {
        let all = (c[1] - c[0]).cross(c[2] - c[0]).dot(n);
        std::array::from_fn(|k| {
            (c[(k + 2) % 3] - c[(k + 1) % 3])
                .cross(p - c[(k + 1) % 3])
                .dot(n)
                / all
        })
    };
    let f = u / (u - v);
    let p = a.lerp(b, f);
    let w = share(p);
    if w.iter().any(|&w| w < 0.0) {
        return;
    }
    // Back out the end that is less far through, or on the wrong side.
    let k = match side {
        Some(s) => (v * s < 0.0) as usize,
        None => (v.abs() < u.abs()) as usize,
    };
    let through = [u, v][k];
    let mut best = through.abs();
    let mut way = -n * through.signum();
    let mut who = vec![(e[k], 1.0)];
    let near = share([a, b][k]).map(|w| w.clamp(0.0, 1.0));
    let sum: f64 = near.iter().sum();
    who.extend(t.iter().zip(near).map(|(&i, w)| (i, -w / sum)));
    // Or out past the sheet's outline, if that is nearer.
    for k in 0..3 {
        let (i, j) = (t[(k + 1) % 3], t[(k + 2) % 3]);
        if on[&[i.min(j), i.max(j)]] > 1 {
            continue;
        }
        let (q, r) = (x[i as usize], x[j as usize]);
        let out = (r - q).cross(n).normalize_or_zero();
        let far = (q - p).dot(out);
        if far < best {
            best = far;
            way = out;
            let s = ((p - q).dot(r - q) / (r - q).length_squared()).clamp(0.0, 1.0);
            who = vec![(e[0], 1.0 - f), (e[1], f), (i, s - 1.0), (j, -s)];
        }
    }
    who.retain(|&(i, _)| !firm[i as usize]);
    let give: f64 = who.iter().map(|w| w.1 * w.1).sum();
    if give > 1e-9 {
        let by = (best + GAP) / give;
        for (i, w) in who {
            x[i as usize] += way * (w * by);
        }
    }
}

fn draw_in(m: &mut Model, within: &BTreeMap<u32, DVec3>, x: &mut [DVec3], done: &mut Cleared) {
    let full: BTreeMap<u32, DVec3> = within.keys().map(|&i| (i, x[i as usize])).collect();
    let mut share: BTreeMap<u32, f64> = BTreeMap::new();
    loop {
        let tris: Vec<[u32; 3]> = m.tris.iter().map(|t| t.v).collect();
        let (mut pull, mut drop) = (BTreeSet::new(), BTreeSet::new());
        let thick: Vec<f64> = m.tris.iter().map(|t| t.thick).collect();
        for pair in tangled(&tris, &thick, x) {
            for k in pair {
                let t = tris[k as usize];
                if !t.iter().all(|i| within.contains_key(i)) {
                    continue;
                }
                if t.iter().any(|i| share.get(i).is_some_and(|&s| s < LEAST)) {
                    drop.insert(k as usize);
                } else {
                    pull.extend(t);
                }
            }
        }
        if pull.is_empty() && drop.is_empty() {
            break;
        }
        for i in pull {
            let s = share.entry(i).or_insert(1.0);
            *s *= STEP;
            x[i as usize] = within[&i].lerp(full[&i], *s);
        }
        done.left_out += drop.len();
        let mut k = 0;
        m.tris.retain(|_| {
            k += 1;
            !drop.contains(&(k - 1))
        });
    }
    done.drawn_in = share.len();
}
