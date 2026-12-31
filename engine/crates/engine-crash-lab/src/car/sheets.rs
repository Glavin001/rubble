//! Makes one sheet of patches that lap over each other or nearly meet, as a fitted panel's faces
//! do. Each patch is cut by itself, so its outline and bends stay; metal drawn twice is taken away
//! once; and where one patch's outline runs along another, both get corners at the same places
//! along it, which then are one.

use super::flaps::{cell, pieces, stays};
use super::mend::{mend, tidy};
use super::net::{key, on_line, Mesh, Net, Seek};
use super::remesh::remesh;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

/// A patch lying on another this near is the same metal drawn twice (m).
const LAP: f64 = 0.015;
/// Outlines this near were meant to meet (m).
const REACH: f64 = 0.03;
/// Patches that lap are cut this fine to be trimmed (m).
const FINE: f64 = 0.02;
/// A patch smaller than this share of a cell is left out.
const SCRAP: f64 = 0.03;
/// A sheet is cut finer if more than this share of it is lost, or a corner is this share of a
/// cell from its place.
const GONE: f64 = 0.25;
const ASTRAY: f64 = 0.4;

/// One sheet of triangles about `size` across with a corner at each of `held`, and which corner
/// that is. What is so narrow that cells of that size would lose it is cut finer.
pub fn sheet(m: &Mesh, held: &[DVec3], size: f64) -> (Mesh, Vec<u32>) {
    let mut best: Option<(f64, (Mesh, Vec<u32>))> = None;
    for finer in [1.0, 0.6, 0.4, 0.25, 0.15, 0.1] {
        let patches = patches(m, size * finer);
        let whole: f64 = patches.iter().map(Mesh::area).sum();
        // Of a narrow one there may be nothing left.
        let Some(cut) = cut(patches, held, size * finer) else {
            continue;
        };
        // How much of it is gone, and how far off the furthest corner is.
        let far = cut.1.iter().zip(held);
        let far = far.map(|(&i, p)| cut.0.x[i as usize].distance(*p));
        let lost = (1.0 - cut.0.area() / whole) / GONE;
        let bad = (far.fold(0.0, f64::max) / (ASTRAY * size)).max(lost);
        if best.as_ref().is_none_or(|b| bad < b.0) {
            best = Some((bad, cut));
        }
        // The last sizes are only for what is still gone altogether.
        if best.as_ref().is_some_and(|b| b.0 < 1.0 || finer <= 0.25) {
            break;
        }
    }
    crumbs(best.expect("cut at least once").1, size)
}

/// Sewing and trimming can leave crumbs and flaps. They go, and what was to be held there holds
/// the nearest corner, unless that is far off: then it is a small piece in its own right.
fn crumbs((mut m, ids): (Mesh, Vec<u32>), size: f64) -> (Mesh, Vec<u32>) {
    let all = pieces(&m.t, &m.x);
    let least = cell(size).min(all[0].0);
    let large = all.iter().filter(|p| p.0 >= least).flat_map(|p| &p.1);
    let large: BTreeSet<u32> = large.flat_map(|&k| m.t[k]).collect();
    let nearest = |p: DVec3, of: &BTreeSet<u32>, x: &[DVec3]| {
        let far = |i: &u32| x[*i as usize].distance_squared(p);
        let all = of.iter().min_by(|a, b| far(a).total_cmp(&far(b)));
        *all.expect("a sheet has corners")
    };
    let at: Vec<DVec3> = ids.iter().map(|&i| m.x[i as usize]).collect();
    let far = |p: DVec3| m.x[nearest(p, &large, &m.x) as usize].distance(p) > 0.5 * size;
    let alone = ids.iter().zip(&at).filter(|(_, p)| far(**p));
    let alone: BTreeSet<u32> = alone.map(|(&i, _)| i).collect();
    let mut stay = stays(&m.t, &m.x, least, &alone).into_iter();
    m.t.retain(|_| stay.next() == Some(true));
    let kept: BTreeSet<u32> = m.t.iter().flatten().copied().collect();
    let ids: Vec<u32> = at.into_iter().map(|p| nearest(p, &kept, &m.x)).collect();
    let to = m.pack();
    let new = |i: u32| to[i as usize].expect("it was kept");
    (m, ids.into_iter().map(new).collect())
}

fn cut(mut patches: Vec<Mesh>, held: &[DVec3], size: f64) -> Option<(Mesh, Vec<u32>)> {
    if patches.len() == 1 {
        orient(&mut patches[0]);
        return Some(remesh(&patches[0], held, size));
    }
    // Sewn together finer than wanted, then cut as one.
    let (fine, ids) = sewn(patches, held, 0.5 * size);
    let held: Vec<DVec3> = ids.iter().map(|&i| fine.x[i as usize]).collect();
    let (mut out, ids) = remesh(&fine, &held, size);
    let to = mend(&mut out, &ids.iter().copied().collect(), size);
    orient(&mut out);
    let new = out.pack();
    if out.t.is_empty() {
        return None;
    }
    let nearest = |p: DVec3| {
        let far = |i: &usize| out.x[*i].distance_squared(p);
        let all = (0..out.x.len()).min_by(|a, b| far(a).total_cmp(&far(b)));
        all.expect("a sheet has corners") as u32
    };
    let ids = ids.iter().zip(&held);
    let ids = ids.map(|(&i, &p)| new[to[i as usize] as usize].unwrap_or_else(|| nearest(p)));
    let ids = ids.collect();
    Some((out, ids))
}

fn sewn(mut patches: Vec<Mesh>, held: &[DVec3], size: f64) -> (Mesh, Vec<u32>) {
    patches.iter_mut().for_each(orient);
    let mut holds = Holds::new(&patches, size);
    let held: Vec<usize> = held.iter().map(|&p| holds.on_any(p)).collect();
    let asked = holds.all.len();
    for a in 0..patches.len() {
        for b in 0..patches.len() {
            if a != b {
                seam(&patches[a], a, b, &mut holds);
            }
        }
    }
    let mut out = Mesh::default();
    // Where each hold's corner is; those of one place become one.
    let mut at = vec![0; holds.all.len()];
    for (k, patch) in patches.iter().enumerate() {
        let mine: Vec<usize> = (0..at.len()).filter(|&h| holds.all[h].0 == k).collect();
        let p: Vec<DVec3> = mine.iter().map(|&h| holds.all[h].1).collect();
        let (cut, ids) = remesh(patch, &p, size);
        let base = out.x.len() as u32;
        out.x.extend(&cut.x);
        out.t.extend(cut.t.iter().map(|t| t.map(|i| i + base)));
        mine.iter().zip(ids).for_each(|(&h, i)| at[h] = i + base);
    }
    let mut to: Vec<u32> = (0..out.x.len() as u32).collect();
    for group in holds.groups() {
        // Where something is held, if anything is there: else in the middle.
        let fixed: Vec<usize> = group.iter().copied().filter(|&h| h < asked).collect();
        let by = if fixed.is_empty() { &group } else { &fixed };
        let sum = by.iter().map(|&h| out.x[at[h] as usize]).sum::<DVec3>();
        out.x[at[group[0]] as usize] = sum / by.len() as f64;
        group
            .iter()
            .for_each(|&h| to[at[h] as usize] = at[group[0]]);
    }
    out.t
        .iter_mut()
        .for_each(|t| *t = t.map(|i| to[i as usize]));
    tidy(&mut out);
    zip(&mut out, 0.45 * size, &mut to);
    orient(&mut out);
    let new = out.pack();
    let ids = held.iter().map(|&h| new[top(&to, at[h]) as usize]);
    let ids = ids.map(|i| i.expect("a held corner stays")).collect();
    (out, ids)
}

fn top(to: &[u32], mut i: u32) -> u32 {
    while to[i as usize] != i {
        i = to[i as usize];
    }
    i
}

/// Closes the slits left along seams, where one side of it has a corner between two shared ones
/// and the other has none, or has one near it.
fn zip(m: &mut Mesh, near: f64, to: &mut [u32]) {
    loop {
        let on = m.on();
        let mut next: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        for (e, _) in on.iter().filter(|e| e.1.len() == 1) {
            next.entry(e[0]).or_default().insert(e[1]);
            next.entry(e[1]).or_default().insert(e[0]);
        }
        let x = |i: u32| m.x[i as usize];
        // A corner against a side: the side is cut there.
        let cut = on.iter().filter(|e| e.1.len() == 1).find_map(|(e, who)| {
            let mut both = next[&e[0]].intersection(&next[&e[1]]);
            let far = |v: u32| on_line(x(v), x(e[0]), x(e[1])).distance(x(v));
            let v = both.find(|&&v| !m.t[who[0]].contains(&v) && far(v) < near)?;
            Some((who[0], *e, *v))
        });
        if let Some((k, e, v)) = cut {
            let t = m.t[k];
            let swap = |from: u32| t.map(|i| if i == from { v } else { i });
            m.t[k] = swap(e[0]);
            m.t.push(swap(e[1]));
            continue;
        }
        // A corner against a corner: they become one.
        let pair = next.iter().find_map(|(&a, of)| {
            let across = of.iter().flat_map(|v| &next[v]).filter(|&&b| b > a);
            let mut close = across.filter(|&&b| x(a).distance(x(b)) < near);
            let b = close.find(|&&b| {
                let shared = of.intersection(&next[&b]).count();
                shared > 1 && !on.contains_key(&key(a, b))
            })?;
            Some((a, *b))
        });
        let Some((a, b)) = pair else {
            return;
        };
        to[b as usize] = a;
        m.x[a as usize] = 0.5 * (x(a) + x(b));
        for t in &mut m.t {
            *t = t.map(|i| if i == b { a } else { i });
        }
    }
}

/// The patches, largest first, each without what lies on a larger one.
pub fn patches(m: &Mesh, size: f64) -> Vec<Mesh> {
    let mut all = apart(m);
    all.sort_by(|a, b| b.area().total_cmp(&a.area()));
    let (mut whole, mut cut): (Vec<Mesh>, Vec<Mesh>) = (Vec::new(), Vec::new());
    for patch in all {
        let mut left = patch;
        let mut trimmed = false;
        for on in whole.iter().chain(&cut) {
            trimmed |= trim(&mut left, on);
        }
        if !trimmed {
            whole.push(left);
        } else if !left.t.is_empty() {
            cut.extend(apart(&left));
        }
    }
    // Those that are whole and share outlines are one.
    let mut one = Mesh::default();
    for p in whole {
        let base = one.x.len() as u32;
        one.x.extend(p.x);
        one.t.extend(p.t.iter().map(|t| t.map(|i| i + base)));
    }
    let mut kept = apart(&fused(&one));
    kept.extend(cut);
    kept.retain(|p| p.area() > SCRAP * size * size);
    kept.sort_by(|a, b| b.area().total_cmp(&a.area()));
    kept
}

/// Takes away what of `m` lies on another sheet, if any does.
pub fn trim(m: &mut Mesh, on: &Mesh) -> bool {
    let ((a, b), (c, d)) = (m.bounds(), on.bounds());
    if (a - d).max(c - b).max_element() > LAP {
        return false;
    }
    let seek = Seek::new(on);
    let any = !m.t.is_empty() && lies_on(m, on, &seek).iter().any(|&l| l);
    if any {
        *m = cut_up(m, &seek);
        let mut lies = lies_on(m, on, &seek).into_iter();
        m.t.retain(|_| !lies.next().unwrap());
        m.pack();
    }
    any
}

/// Which triangles lie on another patch, facing the same way or the opposite.
fn lies_on(of: &Mesh, on: &Mesh, seek: &Seek) -> Vec<bool> {
    let sides = on.on();
    let lies = |&t: &[u32; 3]| {
        let n = of.normal(t).normalize_or_zero();
        let [a, b, c] = of.corners(t);
        let (q, far, k) = seek.near((a + b + c) / 3.0);
        let u = on.t[k];
        let m = on.normal(u).normalize_or_zero();
        // Over it, not past its outline.
        let rim = (0..3).any(|c| {
            let (a, b) = (u[c], u[(c + 1) % 3]);
            let [p, r] = [a, b].map(|i| on.x[i as usize]);
            sides[&key(a, b)].len() == 1 && on_line(q, p, r).distance(q) < 1e-6
        });
        let past = (q - (a + b + c) / 3.0).reject_from_normalized(m).length();
        far < LAP && !(rim && past > 1e-3) && m.dot(n).abs() > 0.7
    };
    of.t.iter().map(lies).collect()
}

/// Cut fine wherever it comes near the other sheet.
fn cut_up(m: &Mesh, seek: &Seek) -> Mesh {
    let mut net = Net::new(m, 1.0);
    let mut skip = BTreeSet::new();
    loop {
        let mut all = Vec::new();
        for e in net.edges() {
            let long = net.length(e);
            if long <= FINE || skip.contains(&e) {
                continue;
            }
            let mid = 0.5 * (net.x[e[0] as usize] + net.x[e[1] as usize]);
            if seek.near(mid).1 < 0.5 * long + 2.0 * LAP {
                all.push((long, e, mid));
            } else {
                skip.insert(e);
            }
        }
        if all.is_empty() {
            return net.done().0;
        }
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, e, mid) in all {
            if !net.both(e).is_empty() {
                net.cut(e, mid);
            }
        }
    }
}

/// The places that must be corners, by patch, and which of them are one place.
struct Holds<'a> {
    seek: Vec<Seek<'a>>,
    size: f64,
    all: Vec<(usize, DVec3)>,
    up: Vec<usize>,
}

impl<'a> Holds<'a> {
    fn new(patches: &'a [Mesh], size: f64) -> Self {
        Holds {
            seek: patches.iter().map(Seek::new).collect(),
            size,
            all: Vec::new(),
            up: Vec::new(),
        }
    }
    /// A hold on one patch at the place nearest `p`, or the one already near there.
    fn on(&mut self, patch: usize, p: DVec3) -> usize {
        let q = self.seek[patch].near(p).0;
        let far = |h: &usize| self.all[*h].1.distance(q);
        let near = (0..self.all.len()).filter(|&h| self.all[h].0 == patch);
        let near = near.min_by(|a, b| far(a).total_cmp(&far(b)));
        if let Some(h) = near.filter(|h| far(h) < 0.45 * self.size) {
            return h;
        }
        self.all.push((patch, q));
        self.up.push(self.up.len());
        self.all.len() - 1
    }
    fn on_any(&mut self, p: DVec3) -> usize {
        let far = |k: &usize| self.seek[*k].near(p).1;
        let best = (0..self.seek.len()).min_by(|a, b| far(a).total_cmp(&far(b)));
        self.on(best.expect("a sheet has a patch"), p)
    }
    fn top(&self, mut h: usize) -> usize {
        while self.up[h] != h {
            h = self.up[h];
        }
        h
    }
    fn groups(&self) -> Vec<Vec<usize>> {
        let mut by: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for h in 0..self.all.len() {
            by.entry(self.top(h)).or_default().push(h);
        }
        by.into_values().filter(|g| g.len() > 1).collect()
    }
    /// Makes two one place, unless a patch would be pinched together by it.
    fn link(&mut self, a: usize, b: usize) {
        let (a, b) = (self.top(a), self.top(b));
        let of = |t: usize| -> BTreeSet<usize> {
            let all = (0..self.all.len()).filter(|&h| self.top(h) == t);
            all.map(|h| self.all[h].0).collect()
        };
        if a != b && of(a).is_disjoint(&of(b)) {
            self.up[a.max(b)] = a.min(b);
        }
    }
}

/// Holds along the stretches of patch `a`'s outline that run along patch `b`.
fn seam(m: &Mesh, a: usize, b: usize, holds: &mut Holds) {
    let size = holds.size;
    let step = size / 10.0;
    for path in outline(m, step) {
        let n = path.len();
        let near: Vec<bool> = path
            .iter()
            .map(|&p| holds.seek[b].near(p).1 < REACH)
            .collect();
        // Start where a stretch does.
        let start = (0..n).find(|&i| near[i] && !near[(i + n - 1) % n]);
        let Some(start) = start.or(near[0].then_some(0)) else {
            continue;
        };
        let at = |i: usize| path[(start + i) % n];
        let turns = |i: usize| {
            let (p, q) = (at(i + n - 5) - at(i), at(i + 5) - at(i));
            p.normalize_or_zero().dot(q.normalize_or_zero())
        };
        let mut i = 0;
        while i < n {
            if !near[(start + i) % n] {
                i += 1;
                continue;
            }
            let long = (i..n).take_while(|&j| near[(start + j) % n]).count();
            // Its ends, its corners, and evenly between.
            let mut ends = vec![i];
            for j in i + 4..(i + long).saturating_sub(4) {
                let sharpest = (j - 3..=j + 3).all(|k| turns(k) <= turns(j));
                if sharpest && turns(j) > -0.5 && j - ends.last().unwrap() > 4 {
                    ends.push(j);
                }
            }
            ends.push(i + long - 1);
            let mut picks = Vec::new();
            for e in ends.windows(2) {
                let (from, to) = (e[0] as f64, e[1] as f64);
                let parts = ((to - from) * step / size).round();
                if parts < 1.0 {
                    picks.push(((from + to) / 2.0) as usize);
                    continue;
                }
                let k = (0..=parts as usize).map(|k| from + (to - from) * k as f64 / parts);
                picks.extend(k.map(|k| k as usize));
            }
            for j in picks {
                let on = holds.on(a, at(j));
                let there = holds.all[on].1;
                let other = holds.on(b, there);
                if holds.all[other].1.distance(there) < REACH + 0.45 * size {
                    holds.link(on, other);
                }
            }
            i += long;
        }
    }
}

/// The outline's loops, as places `step` apart.
fn outline(m: &Mesh, step: f64) -> Vec<Vec<DVec3>> {
    let mut next: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (e, _) in m.on().iter().filter(|e| e.1.len() == 1) {
        next.entry(e[0]).or_default().push(e[1]);
        next.entry(e[1]).or_default().push(e[0]);
    }
    let mut out = Vec::new();
    while let Some((&start, _)) = next.iter().find(|n| !n.1.is_empty()) {
        let (mut path, mut at) = (vec![m.x[start as usize]], start);
        while let Some(to) = next.get_mut(&at).and_then(|n| n.pop()) {
            next.get_mut(&to).unwrap().retain(|&i| i != at);
            path.push(m.x[to as usize]);
            at = to;
            if at == start {
                break;
            }
        }
        let long: f64 = path.windows(2).map(|w| w[0].distance(w[1])).sum();
        let n = (long / step).round().max(12.0) as usize;
        let (mut even, mut k, mut gone) = (Vec::new(), 0, 0.0);
        for i in 0..n {
            let want = long * i as f64 / n as f64;
            while k + 2 < path.len() && gone + path[k].distance(path[k + 1]) < want {
                gone += path[k].distance(path[k + 1]);
                k += 1;
            }
            let side = path[k].distance(path[k + 1]).max(1e-12);
            even.push(path[k].lerp(path[k + 1], ((want - gone) / side).min(1.0)));
        }
        out.push(even);
    }
    out
}

/// Points in the same place made one, and triangles without area left out.
fn fused(m: &Mesh) -> Mesh {
    let mut at: BTreeMap<[i64; 3], u32> = BTreeMap::new();
    let mut out = Mesh::default();
    let to: Vec<u32> =
        m.x.iter()
            .map(|p| {
                let cell = (*p / 1e-4).round().as_i64vec3().to_array();
                *at.entry(cell).or_insert_with(|| {
                    out.x.push(*p);
                    out.x.len() as u32 - 1
                })
            })
            .collect();
    let mut seen = BTreeSet::new();
    for t in &m.t {
        let t = t.map(|i| to[i as usize]);
        let mut same = t;
        same.sort();
        if out.normal(t).length() > 1e-8 && seen.insert(same) {
            out.t.push(t);
        }
    }
    out
}

/// A mesh's separate pieces.
fn apart(m: &Mesh) -> Vec<Mesh> {
    let mut up: Vec<u32> = (0..m.x.len() as u32).collect();
    fn top(up: &mut [u32], mut i: u32) -> u32 {
        while up[i as usize] != i {
            up[i as usize] = up[up[i as usize] as usize];
            i = up[i as usize];
        }
        i
    }
    for t in &m.t {
        for i in &t[1..] {
            let (a, b) = (top(&mut up, t[0]), top(&mut up, *i));
            up[a as usize] = b;
        }
    }
    let mut out: BTreeMap<u32, Mesh> = BTreeMap::new();
    for t in &m.t {
        out.entry(top(&mut up, t[0])).or_default().t.push(*t);
    }
    out.into_values()
        .map(|p| {
            let mut p = Mesh {
                x: m.x.clone(),
                ..p
            };
            p.pack();
            p
        })
        .collect()
}

/// Turns triangles so that neighbours face the same way.
pub fn orient(m: &mut Mesh) {
    let on = m.on();
    let mut seen = vec![false; m.t.len()];
    for k in 0..m.t.len() {
        if std::mem::replace(&mut seen[k], true) {
            continue;
        }
        let mut next = vec![k];
        while let Some(k) = next.pop() {
            for c in 0..3 {
                let (a, b) = (m.t[k][c], m.t[k][(c + 1) % 3]);
                let who = &on[&key(a, b)];
                if who.len() != 2 {
                    continue;
                }
                let n = who[(who[0] == k) as usize];
                if std::mem::replace(&mut seen[n], true) {
                    continue;
                }
                let i = m.t[n].iter().position(|&i| i == a).unwrap();
                if m.t[n][(i + 1) % 3] == b {
                    m.t[n].swap(1, 2);
                }
                next.push(n);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(o: DVec3, u: DVec3, v: DVec3, n: u32) -> Mesh {
        let mut m = Mesh::default();
        for j in 0..=n {
            for i in 0..=n {
                m.x.push(o + u * (i as f64 / n as f64) + v * (j as f64 / n as f64));
            }
        }
        for j in 0..n {
            for i in 0..n {
                let a = j * (n + 1) + i;
                m.t.extend([[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]);
            }
        }
        m
    }

    /// Two faces that lap over each other and one that stops short of them make one sheet.
    #[test]
    fn faces_make_one_sheet() {
        let mut m = grid(DVec3::ZERO, DVec3::X, DVec3::Y * 0.5, 10);
        let more = [
            grid(
                DVec3::new(0.02, 0.45, 0.003),
                DVec3::X * 0.95,
                DVec3::Y * 0.5,
                9,
            ),
            grid(
                DVec3::new(1.01, 0.01, 0.01),
                DVec3::Y * 0.48,
                DVec3::Z * 0.4,
                8,
            ),
        ];
        for p in more {
            let base = m.x.len() as u32;
            m.x.extend(&p.x);
            m.t.extend(p.t.iter().map(|t| t.map(|i| i + base)));
        }
        let held = [DVec3::new(0.3, 0.2, 0.0), DVec3::new(1.01, 0.2, 0.3)];
        let (s, ids) = sheet(&m, &held, 0.12);
        for (&i, p) in ids.iter().zip(held) {
            assert!(s.x[i as usize].distance(p) < 1e-9);
        }
        // No outline is left along the lap or the bend.
        let on = s.on();
        let open = |f: &dyn Fn(DVec3) -> bool| {
            let sides = on.iter().filter(|e| e.1.len() == 1);
            let sides = sides.filter(|e| e.0.iter().all(|&i| f(s.x[i as usize])));
            let long = sides.map(|(e, _)| s.x[e[0] as usize].distance(s.x[e[1] as usize]));
            long.sum::<f64>()
        };
        let lap = open(&|p| (p.y - 0.5).abs() < 0.06 && p.x > 0.05 && p.x < 0.95);
        let bend = open(&|p| (p.x - 1.0).abs() < 0.03 && p.z < 0.02 && p.y < 0.5);
        println!(
            "{} pieces, {} triangles, area {:.3}, open {lap:.2} and {bend:.2}",
            apart(&s).len(),
            s.t.len(),
            s.area()
        );
        assert_eq!(apart(&s).len(), 1);
        assert!((s.area() - 1.13).abs() < 0.04);
        assert!(lap < 0.1 && bend < 0.1);
        assert!(on.values().all(|w| w.len() <= 2));
    }
}
