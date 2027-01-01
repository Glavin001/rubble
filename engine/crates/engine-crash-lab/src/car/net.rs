//! A triangle mesh that can be cut, joined and smoothed in place, keeping its outline, its bends
//! and the points things are joined at.

use engine_vehiclegen::kit::prim::nearest_on_triangle;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

/// Points and triangles.
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub x: Vec<DVec3>,
    pub t: Vec<[u32; 3]>,
}

pub fn key(a: u32, b: u32) -> [u32; 2] {
    [a.min(b), a.max(b)]
}
pub fn sides(t: [u32; 3]) -> [[u32; 2]; 3] {
    [key(t[0], t[1]), key(t[1], t[2]), key(t[2], t[0])]
}

impl Mesh {
    pub fn corners(&self, t: [u32; 3]) -> [DVec3; 3] {
        t.map(|i| self.x[i as usize])
    }
    /// Its normal, as long as twice its area.
    pub fn normal(&self, t: [u32; 3]) -> DVec3 {
        let [a, b, c] = self.corners(t);
        (b - a).cross(c - a)
    }
    pub fn area(&self) -> f64 {
        self.t.iter().map(|&t| 0.5 * self.normal(t).length()).sum()
    }
    pub fn bounds(&self) -> (DVec3, DVec3) {
        let all = self.x.iter();
        all.fold((DVec3::MAX, DVec3::MIN), |(l, h), &p| (l.min(p), h.max(p)))
    }
    /// The triangles on each side.
    pub fn on(&self) -> BTreeMap<[u32; 2], Vec<usize>> {
        let mut on: BTreeMap<_, Vec<usize>> = BTreeMap::new();
        for (k, &t) in self.t.iter().enumerate() {
            sides(t)
                .iter()
                .for_each(|&e| on.entry(e).or_default().push(k));
        }
        on
    }
    /// Only the points its triangles use; where each old point went.
    pub fn pack(&mut self) -> Vec<Option<u32>> {
        let mut to = vec![None; self.x.len()];
        let mut x = Vec::new();
        for t in &mut self.t {
            for i in t {
                *i = *to[*i as usize].get_or_insert_with(|| {
                    x.push(self.x[*i as usize]);
                    x.len() as u32 - 1
                });
            }
        }
        self.x = x;
        to
    }
}

/// Finds the place on a mesh nearest a point.
pub struct Seek<'a> {
    pub of: &'a Mesh,
    cell: f64,
    map: BTreeMap<[i64; 3], Vec<u32>>,
}

impl<'a> Seek<'a> {
    pub fn new(of: &'a Mesh) -> Self {
        let mut map: BTreeMap<_, Vec<u32>> = BTreeMap::new();
        // Boxes about as large as a triangle.
        let cell = 1.5 * (of.area() / of.t.len().max(1) as f64).sqrt().max(1e-3);
        for (k, &t) in of.t.iter().enumerate() {
            let p = of.corners(t);
            let lo = (p[0].min(p[1]).min(p[2]) / cell).floor().as_i64vec3();
            let hi = (p[0].max(p[1]).max(p[2]) / cell).floor().as_i64vec3();
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        map.entry([x, y, z]).or_default().push(k as u32);
                    }
                }
            }
        }
        Seek { of, cell, map }
    }
    /// The nearest place, how far it is and which triangle it is on.
    pub fn near(&self, p: DVec3) -> (DVec3, f64, usize) {
        let c = (p / self.cell).floor().as_i64vec3();
        let mut best = (p, f64::MAX, 0);
        for far in 0i64..=8 {
            for x in c.x - far..=c.x + far {
                for y in c.y - far..=c.y + far {
                    for z in c.z - far..=c.z + far {
                        // Only the shell not yet looked at.
                        let ring = [x - c.x, y - c.y, z - c.z].map(i64::abs);
                        if ring.into_iter().max() < Some(far) {
                            continue;
                        }
                        for &k in self.map.get(&[x, y, z]).into_iter().flatten() {
                            best = self.closer(p, k as usize, best);
                        }
                    }
                }
            }
            if best.1 <= far as f64 * self.cell {
                return best;
            }
        }
        (0..self.of.t.len()).fold((p, f64::MAX, 0), |b, k| self.closer(p, k, b))
    }
    fn closer(&self, p: DVec3, k: usize, best: (DVec3, f64, usize)) -> (DVec3, f64, usize) {
        let [a, b, c] = self.of.corners(self.of.t[k]);
        let q = nearest_on_triangle(p, a, b, c);
        let d = q.distance(p);
        if d < best.1 {
            (q, d, k)
        } else {
            best
        }
    }
}

/// A mesh being worked on. It remembers places of the true surface and outline, each with the
/// triangle or side nearest it, so that it can tell how far off it has come. Removed triangles
/// are left empty until [`Net::done`].
pub struct Net {
    pub x: Vec<DVec3>,
    pub t: Vec<Option<[u32; 3]>>,
    /// The triangles at each point.
    pub at: Vec<Vec<u32>>,
    /// Points that stay where they are.
    pub held: Vec<bool>,
    /// The true surface's places, by triangle.
    face: Vec<Vec<DVec3>>,
    /// Sides on the outline, and its places.
    pub rim: BTreeMap<[u32; 2], Vec<DVec3>>,
}

/// How far the furthest of `places` is from the nearest of some triangles, and which each is
/// nearest to; none if one is past `most`.
fn deal(places: &[DVec3], on: &[[DVec3; 3]], most: f64) -> Option<(f64, Vec<usize>)> {
    let (mut worst, mut who) = (0.0f64, Vec::with_capacity(places.len()));
    for &p in places {
        let mut best = (f64::MAX, 0);
        for (k, &[a, b, c]) in on.iter().enumerate() {
            let d = nearest_on_triangle(p, a, b, c).distance_squared(p);
            if d < best.0 {
                best = (d, k);
            }
        }
        worst = worst.max(best.0.sqrt());
        if worst > most {
            return None;
        }
        who.push(best.1);
    }
    Some((worst, who))
}

impl Net {
    /// With places of the true surface no more than `apart` from each other.
    pub fn new(m: &Mesh, apart: f64) -> Self {
        let mut at = vec![Vec::new(); m.x.len()];
        for (k, t) in m.t.iter().enumerate() {
            t.iter().for_each(|&i| at[i as usize].push(k as u32));
        }
        // One place in each little box, more would only slow it down; but every corner of a bend,
        // or it would be cut short.
        let way = |&k: &u32| m.normal(m.t[k as usize]).normalize_or_zero();
        let bent = |on: &Vec<u32>| on.iter().any(|k| way(k).dot(way(&on[0])) < 0.9);
        let mut bent: Vec<bool> = at.iter().map(bent).collect();
        let box_of = |p: &DVec3| (*p / (0.3 * apart)).floor().as_i64vec3().to_array();
        let mut taken = BTreeSet::new();
        let mut first = move |p: &DVec3| taken.insert(box_of(p));
        let face = m.t.iter().map(|&t| {
            let [a, b, c] = m.corners(t);
            let long = a.distance(b).max(b.distance(c)).max(c.distance(a));
            let k = (long / apart).ceil().max(1.0) as usize;
            let mut all = vec![a, b, c];
            let mut keep = t.map(|i| std::mem::take(&mut bent[i as usize])).to_vec();
            for i in 0..k {
                for j in 0..k - i {
                    let (u, v) = (
                        (i as f64 + 1.0 / 3.0) / k as f64,
                        (j as f64 + 1.0 / 3.0) / k as f64,
                    );
                    all.push(a + (b - a) * u + (c - a) * v);
                }
            }
            keep.resize(all.len(), false);
            let mut keep = keep.into_iter();
            all.retain(|p| first(p) | keep.next().unwrap());
            all
        });
        let on = m.on();
        let rim = on.iter().filter(|e| e.1.len() != 2).map(|(&e, _)| {
            let [a, b] = e.map(|i| m.x[i as usize]);
            let k = (a.distance(b) / apart).ceil().max(1.0) as usize;
            (e, (0..=k).map(|i| a.lerp(b, i as f64 / k as f64)).collect())
        });
        Net {
            x: m.x.clone(),
            t: m.t.iter().map(|&t| Some(t)).collect(),
            at,
            held: vec![false; m.x.len()],
            face: face.collect(),
            rim: rim.collect(),
        }
    }
    /// The mesh as it is, and where each point went.
    pub fn done(&self) -> (Mesh, Vec<Option<u32>>) {
        let t = self.t.iter().copied().flatten().collect();
        let mut m = Mesh {
            x: self.x.clone(),
            t,
        };
        let to = m.pack();
        (m, to)
    }
    pub fn tri(&self, k: u32) -> [u32; 3] {
        self.t[k as usize].expect("a triangle at a point")
    }
    pub fn corners(&self, t: [u32; 3]) -> [DVec3; 3] {
        t.map(|i| self.x[i as usize])
    }
    pub fn normal(&self, t: [u32; 3]) -> DVec3 {
        let [a, b, c] = self.corners(t);
        (b - a).cross(c - a)
    }
    pub fn length(&self, e: [u32; 2]) -> f64 {
        self.x[e[0] as usize].distance(self.x[e[1] as usize])
    }
    pub fn edges(&self) -> BTreeSet<[u32; 2]> {
        self.t.iter().flatten().flat_map(|&t| sides(t)).collect()
    }
    /// The triangles with both points.
    pub fn both(&self, [a, b]: [u32; 2]) -> Vec<u32> {
        let has = |k: &u32| self.tri(*k).contains(&b);
        self.at[a as usize].iter().copied().filter(has).collect()
    }
    pub fn around(&self, a: u32) -> BTreeSet<u32> {
        let near = self.at[a as usize].iter().flat_map(|&k| self.tri(k));
        near.filter(|&i| i != a).collect()
    }
    /// The outline's sides at a point.
    pub fn rim_at(&self, a: u32) -> Vec<[u32; 2]> {
        let near = self.around(a).into_iter().map(|b| key(a, b));
        near.filter(|e| self.rim.contains_key(e)).collect()
    }
    /// The sides at a point between triangles that lean more than `turn` (its cosine).
    pub fn bends_at(&self, a: u32, turn: f64) -> Vec<[u32; 2]> {
        let near = self.around(a).into_iter().map(|b| key(a, b));
        near.filter(|&e| {
            let who = self.both(e);
            who.len() == 2 && {
                let [m, n] = [who[0], who[1]].map(|k| self.normal(self.tri(k)).normalize_or_zero());
                m.dot(n) < turn
            }
        })
        .collect()
    }

    fn set(&mut self, k: u32, t: Option<[u32; 3]>) {
        if let Some(old) = self.t[k as usize] {
            for i in old {
                self.at[i as usize].retain(|&j| j != k);
            }
        }
        self.t[k as usize] = t;
        for i in t.into_iter().flatten() {
            self.at[i as usize].push(k);
        }
    }
    fn add(&mut self, t: [u32; 3]) -> u32 {
        self.t.push(None);
        self.face.push(Vec::new());
        let k = self.t.len() as u32 - 1;
        self.set(k, Some(t));
        k
    }
    fn point(&mut self, p: DVec3) -> u32 {
        self.x.push(p);
        self.at.push(Vec::new());
        self.held.push(false);
        self.x.len() as u32 - 1
    }
    /// Gives the surface's places among some triangles each to its nearest.
    fn share(&mut self, who: &[u32]) {
        let all: Vec<DVec3> = who
            .iter()
            .flat_map(|&k| std::mem::take(&mut self.face[k as usize]))
            .collect();
        self.give(who, all);
    }
    fn give(&mut self, who: &[u32], all: Vec<DVec3>) {
        let on: Vec<_> = who.iter().map(|&k| self.corners(self.tri(k))).collect();
        let (_, to) = deal(&all, &on, f64::MAX).expect("no limit");
        for (p, k) in all.into_iter().zip(to) {
            self.face[who[k] as usize].push(p);
        }
    }

    /// Cuts a side at `p`: the new point.
    pub fn cut(&mut self, e: [u32; 2], p: DVec3) -> u32 {
        let mid = self.point(p);
        for k in self.both(e) {
            let t = self.tri(k);
            let swap = |from: u32| t.map(|i| if i == from { mid } else { i });
            self.set(k, Some(swap(e[0])));
            let new = self.add(swap(e[1]));
            self.share(&[k, new]);
        }
        if let Some(all) = self.rim.remove(&e) {
            let [a, b] = e.map(|i| self.x[i as usize]);
            let (l, r) = all.into_iter().partition(|&q| off(q, a, p) < off(q, p, b));
            self.rim.insert(key(e[0], mid), l);
            self.rim.insert(key(mid, e[1]), r);
        }
        mid
    }
    /// Puts a new point inside a triangle.
    pub fn poke(&mut self, k: u32, p: DVec3) -> u32 {
        let [a, b, c] = self.tri(k);
        let mid = self.point(p);
        self.set(k, Some([a, b, mid]));
        let more = [self.add([b, c, mid]), self.add([c, a, mid])];
        self.share(&[k, more[0], more[1]]);
        mid
    }

    /// How far off the true surface and outline the mesh would be there, were `from` drawn into
    /// `into` at `p`. None if that is more than `most`, folds the sheet over, makes a side
    /// longer than `long` or changes how it hangs together.
    pub fn joined(&self, [from, into]: [u32; 2], p: DVec3, long: f64, most: f64) -> Option<f64> {
        let gone = self.both([from, into]);
        let far: BTreeSet<u32> = gone
            .iter()
            .flat_map(|&k| self.tri(k))
            .filter(|&i| i != from && i != into)
            .collect();
        let (a, b) = (self.around(from), self.around(into));
        // Nor may a corner lose its last triangle; nor one that is held its last two, which lie on each
        // other. Others may go with theirs.
        let last = |&i: &u32| {
            let at = &self.at[i as usize];
            at.len() < 2 || self.held[i as usize] && at.iter().all(|k| gone.contains(k))
        };
        if a.intersection(&b).copied().collect::<BTreeSet<_>>() != far || far.iter().any(last) {
            return None;
        }
        let (mut on, mut places) = (Vec::new(), Vec::new());
        for &k in &gone {
            places.extend(&self.face[k as usize]);
        }
        for who in [from, into] {
            for &k in self.at[who as usize].iter().filter(|k| !gone.contains(k)) {
                let t = self.tri(k);
                let q = t.map(|i| if i == who { p } else { self.x[i as usize] });
                let (was, now) = (self.normal(t), (q[1] - q[0]).cross(q[2] - q[0]));
                let side = (0..3).map(|c| q[c].distance(q[(c + 1) % 3]));
                let side = side.fold(0.0, f64::max);
                // It may lean as the surface under it does, not turn over, nor be a needle
                // unless it was a worse one.
                let thin = now.length() / (side * side);
                let old = self.corners(t);
                let was_long = (0..3).map(|c| old[c].distance(old[(c + 1) % 3]));
                let was_thin = was.length() / was_long.fold(0.0, f64::max).powi(2);
                if side > long
                    || now.dot(was) < 0.3 * now.length() * was.length()
                    || thin < 0.25f64.min(was_thin)
                {
                    return None;
                }
                on.push(q);
                places.extend(&self.face[k as usize]);
            }
        }
        if on.is_empty() {
            return None;
        }
        let (mut worst, _) = deal(&places, &on, most)?;
        // The outline there: its new sides against its true places.
        let ends = [self.rim_at(from), self.rim_at(into)].concat();
        let new: Vec<DVec3> = ends
            .iter()
            .flatten()
            .filter(|&&i| i != from && i != into)
            .map(|&i| self.x[i as usize])
            .collect();
        for q in ends.iter().flat_map(|e| &self.rim[e]) {
            let d = new.iter().map(|&n| off(*q, p, n)).fold(f64::MAX, f64::min);
            worst = worst.max(d);
        }
        (worst <= most).then_some(worst)
    }
    pub fn join(&mut self, [from, into]: [u32; 2], p: DVec3) {
        let mut places = Vec::new();
        for i in [from, into] {
            for &k in &self.at[i as usize] {
                places.append(&mut self.face[k as usize]);
            }
        }
        let ends: BTreeSet<_> = [self.rim_at(from), self.rim_at(into)]
            .concat()
            .into_iter()
            .collect();
        let mut line = Vec::new();
        let mut new = Vec::new();
        for e in ends {
            line.extend(self.rim.remove(&e).unwrap());
            new.extend(e.into_iter().filter(|&i| i != from && i != into));
        }
        for k in self.both([from, into]) {
            self.set(k, None);
        }
        for k in self.at[from as usize].clone() {
            let t = self.tri(k).map(|i| if i == from { into } else { i });
            self.set(k, Some(t));
        }
        self.x[into as usize] = p;
        self.held[into as usize] |= self.held[from as usize];
        let who = self.at[into as usize].clone();
        self.give(&who, places);
        for &i in &new {
            self.rim.insert(key(i, into), Vec::new());
        }
        for q in line {
            let d = |i: &u32| off(q, p, self.x[*i as usize]);
            if let Some(&i) = new.iter().min_by(|a, b| d(a).total_cmp(&d(b))) {
                self.rim.get_mut(&key(i, into)).unwrap().push(q);
            }
        }
    }

    /// The two far corners of a side between two triangles, if it can be laid the other way.
    pub fn other_way(&self, e: [u32; 2]) -> Option<([u32; 2], [u32; 2])> {
        let who = self.both(e);
        if who.len() != 2 {
            return None;
        }
        let far = [who[0], who[1]].map(|k| *self.tri(k).iter().find(|i| !e.contains(i)).unwrap());
        let taken = far[0] == far[1] || !self.both(far).is_empty();
        (!taken).then_some((far, [who[0], who[1]]))
    }
    /// The two triangles it would make, each the same way round as before.
    pub fn turned(&self, far: [u32; 2], who: [u32; 2]) -> [[u32; 3]; 2] {
        let t = self.tri(who[0]);
        let i = t.iter().position(|&i| i == far[0]).unwrap();
        let (a, b) = (t[(i + 1) % 3], t[(i + 2) % 3]);
        [[far[0], a, far[1]], [far[0], far[1], b]]
    }
    /// How far off two triangles in place of `who` would be.
    pub fn off(&self, who: [u32; 2], new: [[u32; 3]; 2]) -> f64 {
        let places = who.map(|k| &self.face[k as usize][..]).concat();
        deal(&places, &new.map(|t| self.corners(t)), f64::MAX).map_or(0.0, |d| d.0)
    }
    pub fn turn(&mut self, who: [u32; 2], new: [[u32; 3]; 2]) {
        (0..2).for_each(|i| self.set(who[i], Some(new[i])));
        self.share(&who);
    }
    /// How far off the mesh would be about a point moved to `p`; none if that turns or flattens
    /// a triangle there.
    pub fn moved(&self, i: u32, p: DVec3) -> Option<f64> {
        let (mut on, mut places) = (Vec::new(), Vec::new());
        for &k in &self.at[i as usize] {
            let t = self.tri(k);
            let q = t.map(|j| if j == i { p } else { self.x[j as usize] });
            let was = self.normal(t);
            if (q[1] - q[0]).cross(q[2] - q[0]).dot(was) < 0.4 * was.length_squared() {
                return None;
            }
            on.push(q);
            places.extend(&self.face[k as usize]);
        }
        deal(&places, &on, f64::MAX).map(|d| d.0)
    }
    pub fn go(&mut self, i: u32, p: DVec3) {
        self.x[i as usize] = p;
        let who = self.at[i as usize].clone();
        self.share(&who);
    }
}

/// How far a place is from the line between two.
pub fn off(p: DVec3, a: DVec3, b: DVec3) -> f64 {
    on_line(p, a, b).distance(p)
}
pub fn on_line(p: DVec3, a: DVec3, b: DVec3) -> DVec3 {
    let u = b - a;
    a + u * ((p - a).dot(u) / u.length_squared().max(1e-18)).clamp(0.0, 1.0)
}
