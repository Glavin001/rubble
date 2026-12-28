//! Puts a car together: stations, held corners, sheets cut to them, and what they carry.

use super::bare::{cover, tidy};
use super::clear::{clear, Cleared};
use super::flaps;
use super::holds::{fastener, Holds};
use super::net::{key, Mesh, Seek};
use super::parts::{material, middle, Join, Part, Parts, Shape};
use super::sheets::sheet;
use super::strut::Seat;
use engine_crash::model::{Body, Member, Section, Tie, Tri, Wall, Web, SKIN};
use engine_crash::{Material, Model};
use engine_vehiclegen::kit::join::JoinKind;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

/// Masses at places, on one body.
#[derive(Clone, Default)]
struct Carried(Vec<(DVec3, f64)>);

pub struct Build<'a> {
    pub of: &'a Parts,
    pub cell: f64,
    pub m: Model,
    /// The first body of each part that has any, and how many bodies parts have in all.
    pub first: Vec<Option<u32>>,
    rigid_bodies: u32,
    pub holds: Holds<'a>,
    carried: Vec<Carried>,
    /// Each sheet's triangles, as a mesh whose points are `points`.
    pub cut: Vec<Option<(Mesh, Vec<u32>)>>,
    /// The model's point for each hold.
    pub held: Vec<u32>,
    /// The middle of what each corner of a member's or a block's skin is round.
    within: BTreeMap<u32, DVec3>,
    /// The corners of each block.
    boxes: Vec<[u32; 8]>,
    /// Bodies welded to each other.
    pub linked: BTreeSet<[u32; 2]>,
    /// The plate at the top of each tower that a strut stands under.
    pub plates: BTreeMap<usize, u32>,
    pub seats: Vec<Seat>,
    /// What each part's hinges and brackets weigh (kg), which is some of what the part does.
    pub leaves: BTreeMap<usize, f64>,
    pub cleared: Cleared,
    /// The furthest a sheet's corner is from the place that was to be held (m).
    pub off: f64,
}

/// A rail's lengths, as a share of the panels' cells. It folds in one or two places, and with
/// two lengths to choose from it kicks up or down by where they happen to end: at 25 cm the whole
/// cabin climbed as the car hit a wall, and on no other mesh.
const RAILS: f64 = 0.72;
/// How deep an engine is that stands across the car, with its manifolds (m): four cylinders of 2 to
/// 2.5 l are 608 to 642 mm. The Kit's box for it is a solid's with as much inertia. What is missing
/// goes behind it, where the exhaust is; the intake ahead is of plastic, and gives.
const ENGINE: f64 = 0.625;
/// How far apart, as a share of a cell, two sheets are held to each other along their seam.
const SEAM: f64 = 0.7;

impl<'a> Build<'a> {
    pub fn new(of: &'a mut Parts, cell: f64) -> Self {
        knots(of, RAILS * cell);
        let of: &'a Parts = of;
        let mut b = Build {
            first: vec![None; of.parts.len()],
            rigid_bodies: 0,
            cut: (0..of.parts.len()).map(|_| None).collect(),
            of,
            cell,
            m: Model::default(),
            holds: Holds::new(&of.parts, cell),
            carried: Vec::new(),
            held: Vec::new(),
            within: BTreeMap::new(),
            boxes: Vec::new(),
            linked: BTreeSet::new(),
            plates: BTreeMap::new(),
            seats: Vec::new(),
            leaves: BTreeMap::new(),
            cleared: Cleared::default(),
            off: 0.0,
        };
        b.m.parts = b.of.parts.iter().map(|p| p.name.clone()).collect();
        b.rigid();
        b.rigid_bodies = b.m.bodies.len() as u32;
        b.join();
        b.sheets();
        b.mounts();
        let still = b.lay();
        b.load();
        b.wheels();
        b.weigh();
        b.cleared = clear(&mut b.m, &b.within, &b.boxes, &still, flaps::cell(b.cell));
        b.cleared.rejoined = b.rejoin();
        tidy(&mut b.m);
        cover(&mut b.m, &mut b.cleared);
        b
    }

    pub fn body(&mut self, at: DVec3) -> u32 {
        self.m.bodies.push(Body {
            at: at.to_array(),
            ..Default::default()
        });
        self.carried.push(Carried::default());
        self.m.bodies.len() as u32 - 1
    }
    /// A material's number, a new one if the model does not have it yet.
    pub fn stuff(&mut self, made: Material) -> u16 {
        let known = self.m.materials.iter().position(|m| m.name == made.name);
        known.map_or_else(|| self.m.material(made), |k| k as u16)
    }
    pub fn carry(&mut self, body: u32, at: DVec3, kg: f64) {
        self.carried[body as usize].0.push((at, kg));
    }

    /// Members and rigid things: their bodies, lengths and skins.
    fn rigid(&mut self) {
        for (i, p) in self.of.parts.iter().enumerate() {
            let part = i as u16;
            let r = match &p.shape {
                Shape::Sheet => continue,
                Shape::Rod(r) => r,
                Shape::Block => {
                    self.first[i] = Some(self.block(p, part));
                    continue;
                }
                Shape::Stub => {
                    let b = self.body(middle(&p.mesh));
                    let area = p.mesh.area();
                    for &t in &p.mesh.t {
                        let kg = p.mass * 0.5 * p.mesh.normal(t).length() / area;
                        // At the middles of its sides: that has a triangle's own inertia.
                        let c = p.mesh.corners(t);
                        (0..3).for_each(|k| self.carry(b, 0.5 * (c[k] + c[(k + 1) % 3]), kg / 3.0));
                    }
                    self.first[i] = Some(b);
                    continue;
                }
            };
            let stuff = self.stuff(material(&p.material));
            let first = self.m.bodies.len() as u32;
            self.first[i] = Some(first);
            let each = r.bodies();
            for k in 0..r.knots.len() {
                (0..each).for_each(|h| {
                    self.body(r.middle(k, h));
                });
            }
            let on = |k: usize, half: usize| first + (each * k + half) as u32;
            let mut left = p.mass;
            let mut rings: Vec<Vec<u32>> = Vec::new();
            for k in 0..r.knots.len() {
                let ring: Vec<u32> = r
                    .ring(k)
                    .iter()
                    .map(|q| self.m.point(q.to_array()))
                    .collect();
                let middle = r.point(r.knots[k]);
                self.within.extend(ring.iter().map(|&q| (q, middle)));
                let ties = ring.iter().enumerate();
                let ties = ties.map(|(c, &q)| Tie::new(q, on(k, r.half_of(c))));
                self.m.ties.extend(ties);
                rings.push(ring);
                self.m.webs.extend(r.between(k).into_iter().map(|w| Web {
                    bodies: [on(k, 0), on(k, 1)],
                    at: w.at.map(|p| p.to_array()),
                    along: w.along.to_array(),
                    length: w.length,
                    thick: w.thick,
                    sheets: w.sheets,
                    material: stuff,
                }));
            }
            for k in 1..r.knots.len() {
                let l = r.length(k - 1);
                let [a, b] = l.ends;
                let thick = l.sections[0].walls[0].thick;
                for (half, section) in l.sections.into_iter().enumerate() {
                    left -= area(&section) * a.distance(b) * p.material.density();
                    let section = self.m.section(section);
                    self.m.members.push(Member {
                        ends: [on(k - 1, half), on(k, half)],
                        at: [a.to_array(), b.to_array()],
                        side: l.side.to_array(),
                        section,
                        material: stuff,
                        part,
                    });
                }
                let n = rings[k].len();
                for w in 0..if r.closed() { n } else { n - 1 } {
                    let (a, b) = (&rings[k - 1], &rings[k]);
                    let v = (w + 1) % n;
                    let two = if k % 2 == 0 {
                        [[a[w], a[v], b[v]], [a[w], b[v], b[w]]]
                    } else {
                        [[a[w], a[v], b[w]], [a[v], b[v], b[w]]]
                    };
                    self.m.tris.extend(two.map(|v| Tri {
                        v,
                        thick,
                        material: SKIN,
                        part,
                    }));
                }
            }
            // What its lengths leave out or have too much of, spread along it.
            for k in 0..r.knots.len() {
                let near = |i: usize| r.knots[i.min(r.knots.len() - 1)];
                let share = 0.5 * (near(k + 1) - near(k.saturating_sub(1))) / r.long();
                for h in 0..each {
                    self.carry(on(k, h), r.middle(k, h), share * left / each as f64);
                }
            }
        }
    }
    fn block(&mut self, p: &Part, part: u16) -> u32 {
        let lo = p.mesh.x.iter().fold(DVec3::MAX, |a, &b| a.min(b));
        let hi = p.mesh.x.iter().fold(DVec3::MIN, |a, &b| a.max(b));
        let (at, size) = (0.5 * (lo + hi), hi - lo);
        let more = match &*p.name {
            "lump_powertrain" => DVec3::Z * (ENGINE - size.z).max(0.0),
            _ => DVec3::ZERO,
        };
        let (b, mid) = (self.body(at), at - 0.5 * more);
        let skin = (size + more).to_array();
        let corners = self.m.boxed(b, mid.to_array(), skin, 1e-3, part);
        self.within.extend(corners.iter().map(|&q| (q, mid)));
        self.boxes
            .push(corners.try_into().expect("a box has eight"));
        // The Kit does not say what its blocks are made of. A blow is far harder than any metal
        // springs back from, so which it is makes no difference.
        self.m.bodies[b as usize].metal = Some(self.stuff(Material::mild()));
        // Eight masses with a solid box's inertia.
        for k in 0..8 {
            let side = DVec3::from([k & 1, k >> 1 & 1, k >> 2].map(|s| s as f64 - 0.5));
            self.carry(b, at + side * size / 3f64.sqrt(), p.mass / 8.0);
        }
        b
    }

    /// The part a body is of.
    pub fn part_of(&self, b: u32) -> Option<usize> {
        let first = |&k: &usize| self.first[k].is_some_and(|f| f <= b);
        let last = (0..self.first.len())
            .filter(first)
            .max_by_key(|&k| self.first[k]);
        last.filter(|_| b < self.rigid_bodies)
    }
    /// Which body of a rigid part is nearest a place.
    pub fn nearest(&self, part: usize, p: DVec3) -> u32 {
        let first = self.first[part].expect("a rigid part has a body");
        match &self.of.parts[part].shape {
            Shape::Rod(r) => {
                let k = r.knot(p);
                first + (r.bodies() * k + r.half(k, p)) as u32
            }
            _ => first,
        }
    }

    /// The first of the bodies that are the station of a rigid part nearest a place.
    pub fn station(&self, part: usize, p: DVec3) -> u32 {
        match &self.of.parts[part].shape {
            Shape::Rod(r) => {
                let first = self.first[part].expect("a rigid part has a body");
                first + (r.bodies() * r.knot(p)) as u32
            }
            _ => self.nearest(part, p),
        }
    }
    /// Which of the bodies at the same station as `b` is nearest a place.
    pub fn half(&self, b: u32, p: DVec3) -> u32 {
        let Some(k) = self.part_of(b) else {
            return b;
        };
        match (&self.of.parts[k].shape, self.first[k]) {
            (Shape::Rod(r), Some(first)) => {
                let k = (b - first) as usize / r.bodies();
                first + (r.bodies() * k + r.half(k, p)) as u32
            }
            _ => b,
        }
    }

    /// Welds, bolts and glue. Hinges, latches and what holds blocks come later.
    fn join(&mut self) {
        let of = self.of;
        let fast = of.joins.iter().filter(|j| !mounted(of, j));
        let fast: Vec<&Join> = fast.collect();
        // The plates that struts are bolted to, then members to each other, then sheets to them.
        self.towers();
        let rigid = |k: usize| of.parts[k].rigid();
        // Two members are welded once all round, in however many rows the Kit lists that.
        let mut pairs: Vec<Join> = Vec::new();
        for j in fast.iter().filter(|j| j.parts.iter().all(|&k| rigid(k))) {
            let same = |o: &&mut Join| {
                o.kind == j.kind && o.parts.contains(&j.parts[0]) && o.parts.contains(&j.parts[1])
            };
            match pairs.iter_mut().find(same) {
                Some(o) => o.points.extend(&j.points),
                None => pairs.push((*j).clone()),
            }
        }
        pairs.iter().for_each(|j| self.weld(j));
        for j in &fast {
            let [a, b] = j.parts;
            match (rigid(a), rigid(b)) {
                (true, false) => self.tie(j, a, b),
                (false, true) => self.tie(j, b, a),
                _ => {}
            }
        }
        (0..of.parts.len()).for_each(|k| self.steady(k, &fast));
        // Sheets to each other last: what a member holds is held there.
        let mut seams: BTreeMap<[usize; 2], (JoinKind, Vec<DVec3>)> = BTreeMap::new();
        for j in fast.iter().filter(|j| !j.parts.iter().any(|&k| rigid(k))) {
            let [a, b] = j.parts;
            let seam = seams.entry([a.min(b), a.max(b)]);
            let seam = seam.or_insert((j.kind, Vec::new()));
            seam.1.extend(&j.points);
        }
        for ([a, b], (kind, points)) in seams {
            for (at, all) in ends_first(&points, SEAM * self.cell) {
                if let Some(bodies) = self.holds.join(a, b, at) {
                    if !self.together(bodies) {
                        let [a, b] = [&of.parts[a], &of.parts[b]];
                        let one = |&p: &DVec3| fastener(kind, p, across(&a.mesh, &b.mesh, p), a, b);
                        let spots = all.iter().map(one).collect();
                        self.fasten(bodies, kind, spots);
                    }
                }
            }
        }
    }
    /// Whether two bodies are of one part, or joined already.
    fn together(&self, [a, b]: [u32; 2]) -> bool {
        let part = self.part_of(a);
        self.linked.contains(&key(a, b)) || part.is_some() && part == self.part_of(b)
    }
    /// A sheet to a rigid part: a corner for each bunch of fasteners at each station.
    fn tie(&mut self, j: &Join, rigid: usize, sheet: usize) {
        let mut by: BTreeMap<u32, Vec<DVec3>> = BTreeMap::new();
        for &p in &j.points {
            by.entry(self.nearest(rigid, p)).or_default().push(p);
        }
        let (r, s) = (&self.of.parts[rigid], &self.of.parts[sheet]);
        let all = 0..self.m.bodies.len() as u32;
        let part: Vec<Option<usize>> = all.map(|b| self.part_of(b)).collect();
        for (body, points) in by {
            for (_, all) in groups(&points, 0.5 * self.cell) {
                let at = all.iter().sum::<DVec3>() / all.len() as f64;
                if j.one {
                    self.holds.fix(sheet, at, body);
                    continue;
                }
                let spots = all.iter().map(|&p| {
                    let normal = across(&s.mesh, &s.mesh, p);
                    fastener(j.kind, p, normal, r, s)
                });
                let known = &self.linked;
                let linked = |a: u32, b: u32| {
                    part[a as usize] == part[b as usize] || known.contains(&key(a, b))
                };
                let direct = self.holds.tie(sheet, at, body, spots.collect(), linked);
                if let Some((other, spots)) = direct {
                    self.fasten([body, other], j.kind, spots);
                }
            }
        }
    }

    /// A rigid part longer than a cell, whose fasteners all came to share a corner near one of its
    /// ends, would swing from that like a flap: a tail lamp did, by 19 cm in a crash at the other
    /// end. It is held at the furthest of them too, until none is far from where it is held.
    fn steady(&mut self, k: usize, fast: &[&Join]) {
        let of = self.of;
        let (Shape::Rod(r), Some(first)) = (&of.parts[k].shape, self.first[k]) else {
            return;
        };
        let bodies = first..first + (r.bodies() * r.knots.len()) as u32;
        let welded = |b: &[u32; 2]| b.iter().any(|b| bodies.contains(b));
        if r.long() < self.cell || self.linked.iter().any(welded) {
            return;
        }
        let mine = fast.iter().filter(|j| j.parts.contains(&k) && !j.one);
        let all = mine.flat_map(|j| j.points.iter().map(move |&p| (*j, p)));
        let all: Vec<(&Join, DVec3)> = all.collect();
        let from = |p: DVec3| all.iter().map(|q| q.1.distance(p)).fold(0.0, f64::max);
        let reach = all.iter().map(|a| from(a.1)).fold(0.0, f64::max);
        // Where there is no room for another corner the next furthest is tried.
        let mut full = BTreeSet::new();
        loop {
            let off = |i: usize| (self.holds.off(all[i].1, &bodies), i);
            let left = (0..all.len()).filter(|i| !full.contains(i)).map(off);
            let Some((far, i)) = left.max_by(|a, b| a.0.total_cmp(&b.0)) else {
                return;
            };
            if far <= 0.5 * reach {
                return;
            }
            full.insert(i);
            let (j, p) = all[i];
            let sheet = j.parts[(j.parts[0] == k) as usize];
            if !of.parts[sheet].rigid() {
                let (rigid, s) = (&of.parts[k], &of.parts[sheet]);
                let spot = fastener(j.kind, p, across(&s.mesh, &s.mesh, p), rigid, s);
                self.holds.spread(sheet, self.nearest(k, p), spot);
            }
        }
    }

    /// Something rigid at a place on a part: a station of it, what holds the sheet there, or a
    /// little bracket of its own on it.
    pub fn grip(&mut self, part: usize, p: DVec3) -> Grip {
        if self.of.parts[part].rigid() {
            return Grip::Body(self.nearest(part, p));
        }
        let h = self.holds.any(part, p);
        Grip::Hold(h)
    }

    /// Cuts the sheets to their holds and puts them in.
    fn sheets(&mut self) {
        // The places for hinges, latches and mounts must be corners too.
        for j in self.of.joins.iter().filter(|j| mounted(self.of, j)) {
            for &p in &j.points {
                for k in j.parts {
                    self.grip(k, p);
                }
            }
        }
        let of = self.of;
        let who: Vec<usize> = (0..of.parts.len())
            .filter(|&i| !of.parts[i].rigid())
            .collect();
        let jobs: Vec<(usize, Vec<usize>)> = who
            .iter()
            .map(|&i| {
                let mine = (0..self.holds.all.len()).filter(|&h| self.holds.all[h].part == i);
                (i, mine.collect())
            })
            .collect();
        let holds = &self.holds;
        let cell = self.cell;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let done = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|s| {
            for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()) {
                s.spawn(|| loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((i, mine)) = jobs.get(k) else {
                        break;
                    };
                    let at: Vec<DVec3> = mine.iter().map(|&h| holds.all[h].at).collect();
                    let cut = sheet(&of.parts[*i].mesh, &at, cell);
                    done.lock().unwrap().push((k, cut));
                });
            }
        });
        let mut done = done.into_inner().unwrap();
        done.sort_by_key(|d| d.0);
        for (k, (_, ids)) in &done {
            for (n, &i) in ids.iter().enumerate() {
                if let Some(first) = ids[..n].iter().position(|&j| j == i) {
                    let direct = self.holds.same(jobs[*k].1[first], jobs[*k].1[n]);
                    if let Some((bodies, spots)) = direct.filter(|d| !self.together(d.0)) {
                        self.fasten(bodies, JoinKind::Weld, spots);
                    }
                }
            }
        }
        // A place shared by sheets is one point, in the middle of theirs.
        let mut place: BTreeMap<usize, (DVec3, f64, u32)> = BTreeMap::new();
        for (k, (cut, ids)) in &done {
            for (&h, &i) in jobs[*k].1.iter().zip(ids) {
                let p = place.entry(self.holds.top(h)).or_default();
                (p.0, p.1) = (p.0 + cut.x[i as usize], p.1 + 1.0);
            }
        }
        for p in place.values_mut() {
            p.2 = self.m.point((p.0 / p.1).to_array());
        }
        let far = |h: usize| {
            let x = DVec3::from(self.m.points[place[&self.holds.top(h)].2 as usize]);
            x.distance(self.holds.all[h].at)
        };
        self.off = (0..self.holds.all.len()).map(far).fold(0.0, f64::max);
        self.held = (0..self.holds.all.len())
            .map(|h| place[&self.holds.top(h)].2)
            .collect();
        for (k, (mut cut, ids)) in done {
            let i = jobs[k].0;
            let p = &of.parts[i];
            let mut to = vec![None; cut.x.len()];
            for (&h, &c) in jobs[k].1.iter().zip(&ids) {
                to[c as usize] = Some(self.held[h]);
            }
            let to: Vec<u32> = to
                .into_iter()
                .zip(&cut.x)
                .map(|(t, x)| t.unwrap_or_else(|| self.m.point(x.to_array())))
                .collect();
            for (x, &t) in cut.x.iter_mut().zip(&to) {
                *x = self.m.points[t as usize].into();
            }
            let made = p.stuff();
            let stuff = self.stuff(made);
            // Corners that two places became one of leave triangles without area.
            cut.t.retain(|t| {
                let [a, b, c] = t.map(|c| to[c as usize]);
                a != b && b != c && c != a
            });
            self.m.tris.extend(cut.t.iter().map(|t| Tri {
                v: t.map(|c| to[c as usize]),
                thick: p.gauge,
                material: stuff,
                part: i as u16,
            }));
            self.cut[i] = Some((cut, to));
        }
        for h in (0..self.holds.all.len()).filter(|&h| self.holds.top(h) == h) {
            let Some(body) = self.holds.body(h) else {
                continue;
            };
            self.m.ties.push(Tie {
                hold: together(&self.holds.spots(h)),
                ..Tie::new(self.held[h], body)
            });
        }
    }

    /// Mass at a place of a part.
    fn put(&mut self, part: usize, p: DVec3, at: DVec3, kg: f64) {
        if self.of.parts[part].rigid() {
            let b = self.nearest(part, p);
            return self.carry(b, at, kg);
        }
        let (cut, to) = self.cut[part].as_ref().expect("a sheet is cut");
        let (q, _, k) = Seek::new(cut).near(p);
        let [a, b, c] = cut.corners(cut.t[k]);
        let n = (b - a).cross(c - a);
        let share = |u: DVec3, v: DVec3| (v - u).cross(q - u).dot(n) / n.length_squared();
        let w = [share(b, c), share(c, a), share(a, b)];
        for (i, w) in cut.t[k].into_iter().zip(w) {
            self.m.lumps.push((to[i as usize], w * kg));
        }
    }
    fn load(&mut self) {
        let of = self.of;
        for (i, p) in of.parts.iter().enumerate() {
            for &(at, kg) in &p.at {
                self.put(i, at, at, kg);
            }
            // Spread evenly: what is said to ride so, and for a sheet what its triangles have
            // too little of.
            if let Shape::Sheet = p.shape {
                let (cut, to) = self.cut[i].as_ref().expect("a sheet is cut");
                let area = cut.area();
                let leaves = self.leaves.get(&i).copied().unwrap_or(0.0);
                let more = p.even + p.mass - leaves - area * p.gauge * p.material.density();
                for &t in &cut.t {
                    let kg = more * 0.5 * cut.normal(t).length() / area / 3.0;
                    let on = t.map(|c| (to[c as usize], kg));
                    self.m.lumps.extend(on);
                }
            } else {
                let first = self.first[i].expect("a rigid part has a body");
                let n = match &p.shape {
                    Shape::Rod(r) => (r.bodies() * r.knots.len()) as u32,
                    _ => 1,
                };
                for b in first..first + n {
                    let at = self.m.bodies[b as usize].at.into();
                    self.carry(b, at, p.even / n as f64);
                }
            }
        }
        for l in &of.loads {
            for &(part, p) in &l.on {
                self.put(part, p, l.at, l.mass / l.on.len() as f64);
            }
        }
    }
    /// Everything that has mass: sheets, lumps, bodies and members.
    pub fn masses(&self) -> Vec<(DVec3, f64)> {
        let m = &self.m;
        let at = |i: u32| DVec3::from(m.points[i as usize]);
        let mut all: Vec<(DVec3, f64)> = m.lumps.iter().map(|&(i, kg)| (at(i), kg)).collect();
        for t in m.tris.iter().filter(|t| t.material != SKIN) {
            let [a, b, c] = t.v.map(at);
            let area = 0.5 * (b - a).cross(c - a).length();
            let kg = area * t.thick * m.materials[t.material as usize].density;
            all.push(((a + b + c) / 3.0, kg));
        }
        all.extend(self.carried.iter().flat_map(|c| &c.0));
        for l in &m.members {
            let [a, b] = l.at.map(DVec3::from);
            let area = area(&m.sections[l.section as usize]);
            let kg = area * a.distance(b) * m.materials[l.material as usize].density;
            all.push((0.5 * (a + b), kg));
        }
        all
    }
    /// Gives each body the mass and inertia of what it carries.
    pub fn weigh(&mut self) {
        for (b, c) in self.m.bodies.iter_mut().zip(&self.carried) {
            let kg: f64 = c.0.iter().map(|c| c.1).sum();
            if kg <= 0.0 {
                b.mass = kg.max(0.0);
                continue;
            }
            let at = c.0.iter().map(|c| c.0 * c.1).sum::<DVec3>() / kg;
            let mut i = [0.0; 6];
            for &(p, m) in &c.0 {
                let d = p - at;
                let s = d.length_squared();
                let one = [
                    s - d.x * d.x,
                    s - d.y * d.y,
                    s - d.z * d.z,
                    -d.x * d.y,
                    -d.y * d.z,
                    -d.z * d.x,
                ];
                (0..6).for_each(|k| i[k] += m * one[k]);
            }
            (b.at, b.mass, b.inertia) = (at.to_array(), kg, i);
        }
    }
}

fn area(s: &Section) -> f64 {
    let wall = |w: &Wall| (w.from[0] - w.to[0]).hypot(w.from[1] - w.to[1]) * w.thick;
    s.walls.iter().map(wall).sum()
}

/// What a joint takes hold of.
#[derive(Clone, Copy, Debug)]
pub enum Grip {
    Body(u32),
    Hold(usize),
}

/// Whether it gives, and so is a mount: a hinge, a latch, or whatever holds a block or subframe.
pub fn mounted(of: &Parts, j: &Join) -> bool {
    let block = |k: usize| of.parts[k].name.starts_with("lump_");
    matches!(j.kind, JoinKind::Hinge | JoinKind::Latch)
        || (j.kind == JoinKind::Bolt && j.parts.iter().any(|&k| block(k)))
}

/// Asks each member for stations where others join it, and for its halves.
fn knots(of: &mut Parts, cell: f64) {
    let all = || of.parts.iter().flat_map(|p| &p.mesh.x);
    let lo = all().fold(DVec3::MAX, |a, &b| a.min(b));
    let hi = all().fold(DVec3::MIN, |a, &b| a.max(b));
    for j in of.joins.iter().filter(|j| !j.gives()) {
        let Ok([a, b]) = of.parts.get_disjoint_mut(j.parts) else {
            continue;
        };
        if let (Shape::Rod(a), Shape::Rod(b)) = (&mut a.shape, &mut b.shape) {
            a.end_at(b);
            b.end_at(a);
        }
    }
    let mut asked: Vec<Vec<(f64, f64)>> = vec![Vec::new(); of.parts.len()];
    for j in &of.joins {
        if !j.parts.iter().all(|&k| of.parts[k].rigid()) {
            continue;
        }
        for (_, all) in groups(&j.points, 0.5 * cell) {
            let at = all.iter().sum::<DVec3>() / all.len() as f64;
            for k in j.parts {
                if let Shape::Rod(r) = &of.parts[k].shape {
                    asked[k].push((r.nearest(at), all.len() as f64));
                }
            }
        }
    }
    for (p, asked) in of.parts.iter_mut().zip(asked) {
        if let Shape::Rod(r) = &mut p.shape {
            r.tie_knots(asked, cell);
            r.halve([lo, hi]);
        }
    }
}

/// Points in bunches no wider than `reach` about their first.
fn groups(points: &[DVec3], reach: f64) -> Vec<(DVec3, Vec<DVec3>)> {
    let mut out: Vec<(DVec3, Vec<DVec3>)> = Vec::new();
    for &p in points {
        match out.iter_mut().find(|g| g.0.distance(p) < reach) {
            Some(g) => g.1.push(p),
            None => out.push((p, vec![p])),
        }
    }
    out
}

/// Which fasteners of a seam to hold it by, each with those nearest to it: the outermost first,
/// then whichever is furthest from all so far, until none is `reach` away. A seam held short of
/// its ends gapes there: the rear bumper's cover hung open at one wheel.
fn ends_first(points: &[DVec3], reach: f64) -> Vec<(DVec3, Vec<DVec3>)> {
    let middle = points.iter().sum::<DVec3>() / points.len() as f64;
    let mut off: Vec<f64> = points.iter().map(|p| p.distance(middle)).collect();
    let mut out: Vec<(DVec3, Vec<DVec3>)> = Vec::new();
    loop {
        let far = (0..off.len()).max_by(|&i, &j| off[i].total_cmp(&off[j]).then(j.cmp(&i)));
        let Some(k) = far.filter(|&k| out.is_empty() || off[k] > reach) else {
            break;
        };
        let all = off.iter_mut().zip(points);
        all.for_each(|(o, p)| {
            let own = p.distance(points[k]);
            *o = if out.is_empty() { own } else { o.min(own) };
        });
        out.push((points[k], Vec::new()));
    }
    for &p in points {
        let near = out.iter_mut();
        let near = near.min_by(|a, b| a.0.distance(p).total_cmp(&b.0.distance(p)));
        near.expect("there is one for the first").1.push(p);
    }
    out
}

/// The way across a joint at `p`: the first sheet's normal there, away from it if the second is
/// off to a side.
pub fn across(a: &Mesh, b: &Mesh, p: DVec3) -> DVec3 {
    let (sa, sb) = (Seek::new(a), Seek::new(b));
    let (q, _, k) = sa.near(p);
    let n = a.normal(a.t[k]).normalize_or(DVec3::Y);
    if (sb.near(p).0 - q).dot(n) < 0.0 {
        -n
    } else {
        n
    }
}

/// Fasteners at one corner act as one.
pub fn together(spots: &[engine_crash::model::Spot]) -> Option<engine_crash::model::Spot> {
    let first = *spots.first()?;
    let n = spots.len() as f64;
    let at = spots.iter().map(|s| DVec3::from(s.at)).sum::<DVec3>() / n;
    let normal = spots.iter().map(|s| DVec3::from(s.normal));
    let normal = normal.fold(DVec3::ZERO, |a, b| {
        a + b * b.dot(first.normal.into()).signum()
    });
    Some(engine_crash::model::Spot {
        at: at.to_array(),
        normal: normal.normalize_or(DVec3::Y).to_array(),
        pull: spots.iter().map(|s| s.pull).sum(),
        shear: spots.iter().map(|s| s.shear).sum(),
        open: [0, 1].map(|c| spots.iter().map(|s| s.open[c]).sum::<f64>() / n),
        rate: spots.iter().map(|s| s.rate).sum::<f64>() / n,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A seam a little over two cells long is held at both ends and between, whatever order its
    /// fasteners come in.
    #[test]
    fn a_seam_is_held_at_its_ends() {
        let row = |k: usize| DVec3::new(0.0, 0.0, 0.05 * (k * 7 % 11) as f64);
        let points: Vec<DVec3> = (0..11).map(row).collect();
        let mut held = ends_first(&points, 0.175);
        held.sort_by(|a, b| a.0.z.total_cmp(&b.0.z));
        let at: Vec<f64> = held.iter().map(|h| h.0.z).collect();
        assert!(at.len() == 3 && at[0] == 0.0 && at[2] == 0.5, "{at:?}");
        assert_eq!(held.iter().map(|h| h.1.len()).sum::<usize>(), 11);
        assert_eq!(ends_first(&points[..1], 0.175).len(), 1);
    }
}
