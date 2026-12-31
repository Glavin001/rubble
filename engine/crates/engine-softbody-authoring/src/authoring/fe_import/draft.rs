//! The coarse car while the reduction builds it: groups (coarse parts), nodes, beams,
//! triangles and wheels by index, written out as a [`CoarseCar`] at the end.

use super::classify::Kind;
use super::coarse::*;
use engine_vehiclegen::crash::Zone;
use glam::DVec3;
use std::collections::{HashMap, HashSet};

/// No beam shorter than this (m): the solver's least rest length is 0.1 m, hardware 0.12 m.
pub const MIN_BEAM: f64 = 0.12;

pub struct DGroup {
    pub name: String,
    pub kind: Kind,
    pub zone: Zone,
    /// The group whose nodes this one's mirror (x -> -x) exactly.
    pub mirror: Option<usize>,
    /// Name prefix of its nodes.
    pub prefix: String,
}

pub struct DNode {
    pub name: String,
    pub group: usize,
    pub pos: DVec3,
    pub mass: f64,
    pub contact: bool,
    pub zone: Option<Zone>,
}

#[derive(Clone)]
pub struct DBeam {
    pub a: usize,
    pub b: usize,
    pub group: usize,
    pub kind: BeamKind,
    pub role: BeamRole,
    pub yield_n: Option<f64>,
    pub break_n: Option<f64>,
    pub k: Option<f64>,
    pub break_group: Option<String>,
}

pub struct DTri {
    /// An inward-facing housing wall still collides but carries no exterior air load.
    pub inner: bool,
    pub n: [usize; 3],
    pub group: usize,
    pub break_group: Option<String>,
}

#[derive(Default)]
pub struct Draft {
    /// The finished lens has three protected samples on its collision hull.
    pub lens_span: bool,
    pub groups: Vec<DGroup>,
    pub nodes: Vec<DNode>,
    pub beams: Vec<DBeam>,
    pub tris: Vec<DTri>,
    pub wheels: Vec<CoarseWheel>,
    /// Internal braces, separate from exterior skin nodes. Virtual braces
    /// are non-contact. The optional rear web uses real contact points.
    pub rigid: HashSet<usize>,
    /// Per beam index: JBeam `beamPrecompression` (a gapped stop's 1 - gap / L).
    pub precomp: HashMap<usize, f64>,
    pairs: HashSet<(usize, usize)>,
    at: HashMap<[i64; 3], usize>,
}

/// A position on the 0.1 mm grid the coarse car is written on.
pub fn round(p: DVec3) -> DVec3 {
    (p * 1e4).round() / 1e4
}

fn key(p: DVec3) -> [i64; 3] {
    let q = (p * 1e4).round();
    [q.x as i64, q.y as i64, q.z as i64]
}

impl Draft {
    pub fn node(&mut self, group: usize, name: String, pos: DVec3, contact: bool) -> usize {
        let i = self.nodes.len();
        let pos = round(pos);
        self.at.entry(key(pos)).or_insert(i);
        self.nodes.push(DNode { name, group, pos, mass: 0.0, contact, zone: None });
        i
    }
    /// Move node `i` to `pos` (on the 0.1 mm grid; the position index follows it).
    pub fn move_node(&mut self, i: usize, pos: DVec3) {
        let old = key(self.nodes[i].pos);
        if self.at.get(&old) == Some(&i) {
            self.at.remove(&old);
        }
        let pos = round(pos);
        self.at.entry(key(pos)).or_insert(i);
        self.nodes[i].pos = pos;
    }
    pub fn of(&self, g: usize) -> Vec<usize> {
        (0..self.nodes.len()).filter(|&i| self.nodes[i].group == g).collect()
    }
    pub fn p(&self, i: usize) -> DVec3 {
        self.nodes[i].pos
    }
    pub fn len(&self, a: usize, b: usize) -> f64 {
        self.nodes[a].pos.distance(self.nodes[b].pos)
    }
    pub fn has(&self, a: usize, b: usize) -> bool {
        self.pairs.contains(&(a.min(b), a.max(b)))
    }
    /// The node at the mirror image of node i (x -> -x), if any.
    pub fn mirror(&self, i: usize) -> Option<usize> {
        let p = self.nodes[i].pos;
        self.at.get(&key(DVec3::new(-p.x, p.y, p.z))).copied()
    }
    /// Add a beam; false (and nothing added) when the pair has one or it is under
    /// [`MIN_BEAM`].
    pub fn beam(&mut self, b: DBeam) -> bool {
        if b.a == b.b || self.has(b.a, b.b) || self.len(b.a, b.b) < MIN_BEAM {
            return false;
        }
        self.pairs.insert((b.a.min(b.b), b.a.max(b.b)));
        self.beams.push(b);
        true
    }
    /// A plain beam of a group.
    pub fn plain(&mut self, a: usize, b: usize, group: usize, role: BeamRole, yield_n: Option<f64>) -> bool {
        self.beam(DBeam { a, b, group, kind: BeamKind::Normal, role, yield_n, break_n: None, k: None, break_group: None })
    }
    /// Every beam's mirror image added where both mirrored nodes exist (a symmetric car's
    /// beams by construction). Returns the beams added.
    pub fn mirror_beams(&mut self, from: usize) -> usize {
        let mut add = Vec::new();
        for b in &self.beams[from..] {
            if let (Some(ma), Some(mb)) = (self.mirror(b.a), self.mirror(b.b)) {
                if !self.has(ma, mb) {
                    let mut m = b.clone();
                    m.a = ma;
                    m.b = mb;
                    m.group = if b.group == self.nodes[b.a].group {
                        self.nodes[ma].group
                    } else if b.group == self.nodes[b.b].group {
                        self.nodes[mb].group
                    } else {
                        b.group
                    };
                    if let Some(g) = &b.break_group {
                        m.break_group = Some(mirror_name(g));
                    }
                    add.push(m);
                }
            }
        }
        let n = add.len();
        for b in add {
            self.beam(b);
        }
        n
    }

    /// Remove the beams at the indices in `drop` (the others keep their order; `precomp`
    /// follows its beams).
    pub fn remove_beams(&mut self, drop: &HashSet<usize>) {
        let old = std::mem::take(&mut self.beams);
        let mut remap: HashMap<usize, usize> = HashMap::new();
        for (k, b) in old.into_iter().enumerate() {
            if drop.contains(&k) {
                self.pairs.remove(&(b.a.min(b.b), b.a.max(b.b)));
            } else {
                remap.insert(k, self.beams.len());
                self.beams.push(b);
            }
        }
        self.precomp = std::mem::take(&mut self.precomp).into_iter().filter_map(|(k, v)| remap.get(&k).map(|&j| (j, v))).collect();
    }

    pub fn to_coarse(&self, name: &str, source: &str, refs: Refs, gauges: Vec<CoarseGauge>) -> CoarseCar {
        let nm = |i: usize| self.nodes[i].name.clone();
        let mut car = CoarseCar {
            format: FORMAT,
            name: name.into(),
            source: source.into(),
            parts: self
                .groups
                .iter()
                .map(|g| CoarsePart { name: g.name.clone(), class: part_class(g.kind), zone: g.zone, self_group: None })
                .collect(),
            nodes: self
                .nodes
                .iter()
                .map(|n| CoarseNode { name: n.name.clone(), part: self.groups[n.group].name.clone(), pos: n.pos.to_array(), mass: n.mass, contact: n.contact, zone: n.zone })
                .collect(),
            beams: self
                .beams
                .iter()
                .enumerate()
                .map(|(j, b)| CoarseBeam {
                    a: nm(b.a),
                    b: nm(b.b),
                    part: self.groups[b.group].name.clone(),
                    kind: b.kind.clone(),
                    role: b.role,
                    yield_n: b.yield_n,
                    break_n: b.break_n,
                    k: b.k,
                    deform_limit: None,
                    deform_limit_expansion: None,
                    break_at_expansion: false,
                    tension_yield_n: None,
                    sheet_sites: None,
                    break_group: b.break_group.clone(),
                    deform_group: None,
                    precompression: self.precomp.get(&j).copied(),
                })
                .collect(),
            triangles: self
                .tris
                .iter()
                .map(|t| CoarseTri { nodes: t.n.map(nm), part: self.groups[t.group].name.clone(), inner: t.inner, break_group: t.break_group.clone() })
                .collect(),
            wheels: self.wheels.clone(),
            refs,
            gauges,
            expect: Expect { total_mass: 0.0 },
            tri_aero: None,
            friction: None,
            visual: None,
        };
        car.expect.total_mass = car.total_mass();
        car
    }
}

/// A break group's name on the other side (`_l` and `_r`, `FL` and `FR` swapped).
pub fn mirror_name(g: &str) -> String {
    let mut s: String = g
        .replace("_FL", "_#A")
        .replace("_FR", "_FL")
        .replace("_#A", "_FR")
        .replace("_RL", "_#B")
        .replace("_RR", "_RL")
        .replace("_#B", "_RR")
        .replace("_fl", "_#C")
        .replace("_fr", "_fl")
        .replace("_#C", "_fr")
        .replace("_rl", "_#D")
        .replace("_rr", "_rl")
        .replace("_#D", "_rr");
    if let Some(b) = s.strip_suffix("_l") {
        s = format!("{b}_r");
    } else if let Some(b) = s.strip_suffix("_r") {
        s = format!("{b}_l");
    }
    s
}

fn part_class(k: Kind) -> PartClass {
    match k {
        Kind::Body | Kind::Frame => PartClass::Body,
        Kind::Door | Kind::Hood | Kind::Trunk => PartClass::Closure,
        Kind::Bumper => PartClass::Bumper,
        Kind::Panel => PartClass::Other,
        Kind::Subframe | Kind::Lump => PartClass::Lump,
        Kind::Hub(_) => PartClass::Wheel,
    }
}

/// Eigenvalues of a symmetric 3x3 (rows), ascending, with the eigenvector of the least.
pub fn eig3(m: [[f64; 3]; 3]) -> ([f64; 3], DVec3) {
    let mut a = m;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..40 {
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-30 {
                continue;
            }
            let th = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
            let (c, s) = (th.cos(), th.sin());
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for row in v.iter_mut() {
                let (vp, vq) = (row[p], row[q]);
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
    let e = idx.map(|i| a[i][i]);
    let k = idx[0];
    (e, DVec3::new(v[0][k], v[1][k], v[2][k]))
}

/// Σ u uᵀ of unit directions.
pub fn dir_tensor(dirs: impl Iterator<Item = DVec3>) -> [[f64; 3]; 3] {
    let mut t = [[0.0; 3]; 3];
    for u in dirs {
        let u = u.normalize_or_zero();
        let a = u.to_array();
        for i in 0..3 {
            for j in 0..3 {
                t[i][j] += a[i] * a[j];
            }
        }
    }
    t
}

/// The least eigenvalue of Σ u uᵀ over the trace: 0 for directions in a plane, 1/3 for
/// an even spread.
pub fn spread(t: [[f64; 3]; 3]) -> (f64, DVec3) {
    let (e, v) = eig3(t);
    let tr = e.iter().sum::<f64>();
    (if tr > 0.0 { e[0] / tr } else { 0.0 }, v)
}
