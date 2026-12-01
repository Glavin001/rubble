//! Collision triangles that stand for structure which can come apart
//! (`engine/docs/measurements/ghost-triangles.md`, spec §18.5).
//!
//! A collision triangle is a surface between its three nodes. It stands for the structure
//! that holds them together, so it must stop existing once that structure lets go;
//! otherwise a torn-off part drags an invisible sheet behind it (the generated sedan's
//! triangles 98-122 stretched to 363 m across the mountain's pile,
//! `measurements/mountain20-spikes.md`). JBeam's rule (spec §18: a triangle dies when a
//! beam on one of its sides breaks, or its break group) cannot say this for a triangle
//! whose nodes sit on parts joined by several fastenings (a hood on two hinges and two
//! latches): it dies when the part has separated, that is when *all* of the fastenings
//! have let go.
//!
//! **The structure.** Beams that pull (hold their nodes together in tension: not SUPPORT,
//! which has no force while longer than its rest, not k = 0 records such as JBeam aero
//! triangles' `JbeamAeroTri`, stops, triggers, torsion or pressure elements) and never
//! break join their nodes into **components** (a body shell, a hood, a wheel). Beams that
//! pull and can break are grouped into **units**, what breaks at once: a break group (all
//! of its beams), or one beam with no group. The car's **main** component is the heaviest.
//! A component's distance is the fewest units from it to the main one.
//!
//! **The rule** ([`detach_conditions`]). A triangle dies when a component it touches, other
//! than the main one, has come off the main one. A component X comes off when every unit
//! of a **minimal cut** between it and the main one has broken: the units round a
//! connected set of components holding X but not the main one, whose rest stays connected
//! (a hood: its two hinges and two latches; a wheel: its wheel group, or, with its hub,
//! the hub's four suspension groups). Each cut is one **condition**: an all-of list of
//! units. A condition never holds while X is still joined (no early death); sets up to
//! [`DETACH_SET`] components are followed.
//!
//! [`audit`] checks a loaded vehicle against the structure: per triangle, random sets of
//! broken units, counting the sets that separate its nodes while it lives (a ghost) and
//! those that kill it by a condition while its nodes are still joined (early).

use crate::desc::{SoftBeam, SoftNode, SoftTriangle, SoftVehicleDesc};
use crate::explicit_beams::{ExplicitBeams, ExplicitKind};
use crate::explicit_jbeam_ext::NO_BEAM;
use serde_json::{Map, Value};
use std::collections::{BTreeSet, HashMap, VecDeque};

/// The most components that come off together which [`detach_conditions`] follows: a part
/// with up to two more that it stays joined to (a wheel with its hub and its hub cap).
/// Larger assemblies coming off as one, a part still joined to them (a subframe with its
/// engine, hubs and wheels), are not followed: each more component multiplies the
/// conditions (sizes 3, 4, 5 on the generated sedan: at most 7, 15, 26 on a triangle, and
/// the audit's ghost samples 2,162, 1,273, 577 of 1.7 million; `ghost-triangles.md`).
pub const DETACH_SET: usize = 3;

/// A beam's strength at or above this never breaks (`FLT_MAX` in JBeam).
const UNBREAKABLE: f32 = 1e29;

/// What breaks at once: a break group (its number) or one beam with no group (its index).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Unit {
    Group(u32),
    Beam(u32),
}

/// Beam `j` holds its nodes together in tension.
pub fn holds(s: &ExplicitBeams, j: usize) -> bool {
    let b = &s.beams[j];
    matches!(
        b.kind,
        ExplicitKind::Plain
            | ExplicitKind::LimitedSpring
            | ExplicitKind::Rope
            | ExplicitKind::Shock2
            | ExplicitKind::JbeamPlain
            | ExplicitKind::JbeamBounded
            | ExplicitKind::JbeamCoupler
            | ExplicitKind::JbeamAniso
            | ExplicitKind::JbeamPressured
            | ExplicitKind::JbeamRope
    ) && b.k > 0.0
}

/// Beam `j` can break (its strength is finite, or it is in a break group).
pub fn breakable(s: &ExplicitBeams, j: usize) -> bool {
    let b = &s.beams[j];
    b.strength < UNBREAKABLE || b.group != 0
}

/// Beam `j`'s unit (it holds and can break).
pub fn unit_of(s: &ExplicitBeams, j: usize) -> Unit {
    match s.beams[j].group {
        0 => Unit::Beam(j as u32),
        g => Unit::Group(g.unsigned_abs()),
    }
}

fn find(p: &mut [u32], mut x: u32) -> u32 {
    while p[x as usize] != x {
        p[x as usize] = p[p[x as usize] as usize];
        x = p[x as usize];
    }
    x
}

/// A vehicle's components and units (see the module).
#[derive(Clone, Debug)]
pub struct Structure {
    /// Per node its component (0..count).
    pub comp: Vec<u32>,
    pub count: u32,
    /// The heaviest component.
    pub main: u32,
    /// Per component its distance in units from the main one (u32::MAX: not joined).
    pub dist: Vec<u32>,
    /// The units that join two or more components: the components they join.
    pub units: Vec<(Unit, Vec<u32>)>,
}

impl Structure {
    pub fn of(s: &ExplicitBeams) -> Self {
        let n = s.nodes.len();
        let mut p: Vec<u32> = (0..n as u32).collect();
        for j in 0..s.beams.len() {
            if holds(s, j) && !breakable(s, j) {
                let (a, b) = (s.beams[j].a, s.beams[j].b);
                if (a as usize) < n && (b as usize) < n {
                    let (ra, rb) = (find(&mut p, a), find(&mut p, b));
                    // The lower root wins: numbering independent of the beams' order.
                    let (lo, hi) = (ra.min(rb), ra.max(rb));
                    p[hi as usize] = lo;
                }
            }
        }
        let mut id = vec![u32::MAX; n];
        let mut comp = vec![0u32; n];
        let mut mass: Vec<f32> = Vec::new();
        for i in 0..n {
            let r = find(&mut p, i as u32) as usize;
            if id[r] == u32::MAX {
                id[r] = mass.len() as u32;
                mass.push(0.0);
            }
            comp[i] = id[r];
            mass[id[r] as usize] += s.nodes[i].mass;
        }
        let count = mass.len() as u32;
        let main =
            (0..mass.len()).fold(0usize, |b, k| if mass[k] > mass[b] { k } else { b }) as u32;
        let mut by_unit: HashMap<Unit, BTreeSet<u32>> = HashMap::new();
        for j in 0..s.beams.len() {
            if holds(s, j) && breakable(s, j) {
                let (a, b) = (s.beams[j].a as usize, s.beams[j].b as usize);
                if a < n && b < n {
                    let e = by_unit.entry(unit_of(s, j)).or_default();
                    e.insert(comp[a]);
                    e.insert(comp[b]);
                }
            }
        }
        let mut units: Vec<(Unit, Vec<u32>)> = by_unit
            .into_iter()
            .filter(|(_, c)| c.len() > 1)
            .map(|(u, c)| (u, c.into_iter().collect()))
            .collect();
        units.sort();
        let mut dist = vec![u32::MAX; count as usize];
        dist[main as usize] = 0;
        let mut q = VecDeque::from([main]);
        while let Some(x) = q.pop_front() {
            for (_, cs) in &units {
                if cs.contains(&x) {
                    for &y in cs {
                        if dist[y as usize] == u32::MAX {
                            dist[y as usize] = dist[x as usize] + 1;
                            q.push_back(y);
                        }
                    }
                }
            }
        }
        Self {
            comp,
            count,
            main,
            dist,
            units,
        }
    }

    /// Every way component `x` can come off the main one, as the units that must all break:
    /// the boundaries of the connected sets S of components holding `x`, not the main one,
    /// whose rest is connected too (each boundary is then a minimal cut), S of at most
    /// `size` components. Smallest first.
    pub fn cuts(&self, x: u32, size: usize) -> Vec<(Vec<u32>, Vec<Unit>)> {
        let nc = self.count as usize;
        let mut adj: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); nc];
        for (_, cs) in &self.units {
            for &a in cs {
                for &b in cs {
                    if a != b {
                        adj[a as usize].insert(b);
                    }
                }
            }
        }
        let mut seen: BTreeSet<Vec<u32>> = BTreeSet::new();
        let mut layer: Vec<Vec<u32>> = vec![vec![x]];
        let mut out: Vec<(Vec<u32>, Vec<Unit>)> = Vec::new();
        while !layer.is_empty() {
            let mut next = Vec::new();
            for set in layer {
                if !seen.insert(set.clone()) {
                    continue;
                }
                // The rest connected (from the main one, never entering S)?
                let mut inside = vec![false; nc];
                for &c in &set {
                    inside[c as usize] = true;
                }
                let mut reach = vec![false; nc];
                reach[self.main as usize] = true;
                let mut q = VecDeque::from([self.main]);
                while let Some(c) = q.pop_front() {
                    for &y in &adj[c as usize] {
                        if !inside[y as usize] && !reach[y as usize] {
                            reach[y as usize] = true;
                            q.push_back(y);
                        }
                    }
                }
                if (0..nc).all(|c| inside[c] || reach[c]) {
                    let cut: Vec<Unit> = self
                        .units
                        .iter()
                        .filter(|(_, cs)| {
                            cs.iter().any(|&c| inside[c as usize])
                                && cs.iter().any(|&c| !inside[c as usize])
                        })
                        .map(|(u, _)| *u)
                        .collect();
                    if !cut.is_empty() {
                        out.push((set.clone(), cut));
                    }
                }
                if set.len() < size {
                    for &c in &set {
                        for &y in &adj[c as usize] {
                            if y != self.main && !inside[y as usize] {
                                let mut s2 = set.clone();
                                s2.push(y);
                                s2.sort_unstable();
                                next.push(s2);
                            }
                        }
                    }
                }
            }
            layer = next;
        }
        out.sort_by_key(|c| (c.1.len(), c.1.clone(), c.0.clone()));
        out
    }
}

/// Per collision triangle (in [`ExplicitBeams::triangles`] order) its conditions (see the
/// module): the all-of lists of units whose breaking means a part it stands on has
/// separated. Empty for a triangle on one component. `Err` names a triangle on a
/// component that no unit joins to the main one (nothing could ever kill it).
pub fn detach_conditions(s: &ExplicitBeams) -> Result<Vec<Vec<Vec<Unit>>>, String> {
    let st = Structure::of(s);
    let mut out = Vec::with_capacity(s.triangles.len());
    for (t, tri) in s.triangles.iter().enumerate() {
        let cs: BTreeSet<u32> = tri.nodes.iter().map(|&i| st.comp[i as usize]).collect();
        if cs.len() < 2 || covered_by_list(s, &st, t) {
            out.push(Vec::new());
            continue;
        }
        let mut conds: Vec<Vec<Unit>> = Vec::new();
        for &c in &cs {
            if st.dist[c as usize] == u32::MAX {
                return Err(format!(
                    "collision triangle {t} {:?}: a node on a part that nothing holding joins to the car",
                    tri.nodes
                ));
            }
            if c == st.main {
                continue;
            }
            // A cut whose side S holds every component of the triangle leaves its nodes
            // joined (they came off together): not a condition.
            conds.extend(
                st.cuts(c, DETACH_SET)
                    .into_iter()
                    .filter(|(set, _)| !cs.iter().all(|x| set.contains(x)))
                    .map(|(_, cut)| cut),
            );
        }
        conds.sort();
        conds.dedup();
        out.push(conds);
    }
    Ok(out)
}

/// Whether triangle `t`'s kill list alone (spec §18: its side beams and group) already
/// covers every way its nodes can come apart: they stay joined through beams that never
/// break and beams whose break kills it (a kill beam, or any member of a kill beam's
/// break group, which sets the group off). Such a triangle needs no condition (a cab of
/// breakable beams with no groups, whose every side is a beam).
pub fn covered_by_list(s: &ExplicitBeams, st: &Structure, t: usize) -> bool {
    let kills: Vec<usize> = s
        .tri_breaks
        .get(t)
        .map(|l| {
            l.iter()
                .filter(|&&j| j != crate::explicit_jbeam_ext::NO_BEAM)
                .map(|&j| j as usize)
                .collect()
        })
        .unwrap_or_default();
    if kills.is_empty() {
        return false;
    }
    let groups: BTreeSet<i32> = kills
        .iter()
        .map(|&j| s.beams[j].group.abs())
        .filter(|&g| g != 0)
        .collect();
    let mut p: Vec<u32> = (0..st.count).collect();
    for (j, b) in s.beams.iter().enumerate() {
        let kill = kills.contains(&j) || (b.group != 0 && groups.contains(&b.group.abs()));
        if kill && holds(s, j) && (b.a as usize) < st.comp.len() && (b.b as usize) < st.comp.len() {
            let (ra, rb) = (
                find(&mut p, st.comp[b.a as usize]),
                find(&mut p, st.comp[b.b as usize]),
            );
            p[ra.max(rb) as usize] = ra.min(rb);
        }
    }
    let r: Vec<u32> = s.triangles[t]
        .nodes
        .iter()
        .map(|&i| find(&mut p, st.comp[i as usize]))
        .collect();
    r[0] == r[1] && r[1] == r[2]
}

/// One triangle's audit by [`audit`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TriAudit {
    pub tri: usize,
    /// Of the sampled sets of broken units, those that separate its nodes while it lives,
    /// and those that kill it by a condition while its nodes are still joined.
    pub ghost: u32,
    pub early: u32,
}

/// A tiny deterministic generator (the audit needs no quality, only repeatability).
fn next(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// Every collision triangle checked against the structure over `samples` random sets of
/// broken units (each unit broken with probability 1/4, 1/2 or 3/4 in turn): the
/// triangles with any ghost or early sample. A triangle is killed in a sample when a beam
/// of its kill list ([`ExplicitBeams::tri_breaks`]) that holds is in a broken unit (a
/// SUPPORT kill beam counts as intact: whether it breaks depends on how far it is
/// pulled), or when every unit of one of its conditions ([`ExplicitBeams::tri_detach`],
/// beams, each standing for its unit) is broken.
pub fn audit(s: &ExplicitBeams, samples: u32) -> Vec<TriAudit> {
    let st = Structure::of(s);
    let units: Vec<Unit> = st.units.iter().map(|(u, _)| *u).collect();
    let idx: HashMap<Unit, usize> = units.iter().enumerate().map(|(k, u)| (*u, k)).collect();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut out: Vec<TriAudit> = (0..s.triangles.len())
        .map(|t| TriAudit {
            tri: t,
            ..Default::default()
        })
        .collect();
    // A beam's unit as an index into `units` (None: it never breaks, or breaks alone without
    // joining components: then broken in no sample).
    let beam_unit = |j: u32| -> Option<usize> {
        let j = j as usize;
        (j < s.beams.len() && holds(s, j) && breakable(s, j))
            .then(|| idx.get(&unit_of(s, j)).copied())
            .flatten()
    };
    for k in 0..samples {
        let pr = [1u64, 2, 3][k as usize % 3];
        let broken: Vec<bool> = units.iter().map(|_| next(&mut seed) % 4 < pr).collect();
        let mut p: Vec<u32> = (0..st.count).collect();
        for (u, (_, cs)) in st.units.iter().enumerate() {
            if !broken[u] {
                for w in cs.windows(2) {
                    let (ra, rb) = (find(&mut p, w[0]), find(&mut p, w[1]));
                    p[ra.max(rb) as usize] = ra.min(rb);
                }
            }
        }
        for (t, tri) in s.triangles.iter().enumerate() {
            let r: Vec<u32> = tri
                .nodes
                .iter()
                .map(|&i| find(&mut p, st.comp[i as usize]))
                .collect();
            let apart = r[0] != r[1] || r[1] != r[2];
            // (A condition of one beam is any-of as much as all-of: the loader folds a full
            // kill list's group beam in as one; it counts with the list.)
            let gone = |j: u32| beam_unit(j).is_some_and(|u| broken[u]);
            let by_list = s.tri_breaks.get(t).is_some_and(|l| {
                l.iter()
                    .any(|&j| j != crate::explicit_jbeam_ext::NO_BEAM && gone(j))
            }) || s
                .tri_detach
                .get(t)
                .is_some_and(|cs| cs.iter().any(|c| c.len() == 1 && gone(c[0])));
            let by_cond = s
                .tri_detach
                .get(t)
                .is_some_and(|cs| cs.iter().any(|c| c.len() > 1 && c.iter().all(|&j| gone(j))));
            if apart && !by_list && !by_cond {
                out[t].ghost += 1;
            }
            if !apart && by_cond && !by_list {
                out[t].early += 1;
            }
        }
    }
    out.retain(|a| a.ghost > 0 || a.early > 0);
    out
}

/// Rubble's `rubbleDetach` on a triangle (spec §18.5): a table of tables, each entry a break
/// group's name or a beam with no group as its two node ids (`["a", "b"]`); the triangle
/// also dies once everything of one inner table has broken. As [`SoftTriangle::detach`]
/// (sets shared by equal tables; a beam as [`DETACH_BEAM`] | its desc index); `[]` or
/// absent: none. A name no beam carries, or a node pair with no beam, is an error (the
/// condition could never hold).
pub(crate) fn parse(
    f: &Map<String, Value>,
    groups: &HashMap<String, u32>,
    nodes: &[SoftNode],
    beams: &[SoftBeam],
    sets: &mut Vec<Vec<Vec<u32>>>,
) -> Result<u32, String> {
    let Some(Value::Array(conds)) = f.get("rubbleDetach") else {
        return Ok(0);
    };
    let mut set: Vec<Vec<u32>> = Vec::new();
    for c in conds {
        let Value::Array(names) = c else {
            return Err(format!(
                "rubbleDetach: {c} is not a table of break group names"
            ));
        };
        let mut gs = Vec::new();
        for n in names {
            if let Value::Array(pair) = n {
                let id = |k: usize| {
                    let name = pair
                        .get(k)
                        .and_then(Value::as_str)
                        .ok_or_else(|| format!("rubbleDetach: {n} is not two node ids"))?;
                    nodes
                        .iter()
                        .position(|x| x.name == name)
                        .map(|i| i as u32)
                        .ok_or_else(|| format!("rubbleDetach: no node `{name}`"))
                };
                let (a, b) = (id(0)?, id(1)?);
                let j = beams
                    .iter()
                    .position(|x| (x.a, x.b) == (a, b) || (x.a, x.b) == (b, a))
                    .ok_or_else(|| format!("rubbleDetach: no beam {n}"))?;
                gs.push(DETACH_BEAM | j as u32);
                continue;
            }
            let name = n
                .as_str()
                .ok_or_else(|| format!("rubbleDetach: {n} is not a group name"))?;
            gs.push(
                *groups
                    .get(name)
                    .ok_or_else(|| format!("rubbleDetach: no beam has break group `{name}`"))?,
            );
        }
        if !gs.is_empty() {
            set.push(gs);
        }
    }
    if set.is_empty() {
        return Ok(0);
    }
    if let Some(k) = sets.iter().position(|s| *s == set) {
        return Ok(k as u32 + 1);
    }
    sets.push(set);
    Ok(sets.len() as u32)
}

/// A `rubbleDetach` entry naming a beam (its desc index) rather than a break group.
pub const DETACH_BEAM: u32 = 0x8000_0000;

/// A triangle's detach conditions as the solver's beams (§18.5): each group by its
/// representative `rep` (a list with a group that nothing sets off could never hold:
/// dropped, counted in `no_rep`), a beam entry by its desc index (the solver's in JBeam
/// mode). The GPU keeps the conditions in a slot of the kill list `l`: with all four in
/// use, the group's representative joins the conditions as a list of one. Pushed to
/// `out` (one entry a triangle); true when there are any.
pub(crate) fn conditions_of(
    desc: &SoftVehicleDesc,
    t: &SoftTriangle,
    rep: &HashMap<u32, u32>,
    l: &mut [u32; 4],
    no_rep: &mut usize,
    out: &mut Vec<Vec<Vec<u32>>>,
) -> bool {
    let mut conds: Vec<Vec<u32>> = Vec::new();
    if t.detach != 0 {
        for c in &desc.tri_detach_sets[t.detach as usize - 1] {
            let js: Option<Vec<u32>> = c
                .iter()
                .map(|g| match *g & DETACH_BEAM {
                    0 => rep.get(g).copied(),
                    _ => Some(*g & !DETACH_BEAM),
                })
                .collect();
            match js {
                Some(js) => conds.push(js),
                None => *no_rep += 1,
            }
        }
    }
    if !conds.is_empty() && l.iter().all(|&j| j != NO_BEAM) {
        conds.push(vec![l[3]]);
        l[3] = NO_BEAM;
    }
    let any = !conds.is_empty();
    out.push(conds);
    any
}

/// A watcher beam's extension bit (§18.5): it breaks once **every** break group it watches
/// (up to [`WATCH_GROUPS`], in E1 and E2 as bits, 0 none) has been set off; with
/// [`EXT_WATCH_ANY`] once **any** has. The kernels' `jwatchUpdate`.
pub const EXT_WATCH: u32 = 64;
pub const EXT_WATCH_ANY: u32 = 128;
pub const WATCH_GROUPS: usize = 8;

/// The groups a watcher watches (its E1 and E2, 0 none).
fn watched(x: &crate::explicit_crush::BeamExt) -> [u32; WATCH_GROUPS] {
    let mut g = [0u32; WATCH_GROUPS];
    for k in 0..WATCH_GROUPS {
        g[k] = if k < 4 { x.e1[k] } else { x.e2[k - 4] }.to_bits();
    }
    g
}

impl ExplicitBeams {
    /// Beam `j`'s extension record `ext` (spec §16).
    pub(crate) fn push_ext(&mut self, j: usize, ext: crate::explicit_crush::BeamExt) {
        self.beam_ext.push(ext);
        if self.ext_of.len() <= j {
            self.ext_of.resize(j + 1, 0);
        }
        self.ext_of[j] = self.beam_ext.len() as u32;
    }

    /// Whether collision triangle `t`'s kill list (spec §18; with detach conditions, a
    /// watcher beam in a slot, §18.5) holds with the beams `broken` reports: the one rule
    /// the CPU's pass, the debris labels and the diagnostics apply, as the kernels'
    /// `triangleDead`.
    pub fn tri_killed(&self, t: usize, broken: impl Fn(u32) -> bool) -> bool {
        self.tri_breaks
            .get(t)
            .is_some_and(|l| l.iter().any(|&j| j != NO_BEAM && broken(j)))
    }

    /// The detach conditions ([`Self::tri_detach`]) as watcher beams in the triangles'
    /// free kill slots, so the kill test stays §18's (any listed beam broken) on the CPU and
    /// the GPU. A condition (all of its groups set off) is a watcher of up to
    /// [`WATCH_GROUPS`] groups, chained for more (a watcher sets off a group of its own
    /// when it breaks, which the next one watches); a triangle with one condition lists
    /// its watcher, one with several an any-of watcher of the conditions' groups. Watchers
    /// are shared by equal conditions, sit on one node (they join nothing and carry no
    /// force) and come after every other beam. A condition entry that is a beam with no
    /// group gets a group of its own (it alone breaks with it, as before).
    pub(crate) fn add_detach_watchers(&mut self) {
        let mut next = self
            .beams
            .iter()
            .map(|b| b.group.unsigned_abs())
            .chain(
                self.beam_ext
                    .iter()
                    .flat_map(|x| x.extra_groups)
                    .map(i32::unsigned_abs),
            )
            .max()
            .unwrap_or(0)
            + 1;
        let mut done: HashMap<Vec<u32>, (u32, u32)> = HashMap::new();
        for t in 0..self.tri_detach.len() {
            if self.tri_detach[t].is_empty() {
                continue;
            }
            let node = self.triangles[t].nodes[0];
            let mut finals: Vec<(u32, u32)> = Vec::new();
            for c in self.tri_detach[t].clone() {
                let mut gs: Vec<u32> = Vec::new();
                for j in c {
                    if self.beams[j as usize].group == 0 {
                        self.beams[j as usize].group = next as i32;
                        next += 1;
                    }
                    gs.push(self.beams[j as usize].group.unsigned_abs());
                }
                gs.sort_unstable();
                gs.dedup();
                let key = gs.clone();
                let w = match done.get(&key) {
                    Some(&w) => w,
                    None => {
                        let w = self.watch_chain(node, gs, false, &mut next);
                        done.insert(key, w);
                        w
                    }
                };
                finals.push(w);
            }
            finals.sort_unstable();
            finals.dedup();
            let slot = if finals.len() == 1 {
                finals[0].0
            } else {
                let gs: Vec<u32> = finals.iter().map(|w| w.1).collect();
                let mut key = gs.clone();
                key.insert(0, 0);
                match done.get(&key) {
                    Some(&w) => w.0,
                    None => {
                        let w = self.watch_chain(node, gs, true, &mut next);
                        done.insert(key, w);
                        w.0
                    }
                }
            };
            let free = self.tri_breaks[t]
                .iter()
                .position(|&j| j == NO_BEAM)
                .expect("a free kill slot (conditions_of)");
            self.tri_breaks[t][free] = slot;
        }
    }

    /// The watchers for one condition (all of `gs`, or `any` of them): the last one's
    /// (beam, group). Past [`WATCH_GROUPS`] the next watcher watches the last one's group
    /// with the rest.
    fn watch_chain(
        &mut self,
        node: u32,
        mut gs: Vec<u32>,
        any: bool,
        next: &mut u32,
    ) -> (u32, u32) {
        loop {
            let group = *next;
            *next += 1;
            let take = gs.len().min(WATCH_GROUPS);
            let j = self.push_watcher(node, &gs[..take], any, group);
            if take == gs.len() {
                return (j, group);
            }
            gs = std::iter::once(group)
                .chain(gs[take..].iter().copied())
                .collect();
        }
    }

    /// A watcher beam on `node` watching `gs` (all of them, or `any`), an active member of
    /// `group` (0 none). Its mask of groups seen set off is its `tc` (the GPU's s0.y).
    fn push_watcher(&mut self, node: u32, gs: &[u32], any: bool, group: u32) -> u32 {
        let mut b = crate::explicit_beams::Beam::new(
            node,
            node,
            ExplicitKind::JbeamPlain,
            crate::explicit_beams::ExplicitType::Virtual,
            0.0,
            0.0,
            0.0,
            f32::INFINITY,
            f32::INFINITY,
            0.0,
        );
        b.tc = 0.0;
        b.tt = 0.0;
        b.group = group as i32;
        let j = self.beams.len();
        self.beams.push(b);
        let mut x = crate::explicit_crush::BeamExt {
            beam: j as u32,
            mask: EXT_WATCH | if any { EXT_WATCH_ANY } else { 0 },
            ..Default::default()
        };
        for (k, &g) in gs.iter().enumerate() {
            let v = f32::from_bits(g);
            if k < 4 {
                x.e1[k] = v;
            } else {
                x.e2[k - 4] = v;
            }
        }
        self.push_ext(j, x);
        j as u32
    }

    /// A watcher's beam-pass update (the kernels' `jwatchUpdate`): the groups set off in
    /// the last pass marked in its mask; once all (or any) are, it breaks on its own and
    /// sets off its group.
    pub(crate) fn watch_beam(&mut self, j: usize, x: usize) {
        let ext = self.beam_ext[x];
        let gs = watched(&ext);
        let n = gs.iter().filter(|&&g| g != 0).count() as u32;
        let mut m = self.beams[j].tc as u32;
        for (k, &g) in gs.iter().enumerate() {
            if g != 0 && self.groups_last.contains(&g) {
                m |= 1 << k;
            }
        }
        self.beams[j].tc = m as f32;
        let hit = if ext.mask & EXT_WATCH_ANY != 0 {
            m != 0
        } else {
            m == (1u32 << n) - 1
        };
        if hit {
            self.beams[j].broken = true;
            self.beams[j].force = 0.0;
            let g = self.beams[j].group;
            if g > 0 {
                self.cascade(g);
            }
        }
    }
}
