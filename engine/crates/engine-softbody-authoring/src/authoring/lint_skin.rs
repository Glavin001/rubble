//! The collision skin's lint rules (`lint::collision_skin`).

use super::*;

/// A hole in the collision skin shorter than this round (m) is a defect, not an opening:
/// past the corners over a lamp (2.2 m) the generated sedan's skin had; short of a door's
/// or a lid's outline (3.0–4.5 m) and the underside, which are openings by design.
/// **Choice** (known-bugs S4).
pub const SKIN_HOLE_MAX: f32 = 2.5;
/// A collision triangle whose height is under this share of its longest edge is a sliver
/// (it lies across its neighbours; `gen2` rig's own rule).
pub const SKIN_SLIVER: f32 = 0.1;
/// The least gap (m) between a car's own collision primitives that share no node:
/// continuous contact's own thickness (`engine_softbody::explicit_contact::Dat::self_gap`).
pub const SKIN_CLEARANCE: f32 = 0.002;

/// Whether segment p→q passes through triangle (a, b, c) (Möller–Trumbore, ends included).
pub(crate) fn seg_through(p: Vec3, q: Vec3, a: Vec3, b: Vec3, c: Vec3) -> bool {
    // Signed volumes in double precision (the orientation predicate): the segment's ends strictly
    // on opposite sides of the triangle's plane, and its line strictly inside the triangle's three
    // edges. A segment touching or lying in the plane does not cross it. (The ray test with an
    // absolute determinant cut-off read a segment nearly in the plane as crossing.)
    let o = |a: Vec3, b: Vec3, c: Vec3, d: Vec3| {
        let (a, b, c, d) = (a.as_dvec3(), b.as_dvec3(), c.as_dvec3(), d.as_dvec3());
        (b - a).cross(c - a).dot(d - a)
    };
    let (sp, sq) = (o(a, b, c, p), o(a, b, c, q));
    if !(sp > 0.0 && sq < 0.0 || sp < 0.0 && sq > 0.0) {
        return false;
    }
    let (s1, s2, s3) = (o(p, q, a, b), o(p, q, b, c), o(p, q, c, a));
    s1 > 0.0 && s2 > 0.0 && s3 > 0.0 || s1 < 0.0 && s2 < 0.0 && s3 < 0.0
}

/// The collision triangles (not anti-clip-only) with their positions, names, outer flags
/// and edges (the triangles on each, and the way each walks it).
struct SkinView {
    pos: Vec<Vec3>,
    names: Vec<String>,
    tris: Vec<[u32; 3]>,
    outer: Vec<bool>,
    inertia: Vec<bool>,
    fender_skin: HashSet<u32>,
    by: BTreeMap<(u32, u32), Vec<(usize, bool)>>,
}

fn skin_finding(rule: &'static str, hard: bool, bad: usize, warn_only: bool, value: String, band: &str, offenders: Vec<String>) -> Finding {
    Finding {
        rule,
        hard,
        part: "car".into(),
        level: if bad == 0 {
            Level::Pass
        } else if warn_only {
            Level::Warn
        } else {
            Level::Fail
        },
        value,
        band: band.into(),
        offenders: offenders.into_iter().take(if std::env::var("LINT_ALL").is_ok() { usize::MAX } else { 8 }).collect(),
    }
}

impl SkinView {
    fn new(d: &SoftVehicleDesc) -> Self {
        let pos: Vec<Vec3> = d.nodes.iter().map(|n| Vec3::from_array(n.position)).collect();
        let names = d.nodes.iter().map(|n| n.name.clone()).collect();
        let tris: Vec<[u32; 3]> = d.triangles.iter().filter(|t| t.collision).map(|t| t.nodes).collect();
        // The outer skin: the triangles with air on them (`dragCoef` > 0); the others are
        // faces inside the car (a floor pan, a seat's solid), whose facing is their own.
        let outer: Vec<bool> = d.triangles.iter().filter(|t| t.collision).map(|t| t.aero[0] > 0.0).collect();
        let mut by: BTreeMap<(u32, u32), Vec<(usize, bool)>> = BTreeMap::new();
        for (k, t) in tris.iter().enumerate() {
            for e in 0..3 {
                let (a, b) = (t[e], t[(e + 1) % 3]);
                by.entry((a.min(b), a.max(b))).or_default().push((k, a < b));
            }
        }
        let inertia = d.nodes.iter().map(|n| n.self_group.checked_sub(1)
            .and_then(|g| d.node_groups.get(g as usize))
            .is_some_and(|g| g.ends_with("_engine") || g.contains("_lump_"))).collect();
        let fender_skin = fender_skin(d);
        SkinView { pos, names, tris, outer, by, inertia, fender_skin }
    }
    fn name(&self, i: u32) -> String {
        self.names.get(i as usize).cloned().unwrap_or(format!("#{i}"))
    }
    fn winding(&self, out: &mut Vec<Finding>) {
    for (rule, hard, want_outer) in [("skin_winding", true, true), ("skin_winding_inner", false, false)] {
        let mine = |v: &Vec<(usize, bool)>| v.iter().all(|&(k, _)| self.outer[k] == want_outer);
        let same: Vec<(u32, u32)> = self.by
            .iter()
            .filter(|(_, v)| v.len() == 2 && mine(v) && v[0].1 == v[1].1)
            .map(|(&e, _)| e)
            .collect();
        let shared = self.by.values().filter(|v| v.len() == 2 && mine(v)).count();
        out.push(skin_finding(
            rule,
            hard,
            same.len(),
            !hard,
            format!(
                "{} of {} shared {} edges walked the same way by both triangles",
                same.len(),
                shared,
                if want_outer { "outer-skin" } else { "inner-face" }
            ),
            if hard { "0" } else { "0 (warn)" },
            same.iter().map(|&(a, b)| format!("{}-{}", self.name(a), self.name(b))).collect(),
        ));
    }
    let many: Vec<(u32, u32)> = self.by.iter().filter(|(_, v)| v.len() > 2).map(|(&e, _)| e).collect();
    out.push(skin_finding(
        "skin_manifold",
        false,
        many.len(),
        true,
        format!("{} edges on more than two triangles", many.len()),
        "0 (warn)",
        many.iter().map(|&(a, b)| format!("{}-{}", self.name(a), self.name(b))).collect(),
    ));
    }
    fn facing(&self, world: &[[Vec3; 3]], out: &mut Vec<Finding>) {
    // Facing: a ray from each triangle's centre along its normal crosses the rest of the
    // skin an even number of times when it faces out (it leaves the car), odd when in (it
    // crosses the far side first). (A winding number at the face itself is shaped by the
    // face, and cannot judge its own direction.) A slight skew keeps the ray off edges.
    let mut inward: Vec<String> = Vec::new();
    for (k, t) in world.iter().enumerate() {
        if !self.outer[k] {
            continue;
        }
        // A sliver's normal is not a direction (it closes a slit; `skin_slivers` lists it).
        let l = (t[0] - t[1]).length().max((t[1] - t[2]).length()).max((t[2] - t[0]).length());
        if l <= 0.0 || (t[1] - t[0]).cross(t[2] - t[0]).length() / l < SKIN_SLIVER * l {
            continue;
        }
        let n = (t[1] - t[0]).cross(t[2] - t[0]).normalize_or_zero();
        if n == Vec3::ZERO {
            continue;
        }
        let c = (t[0] + t[1] + t[2]) / 3.0;
        // Five rays round the normal, the majority's parity: a protrusion (a mirror) a
        // single ray clips does not turn a face over.
        let u = n.any_orthonormal_vector();
        let v = n.cross(u);
        let odd = [Vec3::ZERO, u * 0.5, -u * 0.5, v * 0.5, -v * 0.5]
            .iter()
            .filter(|&&off| {
                let dir = (n + off + Vec3::new(0.0123, 0.0071, 0.0037)).normalize();
                let (p, q) = (c + dir * 1e-4, c + dir * 50.0);
                let hits = world
                    .iter()
                    .enumerate()
                    .filter(|&(j, w)| j != k && self.outer[j] && seg_through(p, q, w[0], w[1], w[2]))
                    .count();
                hits % 2 == 1
            })
            .count();
        if odd >= 3 {
            // Turned over, or under a second layer of skin: the nearest outer triangle
            // straight along the normal within 5 cm says which.
            let near = world.iter().enumerate().any(|(j, w)| {
                j != k && self.outer[j] && seg_through(c + n * 1e-4, c + n * 0.05, w[0], w[1], w[2])
            });
            let tag = if near { "under another layer" } else { "faces in" };
            inward.push(format!("{} ({tag})", self.tris[k].map(|i| self.name(i)).join(",")));
        }
    }
    out.push(skin_finding(
        "skin_facing",
        true,
        inward.len(),
        false,
        format!(
            "{} of {} outer-skin triangles face into the car ({} of them under another layer of skin within 5 cm: a doubled layer)",
            inward.len(),
            self.outer.iter().filter(|&&o| o).count(),
            inward.iter().filter(|x| x.ends_with("(under another layer)")).count()
        ),
        "0",
        inward,
    ));
    }
    fn crossing(&self, world: &[[Vec3; 3]], out: &mut Vec<Finding>) {
    // The skin through itself: edges through triangles they share no node with.
    let mut crossing: Vec<String> = Vec::new();
    let boxes: Vec<(Vec3, Vec3)> = world.iter().map(|t| (t[0].min(t[1]).min(t[2]), t[0].max(t[1]).max(t[2]))).collect();
    for &(a, b) in self.by.keys() {
        let (p, q) = (self.pos[a as usize], self.pos[b as usize]);
        let (lo, hi) = (p.min(q), p.max(q));
        for (k, t) in self.tris.iter().enumerate() {
            if t.contains(&a) || t.contains(&b) {
                continue;
            }
            let (tl, th) = boxes[k];
            if hi.cmplt(tl).any() || lo.cmpgt(th).any() {
                continue;
            }
            let [x, y, z] = world[k];
            if seg_through(p, q, x, y, z) {
                crossing.push(format!("{}-{} through {}", self.name(a), self.name(b), t.map(|i| self.name(i)).join(",")));
            }
        }
    }
    // By the parts involved (node names' prefixes): where to look.
    let prefix = |n: &str| n.split('_').next().unwrap_or(n).trim_end_matches(|c: char| c.is_ascii_digit()).to_string();
    let mut by_parts: BTreeMap<String, usize> = BTreeMap::new();
    for c in &crossing {
        if let Some((e, t)) = c.split_once(" through ") {
            let ep: Vec<String> = e.split('-').map(prefix).collect();
            let tp: Vec<String> = t.split(',').map(prefix).collect();
            let mut ep = ep;
            ep.sort();
            ep.dedup();
            let mut tp = tp;
            tp.sort();
            tp.dedup();
            *by_parts.entry(format!("{} through {}", ep.join("+"), tp.join("+"))).or_default() += 1;
        }
    }
    let mut by_parts: Vec<(String, usize)> = by_parts.into_iter().collect();
    by_parts.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    out.push(skin_finding(
        "skin_self_crossing",
        true,
        crossing.len(),
        false,
        format!(
            "{} skin edges through the skin's own triangles at rest ({})",
            crossing.len(),
            by_parts.iter().map(|(k, n)| format!("{k}: {n}")).collect::<Vec<_>>().join(", ")
        ),
        "0",
        crossing,
    ));
    }
    fn clearance(&self, world: &[[Vec3; 3]], out: &mut Vec<Finding>) {
    // The skin's own pairs sharing no node (a point and a triangle, two edges) closer than
    // SKIN_CLEARANCE at rest: continuous contact holds a car's own surfaces that far apart
    // and has no exclusion for closer ones (the closest points as contact finds them).
    use engine_softbody::explicit_contact::{closest_on_triangle, closest_segments};
    let g = SKIN_CLEARANCE;
    let boxes: Vec<(Vec3, Vec3)> = world.iter().map(|t| (t[0].min(t[1]).min(t[2]) - Vec3::splat(g), t[0].max(t[1]).max(t[2]) + Vec3::splat(g))).collect();
    let mut close: Vec<(f32, String)> = Vec::new();
    let mut nodes: Vec<u32> = self.tris.iter().flatten().copied().collect();
    nodes.sort_unstable();
    nodes.dedup();
    for &i in &nodes {
        let p = self.pos[i as usize];
        for (k, t) in self.tris.iter().enumerate() {
            let (lo, hi) = boxes[k];
            if t.contains(&i) || p.cmplt(lo).any() || p.cmpgt(hi).any() {
                continue;
            }
            let [a, b, c] = world[k];
            let d = p.distance(closest_on_triangle(p, a, b, c));
            if d < g {
                close.push((d, format!("{} to {} {:.2} mm", self.name(i), t.map(|j| self.name(j)).join(","), d * 1e3)));
            }
        }
    }
    let edges: Vec<(u32, u32)> = self.by.keys().copied().collect();
    let eb: Vec<(Vec3, Vec3)> = edges.iter().map(|&(a, b)| (self.pos[a as usize].min(self.pos[b as usize]), self.pos[a as usize].max(self.pos[b as usize]))).collect();
    for (x, &(a, b)) in edges.iter().enumerate() {
        for (y, &(c, d)) in edges.iter().enumerate().skip(x + 1) {
            let ((l1, h1), (l2, h2)) = (eb[x], eb[y]);
            if [c, d].iter().any(|n| *n == a || *n == b) || (h1 + Vec3::splat(g)).cmplt(l2).any() || (h2 + Vec3::splat(g)).cmplt(l1).any() {
                continue;
            }
            let (q1, q2) = closest_segments(self.pos[a as usize], self.pos[b as usize], self.pos[c as usize], self.pos[d as usize]);
            let dd = q1.distance(q2);
            if dd < g {
                close.push((dd, format!("{}-{} to {}-{} {:.2} mm", self.name(a), self.name(b), self.name(c), self.name(d), dd * 1e3)));
            }
        }
    }
    close.sort_by(|a, b| a.0.total_cmp(&b.0));
    out.push(skin_finding(
        "skin_clearance",
        true,
        close.len(),
        false,
        format!("{} own pairs sharing no node closer than {:.0} mm at rest", close.len(), g * 1e3),
        "0",
        close.into_iter().map(|c| c.1).collect(),
    ));
    }
    // A standalone internal web has its own perimeter. Match the whole
    // connected component, so missing faces or exterior holes cannot qualify.
    fn internal_outline(&self, boundary: &HashSet<u32>) -> bool {
        let mut ids = boundary.clone();
        loop {
            let n = ids.len();
            for t in &self.tris {
                if t.iter().any(|i| ids.contains(i)) { ids.extend(t); }
            }
            if ids.len() == n { break; }
        }
        let mut faces = Vec::new();
        for (k,t) in self.tris.iter().enumerate().filter(|(_,t)| ids.contains(&t[0])) {
            if self.outer[k] { return false; }
            faces.push(*t);
        }
        if !ids.iter().all(|&i| self.inertia[i as usize]) {
            let names: Vec<_> = faces.iter().map(|t| t.map(|i| self.name(i))).collect();
            return crate::authoring::fe_import::kit_car::contact_skin::nose_patches()
                .iter().any(|(_, expected)| names.len() == expected.len()
                    && expected.iter().all(|t| names.contains(t)));
        }
        // Inertia frames can carry complete exposed rectangular panels.
        // Reconstruct their six possible quads (including midpoint fans).
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for &i in &ids {
            lo = lo.min(self.pos[i as usize]);
            hi = hi.max(self.pos[i as usize]);
        }
        let mut planes = BTreeMap::new();
        for t in faces {
            let [a,b,c] = t.map(|i| self.pos[i as usize]);
            let Some(i) = (0..3).find(|&i| a[i] == b[i] && b[i] == c[i]
                && (a[i] == lo[i] || a[i] == hi[i])) else { return false };
            planes.entry((i,a[i] == lo[i])).or_insert_with(Vec::new).push(t);
        }
        !planes.is_empty() && planes.len() <= 4 && planes.iter().all(|(&(i,_), faces)| {
            let mut edges = BTreeMap::new();
            for t in faces {
                for j in 0..3 {
                    let (a,b) = (t[j], t[(j+1)%3]);
                    *edges.entry((a.min(b),a.max(b))).or_insert(0) += 1;
                }
            }
            let mut sides = HashSet::new();
            for ((a,b), count) in edges {
                if count == 2 { continue; }
                if count != 1 { return false; }
                let (a,b) = (self.pos[a as usize], self.pos[b as usize]);
                let Some(j) = (0..3).find(|&j| j != i && a[j] == b[j]
                    && (a[j] == lo[j] || a[j] == hi[j])) else { return false };
                let k = 3-i-j;
                if a[k].min(b[k]) != lo[k] || a[k].max(b[k]) != hi[k]
                    || !sides.insert((j,a[j] == lo[j])) { return false; }
            }
            sides.len() == 4 && matches!(faces.len(), 2 | 4)
        })
    }

    fn holes(&self, out: &mut Vec<Finding>) {
    // Holes: loops of open edges (components whose every node has two open edges).
    let open: Vec<(u32, u32)> = self.by.iter().filter(|(_, v)| v.len() == 1).map(|(&e, _)| e).collect();
    let mut nb: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for &(a, b) in &open {
        nb.entry(a).or_default().push(b);
        nb.entry(b).or_default().push(a);
    }
    let mut seen: HashSet<u32> = HashSet::new();
    let (mut holes, mut openings): (Vec<(f32, String)>, Vec<(f32, String)>) = (Vec::new(), Vec::new());
    for &s0 in nb.keys() {
        if seen.contains(&s0) {
            continue;
        }
        let mut comp = vec![s0];
        let mut stack = vec![s0];
        seen.insert(s0);
        while let Some(x) = stack.pop() {
            for &y in &nb[&x] {
                if seen.insert(y) {
                    comp.push(y);
                    stack.push(y);
                }
            }
        }
        let set: HashSet<u32> = comp.iter().copied().collect();
        let len: f32 = open
            .iter()
            .filter(|(a, b)| set.contains(a) && set.contains(b))
            .map(|&(a, b)| self.pos[a as usize].distance(self.pos[b as usize]))
            .sum();
        let c = comp.iter().map(|&i| self.pos[i as usize]).sum::<Vec3>() / comp.len() as f32;
        let mut who: Vec<String> = comp.iter().take(6).map(|&i| self.name(i)).collect();
        who.sort();
        let label = format!("{:.2} m round at ({:.2}, {:.2}, {:.2}): {}", len, c.x, c.y, c.z, who.join(","));
        // A loop whose nodes are all one door's, the lid's or a tyre's is that piece's own outline or
        // window (glass is visual only): an opening by design, whatever its length.
        let panel = |i: u32| {
            let n = &self.names[i as usize];
            let mut it = n.split('_');
            let (a, b) = (it.next().unwrap_or(""), it.next().unwrap_or(""));
            match a {
                "door" => Some(format!("door_{b}")),
                "tyre" => Some(format!("tyre_{b}")),
                "tk" => Some("tk".to_string()),
                _ => None,
            }
        };
        let own = panel(comp[0]).is_some_and(|p| comp.iter().all(|&i| panel(i).as_deref() == Some(p.as_str())));
        if len < SKIN_HOLE_MAX && !own && !set.is_subset(&self.fender_skin) && !self.internal_outline(&set) {
            holes.push((len, label));
        } else {
            openings.push((len, label));
        }
    }
    holes.sort_by(|a, b| b.0.total_cmp(&a.0));
    openings.sort_by(|a, b| b.0.total_cmp(&a.0));
    out.push(skin_finding(
        "skin_holes",
        true,
        holes.len(),
        false,
        format!(
            "{} holes under {SKIN_HOLE_MAX} m round ({} open edges; {} longer openings: {})",
            holes.len(),
            open.len(),
            openings.len(),
            openings.iter().take(4).map(|x| format!("{:.1} m", x.0)).collect::<Vec<_>>().join(", ")
        ),
        "0",
        holes.into_iter().map(|x| x.1).collect(),
    ));
    }
    fn slivers(&self, world: &[[Vec3; 3]], out: &mut Vec<Finding>) {
    let slivers: Vec<String> = world
        .iter()
        .zip(&self.tris)
        .filter(|(t, _)| {
            let l = (t[0] - t[1]).length().max((t[1] - t[2]).length()).max((t[2] - t[0]).length());
            let area2 = (t[1] - t[0]).cross(t[2] - t[0]).length();
            l > 0.0 && area2 / l < SKIN_SLIVER * l
        })
        .map(|(_, t)| t.map(|i| self.name(i)).join(","))
        .collect();
    out.push(skin_finding(
        "skin_slivers",
        false,
        slivers.len(),
        true,
        format!("{} slivers of {} triangles", slivers.len(), self.tris.len()),
        "0 (warn)",
        slivers,
    ));
    }
}

/// The collision skin's topology and placement at rest (known-bugs S4: holes over the
/// lamps, doubled layers at seams and a skin through itself were found by hand in a crash
/// study; these rules find them at build time). Over the collision triangles (`collision`;
/// anti-clip-only ones are not skin):
/// * `skin_winding` (hard): an edge two triangles share is walked the opposite way by each
///   (one surface on both sides of it); the same way means a face turned over or a second
///   layer laid on the first, and contact's side there is wrong;
/// * `skin_facing` (hard): every outer-skin triangle faces out of the car (rays from its
///   centre round its normal cross the rest of the outer skin an even number of times, self.by
///   majority of five); a face that points out but lies under a second layer of skin
///   within 5 cm fails too, tagged so (a doubled layer: contact's side there is ambiguous);
///   slivers are left to `skin_slivers` (their normal is not a direction);
/// * `skin_self_crossing` (hard): no skin edge passes through a triangle it shares no node
///   with (the skin through itself at rest: its two layers have no outside between them);
/// * `skin_clearance` (hard): no two of the skin's own primitives sharing no node (a node
///   and a triangle, two edges) closer than [`SKIN_CLEARANCE`] at rest: continuous contact
///   holds a car's own surfaces that far apart and excludes none;
/// * `skin_holes` (hard): no hole (a loop of open edges) shorter than [`SKIN_HOLE_MAX`]
///   round; longer loops, and a door's or the lid's own outline or window (glass is
///   visual only) or a strip of tread's outline, are listed as openings;
/// * `skin_manifold` (warn): no edge on more than two triangles;
/// * `skin_slivers` (warn): no triangle under [`SKIN_SLIVER`] of its longest edge high.
pub fn collision_skin(d: &SoftVehicleDesc) -> Vec<Finding> {
    let s = SkinView::new(d);
    let world: Vec<[Vec3; 3]> = s.tris.iter().map(|t| t.map(|i| s.pos[i as usize])).collect();
    let mut out = Vec::new();
    s.winding(&mut out);
    s.facing(&world, &mut out);
    s.crossing(&world, &mut out);
    s.clearance(&world, &mut out);
    s.holes(&mut out);
    s.slivers(&world, &mut out);
    out
}

/// Point to triangle distance.
pub(crate) fn tri_dist(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    // Ericson, Real-Time Collision Detection §5.1.5 (closest point).
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return p.distance(a);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return p.distance(b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return p.distance(a + ab * v);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return p.distance(c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return p.distance(a + ac * w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return p.distance(b + (c - b) * w);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    p.distance(a + ab * v + ac * w)
}

#[cfg(test)]
mod internal_outlines {
    use super::*;
    use engine_softbody::desc::{SoftNode, SoftTriangle};

    #[test]
    fn an_incomplete_or_exterior_patch_is_still_a_hole() {
        let mut d = SoftVehicleDesc::default();
        d.node_groups.push("demo_lump_subframe".into());
        for p in [Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Y, Vec3::Y] {
            d.nodes.push(SoftNode{position:(p*0.2).to_array(),self_group:1,..Default::default()});
        }
        let fails = |d: &SoftVehicleDesc| {
            let mut out = Vec::new();
            SkinView::new(d).holes(&mut out);
            out[0].level == Level::Fail
        };
        for nodes in [[0,1,2], [2,3,0]] {
            d.triangles.push(SoftTriangle{nodes,aero:[0.;4],..Default::default()});
        }
        assert!(!fails(&d));
        d.triangles[0].aero[0] = 100.;
        assert!(fails(&d));
        d.triangles[0].aero[0] = 0.;
        d.triangles.pop();
        assert!(fails(&d));
    }
}

/// A compact fender can be shorter around than the generic hole threshold.
/// Require its own entire external patch, free of any foreign connections.
fn fender_skin(d: &SoftVehicleDesc) -> HashSet<u32> {
    let mut accepted = HashSet::new();
    for prefix in ["fender_L_", "fender_R_"] {
        let ids: HashSet<_> = d
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.collision && n.name.starts_with(prefix))
            .map(|(i, _)| i as u32)
            .collect();
        let Some(&first) = ids.iter().next() else {
            continue;
        };
        let group = d.nodes[first as usize].self_group;
        if group == 0
            || d.nodes
                .iter()
                .enumerate()
                .any(|(i, n)| n.collision && (n.self_group == group) != ids.contains(&(i as u32)))
        {
            continue;
        }
        let faces: Vec<_> = d
            .triangles
            .iter()
            .filter(|t| t.collision && t.nodes.iter().any(|i| ids.contains(i)))
            .collect();
        if faces
            .iter()
            .any(|t| t.aero[0] <= 0. || t.nodes.iter().any(|i| !ids.contains(i)))
        {
            continue;
        }
        let tris: Vec<_> = faces.iter().map(|t| t.nodes.map(|i| i as usize)).collect();
        if crate::authoring::fe_import::skin_mesh::whole_sheet(ids.len(), &tris) {
            accepted.extend(ids);
        }
    }
    accepted
}

#[cfg(test)]
mod compact_outlines {
    use super::*;
    use engine_softbody::desc::{SoftNode, SoftTriangle};

    #[test]
    fn only_a_complete_fender_patch_has_its_own_perimeter() {
        let mut d = SoftVehicleDesc::default();
        for (i, p) in [Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Y, Vec3::Y]
            .into_iter()
            .enumerate()
        {
            d.nodes.push(SoftNode {
                name: format!("fender_L_{i}"),
                collision: true,
                position: (p * 0.2).to_array(),
                self_group: 1,
                ..Default::default()
            });
        }
        for nodes in [[0, 1, 2], [2, 3, 0]] {
            d.triangles.push(SoftTriangle {
                nodes,
                ..Default::default()
            });
        }
        let fails = |d: &SoftVehicleDesc| {
            let mut out = Vec::new();
            SkinView::new(d).holes(&mut out);
            out[0].level == Level::Fail
        };
        assert!(!fails(&d));
        d.nodes[1].self_group = 2;
        assert!(fails(&d));
        d.nodes[1].self_group = 1;
        d.triangles[1].aero[0] = 0.;
        assert!(fails(&d));
        d.triangles.pop();
        assert!(fails(&d));

        d.nodes.push(SoftNode {
            name: "fender_L_4".into(),
            collision: true,
            self_group: 1,
            position: [0.1, 0.1, 0.],
            ..Default::default()
        });
        d.triangles.push(SoftTriangle {
            nodes: [2, 3, 4],
            ..Default::default()
        });
        assert!(fails(&d), "two skins touching at one vertex");
        d.nodes.push(SoftNode {
            name: "fender_L_5".into(),
            collision: true,
            self_group: 1,
            position: [0.04, 0.04, 0.],
            ..Default::default()
        });
        d.triangles = [
            [0, 1, 4],
            [4, 3, 0],
            [1, 2, 5],
            [5, 4, 1],
            [2, 0, 3],
            [3, 5, 2],
        ]
        .into_iter()
        .map(|nodes| SoftTriangle {
            nodes,
            ..Default::default()
        })
        .collect();
        assert!(fails(&d), "hole in an otherwise connected patch");
    }
}
