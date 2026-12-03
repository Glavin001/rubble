//! A generated design written as the finite-element import's neutral summary
//! (`fe_import::summary`, `docs/fe-import.md` "The neutral summary"), so that a car made by
//! code goes through the same reduction as a car converted from a real model: every beam's
//! yield from the sheet between its nodes, every node's mass from the steel nearest it,
//! every spring fitted to the 2 kHz step, and the rulebook's bands judged
//! (`docs/generated-vehicles-lessons.md` §30).
//!
//! A design already states what a finite-element model states, part by part:
//! - a body-in-white member has its section, gauge and grade (`engine_vehiclegen::structure`)
//!   and a solid whose faces are its walls;
//! - a member that is the shell's own skin (pillars, roof rails, floor, roof, quarters) has a
//!   gauge and a grade and no solid: the body shell's faces nearest its nodes are its sheet
//!   (a closed section takes the shell's outer and inner faces, a pressed panel the outer);
//! - a closure's solid is its outer and inner panels; its gauge is the table's below
//!   ([`PANEL`]: the generator has a mass for a door and no gauge), its mass the design's;
//! - a mechanical part has its mass, its place and its mounts.
//!
//! What a design does not have, and a real car does, is added here from the rules §30.2
//! measured, by construction and never by a car's name: a side door's intrusion beam
//! ([`door_beam`]).
//!
//! The meshes are refined to [`EDGE`] (the reduction places nodes on a 2 to 3 cm lattice of
//! the model's own nodes and builds a beam only where they lie along it).

use engine_vehiclegen::mechanical::MechPart;
use engine_vehiclegen::mesh::{Mesh, Surf};
use engine_vehiclegen::structure::{Grade, Member, Section, Structure, RHO_STEEL};
use glam::DVec3;
use serde_json::{json, Value};
use std::collections::HashMap;

/// The longest edge a written triangle has (m).
pub const EDGE: f64 = 0.025;
/// A closure's sheet: (name starts with, gauge m, grade, depth m). The converted cars' skins
/// are bake-hardening steel (§30.7): hoods 0.7 to 0.96 mm outside and 0.65 to 0.8 mm inside,
/// fenders 0.8 to 1.0 mm, doors 0.8 to 1.1 mm outside and 0.7 mm up inside, lids 0.8 to
/// 0.9 mm, all at 190 to 250 MPa yield and 300 to 390 MPa flow. (Until §30.7 this table was
/// 0.7 mm of 180 MPa drawing steel throughout: a hood's beams yielded at 0.36 kN where the
/// converted hoods' yield at 0.8 to 2.1, and it shortened in its own plane where theirs fold.)
/// The depth is from the outer panel to the inner: a
/// design draws a closure as a slab a few millimetres thick, and a real one is a box (a
/// door's inner panel stands 0.10 m inside its skin, a hood's and a lid's ribbed inner
/// 0.035 to 0.04 m), which is what its bending strength and its creases come from: a hood of
/// two walls 5 mm apart reduced to beams yielding at 0.4 kN where a converted hood's yield at
/// 1 kN, and lay flat in the wall. A fender is one skin (0): its drawn slab's outer face
/// alone is its sheet (both faces were 6.1 kg of fender where the converted cars' weigh 3.0
/// to 3.5).
const PANEL: [(&str, f64, Grade, f64); 5] = [
    ("door_", 0.8e-3, Grade::Bh, 0.10),
    ("fender_", 0.9e-3, Grade::Bh, 0.0),
    ("hood", 0.7e-3, Grade::Bh, 0.035),
    ("trunk_lid", 0.7e-3, Grade::Bh, 0.04),
    ("tailgate", 0.7e-3, Grade::Bh, 0.04),
];
/// `GEN_FE_PANEL=old` writes the table as it was before §30.7 (0.7 mm drawing steel), to
/// measure the rule.
fn panel(pn: &str) -> Option<(f64, Grade, f64)> {
    let p = PANEL.iter().find(|p| pn.starts_with(p.0) && !pn.contains("trim"))?;
    Some(if std::env::var("GEN_FE_PANEL").is_ok_and(|v| v == "old") { (0.7e-3, Grade::Mild, p.3) } else { (p.1, p.2, p.3) })
}
/// A door's intrusion beam: a round tube of press-hardened steel from its hinge edge to its
/// latch edge (outer diameter, wall; m). The converted cars' are 28 to 35 mm by 1.8 to
/// 2.6 mm at 1,000 to 1,500 MPa.
const DOOR_BEAM: (f64, f64) = (0.032, 0.002);

/// One part being written.
struct Part {
    name: String,
    kind: &'static str,
    material: Value,
    thickness: Option<f64>,
    /// structural mass (kg) and what rides on it (trim, glass lifts, fluids)
    mass: f64,
    added: f64,
    v: Vec<DVec3>,
    t: Vec<[u32; 3]>,
}

fn steel(g: Grade) -> Value {
    json!({ "model": "PIECEWISE_LINEAR_PLASTICITY", "density": RHO_STEEL, "e_pa": 2.1e11, "yield_pa": g.yield_pa(), "flow_pa": g.flow_pa() })
}

fn area(v: &[DVec3], t: &[[u32; 3]]) -> f64 {
    t.iter().map(|t| 0.5 * (v[t[1] as usize] - v[t[0] as usize]).cross(v[t[2] as usize] - v[t[0] as usize]).length()).sum()
}

/// The triangles bisected at their longest edge until none is longer than [`EDGE`].
fn refine(v: &mut Vec<DVec3>, t: Vec<[u32; 3]>) -> Vec<[u32; 3]> {
    let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
    let mut work = t;
    let mut out = Vec::with_capacity(work.len() * 4);
    while let Some(tri) = work.pop() {
        let (mut best, mut len) = (0, 0.0);
        for k in 0..3 {
            let l = (v[tri[k] as usize] - v[tri[(k + 1) % 3] as usize]).length();
            if l > len {
                (best, len) = (k, l);
            }
        }
        if len <= EDGE {
            out.push(tri);
            continue;
        }
        let (a, b, c) = (tri[best], tri[(best + 1) % 3], tri[(best + 2) % 3]);
        let m = *mid.entry((a.min(b), a.max(b))).or_insert_with(|| {
            v.push(0.5 * (v[a as usize] + v[b as usize]));
            v.len() as u32 - 1
        });
        work.push([a, m, c]);
        work.push([m, b, c]);
    }
    out
}

/// A mesh's vertices that its triangles use, and the triangles on them.
fn compact(v: &[DVec3], t: &[[u32; 3]]) -> (Vec<DVec3>, Vec<[u32; 3]>) {
    let mut map: HashMap<u32, u32> = HashMap::new();
    let mut nv = Vec::new();
    let nt = t
        .iter()
        .map(|tri| {
            tri.map(|i| {
                *map.entry(i).or_insert_with(|| {
                    nv.push(v[i as usize]);
                    nv.len() as u32 - 1
                })
            })
        })
        .collect();
    (nv, nt)
}

fn sheet(name: &str, mesh_v: &[DVec3], tris: &[[u32; 3]], gauge: f64, grade: Grade, rides: f64) -> Part {
    let (v, t) = compact(mesh_v, tris);
    let mass = area(&v, &t) * gauge * RHO_STEEL;
    Part { name: name.into(), kind: "shell", material: steel(grade), thickness: Some(gauge), mass, added: rides.max(0.0), v, t }
}

/// The body-in-white: each member with a solid as its own sheet, and the body shell's faces
/// shared out among the members that are its skin, by the nearest of their nodes.
fn body_parts(st: &Structure, shell: &Mesh) -> Vec<Part> {
    let mut rides = vec![0.0f64; st.members.len()];
    for n in &st.nodes {
        rides[n.member] += n.mass;
    }
    let mut out = Vec::new();
    for (i, m) in st.members.iter().enumerate() {
        if !m.on_shell && !m.mesh.v.is_empty() {
            let p = sheet(&m.name, &m.mesh.v, &m.mesh.triangles(), gauge(m), m.grade, 0.0);
            out.push(Part { added: (rides[i] - p.mass).max(0.0), ..p });
        }
    }
    let skin: Vec<(usize, &Member)> = st.members.iter().enumerate().filter(|(_, m)| m.on_shell).collect();
    let seeds: Vec<(DVec3, usize)> = st.nodes.iter().filter(|n| st.members[n.member].on_shell).map(|n| (n.pos, n.member)).collect();
    if skin.is_empty() || seeds.is_empty() {
        return out;
    }
    let tris = shell.triangles();
    let mut of: HashMap<usize, Vec<[u32; 3]>> = HashMap::new();
    // A member with no node of its own (the roof panel) is found by what it is: the shell's
    // faces that look up from the top tenth of its height.
    let roof = st.members.iter().position(|m| m.on_shell && m.kind == "roof_panel" && !seeds.iter().any(|s| std::ptr::eq(&st.members[s.1], m)));
    let (lo, hi) = shell.bbox();
    for t in &tris {
        let [a, b, c] = t.map(|i| shell.v[i as usize]);
        let mid = (a + b + c) / 3.0;
        let up = (b - a).cross(c - a).normalize_or_zero().y.abs();
        let outer = t.iter().all(|&i| shell.surf_of(i as usize) == Surf::Outer);
        let m = match roof {
            Some(r) if up > 0.8 && mid.y > hi.y - 0.1 * (hi.y - lo.y) && outer => r,
            _ => seeds.iter().min_by(|a, b| (a.0 - mid).length_squared().total_cmp(&(b.0 - mid).length_squared())).unwrap().1,
        };
        // a pressed panel is one sheet (the outer face); a closed section is both walls
        if outer || closed(st.members[m].kind) {
            of.entry(m).or_default().push(*t);
        }
    }
    for (i, m) in skin {
        if let Some(t) = of.get(&i) {
            let p = sheet(&m.name, &shell.v, t, gauge(m), m.grade, 0.0);
            out.push(Part { added: (rides[i] - p.mass).max(0.0), ..p });
        }
    }
    out
}

/// Whether a member that is the shell's skin is a closed section (its outer and its inner
/// wall are both its sheet): the pillars, the roof's rails, headers and bows. The floor, the
/// roof panel and the quarters are one pressed sheet.
fn closed(kind: &str) -> bool {
    kind.ends_with("_pillar") || kind == "roof_rail" || kind == "roof_bow"
}

/// A closure's solid with its inner face `depth` inside its outer skin (0: as drawn): each
/// inner vertex moved along its own normal, which points away from the skin, by what the
/// drawn slab lacks. The edge walls follow, so it stays a closed box.
fn deepened(m: &Mesh, depth: f64) -> Mesh {
    let mut out = m.clone();
    if depth <= 0.0 {
        return out;
    }
    let n = m.vertex_normals();
    let skin: Vec<DVec3> = (0..m.v.len()).filter(|&i| m.surf_of(i) == Surf::Outer).map(|i| m.v[i]).collect();
    for i in 0..m.v.len() {
        if m.surf_of(i) != Surf::Inner {
            continue;
        }
        let drawn = skin.iter().map(|s| (*s - m.v[i]).length_squared()).fold(f64::MAX, f64::min).sqrt();
        out.v[i] += n[i] * (depth - drawn).max(0.0);
    }
    out
}

/// The back-end route's hood crown (m; lessons §30.6): the design's own hood is nearly flat
/// (12 mm of crown on 1.4 m), and in the 56 km/h wall it shortened by 18 % in its own plane
/// and stayed level where the four converted cars' hoods bowed up 74 to 187 mm and kept 85
/// to 91 % of their surface. Their hoods carry 46 to 62 mm of crown (4 to 6 % of their
/// length); with 60 mm drawn the same hood bows up 151 mm and keeps 86 %. A design's
/// parameters that name `hood_crown` keep theirs (0 measures the flat hood).
const HOOD_CROWN: f64 = 0.06;

fn back_end_params(params: &str) -> Result<String, String> {
    let mut v: Value = serde_json::from_str(params).map_err(|e| format!("parameters: {e}"))?;
    let o = v.as_object_mut().ok_or("parameters: not an object")?;
    o.entry("hood_crown").or_insert(json!(HOOD_CROWN));
    Ok(v.to_string())
}

/// How far up a bonded pane its lower frame runs, how far under the pane's outer face it lies
/// and its gauge (m). The converted cars' backlights and windscreens are bonded along their
/// lower edge to a flange of the deck or the cowl that follows the glass under its dark band
/// (60 to 120 mm of it, 8 to 15 mm under the outer face, 0.7 to 1.0 mm sheet).
const PANE_FRAME: (f64, f64, f64) = (0.10, 0.012, 0.8e-3);

/// The steel a bonded pane's lower edge sits on (lessons §30.8): the design draws the parcel
/// shelf and the cowl flat, 4 to 10 cm under the glass, so where the visible glass ended its
/// frame had no steel and the reduction could put no node on the opening's lower edge (the
/// rear window's lower half had no collision triangle: C1 0.216 m against 0.127). The frame
/// is the pane's outer face over its lowest [`PANE_FRAME`] run, set under the glass.
fn pane_frame(name: &str, pane: &Mesh) -> Option<Part> {
    let (run, under, gauge) = PANE_FRAME;
    let tris = pane.triangles();
    let (lo, hi) = pane.v.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |a, p| (a.0.min(*p), a.1.max(*p)));
    let rise = (hi.y - lo.y) / (hi.y - lo.y).hypot(hi.z - lo.z).max(1e-9);
    let top = lo.y + run * rise;
    let n = pane.vertex_normals();
    let mut v = pane.v.clone();
    let keep: Vec<[u32; 3]> = tris
        .iter()
        .filter(|t| {
            let [a, b, c] = t.map(|i| pane.v[i as usize]);
            (b - a).cross(c - a).normalize_or_zero().y > 0.3 && [a, b, c].iter().all(|p| p.y <= top)
        })
        .copied()
        .collect();
    if keep.is_empty() {
        return None;
    }
    for t in &keep {
        for &i in t {
            v[i as usize] = pane.v[i as usize] - under * n[i as usize].normalize_or_zero();
        }
    }
    Some(sheet(&format!("{name}_frame"), &v, &keep, gauge, Grade::Mild, 0.0))
}

/// A round tube from `a` to `b` (eight sides).
fn tube(a: DVec3, b: DVec3, d: f64) -> (Vec<DVec3>, Vec<[u32; 3]>) {
    let ax = (b - a).normalize();
    let u = ax.cross(DVec3::Y).normalize();
    let w = ax.cross(u);
    let ring = |c: DVec3| (0..8).map(move |k| c + (u * (k as f64 * std::f64::consts::FRAC_PI_4).cos() + w * (k as f64 * std::f64::consts::FRAC_PI_4).sin()) * (0.5 * d));
    let v: Vec<DVec3> = ring(a).chain(ring(b)).collect();
    let t = (0..8u32).flat_map(|k| [[k, (k + 1) % 8, 8 + k], [(k + 1) % 8, 8 + (k + 1) % 8, 8 + k]]).collect();
    (v, t)
}

/// A rectangular tube from `a` to `b`: `wide` along `along` (made square to the tube), `deep`
/// the other way.
fn box_tube(a: DVec3, b: DVec3, along: DVec3, wide: f64, deep: f64) -> (Vec<DVec3>, Vec<[u32; 3]>) {
    let ax = (b - a).normalize();
    let u = (along - ax * along.dot(ax)).normalize();
    let w = ax.cross(u);
    let ring = |c: DVec3| [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)].map(|(i, j)| c + u * (0.5 * wide * i) + w * (0.5 * deep * j));
    let v: Vec<DVec3> = ring(a).into_iter().chain(ring(b)).collect();
    let t = (0..4u32).flat_map(|k| [[k, (k + 1) % 4, 4 + k], [(k + 1) % 4, 4 + (k + 1) % 4, 4 + k]]).collect();
    (v, t)
}

/// A B-pillar's section (along the car, across it; m). The converted cars' B-pillars are 12
/// to 21 cm along the car with 14 to 36 cm2 of steel between the belt and the roof.
const B_PILLAR: (f64, f64) = (0.15, 0.06);

/// The B-pillar's reinforcement (lessons §30.9). A design's B-pillar is the strip of the body
/// shell between its door openings, both walls: 7 cm along the car with 7 to 9 cm2 of steel.
/// A real pillar is three sheets (the body side, the inner, a reinforcement between them)
/// that run on under the doors' frames. With the strip alone the reduction put no node on the
/// pillar above the belt, and the cabin's side carried 250 kN upward at 0.6 of its height
/// where the converted cars' carry 580 to 930 (920 with the reinforcement). Added by rule from
/// the members' own ends, each side, at the pillar's own gauge and grade, from the sill's top
/// to the roof rail. Measured, not adopted (§30.9: the roof's height change did not come inside the
/// converted cars' range with it): off unless `GEN_FE_PILLARS=1`.
fn side_ring(parts: &[Part]) -> Vec<Part> {
    if !std::env::var("GEN_FE_PILLARS").is_ok_and(|v| v == "1") {
        return Vec::new();
    }
    let mut out = Vec::new();
    // the middle of a part's steel between two heights
    let slab = |p: &Part, lo: f64, hi: f64| {
        let e: Vec<DVec3> = p.v.iter().filter(|v| v.y >= lo && v.y <= hi).copied().collect();
        (!e.is_empty()).then(|| e.iter().sum::<DVec3>() / e.len() as f64)
    };
    let top = |p: &Part| p.v.iter().map(|v| v.y).fold(f64::MIN, f64::max);
    for s in ["l", "r"] {
        let find = |n: &str| parts.iter().find(|p| p.name == format!("{n}_{s}"));
        let (Some(b), Some(rail), Some(sill)) = (find("b_pillar"), find("roof_rail"), find("sill")) else { continue };
        let (tb, gauge) = (top(b), b.thickness.unwrap_or(1.6e-3));
        // the pillar's own line: its strip above the belt, and upright from there to the sill
        // (below the belt the shell's faces nearest its nodes spread along the sill)
        let (Some(lo), Some(hi)) = (slab(b, tb - 0.40, tb - 0.30), slab(b, tb - 0.08, tb)) else { continue };
        let dir = (hi - lo) / (hi.y - lo.y);
        let (foot, head) = (DVec3::new(lo.x, top(sill), lo.z), lo + dir * (top(rail) - 0.03 - lo.y));
        for (k, (p, q)) in [(foot, lo), (lo, head)].into_iter().enumerate() {
            let (v, t) = box_tube(p, q, DVec3::Z, B_PILLAR.0, B_PILLAR.1);
            out.push(Part { name: format!("b_pillar_reinforcement_{k}_{s}"), kind: "shell", material: b.material.clone(), thickness: Some(gauge), mass: area(&v, &t) * gauge * RHO_STEEL, added: 0.0, v, t });
        }
    }
    out
}

/// A seat's frame stands this tall on the floor (m): the cushion's pan and its rails. The
/// converted cars that carry a seat's frame as a block have it 0.15 to 0.42 m tall.
const SEAT_FRAME: f64 = 0.30;

/// A seat as a frame and its foam (lessons §30.10; `GEN_FE_SEATS=0` writes the one block it
/// was, `=1` the whole seat as foam, to measure the rule). The lower
/// [`SEAT_FRAME`] of its solid is the block (the cushion's pan on its rails, bolted to the
/// floor between the sill and the tunnel), the rest foam under a cover that rides as mass;
/// each takes the mass of its share of the seat's surface.
fn seat_frame(seat: &Part) -> Option<[Part; 2]> {
    if !seat.name.starts_with("seat") || seat.kind != "solid" || std::env::var("GEN_FE_SEATS").is_ok_and(|v| v != "2") {
        return None;
    }
    let base = seat.v.iter().map(|v| v.y).fold(f64::MAX, f64::min);
    let low = |t: &[u32; 3]| t.iter().map(|&i| seat.v[i as usize].y).sum::<f64>() / 3.0 < base + SEAT_FRAME;
    let (lt, ht): (Vec<[u32; 3]>, Vec<[u32; 3]>) = seat.t.iter().partition(|t| low(t));
    if lt.is_empty() || ht.is_empty() {
        return None;
    }
    let ((lv, lt), (hv, ht)) = (compact(&seat.v, &lt), compact(&seat.v, &ht));
    let share = area(&lv, &lt) / (area(&lv, &lt) + area(&hv, &ht));
    let frame = Part { name: seat.name.clone(), kind: "solid", material: seat.material.clone(), thickness: None, mass: seat.mass * share, added: 0.0, v: lv, t: lt };
    let foam = Part { name: format!("{}_back", seat.name), kind: "shell", material: json!({ "model": "FOAM", "density": 60.0, "e_pa": 1.0e5 }), thickness: Some(2.0e-3), mass: seat.mass * (1.0 - share), added: 0.0, v: hv, t: ht };
    Some([frame, foam])
}

/// The heel kick (lessons §30.10): the cross member the tunnel and the sills end on, under
/// the rear seat's front edge. A design's tunnel and sills stop at the rear floor's panel
/// with nothing across their ends, and the reduction had nodes at those ends only where the
/// rear seat's block was mounted; with the seat written as a seat the ends had no node and
/// the cabin's rear station carried 0.70 of its steel. From sill to sill at the tunnel's
/// end, the tunnel's height, a seat cross member's width, gauge and grade.
/// `GEN_FE_HEEL=0` leaves it out (to measure the rule).
fn heel_kick(parts: &[Part]) -> Option<Part> {
    if std::env::var("GEN_FE_HEEL").is_ok_and(|v| v == "0") {
        return None;
    }
    let find = |n: &str| parts.iter().find(|p| p.name == n);
    let (tunnel, l, r, cm) = (find("tunnel")?, find("sill_l")?, find("sill_r")?, parts.iter().find(|p| p.name.starts_with("seat_crossmember"))?);
    let ext = |p: &Part| p.v.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    let ((tlo, thi), (llo, lhi), (rlo, rhi), (clo, chi)) = (ext(tunnel), ext(l), ext(r), ext(cm));
    // the sills' inner walls (a sill is on the side its centre is on)
    let inner = |lo: DVec3, hi: DVec3| if lo.x + hi.x > 0.0 { lo.x } else { hi.x };
    let (wide, y) = (chi.z - clo.z, 0.5 * (tlo.y + thi.y));
    let z = tlo.z + 0.5 * wide;
    let (v, t) = box_tube(DVec3::new(inner(rlo, rhi), y, z), DVec3::new(inner(llo, lhi), y, z), DVec3::Z, wide, thi.y - tlo.y);
    let gauge = cm.thickness?;
    Some(Part { name: "heel_kick".into(), kind: "shell", material: cm.material.clone(), thickness: Some(gauge), mass: area(&v, &t) * gauge * RHO_STEEL, added: 0.0, v, t })
}

/// The floor members run on to the heel kick (§30.11). A design's floor longitudinal ends
/// under the front seat; behind it the floor between a sill and the tunnel is one span with
/// no node, and the reduced car's floor at the rear footwell was a sill node, the tunnel's
/// foot and the other sill: three hinges in a shallow V, which the side pole's push snapped
/// 0.2 m downward (the converted cars' floors, with a member's nodes between sill and
/// tunnel the cabin's whole length, rose 0.08 to 0.13 m). Each member is carried on at its
/// own section, gauge and grade to the heel kick's front wall, as part of its own sheet.
/// `GEN_FE_FLOOR=1` turns it on (measured first).
fn floor_members_on(parts: &mut [Part]) {
    if !std::env::var("GEN_FE_FLOOR").is_ok_and(|v| v == "1" || v == "2" || v == "4") {
        return;
    }
    let ext = |p: &Part| p.v.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    let Some(end) = parts.iter().find(|p| p.name == "heel_kick").map(|p| ext(p).1.z) else { return };
    for p in parts.iter_mut().filter(|p| p.name.starts_with("floor_longitudinal")) {
        let ((lo, hi), Some(gauge)) = (ext(p), p.thickness) else { continue };
        if lo.z <= end + 0.05 {
            continue;
        }
        let (x, y) = (0.5 * (lo.x + hi.x), 0.5 * (lo.y + hi.y));
        let (v, t) = box_tube(DVec3::new(x, y, lo.z + 0.02), DVec3::new(x, y, end), DVec3::X, hi.x - lo.x, hi.y - lo.y);
        let o = p.v.len() as u32;
        p.mass += area(&v, &t) * gauge * RHO_STEEL;
        p.v.extend(v);
        p.t.extend(t.into_iter().map(|t| t.map(|i| i + o)));
    }
}

/// A seat cross member's saddle over the tunnel (§30.11, `GEN_FE_FLOOR=2`, measured): at each
/// cross member's row a member of its section, gauge and grade from one floor member up the
/// tunnel's wall, over its top and down to the other, so the push of one side's cross member
/// enters the tunnel at its top and not at its foot.
fn tunnel_saddles(parts: &[Part]) -> Vec<Part> {
    if !std::env::var("GEN_FE_FLOOR").is_ok_and(|v| v == "2" || v == "3" || v == "4") {
        return Vec::new();
    }
    let ext = |p: &Part| p.v.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    let Some((tlo, thi)) = parts.iter().find(|p| p.name == "tunnel").map(ext) else { return Vec::new() };
    let Some(reach) = parts.iter().filter(|p| p.name.starts_with("floor_longitudinal")).map(|p| { let (lo, hi) = ext(p); (0.5 * (lo.x + hi.x)).abs() }).reduce(f64::max) else { return Vec::new() };
    let mut rows: Vec<(f64, &Part)> = Vec::new();
    for p in parts.iter().filter(|p| p.name.starts_with("seat_crossmember")) {
        let (lo, hi) = ext(p);
        let z = 0.5 * (lo.z + hi.z);
        if z > tlo.z && z < thi.z && !rows.iter().any(|r| (r.0 - z).abs() < 0.05) {
            rows.push((z, p));
        }
    }
    let mut out = Vec::new();
    for (k, (z, cm)) in rows.into_iter().enumerate() {
        let ((lo, hi), Some(gauge)) = (ext(cm), cm.thickness) else { continue };
        let (wide, deep) = (hi.z - lo.z, hi.y - lo.y);
        let (foot, top, half) = (0.5 * (lo.y + hi.y), thi.y - 0.5 * deep, 0.5 * (thi.x - tlo.x));
        let mut pts = vec![DVec3::new(-reach, foot, z), DVec3::new(-half, top, z), DVec3::new(half, top, z), DVec3::new(reach, foot, z)];
        // (`4`: its outer ends rise to the sills' tops as well: a cross member's end is as tall
        // as the wall it meets)
        if std::env::var("GEN_FE_FLOOR").is_ok_and(|v| v == "4") {
            let sill = |n: &str| parts.iter().find(|p| p.name == n).map(ext);
            if let (Some((rlo, rhi)), Some((llo, lhi))) = (sill("sill_r"), sill("sill_l")) {
                pts.insert(0, DVec3::new(rhi.x, rhi.y - 0.5 * deep, z));
                pts.push(DVec3::new(llo.x, lhi.y - 0.5 * deep, z));
                let _ = rlo;
            }
        }
        let (mut v, mut t) = (Vec::new(), Vec::new());
        for w in pts.windows(2) {
            let (sv, st) = box_tube(w[0], w[1], DVec3::Z, wide, deep);
            let o = v.len() as u32;
            v.extend(sv);
            t.extend(st.into_iter().map(|t| t.map(|i| i + o)));
        }
        out.push(Part { name: format!("tunnel_saddle_{k}"), kind: "shell", material: cm.material.clone(), thickness: Some(gauge), mass: area(&v, &t) * gauge * RHO_STEEL, added: 0.0, v, t });
    }
    out
}

/// A roof cross member's section (along the car, deep; m): a header or a bow as a closed cell.
const ROOF_CROSS: (f64, f64) = (0.08, 0.04);

/// The roof's cross members as closed cells from rail to rail (§30.11, `GEN_FE_ROOF=1`,
/// measured). A design's headers and bow are patches of the roof's own sheet, 0.67 to 0.86 m
/// wide where the roof is 1.3: the reduced roof carried 32 to 42 kN across the car where the
/// converted cars' carry 49 to 137, and the roof's rise in the side pole follows that
/// strength car by car (the weakest reference roof rises most). At each such part's own
/// station a box under the roof's skin from one side's rail to the other's, following the
/// roof's crown, at the part's gauge and grade.
fn roof_cross_members(parts: &[Part]) -> Vec<Part> {
    if !std::env::var("GEN_FE_ROOF").is_ok_and(|v| v == "1") {
        return Vec::new();
    }
    let ext = |p: &Part| p.v.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    let Some(roof) = parts.iter().find(|p| p.name == "roof_panel") else { return Vec::new() };
    let (wide, deep) = ROOF_CROSS;
    let mut out = Vec::new();
    for name in ["windscreen_header", "roof_bow", "rear_header"] {
        let Some(m) = parts.iter().find(|p| p.name == name) else { continue };
        let ((lo, hi), Some(gauge)) = (ext(m), m.thickness) else { continue };
        let z = 0.5 * (lo.z + hi.z);
        // the roof's skin at this station: its highest point in each of nine strips across
        let near: Vec<DVec3> = roof.v.iter().filter(|v| (v.z - z).abs() < 0.5 * wide).copied().collect();
        let Some(half) = near.iter().map(|v| v.x.abs()).reduce(f64::max) else { continue };
        let pts: Vec<DVec3> = (0..9)
            .filter_map(|k| {
                let x = half * (k as f64 / 4.0 - 1.0);
                let y = near.iter().filter(|v| (v.x - x).abs() < half / 8.0 + 0.02).map(|v| v.y).reduce(f64::max)?;
                Some(DVec3::new(x, y - 0.5 * deep - 0.004, z))
            })
            .collect();
        let (mut v, mut t) = (Vec::new(), Vec::new());
        for w in pts.windows(2) {
            let (sv, st) = box_tube(w[0], w[1], DVec3::Z, wide, deep);
            let o = v.len() as u32;
            v.extend(sv);
            t.extend(st.into_iter().map(|t| t.map(|i| i + o)));
        }
        out.push(Part { name: format!("{name}_cell"), kind: "shell", material: m.material.clone(), thickness: Some(gauge), mass: area(&v, &t) * gauge * RHO_STEEL, added: 0.0, v, t });
    }
    out
}

/// The front rails' roots (§30.5): where a design's rail ends at the toe board and its floor
/// longitudinal begins behind it, the rail's load crosses the dash plane through the toe
/// board's sheet alone (the sedan: 59 kN at that station, the converted cars 1,400 to
/// 1,600), and the nose folds at its root before it crushes. A real rail runs on under the
/// toe board into the floor member (the rail's extension, its gauge) and out to the sill (the
/// torque box, the sill's gauge). Added by rule from the three members' ends, each side;
/// `GEN_FE_ROOTS=0` leaves them out (to measure the rule, never a car's tuning).
///
/// A root is written into its rail's own sheet, not as a part beside it (§30.6): as two
/// short parts the reduction gave the roots no node pair, and the reduced car's rail ended
/// 0.3 m ahead of the cabin on one beam yielding at 0.8 kN. Its body beams crossing the
/// plane between the strut towers and the firewall carried 40 kN, the converted Camry's 543
/// and the Rogue's 1,286: the nose hung on its subframe. As one member 146 kN cross there
/// and the cabin's weakest station holds 1.39 times what the front can send it (1.04).
fn rail_roots(parts: &[Part]) -> Vec<Part> {
    if std::env::var("GEN_FE_ROOTS").is_ok_and(|v| v == "0") {
        return Vec::new();
    }
    let mut out = Vec::new();
    // the middle of a member's end: its vertices within 60 mm of its foremost (or rearmost) z
    let end = |p: &Part, front: bool| {
        let z = p.v.iter().map(|v| if front { v.z } else { -v.z }).fold(f64::MIN, f64::max);
        let e: Vec<DVec3> = p.v.iter().filter(|v| (if front { v.z } else { -v.z }) > z - 0.06).copied().collect();
        e.iter().sum::<DVec3>() / e.len() as f64
    };
    for s in ["l", "r"] {
        let find = |n: &str| parts.iter().find(|p| p.name == format!("{n}_{s}"));
        let (Some(rail), Some(floor), Some(sill)) = (find("front_rail"), find("floor_longitudinal"), find("sill")) else { continue };
        let (a, b, c) = (end(rail, false), end(floor, true), end(sill, true));
        if a.z <= b.z {
            continue; // the rail already reaches its floor member
        }
        let (v, t) = tube(a + DVec3::Z * 0.12, b - DVec3::Z * 0.15, 0.09);
        out.push(sheet(&format!("rail_extension_{s}"), &v, &t, rail.thickness.unwrap_or(1.8e-3), Grade::Hsla, 0.0));
        let (v, t) = tube(a, c - DVec3::Z * 0.06, 0.09);
        out.push(sheet(&format!("torque_box_{s}"), &v, &t, sill.thickness.unwrap_or(1.4e-3), Grade::Hsla, 0.0));
    }
    out
}

/// A front rail's gauge behind its strut tower, times its tip's (§30.7). The converted cars'
/// rails are tailor-welded: 1.75 to 1.9 mm from the bumper to the tower, 2.5 to 2.65 mm (or
/// 2.1 mm of 800 MPa steel) from there under the toe board, 1.35 to 1.5 times the tip.
const RAIL_ROOT: f64 = 1.4;

/// The rail's root at its own gauge (§30.7): a rail of one gauge from the bumper to the toe
/// board is as weak behind the axle as at its tip, so the nose folds where the bending is
/// greatest, at the root, instead of crushing from the front (the reduced sedan's structure
/// at the firewall held 0.53 of what it holds at the bumper, the converted Camry's 3.0). From
/// its strut tower's front edge back (the kick-down, the extension under the toe board, the
/// torque box) the rail is a part of its own, `rail_root`, at [`RAIL_ROOT`] times the tip's
/// gauge; the tip stays the design's. `GEN_FE_RAIL_ROOT=1` writes one gauge (to measure the
/// rule, never a car's tuning).
fn rail_root_gauge(parts: &mut Vec<Part>) {
    let f = std::env::var("GEN_FE_RAIL_ROOT").ok().and_then(|v| v.parse().ok()).unwrap_or(RAIL_ROOT);
    for s in ["l", "r"] {
        let Some(tower) = parts.iter().find(|p| p.name == format!("strut_tower_{s}")).map(|p| p.v.iter().map(|v| v.z).fold(f64::MIN, f64::max)) else { continue };
        let Some(rail) = parts.iter_mut().find(|p| p.name == format!("front_rail_{s}")) else { continue };
        let (Some(gauge), material) = (rail.thickness, rail.material.clone()) else { continue };
        let behind = |t: &[u32; 3]| t.iter().map(|&i| rail.v[i as usize].z).sum::<f64>() / 3.0 < tower;
        let (root, tip): (Vec<[u32; 3]>, Vec<[u32; 3]>) = rail.t.iter().partition(|t| behind(t));
        if root.is_empty() || tip.is_empty() {
            continue;
        }
        let (rv, rt) = compact(&rail.v, &root);
        let (tv, tt) = compact(&rail.v, &tip);
        let whole = area(&rv, &rt) + area(&tv, &tt);
        let (mass, added) = (rail.mass, rail.added);
        let share = area(&rv, &rt) / whole;
        *rail = Part { name: rail.name.clone(), kind: "shell", material: material.clone(), thickness: Some(gauge), mass: mass * (1.0 - share), added: added * (1.0 - share), v: tv, t: tt };
        parts.push(Part { name: format!("rail_root_{s}"), kind: "shell", material, thickness: Some(gauge * f), mass: mass * share * f, added: added * share, v: rv, t: rt });
    }
}

/// A side door's intrusion beam (§30.2 rule 4): from the door's hinge edge to its latch edge
/// at 0.4 of its height, inside its inner panel.
fn door_beam(name: &str, door: &Mesh) -> Part {
    let (lo, hi) = door.bbox();
    let x = if 0.5 * (lo.x + hi.x) > 0.0 { lo.x + 0.03 } else { hi.x - 0.03 };
    let y = lo.y + 0.4 * (hi.y - lo.y);
    let (v, t) = tube(DVec3::new(x, y + 0.05, hi.z - 0.04), DVec3::new(x, y - 0.05, lo.z + 0.04), DOOR_BEAM.0);
    sheet(&format!("{name}_beam"), &v, &t, DOOR_BEAM.1, Grade::Boron, 0.0)
}

/// A member's gauge on the back-end route where the reference cars' is not the design's
/// (its kind, or what its name starts with; m; §30.7). The design draws both at 1.2 mm.
/// - The upper rail (the member from the hinge pillar forward over the wheel): 1.4 to 1.5 mm
///   in the converted cars. At 1.2 mm its closed cell crushes at 26 kN, under the 30 kN a
///   section needs to be a member of the reduced car, and the nose's upper load path was the
///   apron's sheet alone.
/// - The floor longitudinal (the rail's run under the floor): 1.6 to 2.0 mm. At 1.2 mm its
///   cell is 29 kN, so the reduced rail ended at the toe board with no beam along its
///   extension: nearly all the steel crossing the dash plane (498 of 506 kN) had no beam
///   standing for it.
const GAUGE: [(&str, f64); 2] = [("upper_rail", 1.5e-3), ("floor_longitudinal", 1.7e-3)];

/// A member's gauge as written: [`GAUGE`]'s where it names the kind (`GEN_FE_GAUGES=design`
/// keeps the design's, to measure the rule), times `GEN_FE_GAUGE=upper_rail=2,front_rail=0.8`
/// (a member kind's gauge times a factor, to measure what a rule would do before it is
/// written; never a car's tuning).
fn gauge(m: &Member) -> f64 {
    let design = std::env::var("GEN_FE_GAUGES").is_ok_and(|v| v == "design");
    let is = |k: &str| m.kind == k || m.name.starts_with(k);
    let g = GAUGE.iter().find(|g| is(g.0) && !design).map_or(m.gauge, |g| g.1);
    g * std::env::var("GEN_FE_GAUGE").ok().and_then(|v| v.split(',').filter_map(|kv| kv.split_once('=')).find(|(k, _)| is(k)).and_then(|(_, f)| f.parse().ok())).unwrap_or(1.0)
}

/// The most a pipe's or a shaft's wall is (m; §30.8). The converted cars' exhaust pipes are
/// 1.5 to 1.7 mm; from its mass over its tube's area the sedan's exhaust was 2.9 mm. The rest
/// of the mass rides on the pipe. (Measured: this alone leaves the reduced sedan as it was;
/// its sideways drift at 80 km/h came from the pipe's join to the engine, `joins`' flex
/// rule.) `GEN_FE_PIPE=mass` writes the gauge from the mass (to measure the rule).
const PIPE_GAUGE: f64 = 1.6e-3;

/// A mechanical part: a sheet when it is a steel member (bumper beam, subframe: its gauge
/// from its mass over its solid's faces), else a block of its mass.
fn mech_part(p: &MechPart, extra: &[&Mesh]) -> Option<Part> {
    let mut v = p.mesh.v.clone();
    let mut t = p.mesh.triangles();
    for m in extra {
        let o = v.len() as u32;
        v.extend(m.v.iter().copied());
        t.extend(m.triangles().iter().map(|t| t.map(|i| i + o)));
    }
    let mass = p.mass();
    // `GEN_FE_SKIP=exhaust,...`: left out, to measure what a part does (never a car's tuning).
    let skipped = std::env::var("GEN_FE_SKIP").is_ok_and(|v| v.split(',').any(|n| n == p.name));
    if t.is_empty() || mass <= 0.0 || skipped {
        return None;
    }
    let (v, t) = compact(&v, &t);
    if p.name.starts_with("impact_beam") || p.name.starts_with("subframe") {
        let gauge = (mass / (area(&v, &t) * RHO_STEEL)).clamp(1.0e-3, 4.0e-3);
        let grade = if p.name.starts_with("impact_beam") { Grade::Dp600 } else { Grade::Hsla };
        let steel_kg = area(&v, &t) * gauge * RHO_STEEL;
        return Some(Part { name: p.name.clone(), kind: "shell", material: steel(grade), thickness: Some(gauge), mass: steel_kg, added: (mass - steel_kg).max(0.0), v, t });
    }
    // A pipe or a shaft (its length eight times its other extents' mean: an exhaust line, a
    // propeller shaft) is a thin steel tube on its hangers, which bends; written as a block
    // it is one rigid bar the length of the cabin, a hand above the road.
    let (lo, hi) = v.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    let mut e = (hi - lo).to_array();
    e.sort_by(|a, b| b.total_cmp(a));
    if e[0] > 8.0 * 0.5 * (e[1] + e[2]) {
        // Its wall is a pipe's ([`PIPE_GAUGE`] at most): the rest of its mass is what hangs on
        // it (an exhaust's silencers and converter), which rides and carries nothing.
        let pipe = if std::env::var("GEN_FE_PIPE").is_ok_and(|v| v == "mass") { 4.0e-3 } else { PIPE_GAUGE };
        let gauge = (mass / (area(&v, &t) * RHO_STEEL)).clamp(1.0e-3, pipe);
        let steel_kg = area(&v, &t) * gauge * RHO_STEEL;
        return Some(Part { name: p.name.clone(), kind: "shell", material: steel(Grade::Mild), thickness: Some(gauge), mass: steel_kg, added: (mass - steel_kg).max(0.0), v, t });
    }
    // A seat is foam on a tube frame under a cover: no part of it is a block. A converted
    // car's seat is a dozen parts of 2 to 8 kg that ride on the floor as mass; written as one
    // block the reduction made a rigid box 0.87 m tall on the tunnel's nodes, and a door
    // pushed in by a pole levered the tunnel down through it (§30.10).
    if p.name.starts_with("seat") && std::env::var("GEN_FE_SEATS").is_ok_and(|v| v == "1" || p.name.starts_with(v.as_str())) {
        return Some(Part { name: p.name.clone(), kind: "shell", material: json!({ "model": "FOAM", "density": 60.0, "e_pa": 1.0e5 }), thickness: Some(2.0e-3), mass, added: 0.0, v, t });
    }
    Some(Part { name: p.name.clone(), kind: "solid", material: json!({ "model": "RIGID", "density": 7000.0, "e_pa": 2.0e11 }), thickness: None, mass, added: 0.0, v, t })
}

/// The design `name` (its parameters `params`, JSON) as a summary in `dir`: `model.json`,
/// `nodes.f32`, `tris.u32` (format 1). Returns notes on what was written.
pub fn write(name: &str, params: &str, dir: &std::path::Path) -> Result<Vec<String>, String> {
    let d = engine_vehiclegen::design_from_json(name, &back_end_params(params)?)?;
    let opts = engine_vehiclegen::BuildOpts { posed: false, ..Default::default() };
    let (b, _) = engine_vehiclegen::build_with_body(d.as_ref(), opts);
    let rp = engine_vehiclegen::export::render_parts(&b.parts);
    let spec = engine_vehiclegen::assemble::rig_spec_with(d.as_ref(), &rp).ok_or_else(|| format!("design {name} has no rig spec"))?;
    let st = spec.structure.as_deref().ok_or_else(|| format!("design {name} defines no body-in-white"))?;
    let ph = &spec.physics;
    let mut notes = Vec::new();
    let mut parts = body_parts(st, b.parts.get("body_shell").ok_or("no body_shell part")?);
    // each root is part of its rail's own sheet: one member from the nose to the floor
    for r in rail_roots(&parts) {
        let side = &r.name[r.name.len() - 2..];
        let rail = parts.iter_mut().find(|p| p.name == format!("front_rail{side}")).ok_or("no front rail")?;
        let o = rail.v.len() as u32;
        rail.v.extend(r.v.iter().copied());
        rail.t.extend(r.t.iter().map(|t| t.map(|i| i + o)));
        rail.mass += r.mass;
    }
    rail_root_gauge(&mut parts);
    let ring = side_ring(&parts);
    parts.extend(ring);
    let heel = heel_kick(&parts);
    parts.extend(heel);
    floor_members_on(&mut parts);
    let cells = roof_cross_members(&parts);
    parts.extend(cells);
    let saddles = tunnel_saddles(&parts);
    parts.extend(saddles);
    if !std::env::var("GEN_FE_PANE_FRAME").is_ok_and(|v| v == "0") {
        parts.extend(["glass_windshield", "glass_rear"].iter().filter_map(|n| pane_frame(n, b.parts.get(n)?)));
    }
    let body_count = parts.len();
    let mech_names: Vec<&str> = spec.mechanical.iter().flat_map(|p| std::iter::once(p.name.as_str()).chain(p.meshes.iter().map(String::as_str))).collect();
    for (pn, mesh) in &b.parts.0 {
        if pn == "body_shell" || pn.starts_with("structure_") || mech_names.contains(&pn.as_str()) || mesh.v.is_empty() {
            continue;
        }
        let tris = mesh.triangles();
        // (a door's trim card is plastic on the door, not a second door)
        if let Some((gauge, grade, depth)) = panel(pn) {
            let mesh = &deepened(mesh, depth);
            let whole = f64::from(match pn.as_str() {
                n if n.starts_with("door_F") => ph.door_f,
                n if n.starts_with("door_R") => ph.door_r,
                n if n.starts_with("fender_") => ph.fender,
                "hood" => ph.hood,
                _ => ph.decklid,
            });
            // (one skin: the outer face; a slab with no face marked keeps all of it)
            let one: Vec<[u32; 3]> = tris.iter().filter(|t| t.iter().all(|&i| mesh.surf_of(i as usize) == Surf::Outer)).copied().collect();
            let single = depth <= 0.0 && !one.is_empty() && !std::env::var("GEN_FE_PANEL").is_ok_and(|v| v == "old");
            let mut p = sheet(pn, &mesh.v, if single { &one } else { &tris }, gauge, grade, 0.0);
            let mut left = whole - p.mass;
            if pn.starts_with("door_") {
                let beam = door_beam(pn, mesh);
                left -= beam.mass;
                parts.push(beam);
            }
            p.added = left.max(0.0);
            parts.push(p);
        } else if pn.contains("glass") || pn.contains("windshield") || pn.contains("window") {
            let (v, t) = compact(&mesh.v, &tris);
            // (a pane's solid is both faces of its slab: half their area is its sheet)
            let mass = 0.5 * area(&v, &t) * 4.5e-3 * 2500.0;
            parts.push(Part { name: pn.clone(), kind: "shell", material: json!({ "model": "ELASTIC_GLASS", "density": 2500.0, "e_pa": 7.0e10 }), thickness: Some(4.5e-3), mass, added: 0.0, v, t });
        } else {
            // covers, lamps, trim: plastic sheet (not steel: it rides as mass and paint)
            let (v, t) = compact(&mesh.v, &tris);
            let whole = f64::from(if pn == "bumper_front" { ph.bumper_f } else if pn == "bumper_rear" { ph.bumper_r } else { 0.0 });
            let mass = if whole > 0.0 { whole } else { 0.5 * area(&v, &t) * 3.0e-3 * 1000.0 };
            parts.push(Part { name: pn.clone(), kind: "shell", material: json!({ "model": "PLASTIC", "density": 1000.0, "e_pa": 1.5e9, "yield_pa": 2.5e7 }), thickness: Some(3.0e-3), mass, added: 0.0, v, t });
        }
    }
    let mut skipped = 0.0;
    for p in spec.mechanical.iter() {
        let extra: Vec<&Mesh> = p.meshes.iter().filter_map(|m| b.parts.get(m)).collect();
        match mech_part(p, &extra) {
            Some(part) => match seat_frame(&part) {
                Some(two) => parts.extend(two),
                None => parts.push(part),
            },
            None => skipped += p.mass(),
        }
    }
    if skipped > 0.0 {
        notes.push(format!("{skipped:.1} kg of mechanical parts have no solid and are not written"));
    }
    for p in &mut parts {
        p.t = refine(&mut p.v, std::mem::take(&mut p.t));
    }
    let (joins, bushes) = joins(&parts, body_count, &b.markers, &spec.mechanical, st);
    parts.extend(bushes.iter().enumerate().map(|(k, p)| {
        let mut b = bush(k, *p);
        b.t = refine(&mut b.v, std::mem::take(&mut b.t));
        b
    }));
    let files = files(name, &parts, &joins, &spec)?;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for (f, bytes) in files {
        std::fs::write(dir.join(f), bytes).map_err(|e| format!("{}: {e}", dir.join(f).display()))?;
    }
    // The design's own drawing, for the reduction to bind to its nodes (`fe_convert --visual`:
    // `visual/visual.json` names each mesh's group once the reduction has made them,
    // tools/fe-import/gen_visual.py).
    let glb = engine_vehiclegen::export::glb(&rp, &b.markers, b.paint, b.metallic, b.roughness);
    std::fs::create_dir_all(dir.join("visual")).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("visual").join(format!("{name}.glb")), glb).map_err(|e| e.to_string())?;
    notes.push(format!("{} parts ({body_count} of the body-in-white), {} joins", parts.len(), joins.len()));
    Ok(notes)
}

/// Where a hood hinge's arm is bolted to the hood, ahead of its pivot (m; lessons §30.9). A
/// hood's hinge is a bracket on the body at the cowl with an arm that runs forward under the
/// hood's side edge and is bolted to it twice. The converted cars' hinges hold a hood at its
/// rear corner and at a point on its side edge 0.16 to 0.28 m ahead (0.15 to 0.42 of its length), and the middle of its
/// rear edge is free: in a 56 km/h wall their hoods fold and the rear edge rises 94 to
/// 234 mm. Written at the pivot alone, the reduction held the sedan's hood at four points
/// along its rear edge (the corners and a third of the way in): the edge stayed down (-9 mm)
/// and the hood shortened in its own plane without a fold. With the arm the reduction holds
/// it at 0.18 and 0.43 of its length along its side edge. Its crash is not yet measured
/// (§30.9): off unless `GEN_FE_HOOD_ARM=1` (or two distances, `0.15,0.30`).
const HOOD_ARM: [f64; 2] = [0.15, 0.30];

/// Welds of the body-in-white (every member to the first), a closure's hinges and latch and
/// a bolted part's bolts at the design's markers, a mechanical part's mounts at the nodes
/// they reach.
fn joins(parts: &[Part], body_count: usize, markers: &[engine_vehiclegen::export::Marker], mech: &[MechPart], st: &Structure) -> (Vec<Value>, Vec<DVec3>) {
    let id = |n: &str| parts.iter().position(|p| p.name == n).map(|i| i as i64 + 1);
    let pt = |p: DVec3| json!([p.x, p.y, p.z]);
    let mut out: Vec<Value> = (1..body_count).map(|i| json!({ "a": 1, "b": i as i64 + 1, "kind": "spotweld", "count": 20 })).collect();
    for p in parts {
        if let Some(door) = p.name.strip_suffix("_beam") {
            out.push(json!({ "a": id(door), "b": id(&p.name), "kind": "spotweld", "count": 8 }));
        }
    }
    // a seat's back and foam ride on the body (joined to the frame's block they would be the
    // block's own, and the block the seat's whole height again)
    for p in parts {
        if let Some(b) = p.name.strip_suffix("_back").filter(|n| n.starts_with("seat")).and_then(|_| id(&p.name)) {
            out.push(json!({ "a": 1, "b": b, "kind": "tied_contact", "count": 4 }));
        }
    }
    // What is fastened to a door is the door's (its glass in its channel, its trim card, its
    // handle, a front door's mirror): without the join the reduction hosts each on the
    // nearest group, which is the body (its box holds the whole car), and the body's skin
    // then runs over the door.
    for p in parts {
        let corner = p.name.rsplit_once('_').map(|(_, c)| c).unwrap_or("");
        let door = match p.name.as_str() {
            n if n.starts_with("glass_door_") || n.starts_with("door_trim_") || n.starts_with("handle_") => format!("door_{corner}"),
            "mirror_L" | "mirror_R" => format!("door_F{corner}"),
            _ => continue,
        };
        if let (Some(a), Some(b)) = (id(&door), id(&p.name)) {
            out.push(json!({ "a": a, "b": b, "kind": "tied_contact", "count": 4 }));
        }
    }
    // markers: hinge_<part>_..., latch_<part>..., bolt_<part>_k
    let mut by: HashMap<(i64, &str), Vec<Value>> = HashMap::new();
    for m in markers {
        let Some((what, rest)) = m.name.split_once('_') else { continue };
        let kind = match what {
            "hinge" => "joint",
            "latch" => "extra_nodes",
            "bolt" => "rigid_body",
            _ => continue,
        };
        let rest = rest.replace("trunk", "trunk_lid").replace("trunk_lid_lid", "trunk_lid");
        if let Some(i) = parts.iter().enumerate().filter(|(_, p)| rest.starts_with(p.name.as_str())).max_by_key(|(_, p)| p.name.len()).map(|(i, _)| i as i64 + 1) {
            // a hood's hinge holds it by its arm's two bolts, ahead of the pivot ([`HOOD_ARM`])
            if what == "hinge" && parts[i as usize - 1].name == "hood" && std::env::var("GEN_FE_HOOD_ARM").is_ok_and(|v| v != "0") {
                let arm: Vec<f64> = std::env::var("GEN_FE_HOOD_ARM").ok().filter(|v| v.contains(',')).map_or(HOOD_ARM.to_vec(), |v| v.split(',').filter_map(|x| x.parse().ok()).collect());
                by.entry((i, kind)).or_default().extend(arm.iter().map(|d| pt(m.pos + DVec3::Z * *d)));
                continue;
            }
            by.entry((i, kind)).or_default().push(pt(m.pos));
        }
    }
    // A bumper cover is held where it wraps, not only on its beam: a clip at each end at the
    // wheel arch and one a side on its top edge, with its four bolts eight fastenings (the
    // converted cars' covers: seven to eight). The top clip stands where it is farthest from
    // the bolts (under a lamp on a tall front cover, beside the plate on a low rear one): two
    // fastenings a hand apart are one.
    for (i, p) in parts.iter().enumerate().filter(|(_, p)| p.name == "bumper_front" || p.name == "bumper_rear") {
        let bolts: Vec<DVec3> = markers.iter().filter(|m| m.name.starts_with(&format!("bolt_{}_", p.name))).map(|m| m.pos).collect();
        let clear = |v: &DVec3| bolts.iter().map(|b| b.distance(*v)).fold(f64::MAX, f64::min);
        let half = p.v.iter().fold(0.0f64, |m, v| m.max(v.x.abs()));
        for sg in [-1.0, 1.0] {
            let end = p.v.iter().filter(|v| sg * v.x > 0.95 * half).min_by(|a, b| (a.z.abs() - 0.5 * a.y).total_cmp(&(b.z.abs() - 0.5 * b.y))).copied();
            let top = [0.6, 0.15].iter().filter_map(|f| p.v.iter().filter(|v| (sg * v.x - f * half).abs() < 0.08).max_by(|a, b| a.y.total_cmp(&b.y)).copied()).max_by(|a, b| clear(a).total_cmp(&clear(b)));
            for v in [end, top].into_iter().flatten() {
                by.entry((i as i64 + 1, "rigid_body")).or_default().push(pt(v));
            }
        }
    }
    // A lamp and the grille sit in the bumper cover's openings and go with it; a tail lamp and
    // a wiper are the body's (the converted cars' lamps: carried by the front cover, by the
    // body at the rear). Unjoined, each is mass on the nearest node and its drawing does not
    // move with what holds it.
    for (i, p) in parts.iter().enumerate() {
        let host = match p.name.as_str() {
            n if n.starts_with("headlight_") || n == "grille" => id("bumper_front"),
            n if n.starts_with("taillight_") || n.starts_with("wiper_") => Some(1),
            // The bonded panes (windscreen, rear window, quarter lights) are glued to the body
            // all round and are the body's (§30.7): left joined to nothing, their 27 kg rode on
            // the body's nodes while the model counted them outside it (M2 off by 1.7 points).
            // `GEN_FE_GLASS=apart` writes them unjoined (to measure the rule).
            "glass_windshield" | "glass_rear" | "glass_quarter_L" | "glass_quarter_R" if !std::env::var("GEN_FE_GLASS").is_ok_and(|v| v == "apart") => Some(1),
            _ => continue,
        };
        if let Some(a) = host {
            out.push(json!({ "a": a, "b": i as i64 + 1, "kind": "tied_contact", "count": 4 }));
        }
    }
    let mut keys: Vec<_> = by.keys().copied().collect();
    keys.sort();
    for k in keys {
        let mut j = json!({ "a": 1, "b": k.0, "kind": k.1, "count": by[&k].len(), "points_m": by[&k] });
        if k.1 == "joint" {
            j["joint"] = json!({ "type": "revolute" });
        }
        out.push(j);
    }
    // mounts: to a shell node (the body) or to another part's node
    let mut bushes: Vec<DVec3> = Vec::new();
    let mut owner: HashMap<&str, (i64, DVec3)> = st.nodes.iter().map(|n| (n.name.as_str(), (1, n.pos))).collect();
    for p in mech {
        if let Some(i) = id(&p.name) {
            owner.extend(p.nodes.iter().map(|n| (n.name.as_str(), (i, n.pos))));
        }
    }
    // the mechanical parts with a mount on the body-in-white itself
    let hung: Vec<i64> = mech.iter().filter(|p| p.mounts.iter().flat_map(|m| &m.to).any(|n| owner.get(n.as_str()).is_some_and(|o| (o.0 as usize) <= body_count))).filter_map(|p| id(&p.name)).collect();
    for p in mech {
        let Some(a) = id(&p.name) else { continue };
        let mut to: HashMap<i64, Vec<Value>> = HashMap::new();
        let mut at: HashMap<i64, Vec<DVec3>> = HashMap::new();
        for m in &p.mounts {
            for n in &m.to {
                if let Some(&(b, pos)) = owner.get(n.as_str()) {
                    // A block hangs on the body or on a steel member (a subframe). Two blocks
                    // fastened to each other are one rigid unit to the reduction, and only
                    // the engine and its transmission are (an exhaust on its hangers, a
                    // radiator on its support are not part of the engine block).
                    let blocks = parts[b as usize - 1].kind == "solid" && parts[a as usize - 1].kind == "solid";
                    let unit = [p.name.as_str(), parts[b as usize - 1].name.as_str()].iter().all(|n| *n == "engine" || *n == "transmission");
                    // A pipe meets a block through a flexible joint (an exhaust's, behind the
                    // manifold; §30.8), which carries no load: not a fastening. Written as one,
                    // the pipe's body nodes were bolted to the engine at an engine mount's
                    // strength on the pipe's side of the car alone, and the 80 km/h wall pushed
                    // the car 0.16 m sideways. (`GEN_FE_FLEX=0` writes the fastening.)
                    // (a pipe: a sheet part hung on the body by its own hangers; a shaft between
                    // two blocks is held by them alone and stays fastened)
                    let pipe_of = |i: i64| { let q = &parts[i as usize - 1]; q.kind == "shell" && hung.contains(&i) && !q.name.starts_with("impact_beam") && !q.name.starts_with("subframe") };
                    let solid = |i: i64| parts[i as usize - 1].kind == "solid";
                    let flex = (pipe_of(a) && solid(b) || pipe_of(b) && solid(a)) && !std::env::var("GEN_FE_FLEX").is_ok_and(|v| v == "0");
                    if b != a && (!blocks || unit) && !flex {
                        to.entry(b).or_default().push(pt(pos));
                        at.entry(b).or_default().push(pos);
                    }
                }
            }
        }
        let mut bs: Vec<_> = to.keys().copied().collect();
        bs.sort();
        for b in bs {
            // A block on a steel member sits on rubber mounts (an engine on its subframe). The
            // finite-element decks write each mount as its own small parts (bracket, rubber),
            // so block and member are never joined directly; joined directly, the reduction
            // takes them for one rigid unit, and the engine, its gearbox, the subframe and the
            // rack become one block the length of the nose. Each mount: a rubber bush of its
            // own, fastened to the block and to the member.
            let sprung = parts[a as usize - 1].kind == "solid" && b != 1 && parts[b as usize - 1].kind == "shell";
            // A gearbox behind its engine (a longitudinal drive line) reaches through the dash
            // plane into the tunnel. One rigid block with the engine, the pair is a box as wide
            // as the engine and as long as both, standing through the firewall, which cannot
            // move back in a crash; a gearbox beside its engine (transverse) is one compact
            // block with it, as the converted cars' are. In line: two blocks, bolted through
            // the bell housing, written like a mount.
            let zr = |i: i64| parts[i as usize - 1].v.iter().fold((f64::MAX, f64::MIN), |(lo, hi), v| (lo.min(v.z), hi.max(v.z)));
            let ((alo, ahi), (blo, bhi)) = (zr(a), zr(b));
            let in_line = parts[a as usize - 1].kind == "solid" && parts[b as usize - 1].kind == "solid" && (0.5 * (alo + ahi) < blo || 0.5 * (alo + ahi) > bhi);
            if sprung || in_line {
                for (p, pos) in to[&b].iter().zip(&at[&b]) {
                    let bush = (parts.len() + bushes.len()) as i64 + 1;
                    bushes.push(*pos);
                    out.push(json!({ "a": a, "b": bush, "kind": "extra_nodes", "count": 1, "points_m": [p] }));
                    out.push(json!({ "a": bush, "b": b, "kind": "extra_nodes", "count": 1, "points_m": [p] }));
                }
            } else {
                out.push(json!({ "a": a, "b": b, "kind": "extra_nodes", "count": to[&b].len(), "points_m": to[&b] }));
            }
        }
    }
    (out, bushes)
}

/// A mount's rubber bush at `p`: a 40 mm block of 0.3 kg.
fn bush(k: usize, p: DVec3) -> Part {
    let h = 0.02;
    let v: Vec<DVec3> = (0..8).map(|i| p + DVec3::new(if i & 1 == 0 { -h } else { h }, if i & 2 == 0 { -h } else { h }, if i & 4 == 0 { -h } else { h })).collect();
    let t = vec![[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]];
    Part { name: format!("mount_bush_{k}"), kind: "solid", material: json!({ "model": "ELASTIC", "density": 1100.0, "e_pa": 1.0e7 }), thickness: None, mass: 0.3, added: 0.0, v, t }
}

/// The three files' bytes: each node's mass its part's, shared by the area of its triangles.
fn files(name: &str, parts: &[Part], joins: &[Value], spec: &engine_vehiclegen::RigSpec) -> Result<Vec<(&'static str, Vec<u8>)>, String> {
    let (mut nodes, mut tris, mut list) = (Vec::<u8>::new(), Vec::<u8>::new(), Vec::new());
    let (mut n0, mut t0) = (0usize, 0usize);
    let (mut m_all, mut first, mut pts) = (0.0f64, DVec3::ZERO, Vec::new());
    let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
    for (i, p) in parts.iter().enumerate() {
        let mut w = vec![0.0f64; p.v.len()];
        for t in &p.t {
            let a = 0.5 * (p.v[t[1] as usize] - p.v[t[0] as usize]).cross(p.v[t[2] as usize] - p.v[t[0] as usize]).length();
            t.iter().for_each(|&k| w[k as usize] += a / 3.0);
        }
        let total: f64 = w.iter().sum();
        let whole = p.mass + p.added;
        let (mut plo, mut phi, mut c) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN), DVec3::ZERO);
        let mut written = 0.0f64;
        for (v, a) in p.v.iter().zip(&w) {
            let m = (whole * a / total.max(1e-12)) as f32;
            for x in [v.x as f32, v.y as f32, v.z as f32, m] {
                nodes.extend(x.to_le_bytes());
            }
            written += f64::from(m);
            (plo, phi, c) = (plo.min(*v), phi.max(*v), c + *v * f64::from(m));
            pts.push((*v, f64::from(m)));
        }
        for t in &p.t {
            t.iter().for_each(|&k| tris.extend((k + n0 as u32).to_le_bytes()));
        }
        (m_all, first, lo, hi) = (m_all + written, first + c, lo.min(plo), hi.max(phi));
        let c = c / written.max(1e-12);
        list.push(json!({
            "id": i as i64 + 1, "name": p.name, "kind": p.kind, "material": p.material, "thickness_m": p.thickness,
            "mass_kg": p.mass.min(written), "added_mass_kg": (written - p.mass).max(0.0),
            "centroid_m": [c.x, c.y, c.z], "box_lo_m": [plo.x, plo.y, plo.z], "box_hi_m": [phi.x, phi.y, phi.z], "area_m2": total,
            "node_start": n0, "node_count": p.v.len(), "tri_start": t0, "tri_count": p.t.len(),
        }));
        (n0, t0) = (n0 + p.v.len(), t0 + p.t.len());
    }
    let cg = first / m_all;
    let mut i = [0.0f64; 6];
    for (p, m) in &pts {
        let r = *p - cg;
        i[0] += m * (r.y * r.y + r.z * r.z);
        i[1] += m * (r.x * r.x + r.z * r.z);
        i[2] += m * (r.x * r.x + r.y * r.y);
        i[3] -= m * r.x * r.y;
        i[4] -= m * r.x * r.z;
        i[5] -= m * r.y * r.z;
    }
    let rear = spec.rear_wheel;
    let axle = |z: f64, y: f64, r: f64| json!({ "z_m": z, "track_m": spec.track, "wheel_centres_m": [[0.5 * spec.track, y, z], [-0.5 * spec.track, y, z]], "tyre_radius_m": r, "how": "the design's rig spec" });
    let model = json!({
        "format": 1, "name": name,
        "mass": { "total_kg": m_all, "cg_m": [cg.x, cg.y, cg.z], "inertia_kgm2": { "xx": i[0], "yy": i[1], "zz": i[2], "xy": i[3], "xz": i[4], "yz": i[5] } },
        "axles": [axle(spec.axle_f, spec.wheel_y, 0.5 * spec.tyre_d), axle(spec.axle_r, rear.map_or(spec.wheel_y, |w| w.wheel_y), 0.5 * rear.map_or(spec.tyre_d, |w| w.tyre_d))],
        "wheelbase_m": spec.wheelbase, "length_m": hi.z - lo.z, "width_m": hi.x - lo.x, "height_m": hi.y,
        "parts": list, "joins": joins,
        "notes": ["written from a generated design (gen2::fe_summary), not read from a finite-element deck"],
    });
    Ok(vec![("model.json", serde_json::to_vec_pretty(&model).map_err(|e| e.to_string())?), ("nodes.f32", nodes), ("tris.u32", tris)])
}
