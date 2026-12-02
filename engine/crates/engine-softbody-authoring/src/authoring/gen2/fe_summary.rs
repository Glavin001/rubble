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
/// A closure's sheet: (name starts with, gauge m, grade, depth m). Outer panels of a steel
/// car are 0.65 to 0.75 mm drawing steel (the converted cars' doors, hoods and fenders: 0.65
/// to 0.8 mm, yield 150 to 220 MPa). The depth is from the outer panel to the inner: a
/// design draws a closure as a slab a few millimetres thick, and a real one is a box (a
/// door's inner panel stands 0.10 m inside its skin, a hood's and a lid's ribbed inner
/// 0.035 to 0.04 m), which is what its bending strength and its creases come from: a hood of
/// two walls 5 mm apart reduced to beams yielding at 0.4 kN where a converted hood's yield at
/// 1 kN, and lay flat in the wall. A fender is one skin (0: as drawn).
const PANEL: [(&str, f64, Grade, f64); 5] = [
    ("door_", 0.7e-3, Grade::Mild, 0.10),
    ("fender_", 0.7e-3, Grade::Mild, 0.0),
    ("hood", 0.7e-3, Grade::Mild, 0.035),
    ("trunk_lid", 0.7e-3, Grade::Mild, 0.04),
    ("tailgate", 0.7e-3, Grade::Mild, 0.04),
];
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
            let p = sheet(&m.name, &m.mesh.v, &m.mesh.triangles(), m.gauge, m.grade, 0.0);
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
            let p = sheet(&m.name, &shell.v, t, m.gauge, m.grade, 0.0);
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

/// A side door's intrusion beam (§30.2 rule 4): from the door's hinge edge to its latch edge
/// at 0.4 of its height, inside its inner panel.
fn door_beam(name: &str, door: &Mesh) -> Part {
    let (lo, hi) = door.bbox();
    let x = if 0.5 * (lo.x + hi.x) > 0.0 { lo.x + 0.03 } else { hi.x - 0.03 };
    let y = lo.y + 0.4 * (hi.y - lo.y);
    let (v, t) = tube(DVec3::new(x, y + 0.05, hi.z - 0.04), DVec3::new(x, y - 0.05, lo.z + 0.04), DOOR_BEAM.0);
    sheet(&format!("{name}_beam"), &v, &t, DOOR_BEAM.1, Grade::Boron, 0.0)
}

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
    if t.is_empty() || mass <= 0.0 {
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
        let gauge = (mass / (area(&v, &t) * RHO_STEEL)).clamp(1.0e-3, 4.0e-3);
        let steel_kg = area(&v, &t) * gauge * RHO_STEEL;
        return Some(Part { name: p.name.clone(), kind: "shell", material: steel(Grade::Mild), thickness: Some(gauge), mass: steel_kg, added: (mass - steel_kg).max(0.0), v, t });
    }
    Some(Part { name: p.name.clone(), kind: "solid", material: json!({ "model": "RIGID", "density": 7000.0, "e_pa": 2.0e11 }), thickness: None, mass, added: 0.0, v, t })
}

/// The design `name` (its parameters `params`, JSON) as a summary in `dir`: `model.json`,
/// `nodes.f32`, `tris.u32` (format 1). Returns notes on what was written.
pub fn write(name: &str, params: &str, dir: &std::path::Path) -> Result<Vec<String>, String> {
    let d = engine_vehiclegen::design_from_json(name, params)?;
    let opts = engine_vehiclegen::BuildOpts { posed: false, ..Default::default() };
    let (b, _) = engine_vehiclegen::build_with_body(d.as_ref(), opts);
    let rp = engine_vehiclegen::export::render_parts(&b.parts);
    let spec = engine_vehiclegen::assemble::rig_spec_with(d.as_ref(), &rp).ok_or_else(|| format!("design {name} has no rig spec"))?;
    let st = spec.structure.as_deref().ok_or_else(|| format!("design {name} defines no body-in-white"))?;
    let ph = &spec.physics;
    let mut notes = Vec::new();
    let mut parts = body_parts(st, b.parts.get("body_shell").ok_or("no body_shell part")?);
    let body_count = parts.len();
    let mech_names: Vec<&str> = spec.mechanical.iter().flat_map(|p| std::iter::once(p.name.as_str()).chain(p.meshes.iter().map(String::as_str))).collect();
    for (pn, mesh) in &b.parts.0 {
        if pn == "body_shell" || pn.starts_with("structure_") || mech_names.contains(&pn.as_str()) || mesh.v.is_empty() {
            continue;
        }
        let tris = mesh.triangles();
        // (a door's trim card is plastic on the door, not a second door)
        if let Some(&(_, gauge, grade, depth)) = PANEL.iter().find(|p| pn.starts_with(p.0) && !pn.contains("trim")) {
            let mesh = &deepened(mesh, depth);
            let whole = f64::from(match pn.as_str() {
                n if n.starts_with("door_F") => ph.door_f,
                n if n.starts_with("door_R") => ph.door_r,
                n if n.starts_with("fender_") => ph.fender,
                "hood" => ph.hood,
                _ => ph.decklid,
            });
            let mut p = sheet(pn, &mesh.v, &tris, gauge, grade, 0.0);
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
            Some(part) => parts.push(part),
            None => skipped += p.mass(),
        }
    }
    if skipped > 0.0 {
        notes.push(format!("{skipped:.1} kg of mechanical parts have no solid and are not written"));
    }
    for p in &mut parts {
        p.t = refine(&mut p.v, std::mem::take(&mut p.t));
    }
    let joins = joins(&parts, body_count, &b.markers, &spec.mechanical, st);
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

/// Welds of the body-in-white (every member to the first), a closure's hinges and latch and
/// a bolted part's bolts at the design's markers, a mechanical part's mounts at the nodes
/// they reach.
fn joins(parts: &[Part], body_count: usize, markers: &[engine_vehiclegen::export::Marker], mech: &[MechPart], st: &Structure) -> Vec<Value> {
    let id = |n: &str| parts.iter().position(|p| p.name == n).map(|i| i as i64 + 1);
    let pt = |p: DVec3| json!([p.x, p.y, p.z]);
    let mut out: Vec<Value> = (1..body_count).map(|i| json!({ "a": 1, "b": i as i64 + 1, "kind": "spotweld", "count": 20 })).collect();
    for p in parts {
        if let Some(door) = p.name.strip_suffix("_beam") {
            out.push(json!({ "a": id(door), "b": id(&p.name), "kind": "spotweld", "count": 8 }));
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
            by.entry((i, kind)).or_default().push(pt(m.pos));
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
    let mut owner: HashMap<&str, (i64, DVec3)> = st.nodes.iter().map(|n| (n.name.as_str(), (1, n.pos))).collect();
    for p in mech {
        if let Some(i) = id(&p.name) {
            owner.extend(p.nodes.iter().map(|n| (n.name.as_str(), (i, n.pos))));
        }
    }
    for p in mech {
        let Some(a) = id(&p.name) else { continue };
        let mut to: HashMap<i64, Vec<Value>> = HashMap::new();
        for m in &p.mounts {
            for n in &m.to {
                if let Some(&(b, pos)) = owner.get(n.as_str()) {
                    // A block hangs on the body or on a steel member (a subframe). Two blocks
                    // fastened to each other are one rigid unit to the reduction, and only
                    // the engine and its transmission are (an exhaust on its hangers, a
                    // radiator on its support are not part of the engine block).
                    let blocks = parts[b as usize - 1].kind == "solid" && parts[a as usize - 1].kind == "solid";
                    let unit = [p.name.as_str(), parts[b as usize - 1].name.as_str()].iter().all(|n| *n == "engine" || *n == "transmission");
                    if b != a && (!blocks || unit) {
                        to.entry(b).or_default().push(pt(pos));
                    }
                }
            }
        }
        let mut bs: Vec<_> = to.keys().copied().collect();
        bs.sort();
        for b in bs {
            out.push(json!({ "a": a, "b": b, "kind": "extra_nodes", "count": to[&b].len(), "points_m": to[&b] }));
        }
    }
    out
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
