//! A whole kit assembly (`engine_vehiclegen::kit::asm`) written as a neutral summary: its
//! pieces as parts (the welded body first), its fastenings as joins at the places the
//! assembly resolved, its named points, its axles. No design is read.

use super::kit_stage::{files, Wheels};
use super::{refine, Part};
use engine_vehiclegen::kit::asm::{Piece, Role};
use engine_vehiclegen::kit::shape::Tri;
use engine_vehiclegen::kit::wholes::Whole;
use engine_vehiclegen::kit::{JoinKind, Material};
use serde_json::{json, Value};

/// Only the unchanged fit has been checked with these stampings and mount locations.
pub(crate) fn stock_midsize(name: &str, params: &str) -> bool {
    name == "kit_midsize"
        && (params.trim().is_empty()
            || matches!(serde_json::from_str::<Value>(params), Ok(Value::Object(o)) if o.is_empty()))
}

fn as_part(p: &Piece) -> Part {
    let (mut v, t) = p.mesh.clone();
    if p.role == Role::Block {
        let t = refine(&mut v, t);
        return Part { name: p.name.clone(), kind: "solid", material: json!({ "model": "RIGID", "density": 7000.0, "e_pa": 2.0e11 }), thickness: None, mass: p.mass, added: 0.0, v, t };
    }
    let material = match p.material {
        Material::Steel(g) => super::steel(g),
        Material::Metal { density, e_pa, yield_pa, flow_pa } => json!({ "model": "PIECEWISE_LINEAR_PLASTICITY", "density": density, "e_pa": e_pa, "yield_pa": yield_pa, "flow_pa": flow_pa }),
        Material::Glass => json!({ "model": "ELASTIC_GLASS", "density": 2500.0, "e_pa": 7.0e10 }),
        Material::Plastic => json!({ "model": "PLASTIC", "density": 1000.0, "e_pa": 1.5e9, "yield_pa": 2.5e7 }),
    };
    let mass = p.own_mass();
    let t = refine(&mut v, t);
    Part { name: p.name.clone(), kind: "shell", material, thickness: Some(p.gauge), mass, added: p.mass, v, t }
}

pub(crate) fn write_assembly(w: &Whole, params: &str, dir: &std::path::Path) -> Result<(Vec<String>, Option<crate::glb::Glb>), String> {
    let a = (w.build)(params)?;
    let r = a.resolve().map_err(|e| format!("{}: {e}", w.name))?;
    if a.axles.len() < 2 {
        return Err(format!("{}: the back end needs two axles", w.name));
    }
    let order = [Role::Body, Role::Closure, Role::Bolted, Role::Block];
    let gear = a.running_gear();
    let parts: Vec<Part> = order.iter().flat_map(|role| a.pieces.iter().filter(move |p| p.role == *role)).chain(gear.iter()).map(as_part).collect();
    let id = |n: &str| parts.iter().position(|p| p.name == n).map(|i| i as i64 + 1).ok_or_else(|| format!("join: no part `{n}`"));
    let joins: Vec<Value> = r
        .joins
        .iter()
        .map(|j| {
            let pts: Vec<Value> = j.points.iter().map(|p| json!([p.x, p.y, p.z])).collect();
            let mut v = json!({ "a": id(&j.a)?, "b": id(&j.b)?, "kind": j.kind.summary_kind(), "count": pts.len(), "points_m": pts });
            if j.kind == JoinKind::Hinge {
                v["joint"] = json!({ "type": "revolute" });
            }
            Ok(v)
        })
        .collect::<Result<_, String>>()?;
    let mut z: Vec<f64> = a.axles.iter().map(|x| x.z).collect();
    z.sort_by(|p, q| q.total_cmp(p));
    let wheels = Wheels { axles: a.axles.iter().map(|x| (x.z, x.track, x.wheel_y, x.tyre_r)).collect(), wheelbase: z[0] - z[z.len() - 1], how: "the assembly's axles" };
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for (f, bytes) in files(w.name, &parts, &joins, &a.points, &wheels, &a.riding_at)? {
        std::fs::write(dir.join(f), bytes).map_err(|e| format!("{}: {e}", dir.join(f).display()))?;
    }
    // The section coordinates belong to the frozen shape. A replacement fit
    // can have different stations, so leave its supplied drawing intact.
    let frozen = stock_midsize(w.name, params);
    let openings = write_visual(w.name, &a, &gear, dir, frozen)?;
    let mass: Vec<String> = r.mass.iter().filter(|m| m.1 > 0).map(|(role, n, kg)| format!("{n} {role:?} {kg:.1} kg")).collect();
    let mut notes = a.notes.clone();
    notes.insert(0, format!("{} pieces ({}), {} joins with {} fasteners", parts.len(), mass.join(", "), joins.len(), r.joins.iter().map(|j| j.points.len()).sum::<usize>()));
    Ok((notes, openings))
}

/// The middle of the assembly's box: a painted panel's outside faces away from it.
fn middle(a: &engine_vehiclegen::kit::asm::Assembly) -> glam::DVec3 {
    let (mut lo, mut hi) = (glam::DVec3::splat(f64::MAX), glam::DVec3::splat(f64::MIN));
    for v in a.pieces.iter().flat_map(|p| p.mesh.0.iter()) {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }
    0.5 * (lo + hi)
}

/// A panel's triangles wound to face away from `mid`, the whole panel at once (its grid is
/// wound one way): flipped when its area-weighted normals point in more than out.
fn facing_out(m: &(Vec<glam::DVec3>, Vec<[u32; 3]>), mid: glam::DVec3) -> Vec<[u32; 3]> {
    let out: f64 = m.1.iter().map(|t| {
        let (a, b, c) = (m.0[t[0] as usize], m.0[t[1] as usize], m.0[t[2] as usize]);
        (b - a).cross(c - a).dot((a + b + c) / 3.0 - mid)
    }).sum();
    if out < 0.0 { m.1.iter().map(|t| [t[0], t[2], t[1]]).collect() } else { m.1.clone() }
}

/// A rim's share of its tyre's radius (a 16-17 inch wheel on a 0.32-0.34 m tyre), its hub
/// cap's, and how far out of the tyre's face each is drawn (m).
const RIM_SHARE: f64 = 0.62;
const CAP_SHARE: f64 = 0.2;
const RIM_OUT: f64 = 0.004;
const CAP_OUT: f64 = 0.010;

/// A drawn rim and hub cap for a wheel drawn as a closed cylinder about x (`prim::wheel_solid`):
/// two discs on the face away from the car's middle, facing out, sized from the solid's own box.
fn rim_of(w: &Tri) -> Option<Tri> {
    let (mut lo, mut hi) = (glam::DVec3::splat(f64::MAX), glam::DVec3::splat(f64::MIN));
    for v in &w.0 {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }
    let c = 0.5 * (lo + hi);
    let r = 0.5 * (hi.y - lo.y).min(hi.z - lo.z);
    if !(r > 0.0) || c.x == 0.0 {
        return None;
    }
    let s = c.x.signum();
    let face = if s > 0.0 { hi.x } else { lo.x };
    let (mut v, mut t): Tri = (Vec::new(), Vec::new());
    for (share, out) in [(RIM_SHARE, RIM_OUT), (CAP_SHARE, CAP_OUT)] {
        let k = 32;
        let o = v.len() as u32;
        v.push(glam::DVec3::new(face + s * out, c.y, c.z));
        for i in 0..k {
            let a = std::f64::consts::TAU * i as f64 / k as f64;
            v.push(glam::DVec3::new(face + s * out, c.y + share * r * a.sin(), c.z + share * r * a.cos()));
        }
        for i in 0..k as u32 {
            let (a, b) = (o + 1 + i, o + 1 + (i + 1) % k as u32);
            // wound so its normal points away from the car (+x on the left)
            t.push(if s > 0.0 { [o, b, a] } else { [o, a, b] });
        }
    }
    Some((v, t))
}

/// A wheel drawn as a closed cylinder about x (`prim::wheel_solid`) drawn instead as a tyre and
/// a five-spoke rim (`engine_vehiclegen::parts::tyre`, `rim_alloy`): the tyre's diameter and
/// width the solid's, the rim `RIM_SHARE` of the diameter and 0.85 of the width, its face away
/// from the car's middle. Drawing only.
fn wheel_of(w: &Tri) -> Option<(engine_vehiclegen::mesh::Mesh, engine_vehiclegen::mesh::Mesh)> {
    use engine_vehiclegen::parts;
    let (mut lo, mut hi) = (glam::DVec3::splat(f64::MAX), glam::DVec3::splat(f64::MIN));
    for v in &w.0 {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }
    let c = 0.5 * (lo + hi);
    let (d, width) = ((hi.y - lo.y).min(hi.z - lo.z), hi.x - lo.x);
    if !(d > 0.0 && width > 0.0) || c.x == 0.0 {
        return None;
    }
    let (rim_d, rim_w) = (RIM_SHARE * d, 0.85 * width);
    let mut tyre = parts::tyre(d, width, rim_d, rim_w, 96, 3);
    let mut rim = parts::rim_alloy(rim_d, rim_w, 72, 5);
    for m in [&mut tyre, &mut rim] {
        if c.x < 0.0 {
            m.mirror_x();
        }
        m.transform(None, c);
    }
    Some((tyre, rim))
}

/// The assembly's own drawing (every piece, the running gear's too) as `visual/<name>.glb`,
/// and `visual/looks.json`: how each is drawn (outer surface painted, panes glass, the
/// rest bare metal), which `tools/fe-import/gen_visual.py` reads before it guesses by name.
fn write_visual(name: &str, a: &engine_vehiclegen::kit::asm::Assembly, gear: &[Piece], dir: &std::path::Path, frozen: bool) -> Result<Option<crate::glb::Glb>, String> {
    use engine_vehiclegen::mesh::{Mat, Mesh};
    if engine_vehiclegen::kit::rally::kin::of(&a.name).is_some() {
        return write_drawing(name, &engine_vehiclegen::kit::rally::draw::drawing(&a.name)?, dir).map(|()| None);
    }
    let mut parts = Vec::new();
    let mut looks = serde_json::Map::new();
    // (a riding mass's box only carries its mass to the body round it: it stands for seats and
    // trim and is not drawn; drawn, it showed as grey cubes in the windows and the grille. A
    // cover's carried part, `kit::lumps` `{cover}_part_{k}`, is the same: a box over a foam
    // absorber's or a bracket's extent, behind the cover; drawn, it stood out of the bumpers as
    // white blocks. KIT_HIDE_BLOCKS=1, off by default: a lump's block is the same, a uniform box
    // with its group's mass spread, not its shape; a steering group's, rack to wheel, stood
    // through the hood as a grey slab. Its mount brackets are steel and stay drawn)
    let hide_blocks = std::env::var("KIT_HIDE_BLOCKS").as_deref() == Ok("1");
    let block = |n: &str| hide_blocks && n.starts_with("lump_") && !n.contains("_mount");
    // (a painted panel faces out of the car: a fitted grid's triangles may be wound either way,
    // and a page draws one side of a sheet; wound in, the paint was culled and the bare sheets
    // behind it showed dark. KIT_PAINT_OUTWARD=0 draws them as wound)
    let outward = std::env::var("KIT_PAINT_OUTWARD").as_deref() != Ok("0");
    let mid = middle(a);
    let rims = std::env::var("KIT_DRAW_RIMS").as_deref() != Ok("0");
    let wheels = std::env::var("KIT_DRAW_WHEELS").as_deref() != Ok("0");
    for p in a.pieces.iter().chain(gear).filter(|p| !p.name.starts_with("rides_") && !p.name.contains("_part_") && !block(&p.name)) {
        // (a fitted panel drawn finer than its physics grid: `kit::drawn`)
        let drawn = p.drawn.as_ref().unwrap_or(&p.mesh);
        if drawn.1.is_empty() {
            continue;
        }
        // (a wheel drawn as a tyre and a spoked rim, the generated cars' own parts sized from the
        // wheel's box: as a closed cylinder with a flat disc on its face it read as a plain grey
        // drum beside the reference's open wheel. KIT_DRAW_WHEELS=0 draws the cylinder and disc)
        if rims && wheels && p.name.starts_with("wheel_") {
            if let Some((tyre, rim)) = wheel_of(drawn) {
                looks.insert(p.name.clone(), json!("trim"));
                parts.push((p.name.clone(), tyre));
                let n = format!("rim_{}", &p.name["wheel_".len()..]);
                looks.insert(n.clone(), json!("trim"));
                parts.push((n, rim));
                continue;
            }
        }
        let mut m = Mesh::new();
        m.v = drawn.0.clone();
        let (mat, look) = if p.material == Material::Glass {
            (Mat::Glass, "glass")
        } else if p.outer {
            (Mat::Paint, "paint")
        } else if p.name.starts_with("wheel_") {
            (Mat::Rubber, "trim")
        } else if p.name.starts_with("parcel_shelf") {
            // (what is seen of it, under the rear glass, is the felt that lies on it)
            (Mat::InteriorFabric, "trim")
        } else {
            (Mat::MetalBare, "trim")
        };
        // (a lamp is an outer piece but not painted: drawn in the body's paint, the headlamps and
        // tail lamps read as holes in the car. Opaque lamp material, clear in front and red
        // behind as the generated cars' lenses (`designs::sedan` `lens_tint`); still bound as a
        // painted panel. KIT_DRAW_LAMPS=0 paints them)
        let lamp = look == "paint" && p.name.contains("lamp") && std::env::var("KIT_DRAW_LAMPS").as_deref() != Ok("0");
        let mat = if lamp { Mat::LampEmissive } else { mat };
        if lamp {
            m.tint(if p.name.starts_with("tail") { [0.78, 0.02, 0.02, 1.0] } else { [0.85, 0.86, 0.88, 1.0] });
        }
        if look == "paint" && outward {
            m.push_tris(&facing_out(drawn, mid), mat);
        } else {
            m.push_tris(&drawn.1, mat);
        }
        looks.insert(p.name.clone(), json!(look));
        parts.push((p.name.clone(), m));
        // (a wheel's rim and hub cap, metal, on its tyre's outer face: KIT_DRAW_RIMS=0 turns
        // it off; `rim_<corner>` turns with its raycast wheel, `tools/fe-import/gen_visual.py`)
        if rims && p.name.starts_with("wheel_") {
            if let Some(r) = rim_of(drawn) {
                let mut g = Mesh::new();
                g.v = r.0.clone();
                g.push_tris(&r.1, Mat::MetalBare);
                let n = format!("rim_{}", &p.name["wheel_".len()..]);
                looks.insert(n.clone(), json!("trim"));
                parts.push((n, g));
            }
        }
        // (a cover's grille and lamp inserts, dark: `kit::drawn_insert`; drawn with the cover's
        // nodes, `<piece>_grille`, `tools/fe-import/gen_visual.py`)
        if let Some(ins) = p.insert.as_ref().filter(|i| !i.1.is_empty()) {
            let mut g = Mesh::new();
            g.v = ins.0.clone();
            g.push_tris(&facing_out(ins, mid), Mat::Rubber);
            looks.insert(format!("{}_grille", p.name), json!("trim"));
            parts.push((format!("{}_grille", p.name), g));
        }
    }
    let detail = std::env::var("KIT_DRAW_DETAIL");
    let finished = frozen && std::env::var("KIT_COACHWORK").as_deref() != Ok("0") && detail.as_deref() != Ok("0");
    if finished || detail.as_deref() == Ok("1") {
        for (n, m) in engine_vehiclegen::kit::detail::trim(a) {
            let mut look = if n == "fuel_flap" || n.starts_with("handle_") { "paint" } else { "trim" };
            if n.starts_with("headlamp_") {
                look = "paint";
                if let Some(host) = n.strip_suffix("_projector") {
                    if let Some((_, lamp)) = parts.iter_mut().find(|(name, _)| name == host) {
                        lamp.set_mat(Mat::TrimBlack);
                    }
                }
            }
            looks.insert(n.clone(), json!(look));
            parts.push((n, m));
        }
    }
    // V5 assigns trigger beams by their distance to the fitted opening.
    // Preserve those samples before drawing a new pane, so a change to glass
    // tessellation cannot reroute a deform group. No extra mesh in the car.
    let openings = if finished {
        let panes = parts.iter().filter(|(n, _)| looks[n] == "glass").cloned().collect();
        let rp = engine_vehiclegen::export::render_parts(&engine_vehiclegen::uvpack::Parts(panes));
        let model = engine_vehiclegen::export::glb(&rp, &[], [0.0; 3], 0.0, 0.0);
        Some(crate::glb::read(&model)?)
    } else {
        None
    };
    if finished {
        engine_vehiclegen::kit::coachwork::finish(&mut parts);
        for (key, _) in &parts {
            let belt = key.starts_with("door_trim_bezel_") || key.starts_with("door_trim_seal_");
            looks.entry(key.clone()).or_insert(json!(if belt { "paint" } else { "trim" }));
        }
    }
    let rp = engine_vehiclegen::export::render_parts(&engine_vehiclegen::uvpack::Parts(parts));
    let (paint, roughness) = if finished { ([0.067, 0.19, 0.35], 0.27) } else { ([0.55, 0.57, 0.60], 0.35) };
    let glb = engine_vehiclegen::export::glb(&rp, &[], paint, 0.6, roughness);
    let vis = dir.join("visual");
    std::fs::create_dir_all(&vis).map_err(|e| e.to_string())?;
    std::fs::write(vis.join(format!("{name}.glb")), glb).map_err(|e| e.to_string())?;
    std::fs::write(vis.join("looks.json"), serde_json::to_vec_pretty(&Value::Object(looks)).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    Ok(openings)
}

/// A car that draws itself: `visual/<name>.glb` and `visual/looks.json` as its design has them.
fn write_drawing(name: &str, d: &engine_vehiclegen::kit::rally::draw::Drawing, dir: &std::path::Path) -> Result<(), String> {
    let vis = dir.join("visual");
    std::fs::create_dir_all(&vis).map_err(|e| e.to_string())?;
    let mut glb = crate::glb::read(&engine_vehiclegen::export::glb_of(&d.parts, &[], d.materials.clone()))?;
    // (as written, a mesh's materials share all its corners: here each has its own only)
    for p in glb.meshes.iter_mut().flat_map(|m| &mut m.prims) {
        let mut used = p.idx.clone();
        used.sort_unstable();
        used.dedup();
        let keep = |v: &[[f32; 3]]| -> Vec<[f32; 3]> { used.iter().filter_map(|&i| v.get(i as usize).copied()).collect() };
        (p.pos, p.nrm, p.col) = (keep(&p.pos), keep(&p.nrm), keep(&p.col));
        p.uv = vec![[0.0; 2]; p.pos.len()];
        p.idx.iter_mut().for_each(|i| *i = used.binary_search(i).expect("a corner in use") as u32);
    }
    std::fs::write(vis.join(format!("{name}.glb")), crate::glb::write(&glb)).map_err(|e| e.to_string())?;
    let looks: serde_json::Map<String, Value> = d.looks.iter().map(|(n, l)| (n.clone(), json!(l))).collect();
    std::fs::write(vis.join("looks.json"), serde_json::to_vec_pretty(&Value::Object(looks)).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rim_sits_on_the_outer_face_facing_out() {
        for side in [1.0, -1.0] {
            let w = engine_vehiclegen::kit::prim::wheel_solid(glam::DVec3::new(side * 0.8, 0.33, 1.4), 0.33, 0.22, 24);
            let (v, t) = rim_of(&w).unwrap();
            let face = side * 0.8 + side * 0.11;
            assert!(v.iter().all(|p| (p.x - face) * side > 0.0), "outside the tyre's outer face");
            assert!(v.iter().all(|p| ((p.y - 0.33).powi(2) + (p.z - 1.4).powi(2)).sqrt() <= RIM_SHARE * 0.33 + 1e-9));
            for k in t {
                let n = (v[k[1] as usize] - v[k[0] as usize]).cross(v[k[2] as usize] - v[k[0] as usize]);
                assert!(n.x * side > 0.0, "wound to face away from the car");
            }
        }
    }
}
