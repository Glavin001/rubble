//! The kit's stage of the summary writer (`engine_vehiclegen::kit`): a kit vehicle's parts
//! built on its design's layout, set in the place of the design's own members they name, and
//! their joins and hard points written; and the summary's three files.
//!
//! A design that is not a kit vehicle, or a kit vehicle with no parts yet, passes through
//! untouched: its summary is byte for byte what the writer made before the kit.

use super::{steel, Part};
use engine_vehiclegen::kit::{self, Class, Ctx, HardPoint, Join, JoinKind, Layout, Material, Sheet, Vehicle};
use engine_vehiclegen::structure::Grade;
use glam::DVec3;
use serde_json::{json, Value};

/// A kit vehicle's parameters with the caller's laid over them (both JSON objects).
pub(super) fn params(base: &str, over: &str) -> String {
    let mut v: Value = serde_json::from_str(base).unwrap_or_else(|_| json!({}));
    if let (Some(o), Ok(Value::Object(more))) = (v.as_object_mut(), serde_json::from_str::<Value>(if over.trim().is_empty() { "{}" } else { over })) {
        o.extend(more);
    }
    v.to_string()
}

/// What the kit's parts add to a summary being written.
#[derive(Default)]
pub(super) struct Stage {
    /// closures and bolted parts: written after the body-in-white
    pub later: Vec<Part>,
    /// body steel added less the steel of the members replaced (kg)
    pub steel_kg: f64,
    pub hard_points: Vec<HardPoint>,
    joins: Vec<Join>,
    replaced: Vec<String>,
    /// a kit vehicle with parts: its mechanical parts hang on their real bolts
    on: bool,
}

impl Stage {
    /// Whether a kit part stands in the place of the design's part `name`.
    pub fn replaces(&self, name: &str) -> bool {
        self.replaced.iter().any(|r| r.strip_suffix('*').map_or(r == name, |pre| name.starts_with(pre)))
    }
    /// A mechanical part's fastenings to the body-in-white (part 1) cut to its real bolts
    /// (`kit::mech`); nothing for a design that is not a kit vehicle.
    pub fn bolt(&self, joins: &mut [Value], parts: &[Part]) {
        if !self.on {
            return;
        }
        for j in joins.iter_mut().filter(|j| j["kind"] == "extra_nodes") {
            let (a, b) = (j["a"].as_i64().unwrap_or(0), j["b"].as_i64().unwrap_or(0));
            let other = if b == 1 { a } else if a == 1 { b } else { continue };
            let Some(n) = parts.get(other as usize - 1).and_then(|p| kit::mech::bolts(&p.name)) else { continue };
            let Some(pts) = j["points_m"].as_array().cloned() else { continue };
            let at: Vec<DVec3> = pts.iter().filter_map(|p| Some(DVec3::new(p[0].as_f64()?, p[1].as_f64()?, p[2].as_f64()?))).collect();
            if at.len() != pts.len() {
                continue;
            }
            let keep: Vec<Value> = kit::mech::pick(&at, n).into_iter().map(|i| pts[i].clone()).collect();
            j["count"] = json!(keep.len());
            j["points_m"] = json!(keep);
        }
    }
    /// The kit's joins as the summary's, by the parts' places in `parts`.
    pub fn joins(&self, parts: &[Part]) -> Result<Vec<Value>, String> {
        let id = |n: &str| parts.iter().position(|p| p.name == n).map(|i| i as i64 + 1).ok_or_else(|| format!("join: no part `{n}`"));
        self.joins
            .iter()
            .map(|j| {
                let pts: Vec<Value> = j.points.iter().map(|p| json!([p.x, p.y, p.z])).collect();
                let mut v = json!({ "a": id(&j.a)?, "b": id(&j.b)?, "kind": j.kind.summary_kind(), "count": pts.len(), "points_m": pts });
                if j.kind == JoinKind::Hinge {
                    v["joint"] = json!({ "type": "revolute" });
                }
                Ok(v)
            })
            .collect()
    }
}

fn grade_of(material: &Value) -> Option<Grade> {
    let y = material.get("yield_pa")?.as_f64()?;
    [Grade::Mild, Grade::Bh, Grade::Hsla, Grade::Dp600, Grade::Boron].into_iter().find(|g| (g.yield_pa() - y).abs() < 1.0)
}

/// A part being written as the kit sees it (a steel sheet keeps its grade; anything else is
/// there for its place alone).
fn as_sheet(p: &Part) -> Sheet {
    let material = if p.material["density"].as_f64().is_some_and(|d| d > 7000.0) { grade_of(&p.material).map_or(Material::Plastic, Material::Steel) } else { Material::Plastic };
    Sheet { name: p.name.clone(), class: Class::Body, material, gauge: p.thickness.unwrap_or(0.0), v: p.v.clone(), t: p.t.clone(), rides: p.added }
}

fn as_part(s: Sheet) -> Part {
    let material = match s.material {
        Material::Steel(g) => steel(g),
        Material::Metal { density, e_pa, yield_pa, flow_pa } => json!({ "model": "PIECEWISE_LINEAR_PLASTICITY", "density": density, "e_pa": e_pa, "yield_pa": yield_pa, "flow_pa": flow_pa }),
        Material::Glass => json!({ "model": "ELASTIC_GLASS", "density": 2500.0, "e_pa": 7.0e10 }),
        Material::Plastic => json!({ "model": "PLASTIC", "density": 1000.0, "e_pa": 1.5e9, "yield_pa": 2.5e7 }),
    };
    Part { mass: s.mass(), name: s.name, kind: "shell", material, thickness: Some(s.gauge), added: s.rides, v: s.v, t: s.t }
}

/// Build a kit vehicle's parts on the body written so far (`parts`: the design's
/// body-in-white), take out the members they replace and put the kit's body sheets in.
pub(super) fn stage(parts: &mut Vec<Part>, spec: &engine_vehiclegen::RigSpec, vehicle: Option<&Vehicle>) -> Result<Stage, String> {
    let defs = vehicle.map(|v| (v.parts)()).unwrap_or_default();
    if defs.is_empty() {
        return Ok(Stage::default());
    }
    let base: Vec<Sheet> = parts.iter().map(as_sheet).collect();
    let layout = Layout::from_design(spec, &base)?;
    let ctx = Ctx { layout: &layout, base: &base };
    let mut st = Stage { on: true, ..Stage::default() };
    let mut body = Vec::new();
    for d in &defs {
        let mut out = d.build(&ctx).map_err(|e| format!("{}: {e}", d.slot()))?;
        kit::part::check(&out).map_err(|e| format!("{}: {e}", d.slot()))?;
        // what rode on the members it replaces rides on it (each sheet its share by mass)
        let mine = Stage { replaced: out.replaces.clone(), ..Stage::default() };
        let (gone_steel, gone_rides) = parts.iter().filter(|p| mine.replaces(&p.name)).fold((0.0, 0.0), |a, p| (a.0 + p.mass, a.1 + p.added));
        let steel_kg: f64 = out.sheets.iter().map(Sheet::mass).sum();
        out.sheets.iter_mut().for_each(|s| s.rides += gone_rides * s.mass() / steel_kg.max(1e-9));
        st.steel_kg += out.sheets.iter().filter(|s| s.class == Class::Body).map(Sheet::mass).sum::<f64>() - gone_steel;
        st.replaced.extend(out.replaces);
        st.joins.extend(out.joins);
        st.hard_points.extend(out.hard_points);
        for s in out.sheets {
            if s.class == Class::Body {
                body.push(as_part(s));
            } else {
                st.later.push(as_part(s));
            }
        }
    }
    parts.retain(|p| !st.replaces(&p.name));
    parts.extend(body);
    Ok(st)
}

/// The three files' bytes: each node's mass its part's, shared by the area of its triangles.
/// A vehicle's axles as the summary states them: (z, track, wheel centre height, tyre radius).
pub(super) struct Wheels {
    pub axles: Vec<(f64, f64, f64, f64)>,
    pub wheelbase: f64,
    pub how: &'static str,
}

impl From<&engine_vehiclegen::RigSpec> for Wheels {
    fn from(spec: &engine_vehiclegen::RigSpec) -> Wheels {
        let rear = spec.rear_wheel;
        Wheels {
            axles: vec![(spec.axle_f, spec.track, spec.wheel_y, 0.5 * spec.tyre_d), (spec.axle_r, spec.track, rear.map_or(spec.wheel_y, |w| w.wheel_y), 0.5 * rear.map_or(spec.tyre_d, |w| w.tyre_d))],
            wheelbase: spec.wheelbase,
            how: "the design's rig spec",
        }
    }
}

/// `KIT_RUN_SHAPE=1` (off by default): a kit member's wall run (`NAME_sK`, `kit::fitted`) names
/// its member as `shape_of`, so the reduction judges the run's steel as a member or a panel with
/// the whole member's, as a reference's whole part is judged (a bracket split into stubby runs
/// read as plates lying along the car and counted at a cut across it).
fn run_of(name: &str, parts: &[Part]) -> Option<String> {
    let (base, k) = name.rsplit_once("_s")?;
    let on = std::env::var("KIT_RUN_SHAPE").is_ok_and(|v| v == "1");
    (on && k.parse::<u32>().is_ok() && parts.iter().any(|q| q.name == base)).then(|| base.to_string())
}

/// Riding mass placed (`kit::Assembly::riding_at`, `kit::fitted_rides`): a share `kg` of a part's
/// riding mass at `at` goes to its nodes by area times a Gaussian of their distance from `at`
/// (σ [`RIDING_SIGMA_M`], taken from the nearest node so a place off the sheet still lands on it),
/// so the part's mass centre is where its sheets carried it. The part's own mass and any riding
/// mass not placed stay spread by area.
pub const RIDING_SIGMA_M: f64 = 0.15;

fn placed(v: &[DVec3], w: &[f64], at: &[(DVec3, f64)]) -> Vec<f64> {
    let mut out = vec![0.0f64; v.len()];
    for &(p, kg) in at {
        let d2: Vec<f64> = v.iter().map(|x| x.distance_squared(p)).collect();
        let m = d2.iter().copied().fold(f64::MAX, f64::min);
        let k: Vec<f64> = d2.iter().zip(w).map(|(d, a)| a * (-(d - m) / (2.0 * RIDING_SIGMA_M * RIDING_SIGMA_M)).exp()).collect();
        let s: f64 = k.iter().sum();
        if s > 0.0 {
            out.iter_mut().zip(&k).for_each(|(o, x)| *o += kg * x / s);
        }
    }
    out
}

pub(super) fn files(name: &str, parts: &[Part], joins: &[Value], hard: &[HardPoint], wheels: &Wheels, riding: &[(String, Vec<(DVec3, f64)>)]) -> Result<Vec<(&'static str, Vec<u8>)>, String> {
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
        let at = riding.iter().find(|r| r.0 == p.name).map(|r| r.1.as_slice()).filter(|at| at.iter().map(|x| x.1).sum::<f64>() <= p.added + 1e-9);
        let extra = at.map(|at| placed(&p.v, &w, at));
        let even = whole - at.map_or(0.0, |at| at.iter().map(|x| x.1).sum::<f64>());
        for (j, (v, a)) in p.v.iter().zip(&w).enumerate() {
            let m = match &extra {
                None => (whole * a / total.max(1e-12)) as f32,
                Some(x) => (even * a / total.max(1e-12) + x[j]) as f32,
            };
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
            "node_start": n0, "node_count": p.v.len(), "tri_start": t0, "tri_count": p.t.len(), "shape_of": run_of(&p.name, parts),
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
    let axle = |&(z, track, y, r): &(f64, f64, f64, f64)| json!({ "z_m": z, "track_m": track, "wheel_centres_m": [[0.5 * track, y, z], [-0.5 * track, y, z]], "tyre_radius_m": r, "how": wheels.how });
    let mut model = json!({
        "format": 1, "name": name,
        "mass": { "total_kg": m_all, "cg_m": [cg.x, cg.y, cg.z], "inertia_kgm2": { "xx": i[0], "yy": i[1], "zz": i[2], "xy": i[3], "xz": i[4], "yz": i[5] } },
        "axles": wheels.axles.iter().map(axle).collect::<Vec<Value>>(),
        "wheelbase_m": wheels.wheelbase, "length_m": hi.z - lo.z, "width_m": hi.x - lo.x, "height_m": hi.y,
        "parts": list, "joins": joins,
        "notes": ["written from a generated design (gen2::fe_summary), not read from a finite-element deck"],
    });
    // (a kit vehicle's hard points; a design without any writes the summary it always did)
    if !hard.is_empty() {
        let at = |h: &HardPoint| parts.iter().position(|p| p.name == h.sheet).map(|i| json!({ "name": h.name, "part": i + 1, "pos_m": [h.pos.x, h.pos.y, h.pos.z] }));
        model["hard_points"] = hard.iter().map(|h| at(h).ok_or_else(|| format!("hard point {}: no sheet `{}`", h.name, h.sheet))).collect::<Result<Vec<Value>, String>>()?.into();
    }
    let welds = std::env::var("KIT_WELD_FILES").is_ok_and(|v| v == "1").then(|| weld_files(parts, joins));
    if welds.is_some() {
        model["format"] = 2.into();
    }
    let mut out = vec![("model.json", serde_json::to_vec_pretty(&model).map_err(|e| e.to_string())?), ("nodes.f32", nodes), ("tris.u32", tris)];
    if let Some((f, u)) = welds {
        out.extend([("welds.f32", f), ("welds.u32", u)]);
    }
    Ok(out)
}

/// With `KIT_WELD_FILES=1` (off by default) the summary is format 2: every spot weld of the
/// kit's joins as a weld record (`fe_import::summary::Weld`: its point, the gap it spans, its two
/// parts, kind 0), the gap being the distance between the two sheets' nearest points to it, as a
/// deck's weld spans its two sheets' mid-surfaces. Without them the cuts join two walls only
/// within 4 mm, so a hat welded to the floor that closes it (a rear rail, a rail ahead of the
/// axle) is read as open walls, up to four times the closed section's crush force, where the
/// measured car's welds close the cell.
fn weld_files(parts: &[Part], joins: &[Value]) -> (Vec<u8>, Vec<u8>) {
    let near = |p: &Part, q: DVec3| -> DVec3 {
        p.t.iter().map(|t| closest_on_tri(q, p.v[t[0] as usize], p.v[t[1] as usize], p.v[t[2] as usize])).min_by(|a, b| a.distance_squared(q).total_cmp(&b.distance_squared(q))).unwrap_or(q)
    };
    let (mut f, mut u) = (Vec::new(), Vec::new());
    for j in joins.iter().filter(|j| j["kind"] == "spotweld") {
        let (Some(a), Some(b)) = (j["a"].as_i64(), j["b"].as_i64()) else { continue };
        let (Some(pa), Some(pb)) = (parts.get(a as usize - 1), parts.get(b as usize - 1)) else { continue };
        for w in j["points_m"].as_array().into_iter().flatten() {
            let Some(q) = (|| Some(DVec3::new(w[0].as_f64()?, w[1].as_f64()?, w[2].as_f64()?)))() else { continue };
            // (`KIT_WELD_PAD=M`, a measurement only: every gap M wider)
            let gap = near(pa, q).distance(near(pb, q)) + std::env::var("KIT_WELD_PAD").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
            for x in [q.x as f32, q.y as f32, q.z as f32, gap as f32] {
                f.extend(x.to_le_bytes());
            }
            for x in [(a - 1).min(b - 1) as u32, (a - 1).max(b - 1) as u32, 0] {
                u.extend(x.to_le_bytes());
            }
        }
    }
    (f, u)
}

/// The point of triangle a b c nearest `p` (Ericson, Real-Time Collision Detection 5.1.5).
fn closest_on_tri(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let d = 1.0 / (va + vb + vc);
    a + ab * (vb * d) + ac * (vc * d)
}
