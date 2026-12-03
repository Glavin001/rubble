//! A whole kit assembly (`engine_vehiclegen::kit::asm`) written as a neutral summary: its
//! pieces as parts (the welded body first), its fastenings as joins at the places the
//! assembly resolved, its named points, its axles. No design is read.

use super::kit_stage::{files, Wheels};
use super::{refine, Part};
use engine_vehiclegen::kit::asm::{Piece, Role};
use engine_vehiclegen::kit::wholes::Whole;
use engine_vehiclegen::kit::{JoinKind, Material};
use serde_json::{json, Value};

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

pub(super) fn write(w: &Whole, params: &str, dir: &std::path::Path) -> Result<Vec<String>, String> {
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
    for (f, bytes) in files(w.name, &parts, &joins, &a.points, &wheels)? {
        std::fs::write(dir.join(f), bytes).map_err(|e| format!("{}: {e}", dir.join(f).display()))?;
    }
    let mass: Vec<String> = r.mass.iter().filter(|m| m.1 > 0).map(|(role, n, kg)| format!("{n} {role:?} {kg:.1} kg")).collect();
    Ok(vec![format!("{} pieces ({}), {} joins with {} fasteners", parts.len(), mass.join(", "), joins.len(), r.joins.iter().map(|j| j.points.len()).sum::<usize>())])
}
