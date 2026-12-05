//! Write a JBeam vehicle's drawn meshes per flexbody row, in Rubble's frame, for the
//! vehicle kit's fitting tools (`tools/vehicle-kit/`). Local data only: the vehicle is
//! read from a local mods folder and the output stays under `out/`.
//! `cargo run --release -p engine-softbody-lab --example flex_export -- <vehicles dir> <name> <pc> <out.json>`
//!
//! Each row: its part, mesh name, node groups, positions (flat x y z) and triangles
//! (flat), placed by the row's pos / rot / scale as `flexmesh::jbeam_visual` places it.
//! Wheel pieces are left out (they are drawn on the wheels, not the body).
use engine_softbody::jbeam::{assembled_rows, read_vehicle_dir, to_rubble};
use engine_softbody_authoring::flexmesh::{read_collada, DaeMesh};
use glam::{Mat4, Quat, Vec3};
use serde_json::{json, Value};

fn v3(v: Option<&Value>, d: Vec3) -> Vec3 {
    let f = |k: &str| v.and_then(|o| o.get(k)).and_then(Value::as_f64).map(|x| x as f32);
    match v {
        Some(_) => Vec3::new(f("x").unwrap_or(d.x), f("y").unwrap_or(d.y), f("z").unwrap_or(d.z)),
        None => d,
    }
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(a.get(1).ok_or("vehicles dir")?);
    let name = a.get(2).ok_or("vehicle name")?;
    let pc = std::fs::read_to_string(dir.join(name).join(a.get(3).ok_or("pc")?)).map_err(|e| e.to_string())?;
    let out = a.get(4).ok_or("out.json")?;
    let files = read_vehicle_dir(&dir, name)?;
    let refs: Vec<(&str, &str)> = files.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let flex = assembled_rows(&refs, Some(&pc), "flexbodies")?;
    let mut meshes: Vec<DaeMesh> = Vec::new();
    let mut stack = vec![dir.join(name)];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).map_err(|e| e.to_string())?.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "dae") {
                let src = String::from_utf8_lossy(&std::fs::read(&p).map_err(|e| e.to_string())?).into_owned();
                meshes.extend(read_collada(&src)?);
            }
        }
    }
    let by: std::collections::HashMap<&str, &DaeMesh> = meshes.iter().map(|m| (m.name.as_str(), m)).collect();
    let mut rows = Vec::new();
    for (part, row) in &flex {
        let Some(mesh) = row.get("mesh").and_then(Value::as_str) else { continue };
        let Some(m) = by.get(mesh) else { continue };
        let groups: Vec<String> = match row.get("[group]").or_else(|| row.get("group")) {
            Some(Value::Array(a)) => a.iter().filter_map(|g| g.as_str().map(str::to_string)).collect(),
            Some(Value::String(s)) => vec![s.clone()],
            _ => Vec::new(),
        };
        let wheel = groups.iter().any(|g| {
            let l = g.to_ascii_lowercase();
            l.starts_with("wheel") || l.contains("tire") || l.contains("tyre") || l.contains("hub")
        });
        if wheel {
            continue;
        }
        let r = v3(row.get("rot"), Vec3::ZERO);
        let xf = Mat4::from_scale_rotation_translation(
            v3(row.get("scale"), Vec3::ONE),
            Quat::from_euler(glam::EulerRot::XYZ, r.x.to_radians(), r.y.to_radians(), r.z.to_radians()),
            v3(row.get("pos"), Vec3::ZERO),
        );
        let pos: Vec<f32> = m.pos.iter().flat_map(|&p| to_rubble(xf.transform_point3(p).to_array())).collect();
        let tris: Vec<u32> = m.tris.iter().flatten().copied().collect();
        rows.push(json!({"part": part, "mesh": mesh, "groups": groups, "pos": pos, "tris": tris}));
    }
    let n = rows.len();
    std::fs::write(out, serde_json::to_string(&json!({"vehicle": name, "rows": rows})).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    eprintln!("{n} meshes -> {out}");
    Ok(())
}
