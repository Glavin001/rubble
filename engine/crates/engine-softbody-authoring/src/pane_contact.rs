//! Bind an entire exported glazing pane independently of any shot.
use crate::authoring::skin::{unit_kind, ShowcaseVisual};
use engine_softbody::skin_point::{WeightedContact, WeightedVertex};
use glam::Vec3;

/// Experimental CPU reference for isolated elastic point impacts. The
/// caller must keep the same ordering of nodes and beams as the export.
pub fn intact_laminate(v: &ShowcaseVisual, unit: usize) -> Option<WeightedContact> {
    let pane = v.units.get(unit)?;
    if pane.kind != unit_kind::LAMINATED
        || v.indices.len() % 3 != 0
        || v.unit.len() != v.positions.len()
    {
        return None;
    }
    let mut local = vec![None; v.positions.len()];
    let mut vertices = Vec::new();
    for (j, &id) in v.unit.iter().enumerate() {
        if id as usize != unit {
            continue;
        }
        // A node-frame binding would override the weighted path at draw time.
        if v.bl_node.get(j).is_some_and(|ids| ids[0] != u32::MAX) {
            return None;
        }
        let a = *v.wt_start.get(j)? as usize;
        let b = *v.wt_start.get(j + 1)? as usize;
        let mut weights = Vec::new();
        for k in a..b {
            let node = *v.wt_node.get(k)? as usize;
            if node >= v.node_rest.len() {
                return None;
            }
            weights.push((node, Vec3::from(*v.wt_w.get(k)?).as_dvec3()));
        }
        local[j] = Some(vertices.len());
        vertices.push(WeightedVertex::new(
            weights,
            Vec3::from(*v.wt_off.get(j)?).as_dvec3(),
        )?);
    }
    let mut faces = Vec::new();
    for tri in v.indices.chunks_exact(3) {
        match [
            *local.get(tri[0] as usize)?,
            *local.get(tri[1] as usize)?,
            *local.get(tri[2] as usize)?,
        ] {
            [Some(a), Some(b), Some(c)] => faces.push([a, b, c]),
            [None, None, None] => (),
            _ => return None,
        }
    }
    WeightedContact::new(
        vertices,
        faces,
        pane.beams.iter().map(|&i| i as usize).collect(),
    )
}

pub(crate) fn laminated(mesh: &str) -> bool {
    let name = mesh.to_ascii_lowercase();
    name.contains("windshield") || name.contains("windscreen")
}

/// Physics-only JBeam folders have no render bundle. For a complete kit,
/// resolve the selected flexbodies and their own named material bindings.
/// No renderer, camera, probe location or additional dynamic nodes required.
pub(crate) fn import(
    desc: &mut engine_softbody::SoftVehicleDesc,
    files: &[(String, Vec<u8>)],
    refs: &[(&str, &str)],
    pc: Option<&str>,
) -> Result<(), String> {
    use engine_softbody::skin_point::{Binding, Laminate};
    if !files.iter().any(|(p, _)| p.ends_with(".rskin")) {
        return Ok(());
    }
    let file = |name: &str| {
        files
            .iter()
            .find(|(p, _)| std::path::Path::new(p).ends_with(name))
            .map(|(_, b)| b.as_slice())
            .ok_or_else(|| format!("missing laminate asset {name}"))
    };
    let nodes = desc.node_index();
    for (_, row) in engine_softbody::jbeam::assembled_rows(refs, pc, "flexbodies")? {
        let get = |key: &str| row.get(key).and_then(|v| v.as_str());
        let (Some(name), Some(asset), Some(group)) =
            (get("mesh"), get("rubbleSkin"), get("deformGroup"))
        else {
            continue;
        };
        if !(laminated(name) || name.starts_with("glass_door_")) || group.is_empty() {
            continue;
        }
        let stem = asset
            .strip_suffix(".rskin")
            .ok_or_else(|| format!("invalid laminate asset {asset}"))?;
        let skin = crate::flexskin::SkinBytes::parse(file(asset)?)?;
        let glb = crate::glb::read(file(&format!("{stem}.glb"))?)?;
        let mesh = glb
            .meshes
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing laminate mesh {name}"))?;
        let mesh = crate::flexskin::glb_mesh(&glb, mesh);
        let source = skin
            .mesh(name)
            .ok_or_else(|| format!("missing laminate skin {name}"))?;
        let mut vertices = Vec::new();
        for v in source.verts() {
            let mut weights = Vec::new();
            for (index, a, b, c) in v.w {
                let node = skin
                    .nodes
                    .get(index as usize)
                    .and_then(|key| nodes.get(key))
                    .ok_or_else(|| format!("{name} missing support {index}"))?;
                weights.push((*node, [a, b, c]));
            }
            vertices.push(Binding {
                weights,
                offset: v.off,
            });
        }
        if mesh.pos.len() != vertices.len() {
            return Err(format!("{name} laminate vertex count mismatch"));
        }
        let beams: Vec<_> = (0..desc.beams.len())
            .filter(|&i| desc.beam_group_names(i).0.contains(&group))
            .collect();
        if beams.is_empty() || mesh.tris.is_empty() {
            return Err(format!("{name} ({asset}): {} faces, {} supports in {group}", mesh.tris.len(), beams.len()));
        }
        // The visual unit also releases the entire tempered pane on
        // its first broken support or on exceeding the minimum trigger.
        let tempered = !laminated(name);
        desc.laminates.push(Laminate {
            tempered,
            vertices,
            faces: mesh.tris,
            beams,
        });
    }
    Ok(())
}

/// The live CPU skin includes irreversible door-glass release between
/// snapshots. A beam-only snapshot cannot distinguish unloading from
/// glass that never broke.
pub fn live_units(
    v: &ShowcaseVisual,
    car: &engine_softbody::explicit_beams::ExplicitBeams,
) -> Vec<crate::authoring::skin::UnitState> {
    use crate::authoring::skin;
    let beams = car
        .beams
        .iter()
        .map(|b| skin::BeamState {
            broken: b.broken,
            rest: b.rest,
        })
        .collect::<Vec<_>>();
    let mut states = skin::unit_states(v, &beams);
    for (state, unit) in states.iter_mut().zip(&v.units) {
        if unit.kind == unit_kind::TEMPERED && car.shattered_tempered_group(&unit.beams) {
            state.broken = true;
        }
    }
    states
}
