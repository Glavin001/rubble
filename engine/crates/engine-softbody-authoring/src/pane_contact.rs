//! Bind an entire exported laminated pane independently of any shot.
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
