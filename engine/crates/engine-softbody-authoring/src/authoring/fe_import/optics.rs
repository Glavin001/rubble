//! Damage groups for the kit's multipart lamps. A lens and its illuminated
//! parts share the local frame's failure. A detached housing can stay lit if
//! its own frame remains intact. A fastener letting go is a separate event.

use super::bind::{coarse_part, MeshInfo};
use super::coarse::{BeamKind, CoarseBeam, CoarseCar, CoarseNode, DeformGroup};
use super::glass::{REACH_M, REACH_MAX_M, REACH_STEP};
use crate::authoring::skin::LENS_BREAK_STRAIN;
use crate::glb::Glb;
use glam::DVec3;
use std::collections::HashMap;

/// The area between a lens and the nearest frame varies with the design.
/// Grow the same search used for glazing until we have the three edges of
/// one support triangle's worth of evidence. Never enlist a distant brace
/// just to reach the count. At least one endpoint must be close to the lens.
fn frame(owner: &str, lens: &[DVec3], nodes: &[CoarseNode], beams: &[CoarseBeam]) -> Vec<usize> {
    let distance: HashMap<_, _> = nodes
        .iter()
        .filter(|n| n.part == owner)
        .map(|n| {
            let x = DVec3::from_array(n.pos);
            let d = lens
                .iter()
                .map(|p| p.distance(x))
                .fold(f64::INFINITY, f64::min);
            (n.name.as_str(), d)
        })
        .collect();
    let mut reach = REACH_M;
    loop {
        let local: Vec<_> = beams
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                if b.part != owner
                    || b.kind != BeamKind::Normal
                    || b.deform_group.is_some()
                    || b.yield_n.is_none() && b.break_n.is_none()
                {
                    return None;
                }
                let a = *distance.get(b.a.as_str())?;
                let c = *distance.get(b.b.as_str())?;
                (a.min(c) <= REACH_M && a.max(c) <= reach).then_some(i)
            })
            .collect();
        if local.len() >= 3 || reach + REACH_STEP > REACH_MAX_M + 1e-9 {
            return local;
        }
        reach += REACH_STEP;
    }
}

fn lamp(name: &str) -> bool {
    name.starts_with("headlamp_") || name.starts_with("tail_lamp_")
}

/// The lens carries the trigger group of the whole light. Its emitter
/// and projector darken, the housing and bezel remain in the scene.
pub(super) fn group<'a>(cc: &'a CoarseCar, name: &str, owner: &str) -> Option<&'a str> {
    if !lamp(name) {
        return None;
    }
    let assembly = name
        .strip_suffix("_lens")
        .or_else(|| name.strip_suffix("_projector"))
        .unwrap_or(name);
    cc.beams
        .iter()
        .filter(|b| b.part == owner)
        .filter_map(|b| b.deform_group.as_ref())
        .find(|g| g.name == assembly)
        .map(|g| g.name.as_str())
}

/// Keep the physical beams, their force laws and their break groups.
pub(super) fn assign(cc: &mut CoarseCar, glb: &Glb, info: &[MeshInfo]) -> Result<(), String> {
    for mesh in &glb.meshes {
        let Some(assembly) = mesh.name.strip_suffix("_lens").filter(|s| lamp(s)) else {
            continue;
        };
        let mi = info
            .iter()
            .find(|m| m.name == mesh.name)
            .ok_or_else(|| format!("{} has no owner", mesh.name))?;
        let part = coarse_part(cc, &mi.part)
            .ok_or_else(|| format!("{} has no physical host {}", mesh.name, mi.part))?;
        let lens: Vec<_> = mesh
            .prims
            .iter()
            .flat_map(|p| &p.pos)
            .map(|&p| glam::Vec3::from_array(p).as_dvec3())
            .collect();
        let local = frame(part, &lens, &cc.nodes, &cc.beams);
        if local.is_empty() {
            return Err(format!("{} on {part} has no deformable beam near its lens. Check the physical host and local supports", mesh.name));
        }
        for i in local {
            cc.beams[i].deform_group = Some(DeformGroup {
                name: assembly.to_string(),
                trigger_ratio: LENS_BREAK_STRAIN as f64,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{from_value, json};

    #[test]
    fn lamp_excludes_cross_part_mounts_distant_braces_and_existing_groups() {
        let node = |name: &str, part: &str, x: f64| {
            from_value(json!({
                "name":name,"part":part,"pos":[x,0.,0.],"mass":1.,"contact":true
            }))
            .unwrap()
        };
        let beam = |b: &str| -> CoarseBeam {
            from_value(json!({
                "a":"a","b":b,"part":"cover","kind":"normal","role":"panel","yield_n":500.
            }))
            .unwrap()
        };
        let nodes = [
            node("a", "cover", 0.),
            node("near", "cover", 0.05),
            node("clip", "body", 0.01),
            node("far", "cover", 0.75),
            node("glass", "cover", 0.03),
        ];
        let mut beams = [beam("near"), beam("clip"), beam("far"), beam("glass")];
        beams[3].deform_group = Some(DeformGroup {
            name: "pane".into(),
            trigger_ratio: 0.02,
        });
        assert_eq!(frame("cover", &[DVec3::ZERO], &nodes, &beams), vec![0]);
        beams[0].yield_n = None;
        assert!(frame("cover", &[DVec3::ZERO], &nodes, &beams).is_empty());
    }
}
