//! The source sheet can extend over the lamp aperture in the finished car.
//! Section the final outer hood at each station and return protruding samples
//! to its leading edge. Keep lateral spacing and existing ties. Mass assignment,
//! push stop selection and beam sizing run on the corrected geometry.
use super::super::super::{
    classify::{Classification, Kind},
    coarse::BeamKind,
    draft::{round, Draft, MIN_BEAM},
    skin::ON_SURFACE,
};
use glam::DVec3;

#[path = "shoulder.rs"]
mod shoulder;

fn lip(section: &[[DVec3; 3]], x: f64) -> Option<DVec3> {
    let mut front = None;
    for &[a, b, c] in section {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let p = if x == u.x {
                u
            } else if (u.x - x) * (v.x - x) < 0. {
                u.lerp(v, (x - u.x) / (v.x - u.x))
            } else {
                continue;
            };
            if front.is_none_or(|f: DVec3| p.z > f.z || (p.z == f.z && p.y > f.y)) {
                front = Some(p);
            }
        }
    }
    front.map(round)
}

fn place(d: &mut Draft, g: usize, section: &[[DVec3; 3]]) -> Result<Vec<String>, String> {
    let own = d.of(g);
    let mut next: Vec<_> = d.nodes.iter().map(|n| n.pos).collect();
    let mut changed = Vec::new();
    for &i in &own {
        let p = d.p(i);
        if !d.nodes[i].contact || p.x <= 0. {
            continue;
        }
        let Some(q) = lip(section, p.x) else { continue };
        if p.z - q.z <= ON_SURFACE {
            continue;
        }
        let j = d.mirror(i).ok_or("missing opposite hood corner")?;
        let r = DVec3::new(-p.x, q.y, q.z);
        if d.nodes[j].group != g || !d.nodes[j].contact || lip(section, -p.x) != Some(r) {
            return Err("expected a symmetric hood lip".into());
        }
        next[i] = q;
        next[j] = r;
        changed.extend([i, j]);
    }
    commit(d, &own, &next, changed)
}

fn commit(
    d: &mut Draft,
    own: &[usize],
    next: &[DVec3],
    changed: Vec<usize>,
) -> Result<Vec<String>, String> {
    for &i in &changed {
        if own
            .iter()
            .any(|&j| i != j && next[i].distance(next[j]) < MIN_BEAM)
        {
            return Err(format!("crowded hood corner at {}", d.nodes[i].name));
        }
        for (k, b) in d
            .beams
            .iter()
            .enumerate()
            .filter(|(_, b)| b.a == i || b.b == i)
        {
            if next[b.a].distance(next[b.b]) < MIN_BEAM
                || b.break_group.is_some()
                || d.precomp.contains_key(&k)
                || (b.kind != BeamKind::Support && d.nodes[b.a].group != d.nodes[b.b].group)
            {
                return Err(format!(
                    "unsupported hood link change at {}",
                    d.nodes[i].name
                ));
            }
        }
    }
    let mut report = Vec::new();
    for i in changed {
        report.push(format!(
            "{} from {:?} to {:?}",
            d.nodes[i].name,
            d.p(i),
            next[i]
        ));
        d.move_node(i, next[i]);
    }
    Ok(report)
}

pub(in super::super) fn fit(
    hood: Option<&crate::glb::Mesh>,
    cls: &Classification,
    d: &mut Draft,
) -> Result<Option<String>, String> {
    let Some(hood) = hood else { return Ok(None) };
    let g = cls
        .groups
        .iter()
        .position(|gr| gr.kind == Kind::Hood)
        .ok_or("FE_HOOD_CORNER needs a hood")?;
    let mut section = Vec::new();
    for prim in &hood.prims {
        for tri in prim.idx.chunks_exact(3) {
            section.push(
                [tri[0], tri[1], tri[2]]
                    .map(|i| DVec3::from_array(prim.pos[i as usize].map(f64::from))),
            );
        }
    }
    if section.is_empty() {
        return Err("missing outer hood triangles".into());
    }
    if let Ok(mode @ ("1" | "span")) = std::env::var("FE_HOOD_SHOULDER").as_deref() {
        return shoulder::fit(d, g, &section, mode == "span").map(Some);
    }
    let moves = place(d, g, &section)?;
    Ok(Some(format!(
        "hood corner fit on hood_outer_c: {}",
        moves.join(", ")
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stamping() -> [[DVec3; 3]; 2] {
        let centre = DVec3::new(0., 0.75, 0.85);
        let rear = DVec3::new(0., 0.95, 0.1);
        [-1., 1.].map(|x| [centre, rear, DVec3::new(x * 0.8, 0.85, 0.45)])
    }

    #[test]
    fn each_lip_station_uses_its_own_section_and_the_other_side_mirrors() {
        let mut d = Draft::default();
        let a = d.node(0, "left".into(), DVec3::new(0.6, 0.79, 0.62), true);
        let b = d.node(0, "right".into(), DVec3::new(-0.6, 0.79, 0.62), true);
        let c = d.node(0, "aft".into(), DVec3::new(0.6, 0.9, 0.2), true);
        assert_eq!(place(&mut d, 0, &stamping()).unwrap().len(), 2);
        assert_eq!(d.p(a), DVec3::new(0.6, 0.825, 0.55));
        assert_eq!(d.mirror(a), Some(b));
        assert_eq!(d.p(c), DVec3::new(0.6, 0.9, 0.2));
        assert!(place(&mut d, 0, &stamping()).unwrap().is_empty());
    }

    #[test]
    fn a_short_link_or_an_unpaired_edge_rejects_the_whole_refit() {
        let mut d = Draft::default();
        let a = d.node(0, "left".into(), DVec3::new(0.6, 0.79, 0.62), true);
        let before = d.p(a);
        assert!(place(&mut d, 0, &stamping()).is_err());
        d.node(0, "right".into(), DVec3::new(-0.6, 0.79, 0.62), true);
        d.node(0, "near".into(), DVec3::new(-0.6, 0.825, 0.46), true);
        assert!(place(&mut d, 0, &stamping()).is_err());
        assert_eq!(d.p(a), before);
    }
}
