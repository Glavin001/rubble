//! Opt-in contact web for a single pressed front bar. The coarse samples
//! on the upper and lower returns can leave the drawn front wall several
//! centimetres ahead of collision. Measure the outer contour in sections
//! through the actual shell, before sizing the braces, chords and mounts.
//! Keep the outboard bolt sites on the rear flange, per N6. There is no
//! independent front point above those sites in this reduction.
use super::{Classification, Draft, Summary};
use glam::DVec3;

fn front(section: &[[DVec3; 3]], x: f64) -> Option<f64> {
    let mut z = None;
    for &[a, b, c] in section {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if x < u.x.min(v.x) || x > u.x.max(v.x) {
                continue;
            }
            let value = if u.x == v.x {
                u.z.max(v.z)
            } else {
                u.lerp(v, (x - u.x) / (v.x - u.x)).z
            };
            z = Some(value.max(z.unwrap_or(f64::NEG_INFINITY)));
        }
    }
    z
}

pub(in super::super) fn fit(
    s: &Summary,
    cls: &Classification,
    d: &mut Draft,
    web: bool,
) -> Result<(), String> {
    let (g, gr) = cls
        .groups
        .iter()
        .enumerate()
        .find(|(_, gr)| gr.name == "bumper_beam_F")
        .ok_or("FE_STEEL_FACE needs a separate front reinforcement")?;
    let [pi] = gr.parts[..] else {
        return Err("FE_STEEL_FACE requires one pressed steel shell".into());
    };
    let p = &s.model.parts[pi];
    if web
        || p.kind != "shell"
        || p.name != "bumper_beam_front_c"
        || !p.mat().e_pa.is_some_and(|e| e >= 1e11)
    {
        return Err("FE_STEEL_FACE requires the standard pressed steel front reinforcement without FE_BUMPER_WEB".into());
    }
    let section = s
        .part_tris(pi)
        .map(|t| s.tris[t].map(|i| s.pos(i as usize)))
        .collect::<Vec<_>>();
    let own = d.of(g);
    if own.len() != 11 {
        return Err("FE_STEEL_FACE requires the eleven-point bar".into());
    }
    let mut updates = vec![];
    for k in 1..=5 {
        let name = format!("bpbeam_f{k}{}", if k == 1 { "c" } else { "l" });
        let i = *own
            .iter()
            .find(|&&i| d.nodes[i].name == name)
            .ok_or_else(|| format!("FE_STEEL_FACE missing {name}"))?;
        let j = d
            .mirror(i)
            .ok_or_else(|| format!("FE_STEEL_FACE missing mirror of {name}"))?;
        let opposite = if k == 1 {
            name.clone()
        } else {
            format!("bpbeam_f{k}r")
        };
        if !own.contains(&j) || d.nodes[j].name != opposite {
            return Err(format!("invalid opposite station for {name}"));
        }
        let mut q = d.p(i);
        // Use only material reached by BOTH stampings and retain each
        // point's measured transverse and vertical station.
        let [Some(a), Some(b)] = [q.x, -q.x].map(|x| front(&section, x)) else {
            return Err(format!("no steel under {name}"));
        };
        q.z = a.min(b);
        updates.push((i, j, q));
    }
    for (i, j, q) in updates {
        d.move_node(i, q);
        if i != j {
            d.move_node(j, DVec3::new(-q.x, q.y, q.z));
        }
    }
    Ok(())
}

#[test]
fn section_uses_outermost_real_edge_intersection_not_a_nearby_maximum() {
    let a = DVec3::new(0., 0., 1.);
    let b = DVec3::new(1., 0., 0.5);
    let c = DVec3::new(1., 1., 0.75);
    let tri = [a, b, c];
    let both = [tri.map(|p| p - DVec3::Z), tri];
    assert_eq!(front(&both, 0.5), Some(0.875));
    assert_eq!(front(&both, 1.), Some(0.75));
    assert_eq!(front(&both, -0.1), None);
}
