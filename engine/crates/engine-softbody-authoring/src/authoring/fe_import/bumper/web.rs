//! Experimental physical rear wall for the front bumper reinforcement.
//!
//! This pressing is ~60 mm deep and 110 mm tall. A coincident upper and
//! lower chord would violate the reduction's 120 mm minimum beam length.
//! Stagger the corners on both walls to obtain diagonal load paths. The
//! four rear points replace the four virtual braces within the same count,
//! mass allocation and Y4 section calculation. They contact other bodies
//! and keep the existing exterior collision triangles on the cover.
//!
//! The station pattern and reach were selected on the source geometry for
//! B2 tetrahedra and B3 direction spread. They are not a strength fit.

use super::super::{classify::Classification, draft::Draft, summary::Summary};
use glam::DVec3;

/// Span of local truss chords. Longer chords would span the whole curved
/// reinforcement and increase stiffness across the central folding area.
pub(in super::super) const REACH: f64 = 0.44;
const STRIPE: f64 = 0.02;
const FRONT: [(f64, bool); 4] = [(1. / 6., true), (0.41, false), (0.65, true), (0.75, false)];
const REAR: [(f64, bool); 2] = [(0.375, true), (0.20, false)];

fn corner(pts: &[DVec3], x: f64, top: bool, front: bool) -> Result<DVec3, String> {
    let x = (x / STRIPE).round() * STRIPE;
    let stripe = pts.iter().filter(|p| (p.x - x).abs() < 0.75 * STRIPE);
    let lo = stripe
        .clone()
        .copied()
        .reduce(DVec3::min)
        .ok_or("no web section at station")?;
    let hi = stripe.copied().reduce(DVec3::max).unwrap();
    if hi.z - lo.z < 0.035 || hi.y - lo.y < 0.08 {
        return Err(format!(
            "section at {x} has insufficient depth or height for a rear web"
        ));
    }
    let p = DVec3::new(
        x,
        if top { hi.y } else { lo.y },
        if front { hi.z } else { lo.z },
    );
    let q = *pts
        .iter()
        .min_by(|a, b| a.distance_squared(p).total_cmp(&b.distance_squared(p)))
        .unwrap();
    if q.distance(p) > STRIPE {
        return Err(format!("missing pressing corner near {p}"));
    }
    // Preserve exact symmetry only where both sides have material.
    let other = mirror(q);
    if !pts.iter().any(|p| p.distance(other) < STRIPE) {
        return Err(format!("missing mirrored web corner near {other}"));
    }
    Ok(q)
}

fn mirror(q: DVec3) -> DVec3 {
    DVec3::new(-q.x, q.y, q.z)
}

pub(in super::super) fn place(
    s: &Summary,
    cls: &Classification,
    g: usize,
    d: &mut Draft,
) -> Result<(), String> {
    let gr = &cls.groups[g];
    let [pi] = gr.parts[..] else {
        return Err("expected a single front reinforcement section".into());
    };
    let p = &s.model.parts[pi];
    if p.kind != "shell"
        || !p.mat().e_pa.is_some_and(|e| e >= 1e11)
        || p.name != "bumper_beam_front_c"
    {
        return Err("expected the kit's pressed steel front reinforcement".into());
    }
    let pts: Vec<_> = s.part_nodes(pi).map(|i| s.pos(i)).collect();
    let half = p.hi().x;
    let mut ns: Vec<_> = d.of(g).into_iter().filter(|&i| d.p(i).x > 0.).collect();
    ns.sort_by(|&i, &j| d.p(i).x.total_cmp(&d.p(j).x));
    if ns.len() != FRONT.len() + 1 {
        return Err("the front web needs five face nodes per side".into());
    }
    // Retain the centre and both outboard hard points. The four
    // intermediate samples on either side sit on the front flanges.
    for (&i, (u, top)) in ns.iter().zip(FRONT) {
        let q = corner(&pts, half * u, top, true)?;
        let j = d.mirror(i).ok_or("missing front web mirror")?;
        d.move_node(i, q);
        d.move_node(j, mirror(q));
    }
    let prefix = d.groups[g].prefix.clone();
    for (index, (u, top)) in REAR.into_iter().enumerate() {
        let q = corner(&pts, half * u, top, false)?;
        for (side, point) in [("l", q), ("r", mirror(q))] {
            let i = d.node(g, format!("{prefix}web{index}{side}"), point, true);
            d.rigid.insert(i);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rear_braces_require_real_mirrored_depth() {
        let mut wall = Vec::new();
        for y in [0.42, 0.53] {
            for z in [0.8, 0.86] {
                wall.push(DVec3::new(0.2, y, z));
            }
        }
        assert!(corner(&wall, 0.2, true, false).is_err());
        wall.extend(wall.clone().into_iter().map(mirror));
        let p = corner(&wall, 0.2, true, false).unwrap();
        assert_eq!(p, DVec3::new(0.2, 0.53, 0.8));
        wall.retain(|p| p.z > 0.81);
        assert!(corner(&wall, 0.2, true, false).is_err());
    }
}
