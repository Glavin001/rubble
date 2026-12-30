//! FE_RAIL_BEND=1 on the fitted compact. The axle-to-floor transition
//! can close by 59 degrees while both legs barely change length. Carry
//! a pitch moment through a yielding diagonal between existing samples.
//! This approximates a hinge by a truss. Its lever varies as it folds,
//! and the normal beam can yield in reverse on unloading.

use super::{CutIndex, DVec3, Draft, Kind, Summary};
use crate::authoring::fe_import::{
    coarse::{BeamKind, BeamRole},
    cut::{CutOptions, Plane},
    strength::{plastic_moments, MP_DIRS},
};

struct Knee {
    nodes: [usize; 3],
    legs: [usize; 2],
    proof: [f64; 2],
    moment: f64,
}

fn locate(d: &Draft, s: &Summary, index: &CutIndex, side: &str) -> Result<Knee, String> {
    let root = format!("rail_root_torque_box_{side}");
    let parts = &s.model.parts;
    let samples = |prefix: &str| {
        let mut v: Vec<_> = d
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| {
                (d.groups[n.group].kind == Kind::Body
                    && !d.rigid.contains(&i)
                    && parts.iter().any(|p| {
                        p.name.starts_with(prefix)
                            && n.pos.cmpge(p.lo()).all()
                            && n.pos.cmple(p.hi()).all()
                    }))
                .then_some(i)
            })
            .collect();
        v.sort_by(|&a, &b| d.p(a).z.total_cmp(&d.p(b).z));
        v
    };
    let rail = samples(&format!("front_rail_{side}"));
    let torque = samples(&root);
    let (Some(&a), &[c, b]) = (rail.first(), torque.as_slice()) else {
        return Err(format!("Expected front rail and two {root} samples"));
    };
    if d.has(a, c) || d.p(a).z <= d.p(b).z || d.p(b).z <= d.p(c).z {
        return Err(format!(
            "Expected an open {root} knee in longitudinal order"
        ));
    }
    let chord = |x, y| {
        d.beams
            .iter()
            .position(|e| {
                ((e.a, e.b) == (x, y) || (e.a, e.b) == (y, x))
                    && e.kind == BeamKind::Normal
                    && e.role == BeamRole::Structure
                    && e.break_n.is_none()
                    && e.yield_n.is_some_and(|v| v.is_finite() && v > 0.)
            })
            .ok_or_else(|| {
                format!(
                    "Missing structural chord {} to {}",
                    d.nodes[x].name, d.nodes[y].name
                )
            })
    };
    let legs = [chord(a, b)?, chord(b, c)?];
    // Cut only the formed torque box at the joint. The floor, firewall,
    // and engine cradle have separate load paths through the same plane.
    let mask: Vec<_> = parts.iter().map(|p| p.name.starts_with(&root)).collect();
    let moment = pitch(index, d.p(b), &mask);
    if !(moment.is_finite() && moment > 0.) {
        return Err(format!("No pitch moment from {root} at its knee"));
    }
    Ok(Knee {
        nodes: [a, b, c],
        legs,
        proof: legs.map(|i| d.beams[i].yield_n.unwrap()),
        moment,
    })
}

fn pitch(index: &CutIndex, at: DVec3, mask: &[bool]) -> f64 {
    let section = index.cut(
        &Plane::new(at, DVec3::Z),
        &CutOptions {
            parts: Some(mask),
            ..Default::default()
        },
    );
    plastic_moments(index, &section, |_| true)[MP_DIRS / 2]
}

// F times the perpendicular distance from the vertex to the diagonal
// gives its moment about the vertex. For fixed leg lengths this distance
// cannot exceed the shorter leg. Reserve an equal opposite longitudinal
// reaction in each leg so the couple never needs more than the old proof.
// This budget concerns rest-axis proof, not dynamic force or stiffness.
fn split([a, b, c]: [DVec3; 3], proof: [f64; 2], moment: f64) -> ([f64; 2], f64) {
    let legs = [a - b, b - c];
    let cosine = legs.map(|v| v.normalize().z);
    let diagonal = (a - c).normalize().z;
    let lever = legs[0].length().min(legs[1].length());
    let projected =
        (moment / lever * diagonal).min(0.5 * (proof[0] * cosine[0]).min(proof[1] * cosine[1]));
    (
        [
            proof[0] - projected / cosine[0],
            proof[1] - projected / cosine[1],
        ],
        projected / diagonal,
    )
}

pub(super) fn apply(d: &mut Draft, s: &Summary, index: &CutIndex) -> Result<String, String> {
    let left = locate(d, s, index, "l")?;
    let right = locate(d, s, index, "r")?;
    if left.nodes.map(|i| d.mirror(i)) != right.nodes.map(Some) || left.proof != right.proof {
        return Err("Expected mirrored front rail knees and proof loads".into());
    }
    let moment = left.moment.min(right.moment);
    let (retained, diagonal) = split(left.nodes.map(|i| d.p(i)), left.proof, moment);
    let note = format!("Rail knee {:?}, pitch moments {:.1}/{:.1} Nm, old proof {:?} N, new {:?} N, diagonal {:.1} N",
        left.nodes.map(|i| d.nodes[i].name.as_str()),left.moment,right.moment,left.proof,retained,diagonal);
    for knee in [left, right] {
        let [a, _, c] = knee.nodes;
        if !d.plain(a, c, d.nodes[a].group, BeamRole::Structure, Some(diagonal)) {
            return Err("Failed to close the rail knee".into());
        }
        for (i, proof) in knee.legs.into_iter().zip(retained) {
            d.beams[i].yield_n = Some(proof);
        }
    }
    Ok(note)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pitch_uses_only_the_selected_wall_and_its_vertical_depth() {
        use crate::authoring::fe_import::cut::CutMesh;
        // Two vertical webs, both in the cut. The second is twice as thick.
        let mut mesh = CutMesh {
            part_steel: vec![true; 2],
            part_shape_of: vec![0, 1],
            part_thickness_m: vec![0.001, 0.002],
            part_yield_pa: vec![300e6; 2],
            part_flow_pa: vec![300e6; 2],
            part_e_pa: vec![210e9; 2],
            ..Default::default()
        };
        for part in 0..2 {
            let x = 0.02 * part as f32;
            let i = 4 * part;
            mesh.positions.extend([
                [x, -0.05, -0.1],
                [x, 0.05, -0.1],
                [x, 0.05, 0.1],
                [x, -0.05, 0.1],
            ]);
            mesh.triangles
                .extend([[i, i + 1, i + 2], [i, i + 2, i + 3]]);
            mesh.tri_part.extend([part; 2]);
        }
        let index = CutIndex::new(mesh);
        let mp = 300e6 * 0.001 * 0.1 * 0.1 / 4.;
        assert!((pitch(&index, DVec3::ZERO, &[true, false]) - mp).abs() < 0.01);
        assert!((pitch(&index, DVec3::ZERO, &[false, true]) - 2. * mp).abs() < 0.01);
        assert_eq!(pitch(&index, DVec3::ZERO, &[false, false]), 0.);
    }

    fn section() -> [DVec3; 3] {
        [
            DVec3::new(0.02, 0.25, 0.36),
            DVec3::ZERO,
            DVec3::new(0.04, -0.04, -0.42),
        ]
    }

    #[test]
    fn preserves_both_longitudinal_proofs_even_at_the_reaction_limit() {
        let [a, b, c] = section();
        for old in [[42e3, 92e3], [92e3, 42e3]] {
            for moment in [2e3, 1e6] {
                let (legs, diagonal) = split([a, b, c], old, moment);
                let added = diagonal * (a - c).normalize().z;
                for (i, v) in [a - b, b - c].into_iter().enumerate() {
                    let cx = v.normalize().z;
                    assert!((old[i] * cx - legs[i] * cx - added).abs() < 1e-8);
                    assert!(legs[i] * cx + 1e-8 >= added);
                }
                let reflected = [a, b, c].map(|p| p * DVec3::new(-1., 1., 1.));
                assert_eq!((legs, diagonal), split(reflected, old, moment));
            }
        }
    }

    #[test]
    fn section_moment_limits_the_diagonal_through_a_fold() {
        let [a, b, c] = section();
        let moment = 2e3;
        let force = |mp| split([a, b, c], [42e3, 92e3], mp).1;
        assert!((force(moment) * a.distance(b).min(b.distance(c)) - moment).abs() < 1e-8);
        assert_eq!(force(moment * 0.5) * 2., force(moment));
        for degrees in 1..180 {
            let theta = (degrees as f64).to_radians();
            let left = DVec3::Y * a.distance(b);
            let right = DVec3::new(0., theta.cos(), theta.sin()) * b.distance(c);
            let lever = left.cross(right).length() / left.distance(right);
            assert!(lever * force(moment) <= moment + 1e-8);
        }
    }
}
