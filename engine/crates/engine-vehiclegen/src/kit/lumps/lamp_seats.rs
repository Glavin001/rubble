//! The fitted box supplies only a sampling pattern. Each bond needs
//! an actual neighbour on both source surfaces before reduction.
use super::super::shape::Tri;
use super::{prim, DVec3};

pub(super) mod paired;

// Keep the original four independent seats. Seek the closest interface
// with at most a 30 mm air gap, one kit mount half-width. This is
// an experimental reach, not a measured adhesive thickness. Separate
// the candidates by the draft's minimum spring length for reduction.
const GAP: f64 = 0.03;
const SPACING: f64 = 0.12;

pub(super) fn seats(lamp: &Tri, cover: &Tri, seeds: &[DVec3]) -> Result<Vec<DVec3>, String> {
    if seeds.len() != 4 || seeds.iter().any(|s| !s.is_finite()) {
        return Err("expected four finite lamp seat seeds".into());
    }
    let mut points = vec![];
    for (source, other) in [(lamp, cover), (cover, lamp)] {
        let grid = prim::TriGrid::new(other, GAP);
        let used: std::collections::BTreeSet<_> = source.1.iter().flatten().copied().collect();
        for i in used {
            let v = source.0[i as usize];
            if let Some((d, w)) = grid.near(v) {
                if d <= GAP {
                    points.push((v + w) * 0.5);
                }
            }
        }
    }
    let mut seats: Vec<DVec3> = vec![];
    for &seed in seeds {
        let nearest = points
            .iter()
            .filter(|p| seats.iter().all(|q| p.distance(*q) >= SPACING))
            .min_by(|p, q| {
                p.distance_squared(seed)
                    .total_cmp(&q.distance_squared(seed))
            })
            .ok_or_else(|| {
                format!(
                    "only {} distinct lamp seats for {} grips from {} points",
                    seats.len(),
                    seeds.len(),
                    points.len()
                )
            })?;
        if nearest.distance(seed) > 0.30 {
            return Err(format!(
                "lamp seam exceeds local reach from {seed:.3?} to {nearest:.3?}"
            ));
        }
        seats.push(*nearest);
    }
    Ok(seats)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn panel(z: f64) -> Tri {
        let points = [[0., 0.], [0.4, 0.], [0., 0.2], [0.4, 0.2]];
        (
            points.map(|[x, y]| DVec3::new(x, y, z)).to_vec(),
            vec![[0, 1, 2], [1, 3, 2]],
        )
    }

    #[test]
    fn all_grips_are_shared_between_real_surfaces() {
        let lamp = panel(0.);
        let cover = panel(0.02);
        let fitted = seats(&lamp, &cover, &lamp.0).unwrap();
        assert_eq!(fitted.len(), 4);
        for (i, p) in fitted.iter().enumerate() {
            for source in [&lamp, &cover] {
                assert!(prim::nearest(*p, source).0 <= GAP / 2.);
            }
            assert!(fitted[..i].iter().all(|q| q.distance(*p) >= SPACING));
        }
        assert_eq!(fitted, seats(&cover, &lamp, &lamp.0).unwrap());
    }

    #[test]
    fn reject_incomplete_interfaces_and_unreferenced_points() {
        let lamp = panel(0.);
        let mut cover = panel(0.08);
        cover.0.extend(lamp.0.iter().copied());
        assert!(seats(&lamp, &cover, &lamp.0).is_err());
        let mut small = panel(0.);
        small.1.pop();
        assert!(seats(&small, &small, &lamp.0).is_err());
        assert!(seats(&lamp, &lamp, &[DVec3::ZERO; 4]).is_err());
        assert!(seats(&lamp, &lamp, &[DVec3::NAN; 4]).is_err());
    }
}
