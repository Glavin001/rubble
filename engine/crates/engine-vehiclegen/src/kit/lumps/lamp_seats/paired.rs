//! Experimental four-tab layout for wraparound front lamps. Keep a pair
//! near each end of the lamp. An independent link at a box corner over
//! empty space can rotate like a long arm even while the spring stays taut.
//! The sampling pattern and reach are assumptions, not surveyed hardware.
use super::{DVec3, Tri, GAP, SPACING};

// Only indexed samples represent the finished part. Require nearby samples
// on BOTH sides of the seam. A large unrefined face can fail this screen.
fn samples(mesh: &Tri) -> Result<Vec<DVec3>, String> {
    let ids: std::collections::BTreeSet<_> = mesh.1.iter().flatten().collect();
    ids.into_iter()
        .map(|&i| {
            mesh.0
                .get(i as usize)
                .copied()
                .filter(|p| p.is_finite())
                .ok_or_else(|| format!("invalid lamp interface vertex {i}"))
        })
        .collect()
}

pub(in crate::kit::lumps) fn seats(
    lamp: &Tri,
    cover: &Tri,
    seeds: &[DVec3],
) -> Result<Vec<DVec3>, String> {
    if seeds.len() != 4 || seeds.iter().any(|p| !p.is_finite()) {
        return Err("expected four finite lamp seat seeds".into());
    }
    let mut fascia = samples(cover)?;
    fascia.sort_by(|a, b| a.x.total_cmp(&b.x));
    let mut seam = Vec::new();
    for a in samples(lamp)? {
        let first = fascia.partition_point(|p| p.x < a.x - GAP);
        for &b in fascia[first..].iter().take_while(|p| p.x <= a.x + GAP) {
            let gap = a.distance(b);
            if gap <= GAP {
                seam.push(((a + b) * 0.5, gap));
            }
        }
    }
    // The box corners arrive in order of closeness to the cover. Begin
    // with the nearest one and its most distant partner. For each return
    // minimize the joint pitch plus gap at its nearer end. The secondary
    // corner bounds the search, but is not itself a seat on the panel.
    let other = (1..4)
        .max_by(|&i, &j| {
            seeds[i]
                .distance_squared(seeds[0])
                .total_cmp(&seeds[j].distance_squared(seeds[0]))
        })
        .unwrap();
    let mut points = [DVec3::ZERO; 4];
    let mut chosen = Vec::new();
    for i in [0, other].into_iter().chain((1..4).filter(|&i| i != other)) {
        let seed = seeds[i];
        let end = (chosen.len() >= 2).then(|| {
            [points[0], points[other]]
                .into_iter()
                .min_by(|a, b| a.distance(seed).total_cmp(&b.distance(seed)))
                .unwrap()
        });
        let score = |(p, g): &(DVec3, f64)| p.distance(end.unwrap_or(seed)) + g;
        let &(p, _) = seam
            .iter()
            .filter(|(p, _)| {
                // The reduction clusters points at or below one pitch.
                p.distance(seed) <= 0.30 && chosen.iter().all(|q| p.distance(*q) > SPACING)
            })
            .min_by(|a, b| {
                score(a)
                    .total_cmp(&score(b))
                    .then(a.0.x.abs().total_cmp(&b.0.x.abs()))
                    .then(a.0.y.total_cmp(&b.0.y))
                    .then(a.0.z.total_cmp(&b.0.z))
            })
            .ok_or_else(|| format!("no distinct lamp grip near {seed:.3?}"))?;
        points[i] = p;
        chosen.push(p);
    }
    Ok(points.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strip(z: f64) -> Tri {
        let vertices = [0., 0.13, 0.28, 0.41, 0.54].map(|x| DVec3::new(x, x * x, z));
        (vertices.to_vec(), vec![[0, 1, 2], [2, 3, 4]])
    }

    #[test]
    fn paired_uses_both_returns_and_ignores_unindexed_points() {
        let a = strip(0.);
        let mut b = strip(0.02);
        b.0.extend(a.0.iter().copied());
        let seeds = [a.0[0], a.0[1], a.0[4], a.0[3]];
        let seats = seats(&a, &b, &seeds).unwrap();
        for (&p, &seed) in seats.iter().zip(&seeds) {
            assert_eq!(p, seed + DVec3::Z * 0.01);
        }
    }

    #[test]
    fn paired_rejects_missing_or_invalid_seams() {
        let a = strip(0.);
        let mut b = strip(0.04);
        let seeds = &a.0[..4];
        assert!(seats(&a, &b, seeds).is_err());
        b = strip(0.01);
        b.1.pop();
        assert!(seats(&a, &b, seeds).is_err());
        b.1.push([2, 3, 5]);
        assert!(seats(&a, &b, seeds).is_err());
    }

    #[test]
    fn never_offer_two_grips_that_the_reducer_will_merge() {
        let mut a = strip(0.);
        a.0[1] = DVec3::X * SPACING;
        a.1 = vec![[0, 1, 2], [1, 2, 3]];
        assert!(seats(&a, &a, &a.0[..4]).is_err());
    }
}
