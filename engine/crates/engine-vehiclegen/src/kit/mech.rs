//! How a mechanical part is fastened to the body: by its real bolts.
//!
//! A design's mechanical part lists every body node its mount beams reach (a web of 8 to 20
//! for one subframe). Written as fastenings, each is a point the reduction must give a node
//! of its own: the generated sedan spent 49 of its body's 133 structure nodes on mounts (a
//! reference car under half that), which left its sills and rails without the nodes of their own
//! stations. A kit vehicle writes a part's real hardware: [`bolts`] says how many, [`pick`]
//! which of the design's points they are.

use glam::DVec3;

/// How many fastenings hold the mechanical part `name` to the body (`None`: as the design
/// lists them).
pub fn bolts(name: &str) -> Option<usize> {
    Some(match name {
        // four body bolts and the two strut (or damper) tops: the design's subframe carries
        // its suspension
        n if n.starts_with("subframe") => 6,
        // a gearbox's cross member, bolted at its two ends
        "transmission" => 2,
        // two straps, two ends each
        "fuel_tank" => 4,
        // four feet (a rear bench: two at the cushion's front, two at the back's foot)
        n if n.starts_with("seat") => 4,
        // the cross-car beam's ends on the hinge pillars and two brackets on the cowl
        "dash" => 4,
        // two lower cushions, two upper brackets
        "radiator" => 4,
        // rubber hangers along the pipe
        "exhaust" => 4,
        "console" => 2,
        _ => return None,
    })
}

/// Two of a part's fastenings nearer than this are one to the reduction (its sites are
/// clusters of 0.15 m).
const APART: f64 = 0.15;

/// The `n` of `points` that are a part's bolts: the outermost of the pattern (farthest from
/// its middle: the corners hold the part; a point between two corners adds no hold), each at
/// least [`APART`] from those taken, a point off the centre plane with its image on the other
/// side when the list has it. Indices into `points`, in the list's order.
pub fn pick(points: &[DVec3], n: usize) -> Vec<usize> {
    // one of every place
    let mut uniq: Vec<usize> = Vec::new();
    for (i, p) in points.iter().enumerate() {
        if !uniq.iter().any(|&j| points[j].distance(*p) < 1e-3) {
            uniq.push(i);
        }
    }
    if uniq.len() <= n {
        return uniq;
    }
    let image = |i: usize| uniq.iter().copied().find(|&j| j != i && points[j].distance(DVec3::new(-points[i].x, points[i].y, points[i].z)) < 1e-3);
    let centre = uniq.iter().map(|&i| points[i]).sum::<DVec3>() / uniq.len() as f64;
    let mut order = uniq.clone();
    order.sort_by(|&a, &b| points[b].distance(centre).total_cmp(&points[a].distance(centre)).then(a.cmp(&b)));
    let mut taken: Vec<usize> = Vec::new();
    for i in order {
        if taken.len() >= n {
            break;
        }
        if taken.contains(&i) || taken.iter().any(|&j| points[j].distance(points[i]) < APART) {
            continue;
        }
        let pair = image(i).filter(|m| !taken.contains(m));
        if taken.len() + 1 + pair.is_some() as usize > n {
            continue;
        }
        taken.push(i);
        taken.extend(pair);
    }
    taken.sort_unstable();
    taken
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_takes_the_corners_in_pairs() {
        // a 3 x 3 grid across the centre plane: four bolts are its corners
        let pts: Vec<DVec3> = (0..9).map(|k| DVec3::new((k % 3) as f64 - 1.0, 0.0, (k / 3) as f64 - 1.0)).collect();
        let got = pick(&pts, 4);
        assert_eq!(got, vec![0, 2, 6, 8]);
        // repeated places count once; fewer places than bolts keeps them all
        assert_eq!(pick(&[DVec3::X, DVec3::X, DVec3::Z], 4), vec![0, 2]);
    }
}
