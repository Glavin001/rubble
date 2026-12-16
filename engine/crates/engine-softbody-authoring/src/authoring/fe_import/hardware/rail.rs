//! Experimental front reinforcement load path. Spread-picking across all
//! carrier nodes can turn a bolt at a rail tip into a tension link to the
//! radiator centre post. In an offset hit it restrains both ends of the bar.
//! Allow a cluster diameter around the carrier joint for coarse supports.
//! This reach is a spatial reduction assumption, never a fastener rating.
use super::{Draft, BUMPER_CLUSTER_M, MIN_BEAM};
use glam::DVec3;

pub(super) fn select(
    d: &Draft,
    joint: DVec3,
    held: &[usize],
    targets: &mut Vec<usize>,
    count: usize,
) {
    let nearby: Vec<_> = targets
        .iter()
        .copied()
        .filter(|&i| d.p(i).distance(joint) <= 2. * BUMPER_CLUSTER_M)
        .collect();
    // A sparse layout may have too few distinct, legal pairs here. Leave
    // that site's original search intact, never strand a rail attachment.
    // The normal spread pick and axial proof sharing still run afterwards.
    if held.iter().all(|&f| {
        nearby
            .iter()
            .filter(|&&t| !d.has(f, t) && d.len(f, t) >= MIN_BEAM)
            .count()
            >= count
    }) {
        *targets = nearby;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclude_centre_only_when_the_joint_can_retain_its_whole_fan() {
        let mut d = Draft::default();
        let joint = DVec3::X * 0.51;
        let end = d.node(1, "end".into(), joint, true);
        let tip = d.node(0, "tip".into(), joint - DVec3::Z * 0.02, true);
        let rail = d.node(0, "rail".into(), joint - DVec3::Z * 0.18, true);
        let upper = d.node(0, "upper".into(), joint + DVec3::Y * 0.22, true);
        let lower = d.node(0, "lower".into(), joint - DVec3::Y * 0.17, true);
        let centre = d.node(0, "centre".into(), DVec3::ZERO, true);
        let mut sparse = vec![tip, rail, upper, centre];
        select(&d, joint, &[end], &mut sparse, 3);
        assert_eq!(sparse, [tip, rail, upper, centre]);
        let mut full = vec![tip, rail, upper, lower, centre];
        select(&d, joint, &[end], &mut full, 3);
        assert_eq!(full, [tip, rail, upper, lower]);
        let picked = super::super::spread_pick(&d, end, &full, 3, 0.6, MIN_BEAM);
        assert_eq!(picked.len(), 3);
        assert!(!picked.contains(&tip));
    }
}
