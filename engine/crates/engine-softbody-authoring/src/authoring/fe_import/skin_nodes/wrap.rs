//! Use the exposed wrap below the lamp. Keep the centre
//! crest, every mount and the budget for the existing mirrored pair.
use super::{DVec3, MIN_BEAM};

pub(super) fn crest(
    points: impl Iterator<Item = DVec3>,
    anchor: DVec3,
    seen: &[DVec3],
) -> Option<DVec3> {
    // Sample midway between the lower edge and the main impact band.
    // An upper diagonal can cut through the housing above this return.
    let floor = seen.iter().map(|p| p.y).fold(anchor.y, f64::min);
    let level = (floor + anchor.y) * 0.5;
    let dir = DVec3::new(1., 0., 1.);
    points
        .filter(|p| p.x > anchor.x && (p.y - level).abs() < MIN_BEAM / 2.)
        .filter(|p| {
            seen.iter().all(|q| {
                q.distance(*p) >= MIN_BEAM && q.distance(DVec3::new(-p.x, p.y, p.z)) >= MIN_BEAM
            })
        })
        .max_by(|a, b| a.dot(dir).total_cmp(&b.dot(dir)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_the_bend_below_the_lamp_and_clear_the_opposite_mount() {
        let anchor = DVec3::new(0.2, 0.5, 0.8);
        let side = DVec3::new(0.82, 0.5, 0.3);
        let turn = DVec3::new(0.70, 0.5, 0.55);
        let high = DVec3::new(0.76, 0.7, 0.60);
        let blocked = DVec3::new(-0.68, 0.5, 0.55);
        let points = [side, turn, high, anchor];
        assert_eq!(crest(points.into_iter(), anchor, &[]), Some(turn));
        assert_eq!(crest(points.into_iter(), anchor, &[blocked]), Some(side));
        assert!(crest([anchor, high].into_iter(), anchor, &[]).is_none());
    }
}
