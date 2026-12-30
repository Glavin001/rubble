//! A short tab facing into the vehicle can lose its only backing when B10
//! excludes a short grip-to-receiver span. The remaining link may point
//! *away* from the receiver, so an outward pull first compresses it. Add
//! support in the missing direction from the same carrier triangle. Keep
//! the original grip, break group, shared force and stiffness budgets and
//! strip width. This models a bearing direction, not another fastener.
use super::{DVec3, Draft, REACH};
use crate::authoring::fe_import::draft::MIN_BEAM;

pub(super) fn support(d: &Draft, to: DVec3, from: &[usize], targets: &[usize]) -> Option<usize> {
    let &[grip] = from else { return None };
    let distance = |i| d.p(i).distance(to);
    let &seat = targets
        .iter()
        .min_by(|&&a, &&b| distance(a).total_cmp(&distance(b)).then(a.cmp(&b)))?;
    if distance(seat) > REACH || d.len(grip, seat) >= MIN_BEAM {
        return None;
    }
    let axis = (d.p(seat) - d.p(grip)).try_normalize()?;
    let valid = |i| !d.has(grip, i) && d.len(grip, i) >= MIN_BEAM;
    let mut local = targets
        .iter()
        .copied()
        .filter(|&i| distance(i) <= 2. * REACH && valid(i));
    let leg = local.next()?;
    let alignment = |i| (d.p(i) - d.p(grip)).normalize().dot(axis);
    if local.next().is_some() || alignment(leg) > 0. || !d.has(seat, leg) {
        return None;
    }
    // Require a closed structural triangle and more axial than transverse
    // projection. Keep the same maximum grip-to-carrier span as ordinary
    // local hardware (one grip radius plus one carrier diameter).
    targets
        .iter()
        .copied()
        .filter(|&i| {
            valid(i)
                && distance(i) <= 3. * REACH
                && d.len(grip, i) <= 3. * REACH
                && d.has(seat, i)
                && d.has(leg, i)
                && alignment(i) > std::f64::consts::FRAC_1_SQRT_2
        })
        .max_by(|&a, &b| alignment(a).total_cmp(&alignment(b)).then(b.cmp(&a)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authoring::fe_import::coarse::BeamRole;

    #[test]
    fn a_short_receiver_needs_backing_only_when_the_local_leg_faces_away() {
        let mut d = Draft::default();
        let grip = d.node(1, "grip".into(), DVec3::ZERO, true);
        let [seat, leg, back, lateral, far] = [
            [0., 0., -0.08],
            [0., -0.27, 0.06],
            [0., -0.22, -0.32],
            [0.32, 0., -0.2],
            [0., 0., -0.48],
        ]
        .map(|p| d.node(0, format!("{p:?}"), p.into(), true));
        let to = -DVec3::Z * 0.04;
        let candidates = [seat, leg, lateral, far, back];
        let pick = |d: &Draft| support(d, to, &[grip], &candidates);
        assert!(d.plain(seat, leg, 0, BeamRole::Structure, None));
        for i in [back, lateral, far] {
            assert!(d.plain(seat, i, 0, BeamRole::Structure, None));
        }
        for i in [lateral, far] {
            assert!(d.plain(leg, i, 0, BeamRole::Structure, None));
        }
        assert_eq!(pick(&d), None, "missing leg, off-axis or too far away");
        assert!(d.plain(leg, back, 0, BeamRole::Structure, None));
        assert_eq!(pick(&d), Some(back));
        assert_eq!(support(&d, to, &[grip, leg], &candidates), None);
        d.move_node(leg, DVec3::new(0., -0.27, -0.06));
        assert_eq!(pick(&d), None, "existing leg already carries tension");
        d.move_node(leg, DVec3::new(0., -0.27, 0.06));
        d.move_node(seat, -DVec3::Z * MIN_BEAM);
        assert_eq!(pick(&d), None, "shortest legal link is already available");
    }
}
