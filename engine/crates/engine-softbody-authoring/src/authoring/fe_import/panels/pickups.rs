use super::super::draft::{dir_tensor, spread, MIN_BEAM};
use super::{DVec3, Draft};
use crate::authoring::lint::HARDWARE_REACH;

/// fitted::weld_touching emits actual bolt positions. If the only rail
/// cluster would collapse a lamp to one point, retain its bolt locations.
/// Equally apportion one P3 load envelope between them, then let clips::share
/// distribute each bolt's share over the directions of its own mount.
pub(super) fn individual_bolts(points: &[DVec3]) -> Result<(Vec<DVec3>, f64), String> {
    if points.len() < 3
        || points
            .iter()
            .enumerate()
            .any(|(i, p)| points[..i].iter().any(|q| p.distance(*q) < 0.0001))
    {
        return Err("expected at least three distinct lamp bolt locations".into());
    }
    Ok((points.to_vec(), 1. / points.len() as f64))
}

/// At a flush joint the two closest panel samples can each be inside
/// MIN_BEAM of a carrier node. Keep both legal diagonals and complete the
/// fan on the next patch of the same sheet. Keep the receiving end inside
/// N12 and allow one patch diameter on the sheet, as for cover tabs.
/// Require full rank. This local joint need not brace the sheet on its own.
pub(super) fn complete(
    d: &Draft,
    at: DVec3,
    panel: &[usize],
    carrier: &[usize],
    pairs: &mut Vec<(usize, usize)>,
) {
    let reach = f64::from(HARDWARE_REACH);
    for &a in panel.iter().skip(2) {
        if d.p(a).distance(at) > 2. * reach {
            break;
        }
        for &b in carrier {
            if d.p(b).distance(at) <= reach
                && !d.has(a, b)
                && (MIN_BEAM..=2. * reach).contains(&d.len(a, b))
            {
                pairs.push((a, b));
            }
        }
        if pairs.len() >= 3
            && spread(dir_tensor(pairs.iter().map(|&(a, b)| d.p(a) - d.p(b)))).0 > f64::EPSILON
        {
            return;
        }
    }
    pairs.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_bolts_keep_their_positions_without_multiplying_the_rating() {
        let bolts = [0., 0.05, 0.10, 0.15].map(|a| DVec3::X * a);
        assert_eq!(super::super::hardware::cluster(&bolts, MIN_BEAM).len(), 1);
        let (sites, share) = individual_bolts(&bolts).unwrap();
        assert_eq!(sites, bolts);
        assert_eq!(sites.len() as f64 * share * 12000., 12000.);
        assert!(individual_bolts(&[bolts[0], bolts[1], bolts[0]]).is_err());
        assert!(individual_bolts(&bolts[..2]).is_err());
    }

    #[test]
    fn complete_without_moving_either_skin_or_using_a_remote_support() {
        let mut d = Draft::default();
        let panel = [
            DVec3::new(0., 0., -0.055),
            DVec3::new(0.12, 0.06, -0.045),
            DVec3::new(0., 0.20, 0.),
            DVec3::new(0.40, 0., 0.),
        ]
        .map(|p| d.node(0, String::new(), p, true));
        let carrier =
            [DVec3::ZERO, DVec3::new(0.12, 0.06, 0.)].map(|p| d.node(1, String::new(), p, true));
        let original = [(panel[0], carrier[1]), (panel[1], carrier[0])];
        let mut pairs = original.to_vec();
        complete(&d, DVec3::ZERO, &panel, &carrier, &mut pairs);
        assert_eq!(&pairs[..2], &original);
        assert_eq!(pairs.len(), 4);
        assert!(pairs
            .iter()
            .all(|&(a, b)| (MIN_BEAM..=0.3).contains(&d.len(a, b))));
        let mut sparse = original.to_vec();
        complete(
            &d,
            DVec3::ZERO,
            &[panel[0], panel[1], panel[3]],
            &carrier,
            &mut sparse,
        );
        assert!(sparse.len() < 3);
        for &i in &panel {
            let p = d.p(i);
            d.move_node(i, DVec3::new(p.x, p.y, 0.));
        }
        let mut flat = original.to_vec();
        complete(&d, DVec3::ZERO, &panel, &carrier, &mut flat);
        assert!(flat.len() < 3);
    }
}
