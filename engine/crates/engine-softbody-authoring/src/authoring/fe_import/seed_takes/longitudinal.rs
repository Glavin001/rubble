//! On fitted unibodies the mount and declared points can consume the
//! structure count before a single member station is taken. The declared
//! points arrive in part name order. Cutting that list leaves the sills
//! and rear rails without chords, even though their actual points exist.
//! Keep the continuous lower load path from front rails through torque
//! boxes to sills and rear rails before sampling other declared points.
//! Hardware sites, other kinds of hard point and the count stay fixed.

use super::super::summary::HardPoint;

pub(super) fn prioritize(points: &mut [&HardPoint]) {
    let declared = |p: &&HardPoint| p.name.starts_with("declared_");
    let mut ordered: Vec<_> = points.iter().copied().filter(declared).collect();
    ordered.sort_by_key(|p| {
        ![
            "declared_front_rail_",
            "declared_rail_root_torque_box_",
            "declared_rear_rail_",
            "declared_sill_",
        ]
        .iter()
        .any(|prefix| p.name.starts_with(prefix))
    });
    for (slot, p) in points.iter_mut().filter(|p| declared(p)).zip(ordered) {
        *slot = p;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lower_load_path_keeps_its_sites_at_a_budget_cut() {
        let source = [
            "declared_body_side_outer_l_0",
            "declared_front_rail_l_0",
            "hub_link",
            "declared_parcel_shelf_c_0",
            "declared_rail_root_torque_box_l_0",
            "declared_rear_rail_c_0",
            "declared_sill_l_0",
            "declared_sill_l_1",
        ]
        .map(|name| HardPoint {
            name: name.to_string(),
            part: 1,
            pos_m: [0.; 3],
        });
        let mut points: Vec<_> = source.iter().collect();
        prioritize(&mut points);
        // The hub link keeps its slot. Both declared sets remain stable.
        for (p, index) in points.into_iter().zip([1, 4, 2, 5, 6, 7, 0, 3]) {
            assert!(std::ptr::eq(p, &source[index]));
        }
    }
}
