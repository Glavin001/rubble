//! Fit thin steering racks and seat runners to their measured envelope and anchor the
//! lower rear cover on the external ridge instead of its bolt returns.
//! Both placements precede mass, mount, beam and collision-skin derivation.
use super::super::super::{
    classify::{Classification, Group},
    draft::{Draft, MIN_BEAM},
    mass,
    nodes::LUMP_HALF,
    summary::Summary,
};
use glam::DVec3;

// Two fitted faces can each round inward by half of draft::round's
// 0.1 mm grid spacing. Keep one more grid interval after that for the
// f32 rotation and translation at spawn. Equality in the local frame
// alone can put the spawned pair below the solver's clearance.
const FIT_GAP: f64 = super::SKIN_CLEARANCE as f64 + 2. / 1e4;

// Intended for fits with a structural front subframe and separate rack.
// A bundled subframe block needs a different treatment.
pub(crate) fn enabled(s: &Summary) -> bool {
    std::env::var("FE_FITTED_CONTACT").as_deref() == Ok("1")
        && s.model.parts.iter().any(|p| p.name == "subframe_front_c")
        && s.model
            .parts
            .iter()
            .any(|p| p.name == "lump_steering" && p.kind == "solid" && thin_rack(p.hi() - p.lo()))
}

fn thin_rack(size: DVec3) -> bool {
    size.min_element() > 0.
        && size.x.max(size.z) > 4. * size.y.max(size.z.min(size.x))
        && size.y < MIN_BEAM
}

pub(crate) fn half_floor(s: &Summary, group: &Group) -> f64 {
    if (group.name == "lump_steering" || group.name.starts_with("lump_seat"))
        && enabled(s)
        && group
            .parts
            .iter()
            .map(|&i| &s.model.parts[i])
            .any(|p| p.name.starts_with("lump_") && p.kind == "solid" && thin_rack(p.hi() - p.lo()))
    {
        // The measured shaft is much thinner than a generic box. Keep the
        // quantiles and the moment fit. As always, complete() only connects
        // eligible pairs, so short spans carry load through long diagonals.
        // The block generator's absolute minimum half-extent (kit/lumps.rs).
        return 0.02;
    }
    LUMP_HALF
}

// The seat assembly's mass can include the rails and brackets below the
// cushion. Its own contact volume must still end at the measured underside.
// Only constrain a frame that can retain the measured second moment.
pub(crate) fn seat_limit(s: &Summary, group: &Group, cy: f64, sigma: f64) -> f64 {
    if !group.name.starts_with("lump_seat") || !enabled(s) {
        return f64::INFINITY;
    }
    group
        .parts
        .iter()
        .map(|&i| &s.model.parts[i])
        .filter(|p| {
            p.name.starts_with("lump_seat_")
                && !p.name.contains("_mount")
                && p.kind == "solid"
                && !thin_rack(p.hi() - p.lo())
        })
        .map(|p| cy - p.lo().y)
        .filter(|free| *free >= sigma.max(LUMP_HALF))
        .fold(f64::INFINITY, f64::min)
}

// A floor cross-member hard point at the end of a longitudinal seat
// runner locates the bracket. The inertia box must not surround it.
// Declared hard points on the sampled side also locate its mirrored rail.
pub(crate) fn runner_limit(s: &Summary, group: &Group, c: DVec3, a: [f64; 3], sigma: f64) -> f64 {
    if !group.name.starts_with("lump_seat")
        || !enabled(s)
        || !group.parts.iter().any(|&i| {
            let p = &s.model.parts[i];
            let size = p.hi() - p.lo();
            p.kind == "solid" && thin_rack(size) && size.z > size.x
        })
    {
        return f64::INFINITY;
    }
    s.model
        .hard_points
        .iter()
        .filter(|p| p.name.starts_with("declared_floor_cross_member_"))
        .map(|p| DVec3::from_array(p.pos_m))
        .filter(|p| (p.x.abs() - c.x.abs()).abs() < a[0] && (p.y - c.y).abs() < a[1])
        .map(|p| (p.z - c.z).abs() - FIT_GAP)
        .filter(|free| *free >= sigma.max(LUMP_HALF))
        .fold(f64::INFINITY, f64::min)
}

// The whole powertrain and battery are each spread into a rectangular
// inertia frame. They cannot own the same space. Fit the transverse engine
// envelope up to the inboard battery face if their other spans overlap.
// Use the battery frame that will actually be built. The usual moment fit
// runs afterwards and the ordinary lint must still certify the result.
pub(crate) fn battery_bay(
    s: &Summary,
    cls: &Classification,
    g: usize,
    c: DVec3,
    sig2: [f64; 3],
    a: &mut [f64; 3],
) {
    if cls.groups[g].name != "engine"
        || !enabled(s)
        || !cls.groups[g]
            .parts
            .iter()
            .any(|&i| s.model.parts[i].name == "lump_powertrain")
    {
        return;
    }
    let Some(b) = cls.groups.iter().position(|x| x.name == "lump_battery") else {
        return;
    };
    if let Some(bat) = mass::lump_frame(s, cls, b) {
        a[0] = bay_width(a, c, sig2[0].sqrt(), bat.a, DVec3::from_array(bat.c));
    }
}

fn bay_width(a: &[f64; 3], c: DVec3, sigma: f64, b: [f64; 3], bc: DVec3) -> f64 {
    let sep = (c - bc).abs();
    if sep.y >= a[1] + b[1] || sep.z >= a[2] + b[2] {
        return a[0];
    }
    let free = sep.x - b[0] - FIT_GAP;
    if free >= sigma.max(LUMP_HALF) && free < a[0] {
        free
    } else {
        a[0]
    }
}

fn ridge(anchor: DVec3, points: impl Iterator<Item = DVec3>) -> Option<DVec3> {
    points
        .filter(|p| {
            (p.x - anchor.x).abs() < super::super::super::skin::ON_SURFACE / 2.
                && (p.y - anchor.y).abs() < MIN_BEAM
                && p.y >= anchor.y
        })
        .min_by(|a, b| a.z.total_cmp(&b.z))
}

pub(crate) fn cover(s: &Summary, d: &mut Draft) -> Result<(), String> {
    if !enabled(s) {
        return Ok(());
    }
    let Some(i) = s
        .model
        .parts
        .iter()
        .position(|p| p.name == "bumper_cover_rear_c")
    else {
        return Ok(());
    };
    let Some(bar) = s
        .model
        .parts
        .iter()
        .find(|p| p.name == "bumper_beam_rear_c")
    else {
        return Ok(());
    };
    for index in 0..d.nodes.len() {
        let n = &d.nodes[index];
        if d.groups[n.group].name != "bumper_R" || !n.contact {
            continue;
        }
        let key = &n.name;
        let anchor = d.p(index);
        if anchor.y >= bar.lo().y
            || anchor.z <= bar.hi().z
            || anchor.x >= bar.hi().x
            || anchor.x <= bar.lo().x
        {
            continue;
        }
        let point = ridge(anchor, s.part_nodes(i).map(|j| s.pos(j)))
            .ok_or_else(|| format!("no cover ridge above {key}"))?;
        if point.z >= bar.lo().z {
            return Err(format!("rear cover at {key} still inside reinforcement"));
        }
        if d.of(d.nodes[index].group)
            .iter()
            .any(|&j| j != index && d.p(j).distance(point) < MIN_BEAM)
        {
            return Err(format!(
                "rear cover at {key} would approach another node too closely"
            ));
        }

        d.move_node(index, point);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Optional preflight for the locally fitted recipe. This only reads the source
    // summaries. A full rig export must separately pass every loaded solver check.
    #[test]
    #[ignore = "FE_FITTED_CONTACT=1 and KIT_FIT_SUMMARY=/absolute/path/to/summary"]
    fn fitted_mass_frames() {
        use super::super::super::super::{classify, kit_car};
        let root = std::env::var("KIT_FIT_SUMMARY").expect("set KIT_FIT_SUMMARY");
        let mut s = Summary::load(std::path::Path::new(&root)).unwrap();
        assert!(
            enabled(&s),
            "expected a fitted rack on a structural front subframe"
        );
        // Use generic fit hints even when the CLI supplied kit_midsize as its entry point.
        s.model.name = "kit_fit".into();
        let cls = classify::classify(&s, &kit_car::hints(&s)).unwrap();
        let mut frames = std::collections::BTreeMap::new();
        for (g, group) in cls
            .groups
            .iter()
            .enumerate()
            .filter(|(_, gr)| gr.name == "engine" || gr.name.starts_with("lump_"))
        {
            let f = mass::lump_frame(&s, &cls, g).unwrap();
            let m = 8. * f.corner_kg + 2. * f.axis_kg.iter().sum::<f64>() + f.centre_kg;
            assert!((m - f.m).abs() < 1e-8 && f.centre_kg > 0., "{}", group.name);
            for k in 0..3 {
                let moment = (8. * f.corner_kg + 2. * f.axis_kg[k]) * f.a[k].powi(2);
                assert!(
                    (moment - f.m * f.sigma[k].powi(2)).abs() < 1e-8,
                    "{} axis {k}",
                    group.name
                );
            }
            let seat = seat_limit(&s, group, f.c[1], f.sigma[1]);
            assert!(f.a[1] <= seat, "{} extends below its source", group.name);
            let runner = runner_limit(&s, group, DVec3::from_array(f.c), f.a, f.sigma[2]);
            assert!(f.a[2] <= runner, "{} overlaps a floor bracket", group.name);
            frames.insert(group.name.clone(), f);
        }
        let engine = &frames["engine"];
        let battery = &frames["lump_battery"];
        assert!((engine.c[0] - battery.c[0]).abs() >= engine.a[0] + battery.a[0] + FIT_GAP - 1e-8);
        assert!(frames["lump_steering"].a[1] < LUMP_HALF);
    }

    #[test]
    fn thin_rack_checks_geometry_in_both_directions() {
        assert!(thin_rack(DVec3::new(1.0, 0.040, 0.110)));
        assert!(thin_rack(DVec3::new(0.070, 0.040, 0.360)));
        assert!(!thin_rack(DVec3::new(0.450, 0.400, 0.540)));
        assert!(!thin_rack(DVec3::new(0., 0.040, 0.360)));
    }

    #[test]
    fn reserve_only_overlapping_space_within_moment_limit() {
        let a = [0.38, 0.25, 0.20];
        let b = [0.10, 0.09, 0.08];
        let try_fit = |p| bay_width(&a, DVec3::ZERO, 0.27, b, p);
        let side = DVec3::X * 0.42;
        assert_eq!(try_fit(side), try_fit(-side));
        assert!((try_fit(side) + b[0] + FIT_GAP - side.x).abs() < 1e-10);
        // Rounding the two faces and then translating in single precision
        // must still leave the solver's full gap (even at an arena edge).
        let placed = |x: f64| {
            let q = super::super::super::super::draft::round(x * DVec3::X);
            q.x as f32 + 16.
        };
        assert!(placed(side.x - b[0]) - placed(try_fit(side)) > super::super::SKIN_CLEARANCE);
        // No interference, or too little space to carry the source inertia.
        for p in [DVec3::X, side + DVec3::Y, side + DVec3::Z, side * 0.8] {
            assert_eq!(try_fit(p), a[0]);
        }
    }

    #[test]
    fn steering_brackets_span_both_sides_with_the_same_six_ties() {
        use super::super::super::super::coarse::BeamRole;
        let mut d = Draft::default();
        for x in [-0.5, 0.5] {
            for y in [-0.02, 0.02] {
                for z in [-0.055, 0.055] {
                    d.node(0, format!("corner{x}-{y}-{z}"), DVec3::new(x, y, z), true);
                }
            }
        }
        for p in [
            DVec3::Y * 0.02,
            -DVec3::Y * 0.02,
            DVec3::Z * 0.055,
            -DVec3::Z * 0.055,
        ] {
            d.node(0, format!("axis{p}"), p, true);
        }
        let mount = d.node(1, "carrier".into(), DVec3::Y * 0.3, true);
        let at = DVec3::new(-0.22, 0.01, -0.05);
        let left = bracket(&d, 0, 1, at).unwrap();
        assert_eq!(left.len(), 6);
        for &i in &left {
            assert!(d.p(i).x <= 0.);
            assert!(d.plain(i, mount, 0, BeamRole::Mount, None));
        }
        let right = bracket(&d, 0, 1, at + DVec3::X * 0.44).unwrap();
        assert_eq!(right.len(), 6);
        assert!(right.iter().all(|&i| d.p(i).x >= 0. && !left.contains(&i)));
        assert!(bracket(&d, 0, 1, at + DVec3::Y * 0.4).is_none());
    }

    #[test]
    fn rear_ridge_stays_on_its_own_side_of_the_measured_skin() {
        let anchor = DVec3::new(0.31, 0.33, -3.27);
        let fascia = DVec3::new(0.30, 0.40, -3.44);
        let far_side = DVec3::new(-0.31, 0.40, -3.49);
        let boot = DVec3::new(0.31, 0.65, -3.47);
        let points = [anchor, fascia, far_side, boot];
        assert_eq!(ridge(anchor, points.into_iter()), Some(fascia));
        assert!(ridge(anchor, [far_side, boot].into_iter()).is_none());
    }
}

// Two nearest points on a slender shaft can lie on the same middle section for
// *both* brackets, leaving both ends unsupported. Keep the six site links and
// centre tie, spreading them across the two sections straddling each bracket.
// Prefer as-yet unsupported middle points, so the second bracket supports the
// opposite side of that section. A column attachment above the shaft keeps
// the conventional three-direction fan.
pub(crate) fn rack(
    d: &Draft,
    site: &super::super::super::hardware::Site,
    count: usize,
) -> Option<Vec<usize>> {
    if d.groups[site.g].name != "lump_steering"
        || !site.from_fe
        || count != 6
        || std::env::var("FE_FITTED_CONTACT").as_deref() != Ok("1")
    {
        return None;
    }
    bracket(d, site.g, site.to, DVec3::from_array(site.at))
}

fn bracket(d: &Draft, g: usize, to: usize, at: DVec3) -> Option<Vec<usize>> {
    let nodes: Vec<_> = d
        .of(g)
        .into_iter()
        .filter(|&i| d.nodes[i].contact && !d.rigid.contains(&i))
        .collect();
    let (lo, hi) = nodes.iter().fold(
        (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
        |(lo, hi), &i| (lo.min(d.p(i)), hi.max(d.p(i))),
    );
    if !thin_rack(hi - lo)
        || (hi - lo).x < (hi - lo).z
        || at.y < lo.y
        || at.y > hi.y
        || at.x < lo.x
        || at.x > hi.x
    {
        return None;
    }
    let mid = (lo.x + hi.x) * 0.5;
    let end = if at.x > mid { hi.x } else { lo.x };
    let mut outer: Vec<_> = nodes.iter().copied().filter(|&i| d.p(i).x == end).collect();
    let mut inner: Vec<_> = nodes
        .iter()
        .copied()
        .filter(|&i| (d.p(i).x - mid).abs() < 1e-4)
        .collect();
    if outer.len() != 4 || inner.len() != 4 {
        return None;
    }
    let used = |i| d.beams.iter().any(|b| b.a == i && d.nodes[b.b].group == to);
    inner.sort_by(|&a, &b| {
        used(a)
            .cmp(&used(b))
            .then(d.p(a).distance(at).total_cmp(&d.p(b).distance(at)))
            .then(a.cmp(&b))
    });
    outer.extend_from_slice(&inner[..2]);
    Some(outer)
}
