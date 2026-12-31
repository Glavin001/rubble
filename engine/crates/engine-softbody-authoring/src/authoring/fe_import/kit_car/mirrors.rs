//! The midsize door's existing trim allowance includes its mirror. Split
//! that mass between a pivot and the housing, leaving the fixed pad on the door.
//! Dimensions are landmarks on the stock coachwork in metres (left side).
use super::super::coarse::*;

// The two inboard points form the vertical folding axis. The hull has four
// additional points at the front lip, tip, glass root and lower rear edge.
const SHELL: [[f64; 3]; 6] = [
    [0.900, 0.864, -0.655],
    [0.900, 1.004, -0.655],
    [1.010, 0.950, -0.630],
    [1.094, 1.007, -0.696],
    [0.946, 0.973, -0.775],
    [1.060, 0.929, -0.786],
];
const FACES: [[usize; 3]; 8] = [
    [0, 2, 1],
    [0, 1, 4],
    [0, 5, 2],
    [0, 4, 5],
    [1, 2, 3],
    [1, 3, 4],
    [2, 5, 3],
    [3, 5, 4],
];
// Trial parameters, pending measured assembly mass and pull/torque curves.
// Force limits describe independent fuse links. One failed link releases
// its site, never the other end of the pivot or the opposite side.
const MASS: f64 = 1.2;
const PIN_N: f64 = 2000.;
const DETENT_N: f64 = 1100.;
/// The housing, 3 mm of plastic (25 MPa) round 0.15 m, folds at this along its length.
const HOUSING_N: f64 = engine_vehiclegen::kit::loose::crush(3.0e-3, 25e6, 3.68);

fn link(
    part: &str,
    a: String,
    b: String,
    role: BeamRole,
    site: Option<(&str, f64, f64)>,
) -> CoarseBeam {
    CoarseBeam {
        a,
        b,
        part: part.into(),
        role,
        kind: BeamKind::Normal,
        yield_n: None,
        break_n: site.map(|s| s.1),
        k: site.map(|s| s.2),
        break_group: site.map(|s| format!("{part}_{}", s.0)),
        deform_group: None,
        deform_limit: None,
        deform_limit_expansion: None,
        break_at_expansion: false,
        tension_yield_n: None,
        sheet_sites: None,
        precompression: None,
    }
}

pub(super) fn apply(car: &mut CoarseCar, notes: &mut Vec<String>) -> Result<(), String> {
    for (side, sign) in [('l', 1.), ('r', -1.)] {
        let door = format!("door_F{}", side.to_ascii_uppercase());
        let part = format!("mirror_{side}");
        let zone = car
            .parts
            .iter()
            .find(|p| p.name == door)
            .ok_or("missing mirror carrier")?
            .zone;
        let carrier = |suffix: &str| format!("df{side}{suffix}");
        let node = |i: usize| format!("m{side}{i}");
        let mass: f64 = car
            .nodes
            .iter()
            .filter(|n| n.part == door)
            .map(|n| n.mass)
            .sum();
        if mass <= MASS {
            return Err(format!("{door} lacks mirror mass allowance"));
        }
        for n in car.nodes.iter_mut().filter(|n| n.part == door) {
            n.mass *= (mass - MASS) / mass;
        }
        car.parts.push(CoarsePart {
            name: part.clone(),
            class: PartClass::Other,
            zone,
            self_group: None,
        });
        for (i, [x, y, z]) in SHELL.into_iter().enumerate() {
            car.nodes.push(CoarseNode {
                name: node(i),
                part: part.clone(),
                pos: [sign * x, y, z],
                mass: MASS / SHELL.len() as f64,
                contact: true,
                zone: None,
            });
            for j in 0..i {
                car.beams
                    .push(link(&part, node(j), node(i), BeamRole::Brace, None));
            }
        }
        for mut face in FACES {
            if sign < 0. {
                face.swap(1, 2);
            }
            car.triangles.push(CoarseTri {
                nodes: face.map(node),
                part: part.clone(),
                inner: false,
                break_group: None,
            });
        }
        // Two independently anchored pins constrain five rigid degrees of
        // freedom. The off-axis detent releases the sixth under torque.
        for (i, site) in [(0, "lower"), (1, "upper")] {
            for suffix in ["0", "10", "s2", "rg1"] {
                let target = carrier(suffix);
                if !car.nodes.iter().any(|n| n.part == door && n.name == target) {
                    return Err(format!("missing {door} anchor {target}"));
                }
                car.beams.push(link(
                    &part,
                    node(i),
                    target,
                    BeamRole::Hinge,
                    Some((site, PIN_N, 90_000.)),
                ));
            }
        }
        car.beams.push(link(
            &part,
            node(3),
            carrier("s2"),
            BeamRole::Latch,
            Some(("detent", DETENT_N, 60_000.)),
        ));
        // After the detent lets go, rotation still works against the hinge.
        // A short elastic stroke followed by plastic slip approximates that
        // resistance. It belongs to the lower pin and leaves with it, so it
        // cannot tether a separated housing to the door.
        let mut friction = link(&part, node(5), carrier("10"), BeamRole::Hinge, None);
        friction.break_group = Some(format!("{part}_lower"));
        friction.k = Some(40_000.);
        // 7.5 mm of elastic stroke at the link before sliding. Its moment
        // arm changes as the housing rotates, so friction alone cannot
        // represent an end stop.
        friction.yield_n = Some(300.);
        car.beams.push(friction);
        // The forward travel stop bears against the top of the carrier.
        // At this height tip-to-anchor length falls from 358 mm at rest
        // to 265 mm at about 56 degrees forward. Rearward folding stays
        // clear. Give the stop compliance, not an angle clamp. It can only
        // push and is discarded with the lower pivot like its slip link.
        let mut stop = link(&part, node(3), carrier("0"), BeamRole::Hinge, None);
        stop.kind = BeamKind::Support;
        stop.break_group = Some(format!("{part}_lower"));
        stop.k = Some(20_000.);
        stop.precompression = Some(0.74);
        car.beams.push(stop);
        let (nodes, links) = super::loose::gives::frame_of(car, &part);
        super::loose::gives::give(car, &nodes, &links, HOUSING_N);
        notes.push(format!("{part}: transferred {MASS} kg from {door} trim to six collidable points after reduction"));
    }
    car.validate()
}
