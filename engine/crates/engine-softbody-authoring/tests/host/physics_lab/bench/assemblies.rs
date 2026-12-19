//! Complete load paths. Ratings here are synthetic, in newtons. Each series
//! pair has an actual free bearing node between hardware and sheet, so losing
//! the sheet and losing the hardware leave different objects attached.
use super::*;
use std::ops::Range;

pub(super) fn cases(record: bool) -> Vec<Report> {
    vec![
        bracket(record, 1, 1.),
        bracket(record, 3, -1.),
        closure(record, 1.),
        coupon(
            record,
            "Joint · normal pull",
            Vec3::Y,
            false,
            [1500., 240.],
            1,
            1.,
        ),
        coupon(
            record,
            "Joint · lap shear",
            Vec3::X,
            false,
            [240., 1500.],
            1,
            1.,
        ),
        coupon(
            record,
            "Joint · peel gradient",
            Vec3::Y,
            true,
            [1500., 240.],
            1,
            1.,
        ),
        coupon(
            record,
            "Joint · mixed pull",
            Vec3::new(0.8, 0.6, 0.),
            true,
            [240., 1500.],
            3,
            -1.,
        ),
    ]
}

const K: f32 = 100_000.;

struct Site {
    bearing: usize,
    hardware: Range<usize>,
    sheet: Range<usize>,
}

impl Site {
    fn install(
        rig: &mut Rig,
        anchor: usize,
        grip: usize,
        ratings: [f32; 2],
        copies: usize,
        c: f32,
    ) -> Self {
        assert!(copies > 0 && ratings.iter().all(|s| s.is_finite() && *s > 0.));
        let bearing = rig.point((rig.points[anchor].0 + rig.points[grip].0) * 0.5, false);
        let n = copies as f32;
        let start = rig.beams.len();
        for (a, b, limit, role) in [
            (anchor, bearing, ratings[0], "Fastener"),
            (bearing, grip, ratings[1], "Sheet tab"),
        ] {
            for _ in 0..copies {
                rig.link(a, b, K / n, c / n, INF, limit / n, role);
            }
        }
        Self {
            bearing,
            hardware: start..start + copies,
            sheet: start + copies..start + 2 * copies,
        }
    }

    fn failures(&self, r: &Run) -> [usize; 2] {
        [&self.hardware, &self.sheet]
            .map(|ids| r.s.beams[ids.clone()].iter().filter(|b| b.broken).count())
    }
}

// Declare ownership after release up front. Even a slack cross brace
// between the two pairs would be an unintended tether under later motion.
fn cut_errors(beams: &[Beam], detached: &[usize], expected: &[usize]) -> usize {
    beams
        .iter()
        .enumerate()
        .filter(|(i, b)| {
            let crosses = detached.contains(&(b.a as usize)) != detached.contains(&(b.b as usize));
            crosses != expected.contains(i)
        })
        .count()
}

#[test]
fn cut_rejects_a_hidden_brace() {
    let mut rig = Rig::default();
    let a = rig.point(Vec3::ZERO, true);
    let b = rig.point(Vec3::X, false);
    let site = Site::install(&mut rig, a, b, [240., 1500.], 1, 0.);
    let free = [b, site.bearing];
    assert_eq!(cut_errors(&rig.beams, &free, &[0]), 0);
    rig.link(a, b, K, 0., INF, INF, "Accidental brace");
    assert_eq!(cut_errors(&rig.beams, &free, &[0]), 1);
}

// Four inclined paths terminate on a freely moving lug. The two opposite
// sheet tabs can fail before the other two fasteners. Under pure axial load
// reflection symmetry cancels every lateral component. A site carrying T
// extends 2T/K. Its axial contribution is T times the current direction cosine.
fn bracket(record: bool, copies: usize, sign: f32) -> Report {
    let mut rig = Rig::default();
    let axis = sign * Vec3::Y;
    let lug = rig.point(axis * 0.16, false);
    let mut anchors = Vec::new();
    let mut sites = Vec::new();
    for (i, u) in [Vec3::X, -Vec3::X, Vec3::Z, -Vec3::Z]
        .into_iter()
        .enumerate()
    {
        let anchor = rig.point(0.12 * u, true);
        anchors.push(anchor);
        let ratings = if i < 2 { [2000., 250.] } else { [950., 2000.] };
        sites.push(Site::install(&mut rig, anchor, lug, ratings, copies, 200.));
    }
    // A free two-link chain has a zero-stiffness transverse mode when slack.
    // A strut across each *pair*, never between pairs, braces the bearings.
    // At equilibrium the bearings are midpoints, so the strut is unstressed.
    for pair in sites.chunks_exact(2) {
        rig.link(
            pair[0].bearing,
            pair[1].bearing,
            K,
            200.,
            INF,
            INF,
            "Cross brace",
        );
    }
    let free = [lug, sites[2].bearing, sites[3].bearing];
    let cut = sites[0]
        .sheet
        .clone()
        .chain(sites[1].sheet.clone())
        .chain(sites[2].hardware.clone())
        .chain(sites[3].hardware.clone())
        .collect::<Vec<_>>();
    assert_eq!(
        cut_errors(&rig.beams, &free, &cut),
        0,
        "incorrect bracket separation boundary"
    );
    let mut r=rig.start(Scene {
        protocol: Protocol::Fasteners,
        group:"Assemblies",
        name:if copies==1 {"Bracket · four mounts"}else{"Bracket · reflected, split links"},
        method:"Dynamic · statics",
        description:"Pull the free lug. Two tabs tear first. The surviving sites support the load, unload and then release at their fasteners. Each site keeps its own stiffness and rating when split into parallel links.",
        signal:"Support reaction",unit:"N",
    },record);
    let axial = |t: f32| t * (1. - (0.12 / (0.2 + 2. * t / K)).powi(2)).sqrt();
    let expected = [4. * axial(250.), 2. * axial(950.)];
    let mut failure = [None; 2];
    let mut start = 0.;
    r.sample(Input::force(axis, 0., Phase::Raise), 0., false);
    for load in [400., 1000., 0., 1650.] {
        for i in 1..=2000 {
            let f = start + (load - start) * ramp(i, 1600);
            r.s.nodes[lug].force += axis * f;
            r.advance(true);
            for (pair, failed) in failure.iter_mut().enumerate() {
                if sites[2 * pair..2 * pair + 2]
                    .iter()
                    .any(|s| s.failures(&r) != [0, 0])
                {
                    failed.get_or_insert(f);
                }
            }
            let reaction = anchors
                .iter()
                .map(|&a| r.s.nodes[a].force.dot(axis))
                .sum::<f32>();
            if i == 2000 && load == 400. {
                let worst = anchors
                    .iter()
                    .map(|&a| (r.s.nodes[a].force.dot(axis) - 100.).abs())
                    .fold(0., f32::max);
                r.band("Initial load split error", worst, 0., 1., "N");
            }
            if i == 2000 && load == 1000. {
                let worst = anchors[2..]
                    .iter()
                    .map(|&a| (r.s.nodes[a].force.dot(axis) - 500.).abs())
                    .fold(0., f32::max);
                r.band("Backup load split error", worst, 0., 1., "N");
            }
            if i == 2000 && load == 0. {
                r.count("Broken links after unloading", r.broken(), 2 * copies);
                r.band(
                    "Unloaded lug position error",
                    (r.s.nodes[lug].pos - 0.16 * axis).length() * 1000.,
                    0.,
                    0.05,
                    "mm",
                );
            }
            r.sample(
                Input::ramp(axis, f, start, load, i >= 1600),
                reaction,
                false,
            );
            if load == 1650. && failure[1].is_some() {
                break;
            }
        }
        start = load;
    }
    for ((label, f), t) in ["Tab tear load", "Backup release load"]
        .into_iter()
        .zip(failure)
        .zip(expected)
    {
        r.band(label, f.unwrap_or_default(), t - 4., t + 4., "N");
    }
    // The pulling fixture releases once the backups fail. Verify ballistic
    // flight of the lug and its attached bearing pair by momentum, even as
    // individual nodes continue to oscillate. Never reset their velocities.
    let momentum = |r: &Run| {
        free.into_iter()
            .map(|i| r.s.nodes[i].mass * r.s.nodes[i].vel)
            .sum::<Vec3>()
    };
    let p0 = momentum(&r);
    let mut drift = 0_f32;
    for tick in 1..=100 {
        r.advance(true);
        drift = drift.max((momentum(&r) - p0).length());
        r.sample(
            Input::force(axis, 0., Phase::Off),
            anchors.iter().map(|&a| r.s.nodes[a].force.dot(axis)).sum(),
            tick == 100,
        );
    }
    r.band("Released momentum drift", drift, 0., 0.0001, "kg m/s");
    let wrong = sites
        .iter()
        .enumerate()
        .filter(|(i, s)| s.failures(&r) != if *i < 2 { [0, copies] } else { [copies, 0] })
        .count();
    r.count("Wrong failure paths", wrong, 0);
    r.band(
        "Residual support",
        anchors.iter().map(|&a| r.s.nodes[a].force.length()).sum(),
        0.,
        0.1,
        "N",
    );
    r.report
}

// In a diagonal lap strip each bearing starts with half the constant grip
// velocity. Two identical springs in series then have equal extensions at
// every instant, a zero-force exact solution for the free bearing up to break.
// Compare the measured reaction and break displacement with that solution.
fn coupon(
    record: bool,
    name: &'static str,
    direction: Vec3,
    peel: bool,
    ratings: [f32; 2],
    copies: usize,
    sign: f32,
) -> Report {
    let mut rig = Rig::default();
    let span = Vec3::new(0.06 * sign, 0.08, 0.);
    let drive = Vec3::new(direction.x * sign, direction.y, 0.);
    let mut paths = Vec::new();
    for j in 0..3 {
        let base = Vec3::Z * (j as f32 - 1.) * 0.1;
        let anchor = rig.point(base, true);
        let grip = rig.point(base + span, true);
        let site = Site::install(&mut rig, anchor, grip, ratings, copies, 0.);
        let fraction = if peel { 0.5 + 0.25 * j as f32 } else { 1. };
        paths.push((anchor, grip, site, fraction));
    }
    let mut r=rig.start(Scene {
        protocol: Protocol::Rupture,
        group:"Assemblies",name,method:"Moving grips · analytical",
        description:"Load three diagonal joints between two grips. A fastener and a sheet tab carry the same tension until one fails. Watch which half stays with each grip. A peel gradient applies twice the travel at one end.",
        signal:"Intact path reaction",unit:"N",
    },record);
    let step = 0.00002;
    for (_, _, site, fraction) in &paths {
        r.s.nodes[site.bearing].vel = drive * (*fraction * step / (2. * STEP));
    }
    let projection = span.dot(drive);
    let delta = 2. * ratings[0].min(ratings[1]) / K;
    let release = (projection * projection + delta * (0.2 + delta)).sqrt() - projection;
    let mut onset = [None; 3];
    let mut worst_force = 0_f32;
    r.sample(Input::travel(0., Phase::Drive), 0., false);
    for tick in 1..=1000 {
        let travel = tick as f32 * step;
        for &(a, g, _, fraction) in &paths {
            r.grip(g, r.s.nodes[a].pos + span + drive * (fraction * travel));
        }
        r.advance(true);
        let mut f = 0.;
        for (j, &(a, _, ref site, fraction)) in paths.iter().enumerate() {
            if site.failures(&r) != [0, 0] {
                onset[j].get_or_insert(travel);
            } else {
                let u = fraction * travel;
                let length = (0.01 + 2. * u * projection + u * u).sqrt();
                let predicted = K * 0.5 * (length - 0.1) * (projection + u) / length;
                let measured = r.s.nodes[a].force.dot(drive);
                worst_force = worst_force.max((measured - predicted).abs());
                f += measured;
            }
        }
        r.sample(Input::travel(travel, Phase::Drive), f, tick == 1000);
    }
    let mut worst_stroke = 0_f32;
    let mut wrong = 0;
    for (j, (_, _, site, fraction)) in paths.iter().enumerate() {
        let predicted = release / fraction;
        let expected = if predicted > 0.02 {
            [0, 0]
        } else if ratings[0] < ratings[1] {
            [copies, 0]
        } else {
            [0, copies]
        };
        wrong += usize::from(site.failures(&r) != expected);
        if predicted <= 0.02 {
            worst_stroke = worst_stroke.max((onset[j].unwrap_or_default() - predicted).abs());
        }
    }
    r.band("Largest reaction error", worst_force, 0., 0.1, "N");
    r.band(
        "Largest release stroke error",
        worst_stroke * 1000.,
        0.,
        0.021,
        "mm",
    );
    r.count("Wrong failure paths", wrong, 0);
    r.report
}

#[test]
fn independent_sheet_and_fastener_controls() {
    // Keep each load path identical while changing just one component.
    for dir in [Vec3::X, Vec3::Y, Vec3::new(5., 12., 0.) / 13.] {
        for sign in [-1., 1.] {
            for copies in [1, 3] {
                for ratings in [[1500., 1500.], [240., 1500.], [1500., 240.]] {
                    let report = coupon(false, "control", dir, true, ratings, copies, sign);
                    for c in report.checks {
                        assert!(
                            c.pass,
                            "{dir:?} sign={sign} copies={copies} {ratings:?} {}={}",
                            c.label, c.value
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn bracket_reflection_and_subdivision_are_independent() {
    for (copies, sign) in [(1, -1.), (3, 1.)] {
        let r = bracket(false, copies, sign);
        for c in r.checks {
            assert!(
                c.pass,
                "copies={copies} sign={sign} {}={}",
                c.label, c.value
            );
        }
    }
}

// A triangular leaf with mass lumped at the free corner. The two links to
// pins on the y axis constrain the radius, but leave swing about y free.
// The striker holds the corner with a double-acting latch. A compression
// seal at closure and a second, stiffer stop 2 mm further in remain after
// the latch breaks. Both use the engine's unilateral support law.
fn closure(record: bool, sign: f32) -> Report {
    use engine_softbody::explicit_beams::ExplicitKind;
    let mut rig = Rig::default();
    let normal = sign * Vec3::Z;
    let closed = 0.4 * Vec3::X;
    let tip = rig.point(closed, false);
    let striker = rig.point(closed - 0.05 * normal, true);
    for (side, rating) in [(-1., 250.), (1., 1200.)] {
        let pivot = rig.point(side * 0.15 * Vec3::Y, true);
        rig.link(pivot, tip, K, 200., INF, rating, "Hinge");
    }
    rig.link(striker, tip, K, 200., INF, 500., "Latch");
    for (role, stiffness, gap) in [("Seal", 20000., 0.), ("Stop", 80000., 0.002)] {
        rig.link(striker, tip, stiffness, 0., INF, INF, role);
        let b = rig.beams.last_mut().unwrap();
        b.kind = ExplicitKind::JbeamSupport;
        b.rest -= gap;
        b.rest0 = b.rest;
    }
    let mut r=rig.start(Scene{
        protocol: Protocol::Fasteners,
        group:"Assemblies",name:"Closure · latch and hinges",
        method:"Dynamic · statics and release",
        description:"Push the tip into its seal and stop. Pull until the latch releases. Swing back against the seal, then pull radially to lose one hinge and finally the other. The tip moves freely throughout.",
        signal:"Tip travel normal to frame",unit:"mm",
    },record);
    let mut previous = 0.;
    let mut latch_force = None;
    r.sample(Input::force(-normal, 0., Phase::Raise), 0., false);
    for load in [-440., 350., 550.] {
        for tick in 1..=1200 {
            let f = previous + (load - previous) * ramp(tick, 1000);
            r.s.nodes[tip].force += normal * f;
            r.advance(true);
            r.sample(
                Input::ramp(normal, f, previous, load, tick >= 1000),
                r.s.nodes[tip].pos.dot(normal) * 1000.,
                false,
            );
            if r.s.beams[2].broken {
                latch_force.get_or_insert(f);
                break;
            }
        }
        if load == -440. {
            // 440 N = (100+20) N/mm x 3 mm + 80 N/mm x 1 mm.
            for (i, target, label) in [
                (2, 300., "Latch compression"),
                (3, 60., "Seal compression"),
                (4, 80., "Stop compression"),
            ] {
                r.band(label, r.s.beams[i].force, target - 1., target + 1., "N");
            }
        }
        if load == 350. {
            r.band("Latch tension", -r.s.beams[2].force, 349., 351., "N");
            r.band(
                "Unloaded seal and stop",
                r.s.beams[3].force.abs() + r.s.beams[4].force.abs(),
                0.,
                0.001,
                "N",
            );
        }
        previous = load;
    }
    r.band(
        "Latch release load",
        latch_force.unwrap_or_default(),
        499.,
        501.,
        "N",
    );
    r.count("Broken before swing", r.broken(), 1);

    // An opening impulse of 1 N s followed by -10 N returns the free tip
    // to the seal in about 0.22 s. The latch must remain broken.
    let mut peak = 0_f32;
    let mut radius_error = 0_f32;
    let mut seal_return = 0_f32;
    let mut relatch = 0_f32;
    for tick in 1..=500 {
        let f = if tick <= 40 { 50. } else { -10. };
        r.s.nodes[tip].force += normal * f;
        r.advance(true);
        let p = r.s.nodes[tip].pos;
        peak = peak.max(p.dot(normal));
        radius_error = radius_error.max((p.x.hypot(p.z) - 0.4).abs());
        seal_return = seal_return.max(r.s.beams[3].force);
        // A broken beam retains its last stress for diagnostics. Use the
        // force applied at the striker, subtracting the two live supports.
        let u = (p - r.s.nodes[striker].pos).normalize();
        let support = r.s.beams[3].force + r.s.beams[4].force;
        relatch = relatch.max((r.s.nodes[striker].force + u * support).length());
        r.sample(
            Input::force(normal, f, Phase::Hold),
            p.dot(normal) * 1000.,
            false,
        );
    }
    // 5 mm release + 10 mm push + 50 mm stopping distance.
    let target = 65.;
    r.band(
        "Peak opening",
        peak * 1000.,
        target * 0.95,
        target * 1.05,
        "mm",
    );
    r.band("Swing radius error", radius_error * 1000., 0., 0.5, "mm");
    // Measured from the closed position, the small-angle energy balance
    // is 0.65 + 10x = 10000x² + 40000(x-0.002)² (SI units).
    let seal_peak = 20000. * (170. + 126900_f32.sqrt()) / 100000.;
    r.band(
        "Seal engaged on return",
        seal_return,
        0.95 * seal_peak,
        1.05 * seal_peak,
        "N",
    );
    r.band("Broken latch reaction", relatch, 0., 0.001, "N");

    // Apply force along the instantaneous radius. At 600 N the initial
    // two-pivot solution would require >300 N per hinge. Only the stronger
    // one can retain the corner. Pull directly away from that pivot next.
    for load in [600., 1600.] {
        for _ in 0..40 {
            let p = r.s.nodes[tip].pos;
            let centre = if load == 600. {
                p.y * Vec3::Y
            } else {
                0.15 * Vec3::Y
            };
            let axis = (p - centre).normalize();
            r.s.nodes[tip].force += axis * load;
            r.advance(true);
            r.sample(
                Input::force(axis, load, Phase::Hold),
                r.s.nodes[tip].pos.dot(normal) * 1000.,
                false,
            );
            if r.s.beams[1].broken {
                break;
            }
        }
        if load == 600. {
            r.count("Weak hinge lost", usize::from(r.s.beams[0].broken), 1);
            r.count(
                "Strong hinge retained",
                usize::from(!r.s.beams[1].broken),
                1,
            );
        }
    }
    r.count(
        "Released hardware",
        r.s.beams[..3].iter().filter(|b| b.broken).count(),
        3,
    );
    r.count(
        "Broken stops and seals",
        r.s.beams[3..].iter().filter(|b| b.broken).count(),
        0,
    );
    let v = r.s.nodes[tip].vel;
    for tick in 1..=40 {
        r.advance(true);
        r.sample(
            Input::force(normal, 0., Phase::Off),
            r.s.nodes[tip].pos.dot(normal) * 1000.,
            tick == 40,
        );
    }
    r.band(
        "Free flight velocity drift",
        (r.s.nodes[tip].vel - v).length(),
        0.,
        0.0001,
        "m/s",
    );
    r.report
}

#[test]
fn mirrored_closure() {
    for c in closure(false, -1.).checks {
        assert!(c.pass, "{}={}", c.label, c.value);
    }
}

#[test]
fn open_stops_do_not_draw_tethers() {
    let frames = closure(true, 1.).frames;
    let released = frames.iter().position(|f| f.broken.contains(&2)).unwrap();
    let back = frames[released..]
        .iter()
        .position(|f| f.slack.is_empty())
        .unwrap()
        + released;
    assert_eq!(frames[released].slack, [3, 4]);
    assert_eq!(frames[back - 1].step + 1, frames[back].step);
    assert!(frames[back].broken.contains(&2));
    assert_eq!(frames.last().unwrap().slack, [3, 4]);
}
