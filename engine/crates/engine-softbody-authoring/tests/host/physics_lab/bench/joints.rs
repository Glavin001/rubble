use super::*;

pub(super) fn bolt(record: bool) -> Report {
    let mut rig = Rig::default();
    rig.point(Vec3::ZERO, true);
    rig.point(Vec3::X * 0.25, true);
    rig.point(Vec3::X * 0.5, false);
    rig.link(0, 2, 100000., 300., INF, 300., "Clip");
    rig.link(1, 2, 100000., 300., INF, 1200., "Bolt");
    let mut r = rig.start(Scene {
        protocol: Protocol::Fasteners,
        group:"Connections", name:"Clip and bolt", method:"Dynamic · analytical",
        description:"Pull a free bracket against two equal springs. After the clip releases, the surviving bolt should take all 800 N. Unload and reload to release the bolt too. These are effective axial connections.",
        signal:"Axial reaction",unit:"N",
    },record);
    let mut start = 0.;
    let mut release = [None; 2];
    r.sample(Input::force(Vec3::X, 0., Phase::Raise), 0., false);
    for load in [400., 800., 0., 1400.] {
        for i in 1..=1200 {
            let f = start + (load - start) * (i.min(1000) as f32 / 1000.);
            r.s.nodes[2].force.x += f;
            r.advance(true);
            for (site, b) in r.s.beams.iter().enumerate() {
                if b.broken {
                    release[site].get_or_insert(f);
                }
            }
            // End after a short free-flight interval. No long post-release
            // drive of an unconstrained mass.
            let stop = load > 1200. && r.broken() == 2 && f >= 1220.;
            r.sample(
                Input::ramp(Vec3::X, f, start, load, i >= 1000),
                -r.s.nodes[2].force.x,
                stop || (load == 1400. && i == 1200),
            );
            if stop {
                break;
            }
        }
        if load == 400. {
            r.band("Initial bolt share", -r.s.beams[1].force, 199., 201., "N");
        }
        if load == 800. {
            r.band("Surviving bolt", -r.s.nodes[2].force.x, 799., 801., "N");
        }
        if load == 0. {
            r.count("Released after unloading", r.broken(), 1);
        }
        start = load;
    }
    r.band("Clip release", release[0].unwrap_or(0.), 597.2, 602.8, "N");
    r.band(
        "Bolt release",
        release[1].unwrap_or(0.),
        1197.2,
        1202.8,
        "N",
    );
    r.band(
        "Residual restraint",
        r.s.nodes[2].force.x.abs(),
        0.,
        0.01,
        "N",
    );
    r.report
}

pub(super) fn peel(record: bool, count: usize) -> Report {
    let mut rig = Rig::default();
    for j in 0..count {
        let x = (j + 1) as f32 / count as f32;
        let a = rig.point(Vec3::new(x * 0.4, 0., 0.), true);
        let b = rig.point(Vec3::new(x * 0.4, 0.04, 0.), true);
        // Total normal stiffness and strength held fixed across discretizations.
        rig.link(
            a,
            b,
            200000. / count as f32,
            0.,
            INF,
            2000. / count as f32,
            "Weld",
        );
    }
    let mut r = rig.start(Scene {
        protocol: Protocol::Rupture,
        group:"Connections", name:if count==4 {"Spot welds · peel"}else{"Seam · distributed peel"},
        method:"Prescribed · analytical",
        description:"Open a flange from one end. Each weld reaches capacity at 10 mm local travel. Total capacity stays 2 kN in both layouts. Check progressive release under a gradient and retention during unloading. The seam uses discrete bonds.",
        signal:"Total reaction",unit:"N",
    },record);
    let mut failure = vec![None; count];
    r.sample(Input::travel(0., Phase::Drive), 0., false);
    for i in 1..=2000 {
        let travel = (if i <= 1000 { i } else { 2000 - i }) as f32 * 0.000016;
        for j in 0..count {
            let x = (j + 1) as f32 / count as f32;
            r.grip(2 * j + 1, Vec3::new(x * 0.4, 0.04 + x * travel, 0.));
        }
        r.advance(false);
        for (j, b) in r.s.beams.iter().enumerate() {
            if b.broken {
                failure[j].get_or_insert(travel);
            }
        }
        let f = r.s.nodes.iter().step_by(2).map(|n| n.force.y).sum();
        if i == 500 {
            // At 8 mm all sites carry load. Sum the linear gap distribution.
            let target = 1600. * (count + 1) as f32 / (2. * count as f32);
            r.band("Before peel", f, target - 1., target + 1., "N");
        }
        r.sample(
            Input::travel(
                travel,
                if i <= 1000 {
                    Phase::Drive
                } else {
                    Phase::Return
                },
            ),
            f,
            i == 2000,
        );
    }
    let mut error = 0_f32;
    let mut incorrectly_released = 0;
    for (j, t) in failure.iter().enumerate() {
        let predicted = 0.010 * count as f32 / (j + 1) as f32;
        match (t, predicted < 0.016) {
            (Some(actual), true) => error = error.max((actual - predicted).abs()),
            (None, false) => (),
            _ => incorrectly_released += 1,
        }
    }
    r.count("Incorrect site states", incorrectly_released, 0);
    r.band("Worst release stroke error", error * 1000., 0., 0.017, "mm");
    r.count(
        "Released after unloading",
        r.broken(),
        if count == 4 { 2 } else { 3 },
    );
    r.report
}

fn leaf(fixed: bool) -> Rig {
    let mut rig = Rig::default();
    for y in [-0.15, 0.15] {
        rig.point(Vec3::Y * y, true);
    }
    for y in [-0.15, 0.15] {
        rig.point(Vec3::Y * y + Vec3::X * 0.4, fixed);
    }
    for (a, b) in [(0, 2), (1, 3), (0, 3), (1, 2), (2, 3)] {
        rig.link(a, b, 100000., 25., INF, INF, "Leaf");
    }
    rig.faces.extend([[0, 2, 3], [0, 3, 1]]);
    rig
}

pub(super) fn hinge(record: bool) -> Report {
    let mut r = leaf(false).start(Scene {
        protocol: Protocol::Launch,
        group:"Connections",name:"Free hinge",method:"Dynamic · analytical",
        description:"Two fixed pivots support a braced leaf. Both outer nodes start at 1 m/s, then move without a motor. At 400 mm radius the rigid limit predicts 1.25 radians after half a second. Check pivot geometry and angular momentum.",
        signal:"Swing angle",unit:"°",
    },record);
    for n in &mut r.s.nodes[2..] {
        n.vel.z = 1.;
    }
    let mut radial_error = 0_f32;
    let mut momentum_error = 0_f32;
    // Two 1 kg point masses start at 1 m/s. Pivots do no work. Only
    // internal damping can remove energy. Check the full trajectory.
    let mut max_energy = 0_f32;
    let mut angle = 0.;
    r.sample(Input::launch(r.s.nodes[2].vel), 0., false);
    for i in 1..=1000 {
        r.advance(true);
        let mut momentum = 0.;
        for n in &r.s.nodes[2..] {
            radial_error = radial_error.max((n.pos.x.hypot(n.pos.z) - 0.4).abs());
            momentum += n.mass * n.pos.cross(n.vel).y;
        }
        momentum_error = momentum_error.max((momentum + 0.8).abs());
        let kinetic =
            r.s.nodes
                .iter()
                .map(|n| 0.5 * n.mass * n.vel.length_squared())
                .sum::<f32>();
        let elastic =
            r.s.beams
                .iter()
                .map(|b| {
                    let length = r.s.nodes[b.a as usize]
                        .pos
                        .distance(r.s.nodes[b.b as usize].pos);
                    0.5 * b.k * (length - b.rest).powi(2)
                })
                .sum::<f32>();
        max_energy = max_energy.max(kinetic + elastic);
        let p = r.s.nodes[2].pos;
        angle = p.z.atan2(p.x);
        r.sample(Input::free(), angle.to_degrees(), i == 1000);
    }
    r.band("Swing angle", angle, 1.2375, 1.2625, "rad");
    r.band("Worst radial error", radial_error * 1000., 0., 0.5, "mm");
    r.band(
        "Angular momentum error",
        momentum_error,
        0.,
        0.0008,
        "kg m²/s",
    );
    r.band("Peak energy", max_energy, 0.999, 1.001, "J");
    r.report
}

pub(super) fn latch(record: bool) -> Report {
    let mut rig = leaf(true);
    let striker = rig.point(Vec3::new(0.4, -0.15, -0.05), true);
    rig.link(2, striker, 50000., 0., INF, 500., "Latch");
    let mut r=rig.start(Scene {
        protocol: Protocol::Rupture,
        group:"Connections",name:"Latch release",method:"Prescribed · analytical",
        description:"Rotate a test leaf about its pins. A single retainer should break at 10 mm extension while every link of the leaf survives. Swing back to check that a broken latch does not reconnect.",
        signal:"Latch extension",unit:"mm",
    },record);
    let mut opening = None;
    r.sample(
        Input::new(Control::Swing, 0., Phase::Drive).along(Vec3::Z),
        0.,
        false,
    );
    for i in 1..=2400 {
        let angle = (if i <= 1200 { i } else { 2400 - i }) as f32 * 0.001;
        let tip = Vec3::new(0.4 * angle.cos(), 0., 0.4 * angle.sin());
        r.grip(2, tip - 0.15 * Vec3::Y);
        r.grip(3, tip + 0.15 * Vec3::Y);
        r.advance(false);
        let gap = r.s.nodes[2].pos.distance(r.s.nodes[striker].pos) - 0.05;
        if r.s.beams.last().unwrap().broken {
            opening.get_or_insert(gap * 1000.);
        }
        r.sample(
            Input::new(
                Control::Swing,
                angle.to_degrees(),
                if i <= 1200 {
                    Phase::Drive
                } else {
                    Phase::Return
                },
            )
            .along(Vec3::new(-angle.sin(), 0., angle.cos())),
            gap * 1000.,
            i == 2400,
        );
    }
    r.band(
        "Release extension",
        opening.unwrap_or(0.),
        9.999,
        10.401,
        "mm",
    );
    r.count("Broken connections", r.broken(), 1);
    r.count(
        "Latch still released",
        usize::from(r.s.beams.last().unwrap().broken),
        1,
    );
    r.report
}
