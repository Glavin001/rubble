use super::*;

pub(super) fn strip(record: bool) -> Report {
    let mut rig = Rig::default();
    rig.point(Vec3::ZERO, true);
    rig.point(Vec3::X * 0.5, true);
    rig.link(0, 1, 8e6, 0., 5000., INF, "Steel");
    let mut r = rig.start(Scene {
        protocol: Protocol::Cycle(Cycle::axial("Steel strip · recovery", "Steel strip", Vec3::X, 0.00125, 0.000625, 5000.)),
        group: "Materials", name: "Steel strip", method: "Prescribed · analytical",
        description: "Pull a 500 × 20 × 1 mm idealized strip to twice yield travel. Unload by 0.625 mm. With E = 200 GPa and a 250 MPa proof stress, the elastic part should recover and the other half should remain.",
        signal: "Grip reaction", unit: "N",
    }, record);
    r.sample(Input::travel(0., Phase::Drive), 0., false);
    let mut work = 0.;
    let mut prev = 0.;
    let mut onset = None;
    let dx = 0.000625 / 500.;
    for i in 1..=1500 {
        let x = if i <= 1000 { i } else { 2000 - i };
        r.grip(1, Vec3::X * (0.5 + dx * x as f32));
        r.advance(false);
        let f = r.s.nodes[0].force.x;
        if i == 250 {
            r.band("Half yield", f, 2497.5, 2502.5, "N");
        }
        if r.s.beams[0].rest > 0.5 {
            onset.get_or_insert(i);
        }
        work += (prev + f) * 0.5 * if i <= 1000 { dx } else { -dx };
        prev = f;
        r.sample(
            Input::travel(
                dx * x as f32,
                if i <= 1000 {
                    Phase::Drive
                } else {
                    Phase::Return
                },
            ),
            f,
            i == 1500,
        );
    }
    r.band("First set", onset.unwrap_or(0) as f32, 500., 501., "steps");
    r.band("Unloaded force", prev.abs(), 0., 2., "N");
    r.band(
        "Permanent set",
        (r.s.beams[0].rest - 0.5) * 1000.,
        0.624,
        0.626,
        "mm",
    );
    r.band("Loop work", work, 3.09375, 3.15625, "J");
    r.report
}

pub(super) fn support(record: bool) -> Report {
    let mut rig = Rig::default();
    rig.point(Vec3::new(-0.4, 0., 0.), true);
    rig.point(Vec3::new(0., 0.3, 0.), false);
    rig.point(Vec3::new(0.4, 0., 0.), true);
    for a in [0, 2] {
        rig.link(a, 1, 30000., 150., INF, INF, "Strut");
    }
    let mut r = rig.start(Scene {
        protocol: Protocol::ForceCycle,
        group: "Structures", name: "Roof support", method: "Dynamic · analytical",
        description: "Two pin-ended struts carry a vertical apex load. The applied force comes from the vertical components of both compressed legs at 260 mm height. The apex is free to move.",
        signal: "Vertical sag", unit: "mm",
    }, record);
    // Each strut starts at 0.5 m. With height h and length l,
    // equilibrium requires P = 2 k (0.5 − l) h/l.
    let len = 0.4_f32.hypot(0.26);
    let load = 2. * 30000. * (0.5 - len) * 0.26 / len;
    r.sample(Input::force(Vec3::NEG_Y, 0., Phase::Raise), 0., false);
    let mut max_error = 0_f32;
    for i in 1..=2400 {
        let factor = if i <= 1200 {
            ramp(i, 800)
        } else {
            1. - ramp(i - 1200, 800)
        };
        r.s.nodes[1].force.y -= load * factor;
        r.advance(true);
        let sag = 1000. * (0.3 - r.s.nodes[1].pos.y);
        if i > 1150 && i <= 1200 {
            max_error = max_error.max((sag - 40.).abs());
        }
        if i == 1200 {
            for (id, side) in [(0, "Left support"), (2, "Right support")] {
                r.band(
                    side,
                    -r.s.nodes[id].force.y,
                    load * 0.495,
                    load * 0.505,
                    "N",
                );
            }
        }
        let phase = match i {
            1..=799 => Phase::Raise,
            800..=1200 => Phase::Hold,
            1201..=1999 => Phase::Lower,
            _ => Phase::Off,
        };
        r.sample(
            Input::force(Vec3::NEG_Y, load * factor, phase),
            sag,
            i == 2400,
        );
    }
    r.band("Held sag error", max_error, 0., 0.4, "mm");
    r.band(
        "Residual sag",
        (r.s.nodes[1].pos.y - 0.3).abs() * 1000.,
        0.,
        0.1,
        "mm",
    );
    r.report
}

pub(super) fn column(record: bool, above: bool) -> Report {
    let mut rig = Rig::default();
    for p in [
        Vec3::Y * 0.5,
        Vec3::ZERO,
        -Vec3::Y * 0.5,
        -Vec3::X * 0.25,
        Vec3::X * 0.25,
    ] {
        rig.point(p, p != Vec3::ZERO);
    }
    for a in [0, 2] {
        rig.link(a, 1, 50000., 30., INF, INF, "Column");
    }
    for a in [3, 4] {
        rig.link(a, 1, 2000., 20., INF, INF, "Brace");
    }
    let mut r = rig.start(Scene {
        protocol: Protocol::Stability,
        group: "Structures", name: if above { "Column · above critical" } else { "Column · below critical" },
        method: "Dynamic · analytical",
        description: "A pin-jointed column between lateral springs receives a 0.02 N·s sideways impulse. Above the critical stroke it should bow to a new equilibrium. This tests a two-link instability, not Euler buckling of a continuous beam.",
        signal: "Lateral deflection", unit: "mm",
    }, record);
    let h = if above { 0.475_f32 } else { 0.490 };
    // The straight state loses stability when 2k(L/h−1) = 2k_side.
    // The deflected state has length l = L k/(k+k_side) per half.
    let l = 0.5 * 50000. / 52000.;
    let expected = (l * l - h * h).max(0.).sqrt() * 1000.;
    r.sample(Input::new(Control::Shortening, 0., Phase::Drive), 0., false);
    for i in 1..=3600 {
        let y = 0.5 - (0.5 - h) * ramp(i, 800);
        r.grip(0, Vec3::Y * y);
        r.grip(2, -Vec3::Y * y);
        // A small transverse pulse after compression seeds the unstable mode.
        let mut command = Input::new(
            Control::Shortening,
            (1. - 2. * y) * 1000.,
            if i < 800 { Phase::Drive } else { Phase::Hold },
        );
        if i == 801 {
            let kick = 40.;
            r.s.nodes[1].force.x += kick;
            command.phase = Phase::Pulse;
            command.pulse = Some((1, [kick, 0., 0.]));
        }
        r.advance(true);
        let x = r.s.nodes[1].pos.x * 1000.;
        r.sample(command.with_reaction(r.s.nodes[0].force.y), x, false);
    }
    r.band(
        "Held deflection",
        r.s.nodes[1].pos.x.abs() * 1000.,
        (expected - 0.5).max(0.),
        expected + 0.5,
        "mm",
    );
    r.band("Settled speed", r.s.nodes[1].vel.length(), 0., 0.001, "m/s");
    // Keep a small preload while straightening. Once the lateral
    // mode has settled, remove both end restraints together.
    for i in 1..=2400 {
        let y = h + (0.495 - h) * ramp(i, 1000);
        r.grip(0, Vec3::Y * y);
        r.grip(2, -Vec3::Y * y);
        r.advance(true);
        let phase = if i < 1000 { Phase::Return } else { Phase::Hold };
        r.sample(
            Input::new(Control::Shortening, (1. - 2. * y) * 1000., phase)
                .with_reaction(r.s.nodes[0].force.y),
            r.s.nodes[1].pos.x * 1000.,
            false,
        );
    }
    r.band(
        "Preload per end",
        r.s.nodes[0].force.y.abs(),
        247.5,
        252.5,
        "N",
    );
    for i in [0, 2] {
        r.s.nodes[i].flags &= !NODE_IMMOVABLE;
    }
    let mut length_error = 0_f32;
    let mut lateral = 0_f32;
    let mut speed = 0_f32;
    for i in 1..=1600 {
        r.advance(true);
        let mid = r.s.nodes[1].pos.x * 1000.;
        if i > 1400 {
            let length = r.s.nodes[0].pos.distance(r.s.nodes[2].pos);
            length_error = length_error.max((length - 1.).abs() * 1000.);
            lateral = lateral.max(mid.abs());
            for n in &r.s.nodes[..3] {
                speed = speed.max(n.vel.length());
            }
        }
        r.sample(
            Input::new(Control::Shortening, 0., Phase::Released),
            mid,
            i == 1600,
        );
    }
    r.band("Free length error", length_error, 0., 0.1, "mm");
    r.band("Residual bow", lateral, 0., 0.1, "mm");
    r.band("Tail speed", speed, 0., 0.001, "m/s");
    r.report
}

pub(super) fn wall(record: bool, severe: bool) -> Report {
    // Two sheet grids tied by webs. Both central points follow a rigid
    // cross-section during indentation. They are entirely free after release.
    const N: usize = 7;
    const L: usize = N * N;
    let mut rig = Rig::default();
    for z in 0..2 {
        for y in 0..N {
            for x in 0..N {
                let edge = x == 0 || x == N - 1 || y == 0 || y == N - 1;
                rig.point(
                    Vec3::new(
                        (x as f32 - 3.) * 0.1,
                        (y as f32 - 3.) * 0.1,
                        -0.06 * z as f32,
                    ),
                    edge || (x == 3 && y == 3),
                );
            }
        }
    }
    for y in 0..N {
        for x in 0..N {
            let i = y * N + x;
            rig.link(i, i + L, 40000., 25., INF, INF, "Web");
            for d in [1, N] {
                if (d == 1 && x == N - 1) || (d == N && y == N - 1) {
                    continue;
                }
                for (a, b) in [
                    (i, i + d),
                    (i + L, i + d + L),
                    (i, i + d + L),
                    (i + L, i + d),
                ] {
                    rig.link(
                        a,
                        b,
                        30000.,
                        22.,
                        180.,
                        INF,
                        if a / L != b / L { "Web" } else { "Sheet" },
                    );
                }
            }
            if x < N - 1 && y < N - 1 {
                for a in [i, i + L] {
                    rig.link(a, a + N + 1, 20000., 18., 140., INF, "Sheet");
                    rig.link(a + 1, a + N, 20000., 18., 140., INF, "Sheet");
                    rig.faces
                        .extend([[a, a + 1, a + N + 1], [a, a + N + 1, a + N]]);
                }
            }
        }
    }
    let mut r = rig.start(Scene {
        protocol: Protocol::Indent,
        group:"Structures", name: if severe {"Steel wall · dent"} else {"Steel wall · elastic"},
        method:"Dynamic · behavior",
        description:"Indent the centre of a 600 mm square, double-skin truss panel with clamped edges. Release the punch completely. Compare retained depth, symmetry and plastic links against the light-load control. Effective section properties are illustrative.",
        signal:"Centre depth", unit:"mm",
    }, record);
    let stroke = if severe { 0.050 } else { 0.002 };
    let mid = L / 2;
    r.sample(Input::travel(0., Phase::Drive), 0., false);
    // One second after release the first mode is still ringing. A turning
    // point also has zero speed, so require a continuous quiet interval
    // longer than the observed ~130 ms period. Fail if it never settles.
    let quiet_steps = (0.2 / STEP).round() as usize;
    let max_steps = 1200 + (15. / STEP).round() as usize;
    let mut quiet = 0;
    for i in 1..=max_steps {
        let mut command = Input::travel(0., Phase::Released);
        if i <= 1200 {
            let z = -stroke * ramp(i, 1000);
            command = Input::travel(z, if i < 1000 { Phase::Drive } else { Phase::Hold });
            r.grip(mid, Vec3::Z * z);
            r.grip(mid + L, Vec3::Z * (z - 0.06));
        } else if i == 1201 {
            for n in [mid, mid + L] {
                r.s.nodes[n].flags &= !NODE_IMMOVABLE;
            }
        }
        r.advance(true);
        if i <= 1200 {
            // Both centre nodes follow the actuator, one per skin.
            command = command.with_reaction(r.s.nodes[mid].force.z + r.s.nodes[mid + L].force.z);
        }
        if i > 1200 && r.s.nodes.iter().all(|n| n.vel.length() <= 0.001) {
            quiet += 1;
        } else {
            quiet = 0;
        }
        r.sample(
            command,
            -1000. * r.s.nodes[mid].pos.z,
            quiet == quiet_steps || i == max_steps,
        );
        if quiet == quiet_steps {
            break;
        }
    }
    r.count("Settled steps", quiet, quiet_steps);
    let depth = -1000. * r.s.nodes[mid].pos.z;
    let yielded = r.s.beams.iter().filter(|b| b.rest != b.rest0).count();
    if severe {
        r.band("Retained dent", depth, 1., 50., "mm");
        r.band(
            "Plastic links",
            yielded as f32,
            1.,
            (r.s.beams.len() - 1) as f32,
            "",
        );
    } else {
        r.band("Residual depth", depth.abs(), 0., 0.1, "mm");
        r.count("Plastic links", yielded, 0);
    }
    let asym = (0..L)
        .map(|i| (r.s.nodes[i].pos.z - r.s.nodes[L - 1 - i].pos.z).abs())
        .fold(0., f32::max);
    r.band("Opposite point mismatch", asym * 1000., 0., 0.5, "mm");
    r.count("Failed links", r.broken(), 0);
    r.report
}

pub(super) fn pane(record: bool, laminated: bool) -> Report {
    // Controlled opening of a preselected joint. The cracks are the actual
    // breaks in the glass ties. Film links bridge only the joint.
    let mut rig = Rig::default();
    for row in 0..5 {
        for col in 0..6 {
            let i = rig.point(Vec3::new(col as f32 * 0.1, row as f32 * 0.1, 0.), true);
            if col > 0 {
                rig.link(i - 1, i, 200000., 0., INF, 300., "Glass");
            }
            if row > 0 {
                rig.link(i - 6, i, 200000., 0., INF, 300., "Glass");
            }
            if col > 0 && row > 0 {
                rig.faces.extend([[i - 7, i - 6, i], [i - 7, i, i - 1]]);
            }
        }
    }
    if laminated {
        for i in (2..30).step_by(6) {
            rig.link(i, i + 1, 5000., 0., INF, 250., "Film");
        }
    }
    let mut r = rig.start(Scene {
        protocol: Protocol::Rupture,
        group:"Materials", name: if laminated {"Glass · film backed"} else {"Glass · brittle"},
        method:"Prescribed · mechanism",
        description:"Two rigid grips open a seam across five brittle ties. Each tie has 200 kN/m stiffness and a 300 N limit. Film, when present, should still carry load after glass failure. This isolates retention, not fragment shapes or crack initiation in a real pane.",
        signal:"Grip reaction",unit:"N",
    }, record);
    r.sample(Input::travel(0., Phase::Drive), 0., false);
    let mut onset = None;
    for i in 1..=1000 {
        let gap = i as f32 * 0.00002;
        for n in 0..30 {
            if n % 6 >= 3 {
                r.grip(
                    n,
                    Vec3::new((n % 6) as f32 * 0.1 + gap, (n / 6) as f32 * 0.1, 0.),
                );
            }
        }
        r.advance(false);
        if r.broken() > 0 {
            onset.get_or_insert(gap * 1000.);
        }
        let f = (0..5).map(|j| r.s.nodes[j * 6 + 2].force.x).sum();
        r.sample(Input::travel(gap, Phase::Drive), f, i == 1000);
    }
    r.band(
        "First failure opening",
        onset.unwrap_or(0.),
        1.499,
        1.521,
        "mm",
    );
    r.count(
        "Failed glass ties",
        r.s.beams
            .iter()
            .filter(|b| b.broken && b.k == 200000.)
            .count(),
        5,
    );
    let force = (0..5).map(|j| r.s.nodes[j * 6 + 2].force.x).sum();
    let target = if laminated { 500. } else { 0. };
    r.band("Residual reaction", force, target - 0.5, target + 0.5, "N");
    r.report
}
