//! Orthogonal edges with a known, nonzero reaction. The launch fixture
//! uses the same geometry, but a fast impact cannot detect slow creep.
use super::*;

// Inward load is positive. Equal opposing forces on the two edges
// through step 140. Unload fully before pulling the two bodies apart.
fn load(tick: usize) -> (f32, Phase) {
    match tick {
        0..=40 => (tick as f32 / 20., Phase::Raise),
        41..=100 => (2., Phase::Hold),
        101..=140 => ((140 - tick) as f32 / 20., Phase::Lower),
        161..=180 => (-3. * (tick - 160) as f32, Phase::Raise),
        181..=200 => (-60., Phase::Hold),
        201..=220 => (-3. * (220 - tick) as f32, Phase::Lower),
        _ => (0., Phase::Off),
    }
}

pub(super) fn squeeze(record: bool, angle: f32) -> Report {
    let mut bodies = wings(false, false, 0.);
    let gap = 0.0005;
    for (s, side) in bodies.iter_mut().zip([1., -1.]) {
        for (i, n) in s.nodes.iter_mut().enumerate() {
            n.vel = Vec3::ZERO;
            n.mass = 1.;
            n.pos.z = side * (gap * 0.5 + if i == 2 { 0.1 } else { 0. });
        }
    }
    let mut w = world(bodies, Quat::from_rotation_z(angle));
    w.continuous.as_mut().unwrap().pressure = true;
    let mut r = recorder(&w, Scene {
        protocol: Protocol::ForceCycle,
        group: "Interactions",
        name: "Edges · squeeze and release",
        method: "Opposed loads · moving supports",
        description: "Two free triangles touch at the middle of their leading edges. Load them gently, let go, then pull apart.",
        signal: "Edge gap",
        unit: "mm",
    },vec!["Wing"; 3],record);
    let momentum = |s: &ExplicitBeams| s.nodes.iter().map(|n| n.mass * n.vel.z).sum::<f32>();
    let (mut creep, mut force_error, mut release_error) = (0_f32, 0_f32, 0_f32);
    for tick in 0..=300 {
        let (force, phase) = load(tick);
        let before = [momentum(&w.vehicles[0]), momentum(&w.vehicles[1])];
        if tick > 0 {
            // Apply the squeeze at the contact line. The pull acts
            // uniformly on all three equal masses to avoid bending.
            for (s, side) in w.vehicles.iter_mut().zip([1., -1.]) {
                let count = if force > 0. { 2 } else { 3 };
                for n in &mut s.nodes[..count] {
                    n.force.z -= side * force / count as f32;
                }
            }
            w.step();
        }
        let mut measured = 0.;
        for (i, side) in [1., -1.].into_iter().enumerate() {
            let s = &w.vehicles[i];
            // Newton II, independently for each free body. Internal
            // springs cancel. Gravity has no component along Z.
            let reaction = side * (momentum(s) - before[i]) / STEP + force;
            measured += reaction * 0.5;
            let error = (reaction - force.max(0.)).abs();
            if tick <= 140 {
                force_error = force_error.max(error);
            } else {
                release_error = release_error.max(error);
            }
        }
        let z = |i: usize| (w.vehicles[i].nodes[0].pos.z + w.vehicles[i].nodes[1].pos.z) * 0.5;
        let current = z(0) - z(1);
        if tick <= 160 {
            creep = creep.max((current - gap).abs());
        }
        let input = Input::force(-Vec3::Z, force, phase).with_reaction(measured);
        recording::loaded_sample(&mut r, &w, input, tick, tick == 300, current * 1000.);
    }
    // Each body gets 60 N times 20 ms = 1.2 N s. The symmetric
    // pulse is centred at step 190 and applied before drift. Its
    // terminal velocity contributes 111 steps of displacement.
    for (s, side, label) in [
        (&w.vehicles[0], 1., "First wing momentum"),
        (&w.vehicles[1], -1., "Second wing momentum"),
    ] {
        r.band(label, side * momentum(s), 1.1999, 1.2001, "N s");
    }
    let expected = gap + 2. * 0.4 * 111. * STEP;
    let separation = w.vehicles[0].nodes[0].pos.z - w.vehicles[1].nodes[0].pos.z;
    r.band(
        "Exit gap error",
        1000. * (separation - expected).abs(),
        0.,
        0.01,
        "mm",
    );
    r.band("Contact drift", creep * 1e6, 0., 1., "µm");
    r.band("Pressure error", force_error, 0., 0.005, "N");
    r.band("Residual reaction", release_error, 0., 0.005, "N");
    let stats = &w.continuous.as_ref().unwrap().total;
    r.count("Rigid zones", stats.ccd.zones as usize, 0);
    r.count("Unresolved CCD", stats.ccd.unresolved as usize, 0);
    r.band(
        "Contact work",
        total_contact_work(&w) as f32,
        -0.0001,
        0.0001,
        "J",
    );
    r.report
}

#[test]
fn slow_pressure_and_release() {
    for angle in [0., 0.73, -1.3] {
        let r = squeeze(false, angle);
        for c in &r.checks {
            println!("angle {angle} {} {}", c.label, c.value);
        }
        assert!(r.checks.iter().all(|c| c.pass));
    }
}
