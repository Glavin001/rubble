//! A finite compressive fracture budget should leave the underlying
//! material in contact. Check undamped rebound, then sustained bearing.
#[path = "crushed_contact/press.rs"]
mod press;
use stress_ref::{builders::*, math::Vec3, world::World};

#[test]
fn crushed_faces_do_not_let_whole_blocks_cross() {
    // Below yield, then enough kinetic energy to exhaust the full face.
    for (speed, crush) in [(2., false), (12., true)] {
        let mut s = new_scene("crush", "two free concrete cubes");
        s.gravity = [0.; 3];
        s.sim.gravity_prestress = false;
        s.sim.frame_dt = 1.0e-6;
        s.sim.max_substep = Some(5.0e-8);
        s.sim.contact_restitution = 1.;
        s.sim.methods = stress_ref::scene::Methods::proven();
        s.sim.methods.set("finite_surface_crush", true).unwrap();
        let m = oracle_concrete(None);
        let side = 0.2;
        let area = side * side;
        let mass = m.density * area * side;
        let kinetic = mass * speed * speed;

        // Equal layers load in series. Integrate the material's linear
        // softening law over the square face. After that travel, the
        // bulk stores the rest of the relative energy elastically.
        let kn = area * m.youngs_modulus / (side * (1. - m.poisson_ratio * m.poisson_ratio));
        let yield_energy = (area * m.compressive_strength).powi(2) / (2. * kn);
        let fracture = area * m.fracture_energy.compression;
        assert!(yield_energy < fracture);
        assert!(if crush {
            kinetic > fracture
        } else {
            kinetic < yield_energy
        });
        let lost = if crush { fracture } else { 0. };
        let du = 2. * lost / (area * m.compressive_strength);
        let closure = du + (2. * (kinetic - lost) / kn).sqrt();
        let rebound = ((kinetic - lost) / mass).sqrt();

        s.materials.insert("wall".into(), m);
        for sign in [-1., 1.] {
            let b = chunk(
                Vec3::Z * (sign * (side / 2. + 0.001)),
                Vec3::splat(side / 2.),
                "wall",
            );
            let mut block = body(if sign < 0. { "a" } else { "b" }, vec![b], vec![]);
            block.linear_velocity = [0., 0., -speed * sign];
            s.bodies.push(block);
        }
        let mut w = World::new(&s);
        let mut peak = 0_f64;
        for _ in 0..800 {
            w.step_frame();
            let snap = w.snapshot();
            let [a, b] = snap.chunks.as_slice() else {
                panic!("lost block")
            };
            let depth = side - b.center[2] + a.center[2];
            peak = peak.max(depth);
            assert!((a.velocity[2] + b.velocity[2]).abs() < 1e-8);
        }
        let end = w.snapshot();
        let v = end.chunks[1].velocity[2];
        let work = end.energy.contact_dissipation;
        println!("{speed} m/s: peak {peak} m, rebound {v} m/s, contact {work} J");
        // The full-area calculation neglects the sloping margins of
        // the volume contact (strip at most the peak depth thick) and
        // discrete work integration. Bound both at the specimen scale.
        let tolerance = 4. * closure / side + 0.002;
        assert!((peak - closure).abs() < tolerance * closure);
        assert!((v - rebound).abs() < tolerance * rebound);
        assert!((work - lost).abs() < tolerance * kinetic);
        assert!(end.chunks[1].center[2] - end.chunks[0].center[2] > side);
        assert!((end.energy.kinetic + work - kinetic).abs() < 0.005 * kinetic);
    }
}

/// A fixed footing and one cube of concrete. The applied pressure breaks the
/// joint through compression alone. The closed faces must carry a sustained
/// load and unload elastically, without consuming a second fracture budget.
#[test]
fn failed_joint_supports_a_sustained_press() {
    sustained_press("finite_surface_crush");
}

#[test]
fn volume_bearing_preserves_the_axial_press() {
    sustained_press("finite_volume_crush");
}

fn sustained_press(method: &str) {
    use stress_ref::{
        scene::{LoadDesc, Support, TimeFunction},
        snapshot::BondStatus,
    };
    let side = 0.2;
    let area = side * side;
    let m = oracle_concrete(None);
    let mass = m.density * area * side;
    let capacity = m.compressive_strength * area;
    let fracture = m.fracture_energy.compression * area;
    let stroke = 2. * fracture / capacity;
    let k = m.youngs_modulus * area / (side * (1. - m.poisson_ratio.powi(2)));
    let dt = 1e-7;
    let peak = 1.5 * capacity;
    let residual = 0.25 * capacity;
    let mut s = new_scene("closed joint", "Compression and partial unloading");
    s.gravity = [0.; 3];
    s.sim.gravity_prestress = false;
    s.sim.frame_dt = dt;
    s.sim.methods = stress_ref::scene::Methods::proven();
    s.sim.methods.set(method, true).unwrap();
    s.materials.insert("wall".into(), m);
    let mut blocks = grid(Vec3::ZERO, [1, 1, 2], Vec3::splat(side), "wall");
    blocks[0].support = Support::Fixed;
    let bonds = auto_bonds(&blocks, |_, _| "wall".into());
    s.bodies.push(body("stack", blocks, bonds));
    let program = vec![
        [0., 0.],
        [0.001, peak],
        [0.004, peak],
        [0.005, residual],
        [0.008, residual],
        [0.009, peak],
        [0.012, peak],
    ];
    s.loads.push(LoadDesc::PointForce {
        body: "stack".into(),
        chunk: 1,
        direction: [0., 0., -1.],
        point: None,
        magnitude: TimeFunction::Table {
            points: program.clone(),
        },
    });
    let mut w = World::new(&s);
    let mut split = None;
    let mut trace = (method == "finite_surface_crush").then(|| press::Trace::new(&w, side));
    let mut first_hold = None;
    for step in 1..=120000 {
        let load_time = w.solver.time;
        w.step_frame();
        let z = w.solver.chunk_position(0, 1).z;
        let depth = 1.5 * side - z;
        let just_failed = split.is_none() && !w.solver.bonds[0][0].alive;
        if step % 100 == 0 || just_failed {
            if let Some(trace) = &mut trace {
                trace.record(&mut w, load_time, depth);
            }
        }
        if just_failed {
            let snap = w.snapshot();
            let bond = &snap.bonds[0];
            println!(
                "split at {} us, depth {depth}, crush {}, dissipation {} J",
                step as f64 * dt * 1e6,
                bond.crush,
                snap.energy.bond_dissipation
            );
            assert_eq!(bond.status, BondStatus::Broken);
            assert_eq!(bond.crush, 1.);
            assert!((snap.energy.bond_dissipation - fracture).abs() < 0.01 * fracture);
            // The measured split may trail the continuous event by two
            // substeps. A velocity bound follows from peak force times travel.
            let v = (2. * peak * stroke / mass).sqrt();
            assert!((depth - stroke).abs() < 2. * v * dt);
            split = Some(depth);
        }
        if split.is_some() {
            assert!(
                depth > 0. && depth < 3. * stroke,
                "lost contact at step {step}, depth {depth}"
            );
        }
        // Check every step in the final 0.5 ms of each hold. Returning
        // to the original pressure must not buy a second crush stroke.
        let unloaded = (75000..=80000).contains(&step);
        if (35000..=40000).contains(&step) || unloaded || step >= 115000 {
            let force = if unloaded { residual } else { peak };
            if step == 40000 {
                first_hold = Some(depth);
            } else if step >= 115000 {
                assert!((depth - first_hold.unwrap()).abs() < 0.001 * peak / k);
            }
            let inherited = split.expect("compression did not break joint");
            // Integrate the square sections of the overlap at depth z.
            // Their area is (side - 2 z)^2 until we reach the opposite face.
            // Express the integral as a divided difference to avoid
            // subtracting two nearly equal cubes.
            let mean_fraction = 1. - 2. * (depth + inherited) / side
                + 4. * (depth * depth + depth * inherited + inherited * inherited) / (3. * area);
            let reaction = k * (depth - inherited) * mean_fraction;
            let measured = w.solver.reaction_world(0, 0).0.z;
            assert!(
                (measured - force).abs() < 0.001 * force,
                "step {step} measured reaction {measured} N, expected {force} N"
            );
            if [35000, 75000, 115000].contains(&step) {
                println!("held at {force} N, closure {depth}, inferred {reaction} N, measured {measured} N");
            }
            assert!(
                (reaction - force).abs() < 0.001 * force,
                "step {step} closure {depth}, reaction {reaction}, expected {force}"
            );
        }
    }
    let snap = w.snapshot();
    assert_eq!(snap.bonds[0].status, BondStatus::Broken);
    assert!((snap.energy.bond_dissipation - fracture).abs() < 0.01 * fracture);
    println!("contact dissipation {} J", snap.energy.contact_dissipation);
    if let Some(trace) = trace {
        trace.write(program, stroke, fracture, dt);
    }
}
