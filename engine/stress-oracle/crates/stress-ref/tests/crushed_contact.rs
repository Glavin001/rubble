//! A finite compressive fracture budget should leave the underlying
//! material in contact. Test bulk elastic return with no contact damping.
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
