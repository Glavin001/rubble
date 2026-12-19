//! Energy accounting at a recorded pose, without changing integrator history.
use stress_ref::{builders::*, material::Material, math::Vec3, world::World};

#[test]
fn rigid_turn_does_not_change_axial_energy() {
    let mut s = new_scene("energy", "Rigidly turn a stretched bar");
    s.gravity = [0.; 3];
    s.sim.methods = stress_ref::scene::Methods::proven();
    let side: f64 = 0.1;
    s.materials.insert("bar".into(), Material::analytic_test());
    let chunks = grid(Vec3::splat(-side / 2.), [2, 1, 1], Vec3::splat(side), "bar");
    let bonds = auto_bonds(&chunks, |_, _| "bar".into());
    s.bodies.push(body("bar", chunks, bonds));
    let mut w = World::new(&s);
    for extension in [0., 1e-5] {
        // EA/L = E*side for the square bar, stiffness in N/m.
        let expected = 0.5 * 1e9 * side * extension * extension;
        for angle in [0_f64, 0.1, -0.6, 1.2] {
            let axis = Vec3::new(angle.cos(), angle.sin(), 0.);
            for c in &mut w.solver.chunks[0] {
                c.th = Vec3::Z * angle;
            }
            w.solver.chunks[0][1].u = axis * (side + extension) - Vec3::X * side;
            assert!((w.solver.elastic_energy_at_pose() - expected).abs() < 1e-11);
            assert_eq!(w.solver.elastic_energy(), 0., "measurement updated history");
        }
    }
}

#[test]
fn prestressed_cantilever_matches_first_force_evaluation() {
    let mut scene = cantilever(20, "prestress");
    scene.sim.methods = stress_ref::scene::Methods::proven();
    scene.sim.frame_dt = 1e-6;
    let mut w = World::new(&scene);
    let potential = w.solver.elastic_energy_at_pose();
    assert!(potential > 0.);
    // Explicit step 1 evaluates bond forces at the initial pose.
    w.step_frame();
    assert_eq!(w.solver.substeps, 1);
    assert!((w.solver.elastic_energy() - potential).abs() < 1e-12);
}
