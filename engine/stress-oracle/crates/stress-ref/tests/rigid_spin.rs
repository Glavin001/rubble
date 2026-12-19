//! A loose masonry unit spinning about no principal axis. In free flight
//! both the world angular momentum and rotational kinetic energy are constant.
use stress_ref::{builders::*, material::Material, math::Vec3, world::World};

fn spin(method: bool, dt: f64, steps: usize) -> (f64, Vec3) {
    let mut s = new_scene("spin", "Free tumbling masonry unit");
    s.sim.frame_dt = dt;
    s.gravity = [0.; 3];
    s.sim.gravity_prestress = false;
    s.sim.methods.midpoint_spin = method;
    let mat = Material::analytic_test();
    let (x, y, z) = (0.075, 0.196, 0.096);
    let m = mat.density * x * y * z;
    s.materials.insert("unit".into(), mat);
    let mut b = body(
        "unit",
        vec![chunk(Vec3::ZERO, Vec3::new(x, y, z) * 0.5, "unit")],
        vec![],
    );
    let omega = Vec3::new(70., -130., 50.);
    b.angular_velocity = omega.to_array();
    s.bodies.push(b);
    let initial = Vec3::new(
        (y * y + z * z) * omega.x,
        (z * z + x * x) * omega.y,
        (x * x + y * y) * omega.z,
    ) * (m / 12.);
    let energy = initial.dot(omega) * 0.5;
    let mut w = World::new(&s);
    let mut worst: f64 = 0.;
    for _ in 0..steps {
        w.step_frame();
        let cl = &w.solver.clusters[0];
        let l = cl.world_inertia() * cl.angular_velocity;
        assert!((initial - l).norm() < initial.norm() * 1e-10);
        worst = worst.max((w.solver.kinetic_energy() / energy - 1.).abs());
    }
    let axis = w.solver.clusters[0].rotation().col(0);
    (worst, axis)
}

#[test]
fn free_debris_has_no_rotational_energy_source() {
    // Seven turns and both controls. An invariant alone would accept a
    // frozen body. The orientation must evolve and converge at order two.
    let (old, _) = spin(false, 2e-5, 14000);
    let (drift, a) = spin(true, 2e-5, 14000);
    let (half, b) = spin(true, 1e-5, 28000);
    let (quarter, c) = spin(true, 5e-6, 56000);
    println!("relative drift old {old} midpoint {drift} half {half} quarter {quarter}");
    assert!(old > 1e-4);
    assert!(drift.max(half).max(quarter) < 1e-10);
    assert!((a - Vec3::X).norm() > 0.1);
    assert!((3.9..4.1).contains(&((a - b).norm() / (b - c).norm())));
}
