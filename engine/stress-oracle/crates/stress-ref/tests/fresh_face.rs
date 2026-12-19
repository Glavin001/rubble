//! The layer on an unbonded face can fracture without eliminating the
//! spring compressed behind it. A square contact has an analytic edge term.
use stress_ref::{builders::*, material::Material, math::Vec3, world::World};

fn press(mode: &str, ratio: f64, steps: usize) -> (f64, f64, f64, f64) {
    let mut s = new_scene("fresh", "Two unbonded square faces at known compression");
    s.gravity = [0.; 3];
    s.sim.gravity_prestress = false;
    s.sim.frame_dt = 2e-5;
    s.sim.contact_restitution = 1.;
    s.sim.contact_friction = Some(0.);
    s.sim.methods = stress_ref::scene::Methods::proven();
    if !mode.is_empty() {
        s.sim.methods.set(mode, true).unwrap();
    }
    let mut m = Material::analytic_test();
    m.compressive_strength = 1e8;
    let side: f64 = 0.24;
    let mass = m.density * side.powi(3);
    let k = m.youngs_modulus / (1. - m.poisson_ratio.powi(2)) / side;
    let depth = ratio * m.compressive_strength / k;
    s.materials.insert("slab".into(), m);
    for (name, sign) in [("a", -1.), ("b", 1.)] {
        let block = chunk(
            Vec3::Z * (sign * (side - depth) / 2.),
            Vec3::splat(side / 2.),
            "slab",
        );
        s.bodies.push(body(name, vec![block], vec![]));
    }
    let mut w = World::new(&s);
    let mut depth_before = depth;
    let mut force = 0.;
    for _ in 0..steps {
        let z = |i| w.solver.chunk_position(i, 0).z;
        depth_before = side - (z(1) - z(0));
        let prior = w.solver.chunk_velocity(1, 0).0;
        w.step_frame();
        let v = |i| w.solver.chunk_velocity(i, 0).0;
        assert!((v(0) + v(1)).norm() < 1e-10);
        force = (v(1).z - prior.z) * mass / s.sim.frame_dt;
    }
    assert_eq!(w.solver.substeps, steps as u64);
    (w.contact.stored, force, depth_before, w.contact.modelled)
}

#[test]
fn fresh_slab_pressure_at_failure() {
    // Normal compliance of two equal half-cubes in series. The analytic
    // material is 1 GPa, nu=1/4. Strength is 100 MPa and Gc=5 kJ/m².
    let side: f64 = 0.24;
    let k = 1e9 / (1. - 0.25 * 0.25) / side;
    let g = 5000.;
    for ratio in [0.99, 1.01, 1.2] {
        let depth = ratio * 1e8 / k;
        // Independent root by bisection on the area under the stress vs
        // indentation line. No fracture until the pressure exceeds fc.
        let mut d = 0.;
        if ratio > 1. {
            let mut hi = depth;
            for _ in 0..64 {
                let mid = (d + hi) / 2.;
                let work = k * (depth.powi(2) - (depth - mid).powi(2)) / 2.;
                if work < g {
                    d = mid;
                } else {
                    hi = mid;
                }
            }
        }
        // Volume at least t inside one cube is (depth-t)(side-2t)^2.
        // Integrate k times that volume from d to depth for potential,
        // then differentiate at fixed recession for restoring force.
        let a = side - 2. * d;
        for steps in [1, 2, 4] {
            // Recoil during steps 2 and 4 must use the original indentation.
            // Computing it from the receding pressure again would add damage.
            let (stored, reaction, now, _) = press("fresh_crush_work", ratio, steps);
            let h = now - d;
            let energy = k * h * h * (a * a / 2. - 2. * a * h / 3. + h * h / 3.);
            let force = k * h * (a * a - 2. * a * h + 4. * h * h / 3.);
            assert!(
                (stored - energy).abs() < 1e-9 * energy,
                "{ratio}: {stored} vs {energy}"
            );
            assert!((reaction - force).abs() < 1e-9 * force);
            if steps == 1 {
                for prior in ["", "finite_surface_crush"] {
                    let (old, _, _, _) = press(prior, ratio, 1);
                    // Counterexamples: an unlimited surface erases all the
                    // elastic work, the stroke-only model removes too much.
                    if ratio > 1. {
                        assert!(old < energy * (1. - 1e-9));
                    } else {
                        assert_eq!(old, stored);
                    }
                }
            }
        }
    }
}

#[test]
fn fracture_work_only_follows_the_loaded_section() {
    // At the critical depth t below a cube face the nearest-face cells
    // expose a square of width a. For overlap h>t the four side faces
    // contribute strips of width h-t. Each cube contributes half.
    let side: f64 = 0.24;
    let k = 1e9 / (1. - 0.25 * 0.25) / side;
    let t = 1e8 / k;
    let a = side - 2. * t;
    let energy = |depth: f64, recession: f64| {
        let r = side - 2. * recession;
        let h = depth - recession;
        k * h * h * (r * r / 2. - 2. * r * h / 3. + h * h / 3.)
    };
    for ratio in [0.99, 1.01, 1.2] {
        let initial = t * ratio;
        let area = if ratio > 1. {
            a * a + 4. * a * (initial - t)
        } else {
            0.
        };
        let budget = 5000. * area;
        let d = budget / (k * side * side * initial);
        let exact = energy(initial, 0.) - energy(initial, d);
        assert!(exact <= budget);
        for steps in [1, 2, 4] {
            let (stored, _, depth, modelled) = press("crush_front", ratio, steps);
            let expected = energy(depth, d);
            assert!((stored - expected).abs() < 1e-9 * expected);
            // Unloading changes the potential but cannot spend the same
            // patch twice. The physical loss remains in the raw ledger.
            assert!(
                (modelled - exact).abs() < 1e-7,
                "{ratio}, {steps}: {modelled} vs {exact}"
            );
            if steps == 1 && ratio > 1. {
                let (_, _, _, old) = press("fresh_crush_work", ratio, steps);
                assert!(old > budget && modelled > 0.);
            }
        }
    }
}

#[test]
fn failure_footprint_moves_with_the_material() {
    use stress_ref::math::Quat;
    for rot in [
        Quat::IDENTITY,
        Quat::from_rotation_vector(Vec3::new(0.42, -0.8, 1.6)),
    ] {
        let mut s = new_scene("rotated", "Two cubes in a rotated frame");
        s.gravity = [0.; 3];
        s.sim.gravity_prestress = false;
        s.sim.frame_dt = 2e-5;
        s.sim.contact_restitution = 1.;
        s.sim.contact_friction = Some(0.);
        s.sim.methods = stress_ref::scene::Methods::proven();
        s.sim.methods.crush_front = true;
        let mut m = Material::analytic_test();
        m.compressive_strength = 1e8;
        s.materials.insert("cube".into(), m);
        let side = 0.24;
        let depth = 0.025;
        for (name, sign) in [("a", -1.), ("b", 1.)] {
            let c = chunk(
                Vec3::Z * (sign * (side - depth) * 0.5),
                Vec3::splat(side * 0.5),
                "cube",
            );
            let mut unit = body(name, vec![c], vec![]);
            unit.position = [3.2, -1.6, 7.8];
            unit.orientation = rot.to_wxyz();
            s.bodies.push(unit);
        }
        let mut w = World::new(&s);
        w.step_frame();
        let (pair, front) = w.crush_fronts().next().unwrap();
        assert_eq!(pair, [[0, 0], [1, 0]]);
        assert_eq!(front.first, 0);
        assert_eq!(w.contact.crush, front.work);
        // Side strips reach the edges of each cube. Their deepest
        // projection onto the side is at the opposing cube face.
        for (i, bounds) in front.bounds.iter().enumerate() {
            let [lo, hi] = bounds.unwrap();
            for k in 0..2 {
                assert!((lo[k] + 0.12).abs() < 1e-12 && (hi[k] - 0.12).abs() < 1e-12);
            }
            let low = if i == 0 { 0.12 - depth } else { -0.12 };
            assert!((lo[2] - low).abs() < 1e-12 && (hi[2] - low - depth).abs() < 1e-12);
        }
    }
}
