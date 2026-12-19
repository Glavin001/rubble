//! Free recoil from a corner-crushed contact. The only prescribed state is
//! the initial damage and velocity. No surface is driven during the trial.
use super::*;
use crate::builders::*;
use serde_json::{json, Value};
use std::f64::consts::PI;

const N: usize = 4096;

// Produce the initial recession with an actual inclined contact evaluation.
// A tip at three strokes has used just 9/16 of the nominal fracture volume.
fn precondition(w: &World, half: Vec3, du: f64) -> Stick {
    let a = OBox {
        center: -Vec3::Z * half.z,
        half,
        rotation: Mat3::IDENTITY,
        hull: None,
        parts: None,
    };
    let side = half.x * 2.;
    let r = Quat::from_axis_angle(Vec3::Y, -(8. * du / side).atan()).to_mat3();
    let b = OBox {
        center: Vec3::new(-half.x, 0., -3. * du) + r * Vec3::new(half.x, 0., half.z),
        rotation: r,
        ..a.clone()
    };
    let mut budget = Budget::new(side * side, 0.);
    if w.scene.sim.methods.spatial_bearing {
        let overlap = polytope_of(&a, OWNER_A).intersect(&polytope_of(&b, OWNER_B));
        budget.capture(&a, &b, &overlap, Vec3::Z);
        assert!(budget.footprint.is_some());
    }
    let tip = Stick {
        budget: Some(budget),
        crushed: du,
        ..Default::default()
    };
    let key = ContactKey::Pair(0, 0, 1, 0);
    let out = pair_layer_contact(
        &w.solver,
        &w.scene,
        key,
        tip,
        (&a, Some(&polytope_of(&a, OWNER_A))),
        (&b, Some(&polytope_of(&b, OWNER_B))),
        w.substep_dt(),
    )
    .unwrap()
    .2;
    assert!(out.stick.indent > 2. * du);
    assert!(out.stored < 1e-12 && out.force.norm() < 1e-8);
    out.stick
}

fn trial(method: &str, side: f64, stroke_fraction: f64, n: usize) -> Value {
    let m = oracle_concrete(None);
    let half = Vec3::splat(side / 2.);
    let du = 2. * m.fracture_energy.compression / m.compressive_strength;
    let mass = m.density * side.powi(3);
    // Two equal masses, one conservative bulk spring. Its two layers
    // span the corner-to-centre distance of each cube. The initial
    // velocity selects a peak deflection strictly inside the old
    // corner's recession. A point-depth-only law cannot bear here.
    let k =
        (m.youngs_modulus / (1. - m.poisson_ratio.powi(2))) * side.powi(2) / (3_f64.sqrt() * side);
    let reduced = mass / 2.;
    let omega = (k / reduced).sqrt();
    let amplitude = stroke_fraction * du;
    let closing = omega * amplitude;
    let incident = 0.5 * reduced * closing.powi(2);
    let dt = PI / (omega * n as f64);
    let mut s = new_scene("rebound", "Corner damage followed by full-face compression");
    s.gravity = [0.; 3];
    s.sim.gravity_prestress = false;
    s.sim.methods = crate::scene::Methods::proven();
    s.sim.methods.set(method, true).unwrap();
    s.sim.frame_dt = dt;
    s.sim.contact_restitution = 1.;
    s.materials.insert("wall".into(), m);
    for (name, sign) in [("lower", -1.), ("upper", 1.)] {
        let b = chunk(Vec3::Z * (sign * (side - du) / 2.), half, "wall");
        let mut block = body(name, vec![b], vec![]);
        block.linear_velocity = [0., 0., -sign * closing / 2.];
        s.bodies.push(block);
    }
    let mut w = World::new(&s);
    let memory = precondition(&w, half, du);
    let indent = memory.indent;
    let key = ContactKey::Pair(0, 0, 1, 0);
    w.sticks.insert(key, memory);
    let mut frames = Vec::new();
    let mut peak = 0_f64;
    let mut worst = 0_f64;
    // One sample leads or trails by at most omega dt of the amplitude
    // in an undamped sinusoid. Allow two for the first-order update
    // and the time stagger between the force and recorded pose.
    let tol = 2. * omega * dt;
    let mut quadrature = 0.;
    let mut last_speed = closing;
    for step in 0..=2 * n {
        if step > 0 {
            w.step_frame();
        }
        let time = step as f64 * dt;
        assert!((time - w.solver.time).abs() <= (2 * step) as f64 * f64::EPSILON * time);
        let phase = omega * time;
        let z = |i| w.solver.chunk_position(i, 0).z;
        let v = |i| w.solver.chunk_velocity(i, 0).0;
        let compression = side - (z(1) - z(0));
        let speed = v(0).z - v(1).z;
        // World books force dotted with the velocity at step end.
        // Its excess over midpoint work is exactly 1/2 mu (delta v)^2
        // for this one-dimensional relative motion (mu = reduced mass).
        quadrature += 0.5 * reduced * (speed - last_speed).powi(2);
        last_speed = speed;
        let (x, u) = if phase <= PI {
            (amplitude * phase.sin(), closing * phase.cos())
        } else {
            // No tensile force after rebound, even though the
            // permanently crushed faces still geometrically overlap.
            (amplitude * (PI - phase), -closing)
        };
        let expected = du + x;
        let stored = k * x.max(0.).powi(2) / 2.;
        assert!((v(0) + v(1)).norm() < 1e-9 * closing);
        let error = ((compression - expected) / amplitude)
            .abs()
            .max(((speed - u) / closing).abs());
        worst = worst.max(error);
        peak = peak.max(compression);
        if w.scene.sim.methods.volume_bearing() {
            assert!(
                error < tol,
                "step {step} depth {compression} expected {expected}, speed {speed} expected {u}"
            );
            assert!((w.contact.stored - stored).abs() < tol * incident);
            assert!(
                (w.solver.kinetic_energy() + w.contact.stored - incident).abs() < tol * incident
            );
        }
        if step % 16 == 0 && n == N {
            frames.push(json!({
                "us":w.solver.time*1e6,"compressionMm":compression*1000.,"speedMS":speed,
                "storedJ":w.contact.stored,"kineticJ":w.solver.kinetic_energy(),
                "expectedMm":expected*1000.,"expectedSpeedMS":u
            }));
        }
    }
    if w.scene.sim.methods.volume_bearing() {
        assert!(w.contact.dissipated.abs() < tol * incident);
        let lost = incident - w.solver.kinetic_energy();
        assert!(w.contact.stored < 1e-10 * incident);
        assert!((w.contact.dissipated + quadrature - lost).abs() < 1e-9 * incident);
        assert!(lost.abs() < (omega * dt).powi(2) * incident);
        println!("n={n} endpoint work bias {quadrature} J, kinetic loss {lost} J");
        if amplitude * PI > du {
            assert!(!w.sticks.contains_key(&key));
        }
    }
    println!("{method} {closing:.4} m/s, peak {:.5} mm, predicted {:.5} mm, worst normalized trajectory error {worst:.6}, contact dissipation {} J",1000.*peak,1000.*(du+amplitude),w.contact.dissipated);
    json!({"method":method,"massKg":mass,"approachMS":closing,"strokeMm":du*1000.,
        "indentMm":indent*1000.,"incidentJ":incident,"contactJ":w.contact.dissipated,
        "peakMm":peak*1000.,"quadratureJ":quadrature,"kineticLossJ":incident-w.solver.kinetic_energy(),
        "omega":omega,"maxError":worst,"dt":dt,"frames":frames})
}

pub(super) fn verify() {
    // The earlier method is a comparison, not a pinned wrong answer.
    let mut cases = Vec::new();
    for amplitude in [0.25, 0.5] {
        let prior = trial("finite_surface_crush", 0.2, amplitude, N);
        let coarse = trial("finite_volume_crush", 0.2, amplitude, N / 2);
        let revised = trial("finite_volume_crush", 0.2, amplitude, N);
        // A spatially uniform reload must keep the same analytical
        // oscillator even after the weak corner was crushed.
        let spatial_coarse = trial("spatial_bearing", 0.2, amplitude, N / 2);
        let spatial = trial("spatial_bearing", 0.2, amplitude, N);
        // Endpoint work and velocity staggering are both first order.
        for key in ["quadratureJ", "maxError"] {
            assert!(spatial[key].as_f64().unwrap() < 0.51 * spatial_coarse[key].as_f64().unwrap());
            assert!(revised[key].as_f64().unwrap() < 0.51 * coarse[key].as_f64().unwrap());
        }
        for k in ["approachMS", "indentMm", "incidentJ"] {
            assert_eq!(prior[k], revised[k]);
            assert_eq!(prior[k], spatial[k]);
        }
        cases.push(json!({"surface":prior,"volume":revised,"coarse":coarse,"spatial":spatial}));
    }
    // Change the face area and inertia together. The period scales
    // linearly with cube side, so this exercises a new release time.
    trial("spatial_bearing", 0.16, 0.375, N / 2);
    trial("finite_volume_crush", 0.16, 0.375, N / 2);
    if let Some(path) = std::env::var_os("RUBBLE_LAB_OUT") {
        let dir = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&dir).unwrap();
        let record = json!({
            "test":"world::crush::tests::rocked_faces_rebound_on_the_bulk_period",
            "cases":cases
        })
        .to_string();
        std::fs::write(dir.join("rebound.json"), &record).unwrap();
        std::fs::write(
            dir.join("index.html"),
            include_str!("world_crush_rebound.html").replace("__TRACE__", &record),
        )
        .unwrap();
    }
}

/// Geometric overlap within a spent stroke can be unloaded. Start all
/// three trials at the same half-stroke. Only the closing pair reaches
/// the bulk spring. A common translation cannot change its onset.
#[test]
fn slack_until_reload() {
    let half = Vec3::splat(0.1);
    let material = oracle_concrete(None);
    let du = 2. * material.fracture_energy.compression / material.compressive_strength;
    let k = material.youngs_modulus / (1. - material.poisson_ratio.powi(2)) * 0.2 / 3_f64.sqrt();
    let mass = material.density * 0.2_f64.powi(3);
    let dt = 1e-6;
    let speed = 2.;
    let gap = du * 0.5;
    // The contact force is evaluated at the start of each explicit step.
    let first = (gap / (speed * dt)).ceil() as usize + 1;
    for drift in [Vec3::ZERO, Vec3::new(2., -3., 1.)] {
        for closing in [-speed, 0., speed] {
            let mut s = new_scene(
                "unloaded",
                "Closing, resting and opening inside a crushed layer",
            );
            s.gravity = [0.; 3];
            s.sim.gravity_prestress = false;
            s.sim.methods = crate::scene::Methods::proven();
            s.sim.methods.spatial_bearing = true;
            s.sim.frame_dt = dt;
            s.sim.contact_restitution = 1.;
            s.materials.insert("wall".into(), material.clone());
            for (name, sign) in [("lower", -1.), ("upper", 1.)] {
                let z = sign * (half.z - (du - gap) * 0.5);
                let mut block = body(name, vec![chunk(Vec3::Z * z, half, "wall")], vec![]);
                block.linear_velocity = (drift - Vec3::Z * (sign * closing / 2.)).to_array();
                s.bodies.push(block);
            }
            let mut w = World::new(&s);
            assert_eq!(w.substep_dt(), dt);
            let memory = precondition(&w, half, du);
            let key = ContactKey::Pair(0, 0, 1, 0);
            w.sticks.insert(key, memory);
            for step in 1..=first {
                w.step_frame();
                let x = (closing * dt * (step - 1) as f64 - gap).max(0.);
                let impulse = k * x * dt;
                for (i, sign) in [(0, -1.), (1, 1.)] {
                    let (v, spin) = w.solver.chunk_velocity(i, 0);
                    let expected = drift + Vec3::Z * (sign * (impulse / mass - closing / 2.));
                    assert!((v - expected).norm() < 1e-10 && spin.norm() < 1e-10);
                }
                assert!((w.contact.stored - 0.5 * k * x * x).abs() < 1e-10);
                if x == 0. {
                    assert_eq!(w.contact.work, 0.);
                    assert_eq!(w.contact.dissipated, 0.);
                }
            }
            assert_eq!(w.contact.stored > 0., closing > 0.);
            assert_eq!(w.sticks.contains_key(&key), closing >= 0.);
        }
    }
}

/// A tilted corner can reach the end of its softening curve while
/// most of the joint is still open. The pressure field recedes to
/// its maximum depth, so its loaded area is exactly zero. Closing
/// speed must not turn a roundoff sliver into a full-area dashpot.
#[test]
fn receded_tip_carries_no_damping() {
    let m = oracle_concrete(None);
    let du = 2. * m.fracture_energy.compression / m.compressive_strength;
    let side = 0.2;
    let half = Vec3::splat(side / 2.);
    let slope = 8. * du / side;
    for sign in [-1., 1.] {
        let r = Quat::from_axis_angle(Vec3::new(1., -sign, 0.), (2_f64.sqrt() * slope).atan())
            .to_mat3();
        for angle in [0., 0.003, 0.15, 0.6] {
            let shift = Vec3::new(0.4, -0.1, 2.3);
            let frame = Quat::from_axis_angle(Vec3::new(1., 2., 3.), angle).to_mat3();
            let n = frame * Vec3::Z;
            let a = OBox {
                center: shift - n * half.z,
                half,
                rotation: frame,
                hull: None,
                parts: None,
            };
            let top = |h: f64| OBox {
                center: shift
                    + frame * Vec3::new(-sign * half.x, -half.y, -h)
                    + frame * r * Vec3::new(sign * half.x, half.y, half.z),
                rotation: frame * r,
                ..a.clone()
            };
            let mut scene = new_scene("receding corner", "closing corner");
            scene.sim.methods = crate::scene::Methods::proven();
            scene.sim.methods.set("spatial_bearing", true).unwrap();
            scene.sim.methods.bearing_onset = true;
            scene.materials.insert("wall".into(), m.clone());
            for (name, center, speed) in [("base", a.center, 0.), ("tip", top(du).center, -1.)] {
                let mut block = body(name, vec![chunk(center, half, "wall")], vec![]);
                block.linear_velocity = (n * speed).to_array();
                scene.bodies.push(block);
            }
            let w = World::new(&scene);
            let pa = polytope_of(&a, OWNER_A);
            // Same initial footprint for every trial.
            let mut budget = Budget::new(side * side, 0.);
            let initial = top(0.05 * du);
            let contact = pa.intersect(&polytope_of(&initial, OWNER_B));
            budget.capture(&a, &initial, &contact, n);
            assert!(budget.footprint.is_some());
            let sample = |h: f64, used: f64| {
                let b = top(h);
                let pb = polytope_of(&b, OWNER_B);
                let overlap = pa.intersect(&pb);
                let volume = overlap.mass_properties().unwrap().volume;
                // The bottom plane rises by slope per metre along both
                // edges. Its intercepts cut out a tetrahedron h by h/s by h/s.
                let predicted = h.powi(3) / (6. * slope.powi(2));
                assert!((volume - predicted).abs() < 1e-8 * predicted);
                let tip = Stick {
                    budget: Some(budget.clone()),
                    crushed: used,
                    indent: used,
                    ..Default::default()
                };
                pair_layer_contact(
                    &w.solver,
                    &scene,
                    ContactKey::Pair(0, 0, 1, 0),
                    tip,
                    (&a, Some(&pa)),
                    (&b, Some(&pb)),
                    w.substep_dt(),
                )
                .unwrap()
                .2
            };
            // The corner consumes at most 1/48 of A du, even
            // doubling any single transverse weight cannot engage bulk.
            for i in 13..=20 {
                let h = du * i as f64 / 10.;
                let out = sample(h, 0.9 * du);
                assert_eq!(out.stick.crushed, du);
                // Offsetting all three tip faces by d lifts their common
                // corner by d (1 + 2s) / sqrt(1 + 2s²). The level base
                // field runs out first, at d = h / (1 + 2s).
                let peak = h * (1. + 2. * slope * slope).sqrt() / (1. + 2. * slope);
                assert!(
                    (out.stick.indent - peak).abs() < 1e-10 * peak,
                    "{} vs {peak}",
                    out.stick.indent
                );
                assert_eq!(
                    out.force,
                    Vec3::ZERO,
                    "{sign} {angle} {h} m, stored {} J",
                    out.stored
                );
                assert_eq!(out.moment, Vec3::ZERO);
                assert_eq!((out.stored, out.dissipated), (0., 0.));
            }
            // Contact must still resist before softening and after
            // the bulk is engaged (7.8³/384 of the nominal volume).
            for loaded in [sample(0.05 * du, 0.), sample(7.8 * du, du)] {
                assert!(loaded.force.dot(n) < 0. && loaded.stored > 0.);
            }
        }
    }
}

/// A parallel press makes V = A x. The activation fraction and the
/// time integral of the constant-rate viscous force are both exact.
/// With no elastic preload the impulse is c v (dt - gap / v).
#[test]
fn damping_starts_at_bulk_closure() {
    let half = Vec3::splat(0.1);
    let m = oracle_concrete(None);
    let du = 2. * m.fracture_energy.compression / m.compressive_strength;
    let mass = m.density * 0.2_f64.powi(3);
    let k = m.youngs_modulus / (1. - m.poisson_ratio.powi(2)) * 0.2 / 3_f64.sqrt();
    let dt = 1e-6;
    let e = 0.2_f64;
    let zeta = -e.ln() / PI.hypot(e.ln());
    let c = 2. * zeta * (k * mass / 2.).sqrt();
    for method in ["finite_volume_crush", "spatial_bearing"] {
        for (closing, until) in [(2., 0.25), (2., 0.75), (2., 1.25), (-2., 0.25)] {
            let gap = 2. * until * dt;
            let mut s = new_scene("closing", "partial step on a spent surface");
            s.sim.methods = crate::scene::Methods::proven();
            s.sim.methods.set(method, true).unwrap();
            s.sim.methods.bearing_onset = true;
            s.gravity = [0.; 3];
            s.sim.frame_dt = dt;
            s.sim.contact_restitution = e;
            s.materials.insert("wall".into(), m.clone());
            for (name, sign) in [("lower", -1.), ("upper", 1.)] {
                let z = sign * (half.z - (du - gap) * 0.5);
                let mut block = body(name, vec![chunk(Vec3::Z * z, half, "wall")], vec![]);
                block.linear_velocity = [0., 0., -sign * closing / 2.];
                s.bodies.push(block);
            }
            let mut w = World::new(&s);
            assert_eq!(w.substep_dt(), dt);
            let memory = precondition(&w, half, du);
            w.sticks.insert(ContactKey::Pair(0, 0, 1, 0), memory);
            w.step_frame();
            let impulse = if closing > 0. {
                c * closing * (dt - gap / closing).max(0.)
            } else {
                0.
            };
            for (i, sign) in [(0, -1.), (1, 1.)] {
                let (v, spin) = w.solver.chunk_velocity(i, 0);
                let expected = Vec3::Z * (sign * (impulse / mass - closing / 2.));
                assert!(
                    (v - expected).norm() < 1e-10 && spin.norm() < 1e-10,
                    "{method} {until}: {v:?} vs {expected:?}"
                );
            }
            assert_eq!(w.contact.stored, 0.);
            assert!((w.contact.modelled - impulse * closing).abs() < 1e-9);
        }
    }
}

/// A corner-crushed pair slides to half-width overlap before reloading.
/// Check the actual velocity kick against the projected patch area and
/// onset predicted independently from the rectangle's mean coordinate.
#[test]
fn half_width_press_integrates_only_the_engaged_interval() {
    let m = oracle_concrete(None);
    let du = 2. * m.fracture_energy.compression / m.compressive_strength;
    let side = 0.2_f64;
    let width = side / 2.;
    let h = Vec3::splat(width);
    let mass = m.density * side.powi(3);
    let dt = 1e-6;
    let e = 0.2_f64;
    let zeta = -e.ln() / PI.hypot(e.ln());
    for mirror in [-1., 1.] {
        for (closing, delay) in [(2., 0.25), (2., 0.75), (2., 1.25), (-2., 0.25)] {
            // Half the area with maximum mean weight 1.5 on each block.
            let depth = du / 0.75 - 2. * dt * delay;
            let mut s = new_scene("partial closure", "half-width return");
            s.sim.methods = crate::scene::Methods::proven();
            s.sim.methods.spatial_bearing = true;
            s.sim.methods.bearing_onset = true;
            s.gravity = [0.; 3];
            s.sim.frame_dt = dt;
            s.sim.contact_restitution = e;
            s.sim.contact_friction = Some(0.);
            s.materials.insert("wall".into(), m.clone());
            let offset = Vec3::new(mirror * width, 0., side - depth);
            for (name, sign) in [("lower", -1.), ("upper", 1.)] {
                let mut block = body(name, vec![chunk(offset * (0.5 * sign), h, "wall")], vec![]);
                block.linear_velocity = [0., 0., -sign * closing / 2.];
                s.bodies.push(block);
            }
            let mut w = World::new(&s);
            assert_eq!(w.substep_dt(), dt);
            let memory = precondition(&w, h, du);
            w.sticks.insert(ContactKey::Pair(0, 0, 1, 0), memory);
            w.step_frame();

            // The overlap's shadow along the outward resultant has
            // width hypot(w,d). No shear traction in this experiment.
            let l = width.hypot(depth);
            let n = Vec3::new(mirror * depth, 0., width) / l;
            let k = m.youngs_modulus / (1. - m.poisson_ratio.powi(2)) * l / 3_f64.sqrt();
            let active = if closing > 0. {
                (1. - delay).max(0.)
            } else {
                0.
            };
            let impulse = 2. * zeta * (k * mass / 2.).sqrt() * closing * n.z * dt * active;
            for (i, sign) in [(0, -1.), (1, 1.)] {
                let v = w.solver.chunk_velocity(i, 0).0;
                let expected = (n * (impulse / mass) - Vec3::Z * (closing / 2.)) * sign;
                assert!((v - expected).norm() < 1e-10, "{v:?} vs {expected:?}");
            }
            assert_eq!(w.contact.stored, 0.);
            assert!((w.contact.modelled - impulse * n.z * closing).abs() < 1e-9);
        }
    }
}
