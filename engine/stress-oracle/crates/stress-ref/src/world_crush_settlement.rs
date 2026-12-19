//! B2 service load on a broken wall joint, after the previously loaded
//! corner has come back flat. The inclined damage and reseating are given
//! initial conditions. Gravity alone drives the actual settlement.
use super::*;
use crate::builders::*;
use serde_json::{json, Value};
use std::f64::consts::TAU;

fn cut_inclined(w: &mut World, size: Vec3, stroke: f64, sign: f64) {
    let original = w.solver.chunk_position(0, 1);
    let angle = -sign * (8. * stroke / size.x).atan();
    let r = Quat::from_axis_angle(Vec3::Y, angle);
    let corner = Vec3::new(-sign * size.x / 2., 0., 0.);
    let lever = Vec3::Z * (size.z / 2.) - corner;
    let tilted = corner - Vec3::Z * (3. * stroke) + r.rotate(lever);
    // Tilt all upper courses together so no other joint opens.
    let origin = original - Vec3::Z * (size.z / 2.);
    for i in 1..w.solver.chunks[0].len() {
        let p = w.solver.chunk_position(0, i);
        let ch = &mut w.solver.chunks[0][i];
        ch.u = origin + tilted + r.rotate(p - original) - p;
        ch.th = Vec3::Y * angle;
    }
    // The edge is 3 strokes deep, the other side is clear. Under
    // rectangular projection the wedge consumes at most 9/16 stroke.
    // Use the real handover. Do not prescribe its indentation or budget.
    assert_eq!(w.solver.bonds[0][0].geometry.a, 0);
    assert_eq!(w.solver.bonds[0][0].geometry.b, 1);
    w.break_bond(0, 0);
    assert!(!w.solver.bonds[0][0].alive);
    let key = ContactKey::Pair(0, 0, 0, 1);
    let memory = &w.sticks[&key];
    assert!(memory.indent > 2. * stroke, "corner {}", memory.indent);
    let budget = memory.budget.as_ref().unwrap();
    assert!((budget.limit(stroke) / (size.x * size.y * stroke) - 1.).abs() < 1e-10);
}

fn place_flat(w: &mut World, stroke: f64) {
    // Place the unloaded specimen at the end of permanent travel.
    // Initial geometry and pose only. No rewind or scripted loads.
    let ci = w.solver.chunks[0][1].cluster;
    let upper = &mut w.solver.clusters[ci];
    assert!(!upper.anchored);
    upper.pose = Pose::new(-Vec3::Z * stroke, Quat::IDENTITY);
    for c in &mut w.solver.chunks[0][1..] {
        c.th = Vec3::ZERO;
        c.u = Vec3::ZERO;
    }
    assert!(w.solver.kinetic_energy() < 1e-15);
}

fn trial(height: f64, courses: usize, sign: f64, method: &str) -> Value {
    let mut s = new_scene("service", "Tilted fracture followed by dead load");
    s.sim.gravity_prestress = false;
    s.sim.methods = crate::scene::Methods::proven();
    s.sim.methods.set(method, true).unwrap();
    let g = -s.gravity[2];
    let size = Vec3::new(0.4, 0.2, height);
    let area = size.x * size.y;
    let m = oracle_concrete(None);
    let mass = area * height * m.density;
    let stroke = 2. * m.fracture_energy.compression / m.compressive_strength;
    let weight = mass * g;
    let load = weight * courses as f64;
    let modulus = m.youngs_modulus / (1. - m.poisson_ratio.powi(2));
    let k = area * modulus / (0.4_f64.powi(2) + 0.2_f64.powi(2) + height.powi(2)).sqrt();
    // Volume bearing uses the original footprint and the maximum
    // series layer thickness, one body diagonal. Under one or two
    // supported weights, restoring force is k * (depth - stroke).
    let dx = load / k;
    let intact_k = m.youngs_modulus * area / height;
    // The two-course intact bond is stiffer than k. Replacing it by
    // k gives a lower bound on the slow frequency (two equal masses).
    assert!(intact_k > k);
    let omega = if courses == 1 {
        (k / mass).sqrt()
    } else {
        ((3. - 5_f64.sqrt()) / 2. * k / mass).sqrt()
    };
    let samples = 512;
    s.sim.frame_dt = TAU / (omega * samples as f64);
    s.materials.insert("wall".into(), m);
    let mut chunks = grid(
        Vec3::new(-0.2, -0.1, -height),
        [1, 1, courses + 1],
        size,
        "wall",
    );
    chunks[0].support = Support::Fixed;
    let bonds = auto_bonds(&chunks, |_, _| "wall".into());
    s.bodies.push(body("wall", chunks, bonds));
    let mut w = World::new(&s);
    cut_inclined(&mut w, size, stroke, sign);
    place_flat(&mut w, stroke);
    let mut frames = Vec::new();
    let z = |w: &World, i| w.solver.chunk_position(0, i).z;
    let mut max_force = 0_f64;
    let mut max_depth = 0_f64;
    let mut max_speed = 0_f64;
    // Keep running long enough for the comparison method even if it
    // drops as far as three strokes. Never require that it remain wrong.
    let fall = (2. * (2. * stroke) / g).sqrt();
    let end = 64 * samples + (fall / s.sim.frame_dt).ceil() as usize;
    for n in 1..=end {
        w.step_frame();
        let depth = height - z(&w, 1) + z(&w, 0);
        let reaction = w.solver.reaction_world(0, 0).0.z - weight;
        let speed = w.solver.chunk_velocity(0, 1).0.norm();
        if n == 1 || n % 32 == 0 || n == end {
            frames.push(json!([w.solver.time * 1000., depth * 1e3, reaction, speed]));
        }
        if n < end - 2 * samples {
            continue;
        }
        if courses == 2 && matches!(method, "finite_volume_crush" | "spatial_bearing") {
            // Intact seam above the break transmits only the top weight.
            let upper = (height - z(&w, 2) + z(&w, 1)) * intact_k;
            assert!(w.solver.bonds[0][1].alive && (upper / weight - 1.).abs() < 0.001);
            assert!(w.solver.chunk_velocity(0, 2).0.norm() < 0.001 * omega * dx);
        }
        assert!(reaction.is_finite() && depth.is_finite() && speed.is_finite());
        max_force = max_force.max((reaction / load - 1.).abs());
        max_depth = max_depth.max(((depth - stroke) / dx - 1.).abs());
        max_speed = max_speed.max(speed / (omega * dx));
        if n == end {
            println!("{method} {courses} × {height} m. Rest target {:.8} mm, final {:.8} mm. Load {load:.3} N, final reaction {reaction:.3} N. Relative force, travel, speed errors {max_force:.3e}, {max_depth:.3e}, {max_speed:.3e}",1e3*(stroke+dx),1e3*depth);
        }
    }
    // Apply the same 0.1% tolerance as the loose stack throughout the
    // last two periods. The length tolerance applies to elastic travel
    // alone, measured in nanometres, not the much larger prior damage.
    if matches!(method, "finite_volume_crush" | "spatial_bearing") {
        assert!(max_force < 0.001 && max_depth < 0.001 && max_speed < 0.001);
    }
    json!({"method":method,"height":height,"courses":courses,"load":load,
        "stroke":stroke*1000.,"expected":(stroke+dx)*1e3,"frames":frames})
}

#[test]
fn broken_wall_bears_dead_load_after_a_tilt() {
    let mut cases = vec![];
    for (height, courses, sign) in [(0.46, 1, 1.), (0.46, 2, 1.), (0.44, 2, -1.)] {
        let current = trial(height, courses, sign, "finite_volume_crush");
        let prior = trial(height, courses, sign, "finite_surface_crush");
        cases.push(json!({"volume":current,"surface":prior}));
    }
    if let Some(path) = std::env::var_os("RUBBLE_LAB_OUT") {
        let dir = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&dir).unwrap();
        let record = serde_json::to_string(&cases).unwrap();
        std::fs::write(dir.join("settlement.json"), &record).unwrap();
        std::fs::write(
            dir.join("index.html"),
            include_str!("world_crush_settlement.html").replace("__TRACE__", &record),
        )
        .unwrap();
    }
}

// A tilted face will not in general stay in-plane. Recover the volume
// from the two measured 3-D poses, without reading the material history,
// contact forces, elastic energy or the effective contact area.
fn equivalent_depth(top: &OBox, base: &OBox) -> f64 {
    let a = polytope_of(base, OWNER_A);
    let b = polytope_of(top, OWNER_B);
    let volume = b.intersect(&a).mass_properties().unwrap().volume;
    volume / (4. * base.half.x * base.half.y)
}

/// No prescribed flattening. An inclined corner rests initially without
/// stored energy. Gravity can supply at most W Δz, so the elastic energy
/// required by the observed intersection can never exceed that amount.
#[test]
fn falling_corner_cannot_spend_more_than_gravity_supplies() {
    falling_corner(10_000, false, false, false);
}

/// Continue the same release through the late B2 crossing under gravity
/// alone. Tilt changes the loaded footprint, so the flat elastic travel
/// formula no longer predicts the reaction. Check the full force, speed
/// and gravity-work guards directly, without forcing a flat final pose.
#[test]
#[ignore = "long B2 diagnostic, run explicitly with --release"]
fn falling_corner_late_settlement() {
    falling_corner(300_000, false, false, false);
}

#[test]
fn bulk_pressure_tilted_release() {
    falling_corner(10_000, true, false, false);
}

#[test]
#[ignore = "3 second CPU trial, use --release"]
fn bulk_pressure_late_settlement() {
    falling_corner(300_000, true, false, false);
}

#[test]
fn geometric_tilted_release() {
    falling_corner(10_000, false, true, false);
}

#[test]
#[ignore = "3 second CPU trial, use --release"]
fn geometric_late_settlement() {
    falling_corner(300_000, false, true, false);
}

#[test]
#[ignore = "three seconds of free settlement at 10 microseconds per step"]
fn spatial_late_settlement() {
    falling_corner(300_000, false, false, true);
}

#[test]
fn spatial_dead_load() {
    for (height, courses, sign) in [(0.46, 1, 1.), (0.46, 2, 1.), (0.44, 2, -1.)] {
        trial(height, courses, sign, "spatial_bearing");
    }
}

#[test]
fn corner_onset_work() {
    for (rate, rolling) in [(false, false), (true, false), (false, true)] {
        release(10_000, rate, rolling, false, true);
    }
}

// Local bearing engages in the first 100 ms, well before the mean
// reaches the bulk stroke. Exercise both in the full settlement run.
#[test]
#[ignore = "3 s tilted release, 300000 steps"]
fn spatial_corner_onset_work() {
    release(300_000, false, false, true, true);
}

fn falling_corner(steps: usize, pressure_rate: bool, geometric: bool, spatial: bool) {
    release(steps, pressure_rate, geometric, spatial, false);
}

fn release(steps: usize, pressure_rate: bool, geometric: bool, spatial: bool, onset: bool) {
    let mut s = new_scene("rocking", "Tilted release under gravity");
    s.sim.gravity_prestress = false;
    s.sim.methods = crate::scene::Methods::proven();
    s.sim.methods.set("finite_volume_crush", true).unwrap();
    s.sim.methods.spatial_bearing = spatial;
    s.sim.methods.bearing_onset = onset;
    s.sim.methods.bulk_pressure_rate = pressure_rate;
    s.sim.methods.geometric_rocking = geometric;
    let size = Vec3::new(0.4, 0.2, 0.46);
    let area = size.x * size.y;
    let m = oracle_concrete(None);
    let weight = area * size.z * m.density * (-s.gravity[2]);
    let stroke = 2. * m.fracture_energy.compression / m.compressive_strength;
    let k = area * m.youngs_modulus / ((1. - m.poisson_ratio.powi(2)) * size.norm());
    s.sim.frame_dt = 1e-5;
    s.materials.insert("wall".into(), m);
    let mut chunks = grid(Vec3::new(-0.2, -0.1, -size.z), [1, 1, 2], size, "wall");
    chunks[0].support = Support::Fixed;
    let bonds = auto_bonds(&chunks, |_, _| "wall".into());
    s.bodies.push(body("wall", chunks, bonds));
    let mut w = World::new(&s);
    cut_inclined(&mut w, size, stroke, 1.);
    let initial = w.chunk_box(0, 1);
    let base = w.chunk_box(0, 0);
    // Independent initial wedge. Triangle, with base
    // 3/8 of the face width and height three strokes.
    assert!((equivalent_depth(&initial, &base) - 9. / 16. * stroke).abs() < 1e-12);
    let mut peak = 0_f64;
    let mut early_edge = 0_f64;
    let mut worst_tip_speed = 0_f64;
    let mut cohorts = 0;
    let mass = weight / (-s.gravity[2]);
    let omega = (k / mass).sqrt();
    let reference_speed = omega * weight / k;
    let mut worst_load = 0_f64;
    let mut worst_speed = 0_f64;
    let mut late_start = None;
    let mut drift = 0_f64;
    let mut frames = Vec::new();
    assert_eq!(w.substep_dt(), s.sim.frame_dt);
    for n in 1..=steps {
        let audit = (!pressure_rate && !spatial && n % 10_000 == 0)
            .then(|| (w.chunk_box(0, 1), w.solver.chunk_velocity(0, 1).1));
        w.step_frame();
        if let Some((prior, spin)) = audit {
            check_transient_moment(&w, &base, &prior, spin, stroke, k, mass);
        }

        let top = w.chunk_box(0, 1);
        let d = equivalent_depth(&top, &base);
        let work = weight * (initial.center.z - top.center.z);
        let mut stored = 0.5 * k * (d - stroke).max(0.).powi(2);
        if spatial {
            // Reconstruct all eight transverse first moments from the poses.
            // At release the most loaded region has mean depth below stroke.
            let props = polytope_of(&top, OWNER_B)
                .intersect(&polytope_of(&base, OWNER_A))
                .mass_properties()
                .unwrap();
            let mut field = 0.;
            for b in [&base, &top] {
                let local = b.rotation.transpose() * (props.centroid - b.center);
                for i in [0, 1] {
                    for sign in [-1., 1.] {
                        let depth = d * (1. + sign * local[i] / b.half[i]);
                        field += k / 16. * (depth - stroke).max(0.).powi(2);
                        if n <= 10_000 {
                            early_edge = early_edge.max(depth);
                        }
                    }
                }
            }
            stored = stored.max(field);
            if n == 10_000 {
                assert!(
                    early_edge > stroke
                        && top.rotation.col(2).x.abs() < initial.rotation.col(2).x.abs()
                );
                println!(
                    "First 100 ms. Peak weighted depth {:.6} mm, peak mean {:.6} mm",
                    1000. * early_edge,
                    1000. * peak.max(d)
                );
            }
        }
        assert!(
            d > 0. && stored <= work,
            "depth {d} m, gravity work {work} J"
        );
        let reaction = w.solver.reaction_world(0, 0).0.z - weight;
        let (v, spin) = w.solver.chunk_velocity(0, 1);
        assert!(reaction.is_finite() && v.norm().is_finite() && spin.norm().is_finite());
        // Reconstruct kinetic energy independently for the rectangular
        // block. Tangential strain and irreversible losses are nonnegative,
        // so omitting those yields a necessary bound on external work.
        let local = top.rotation.transpose() * spin;
        let kinetic = 0.5 * mass * v.dot(v)
            + mass / 24.
                * ((size.y.powi(2) + size.z.powi(2)) * local.x.powi(2)
                    + (size.x.powi(2) + size.z.powi(2)) * local.y.powi(2)
                    + (size.x.powi(2) + size.y.powi(2)) * local.z.powi(2));
        assert!(
            kinetic + stored <= work,
            "step {n}, kinetic {kinetic} J + bulk {stored} J exceeds {work} J"
        );
        if n >= 260_000 {
            let start = late_start.get_or_insert(top.center);
            drift = drift.max((top.center - *start).norm());
            worst_load = worst_load.max((reaction / weight - 1.).abs());
            worst_speed = worst_speed.max(v.norm() / reference_speed);
            // Bound every point speed, including corners of a spinning block.
            worst_tip_speed =
                worst_tip_speed.max((v.norm() + spin.norm() * size.norm() * 0.5) / reference_speed);
        }
        if steps > 10_000 && n % 100 == 0 {
            frames.push(json!([
                n / 100,
                top.center.to_array(),
                top.rotation.col(2).to_array(),
                v.to_array(),
                spin.to_array(),
                reaction,
                d,
                work,
                w.contact.dissipated,
                kinetic,
                stored
            ]));
            if n % 10_000 == 0 {
                println!(
                    "{} ms · {:.6} mm · {reaction:.4} N · velocity {v:?} · spin {spin:?} · tilt {:.7} · contact {:.6} J",
                    n / 100, d * 1e3, top.rotation.col(2).x, w.contact.dissipated
                );
            }
        }
        peak = peak.max(d);
        cohorts = cohorts.max(w.sticks[&ContactKey::Pair(0, 0, 0, 1)].shear.cohorts.len());
    }
    if steps == 300_000 {
        println!("2.6–3.0 s · drift {} mm · worst load error {worst_load} · speed ratio {worst_speed} · reference {reference_speed} m/s",drift*1000.);
        if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
            let dir = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&dir).unwrap();
            let name = if spatial {
                "spatial.json"
            } else if geometric {
                "geometric.json"
            } else if pressure_rate {
                "pressure-rate.json"
            } else {
                "rocking.json"
            };
            let file = std::fs::File::create_new(dir.join(name)).unwrap();
            let mut record = json!({
                "columns":["ms","centerM","topNormal","velocityMps","angularRadps",
                    "reactionN","closureM","gravityWorkJ","contactDissipationJ",
                    "kineticJ","minimumBulkEnergyJ"],
                "spatialBearing":spatial,"geometricRocking":geometric,"uniformPressureRate":pressure_rate,"frames":frames,"strokeM":stroke,"weightN":weight,
                "referenceSpeedMps":reference_speed
            });
            if spatial {
                record["audit"] = json!({
                    "sizeM":size.to_array(),"dt":w.substep_dt(),"peakLocal100msM":early_edge,
                    "lateDriftM":drift,"lateLoadError":worst_load,"latePointSpeedRatio":worst_tip_speed,
                    "predictedDepthM":stroke + weight / k
                });
            }
            serde_json::to_writer(file, &record).unwrap();
        }
        if spatial {
            assert!(
                worst_tip_speed < 0.001,
                "late point speed ratio {worst_tip_speed}"
            );
            assert!(
                ((equivalent_depth(&w.chunk_box(0, 1), &base) - stroke) * k / weight - 1.).abs()
                    < 0.001
            );
        }
        assert!(drift < 0.001, "late drift {drift} m");
        assert!(worst_load < 0.001, "late relative load error {worst_load}");
        assert!(worst_speed < 0.001, "late normalized speed {worst_speed}");
    }
    let top = w.chunk_box(0, 1);
    assert!(peak > stroke && top.rotation.col(2).x.abs() < initial.rotation.col(2).x.abs());
    println!(
        "Free tilted release. Peak shear cohorts {cohorts}. Peak {:.6} mm, final {:.6} mm after {} ms",
        peak * 1e3,
        equivalent_depth(&top, &base) * 1e3, steps/100
    );
}

/// Decompose the real transmitted wrench at the *start* of a substep.
/// Integrate over the fixed block's faces, opposite the solver's moving
/// face calculation. The force from tangential slip acts at the volume
/// centroid, while normal drag acts at the projected area centroid. The
/// remaining moment on the in-plane spin axis must be pure rolling drag.
fn check_transient_moment(
    w: &World,
    base: &OBox,
    top: &OBox,
    spin: Vec3,
    stroke: f64,
    k: f64,
    mass: f64,
) {
    let overlap = polytope_of(base, OWNER_A).intersect(&polytope_of(top, OWNER_B));
    let props = overlap.mass_properties().unwrap();
    let a0 = 4. * base.half.x * base.half.y;
    let pressure = k * (props.volume / a0 - stroke) / a0;
    assert!(pressure > 0.);
    let mut elastic = Vec3::ZERO;
    let mut moment = Vec3::ZERO;
    for f in overlap.faces().filter(|f| f.owner == OWNER_A) {
        let (a, p) = crate::polytope::polygon_area_centroid(f.vertices);
        let df = f.normal * (pressure * a);
        elastic += df;
        moment += (p - top.center).cross(df);
    }
    let n = elastic / elastic.norm();
    let roll = spin - n * spin.dot(n);
    // Exact rest has no preferred roll axis. Check zero resistance
    // on an in-plane axis instead of dividing by zero.
    let axis = if roll.norm2() > 0. {
        roll / roll.norm()
    } else {
        let transverse = n.cross(if n.x.abs() < 0.5 { Vec3::X } else { Vec3::Y });
        transverse / transverse.norm()
    };
    let patch = overlap.shadow(None, n, props.centroid);
    let arm = patch.first / patch.area;
    let force = w.loads.force[0][1];
    let shear = force - n * n.dot(force);
    let shear_t = (props.centroid - top.center).cross(shear);
    let point = props.centroid + arm;
    let normal_drag = (point - top.center).cross(n * n.dot(force - elastic));
    let observed = (moment + normal_drag + shear_t - w.loads.torque[0][1]).dot(axis);
    let dir = n.cross(axis);
    let r2 = dir.dot(patch.second * dir) / patch.area - arm.dot(dir).powi(2);
    let log = w.scene.sim.contact_restitution.ln();
    let zeta = -log / (std::f64::consts::PI.powi(2) + log * log).sqrt();
    let c = if w.scene.sim.methods.geometric_rocking {
        let u = top.rotation.transpose() * axis;
        let inertia = mass
            * ((top.half.norm2()
                - (u.x * top.half.x).powi(2)
                - (u.y * top.half.y).powi(2)
                - (u.z * top.half.z).powi(2))
                / 3.
                + axis.cross(top.center - point).norm2());
        2. * zeta * (1.5 * elastic.norm() * patch.area / props.volume * inertia * r2).sqrt()
    } else {
        2. * zeta * (k * patch.area / a0 * mass / 2.).sqrt() * r2
    };
    let expected = c * roll.norm();
    println!("{:.1} ms projected moments (N m) · elastic {:.8} · normal drag {:.8} · friction {:.8} · rolling drag {:.8} · expected drag {:.8}",w.solver.time*1e3,moment.dot(axis),normal_drag.dot(axis),shear_t.dot(axis),-observed,-expected);
    assert!((observed - expected).abs() < 1e-6);
}

/// Fully seated bearing on a wider pedestal. The pressure resultant
/// acts at −(h−d) sin θ relative to the centre, amplifying the tilt.
/// This pins a limitation of uniform pressure, even at zero velocity.
#[test]
fn fully_seated_volume_potential_has_negative_rolling_stiffness() {
    pedestal(false);
}

#[test]
fn spatial_pressure_restores_both_tilts() {
    pedestal(true);
}

#[path = "world_crush_pedestal.rs"]
mod pedestal;
use pedestal::pedestal;

/// Launch a previously seated, fractured course vertically. It rises
/// above the *original* face, then gravity returns it to the same bed.
/// The surface must not heal on opening. Before the first return the
/// exact symplectic-Euler trajectory is z_n = n dt(v0 - (n+1) g dt/2).
#[test]
#[ignore = "3 s ballistic return and settlement of damaged masonry"]
fn broken_course_lifts_clear_and_reseats() {
    let mut s = new_scene("return", "Full separation then gravity reload");
    s.sim.gravity_prestress = false;
    s.sim.methods = crate::scene::Methods::proven();
    s.sim.methods.spatial_bearing = true;
    s.sim.methods.bearing_onset = true;
    s.sim.methods.bearing_memory = true;
    let dt = 1e-5;
    s.sim.frame_dt = dt;
    let size = Vec3::new(0.4, 0.2, 0.46);
    let area = size.x * size.y;
    let m = oracle_concrete(None);
    let g = -s.gravity[2];
    let mass = area * size.z * m.density;
    let weight = mass * g;
    let stroke = 2. * m.fracture_energy.compression / m.compressive_strength;
    let k = area * m.youngs_modulus / ((1. - m.poisson_ratio.powi(2)) * size.norm());
    let dx = weight / k;
    let v0 = 0.2;
    let first = (2. * v0 / g / dt).floor() as usize;
    s.materials.insert("wall".into(), m);
    let mut chunks = grid(Vec3::new(-0.2, -0.1, -size.z), [1, 1, 2], size, "wall");
    chunks[0].support = Support::Fixed;
    let bonds = auto_bonds(&chunks, |_, _| "wall".into());
    s.bodies.push(body("wall", chunks, bonds));
    let mut w = World::new(&s);
    cut_inclined(&mut w, size, stroke, 1.);
    place_flat(&mut w, stroke);
    let ci = w.solver.chunks[0][1].cluster;
    w.solver.clusters[ci].velocity = Vec3::Z * v0;
    let key = ContactKey::Pair(0, 0, 0, 1);
    assert_eq!(w.substep_dt(), dt);
    let mut clear = false;
    let mut returned = false;
    for n in 1..=300_000 {
        w.step_frame();
        let d = size.z / 2. - w.solver.chunk_position(0, 1).z;
        let (v, spin) = w.solver.chunk_velocity(0, 1);
        let reaction = w.solver.reaction_world(0, 0).0.z - weight;
        if d < -v0 * dt {
            assert!(!w.sticks.contains_key(&key));
            clear = true;
        }
        if n < first {
            let expected = stroke - n as f64 * dt * (v0 - (n + 1) as f64 * dt * g / 2.);
            assert!(
                (d - expected).abs() < 1e-10 && reaction.abs() < 1e-6,
                "n={n} d={d} expected={expected} reaction={reaction}"
            );
        }
        if n == first + 1 {
            assert!(clear && reaction > weight);
            returned = true;
        }
        if n >= 260_000 {
            assert!(
                (reaction / weight - 1.).abs() < 0.001 && ((d - stroke) / dx - 1.).abs() < 0.001
            );
            assert!((v.norm() + spin.norm() * size.norm() / 2.) < 0.001 * (k / mass).sqrt() * dx);
        }
        if n == 300_000 {
            println!(
                "At 3s: depth {:.9} vs {:.9} mm, {reaction:.6} N vs {weight:.6} N",
                1000. * d,
                1000. * (stroke + dx)
            );
        }
    }
    assert!(clear && returned);
}

/// The scar belongs to two material faces. Reversing either body
/// presents fresh material. Turning the whole pair must not matter.
#[test]
fn reseating_recovers_only_permanent_damage_on_matching_faces() {
    let a = OBox {
        center: -Vec3::Z * 0.1,
        half: Vec3::splat(0.1),
        rotation: Mat3::IDENTITY,
        hull: None,
        parts: None,
    };
    let b = OBox {
        center: Vec3::Z * 0.0999,
        ..a.clone()
    };
    let overlap = polytope_of(&a, OWNER_A).intersect(&polytope_of(&b, OWNER_B));
    let mut budget = Budget::new(0.04, 0.);
    budget.capture(&a, &b, &overlap, -Vec3::Z);
    let prior = Stick {
        budget: Some(budget),
        indent: 0.0001,
        crushed: 0.00005,
        normal_energy: 10.,
        shear: Layer::uniform(Vec3::X * 20., 1000.),
        torque: Layer::uniform(1., 1000.),
        ..Default::default()
    };
    let scar = Scar::remember(&prior).unwrap();
    let turn = |x: &OBox, q: Mat3| OBox {
        rotation: q * x.rotation,
        center: q * x.center,
        ..x.clone()
    };
    for q in [
        Mat3::IDENTITY,
        Quat::from_axis_angle(Vec3::Y, 1.7).to_mat3(),
    ] {
        let a = turn(&a, q);
        let b = turn(&b, q);
        let restored = scar.reseat(&a, &b).unwrap();
        assert_eq!(
            (restored.indent, restored.crushed),
            (prior.indent, prior.crushed)
        );
        assert_eq!(restored.normal_energy, 0.);
        assert_eq!(restored.shear.stiffness_energy(), (0., 0.));
        assert_eq!(restored.torque.stiffness_energy(), (0., 0.));
        for angle in [TAU / 4., TAU / 2.] {
            let flip = |x: &OBox| OBox {
                rotation: q * Quat::from_axis_angle(Vec3::X, angle).to_mat3(),
                ..x.clone()
            };
            assert!(scar.reseat(&flip(&a), &b).is_none());
            assert!(scar.reseat(&a, &flip(&b)).is_none());
        }
    }
}
