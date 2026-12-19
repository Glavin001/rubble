//! End-of-run contact diagnostic. The signed minimum separation of two
//! oriented boxes measures their deepest overlap. Volume divided by the
//! original common area distinguishes a tipped corner from a sunken face.
use serde_json::Value;
use stress_ref::{
    builders::oracle_concrete,
    math::{Mat3, Vec3},
    polytope::Polytope,
};

fn shape(b: &Value, owner: u8) -> Polytope {
    let xyz = |key: &str| Vec3::from_array(serde_json::from_value(b[key].clone()).unwrap());
    let rotation = Mat3 {
        m: serde_json::from_value(b["rotation"].clone()).unwrap(),
    };
    Polytope::cuboid(xyz("center"), rotation, xyz("half"), owner)
}

pub fn report(shot: &Value) {
    let last = shot["frames"].as_array().unwrap().last().unwrap();
    assert_eq!(last["step"], 3000);
    let h = shot["height"].as_f64().unwrap();
    let m = oracle_concrete(None);
    let stroke = 2. * m.fracture_energy.compression / m.compressive_strength;
    let boxes = last["boxes"].as_array().unwrap();
    let mut worst = (0., 0, 0);
    for split in last["breaks"].as_array().unwrap() {
        let [a, b]: [usize; 2] = serde_json::from_value(split.clone()).unwrap();
        // Only within the regular wall, excluding buried feet and fixtures.
        if !(6..42).contains(&a) || !(6..42).contains(&b) {
            continue;
        }
        assert_eq!(boxes[a]["id"], serde_json::json!([0, a]));
        assert_eq!(boxes[b]["id"], serde_json::json!([0, b]));
        let area = match a.abs_diff(b) {
            1 => h * 0.2,
            6 => 0.4 * 0.2,
            _ => panic!("invalid wall joint"),
        };
        let intersection = shape(&boxes[a], 1).intersect(&shape(&boxes[b], 2));
        if let Some(props) = intersection.mass_properties() {
            if props.volume / area > worst.0 {
                worst = (props.volume / area, a, b);
            }
        }
    }
    // Mechanical energy includes gravity for the fixtures, too. "elastic"
    // in the snapshot is only joint energy. This trace has no impactors.
    let potential: f64 = boxes
        .iter()
        .map(|b| {
            let mass = if b["id"][0] == 1 {
                1000.
            } else {
                m.density * 0.4 * 0.2 * h
            };
            9.81 * mass * b["center"][2].as_f64().unwrap()
        })
        .sum();
    let energy = |key: &str| last["energy"][key].as_f64().unwrap();
    let contact = energy("mechanical") - energy("kinetic") - energy("elastic") - potential;
    println!(
        "lane {} · kinetic {:.6} J · contact stored {:.6} J · contact dissipated {:.3} J",
        shot["lane"],
        energy("kinetic"),
        contact,
        energy("contact_dissipation")
    );
    if worst.0 > 0. {
        // A geometric flag only. This includes elastic closure, and a
        // broken pair can separate and touch again between saved samples.
        println!(
            "lane {} · final maximum V/A {:.5} mm at {} and {} · nominal stroke {:.5} mm",
            shot["lane"],
            1000. * worst.0,
            worst.1,
            worst.2,
            1000. * stroke
        );
    }
}

/// The two inner bearings that sank in the earlier wall runs. Test a
/// necessary condition on this joint’s normal strain energy, not a calibrated
/// target displacement. If the blocks separate this check is inconclusive.
pub fn bearing(
    w: &stress_ref::world::World,
    s: &stress_ref::snapshot::Snapshot,
    lane: i32,
    spatial: bool,
) -> (f64, f64) {
    let a = if lane < 0 { 21 } else { 20 };
    joint(w, s, a, a + 6, spatial).expect("check requires the fractured bearing to remain loaded")
}

/// Measure a singleton pair under the same bound, with the two transverse
/// axes and original area determined by the joint's orientation in the grid.
pub fn joint(
    w: &stress_ref::world::World,
    s: &stress_ref::snapshot::Snapshot,
    a: usize,
    b: usize,
    spatial: bool,
) -> Option<(f64, f64)> {
    let m = oracle_concrete(None);
    // Last contact ledger is from the start of the last explicit substep.
    // Erode each singleton box by a bound on the most any point moved.
    // The linear update uses the end velocity. Angular momentum is
    // preserved during rotation so |omega_mid| <= I_max/I_min * |omega_end|.
    let half = Vec3::new(0.2, 0.1, 0.23);
    let ratio = (half.x.powi(2) + half.z.powi(2)) / (half.x.powi(2) + half.y.powi(2));
    let core = |i: usize, owner: u8, refine: bool| {
        let chunk = &s.chunks[i];
        assert_eq!((chunk.body, chunk.chunk), (0, i));
        assert_eq!(chunk.half_extents, half.to_array());
        assert!(!chunk.anchored);
        assert_eq!(
            s.chunks
                .iter()
                .filter(|x| x.body == 0 && x.cluster == chunk.cluster)
                .count(),
            1
        );
        let (v, omega) = w.solver.chunk_velocity(0, i);
        let dt = w.substep_dt();
        let center = Vec3::from_array(chunk.center);
        let rotation = Mat3 { m: chunk.rotation };
        let angle = dt * ratio * omega.norm();
        let dx = dt * v.norm() + half.norm() * angle;
        assert!(dx < half.y && angle < 0.5);
        if !refine {
            return Polytope::cuboid(center, rotation, half - Vec3::splat(dx), owner);
        }
        transported_core(half, center, rotation, v, omega, dt, owner)
    };
    let lower = |refine| {
        core(a, 1, refine)
            .intersect(&core(b, 2, refine))
            .mass_properties()
    };
    // Retain the previous bound even if the refinement is less informative.
    let inner = lower(true)?;
    let volume = lower(false)?.volume.max(inner.volume);
    let (area, axes) = match b - a {
        1 => (0.2 * 0.46, [1, 2]),
        6 => (0.4 * 0.2, [0, 1]),
        _ => panic!("invalid wall joint {a} - {b}"),
    };
    let stroke = 2. * m.fracture_energy.compression / m.compressive_strength;
    let modulus = m.youngs_modulus / (1. - m.poisson_ratio.powi(2));
    let k = area * modulus / (2. * half.norm());
    let mut required = 0.5 * k * (volume / area - stroke).max(0.).powi(2);
    if spatial {
        // The transverse weights are nonnegative in each original box.
        // Integrating over the transported inner overlap therefore gives
        // a lower bound even if the whole face has not yet seated. Charge
        // the nominal fracture stroke on each of the eight material regions.
        let mut local = 0.;
        for id in [a, b] {
            let dt = w.substep_dt();
            let (v, omega) = w.solver.chunk_velocity(0, id);
            let angle = dt * ratio * omega.norm();
            let error = half.norm() * (2. * angle * angle + 64. * f64::EPSILON);
            let center = Vec3::from_array(s.chunks[id].center) - v * dt;
            let rot = stress_ref::math::Quat::from_rotation_vector(-omega * dt).to_mat3()
                * Mat3 {
                    m: s.chunks[id].rotation,
                };
            let x = rot.transpose() * (inner.centroid - center);
            for axis in axes {
                for sign in [-1., 1.] {
                    let weight = 1. + (sign * x[axis] - error) / half[axis];
                    let over = (inner.volume / area * weight - stroke).max(0.);
                    local += k / 16. * over * over;
                }
            }
        }
        required = required.max(local);
    }
    Some((required, volume * 1000. / area))
}

/// Mean closure over the original bed joint. A tipped pair can have
/// much deeper corners and a correspondingly smaller contact patch.
pub fn course_closure_mm(frame: &Value, a: usize) -> f64 {
    let boxes = &frame["boxes"];
    assert_eq!(boxes[a]["id"], serde_json::json!([0, a]));
    assert_eq!(boxes[a + 6]["id"], serde_json::json!([0, a + 6]));
    assert!(frame["breaks"]
        .as_array()
        .unwrap()
        .contains(&serde_json::json!([a, a + 6])));
    let intersection = shape(&boxes[a], 1).intersect(&shape(&boxes[a + 6], 2));
    intersection.mass_properties().map_or(0., |p| p.volume) * 1000. / (0.4 * 0.2)
}

fn transported_core(
    half: Vec3,
    center: Vec3,
    rotation: Mat3,
    v: Vec3,
    omega: Vec3,
    dt: f64,
    owner: u8,
) -> Polytope {
    let ratio = (half.x.powi(2) + half.z.powi(2)) / (half.x.powi(2) + half.y.powi(2));
    let angle = dt * ratio * omega.norm();
    // Remove rigid transport from the measurement. For an isolated
    // box the centre advances exactly dt * v_end. During rotation
    // L is fixed and ||I_end - I_start|| <= 2 I_max * angle. Thus
    // dt |omega_mid - omega_end| <= 2 angle². The rotation exponential
    // is 1-Lipschitz on skew matrices, so eroding by radius times
    // this bound gives another inner box at force evaluation time.
    let estimate = stress_ref::math::Quat::from_rotation_vector(-omega * dt).to_mat3() * rotation;
    let residual = half.norm() * (2. * angle * angle + 64. * f64::EPSILON);
    assert!(residual < half.y);
    Polytope::cuboid(
        center - v * dt,
        estimate,
        half - Vec3::splat(residual),
        owner,
    )
}

/// Move an asymmetric block forward with constant angular momentum.
/// Check both signs, off-axis rotation and a translation without spin.
/// Every vertex of the test's inner box must lie inside the true start.
#[test]
fn transported_core_is_inside_the_measured_start_pose() {
    use stress_ref::math::Quat;
    let h = Vec3::new(0.2, 0.1, 0.23);
    let inertia = Mat3::diag(Vec3::splat(h.dot(h)) - Vec3::new(h.x * h.x, h.y * h.y, h.z * h.z));
    let c = Vec3::new(-0.4, 0.1, 2.);
    let r = Quat::from_rotation_vector(Vec3::new(0.3, 0.8, -0.4)).to_mat3();
    let dt = 1e-5;
    for w in [
        Vec3::ZERO,
        Vec3::new(3., -5., 1.),
        Vec3::new(-20., 50., -80.),
    ] {
        let l = r * inertia * r.transpose() * w;
        let moved = Quat::from_rotation_vector(w * dt).to_mat3() * r;
        let end_w = (moved * inertia * moved.transpose()).inverse().unwrap() * l;
        let v = Vec3::new(4., 2., -11.);
        let core = transported_core(h, c + v * dt, moved, v, end_w, dt, 1);
        assert_eq!(core.faces().count(), 6);
        for face in core.faces() {
            for p in face.vertices {
                let q = r.transpose() * (*p - c);
                assert!(q.x.abs() <= h.x && q.y.abs() <= h.y && q.z.abs() <= h.z);
            }
        }
    }
}
