//! Scale extension. Adhered masonry facing on the pulse panel. The panel's
//! core, support, load and every receiver member stay unchanged. Gravity
//! and panel acceleration alone act through the bed of each facing unit.
//!
//! From engine, use RUBBLE_LAB_OUT with cargo test --locked --release
//! --manifest-path stress-oracle/Cargo.toml -p stress-ref --test street_cascade
//! facing:: -- --ignored --nocapture. The energy gates run after recording.
//! The material is an illustrative brittle bed, not calibrated brick data.
use super::*;

const COLUMNS: usize = 5;
const COURSES: usize = 14;
const WIDTH: f64 = 0.196;
const HEIGHT: f64 = 0.096;
const DEPTH: f64 = 0.075;
const STRENGTH: f64 = 0.3e6;

#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub(super) refinement: usize,
    pub(super) both: bool,
    pub(super) endpoint: bool,
}

pub(super) fn install(s: &mut stress_ref::scene::Scene, id: usize, body: usize) {
    let mut bed = Material::analytic_test();
    bed.tensile_strength = STRENGTH;
    bed.cohesion = STRENGTH;
    bed.fracture_energy.tension = 10.;
    s.materials.insert("bed".into(), bed);
    let a = &mut s.bodies[body];
    let panel = a.chunks[id].clone();
    let half = Vec3::new(DEPTH, WIDTH, HEIGHT) * 0.5;
    // Back faces only. Both original collision faces stay bare.
    let side = if body == 0 { -1. } else { 1. };
    let [x, y, z] = panel.half_extents;
    let columns = (2. * y / 0.2).round() as usize;
    let courses = (2. * z / 0.1).round() as usize;
    assert!((2. * y - 0.2 * columns as f64).abs() < 1e-12);
    assert!((2. * z - 0.1 * courses as f64).abs() < 1e-12);
    for i in 0..courses {
        for j in 0..columns {
            let p = Vec3::new(
                panel.center[0] + side * (x + half.x),
                panel.center[1] - y + 0.2 * (j as f64 + 0.5),
                panel.center[2] - z + 0.1 * (i as f64 + 0.5),
            );
            let piece = chunk(p, half, "pier");
            let mut joint = auto_bonds(&[panel.clone(), piece.clone()], |_, _| "bed".into())
                .pop()
                .unwrap();
            assert!((joint.area - WIDTH * HEIGHT).abs() < 1e-12);
            joint.a = id;
            joint.b = a.chunks.len();
            a.bonds.push(joint);
            a.chunks.push(piece);
        }
    }
}

#[derive(Default, serde::Serialize)]
pub(super) struct Debris {
    first_free: Option<usize>,
    peak_moving: usize,
    peak_step: usize,
    first_recontact: Option<usize>,
    impulse_norm_sum: f64,
}

impl Debris {
    // Count only moving singletons, excluding the core and supports.
    pub(super) fn observe(
        &mut self,
        n: usize,
        w: &World,
        bins: &LearnedFrameBins,
        body: usize,
    ) -> (bool, usize) {
        let mut count = 0;
        let mut changed = false;
        let core = [20, 32][body];
        for j in core..w.solver.chunks[body].len() {
            let c = &w.solver.clusters[w.solver.chunks[body][j].cluster];
            if c.anchored
                || c.driven
                || c.activity != Activity::Active
                || c.chunks.as_slice() != [j]
            {
                continue;
            }
            if c.velocity.norm2() > 0. {
                count += 1;
            }
            if bins.contacted[body][j] {
                self.impulse_norm_sum += bins.impulse_force[0][body][j].norm();
                if self.first_recontact.is_none() {
                    self.first_recontact = Some(n);
                    changed = true;
                }
            }
        }
        if count > self.peak_moving {
            // A singleton whose sole member is j cannot also own k != j.
            self.peak_moving = count;
            self.peak_step = n;
            self.first_free.get_or_insert(n);
            changed = true;
        }
        (changed, count)
    }
}

#[test]
fn bed_load_controls() {
    // Under gravity the bed shear is rho * thickness * g. A uniformly
    // accelerating, intact stack would need normal traction rho * t * a
    // from the bed. These are load scales, not dynamic failure times.
    let mass_area = Material::analytic_test().density * DEPTH;
    let mass = mass_area * WIDTH * HEIGHT * (COLUMNS * COURSES) as f64;
    let pull = |speed| mass_area * (M * speed * std::f64::consts::FRAC_PI_2 / 0.008) / (M + mass);
    assert!(mass_area * 9.81 < STRENGTH);
    assert!(pull(0.1) < STRENGTH && pull(28.) > STRENGTH);
    assert!((mass - 197.568).abs() < 1e-9);
}

pub(super) fn check_facing(run: &Value) {
    check_progression(run, 20 + COLUMNS * COURSES);
    let debris = &run["facing"];
    assert_eq!(debris["peak_moving"], COLUMNS * COURSES);
    let free = debris["first_free"].as_u64().unwrap();
    let hit = run["hit"][1].as_u64().unwrap();
    assert!(free as f64 * run["dt"].as_f64().unwrap() > 0.002 && free < hit);
    assert!(hit < debris["first_recontact"].as_u64().unwrap());
    assert!(debris["impulse_norm_sum"].as_f64().unwrap() > 0.);
    assert_eq!(run["energy_ok"], true, "masonry energy after rebound");
}

#[test]
#[ignore = "full CPU scene with adhered masonry"]
fn street_facing() {
    let run = simulate(
        "facing",
        0.,
        28.,
        false,
        Some(Layout {
            refinement: 1,
            both: false,
            endpoint: false,
        }),
    );
    check_facing(&run);
}

#[test]
#[ignore = "full time-step refinement, diagnostic"]
fn refined_facing() {
    let run = simulate(
        "refined",
        0.,
        28.,
        false,
        Some(Layout {
            refinement: 2,
            both: false,
            endpoint: false,
        }),
    );
    check_facing(&run);
}
#[test]
#[ignore = "full CPU control"]
fn light_facing() {
    let run = simulate(
        "light_facing",
        0.,
        0.1,
        false,
        Some(Layout {
            refinement: 1,
            both: false,
            endpoint: false,
        }),
    );
    assert_eq!(run["energy_ok"], true);
    assert_eq!(run["peak"], 0);
    assert_eq!(run["facing"]["peak_moving"], 0);
    assert_eq!(run["hit"], json!([0, 0, 0, 0, 0, 0]));
}
