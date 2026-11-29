//! The in-step strike's opt-in verdicts on the GPU (fracture.slang `gi_verdict`,
//! `capability::PulseModel::{Split, Pulse, Energy}`) against their f64 twin (stress-ref
//! strike_verdict.rs), on the GPU's own strike: its increment, its record (the point
//! struck, the chunk, the direction), its pulse and frequency, and the load path's state
//! before the step. Every bond the twin breaks is broken on the GPU, and the in-step pass
//! breaks as many as the twin, but for bonds within f32 of a verdict's edge.
//! (engine/stress-oracle/findings/load-path-strike-overbreak.md.)
//!
//!   cargo test --release -p stress-rubble --features gpu --test strike_verdict_gpu
#![cfg(feature = "gpu")]

use stress_gpu::gpu::Gpu;
use stress_ref::capability::{ImpactResponse, Profile, PulseModel};
use stress_ref::load_path::Dof;
use stress_ref::math::Vec3;
use stress_ref::scene::{Methods, Scene};
use stress_rubble::scenes::{shot_at, shot_wall};
use stress_rubble::threshold::{FractureOptions, ThresholdWorld};

const R: f64 = 0.05;

fn prepared(scene: Scene) -> Scene {
    let mut scene = scene.with_derived();
    scene.sim.methods = Methods::established();
    Profile::LoadPath.apply_scene(&mut scene);
    scene
}

fn dof(x: &[[f32; 4]; 2]) -> Dof {
    [x[0][0] as f64, x[0][1] as f64, x[0][2] as f64, x[1][0] as f64, x[1][1] as f64, x[1][2] as f64]
}

/// The 4.1 kg ball at `speed` into the anchored 0.2 m wall under `pulse`: the twin's
/// verdict and the GPU's, bond by bond.
fn compare(gpu: &Gpu, pulse: PulseModel, speed: f64) {
    let scene = prepared(shot_wall(2, true));
    let mass = 7850.0 * 4.0 / 3.0 * std::f64::consts::PI * R * R * R;
    let options = FractureOptions { contact: None, toi_ccd: None, crush: false, strike_prediction: None, strike: None, impact_response: Some(ImpactResponse { pulse, scale_pct: 100 }) };
    let mut w = ThresholdWorld::with_options(gpu, &scene, R, mass, Profile::LoadPath, options).expect("fracture world");
    assert!(w.launch(gpu, &shot_at(R, mass, [0.05, -(1.5 * speed / 60.0 + 0.2), 0.55], [0.0, speed, 0.0])));
    let net = w.load_path_network();
    let laws: Vec<stress_ref::solver::RtBond> = w.bond_laws().into_iter().cloned().collect();
    let wall = w.tables.chunk_body[0] as usize;
    let mut standing: Vec<Dof> = Vec::new();
    for _ in 0..30 {
        standing = w.fracture.lp_displacements(gpu).iter().map(dof).collect();
        w.step_frame(gpu).expect("frame");
        if w.fracture.counters(gpu).contact_strikes > 0 {
            break;
        }
    }
    let c = w.fracture.counters(gpu);
    assert_eq!(c.contact_strikes, 1, "{pulse:?}: one strike");
    assert_eq!(c.error, 0, "{pulse:?}: no error bits");
    let rec = w.fracture.contact_strikes(gpu)[wall];
    let [_, tau, omega] = w.fracture.impact_responses(gpu)[wall];
    let inc: Vec<Dof> = w.fracture.contact_increments(gpu).iter().map(|c| dof(&[c[0], c[1]])).collect();
    let intact = w.fracture.bonds_intact(gpu);
    let dlf = if pulse == PulseModel::Energy { 1.0 } else { stress_ref::impact_response::dynamic_factor(omega as f64, tau as f64) };
    // The anchored wall's frame is the world's: the point struck on its chunk's face.
    let v3 = |a: [f32; 3]| Vec3::new(a[0] as f64, a[1] as f64, a[2] as f64);
    let (contact, u, k) = (v3(rec.contact), v3(rec.direction), rec.chunk as usize);
    assert!((net.chunks[k].centre - contact).norm() < 0.1, "the record's chunk is the one struck");
    let alive = vec![true; net.bonds.len()];
    let depth = stress_ref::strike_verdict::member_depth(&net, &alive, k, contact, u).expect("a depth");
    assert!((depth - 0.2).abs() < 1e-3, "the wall's depth along the strike: {depth}");
    let verdict = |i: usize, scale: f64| {
        let b = &laws[i];
        let near = (net.bonds[i].centroid - contact).norm() <= depth;
        stress_ref::strike_verdict::breaks(pulse, near, dlf, &b.strength, &b.geometry, &b.stiffness, b.weibull, &net.force(i, &standing), &net.force(i, &inc).scale(scale))
    };
    let (mut twin, mut edge, mut missed) = (0, 0, Vec::new());
    for i in 0..net.bonds.len() {
        let (lo, mid, hi) = (verdict(i, 0.998), verdict(i, 1.0), verdict(i, 1.002));
        if lo != hi {
            edge += 1;
            continue;
        }
        if mid {
            twin += 1;
            if intact[i] {
                missed.push(i);
            }
        }
    }
    println!("{pulse:?} at {speed} m/s: dlf {dlf:.4} (omega {omega:.1}, tau {tau:.3e}); twin breaks {twin} (+{edge} at an edge), the GPU's pass {}", c.contact_breaks);
    assert!(twin > 0, "{pulse:?}: the strike breaks something");
    assert!(missed.is_empty(), "{pulse:?}: the twin breaks bonds the GPU kept: {missed:?}");
    assert!((c.contact_breaks as i64 - twin as i64).abs() <= edge as i64, "{pulse:?}: the GPU's pass broke {}, the twin {twin} (+{edge})", c.contact_breaks);
}

#[test]
fn the_gpu_verdicts_match_their_twin() {
    let gpu = Gpu::new().expect("GPU");
    for pulse in [PulseModel::Split, PulseModel::Pulse, PulseModel::Energy] {
        compare(&gpu, pulse, 250.0);
    }
    compare(&gpu, PulseModel::Pulse, 100.0);
}
