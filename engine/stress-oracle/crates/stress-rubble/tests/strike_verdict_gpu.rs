//! The in-step strike's opt-in verdicts on the GPU (fracture.slang `gi_verdict`, `gp_verdict`,
//! `capability::PulseModel::{Split, Pulse, Energy, PulseLine, PulsePlug}`) against their f64
//! twin (stress-ref strike_verdict.rs, strike_plug.rs), on the GPU's own strike: its increment, its record (the point
//! struck, the chunk, the direction), its pulse and frequency, and the load path's state
//! before the step. Every bond the twin breaks is broken on the GPU, and the in-step pass
//! breaks as many as the twin, but for bonds within f32 of a verdict's edge. PulsePlug's
//! striker leaves at the twin's exchange speed (strike_plug.rs `exchange`) on the GPU's own
//! breaks. (engine/stress-oracle/findings/load-path-strike-overbreak.md,
//! strike-plug-and-passage.md.)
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
    // PulseLine, PulsePlug: the cylinder through the depth along the record's direction (the
    // contact normal), of radius the depth plus the Hertz contact's (strike_plug.rs).
    let line = matches!(pulse, PulseModel::PulseLine | PulseModel::PulsePlug);
    let concrete = scene.material(&scene.bodies[0].chunks[0].material);
    let e_chunk = concrete.youngs_modulus * scene.sim.stiffness_scale / (1.0 - concrete.poisson_ratio * concrete.poisson_ratio);
    let e_star = 1.0 / (1.0 / (rec.modulus as f64).max(1.0) + 1.0 / e_chunk);
    let a = stress_ref::strike_plug::hertz_contact_radius(rec.m_eff as f64, rec.face as f64, e_star, rec.speed as f64);
    let near_of = |i: usize| if line { stress_ref::strike_plug::line_near(net.bonds[i].centroid, contact, u, depth, a) } else { (net.bonds[i].centroid - contact).norm() <= depth };
    let verdict = |i: usize, scale: f64| {
        let b = &laws[i];
        let near = near_of(i);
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
    if pulse == PulseModel::PulsePlug {
        // The striker's outcome: the twin's plug (the pieces wholly within the cylinder, by the
        // GPU's own breaks), the fracture work of those breaks, and `strike_plug::exchange`.
        let broken: Vec<bool> = intact.iter().map(|&b| !b).collect();
        let n = net.chunks.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        for (i, b) in net.bonds.iter().enumerate() {
            if !broken[i] {
                let (ra, rb) = (find(&mut parent, b.a), find(&mut parent, b.b));
                parent[ra] = rb;
            }
        }
        let piece: Vec<usize> = (0..n).map(|x| find(&mut parent, x)).collect();
        let rad = stress_ref::strike_plug::near_radius(depth, a);
        let outside: std::collections::HashSet<usize> = (0..n).filter(|&c| net.chunks[c].support || !stress_ref::strike_plug::in_cylinder(net.chunks[c].centre, contact, u, depth, rad)).map(|c| piece[c]).collect();
        let plug_mass: f64 = (0..n).filter(|&c| !outside.contains(&piece[c])).map(|c| net.chunks[c].mass).sum();
        let work: f64 = (0..net.bonds.len())
            .filter(|&i| broken[i])
            .map(|i| {
                let b = &laws[i];
                let near = near_of(i);
                let q = net.force(i, &standing).add(&net.force(i, &inc).scale(if near { 1.0 } else { dlf }));
                stress_ref::strike_plug::fracture_energy(&b.strength, &b.geometry, &b.stiffness, &q, b.weibull, !near)
            })
            .sum();
        let e = stress_ref::strike_plug::exchange(rec.mass as f64, rec.speed as f64, plug_mass, work);
        let shot_v = w.shot_states(gpu)[0].1;
        let along = shot_v[0] * u.x + shot_v[1] * u.y + shot_v[2] * u.z;
        println!("PulsePlug at {speed} m/s: plug {plug_mass:.1} kg, fracture work {work:.1} J; the twin's exit {:.3} m/s, the GPU's striker after the frame {along:.3} m/s", e.out);
        assert!(plug_mass > 0.0 && !e.stops, "the plug leaves");
        assert!((along - e.out).abs() <= 0.01 * e.out + 0.05, "the striker's speed after the strike: GPU {along}, twin {}", e.out);
    }
}

#[test]
fn the_gpu_verdicts_match_their_twin() {
    let gpu = Gpu::new().expect("GPU");
    for pulse in [PulseModel::Split, PulseModel::Pulse, PulseModel::Energy] {
        compare(&gpu, pulse, 250.0);
    }
    compare(&gpu, PulseModel::Pulse, 100.0);
    for pulse in [PulseModel::PulseLine, PulseModel::PulsePlug] {
        compare(&gpu, pulse, 250.0);
        compare(&gpu, pulse, 100.0);
    }
}
