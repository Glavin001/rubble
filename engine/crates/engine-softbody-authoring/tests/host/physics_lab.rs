//! Assembly tests above invariants_small. Predictions use the specimen's gross
//! dimensions and prescribed loads, never the solver's fitted beam parameters.
use engine_softbody::explicit_beams::ExplicitBeams;
use engine_softbody_authoring::authoring::{Material, Skeleton};
use glam::Vec3;

// Idealized 500 x 20 x 1 mm strip, E = 200 GPa, yield stress = 250 MPa.
// Displacement control isolates the constitutive law from timestep stability.
// Each strip is held by the same grips. Divide the area, not the length.
fn parallel_strips(shares: &[f32]) -> Skeleton {
    let mut sk = Skeleton::new("Tensile specimen");
    sk.exact_lengths = true;
    assert!((shares.iter().sum::<f32>() - 1.).abs() < 1e-6);
    for (i, &share) in shares.iter().enumerate() {
        let area = share * 0.020 * 0.001;
        let grade = Material::steel(200e9 * area, 0., 250e6 * area, 0.15, 7850. * area);
        let left = Vec3::Z * (i as f32 * 0.01);
        let a = sk.node(left, 0);
        let b = sk.node(left + 0.5 * Vec3::X, 0);
        // Grips supply the boundary conditions. No free mass is integrated.
        sk.nodes[a as usize].mass = 1.;
        sk.nodes[b as usize].mass = 1.;
        assert!(sk.beam(a, b, grade));
    }
    sk
}

fn spawn(text: &str) -> ExplicitBeams {
    ExplicitBeams::from_truck(text, Vec3::ZERO, Vec3::ZERO, Default::default()).unwrap()
}

#[test]
fn beam_precision_is_opt_in() {
    let sk = parallel_strips(&[0.25, 0.75]);
    let thresholds = |text: &str| spawn(text).beams.iter().map(|b| b.tt).collect::<Vec<_>>();
    assert_eq!(thresholds(&sk.to_truck()), [1300., 3800.]);
    assert_eq!(
        thresholds(&sk.to_truck_precise_beams()),
        sk.beams.iter().map(|b| b.mat.deform).collect::<Vec<_>>()
    );
}

fn reaction(s: &mut ExplicitBeams, extension: f32) -> f64 {
    for pair in s.nodes.chunks_exact_mut(2) {
        pair[0].force = Vec3::ZERO;
        pair[1].force = Vec3::ZERO;
        pair[1].pos = pair[0].pos + (0.5 + extension) * Vec3::X;
    }
    s.step_rest();
    assert!(s.beams.iter().all(|b| !b.broken));
    s.nodes
        .chunks_exact(2)
        .map(|p| {
            assert_eq!(p[0].force, -p[1].force);
            p[0].force.x as f64
        })
        .sum()
}

fn near(quantity: &str, measured: f64, expected: f64, tolerance: f64) {
    assert!(
        (measured - expected).abs() <= tolerance,
        "{quantity}: measured {measured}, expected {expected} ± {tolerance}"
    );
}

#[test]
fn subdividing_a_section_preserves_stiffness_yield_and_permanent_set() {
    // EA/L = 8 MN/m, Fy = 5 kN, xy = Fy/k = 0.625 mm. A bilinear
    // strip taken to 2xy retains xy on unloading in the perfectly plastic
    // limit. Rubble's slight hardening scales with plastic strain (~0.13%).
    const XY: f32 = 0.000625;
    for shares in [&[1.][..], &[0.25, 0.75], &[0.25; 4]] {
        let mut s = spawn(&parallel_strips(shares).to_truck_precise_beams());
        assert_eq!(s.beams.len(), shares.len());
        let half = reaction(&mut s, XY / 2.);
        near("elastic reaction (N)", half, 2500., 2.5);
        near("elastic unloading (N)", reaction(&mut s, 0.), 0., 1.);
        // Check the yield knee and integrate reaction over the full cycle.
        // The 1% work budget includes the finite load increment and hardening.
        let dx = XY / 256.;
        let mut prev = 0.;
        let mut work = 0.;
        let mut onset = None;
        for i in 1..=512 {
            let f = reaction(&mut s, i as f32 * dx);
            work += 0.5 * (prev + f) * dx as f64;
            prev = f;
            if s.beams.iter().any(|b| b.rest > b.rest0) {
                onset.get_or_insert(i);
            }
            if i >= 256 {
                near("yield plateau (N)", f, 5000., 50.);
            }
        }
        assert!(
            matches!(onset, Some(256 | 257)),
            "first set at {onset:?}, expected step 256 or 257"
        );
        for i in (256..512).rev() {
            let f = reaction(&mut s, i as f32 * dx);
            work -= 0.5 * (prev + f) * dx as f64;
            prev = f;
        }
        near("unloaded reaction (N)", prev, 0., 50.);
        for b in &s.beams {
            near(
                "permanent extension (mm)",
                1000. * (b.rest - b.rest0) as f64,
                0.625,
                0.00625,
            );
        }
        // Area inside the force/displacement loop = Fy * xy = 3.125 J.
        near("irreversible work (J)", work, 3.125, 0.03125);
        println!("shares={shares:?} half_load={half:.2} N first_set={onset:?} loop={work:.5} J");
    }
}
