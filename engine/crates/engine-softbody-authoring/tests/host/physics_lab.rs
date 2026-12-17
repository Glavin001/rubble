//! Assembly tests above invariants_small. Predictions use the specimen's gross
//! dimensions and prescribed loads, never the solver's fitted beam parameters.
mod bench;
mod export;
mod transfer;

use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, NODE_IMMOVABLE, STEP};
use engine_softbody::jbeam::load_jbeam;
use engine_softbody_authoring::authoring::{Material, Skeleton};
use glam::Vec3;
use serde_json::json;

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

// Two members in series on a horizontal guide. Only the grips are driven.
// The centre mass finds the partition of travel through the 2 kHz integrator.
fn series_pair(reverse: bool) -> ExplicitBeams {
    let section = |k: f64, proof: f64| {
        json!({
            "beamSpring":k, "beamDamp":150., "beamDeform":proof,
            "deformLimitStress":proof, "beamStrength":"FLT_MAX"
        })
    };
    let mut grades = [section(100_000., 1000.), section(400_000., 6000.)];
    if reverse {
        grades.reverse();
    }
    let file = json!({"specimen":{
        "slotType":"main",
        "nodes":[["id","posX","posY","posZ"],{"nodeWeight":1.},
                 ["left",0.,0.,0.],["centre",0.5,0.,0.],["right",1.,0.,0.]],
        "beams":[["id1:","id2:"],["left","centre",grades[0]],["centre","right",grades[1]]]
    }})
    .to_string();
    guided_slider(&file)
}

// Node 1 moves axially between two prescribed grips.
fn guided_slider(file: &str) -> ExplicitBeams {
    let desc = load_jbeam(&[("pair.jbeam", file)], None).unwrap();
    let settings = ExplicitBeamsSettings {
        drag: false,
        ..Default::default()
    };
    let (mut s, _) =
        ExplicitBeams::from_desc_jbeam_raycast(&desc, Vec3::Y * 5., Vec3::ZERO, settings).unwrap();
    assert_eq!(s.nodes.len(), 3);
    assert_eq!(s.beams.len(), 2);
    for i in [0, 2] {
        s.nodes[i].flags |= NODE_IMMOVABLE;
    }
    s
}

fn compress(s: &mut ExplicitBeams, stroke: f32, expected_n: f64) {
    let start = s.nodes[2].pos;
    let axis = (s.nodes[0].pos - start).normalize();
    assert!(axis.x.abs() > 0.999);
    // One second of smooth grip travel, then a 100 ms hold. Check the
    // entire last 25 ms. The only external force on the slider is the
    // transverse guide reaction cancelling gravity.
    for i in 1..=2200 {
        let t = i.min(2000) as f32 / 2000.;
        let pos = start + axis * (stroke * t * t * (3. - 2. * t));
        s.nodes[2].vel = (pos - s.nodes[2].pos) / STEP;
        s.nodes[2].pos = pos;
        s.nodes[1].force.y = 0.;
        s.step();
        assert!(s.beams.iter().all(|b| !b.broken));
        if i > 2150 {
            for b in &s.beams {
                near("held force (N)", b.force as f64, expected_n, 1.);
            }
        }
    }
}

#[test]
fn series_pair_localizes_crush_in_the_weaker_member() {
    // 1/k = 1/100000 + 1/400000. At yield 10 + 2.5 mm are
    // elastic. A 42.5 mm stroke leaves 30 mm of permanent shortening.
    // 1 N covers floating point cancellation at metre-scale positions.
    // Allow 0.1 mm of set error (one step at the peak grip speed is 28 µm).
    for reverse in [false, true] {
        let mut s = series_pair(reverse);
        compress(&mut s, 0.00625, 500.);
        assert!(s.beams.iter().all(|b| b.rest == b.rest0));
        compress(&mut s, 0.03625, 1000.);
        let weak = s.beams.iter().find(|b| b.k == 100_000.).unwrap();
        let strong = s.beams.iter().find(|b| b.k == 400_000.).unwrap();
        near(
            "weak set (mm)",
            1000. * (weak.rest0 - weak.rest) as f64,
            30.,
            0.1,
        );
        assert_eq!(strong.rest, strong.rest0);
        let set = weak.rest0 - weak.rest;
        println!(
            "reverse={reverse} weak set={:.4} mm strong set=0 mm",
            1000. * set
        );
        compress(&mut s, -0.0125, 0.);
        for b in &s.beams {
            let length = s.nodes[b.a as usize]
                .pos
                .distance(s.nodes[b.b as usize].pos);
            near(
                "unloaded member length (m)",
                length as f64,
                if b.k == 100_000. { 0.47 } else { 0.50 },
                1e-4,
            );
        }
    }
}

// Parallel attachments to a sliding bracket. Both anchors are to its
// left. The two load paths have different lengths but the same stiffness.
#[test]
fn surviving_fastener_takes_the_load_then_releases() {
    let file = json!({"specimen":{
        "slotType":"main",
        "nodes":[["id","posX","posY","posZ"],{"nodeWeight":1.},
                 ["a",0.,0.,0.],["slider",0.5,0.,0.],["b",0.25,0.,0.]],
        "beams":[["id1:","id2:"],
            {"beamSpring":100000., "beamDamp":300., "beamDeform":10000.},
            ["a","slider",{"beamStrength":300., "breakGroup":"clip"}],
            ["b","slider",{"beamStrength":1200., "breakGroup":"bolt"}]]
    }})
    .to_string();
    let mut s = guided_slider(&file);
    let origin = s.nodes[1].pos;
    let axis = (origin - s.nodes[0].pos).normalize();
    let clip = s.beams.iter().position(|b| b.strength == 300.).unwrap();
    let bolt = 1 - clip;
    assert_ne!(s.beams[clip].group, s.beams[bolt].group);
    // 400 N splits into 200 N each. At 800 N half exceeds clip proof,
    // leaving the bolt carrying 800 N. Forces are prescribed on the free
    // slider, so no displacement, release or load sharing is scripted.
    let mut start = 0.;
    let mut releases = vec![];
    for (load, mm) in [(400., 2.), (800., 8.), (0., 0.), (1400., 0.)] {
        for i in 1..=1200 {
            let f = start + (load - start) * ((i as f32 / 1000.).min(1.));
            s.nodes[1].force.y = 0.;
            s.nodes[1].force += axis * f;
            s.step();
            if releases.is_empty() && s.beams[clip].broken {
                releases.push(f);
            }
            if releases.len() == 1 && s.beams[bolt].broken {
                releases.push(f);
            }
            if i <= 1150 {
                continue;
            }
            assert_eq!(s.beams[clip].broken, load != 400.);
            assert_eq!(s.beams[bolt].broken, load > 1200.);
            if load > 1200. {
                // No hidden tether after both sites have released.
                near(
                    "remaining axial force (N)",
                    s.nodes[1].force.dot(axis) as f64,
                    0.,
                    0.01,
                );
                assert!(s.nodes[1].vel.dot(axis) > 0.);
            } else {
                let dx = (s.nodes[1].pos - origin).dot(axis);
                near("slider travel (mm)", dx as f64 * 1000., mm, 0.01);
                let force = if load == 400. { 200. } else { load };
                near(
                    "bolt reaction (N)",
                    -s.beams[bolt].force as f64,
                    force as f64,
                    1.,
                );
            }
        }
        println!(
            "load={load} N clip_released={} bolt_released={} total_reaction={:.2} N",
            s.beams[clip].broken,
            s.beams[bolt].broken,
            -s.nodes[1].force.dot(axis)
        );
        start = load;
    }
    // The last ramp changes by at most 1.4 N/step. Allow two steps
    // for the force update plus the first sample over the threshold.
    assert_eq!(releases.len(), 2);
    near("clip release load (N)", releases[0] as f64, 600., 2.8);
    near("bolt release load (N)", releases[1] as f64, 1200., 2.8);
    println!("release loads (N) = {releases:?}");
}
