//! V8 follower isolation. No other vehicle exists. A parked car and a coasting
//! car should take their own weight without acquiring permanent deformation.
//! Test beyond the 12 ms opening so delaying first yield cannot satisfy it.
//!
//! The stock hood's hdrg points are depth rigidifiers (fe_import/reduce).
//! connect links each to every sheet node as a Brace. strength_wire::set_yields
//! gives a brace a fraction of nearby chord capacity, attenuates it over weak
//! sections and caps the bay's summed contribution. fit::fit assigns springs
//! from node budgets independently. Thus a link with only 3.57 N capacity can
//! receive the same 269200 N/m as a link carrying 197 N. That is an effective
//! proof extension of 13 microns, before the viscous contribution.
//!
//! The boot lid's depth rigidifiers have the same fault (58 N of capacity on
//! 476700 N/m), so the comparison covers its sheet too.
//!
//! The equal-strain comparison below changes only a private test copy. It
//! can substantially soften sections, so proving the absence of idle damage
//! cannot justify adoption without checking loaded stiffness and crash work.
#[path = "stock_kit/launch.rs"]
mod launch;
mod stock_kit;
use engine_softbody::{
    crash_reference::Template,
    explicit_contact::{Dat, ExplicitBeamsWorld},
    BeamKind, SoftVehicleDesc,
};

// For parallel axial bars with common proof stress and effective modulus,
// F_i = A_i σ, k_i L_i = A_i E. Therefore F_i / (k_i L_i) = σ / E,
// independent of their individual areas. At a junction take the smallest
// common proof strain allowed by *all* initial spring ceilings. Both ends
// constrain each link. This is an upper bound on stiffness, not a law for
// the flexural response of a real hood.
fn partition(desc: &mut SoftVehicleDesc) -> usize {
    let mut strain = vec![0.0f32; desc.nodes.len()];
    let mut links = Vec::new();
    for (i, b) in desc.beams.iter().enumerate() {
        let [a, z] = [b.a as usize, b.b as usize];
        let group = desc.nodes[a].self_group;
        if group == 0
            || desc.nodes[z].self_group != group
            || !matches!(
                desc.node_groups[group as usize - 1].as_str(),
                "kit_midsize_body" | "kit_midsize_hood" | "kit_midsize_trunk"
            )
            || b.kind != BeamKind::Normal
            || !b.deform.is_finite()
            || !b.strength.is_infinite()
            || b.break_group != 0
            || b.precompression != 1.0
        {
            continue;
        }
        let l = desc.rest_length(b);
        let eps = b.deform / (l * b.spring);
        assert!(eps.is_finite() && eps > 0.);
        for n in [a, z] {
            strain[n] = strain[n].max(eps)
        }
        links.push((i, l));
    }
    let mut changed = 0;
    for (i, l) in links {
        let b = &mut desc.beams[i];
        let eps = strain[b.a as usize].max(strain[b.b as usize]);
        let k = b.deform / (l * eps);
        if k < b.spring {
            // Preserve damping ratio for unchanged endpoint masses.
            b.damp *= (k / b.spring).sqrt();
            b.spring = k;
            changed += 1;
        }
    }
    changed
}

fn inspect(t: &Template, speed: f32, lifted: bool) -> usize {
    let mut car = launch::launcher(t, speed, false)(1.).0;
    if lifted {
        car.origin.y += 2.;
    }
    let initial = car.clone();
    let mut w = ExplicitBeamsWorld::new(vec![car]);
    let mut d = Dat::new(0.08, 0.85);
    d.velocity = true;
    d.measure_energy = true;
    w.continuous = Some(d);
    w.enable_ledger();
    let mut seen = std::collections::BTreeSet::new();
    let mut peak = 0.0f32;
    let mut load = 0.;
    for step in 1..=600 {
        w.step();
        let car = &w.vehicles[0];
        let wheels = &car.drive.as_ref().unwrap().wheels;
        assert_eq!(wheels.len(), 4);
        if step == 1 {
            for wheel in wheels {
                assert_eq!(wheel.contact, !lifted);
                assert_eq!(wheel.motor_torque, 0.);
                load += wheel.load;
            }
            assert_eq!(load > 0., !lifted);
        }
        if lifted {
            assert!(wheels.iter().all(|w| !w.contact && w.load == 0.));
        }
        assert!(car
            .nodes
            .iter()
            .all(|n| n.pos.is_finite() && n.vel.is_finite()));
        assert_eq!(car.beams.len(), initial.beams.len());
        for (i, (b, r)) in car.beams.iter().zip(&initial.beams).enumerate() {
            assert!(!b.broken && b.rest.is_finite());
            peak = peak.max((b.rest - r.rest).abs());
            if b.rest != r.rest && seen.insert(i) && seen.len() == 1 {
                println!(
                    "first step {step} #{i} {} - {} rest {} -> {} k {} c {} proof {} N",
                    t.desc.nodes[b.a as usize].name,
                    t.desc.nodes[b.b as usize].name,
                    r.rest,
                    b.rest,
                    r.k,
                    r.c,
                    r.gate
                );
            }
        }
        if step == 24 || step == 600 {
            let work = w.continuous.as_ref().unwrap().total.contact_work;
            assert!(work.is_finite());
            println!("step {step}, {speed} km/h lifted={lifted}, initial load {load} N, {} yielded, peak set {} mm, contact {work} J",seen.len(),peak*1e3);
        }
    }
    seen.len()
}

#[test]
fn suspension_load_control() {
    let mut t = stock_kit::template();
    for speed in [0., 50.] {
        assert_eq!(inspect(&t, speed, true), 0);
    }
    let changed = partition(&mut t.desc);
    println!("Diagnostic only, repartitioned {changed} springs");
    assert!(changed > 0);
    for speed in [0., 50.] {
        assert_eq!(inspect(&t, speed, false), 0);
    }
}

#[test]
#[ignore = "V8 stock unstruck followers yield under ordinary support loads"]
fn stock_unstruck() {
    let t = stock_kit::template();
    assert_eq!([0., 50.].map(|speed| inspect(&t, speed, false)), [0, 0]);
}

// Two parallel equal-length elastic rods, one four times the area of
// the other, both at their step stability ceiling. A third, breakable
// connector in parallel must retain its own force-displacement law.
#[test]
fn parallel_rods_share_according_to_area() {
    use engine_softbody::{SoftBeam, SoftNode};
    let mut desc = SoftVehicleDesc::default();
    desc.node_groups.push("kit_midsize_hood".to_owned());
    for z in [0., 0.5] {
        desc.nodes.push(SoftNode {
            position: [0., 0., z],
            self_group: 1,
            ..Default::default()
        });
    }
    for (deform, strength) in [(64., f32::INFINITY), (16., f32::INFINITY), (128., 256.)] {
        desc.beams.push(SoftBeam {
            a: 0,
            b: 1,
            spring: 8192.,
            damp: 8.,
            deform,
            strength,
            ..Default::default()
        });
    }
    let initial = desc.clone();
    assert_eq!(partition(&mut desc), 1);
    // At extension 1/128 m both reach proof, and the damping ratio stays fixed.
    let mut expected = initial;
    expected.beams[1].spring = 2048.;
    expected.beams[1].damp = 4.;
    assert_eq!(desc, expected);
    for b in &desc.beams[..2] {
        assert_eq!(b.spring / 128., b.deform);
    }
}

#[path = "kit_unstruck/service.rs"]
mod service;
#[test]
#[ignore = "V8 diagnostic on a modified copy, including the reverse control"]
fn balanced_sections_under_service_load() {
    let mut t = stock_kit::template();
    service::apply(&mut t.desc);
    assert_eq!(
        [0., 50., -50.].map(|speed| inspect(&t, speed, false)),
        [0, 0, 0]
    );
}
