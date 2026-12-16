//! Axial stock. Measurements, assumptions and limits in docs/lab-materials.md.
use super::*;
use engine_softbody_authoring::authoring::material::axial::{Ends, Stock};

#[derive(Clone, Copy)]
struct Trial {
    recovery: &'static str,
    name: &'static str,
    density: f32,
    modulus: f32,
    proof: f32,
    peak: f32,
    strain: f32,
    rate: f32,
    // Optional DP600-HR validation data: n, true flow at three strains,
    // and work to 10% extension (MJ/m³). Only n enters the grade.
    steel: Option<(f32, [f32; 3], f32)>,
}

const STEEL: Trial = Trial {
    name: "DP600-HR · sheet",
    recovery: "DP600-HR · recovery",
    density: 7850.,
    modulus: 210e9,
    proof: 430e6,
    peak: 629e6,
    strain: 0.204,
    rate: 0.1,
    steel: Some((0.216, [569., 669., 725.], 52.)),
};
const SLOW: Trial = Trial {
    proof: 397e6,
    peak: 628e6,
    strain: 0.233,
    rate: 0.005,
    steel: Some((0.216, [557., 658., 718.], 51.)),
    ..STEEL
};
const AL: Trial = Trial {
    name: "6082-T6 · nominal",
    recovery: "6082-T6 · recovery",
    density: 2710.,
    modulus: 70e9,
    proof: 250e6,
    peak: 290e6,
    strain: 0.06,
    rate: 0.1,
    steel: None,
};
const PP: Trial = Trial {
    name: "Fascia · synthetic",
    recovery: "Fascia · recovery",
    density: 950.,
    modulus: 1.2e9,
    proof: 20e6,
    peak: 25e6,
    strain: 0.15,
    rate: 0.1,
    steel: None,
};
const FOAM: Trial = Trial {
    name: "Foam · synthetic",
    recovery: "Foam · recovery",
    density: 60.,
    modulus: 5e6,
    proof: 0.25e6,
    peak: 0.25e6,
    strain: -0.35,
    rate: 0.5,
    steel: None,
};
const RUBBER: Trial = Trial {
    name: "Rubber · synthetic",
    recovery: "Rubber · recovery",
    density: 1100.,
    modulus: 5e6,
    proof: 1e6,
    peak: 0.25e6,
    strain: -0.05,
    rate: 0.1,
    steel: None,
};

pub(super) fn cases(record: bool) -> Vec<Report> {
    [STEEL, AL, PP, FOAM, RUBBER]
        .map(|trial| pull(record, trial, 1., 1., Vec3::X))
        .into()
}

// Hollomon true flow K εⁿ, normalized at uniform elongation. Convert to
// engineering stress assuming volume conservation during uniform tension.
fn curve(t: Trial) -> Vec<[f32; 2]> {
    let mut knots = vec![[t.proof / t.modulus, t.proof]];
    if let Some((n, _, _)) = t.steel {
        for e in [0.05_f32, 0.10] {
            let true_stress = t.peak * (1. + t.strain) * (e.ln_1p() / t.strain.ln_1p()).powf(n);
            knots.push([e, true_stress / (1. + e)]);
        }
    }
    if t.peak > t.proof {
        knots.push([t.strain, t.peak]);
    }
    knots
}

fn pull(record: bool, t: Trial, gauge: f32, length_factor: f32, axis: Vec3) -> Report {
    // Double thickness and length independently in the controls.
    let length = 0.2 * length_factor;
    let stock = Stock {
        width_m: 0.02,
        thickness_m: 0.002 * gauge,
        density_kg_m3: t.density,
    };
    let spec = stock.coupon(length, &curve(t), Ends::Prescribed).unwrap();
    let mut nodes = spec.nodes.to_vec();
    nodes[1].pos = axis * length;
    let roles = vec!["Axial stock"; spec.beams.len()];
    let mut r = Run::new(
        Scene {
            protocol: Protocol::Cycle(Cycle::axial(
                t.recovery,
                t.name,
                axis * t.strain.signum(),
                length * t.strain.abs(),
                length * t.peak / t.modulus,
                40e-6 * gauge * t.peak,
            )),
            group: "Materials",
            name: t.name,
            method: "Prescribed · axial coupon",
            description: if t.steel.is_some() {
                "Pull a steel strip at 0.1/s to uniform elongation. Compare flow stress and work with held-out measurements from US DOE TRP 0038. The parallel branches share a cross-section."
            } else if t.strain > 0. {
                "Stretch to the nominal peak. Compare reactions with the specified grade. The peak ends this test before fracture."
            } else {
                "Compress the strip, then remove the elastic stroke. Compare permanent set with the specified synthetic material law."
            },
            signal: "Engineering stress",
            unit: "MPa",
        },
        system(nodes, spec.beams),
        roles,
        vec![],
        record,
    );
    let area = 40e-6 * gauge;
    let mass = t.density * 8e-6 * gauge * length_factor;
    let k = t.modulus * 0.0002 * gauge / length_factor;
    for (label, value, target) in [
        ("Section area", spec.area_m2, area),
        ("Mass", r.s.nodes.iter().map(|n| n.mass).sum::<f32>(), mass),
        (
            "Initial axial stiffness",
            r.s.beams.iter().map(|b| b.k).sum::<f32>(),
            k,
        ),
    ] {
        r.band(label, value / target, 0.99999, 1.00001, "×");
    }
    let steps = (t.strain.abs() / t.rate / STEP).round() as usize;
    let de = t.strain / steps as f32;
    // JBeam returns half the elastic overshoot on a yielding step.
    // Do not allow an under-resolved rate to widen this material gate.
    let allowance = 0.5 * de.abs() * t.modulus + 0.001 * t.peak;
    assert!(allowance < 0.05 * t.peak, "under-resolved loading rate");
    let mut onset = None;
    let mut flow = [0.; 3];
    let mut work = 0_f64;
    let mut prev = 0.;
    let mut first = 0.;
    let mut peak = 0_f32;
    r.sample(Input::travel(0., Phase::Drive), 0., false);
    for i in 1..=steps {
        let e = de * i as f32;
        r.grip(1, axis * (length * (1. + e)));
        r.advance(false);
        let stress = r.s.nodes[0].force.dot(axis) / area * 1e-6;
        if r.s.beams[0].rest != r.s.beams[0].rest0 {
            onset.get_or_insert(e.abs());
        }
        if i == (0.5 * (t.proof / t.modulus).min(t.strain.abs()) / de.abs()).round() as usize {
            first = stress * 1e6 / (e * t.modulus);
        }
        peak = peak.max(stress.abs());
        if t.steel.is_some() {
            for (j, target) in [0.05_f32, 0.1, 0.15].into_iter().enumerate() {
                if i == (target.exp_m1() / de).round() as usize {
                    flow[j] = stress * (1. + e);
                }
            }
            if i <= (0.1 / de).round() as usize {
                work += 0.5 * (stress + prev) as f64 * de as f64;
            }
        }
        prev = stress;
        r.sample(
            Input::travel(length * e, Phase::Drive).with_reaction(r.s.nodes[1].force.dot(axis)),
            stress,
            i == steps && t.strain > 0.,
        );
    }
    r.band("Elastic stress ratio", first, 0.999, 1.001, "×");
    if let Some((_, measured, area10)) = t.steel {
        for ((label, y), target) in ["Flow at 0.05", "Flow at 0.10", "Flow at 0.15"]
            .into_iter()
            .zip(flow)
            .zip(measured)
        {
            r.band(label, y, 0.95 * target, 1.05 * target, "MPa");
        }
        r.band(
            "Work to 10%",
            work as f32,
            area10 * 0.95,
            area10 * 1.05,
            "MJ/m³",
        );
    }
    let yield_strain = t.proof / t.modulus;
    if yield_strain < t.strain.abs() {
        r.band(
            "First yield",
            onset.unwrap_or_default(),
            yield_strain - 2e-7,
            yield_strain + de.abs() + 2e-7,
            "strain",
        );
    } else {
        r.count("Unexpected yielding", usize::from(onset.is_some()), 0);
    }
    r.band(
        "Peak stress",
        peak,
        1e-6 * (t.peak - 0.001 * t.peak),
        1e-6 * (t.peak + allowance),
        "MPa",
    );
    if t.strain < 0. {
        let set = (t.strain.abs() - yield_strain).max(0.);
        for i in 1..=200 {
            let e = t.strain + (t.strain.abs() - set) * ramp(i, 200);
            r.grip(1, axis * (length * (1. + e)));
            r.advance(false);
            let stress = r.s.nodes[0].force.dot(axis) / area * 1e-6;
            r.sample(
                Input::travel(length * e, Phase::Return)
                    .with_reaction(r.s.nodes[1].force.dot(axis)),
                stress,
                i == 200,
            );
        }
        r.band(
            "Permanent compression",
            1. - r.s.beams[0].rest / length,
            set - 1e-5,
            set + 1e-5,
            "strain",
        );
        r.band(
            "Unloaded force",
            r.s.nodes[0].force.length(),
            0.,
            0.001,
            "N",
        );
    }
    r.count("Premature breaks", r.broken(), 0);
    r.report
}

#[test]
fn material_controls() {
    for t in [STEEL, SLOW, AL, PP, FOAM, RUBBER] {
        for (gauge, length) in [(1., 2.), (2., 1.)] {
            let report = pull(false, t, gauge, length, Vec3::NEG_Z);
            for c in report
                .checks
                .iter()
                .chain(&report.companion.as_ref().unwrap().checks)
            {
                if t.steel.is_some() && gauge == 2. {
                    println!("{} / {} = {} {}", t.rate, c.label, c.value, c.unit);
                }
                assert!(
                    c.pass,
                    "{} {} {} [{},{}]",
                    t.name, c.label, c.value, c.min, c.max
                );
            }
        }
    }
}

#[test]
fn reject_bad_sections_or_unstable_free_specimens() {
    let stock = Stock {
        width_m: 0.02,
        thickness_m: 0.002,
        density_kg_m3: 7850.,
    };
    let knots = curve(STEEL);
    assert!(stock.coupon(0.2, &knots, Ends::Free).is_err());
    let steel = stock.coupon(0.2, &knots, Ends::Prescribed).unwrap();
    assert!(steel.nodes.iter().all(|n| n.has(NODE_IMMOVABLE)));
    assert!((steel.free_step_limit_s - 38.67e-6).abs() < 0.01e-6);
    for bad in [0., -1., f32::NAN, f32::INFINITY] {
        for s in [
            Stock {
                width_m: bad,
                ..stock
            },
            Stock {
                thickness_m: bad,
                ..stock
            },
            Stock {
                density_kg_m3: bad,
                ..stock
            },
        ] {
            assert!(s.coupon(0.2, &knots, Ends::Prescribed).is_err());
        }
        assert!(stock.coupon(bad, &knots, Ends::Prescribed).is_err());
        assert!(stock.coupon(0.2, &[[0.1, bad]], Ends::Prescribed).is_err());
    }
    for bad in [
        vec![],
        vec![[0.1, 1.], [0.1, 2.]],
        vec![[0.1, 1.], [0.2, 0.5]],
        vec![[0.1, 1.], [0.2, 3.]],
    ] {
        assert!(stock.coupon(0.2, &bad, Ends::Prescribed).is_err());
    }
}

#[test]
fn free_rubber_follows_the_two_mass_solution() {
    let stock = Stock {
        width_m: 0.02,
        thickness_m: 0.002,
        density_kg_m3: RUBBER.density,
    };
    let rubber = stock.coupon(0.2, &curve(RUBBER), Ends::Free).unwrap();
    let mut s = system(rubber.nodes.to_vec(), rubber.beams);
    let speed = 0.5;
    s.nodes[0].vel.x = -speed;
    s.nodes[1].vel.x = speed;
    // Undamped symplectic Euler relative mode. Neither endpoint is driven.
    let omega = 2. * (RUBBER.modulus / RUBBER.density).sqrt() / 0.2;
    let theta = 2. * (omega * STEP * 0.5).asin();
    let amplitude = 2. * speed * STEP / theta.sin();
    for i in 1..=200 {
        s.step_nodes();
        for n in &mut s.nodes {
            n.force = Vec3::ZERO;
        }
        s.step_rest();
        let extension = s.nodes[1].pos.x - s.nodes[0].pos.x - 0.2;
        let exact = amplitude * (i as f32 * theta).sin();
        assert!((extension - exact).abs() < 0.001 * amplitude);
    }
}
