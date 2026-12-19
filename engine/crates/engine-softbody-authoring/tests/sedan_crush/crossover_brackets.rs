//! Check the two service brackets from independently observed kinematics.
//! No force is applied or fed back into the solver.
use super::*;
use engine_softbody::explicit_beams::Beam;

pub(super) fn pair(b: &ExplicitBeams) -> &[Beam] {
    &b.beams[b.beams.len() - 2..]
}

// Positive means compression. The plain strut's trial force is elastic
// plus the dashpot. On axial yield, only half the trial overload remains.
// In tension the plastic increment spends the same amount of capacity
// as an elastic spring would need to take that extra extension.
fn demand(prior: &Beam, e: f64, rate: f64) -> (f64, f64, f64) {
    let elastic = -f64::from(prior.k) * e;
    let trial = elastic - f64::from(prior.c) * rate;
    let mut capacity = f64::from(prior.strength);
    let mut applied = trial.abs();
    let limit = f64::from(if trial > 0. { prior.tc } else { prior.tt });
    if trial * elastic > 0. && applied > limit {
        applied = (applied + limit) * 0.5;
        if trial < 0. {
            capacity += limit + elastic
        }
    }
    (trial, applied, capacity)
}

// Each live bracket reports [signed trial, demand, effective capacity]
// in N. A failed bracket is absent on subsequent steps.
pub(super) fn check(
    name: &str,
    step: usize,
    before: &[Beam],
    b: &ExplicitBeams,
) -> [Option<[f64; 3]>; 2] {
    let mut loads = [None; 2];
    for (side, (old, new)) in before.iter().zip(pair(b)).enumerate() {
        if old.broken {
            assert!(new.broken);
            continue;
        }
        assert_eq!(old.plastic, 0.);
        let a = &b.nodes[old.a as usize];
        let z = &b.nodes[old.b as usize];
        let d = a.pos.as_dvec3() - z.pos.as_dvec3();
        let speed = a.vel.as_dvec3() - z.vel.as_dvec3();
        let len = d.length();
        let (raw, load, capacity) = demand(old, len - f64::from(old.rest), speed.dot(d) / len);
        loads[side] = Some([raw, load, capacity]);
        // Allow f32 differences, dot and sqrt, then force arithmetic.
        // The capacity comparison also includes the tensile increment.
        let eps = f64::from(f32::EPSILON);
        let error = 4.
            * eps
            * (f64::from(old.k) * len + 4. * f64::from(old.c) * speed.length() + raw.abs());
        assert!(
            (f64::from(new.force) - raw).abs() <= error,
            "{name} step {step}, {} trial {raw}, reported {}, allowance {error}",
            old.a,
            new.force
        );
        if new.broken {
            println!("BRACKET {name} step {step} {} trial {raw:.1} N, demand {load:.1} N vs {capacity:.1} N",old.a);
        }
        assert!(
            (load - capacity).abs() > 2. * error,
            "{name} step {step} {} inconclusive demand {load} vs {capacity}",
            old.a
        );
        assert_eq!(
            new.broken,
            load > capacity,
            "{name} step {step} {} {load} vs {capacity}",
            old.a
        );
    }
    loads
}

#[test]
fn bracket_overload_distinguishes_tension_and_compression() {
    let strut = plain(0, 1, 1024., 64., 1., 16., 16.);
    // Equal trial magnitudes, both pass the yield point. In tension
    // the spring stretches an extra 1/128 m beyond the yield strain.
    assert_eq!(demand(&strut, -3. / 128., -1. / 8.), (32., 24., 16.));
    assert_eq!(demand(&strut, 3. / 128., 1. / 8.), (-32., 24., 8.));
    // A dashpot can have a large trial force while elastic tension
    // alone is below yield. The raw force alone cannot predict failure.
    assert_eq!(demand(&strut, 1. / 128., 3. / 16.), (-20., 18., 24.));
}

// Isolate one support at zero speed. At 8 MN/m and 16 kN, 2 mm is
// the boundary. Exercise either side without any solver contacts.
#[test]
fn stepped_bay_breaks_only_the_overloaded_bracket() {
    for sign in [-1., 1.] {
        for (mm, breaks) in [(1., false), (3., true)] {
            let mut b = bay(16_000.);
            let before = pair(&b).to_vec();
            let axis = (b.nodes[14].pos - b.nodes[8].pos).normalize();
            b.nodes[14].pos += axis * (sign * mm * 0.001);
            b.step_rest();
            check("isolated", 1, &before, &b);
            assert_eq!(pair(&b)[0].broken, breaks);
            assert!(!pair(&b)[1].broken);
        }
    }
}

#[test]
#[should_panic(expected = "spurious step 1 8")]
fn rejects_release_without_demand() {
    let mut b = bay(16_000.);
    let before = pair(&b).to_vec();
    b.step_rest();
    let left = b.beams.len() - 2;
    b.beams[left].broken = true;
    check("spurious", 1, &before, &b);
}
