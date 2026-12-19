//! Tensile strip from the existing coarse control. Attach no extra faces,
//! seams or mass. Launch a spring-backed probe at the still moving sheet.
use super::*;
mod replay;
use engine_softbody::torn_patch::{SectorStrike, TornProbe};

fn launch(side: f32, pull: f32) -> ExplicitBeamsWorld {
    let mut stock = super::super::super::sheet(true);
    for n in &mut stock.nodes {
        n.vel.x = n.pos.x.signum() * pull;
    }
    // 249 mm at 5 m/s arrives 60% into tick 100. Both exterior
    // fragments have cleared x=±200 mm by then except for the torn lips.
    let tip = super::super::super::probe(Vec3::new(side * 0.2, -0.03, 0.249));
    world(vec![stock, tip], Quat::IDENTITY)
}

fn unchanged(a: &ExplicitBeamsWorld, b: &ExplicitBeamsWorld) {
    for (s, t) in a.vehicles.iter().zip(&b.vehicles) {
        assert_eq!(s.nodes.len(), t.nodes.len());
        assert_eq!(s.tri_dead, t.tri_dead);
        for (p, q) in s.nodes.iter().zip(&t.nodes) {
            assert_eq!((p.pos, p.vel, p.force), (q.pos, q.vel, q.force));
        }
    }
    assert_eq!(total_contact_work(a), total_contact_work(b));
}

fn verify(
    side: f32,
    hit: &SectorStrike,
    start_speed: f32,
    before: &[Vec3],
    free: &ExplicitBeamsWorld,
    w: &ExplicitBeamsWorld,
) {
    let sheet = &w.vehicles[0];
    let tip = &free.vehicles[1].nodes[0];
    assert_eq!(hit.tip, 0);
    assert!(sheet.tri_torn(hit.face) && [2, 3].contains(&hit.face));
    assert_eq!(
        free.vehicles[0]
            .nodes
            .iter()
            .filter(|n| n.vel.z != 0.)
            .count(),
        0
    );
    assert_eq!(free.continuous.as_ref().unwrap().total.contact_work, 0.);
    // Independently intersect the unobstructed tip path with z=0. The rear
    // mass and sheet are free to deform. No position resets or time warping.
    let x = *before.last().unwrap();
    let t = x.z / (x.z - tip.pos.z);
    assert!((t - 0.6).abs() < 0.001 && (hit.fraction - t as f64).abs() < 1e-7);
    let p = x.lerp(tip.pos, t).as_dvec3();
    // Each lip in this strip rides on a surviving triangle. The reaction
    // weights are the unique solution to vertical force and x/y moment
    // balance at the point of impact. Solve with signed areas at t.
    let ids = if side < 0. { [0, 2, 3] } else { [4, 5, 7] };
    let [a, b, c] = ids.map(|i| before[i].lerp(free.vehicles[0].nodes[i].pos, t).as_dvec3());
    let twice_area = (b - a).cross(c - a).z;
    assert!(twice_area.abs() > 0.01);
    let weights = [
        (b - p).cross(c - p).z,
        (c - p).cross(a - p).z,
        (a - p).cross(b - p).z,
    ]
    .map(|z| z / twice_area);
    let inverse = 1. / tip.mass as f64 + weights.iter().map(|q| q * q).sum::<f64>();
    let j = -(tip.vel.z as f64) / inverse;
    // One f32 coordinate spacing at 0.5 m over a 0.2 m lever arm
    // gives ~3e-7 in the weights. Include interpolation and cross products.
    assert!((j - hit.impulse_ns).abs() < 1e-8);
    for (i, q) in sheet.nodes.iter().enumerate() {
        assert_eq!(q.mass, 1.);
        let expected = ids
            .iter()
            .position(|k| *k == i)
            .map_or(0., |k| -weights[k] * j);
        assert!((q.vel.z as f64 - expected).abs() < 1e-7);
        if q.pos.x * side < 0. {
            assert_eq!(q.vel.z, 0., "ghost tether");
        }
    }
    let actual = &w.vehicles[1].nodes[0];
    assert!(((actual.vel.z - tip.vel.z) as f64 * tip.mass as f64 - j).abs() < 1e-8);
    assert!(
        (actual.pos.z as f64 - (1. - hit.fraction) * STEP as f64 * actual.vel.z as f64).abs()
            < 1e-8
    );
    let (mf, pf, lf) = totals(free);
    let (mw, pw, lw) = totals(w);
    assert_eq!(mf, mw);
    assert!((pf - pw).length() < 1e-7 && (lf - lw).length() < 1e-7);
    let work = total_contact_work(w);
    assert!((hit.work_j - 0.5 * j * tip.vel.z as f64).abs() < 1e-8);
    assert!((work - w.continuous.as_ref().unwrap().total.contact_work).abs() < 1e-7);
    // After an inelastic strike the normal relative velocity is zero.
    // The ledger uses start-of-step relative speed in the trapezoidal rule.
    assert!((work - 0.5 * j * start_speed as f64).abs() < 1e-7 && -work <= 0.05 * 6.25);
    println!("side {side} {hit:?}, contact work {work} J of 6.25 J probe launch");
}

#[test]
fn moving_lips() {
    let mut reel = replay::Recording::new();
    for side in [-1., 0., 1.] {
        let mut w = launch(side, 5.);
        let mut control = w.clone();
        let mut test = TornProbe::new(&w).unwrap();
        let mut reacted = false;
        reel.start(&w);
        for j in 1..=110 {
            let start_speed = w.vehicles[1].nodes[0].vel.z;
            let mut before = w.vehicles[0].positions();
            before.push(w.vehicles[1].nodes[0].pos);
            control.step();
            let result = test.step(&mut w).unwrap();
            reel.sample(&w, result.as_ref());
            if let Some(hit) = result {
                assert_eq!(j, 100);
                assert_ne!(side, 0.);
                verify(side, &hit, start_speed, &before, &control, &w);
                assert!(test.step(&mut w).is_err(), "first-strike limit");
                reacted = true;
                break;
            }
            unchanged(&w, &control);
        }
        assert_eq!(reacted, side != 0.);
        let s = &w.vehicles[0];
        assert_eq!(s.beams.iter().filter(|b| b.broken).count(), 3);
        assert_eq!((0..6).filter(|&i| s.tri_torn(i)).count(), 2);
        if side == 0. {
            assert_eq!(total_contact_work(&w), 0.);
            assert!(w.vehicles[1].nodes[0].pos.z < -0.02);
        }
    }
    reel.finish();
}

#[test]
fn intact_contact_unchanged() {
    let mut w = launch(0., 0.);
    let mut control = w.clone();
    let mut test = TornProbe::new(&w).unwrap();
    for _ in 0..110 {
        control.step();
        assert!(test.step(&mut w).unwrap().is_none());
        unchanged(&w, &control);
    }
    let work = total_contact_work(&w);
    println!("intact contact work {work} J of 6.25 J");
    assert!(work < 0. && -work < 0.05 * 6.25);
    assert!(w.vehicles[0].beams.iter().all(|b| !b.broken));
}

#[test]
fn simultaneous_tips_are_not_an_isolated_strike() {
    // Two separate points arrive at opposite edges during one step.
    // A single-contact trial must refuse to grade either in isolation.
    let mut sheet = super::super::super::sheet(true);
    for n in &mut sheet.nodes {
        n.vel.x = n.pos.x.signum() * 5.;
    }
    let points = [-0.2, 0.2].map(|x| {
        let mut n = node(Vec3::new(x, -0.03, 0.249), 0.005, NODE_CONTACTER);
        n.vel.z = -5.;
        n
    });
    let mut w = world(vec![sheet, system(points.to_vec(), vec![])], Quat::IDENTITY);
    let mut trial = TornProbe::new(&w).unwrap();
    for _ in 1..100 {
        assert!(trial.step(&mut w).unwrap().is_none());
    }
    assert_eq!(
        trial.step(&mut w).unwrap_err(),
        "multiple sector hits require coupled rows"
    );
    assert!(trial.step(&mut w).is_err());
}
