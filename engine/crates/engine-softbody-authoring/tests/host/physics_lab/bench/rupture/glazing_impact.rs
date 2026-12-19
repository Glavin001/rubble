//! Distinguish impact from the push of a compressed probe. The
//! controlled comparison exercises both contact laws on the same rig.
use super::*;

// All springs are undamped. Model an ideal frictionless collision,
// with the irreversible energy cost in the brittle links. A unit
// rebound coefficient is the elastic limit for this isolated rig,
// not a measured coefficient for automotive glass or steel panels.
fn elastic_pane(w: &mut ExplicitBeamsWorld, roles: &[&str]) {
    let d = w.continuous.as_mut().unwrap();
    d.surface_impacts = true;
    d.point_particles = true;
    d.velocity_restitution = 1.;
    for (j, &role) in roles.iter().enumerate() {
        if role == "Glass" {
            w.vehicles[0].enable_brittle_impulse(j).unwrap();
        }
    }
}

#[test]
fn compressed_tip_against_mobile_centre() {
    for reflect in [false, true] {
        for incoming in [0., 5.] {
            for compression in [0., 0.003] {
                check(incoming, compression, reflect);
            }
        }
    }
}

fn check(incoming: f32, compression: f32, reflect: bool) {
    // Same 0.5 mm initial clearance as the velocity solve. None of the
    // glass or film links is strained on this step. All mobile nodes
    // experience the same gravity. The four struts are compressed by
    // displacing the rear plate while retaining the original rest lengths.
    let (glass, _) = glazing_pane(true);
    let mut tool = probe(Vec3::Z * (0.0005 + incoming * STEP));
    let m = tool.nodes[0].mass;
    assert!((tool.nodes.iter().map(|n| n.mass).sum::<f32>() - 0.5).abs() < 1e-6);
    assert!(glass.nodes[..3].iter().all(|n| n.mass == 0.1));
    for (i, n) in tool.nodes.iter_mut().enumerate() {
        n.vel = -Vec3::Z * incoming;
        if i > 0 {
            n.pos.z -= compression;
        }
    }
    let mut w = world(vec![glass, tool], Quat::IDENTITY);
    let d = w.continuous.as_mut().unwrap();
    d.surface_impacts = reflect;
    d.velocity_restitution = if reflect { 1. } else { 0. };
    // The first drift puts the tip at clearance and assembles spring
    // forces for the next kick. Require unimpeded approach.
    w.step();
    assert!((z_gap(&w) - 0.0005).abs() < 1e-7);
    let length = |z: f32| (z * z + 2. * 0.05_f32.powi(2)).sqrt();
    let z = 0.1 - compression;
    let force = 4. * 3750. * (length(0.1) - length(z)) * z / length(z);
    let free = -incoming - STEP * force / m;
    assert!(free == 0. || free * STEP < -0.0005);
    // At the centroid each 100 g node takes 1/3 of the impulse.
    // Pair momentum and relative speed give the common pane velocity.
    // A passive reflection reverses only the pre-kick closing speed.
    let rebound = if reflect { incoming } else { 0. };
    let pane_speed = m * (free - rebound) / (m + 0.3);
    let impulse = -0.3 * pane_speed;
    let expected_work = 0.5 * impulse * (rebound - incoming);
    w.step();
    let pane = &w.vehicles[0];
    let tool = &w.vehicles[1];
    let observed = tool
        .nodes
        .iter()
        .map(|n| n.mass * (n.vel.z + incoming))
        .sum::<f32>();
    let work = total_contact_work(&w) as f32;
    println!(
        "V6 reflect={reflect} mass={m} kg input={incoming} m/s compression={compression} m \
         predicted free={free} m/s impulse={observed}/{impulse} N s work={work}/{expected_work} J"
    );
    assert!(!pane.tri_torn(0));
    assert_eq!(w.continuous.as_ref().unwrap().last.ccd.unresolved, 0);
    // At <0.3 m single precision coordinates resolve 30 nm. The
    // velocity check allows 0.1 µm of drift over one 0.5 ms step.
    let tol = 0.0002;
    assert!((observed - impulse).abs() < 0.5 * tol);
    // 0.5 kg * tol bounds impulse error. Integrator work is half
    // impulse times the sum of incoming and outgoing normal speeds.
    let work_tol = tol * (0.25 * incoming + impulse) + 1e-6;
    assert!((work - expected_work).abs() < work_tol);
    let momentum = pane.nodes[..3]
        .iter()
        .map(|n| n.mass * n.vel.z)
        .sum::<f32>();
    assert!((observed + momentum).abs() < 0.8 * tol);
    assert!((tool.nodes[0].vel.z - pane_speed - rebound).abs() < tol);
    for n in &pane.nodes[..3] {
        assert!((n.vel.z - pane_speed).abs() < tol);
        // The tip stays above every vertex at both endpoints and thus
        // throughout the linear drift, regardless of any in-plane motion.
        assert!(tool.nodes[0].pos.z > n.pos.z);
    }
}

// The six glass links can break one step before triangle retirement.
// Record actual collision availability on either side of the loss.
pub(super) fn live_mask(s: &ExplicitBeams) -> u8 {
    assert_eq!(s.triangles.len(), 7);
    (0..7).fold(0, |bits, i| bits | (u8::from(!s.tri_torn(i)) << i))
}

pub(super) fn report_loss(w: &ExplicitBeamsWorld, before: u8, tick: usize) {
    let s = &w.vehicles[0];
    let after = live_mask(s);
    let ccd = &w.continuous.as_ref().unwrap().last.ccd;
    eprintln!(
        "V6 historical 5% marker step {tick} · live face masks {before:07b} → {after:07b} \
         (bit 0 central) · largest loss {:?}",
        ccd.largest_loss
    );
}

// A crossing predicted on the *next* step is still the first impact
// if the previous impulse merely reduced approach to the clearance.
#[test]
fn clearance_then_surface_impact() {
    for (mass, point) in [(0.005, true), (0.010, true), (0.005, false), (0.010, false)] {
        let (mut pane, roles) = glazing_pane(false);
        for n in &mut pane.nodes {
            n.flags |= NODE_IMMOVABLE;
        }
        let mut tip = node(0.00275 * Vec3::Z, mass, NODE_CONTACTER);
        tip.vel = -5. * Vec3::Z;
        let mut w = world(vec![pane, system(vec![tip], vec![])], Quat::IDENTITY);
        elastic_pane(&mut w, &roles);
        w.continuous.as_mut().unwrap().point_particles = point;
        // A finite band stops the free drift from 2.75 to 0.25 mm at its
        // 0.5 mm clearance. This requires −4.5 m/s.
        // Next drift would reach −1.75 mm, so reflect once. On the
        // last step the tip is separating and must coast.
        // A zero-radius particle instead reaches 0.25 mm unopposed,
        // then reflects elastically in the crossing step.
        let lost = if point {
            0.
        } else {
            0.5 * mass * (5. * 5. - 4.5 * 4.5)
        };
        let expected = if point {
            [(0.00025, -5.), (0.00275, 5.), (0.00525, 5.)]
        } else {
            [(0.0005, -4.5), (0.00275, 4.5), (0.005, 4.5)]
        };
        for (depth, speed) in expected {
            w.step();
            let tip = &w.vehicles[1].nodes[0];
            assert!(
                (tip.vel.z - speed).abs() < 0.0002,
                "tip at {depth} m: {tip:?}"
            );
            assert!((tip.pos.z - depth).abs() < 3e-7);
            assert!((total_contact_work(&w) as f32 + lost).abs() < 1e-5);
            assert_eq!(w.continuous.as_ref().unwrap().last.ccd.unresolved, 0);
        }
    }
}

// Preserve the old sampled-law experiment as a comparison. Its response
// is inelastic by default. Legacy global trials may override either law.
pub(super) fn configure(w: &mut ExplicitBeamsWorld, roles: &[&str]) -> bool {
    if std::env::var("RUBBLE_LAB_GLASS").as_deref() == Ok("sampled") {
        return std::env::var("RUBBLE_BRITTLE_IMPULSE").as_deref() == Ok("1");
    }
    elastic_pane(w, roles);
    true
}
