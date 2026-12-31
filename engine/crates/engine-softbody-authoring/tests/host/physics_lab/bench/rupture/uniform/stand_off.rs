//! Independent actuator control, alongside the original short punch.
//! Same footprint, mass and small-displacement axial stiffness. The
//! payload and struts keep all their ordinary contact eligibility.
//! RUBBLE_LAB_LONG_PUNCH=1 on specimen_matrix records the original and
//! extended launches together, with unchanged location and work gates.
//! The longer arms change transverse stiffness and large-stroke response.
//! This isolates the tip from rear contact, not all other variables.
use super::*;

const SPEED: f32 = 15.;
const K: f32 = 10_000.;

pub(super) fn extended(x: f32, speed: f32) -> ExplicitBeams {
    let mut body = puncture::punch(x, 0.026, speed);
    assert_eq!(body.nodes[0].mass, 0.005, "standard 5 g tip required");
    // A 1 kg mass stopped by the linearised spring would need
    // sqrt(2 E/K) = 150 mm of travel. Use twice that for both loads.
    let depth = 2. * SPEED / K.sqrt();
    let z = body.nodes[0].pos.z + depth;
    for n in &mut body.nodes[1..] {
        n.pos.z = z;
    }
    for beam in &mut body.beams {
        let l = body.nodes[beam.a as usize]
            .pos
            .distance(body.nodes[beam.b as usize].pos);
        if beam.a == 0 || beam.b == 0 {
            // Each of four struts contributes k cos²(theta).
            beam.k = K / 4. * (l / depth).powi(2);
            beam.rest = l;
            beam.rest0 = l;
        }
    }
    body
}

// Compare each node's final velocity to its no-contact prediction from
// the same force state. Spring forces act in both. Absolute impulse sums
// prevent cancellation between different nodes or steps. This measures
// the net impulse per node per step, not individual contact pairs.
pub(super) fn free_motion(w: &ExplicitBeamsWorld) -> ExplicitBeams {
    let mut free = w.vehicles[1].clone();
    free.step_nodes();
    free
}
#[derive(Default)]
pub(super) struct Monitor {
    impulses: [f32; 5],
    behind_plane: usize,
}
impl Monitor {
    pub(super) fn observe(&mut self, w: &ExplicitBeamsWorld, free: &ExplicitBeams) {
        let tool = &w.vehicles[1];
        for (i, n) in tool.nodes.iter().enumerate() {
            self.impulses[i] += n.mass * n.vel.distance(free.nodes[i].vel);
            if i > 0 && (tool.origin + n.pos).z <= 0. {
                self.behind_plane += 1
            }
        }
    }
    pub(super) fn check(&self, r: &mut Run) {
        r.band(
            "Rear contact impulse",
            self.impulses[1..].iter().sum(),
            0.,
            0.,
            "N s",
        );
        r.count("Rear nodes through original plane", self.behind_plane, 0);
    }
}

#[test]
fn isolate_payload_from_sheet() {
    for speed in [0.6, SPEED] {
        for x in [-0.135, 0.135] {
            for long in [false, true] {
                let tool = if long {
                    extended(x, speed)
                } else {
                    puncture::punch(x, 0.026, speed)
                };
                let p = tool.nodes[0].pos;
                let k: f32 = tool
                    .beams
                    .iter()
                    .filter(|b| b.a == 0)
                    .map(|b| {
                        let r = tool.nodes[b.b as usize].pos - p;
                        assert!((r.length() - b.rest).abs() < 1e-7);
                        b.k * r.z * r.z / r.length_squared()
                    })
                    .sum();
                assert!((k - K).abs() < 0.01);
                assert!((tool.nodes.iter().map(|n| n.mass).sum::<f32>() - 1.).abs() < 1e-6);
                assert!(tool
                    .nodes
                    .iter()
                    .all(|n| n.has(NODE_CONTACTER) && n.vel == -Vec3::Z * speed));
                let s = sheet();
                let mut w = world(vec![s.clone(), tool], Quat::IDENTITY);
                // The contact that velocity contact replaced (`Dat::velocity_laws`).
                w.continuous.as_mut().unwrap().velocity_laws = false;
                let mut flight = engine_softbody::torn_patch::TornProbe::new(&w).unwrap();
                let mut monitor = Monitor::default();
                let mut first = None;
                let mut peak = (0, 0., 0., 0., 0., 0.);
                let mut audit = skin::Audit::with_area(&s, 360_000.);
                for tick in 1..=180 {
                    let v0 = w.vehicles[1].nodes[0].vel.as_dvec3();
                    let free = free_motion(&w);
                    let before = total_contact_work(&w);
                    assert!(flight.step_truss(&mut w).unwrap().is_none());
                    monitor.observe(&w, &free);
                    let delta = total_contact_work(&w) - before;
                    if delta < peak.1 {
                        let c = &w.continuous.as_ref().unwrap().last.ccd;
                        let n = &w.vehicles[1].nodes[0];
                        let v = n.vel.as_dvec3();
                        let tip_work = 0.5
                            * f64::from(n.mass)
                            * (v - free.nodes[0].vel.as_dvec3()).dot(v0 + v);
                        peak = (
                            tick,
                            delta,
                            c.work_rows,
                            c.work_zones,
                            tip_work,
                            v0.length(),
                        );
                    }
                    let surface = audit.with_patches(&w.vehicles[0], flight.patches());
                    assert_eq!(puncture::tool_crossings(&w, &surface), 0);
                    if w.vehicles[0].beams.iter().any(|b| b.broken) {
                        first.get_or_insert(tick);
                    }
                }
                assert_eq!(w.continuous.as_ref().unwrap().total.ccd.unresolved, 0);
                assert!(monitor.impulses[0] > 0.);
                assert_eq!(first.is_some(), speed == SPEED);
                if long || speed < SPEED {
                    assert_eq!(&monitor.impulses[1..], &[0.; 4]);
                    assert_eq!(monitor.behind_plane, 0);
                } else {
                    assert!(monitor.impulses[1..].iter().all(|&p| p > 0.));
                    assert!(monitor.behind_plane > 0);
                }
                eprintln!("long={long} speed={speed} x={x} impulses {:?} N s, first tear {first:?}, contact work {} J, peak (step, total J, rows J, zones J, tip J, pre-tip m/s) {peak:?}",monitor.impulses,total_contact_work(&w));
            }
        }
    }
}
