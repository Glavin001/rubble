//! Two independent point masses strike an exported pane. The first yields
//! its actual beams. The second tests retained coverage after the kit crack signal.
//! The beam strain threshold is a kit authoring decision, not a measured
//! glass fracture strength. This is an elastic point impact experiment.
use super::*;

struct Fixture<'a> {
    car: &'a ExplicitBeams,
    vis: &'a ShowcaseVisual,
    unit: usize,
    faces: Vec<[usize; 3]>,
    rest: Vec<Vec3>,
    centre: Vec3,
}

#[test]
#[ignore = "builds kit midsize"]
fn cracked_laminate() {
    let (car, vis) = load();
    let unit = vis
        .units
        .iter()
        .position(|u| u.name == "glass_windshield_c")
        .unwrap();
    let faces = vis
        .indices
        .chunks_exact(3)
        .filter(|f| f.iter().all(|&i| vis.unit[i as usize] == unit as u32))
        .map(|f| [0, 1, 2].map(|k| f[k] as usize))
        .collect::<Vec<_>>();
    let rest = vis
        .positions
        .iter()
        .copied()
        .map(Vec3::from)
        .collect::<Vec<_>>();
    let cloud = rest
        .iter()
        .zip(&vis.unit)
        .filter(|(_, u)| **u == unit as u32)
        .map(|(p, _)| *p)
        .collect::<Vec<_>>();
    let centre = cloud.iter().copied().sum::<Vec3>() / cloud.len() as f32;
    let fixture = Fixture {
        car: &car,
        vis: &vis,
        unit,
        faces,
        rest,
        centre,
    };
    let mut records = vec![];
    let mut faults = vec![];
    for sign in [-1., 1.] {
        for mass in [5., 20.] {
            records.push(fixture.measure(sign, mass, &mut faults));
        }
    }
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from) {
        std::fs::create_dir_all(&dir).unwrap();
        let raw = serde_json::to_string_pretty(&records).unwrap();
        std::fs::write(dir.join("damaged.json"), &raw).unwrap();
        std::fs::write(
            dir.join("index.html"),
            include_str!("damaged_laminate.html").replace("__DATA__", &raw),
        )
        .unwrap();
    }
    for s in &faults {
        println!("FAIL {s}")
    }
    assert!(faults.is_empty(), "{faults:?}");
}

impl Fixture<'_> {
    fn shot(&self, sign: f32, mass: f32, attack: f32) -> ExplicitBeamsWorld {
        let point = |lane: f32, offset: f32, mass: f32, speed: f32| {
            let p = self.centre + lane * sign * Vec3::X;
            let r = intersections(p, &self.faces, &self.rest)[1].0;
            let mut a = node(p + Vec3::Z * r.t + offset * r.n, mass, NODE_CONTACTER);
            a.vel = speed * r.n;
            system(vec![a], vec![])
        };
        let mut w = world(
            vec![
                self.car.clone(),
                point(0.240, 0.005, mass, -25.),
                point(-0.075, 0.2, 0.005, attack),
            ],
            Quat::IDENTITY,
        );
        let d = w.continuous.as_mut().unwrap();
        d.paint = true;
        d.surface_impacts = true;
        d.velocity_restitution = 1.;
        w
    }
    fn measure(&self, sign: f32, mass: f32, faults: &mut Vec<String>) -> serde_json::Value {
        let mut w = self.shot(sign, mass, -25.);
        let mut control = self.shot(sign, mass, 25.);
        let axis = control.vehicles[2].nodes[0].vel.normalize();
        let mut crack = None;
        let mut impact = None;
        let mut path = vec![];
        let mut peak = 0f32;
        let mut previous = 0.;
        let mut work = 0.;
        let mut delta = 0.;
        let mut centred = 0.;
        let mut primary = 0.;
        let mut residual = 0.;
        let mut hit_gap = 0.;
        for tick in 1..=36 {
            let previous_tip = w.vehicles[2].nodes[0];
            let start = previous_tip.pos + w.vehicles[2].origin;
            let prev = w.vehicles[0]
                .nodes
                .iter()
                .map(|n| n.vel)
                .collect::<Vec<_>>();
            let mut incoming = previous_tip.vel;
            incoming.y += GRAVITY * STEP;
            w.step();
            control.step();
            let c = &w.vehicles[0];
            let free = &control.vehicles[0];
            let damage = skin::unit_states(
                self.vis,
                &c.beams
                    .iter()
                    .map(|b| skin::BeamState {
                        broken: b.broken,
                        rest: b.rest,
                    })
                    .collect::<Vec<_>>(),
            )[self.unit];
            let hits = &w.continuous.as_ref().unwrap().laminate_hits;
            let first = &control.continuous.as_ref().unwrap().laminate_hits;
            let probe = &w.vehicles[2];
            let tip = probe.nodes[0];
            let p = tip.pos + probe.origin;
            let nodes = c.nodes.iter().map(|n| n.pos + c.origin).collect::<Vec<_>>();
            let (pose, _) = skin::deform(self.vis, &nodes);
            let outer = self
                .faces
                .iter()
                .filter_map(|f| ray(p, axis, f.map(|j| pose[j])))
                .max_by(|a, b| a.t.total_cmp(&b.t))
                .unwrap();
            let gap = -outer.t * outer.n.dot(axis);
            if tick == 1 {
                assert!(matches!(hits.as_slice(),[(1,h)] if (h.time-0.0002).abs()<1e-6));
                assert_eq!(first.len(), 1);
                primary = total_contact_work(&w);
                assert_eq!(primary, total_contact_work(&control));
            } else {
                assert!(first.is_empty());
                if let [(2, h)] = hits.as_slice() {
                    assert!(impact.is_none());
                    impact = Some((tick - 1) as f64 * 0.5 + h.time * 1000.);
                    work = total_contact_work(&w) - total_contact_work(&control);
                    // On the hit step both cars receive identical material kicks.
                    // The control's probe travels outwards. Equal launch speeds alone
                    // do not cancel gravity, so recover the incoming velocity.
                    let vout = tip.vel.as_dvec3();
                    let v0 = incoming.as_dvec3();
                    assert!(((vout - v0) * (tip.mass as f64)).distance(h.impulse) < 1e-6);
                    delta = 0.5 * tip.mass as f64 * (vout.length_squared() - v0.length_squared());
                    // Reconstruct impact from probe drift, without the solver's
                    // contact time. Redraw the car at the same instant from the
                    // freely drifting control's end position and velocity.
                    let dv = tip.vel - incoming;
                    let remaining = (p - start - incoming * STEP).dot(dv) / dv.length_squared();
                    let time = STEP - remaining;
                    assert!(time > 0. && time < STEP && (time as f64 - h.time).abs() < 1e-6);
                    let witness = start + incoming * time;
                    let x = free
                        .nodes
                        .iter()
                        .map(|n| n.pos + free.origin - remaining * n.vel)
                        .collect::<Vec<_>>();
                    let (touch, _) = skin::deform(self.vis, &x);
                    let contact = self
                        .faces
                        .iter()
                        .filter_map(|f| ray(witness, axis, f.map(|j| touch[j])))
                        .max_by(|a, b| a.t.total_cmp(&b.t))
                        .unwrap();
                    hit_gap = contact.t * contact.n.dot(axis);
                    assert!(hit_gap.abs() < 1e-5 && h.impulse.dot(contact.n.as_dvec3()) > 0.);
                    centred =
                        0.5 * tip.mass as f64 * (vout - v0).dot(vout + previous_tip.vel.as_dvec3());
                    let mut dp = h.impulse;
                    for ((n, f), u) in c.nodes.iter().zip(&free.nodes).zip(prev) {
                        centred += 0.5
                            * n.mass as f64
                            * (n.vel - f.vel).as_dvec3().dot((n.vel + u).as_dvec3());
                        delta += 0.5
                            * n.mass as f64
                            * (n.vel.as_dvec3().length_squared()
                                - f.vel.as_dvec3().length_squared());
                        dp += n.mass as f64 * (n.vel - f.vel).as_dvec3();
                    }
                    residual = dp.length();
                    println!("centred {centred} hit gap {hit_gap}");
                    println!("mass {mass} sign {sign} hit {impact:?} crack {crack:?} work {work} dK {delta} dp {dp} gap {gap}");
                } else {
                    assert!(hits.is_empty());
                }
            }
            if impact.is_none() {
                assert!(c
                    .nodes
                    .iter()
                    .zip(&free.nodes)
                    .all(|(a, b)| a.vel == b.vel && a.pos == b.pos));
                peak = peak.max(damage.strain);
                if damage.broken && crack.is_none() {
                    crack = Some(tick as f32 * 0.5);
                }
            }
            assert!(self.vis.units[self.unit]
                .beams
                .iter()
                .all(|&i| !c.beams[i as usize].broken));
            assert!(gap > 0., "step {tick} gap {gap}");
            previous = gap;
            path.push(
                json!({"ms":tick as f32*0.5,"strain":damage.strain,"gap":gap,"tip":p.to_array()}),
            );
        }
        println!("mass {mass} sign {sign} crack {crack:?} peak {peak} impact {impact:?} end gap {previous}");
        // Distinguish an elastic instantaneous kick from passivity of its
        // contribution to the centred step. Both budgets matter. Keep the
        // absolute 0.1 mJ ledger bar and 1 µN s, 1 µJ transfer checks.
        assert_eq!(w.continuous.as_ref().unwrap().total.ccd.unresolved, 0);
        assert_eq!(control.continuous.as_ref().unwrap().total.ccd.unresolved, 0);
        if primary.abs() > 1e-4
            || work.abs() > 1e-4
            || centred.abs() > 1e-4
            || delta.abs() > 1e-6
            || residual > 1e-6
            || impact.is_none()
            || crack.is_some() != (mass == 20.)
            || previous < 0.01
        {
            faults.push(format!("mass {mass} lane {sign}, crack {crack:?} hit {impact:?} primary {primary} J, second ledger {work} J, centred {centred} J, dK {delta} J, dp {residual} N s"));
        }
        json!({"sign":sign,"mass":mass,"crack":crack,"impact":impact,"work":work,"kinetic":delta,"centred":centred,"residual":residual,"primary":primary,"hitGap":hit_gap,"threshold":self.vis.units[self.unit].strain,"path":path})
    }
}
