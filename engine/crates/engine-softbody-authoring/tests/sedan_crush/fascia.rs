//! A real node must transfer a load to both halves of the exported lower
//! fascia. Counted faces alone cannot establish this.
use super::*;
use engine_softbody::explicit_beams::NODE_CONTACTER;

const MIN_GAP: f32 = 0.0005;

pub(super) fn lower_lip(t: &Template, car: &ExplicitBeams) {
    let id = |name: &str| t.desc.nodes.iter().position(|p| p.name == name).unwrap() as u32;
    let middle = id("bf_o03");
    let skin = contact_surface_positions(car);
    for neighbor in [id("bf_o02"), id("bf_o04")] {
        let mut front = vec![];
        let mut sides = [0, 0];
        for (k, tri) in car.triangles.iter().enumerate() {
            let n = tri.nodes;
            if car.tri_torn(k)
                || car.tri_anti_only(k)
                || !n.contains(&middle)
                || !n.contains(&neighbor)
            {
                continue;
            }
            let j = n.iter().position(|&i| i == middle).unwrap();
            sides[usize::from(n[(j + 1) % 3] == neighbor)] += 1;
            let [a, b, c] = n.map(|i| car.nodes[i as usize].pos);
            let normal = (b - a).cross(c - a).normalize();
            if normal.z > 0.5 {
                front.push((n, normal));
            }
        }
        assert_eq!(
            sides,
            [1, 1],
            "lip must share a consistently wound edge with its underside"
        );
        assert_eq!(front.len(), 1, "missing or doubled front");
        let (n, normal) = front[0];
        let weights = n.map(|i| if i == middle { 0.5 } else { 0.25 });
        // Ordinary contact uses the projection of the paint offset on
        // the bare face normal. Hold the same material position in both
        // shots. The two free paths are 2 mm and 8 mm across a 4 mm clearance.
        let mut at = car.origin;
        let mut offset = 0.;
        for (&id, weight) in n.iter().zip(weights) {
            let p = car.nodes[id as usize].pos;
            at += weight * p;
            offset += weight * (skin[id as usize] - p).dot(normal).max(0.);
        }
        // The test launch distance starts outside the numerical gap if
        // the physical skin is thinner than the solver's minimum clearance.
        at += offset.max(MIN_GAP) * normal;
        for speed in [4., 16.] {
            fire(car, n, weights, at, normal, speed);
        }
    }
}

pub(super) fn fire(
    car: &ExplicitBeams,
    n: [u32; 3],
    weights: [f32; 3],
    at: Vec3,
    normal: Vec3,
    speed: f32,
) {
    let mass = 0.1;
    let gap = 0.004;
    let mut probe = ExplicitBeams::empty(exact());
    let mut p = node(at + normal * gap, mass, NODE_CONTACTER);
    p.vel = -normal * speed;
    probe.nodes.push(p);
    probe.surface_contact = true;
    probe.edge_contact = true;
    probe.finish();
    let mut w = ExplicitBeamsWorld::new(vec![car.clone(), probe]);
    let mut d = Dat::new(0.08, 0.85);
    d.velocity = true;
    d.measure_energy = true;
    assert!(d.self_contact && !d.paint && d.min_gap == MIN_GAP && d.velocity_restitution == 0.);
    w.continuous = Some(d);
    w.enable_ledger();
    let free = unopposed(&w);
    for j in n {
        assert_eq!(free.vehicles[0].nodes[j as usize].vel, Vec3::ZERO);
    }
    assert_eq!(free.vehicles[1].nodes[0].vel, -normal * speed);
    w.step();
    let d = w.continuous.as_ref().unwrap();
    let mut inv = 1. / mass;
    for (&i, weight) in n.iter().zip(weights) {
        inv += weight * weight / car.nodes[i as usize].mass;
    }
    let impulse = (speed - gap / STEP).max(0.) / inv;
    // The first step has no other load on these points. Contact
    // limits relative closing to gap/h. Its effective inverse mass
    // is 1/m_tip + Σ w²/m. Integrate force against mean velocity.
    let loss = impulse * (speed - 0.5 * impulse * inv);
    let tip = w.vehicles[1].nodes[0].vel;
    let observed = mass * normal.dot(tip + normal * speed);
    println!(
        "FASCIA {n:?} at {speed} m/s expected {impulse} N·s, got {observed} N·s, work {} J",
        d.total.contact_work
    );
    assert_eq!(d.last.ccd.zone_nodes, 0);
    assert_eq!(d.last.ccd.unresolved, 0);
    assert_eq!(w.mesh_crossings(), 0);
    if impulse == 0. {
        assert_eq!(d.total.contact_work, 0.);
        assert!(d.last.ccd.largest_loss.is_none());
        assert_eq!(tip, -normal * speed);
    } else {
        let row = d.last.ccd.largest_loss.expect("no face received the hit");
        assert_eq!(row.split, 3);
        for i in n {
            assert!(row.nodes.contains(&(0, i)));
        }
        assert!(row.nodes.contains(&(1, 0)));
        assert!((observed - impulse).abs() <= mass * DV);
        assert!(tip.distance(normal * (impulse / mass - speed)) <= DV);
        let tol = f64::from(mass * speed * DV);
        assert!((d.total.contact_work + f64::from(loss)).abs() <= tol);
        assert!((w.ledger.as_ref().unwrap().w_continuous + f64::from(loss)).abs() <= tol);
    }
    for (j, p) in w.vehicles[0].nodes.iter().enumerate() {
        let mut expected = free.vehicles[0].nodes[j].vel;
        if let Some(k) = n.iter().position(|&id| id as usize == j) {
            expected -= normal * (weights[k] * impulse / p.mass);
        }
        assert!(
            p.vel.distance(expected) <= DV,
            "node {j}: {:?} vs {expected:?}",
            p.vel
        );
    }
}
