//! A stationary tray and a stationary point have zero reach initially.
//! A striker drives the tray into the point in the same step. A
//! fresh point–tray contact cannot replace the original striker–tray pair.
use engine_softbody::explicit_beams::{
    ExplicitBeams, ExplicitBeamsSettings, Node, Triangle, NODE_CONTACTER, NODE_NO_GROUND, STEP,
};
use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};
use glam::Vec3;
use serde_json::{json, Value};

fn body(points: &[Vec3], speed: f32) -> ExplicitBeams {
    let mut b = ExplicitBeams::empty(ExplicitBeamsSettings {
        fast_inv_sqrt: false,
        drag: false,
        turbulence: false,
        ..Default::default()
    });
    for &pos in points {
        b.nodes.push(Node {
            pos,
            vel: Vec3::Z * speed,
            force: Vec3::ZERO,
            mass: 3. / points.len() as f32,
            friction: 1.,
            flags: NODE_CONTACTER | NODE_NO_GROUND,
        });
    }
    if points.len() == 3 {
        // Choose mass shares equal to the origin's barycentric weights.
        // With dyadic weights the tray translates exactly, even in f32.
        if points[2].y == 1. {
            for (node, fraction) in b.nodes.iter_mut().zip([0.25, 0.25, 0.5]) {
                node.mass = 3. * fraction;
            }
        }
        b.triangles.push(Triangle {
            nodes: [0, 1, 2],
            wait: 0,
            idle: 0,
        });
    }
    b.surface_contact = true;
    b.edge_contact = true;
    b.finish();
    b
}

fn strike(clearance: f32) -> Vec<Value> {
    let mut records = Vec::new();
    for rounds in [8, 1] {
        for top in [2., 1.] {
            // A common boost stops the first pair at +6 m/s or the
            // final three-body system at +4 m/s. Work is invariant.
            for boost in [0., 6., 4., -2.] {
                for order in [
                    [0, 1, 2],
                    [0, 2, 1],
                    [1, 0, 2],
                    [1, 2, 0],
                    [2, 0, 1],
                    [2, 1, 0],
                ] {
                    let row = translated(rounds, clearance, top, boost, order);
                    if order == [0, 1, 2] {
                        records.push(row);
                    }
                }
            }
        }
    }
    records
}

fn translated(rounds: u32, clearance: f32, top: f32, boost: f32, order: [usize; 3]) -> Value {
    let mut dat = Dat::new(0.08, 0.85);
    dat.velocity = true;
    dat.measure_energy = true;
    dat.ccd_rounds = rounds;
    assert!(dat.relist && dat.velocity_restitution == 0.);
    let gap = dat.min_gap;
    let tray = body(
        &[
            Vec3::new(-1., -1., 0.),
            Vec3::new(1., -1., 0.),
            Vec3::new(0., top, 0.),
        ],
        boost,
    );
    let striker = body(&[Vec3::Z * gap], boost - 12.);
    let catcher = body(&[-Vec3::Z * (gap + clearance)], boost);
    let mut bodies = [Some(tray), Some(striker), Some(catcher)];
    let mut w = ExplicitBeamsWorld::new(order.map(|i| bodies[i].take().unwrap()).into());
    let [t, s, c] = [0, 1, 2].map(|i| order.iter().position(|&v| v == i).unwrap());
    w.continuous = Some(dat);
    w.enable_ledger();
    w.step();

    // Three equal effective masses: a central impulse is shared in
    // proportion to the masses. The plastic projection onto the two
    // non-closing constraints has common v = -36/9 = -4 m/s. With 4 mm
    // of extra room the tray moves just 3 mm and only two masses share
    // the initial momentum. No external work. K0 = 216 J.
    let (common, target, loss) = if clearance == 0. {
        (-4., -4., 144.)
    } else {
        (-6., 0., 108.)
    };
    let (common, target) = (common + boost, target + boost);
    let incident = 216. - 36. * f64::from(boost) + 4.5 * f64::from(boost).powi(2);
    let d = w.continuous.as_ref().unwrap();
    let work = d.total.contact_work;
    let a = &w.vehicles[s].nodes[0];
    let b = &w.vehicles[c].nodes[0];
    let p = &w.vehicles[t].nodes;
    let minimum = |f: fn(&Node) -> f32| p.iter().map(f).fold(f32::INFINITY, f32::min);
    let front = a.pos.z + minimum(|x| -x.pos.z);
    let back = minimum(|x| x.pos.z) - b.pos.z;
    if order == [0, 1, 2] {
        println!(
            "{rounds} rounds, boost {boost} m/s, top {top} m, clearance {clearance} m, signed gaps {front} and {back} m, speeds {} {} {} m/s, contact work {work} J",
            a.vel.z, p[0].vel.z, b.vel.z
        );
    }
    assert_eq!(d.last.ccd.unresolved, 0);
    // Parallel supporting planes at each endpoint certify the whole drift.
    let clear = front >= 0.99 * gap && back >= 0.99 * gap;
    if !clear {
        println!(
            "FAIL {rounds} rounds, signed gaps {:.4} and {:.4} mm, minimum {:.4} mm. Contact work {work:.6} J, expected {:.6} J.",
            1000. * front, 1000. * back, 990. * gap, -loss
        );
    }
    assert!(clear, "striker gap {front}, catcher gap {back}");
    let dv = 0.01 * gap / STEP;
    for n in p.iter().chain([a]) {
        assert!(n.vel.distance(common * Vec3::Z) <= dv);
    }
    assert!(b.vel.distance(target * Vec3::Z) <= dv);
    let momentum: Vec3 = p.iter().chain([a, b]).map(|n| n.mass * n.vel).sum();
    assert!(momentum.distance((9. * boost - 36.) * Vec3::Z) <= 8. * f32::EPSILON * 36.);
    // At fixed total momentum, velocity scatter adds at most M dv²/2.
    let tol = 4.5 * f64::from(dv).powi(2) + 8. * f64::from(f32::EPSILON) * 216.;
    let ledger = w.ledger.as_ref().unwrap();
    assert!((work + loss).abs() <= tol);
    assert!((ledger.kinetic + loss - incident).abs() <= tol);
    assert!((ledger.w_continuous - work).abs() <= tol);
    json!({
        "rounds": rounds, "top": top, "boost": boost,
        "start": [gap, 0., -gap - clearance],
        "end": [a.pos.z, p[0].pos.z, b.pos.z],
        "before": [boost - 12., boost, boost],
        "after": [a.vel.z, p[0].vel.z, b.vel.z],
        "gaps": [front, back], "work": work, "loss": loss,
        "prediction": [common, common, target],
    })
}

#[test]
fn stationary_pair_joins_striker_without_losing_first_contact() {
    let hit = strike(0.);
    if let Some(path) = std::env::var_os("RUBBLE_LAB_OUT") {
        let dir = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&dir).unwrap();
        let data = json!({
            "hit": hit, "miss": strike(0.004), "step": STEP,
            "envelope": std::env::var("DAT_RELIST_ENVELOPE").as_deref() == Ok("1")
        })
        .to_string();
        std::fs::write(dir.join("contacts.json"), &data).unwrap();
        std::fs::write(
            dir.join("index.html"),
            include_str!("tray_relist.html").replace("__RECORD__", &data),
        )
        .unwrap();
    }
}

#[test]
fn unreachable_catcher_stays_at_rest() {
    strike(0.004);
}
