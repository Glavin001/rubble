//! V2 · two parallel crush pads, free impact against an immovable face or an
//! identical reflected assembly. Synthetic mechanism, not a calibrated car.
//! Each 1 m rail has a 10 kg payload and .125 kg nose.
//! Perfect plastic yield at 500 N (50 mm). From energy, v_y = sqrt(2.5).
//! A contact stop of the nose alone costs 1/81 of launch energy. With this
//! loss the payload's kinetic energy goes into the rail, with elastic work
//! F_y²/(2k) recoverable on unloading. Test 1 and 3 m/s around v_y, then
//! repeat at 1.5 and 2.5 m/s with sub-step arrival. Keep the 5% wall,
//! rebound and work gates. The 1 m span limits axial compression to
//! under 12%. Check for lateral buckling, which would invalidate this
//! 1D reference. Reflect the stepped barrier to swap first load.
mod invariants_common;
use engine_softbody::explicit_beams::{
    ExplicitBeams, Triangle, NODE_CONTACTER, NODE_IMMOVABLE, STEP,
};
use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};
use glam::Vec3;
use invariants_common::{exact, jplain, node};
use serde_json::{json, Value};

const K: f32 = 10000.;
const PROOF: f32 = 500.;
const LENGTH: f32 = 1.;
const MASS: f32 = 10.;
const TIP: f32 = 0.125;
const INF: f32 = f32::INFINITY;
const GAP: f32 = 0.0005;
const END: usize = 400;

fn rail_body(sign: f32, speed: f32, distance: f32) -> ExplicitBeams {
    let mut b = ExplicitBeams::empty(exact());
    for x in [-0.25, 0.25] {
        let j = b.nodes.len() as u32;
        for (z, m) in [(distance, TIP), (distance + LENGTH, MASS)] {
            let mut n = node(Vec3::new(x, 0., z * sign), m, NODE_CONTACTER);
            n.vel.z = -speed * sign;
            b.nodes.push(n);
        }
        let mut link = jplain(j, j + 1, K, 0., LENGTH, PROOF, INF);
        link.limit_k = PROOF;
        b.beams.push(link);
    }
    b.beams.push(jplain(1, 3, K, 0., 0.5, INF, INF));
    b
}
fn wall(near: i32) -> ExplicitBeams {
    let mut b = ExplicitBeams::empty(exact());
    for side in [-1, 1] {
        let z = if near == 0 || near == side { 0. } else { -0.03 };
        let i = b.nodes.len() as u32;
        for (dx, y) in [(-0.125, -0.5), (0.125, -0.5), (0., 0.5)] {
            b.nodes.push(node(
                Vec3::new(0.25 * side as f32 + dx, y, z),
                1.,
                NODE_IMMOVABLE,
            ));
        }
        b.triangles.push(Triangle {
            nodes: [i, i + 1, i + 2],
            wait: 0,
            idle: 0,
        });
    }
    b
}
fn run(speed: f32, pair: bool, near: i32, phase: f32) -> Value {
    let start = (20. + phase) * speed * STEP + if pair { GAP / 2. } else { GAP };
    let mut bodies = vec![
        rail_body(1., speed, start),
        if pair {
            rail_body(-1., speed, start)
        } else {
            wall(near)
        },
    ];
    for b in &mut bodies {
        b.ground = -1000.;
        b.surface_contact = true;
        b.edge_contact = true;
        b.dissipative_contact = true;
        b.two_body_contact = true;
        b.vehicle_contact_range = Some(GAP);
        b.finish();
    }
    let mut w = ExplicitBeamsWorld::new(bodies);
    let mut dat = Dat::new(0.08, 0.85);
    dat.velocity = true;
    dat.pressure = true;
    dat.measure_energy = true;
    w.continuous = Some(dat);
    w.enable_ledger();
    let count = if pair { 2 } else { 1 };
    let initial = (MASS + TIP) * speed * speed * count as f32;
    // Only the two tips per sled stop at the symmetry plane. Apply the
    // existing end-point tolerance to that energy throughout the run.
    let nose_loss = initial * TIP / (MASS + TIP);
    let mut frames = Vec::new();
    let mut peaks = [[0_f32; 2]; 2];
    let mut first = [usize::MAX; 2];
    for step in 0..=END {
        if step != 0 {
            w.step();
        }
        let mut cars = Vec::new();
        for (i, b) in w.vehicles[..count].iter().enumerate() {
            let p: Vec<_> = b.nodes.iter().map(|n| n.pos.to_array()).collect();
            let v: Vec<_> = b.nodes.iter().map(|n| n.vel.z).collect();
            let rest: Vec<_> = b.beams[..2].iter().map(|r| r.rest).collect();
            let load: Vec<_> = b.beams[..2].iter().map(|r| r.force).collect();
            for (r, l) in b.beams[..2].iter().enumerate() {
                let d = b.nodes[2 * r].pos.distance(b.nodes[2 * r + 1].pos);
                if l.force > 1. {
                    first[r] = first[r].min(step);
                }
                peaks[i][r] = peaks[i][r].max(LENGTH - d);
                let sign = if i == 0 { 1. } else { -1. };
                let stop = if near == 0 || (near < 0) == (r == 0) {
                    0.
                } else {
                    -0.03
                };
                let tip = b.nodes[2 * r].pos;
                assert!(sign * tip.z >= stop);
                let lateral = (tip - b.nodes[2 * r + 1].pos).truncate().length();
                // Keep the axial force projection within 0.2%.
                assert!(lateral < 0.06 * d);
            }
            assert!(b.beams.iter().all(|l| !l.broken));
            cars.push(json!({"p":p,"v":v,"rest":rest,"load":load}));
        }
        let ledger = w.ledger.as_ref().unwrap();
        assert!(ledger.w_continuous <= 1e-5 && ledger.w_continuous >= -1.05 * nose_loss as f64);
        assert!(ledger.mechanical() - ledger.start < 1e-4 * initial as f64);
        frames.push(json!({"step":step,"cars":cars,"work":ledger.w_continuous,"total":ledger.mechanical()-ledger.start}));
    }
    let stats = &w.continuous.as_ref().unwrap().total;
    let work = w.ledger.as_ref().unwrap().w_continuous;
    assert_eq!(stats.ccd.unresolved, 0);
    let elastic_speed = speed.min(PROOF / (MASS * K).sqrt());
    let elastic = elastic_speed * (MASS / K).sqrt();
    let plastic = MASS * (speed * speed - elastic_speed * elastic_speed) / (2. * PROOF);
    let outgoing = elastic_speed * MASS / (MASS + TIP);
    assert!((work + nose_loss as f64).abs() < 0.05 * nose_loss as f64);
    for (i, b) in w.vehicles[..count].iter().enumerate() {
        let sign = if i == 0 { 1. } else { -1. };
        let rebound =
            sign * b.nodes.iter().map(|n| n.mass * n.vel.z).sum::<f32>() / (2. * (MASS + TIP));
        assert!((rebound - outgoing).abs() < 0.05 * outgoing);
        for (r, beam) in b.beams[..2].iter().enumerate() {
            assert!((LENGTH - beam.rest - plastic).abs() < 1e-5_f32.max(plastic * 0.05));
            assert!((peaks[i][r] - elastic - plastic).abs() < 0.05 * (elastic + plastic));
            assert!(sign * b.nodes[2 * r].pos.z > 0.);
        }
    }
    assert!(first.iter().all(|f| *f < END));
    assert_eq!(first[0].cmp(&first[1]), near.cmp(&0));
    let b = &w.vehicles[0];
    let rebound = b.nodes.iter().map(|n| n.mass * n.vel.z).sum::<f32>() / (2. * (MASS + TIP));
    println!("{speed} pair {pair} near {near} first {first:?} peak {peaks:?} set {} rebound {rebound} work {work}/{initial} zones {} unresolved {} total {}",LENGTH-b.beams[0].rest,stats.ccd.zones,stats.ccd.unresolved,w.ledger.as_ref().unwrap().mechanical()-w.ledger.as_ref().unwrap().start);
    json!({"speed":speed,"phase":phase,"pair":pair,"near":near,"frames":frames})
}
#[test]
fn crush_rails() {
    let mut tests = vec![];
    for (lo, hi, phase) in [(1., 3., 0.), (1.5, 2.5, 0.375)] {
        for speed in [lo, hi] {
            tests.push(run(speed, false, 0, phase));
            tests.push(run(speed, true, 0, phase));
        }
        for near in [-1, 1] {
            tests.push(run(hi, false, near, phase));
        }
    }
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            std::path::Path::new(&dir).join("crush.json"),
            serde_json::to_vec(&tests).unwrap(),
        )
        .unwrap();
    }
}
