//! Pushes a car's bonnet end-on by itself, to see how hard it is to shorten and whether it folds:
//! `bonnet CAR.model.json [split=0] [travel=0.4] [speed=4] [rate=32000] [out=FILE.json]`. Each `split`
//! makes four triangles of one, to see whether what it does hangs on the mesh; it needs four times the rate, and
//! means nothing after about 0.12 m: past that contact breaks down and it gains energy (why is not known).
//!
//! Its hinges stand still. A flat wall comes at its front edge and takes along the z of what it has
//! reached; the latch comes with it. Nothing else of the car is there. The same push on a car of
//! nodes and beams (`tools/vehicle-kit/bonnet_push.py`) says how its bonnet compares.
use engine_crash::{Model, Sim};
use engine_crash_lab::record::Recording;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

/// The bonnet with what it hangs from, all of that held; its points, and the latch's far end.
fn alone(mut m: Model) -> (Model, Vec<u32>, usize) {
    let mine = |p: u16| m.parts[p as usize].starts_with("hood_");
    let tris: Vec<_> = m.tris.iter().copied().filter(|t| mine(t.part)).collect();
    let points: BTreeSet<u32> = tris.iter().flat_map(|t| t.v).collect();
    m.tris = tris;
    m.ties.retain(|t| points.contains(&t.point));
    let bodies: BTreeSet<u32> = m.ties.iter().map(|t| t.body).collect();
    let own = |b: u32| bodies.contains(&b);
    // What is hung on the bonnet, and what of the car that hangs on.
    let ends = |x: &engine_crash::model::Mount| {
        x.ends.map(|e| match e {
            engine_crash::model::Anchor::Body(b) => Some(b),
            _ => None,
        })
    };
    m.mounts.retain(|x| ends(x).into_iter().flatten().any(own));
    m.webs.retain(|w| w.bodies.iter().all(|&b| own(b)));
    m.members.clear();
    m.welds.retain(|w| w.bodies.iter().any(|&b| own(b)));
    m.lumps.retain(|(p, _)| points.contains(p));
    let hung: BTreeSet<u32> = m.mounts.iter().flat_map(|x| ends(x)).flatten().collect();
    for (b, body) in m.bodies.iter_mut().enumerate() {
        body.fixed |= !own(b as u32);
    }
    // The latch is the mount farthest forward.
    let front = m.mounts.iter().max_by(|a, b| a.at[2].total_cmp(&b.at[2]));
    let front = front.expect("the bonnet is not mounted");
    let latch = ends(front).into_iter().flatten().find(|&b| !own(b));
    println!(
        "{} triangles, {} mounts on {} bodies",
        m.tris.len(),
        m.mounts.len(),
        hung.len()
    );
    let latch = latch.expect("the latch holds nothing of the car") as usize;
    (m, points.into_iter().collect(), latch)
}

/// Four triangles for each.
fn split(m: &mut Model, points: &mut Vec<u32>) {
    let mut half = BTreeMap::new();
    for t in std::mem::take(&mut m.tris) {
        let mid = [0, 1, 2].map(|k| {
            let (a, b) = (t.v[k], t.v[(k + 1) % 3]);
            *half.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let [p, q] = [a, b].map(|i| DVec3::from(m.points[i as usize]));
                m.point((0.5 * (p + q)).into())
            })
        });
        let [a, b, c] = t.v;
        let four = [
            [a, mid[0], mid[2]],
            [mid[0], b, mid[1]],
            [mid[2], mid[1], c],
            mid,
        ];
        m.tris
            .extend(four.map(|v| engine_crash::model::Tri { v, ..t }));
    }
    points.extend(half.into_values());
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let find = |k: &str| {
        args.iter()
            .find_map(|a| a.strip_prefix(k)?.strip_prefix('='))
    };
    let num = |k: &str, d: f64| find(k).map_or(d, |v| v.parse().unwrap());
    let file = std::fs::File::open(&args[0]).unwrap();
    let car = serde_json::from_reader(std::io::BufReader::new(file)).unwrap();
    let (mut m, mut points, latch) = alone(car);
    for _ in 0..num("split", 0.0) as usize {
        split(&mut m, &mut points);
    }
    let (travel, speed, dt) = (
        num("travel", 0.4),
        num("speed", 4.0),
        1.0 / num("rate", 32e3),
    );
    m.bodies[latch].velocity = [0.0, 0.0, -speed];
    m.materials.iter_mut().for_each(|s| s.flow.rate = 0.0);
    let tip = points
        .iter()
        .map(|&i| m.points[i as usize][2])
        .fold(f64::MIN, f64::max);
    let mut s = Sim::new(&m);
    let mut film = Recording::new("A bonnet pushed end-on", "", &m);
    let steps = (travel / speed / dt).round() as usize;
    let (mut curve, mut was) = (Vec::new(), 0.0);
    for k in 0..steps {
        if k % (steps / 40) == 0 {
            film.frame(&s);
        }
        let wall = tip - speed * dt * k as f64;
        s.step_with(dt, |x: &[DVec3], v| {
            for &i in &points {
                if x[i as usize].z >= wall {
                    v[i as usize].z = v[i as usize].z.min(-speed);
                }
            }
        });
        let every = (0.02 / speed / dt).round() as usize;
        if (k + 1) % every == 0 {
            curve.push((s.ledger.outside - was) / 0.02);
            was = s.ledger.outside;
        }
    }
    film.frame(&s);
    println!(
        "work {:.0} J, energy off by {:.2} %",
        was,
        1e2 * s.ledger.gap() / was
    );
    let curve: Vec<String> = curve.iter().map(|f| format!("{:.1}", f / 1e3)).collect();
    println!("every 2 cm (kN): {}", curve.join(" "));
    if let Some(out) = find("out") {
        film.save(std::path::Path::new(out)).unwrap();
    }
}
