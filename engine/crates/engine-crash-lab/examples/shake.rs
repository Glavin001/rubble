//! Some sheets of a car alone, clamped where the rest of it holds them and slowed by a pulse:
//! `shake CAR.model.json PART[,PART] [g=40] [ms=60] [rate=16000] [split=N] [folds=0] [after=60]`.
//! `split` cuts each triangle into four, N times over: the same shape and clamps in a finer mesh.
use engine_crash::{Model, Sim};
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let find = |k: &str| {
        args.iter()
            .find_map(|a| a.strip_prefix(k)?.strip_prefix('='))
    };
    let num = |k: &str, d: f64| find(k).map_or(d, |v| v.parse().unwrap());
    let file = std::fs::File::open(&args[0]).unwrap();
    let car: Model = serde_json::from_reader(std::io::BufReader::new(file)).unwrap();
    let mut m = alone(&car, &args[1].split(',').collect::<Vec<_>>());
    for _ in 0..num("split", 0.0) as usize {
        m = split(&m);
    }
    m.resolved = num("folds", 1.0) == 0.0;
    let (g, long, rate) = (
        num("g", 40.0) * 9.81,
        num("ms", 60.0) * 1e-3,
        num("rate", 16e3),
    );
    let mut s = Sim::new(&m);
    let was = s.x.clone();
    let (mut most, mut far) = (0f64, 0f64);
    while s.time < long + num("after", 60.0) * 1e-3 {
        let way = (std::f64::consts::PI * s.time / long).sin();
        s.gravity = DVec3::Z * if s.time < long { g * way } else { 0.0 };
        s.step(1.0 / rate);
        if s.steps.is_multiple_of(16) {
            most = most.max(turned(&m, &was, &s.x));
            let moved = |(a, b): (&DVec3, &DVec3)| a.distance(*b);
            far = far.max(was.iter().zip(&s.x).map(moved).fold(0.0, f64::max));
        }
    }
    let l = s.ledger;
    println!(
        "{} triangles: turned {most:.1}° at most, {:.1}° in the end; moved {:.0} mm; bent {:.0} J, sprung {:.0}; gap {:.1} J",
        m.tris.len(), turned(&m, &was, &s.x), far * 1e3, l.plastic, l.elastic, l.gap()
    );
}

/// How far its faces have turned (root mean square by area, degrees). The clamps do not turn.
fn turned(m: &Model, was: &[DVec3], now: &[DVec3]) -> f64 {
    let normal = |x: &[DVec3], v: [u32; 3]| {
        let [a, b, c] = v.map(|i| x[i as usize]);
        (b - a).cross(c - a)
    };
    let (mut sum, mut all) = (0.0, 0.0);
    for t in &m.tris {
        let (a, b) = (normal(was, t.v), normal(now, t.v));
        sum += a.length() * a.angle_between(b).powi(2);
        all += a.length();
    }
    (sum / all).sqrt().to_degrees()
}

/// These parts, their points tied to anything rigid clamped.
fn alone(car: &Model, parts: &[&str]) -> Model {
    let mine = |p: u16| parts.contains(&car.parts[p as usize].as_str());
    let mut m = Model {
        materials: car.materials.clone(),
        parts: car.parts.clone(),
        ..Default::default()
    };
    let mut to = BTreeMap::new();
    for t in car.tris.iter().filter(|t| mine(t.part)) {
        let v = t.v.map(|i| {
            *to.entry(i).or_insert_with(|| {
                m.points.push(car.points[i as usize]);
                m.velocity.push([0.0; 3]);
                m.points.len() as u32 - 1
            })
        });
        m.tris.push(engine_crash::model::Tri { v, ..*t });
    }
    // What holds more than one point of it, not the scraps that only weigh on one.
    let mut held: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    for t in &car.ties {
        if let Some(&i) = to.get(&t.point) {
            held.entry(t.body).or_default().insert(i);
        }
    }
    let held: BTreeSet<u32> = held
        .into_values()
        .filter(|h| h.len() > 1)
        .flatten()
        .collect();
    m.fixed = held.into_iter().collect();
    m
}

fn split(m: &Model) -> Model {
    let mut n = m.clone();
    n.tris.clear();
    let fixed: BTreeSet<u32> = m.fixed.iter().copied().collect();
    let mut mid = BTreeMap::new();
    for t in &m.tris {
        let half: [u32; 3] = std::array::from_fn(|k| {
            let (a, b) = (t.v[k], t.v[(k + 1) % 3]);
            *mid.entry([a.min(b), a.max(b)]).or_insert_with(|| {
                let [p, q] = [a, b].map(|i| DVec3::from(m.points[i as usize]));
                n.points.push((0.5 * (p + q)).to_array());
                n.velocity.push([0.0; 3]);
                let new = n.points.len() as u32 - 1;
                if fixed.contains(&a) && fixed.contains(&b) {
                    n.fixed.push(new);
                }
                new
            })
        });
        for v in [
            [t.v[0], half[0], half[2]],
            [half[0], t.v[1], half[1]],
            [half[2], half[1], t.v[2]],
            half,
        ] {
            n.tris.push(engine_crash::model::Tri { v, ..*t });
        }
    }
    n
}
