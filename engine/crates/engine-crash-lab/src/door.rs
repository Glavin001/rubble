//! A steel cylinder pushed slowly into a door, as the law asks: 49 CFR 571.214, S6.
//!
//! Every car sold in the United States has to resist it with a force that the rule names, so a
//! car that does not is too weak, whatever a crash makes of it.

use crate::record::Recording;
use crate::shapes::post;
use engine_crash::{Model, Sim};
use glam::DVec3;

/// How thick the cylinder is, and how far it goes (m).
const ROUND: f64 = 0.305;
pub const TRAVEL: f64 = 0.457;
/// Its foot is so far above the door's lowest point, and its top so far above the window's lower
/// edge (m).
const FOOT: f64 = 0.127;
const TOP: f64 = 0.013;
/// How fast it goes here (m/s): the rule's 12.7 mm/s would take 36 seconds. Steel is given no
/// gain by speed instead, and at this speed a door's own 30 kg push back 1 kN for 0.1 m.
const SPEED: f64 = 2.0;
/// Where the car is tied down: from the wheels' middles outwards (m behind the front one's).
const AXLES: [f64; 2] = [0.0, -2.79];

/// What the rule asks for without seats (N): on average over the first 152 and 305 mm, and at
/// most within 457 mm unless twice the car's own weight is less.
pub const LEAST: [f64; 3] = [10_000.0, 15_569.0, 31_138.0];
const OVER: [f64; 2] = [0.152, 0.305];

pub struct Pushed {
    /// Mean force over the first 152 and 305 mm, and the greatest within 457 mm (N).
    pub force: [f64; 3],
    /// Force for every centimetre (N).
    pub curve: Vec<f64>,
    /// What the books miss, for the work done.
    pub gap: f64,
    pub film: Recording,
}

/// Pushes the cylinder into the door whose panels' names begin with `door` and end with `_l`.
pub fn push(car: &Model, door: &str, rate: f64) -> Pushed {
    let mut m = car.clone();
    let named = |p: u16| {
        let n = &m.parts[p as usize];
        n.starts_with(&format!("{door}_outer_l")) || n.starts_with(&format!("{door}_inner_l"))
    };
    let mine = m.tris.iter().filter(|t| named(t.part));
    let sides: Vec<[DVec3; 3]> = mine
        .map(|t| t.v.map(|i| m.points[i as usize].into()))
        .collect();
    assert!(!sides.is_empty(), "it has no {door}");
    let skin = |t: &&engine_crash::model::Tri| {
        m.parts[t.part as usize].starts_with(&format!("{door}_outer_l"))
    };
    let skin = m.tris.iter().filter(skin).flat_map(|t| t.v);
    let skin: Vec<DVec3> = skin.map(|i| m.points[i as usize].into()).collect();
    let low = sides.iter().flatten().fold(f64::MAX, |a, p| a.min(p.y));
    // The level line across it: where that cuts its panels.
    let level = low + FOOT;
    let mut line = Vec::new();
    for t in &sides {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if (a.y < level) != (b.y < level) {
                line.push(a.lerp(b, (level - a.y) / (b.y - a.y)));
            }
        }
    }
    let ends = |c: usize| {
        let all = line.iter().map(|p| p[c]);
        all.fold((f64::MAX, f64::MIN), |r, v| (r.0.min(v), r.1.max(v)))
    };
    let z = 0.5 * (ends(2).0 + ends(2).1);
    let near = skin.iter().filter(|p| (p.z - z).abs() < 0.5 * ROUND + 0.1);
    let (mut out, mut sill) = (ends(0).1, f64::MIN);
    for p in near {
        (out, sill) = (out.max(p.x), sill.max(p.y));
    }
    let foot = DVec3::new(out + 0.5 * ROUND + 1e-3, level, z);
    let cylinder = m.bodies.len();
    post(
        &mut m,
        "ram",
        foot,
        0.5 * ROUND,
        &[0.5 * (sill + TOP - level), sill + TOP - level],
    );
    m.bodies[cylinder].velocity = [-SPEED, 0.0, 0.0];
    for (b, held) in held(&m).into_iter().enumerate() {
        m.bodies[b].fixed |= held;
    }
    m.materials.iter_mut().for_each(|s| s.flow.rate = 0.0);
    let spots = m.welds.iter_mut().flat_map(|w| &mut w.spots);
    spots.for_each(|s| s.rate = 0.0);

    let mut s = Sim::new(&m);
    let mut film = Recording::new(
        &format!("A cylinder into its {}", door.replace('_', " ")),
        "",
        &m,
    );
    let dt = 1.0 / rate;
    let steps = (TRAVEL / SPEED / dt).round() as usize;
    let (mut curve, mut work) = (Vec::new(), vec![0.0]);
    for k in 0..steps {
        if k % (steps / 100) == 0 {
            film.frame(&s);
        }
        s.step(dt);
        let gone = SPEED * dt * (k + 1) as f64;
        if gone >= 0.01 * work.len() as f64 {
            curve.push((s.ledger.outside - work[work.len() - 1]) / 0.01);
            work.push(s.ledger.outside);
        }
    }
    film.frame(&s);
    let mean = |x: f64| {
        let k = (x / 0.01) as usize;
        let more = curve.get(k).map_or(0.0, |f| f * (x - 0.01 * k as f64));
        (work[k] + more) / x
    };
    let peak = curve.iter().fold(0.0, |a: f64, &f| a.max(f));
    Pushed {
        force: [mean(OVER[0]), mean(OVER[1]), peak],
        gap: s.ledger.gap() / s.ledger.outside,
        curve,
        film,
    }
}

/// Which bodies the rule holds: the far sill, which stands against a wall, and the rails where
/// they are ahead of the front wheels' middles and behind the rear ones'.
fn held(m: &Model) -> Vec<bool> {
    let mut held = vec![false; m.bodies.len()];
    for b in &m.members {
        let name = &m.parts[b.part as usize];
        let rail = name.starts_with("front_rail") || name.starts_with("rear_rail");
        for e in b.ends {
            let z = m.bodies[e as usize].at[2];
            held[e as usize] |=
                name.starts_with("sill_r") || rail && !(AXLES[1]..AXLES[0]).contains(&z);
        }
    }
    held
}
