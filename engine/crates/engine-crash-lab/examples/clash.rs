//! Violent small scenes, every step's motion asked by the independent checker whether anything
//! crossed: `clash [scene ...] [speed=KMH] [rate=HZ] [ms=T] [fine=N] [check=0] [law=0] [out=DIR]`.
//! The speed is each side's own; the rate defaults to what the sheets are stable at.
use engine_crash::{crossing::in_step, Material, Sim};
use engine_crash_lab::{
    record::Recording,
    scenes::{scene, NAMES},
};
use glam::DVec3;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str| {
        args.iter()
            .find_map(|a| a.strip_prefix(&format!("{k}=")))
            .map(|v| v.parse::<f64>().unwrap())
    };
    let mut names: Vec<&str> = args
        .iter()
        .filter(|a| !a.contains('='))
        .map(|a| a.as_str())
        .collect();
    if names.is_empty() {
        names = NAMES.to_vec();
    }
    let v = opt("speed").unwrap_or(100.0) / 3.6;
    println!("{:6} {:>5} {:>7} {:>6} {:>8} | share of start energy, %: {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} | {:>6} {:>6} {:>5} {:>5} {:>8} {:>6} {:>4} {:>8}", "scene", "tris", "Hz", "steps", "crossed", "plastic", "contact", "friction", "damping", "moving", "gap", "worst", "press", "stops", "most", "split", "thinnest", "soft %", "by", "µs/step");
    for name in names {
        let speed = if name == "stack" { v / 5.0 } else { v };
        let mut set = scene(
            name,
            speed,
            opt("fine").unwrap_or(1.0) as usize,
            Material::mild(),
        );
        set.model.resolved = opt("law") == Some(0.0);
        let m = &set.model;
        let mut s = Sim::new(m);
        let dt = opt("rate").map_or(0.8 * s.stable_step(), |r| 1.0 / r);
        let time = opt("ms").map_or(set.time, |t| t / 1e3);
        let mut film = Recording::new(&set.title, set.note, m);
        let tris: Vec<[u32; 3]> = m.tris.iter().map(|t| t.v).collect();
        let (mut crossed, mut spent) = (0, 0.0);
        let mut worst_gap: f64 = 0.0;
        let mut film_at = 0.0;
        while s.time < time {
            let from: Vec<DVec3> = s.x.clone();
            let splits = s.contact.tally.splits;
            let t = Instant::now();
            // The presses stop before the stack is thinner than its metal.
            let halt = set
                .press_gap
                .is_some_and(|g| s.x[s.x.len() - 1].y - s.x[s.x.len() - 10].y < g);
            if s.time >= film_at {
                film.frame(&s);
                film_at += time / 150.0;
            }
            s.step_with(dt, |_, v| {
                if halt {
                    let n = v.len();
                    v[n - 18..].fill(DVec3::ZERO);
                }
            });
            spent += t.elapsed().as_secs_f64();
            if opt("check") != Some(0.0) {
                let c = in_step(&tris, &from, &s);
                if crossed == 0 && !c.is_empty() {
                    let split = s.contact.tally.splits - splits;
                    eprintln!(
                        "  first crossing in {name} at {:.3} ms: {:?}; the step was split {split} times",
                        s.time * 1e3,
                        c[0]
                    );
                }
                crossed += c.len();
            }
            if opt("trace").is_some_and(|n| s.steps.is_multiple_of(n as u64)) {
                let worst = s
                    .blocks
                    .iter()
                    .flat_map(|b| b.stiffest().0)
                    .fold(0.0f32, f32::max);
                let l = s.ledger;
                println!("  {:.3} ms: kinetic {:.0} elastic {:.0} plastic {:.0} pressed {:.0} contact {:.1} friction {:.0} gap {:.1}; stable for {:.2} steps, strain {:.2}, stops {}, splits {}, busy {:?}, {:.0} µs", s.time * 1e3, l.kinetic, l.elastic, l.plastic, l.pressed, l.contact, l.friction, l.gap(), 2.0 / (worst as f64).sqrt() / dt, s.blocks.iter().flat_map(|b| b.strain().0).fold(0.0, f32::max), s.contact.tally.stopped, s.contact.tally.splits, s.contact.busy(), t.elapsed().as_secs_f64() * 1e6);
            }
            worst_gap = if s.ledger.gap().abs() > worst_gap.abs() {
                s.ledger.gap()
            } else {
                worst_gap
            };
        }
        film.frame(&s);
        if opt("check") != Some(0.0) {
            film.fact("Surfaces crossed", crossed.to_string());
        }
        let all = s.ledger.start + s.ledger.outside;
        film.fact(
            "Taken by contact",
            format!("{:.2} %", 100.0 * s.ledger.contact.abs() / all),
        );
        film.fact(
            "Energy unaccounted for",
            format!("{:.2} %", 100.0 * s.ledger.gap().abs() / all),
        );
        film.fact("Steps a second", format!("{:.0}", 1.0 / dt));
        if let Some(dir) = args.iter().find_map(|a| a.strip_prefix("out=")) {
            film.save(&std::path::Path::new(dir).join(format!("{name}-{:.0}.json", v * 3.6)))
                .unwrap();
            engine_crash_lab::record::menu(std::path::Path::new(dir)).unwrap();
        }
        let (l, t) = (s.ledger, s.contact.tally);
        let all = l.start + l.outside;
        let p = |e: f64| 100.0 * e / all;
        println!("{name:6} {:5} {:7.0} {:6} {crossed:8} | {:32.2} {:7.2} {:8.2} {:7.2} {:7.2} {:7.3} {:7.3} | {:6.1} {:6.2} {:5} {:5} {:8.4} {:6.1} {:4.1} {:8.1}", m.tris.len(), 1.0 / dt, s.steps, p(l.plastic), p(l.contact), p(l.friction), p(l.damping), p(l.kinetic), p(l.gap()), p(worst_gap), t.pressing as f64 / s.steps as f64, t.stopped as f64 / s.steps as f64, t.most_rounds, t.splits, t.thinnest, 100.0 * s.softened().0, s.softened().1, spent * 1e6 / s.steps as f64);
    }
}
