//! Lets a built car (see the `car` example) stand on the ground, and reports what moves and
//! what leans on what: `stand CAR.model.json [ms=T] [rate=HZ] [who=1] [out=FILE]`.
use engine_crash::{Model, Sim};
use engine_crash_lab::{car::RATE, crash::slab, record::Recording};
use glam::DVec3;
use std::collections::BTreeMap;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let text = |k: &str| args.iter().find_map(|a| a.strip_prefix(&format!("{k}=")));
    let opt = |k: &str, d: f64| text(k).map_or(d, |v| v.parse().unwrap());
    let mut m: Model = serde_json::from_slice(&std::fs::read(&args[0]).unwrap()).unwrap();
    slab(&mut m, "ground", [0.0, -0.1 - 1e-4, -1.4], [6.0, 0.2, 9.0]);
    let dt = 1.0 / opt("rate", RATE);
    let mut s = Sim::new(&m);
    s.gravity.y = -9.81;
    let mut film = Recording::new("Standing", "", &m);
    let part = |i: u32| {
        let t = m.tris.iter().find(|t| t.v.contains(&i));
        t.map_or("?", |t| m.parts[t.part as usize].as_str())
    };
    let (n, t) = ((opt("ms", 100.0) / 1e3 / dt) as usize, Instant::now());
    for k in 0..=n {
        if k % (n / 20).max(1) == 0 {
            film.frame(&s);
            let (l, busy) = (&s.ledger, s.contact.busy());
            println!(
                "{:6.1} ms: moving {:.3} J, held {:.1}, bent {:.2}, damped {:.2}, outside {:.2}, gap {:.4}, let go {:?}; {:.2} s, {} springs in {} patch pairs, {} shape pairs",
                s.time * 1e3, l.kinetic, l.elastic + l.pressed, l.plastic, l.damping, l.outside, l.gap(), s.joints.torn,
                t.elapsed().as_secs_f64(), busy.2, busy.0, busy.1
            );
            if text("who").is_some() {
                let mut fast: Vec<usize> = (0..s.v.len()).collect();
                fast.sort_by(|&a, &b| s.v[b].length().total_cmp(&s.v[a].length()));
                for &i in &fast[..4] {
                    let at = DVec3::from(m.points[i]);
                    println!(
                        "   {:.2} m/s: {} at {at:.2}",
                        s.v[i].length(),
                        part(i as u32)
                    );
                }
            }
        }
        s.step(dt);
    }
    for h in s.mounts.iter().filter(|h| h.what.slack[1] != 0.0) {
        println!(
            "spring at {:.2?} carries {:.0?} N, shifted {:.4?}, broken {}",
            h.what.at,
            h.load(),
            h.pose(),
            h.broken
        );
    }
    let mut by: BTreeMap<_, (usize, f64, f64)> = BTreeMap::new();
    for (v, gap, push) in s.contact.pressed(dt) {
        let mut who = [part(v[0]), part(v[3])];
        who.sort();
        let e = by.entry(who).or_insert((0, 1.0, 0.0));
        *e = (e.0 + 1, e.1.min(gap), e.2 + push);
    }
    let mut by: Vec<_> = by.into_iter().collect();
    by.sort_by(|a, b| b.1 .2.total_cmp(&a.1 .2));
    for (who, (n, gap, push)) in by.iter().take(12) {
        println!("  {n} pairs press {push:.0} N, squeezed to {gap:.2}: {who:?}");
    }
    let (t, n) = (&s.contact.tally, s.steps as f64);
    println!(
        "a step: {:.0} pairs looked at, {:.0} pressing, {:.1} stopped in {:.2} rounds, {} splits in all",
        t.looked as f64 / n, t.pressing as f64 / n, t.stopped as f64 / n, t.rounds as f64 / n, t.splits
    );
    if let Some(out) = text("out") {
        film.save(std::path::Path::new(out)).unwrap();
    }
    let each = s.clock.spent();
    let each = each.map(|(n, t)| format!("{n} {:.0}", t * 1e6 / s.steps as f64));
    println!("µs a step: {}", each.collect::<Vec<_>>().join(", "));
}
