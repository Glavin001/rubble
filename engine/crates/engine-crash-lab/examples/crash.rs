//! Crashes a built car (see the `car` example): `crash CAR.model.json [wall headon ...]
//! [speed=KMH] [rate=HZ] [run=N] [ms=T] [cores=N] [frames=N] [check=N] [out=DIR] [pulse=FILE]
//! [tow=G from=T]`. How many cores makes no difference to the result. Every step's motion is asked by the
//! independent checker whether anything crossed, or every `check`th; 0 leaves it out. `tow` drags the
//! cars back the way they came with so many times their weight, from time `from` (ms).
use engine_crash::{crew::Crew, crossing::in_step, Model, Sim};
use engine_crash_lab::{
    car::RATE,
    crash,
    pulse::{Pulse, REAL_56},
    record::Recording,
};
use std::path::Path;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let text = |k: &str| args.iter().find_map(|a| a.strip_prefix(&format!("{k}=")));
    let opt = |k: &str, d: f64| text(k).map_or(d, |v| v.parse().unwrap());
    let car: Model = serde_json::from_slice(&std::fs::read(&args[0]).unwrap()).unwrap();
    let names = args[1..].iter().filter(|a| !a.contains('='));
    for name in names {
        let set = crash::crash(name, &car, opt("speed", 56.0), opt("run", 0.0) as u32);
        let m = &set.model;
        let mut s = Sim::new(m);
        s.gravity.y = -9.81;
        s.crew = Crew::new(opt("cores", 1.0) as usize);
        let dt = 1.0 / opt("rate", RATE);
        s.fit(dt);
        let end = opt("ms", 1e3 * set.time) / 1e3;
        let steps = (end / dt).ceil() as usize;
        let every = (steps / opt("frames", 60.0) as usize).max(1);
        let check = opt("check", 0.0) as usize;
        let (tow, tow_from) = (opt("tow", 0.0), opt("from", f64::MAX) / 1e3);
        let tris: Vec<[u32; 3]> = m.tris.iter().map(|t| t.v).collect();
        let note = "The Kit's midsize sedan, drawn on its collision mesh";
        let mut film = Recording::new(&set.title, note, m);
        film.view = set.view.clone();
        film.paint_cars();
        println!(
            "{}: {} triangles, {} lengths",
            set.title,
            m.tris.len(),
            m.members.len()
        );
        let (mut crossed, mut missed, mut spent, mut worst) = (0, 0, 0.0, 0.0f64);
        let mut last = (0.0, s.contact.tally);
        let mut pulse = Pulse::new(m, 0, dt).unwrap();
        let mut touch = None;
        for k in 0..=steps {
            if k % every == 0 {
                film.frame(&s);
            }
            pulse.read(&s);
            if touch.is_none() && s.ledger.friction + s.ledger.pressed > 1.0 {
                touch = Some(s.time);
            }
            if k % (steps / 15).max(1) == 0 {
                let (l, t, busy) = (s.ledger, s.contact.tally, s.contact.busy());
                let n = (steps / 15).max(1) as f64;
                println!(
                    "{:6.1} ms: moving {:6.1} bent {:6.1} sprung {:5.1} rubbed {:5.1} dented {:5.1} rung {:5.1} contact {:6.2} gap {:6.2} kJ; {:4.0} µs a step, {:.0} pressing, {:.0} stops, {:.1} rounds, {} splits, {busy:?}, let go {:?}, crossed {crossed}, overlooked {missed}",
                    s.time * 1e3, l.kinetic / 1e3, l.plastic / 1e3, (l.elastic + l.pressed) / 1e3, l.friction / 1e3, l.dented / 1e3, l.damping / 1e3, l.contact / 1e3, l.gap() / 1e3,
                    (spent - last.0) / n * 1e6, (t.pressing - last.1.pressing) as f64 / n, (t.stopped - last.1.stopped) as f64 / n, (t.rounds - last.1.rounds) as f64 / n, t.splits, s.joints.torn
                );
                last = (spent, t);
            }
            let from = (check > 0 && k % check == 0).then(|| (s.x.clone(), s.frames.on.clone()));
            if s.time > tow_from {
                crash::tow(&mut s, &set.cars, 9.81 * tow, dt);
                if k % (steps / 15).max(1) == 0 {
                    println!("back by {:.2?} m", crash::backed(&s, &set.cars));
                }
            }
            let t = Instant::now();
            s.step(dt);
            spent += t.elapsed().as_secs_f64();
            if let Some((from, on)) = from {
                crossed += in_step(&tris, &from, &s).len();
                missed += s.contact.overlooked(&tris, &on, &s.x).len();
            }
            worst = worst.max(s.ledger.gap().abs());
            if !s.ledger.kinetic.is_finite() || s.ledger.gap().abs() > 0.5 * s.ledger.start {
                println!("energy from nowhere at {:.2} ms", s.time * 1e3);
                break;
            }
        }
        println!(
            "{:.1} s for {:.0} ms: {:.0} µs a step; energy off by {:.2} % at worst",
            spent,
            s.time * 1e3,
            spent * 1e6 / s.steps as f64,
            100.0 * worst / s.ledger.start
        );
        // Two builds that do the same print the same.
        let bits = s.x.iter().chain(&s.v).flat_map(|p| p.to_array());
        let sum = bits.fold(0u64, |h, v| {
            (h ^ v.to_bits())
                .wrapping_mul(0x100_0000_01b3)
                .rotate_left(17)
        });
        println!("ends as {sum:016x}");
        let spent = s.clock.spent();
        let each = spent.map(|(n, t)| format!("{n} {:.0}", t * 1e6 / s.steps as f64));
        println!(
            "renewed {:?} tally {:?}",
            s.contact.renewed(),
            s.contact.tally
        );
        println!("µs a step: {}", each.collect::<Vec<_>>().join(", "));
        let r = pulse.reading(touch.unwrap_or(0.0));
        let read = [r.crush, r.stop * 1e3, r.rebound, r.peak];
        println!(
            "seat of the first car, from {:.1} ms: most slowed at {:.1} ms",
            touch.unwrap_or(0.0) * 1e3,
            r.peak_at * 1e3
        );
        for ((what, real, scatter), v) in REAL_56.iter().zip(read) {
            let beside = if *name == "wall" && opt("speed", 56.0) == 56.0 {
                format!("; real cars {real} ± {scatter}")
            } else {
                String::new()
            };
            println!("  {what}: {v:.3}{beside}");
        }
        if let Some(to) = text("pulse") {
            let slow = pulse.slowing();
            let line = |k: usize| {
                let t = k as f64 * dt - touch.unwrap_or(0.0);
                format!("{:.3} {:.3} {:.3}\n", t * 1e3, pulse.speed[k], slow[k])
            };
            let each = (0..slow.len()).step_by(16).map(line);
            std::fs::write(to, each.collect::<String>()).unwrap();
        }
        if let Some(dir) = text("out") {
            let share = |e: f64| format!("{:.0} %", 100.0 * e / s.ledger.start);
            film.fact("Taken by bent metal", share(s.ledger.plastic));
            film.fact("Taken by metal struck flat", share(s.ledger.dented));
            film.fact("Taken by rubbing", share(s.ledger.friction));
            film.fact(
                "Energy unaccounted for",
                format!("{:.1} % at worst", 100.0 * worst / s.ledger.start),
            );
            if check > 0 {
                film.fact("Pairs that passed through", crossed.to_string());
            }
            if tow > 0.0 {
                let at = 1e3 * tow_from;
                film.fact("Dragged apart", format!("at {tow:.0} g from {at:.0} ms"));
            }
            let dir = Path::new(dir);
            film.save(&dir.join(format!("{}.json", set.name))).unwrap();
        }
    }
}
