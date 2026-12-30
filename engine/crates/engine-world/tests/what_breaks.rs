//! What decides the breaks in each place that has destruction, from runs and not from their
//! definitions: the strength model its fracture ran, whether a hit's joints break inside the
//! step that meets it, how many did, and what the step left the shot with (`World::stress_runs`,
//! read from the fracture and its GPU counters).
//!
//!     cargo test --release -p engine-world --test what_breaks -- --nocapture
//!
//! `WHAT_BREAKS=name,...` runs those only; `large-city` (the page's own size) is run only by name.
#![cfg(feature = "stress")]

use rubble::play::Playground;
use rubble::*;

struct Line {
    place: String,
    runs: Vec<rubble::StressRun>,
    /// Joints broken in the step the shot was first slowed, and after it.
    with_hit: usize,
    later: usize,
    /// The shot's speed before the hit and after the step that met it (m/s).
    shot: Option<(f32, f32)>,
}

impl Line {
    /// Prints it, and holds it to have run without an error.
    fn report(&self) {
        if self.runs.is_empty() {
            println!("{:28} | no stress model ran", self.place);
        }
        for r in &self.runs {
            println!(
                "{:28} | {:10} | in-step {:3} | predicted {:3} | hit {:9} | {:5} strikes, {:5} joints inside a step, {:6} in all{} | shot {}",
                self.place,
                r.profile,
                if r.in_step { "on" } else { "off" },
                if r.predicted { "on" } else { "off" },
                r.impact.map_or("none".into(), |p| format!("{p:?}")),
                r.strikes,
                r.in_step_breaks,
                r.broken,
                if r.error == 0 { String::new() } else { format!(", ERROR {}", r.error) },
                self.shot.map_or("-".into(), |(a, b)| format!("{a:.1} -> {b:.1} m/s in the step it hit ({} joints broken by its end, {} later)", self.with_hit, self.later)),
            );
            assert_eq!(r.error, 0, "{}: the fracture's error bits", self.place);
        }
    }
}

fn norm(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Steps `w` with `shot` on its way, `steps` in all.
fn follow(place: &str, w: &mut World, shot: BodyId, steps: usize) -> Line {
    let mut line = Line { place: place.into(), runs: Vec::new(), with_hit: 0, later: 0, shot: None };
    let mut before = norm(w.read_body_state(shot).unwrap().linear_velocity);
    for _ in 0..steps {
        let f = w.step_sync().unwrap();
        let n: usize = f.destruction_events.iter().map(|e| if let DestructionEvent::BondsBroken { bonds, .. } = e { bonds.len() } else { 0 }).sum();
        let now = norm(w.read_body_state(shot).unwrap().linear_velocity);
        if line.shot.is_none() {
            line.with_hit += n;
            if now < 0.97 * before {
                line.shot = Some((before, now));
            }
        } else {
            line.later += n;
        }
        before = now;
    }
    line.runs = w.stress_runs();
    line
}

/// A city of `k` houses as `city.html` builds it, and its demolition shot.
fn city(k: usize) -> Line {
    let house = city::city_house().unwrap();
    let def = city::CityDef { houses: k, ..city::CityDef::default() };
    let mut w = World::new(GpuContext::Default, &def.world_def(&house).unwrap()).unwrap();
    let mut c = city::City::begin(&mut w, &house, def).unwrap();
    while c.place(&mut w, 16).unwrap() > 0 {}
    let shots = c.start(&mut w, city::CityScenario::Demolish).unwrap();
    follow(&format!("city ({k} houses)"), &mut w, shots[0], 60)
}

/// A playable preset as its page and the C API build it, left to its own script.
fn preset(name: &str, steps: u32) -> Line {
    let mut p = Playground::preset(GpuContext::Default, name, "").unwrap_or_else(|e| panic!("{name}: {e:#}"));
    p.step(steps).unwrap();
    Line { place: format!("play: {name}"), runs: p.world().stress_runs(), with_hit: 0, later: 0, shot: None }
}

#[test]
fn what_each_place_really_runs() {
    let only = std::env::var("WHAT_BREAKS").ok();
    let wanted = |n: &str| only.as_ref().map_or(n != "large-city", |o| o.split(',').any(|x| x == n));
    // Each as it ends: a place this machine's GPU has no room for loses only its own line.
    if wanted("city") {
        city(4).report();
    }
    if wanted("large-city") {
        city(1000).report();
    }
    for (name, steps) in [("broadside", 240), ("timber-yard", 240), ("showcase", 90), ("impact", 90)] {
        if wanted(name) {
            preset(name, steps).report();
        }
    }
}
