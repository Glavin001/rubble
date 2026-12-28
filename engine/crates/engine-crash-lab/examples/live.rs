//! How far from real time this computer is with one, two and four cars crashing:
//! `live [cell=0.35] [rate=16000] [calm=RATE] [cores=4,8]`. Of each crash it gives how long a second
//! of it takes: at its hardest 10 ms, over the blow, and once the wrecks are quiet. Real time is 1 s
//! or less. How many cores makes no difference to the result. With `calm=2000` steps are that much
//! longer once it is quiet, which tears metal that should not tear ([`Pace`]).
use engine_crash::{crew::Crew, pace::Pace, Sim};
use engine_crash_lab::{
    car::{self, laden::laden},
    crash,
};
use std::thread::available_parallelism;
use std::time::Instant;

/// The crashes: their names, how many cars, and how fast each goes (km/h).
const CRASHES: [(&str, usize, f64); 3] =
    [("wall", 1, 56.0), ("headon", 2, 100.0), ("pile4", 4, 80.0)];
/// How long the blow takes, and between when the wrecks are quiet (s).
const BLOW: f64 = 0.15;
const QUIET: [f64; 2] = [0.6, 0.8];
/// The hardest moment is this long (s).
const HARD: f64 = 0.01;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let text = |k: &str| {
        let mut named = args.iter().filter_map(|a| a.split_once('='));
        named.find(|(n, _)| *n == k).map(|(_, v)| v)
    };
    let num = |k: &str, d: f64| text(k).map_or(d, |v| v.parse().unwrap());
    let (cell, rate) = (num("cell", 0.35), num("rate", 16_000.0));
    let calm = num("calm", rate).min(rate);
    let has = available_parallelism().map_or(1, |n| n.get());
    let mut cores: Vec<usize> = match text("cores") {
        Some(all) => all.split(',').map(|c| c.parse().unwrap()).collect(),
        None => [1, 4, 8, has].into_iter().filter(|&c| c <= has).collect(),
    };
    cores.sort_unstable();
    cores.dedup();
    println!("{has} cores. Cars in {cell} m cells, {rate} steps a second, {calm} when quiet.");
    println!("A second of each crash takes so many seconds:");
    println!("  cars  cores  hardest 10 ms  the blow  once quiet  steps then");
    let (empty, _) = car::kit("kit_midsize", cell).unwrap();
    for (name, cars, kmh) in CRASHES {
        let set = crash::crash(name, &laden(empty.clone(), &crash::load(name)), kmh, 0);
        for &cores in &cores {
            let mut s = Sim::new(&set.model);
            s.gravity.y = -9.81;
            s.air = 1.2;
            s.crew = Crew::new(cores);
            s.fit(1.0 / rate);
            let mut pace = Pace::new(1.0 / rate, 1.0 / calm);
            // When each step ended, in the crash and in the world.
            let mut went = vec![(0.0, 0.0)];
            let clock = Instant::now();
            while s.time < QUIET[1] {
                let dt = pace.next(&s);
                s.step(dt);
                went.push((s.time, clock.elapsed().as_secs_f64()));
            }
            let when = |t: f64| went[went.partition_point(|w| w.0 < t).min(went.len() - 1)];
            let takes = |from: f64, to: f64| {
                let (a, b) = (when(from), when(to));
                (b.1 - a.1) / (b.0 - a.0)
            };
            let some = (0..).map(|k| k as f64 * HARD);
            let some = some.take_while(|t| t + HARD <= BLOW);
            let hard = some.map(|t| takes(t, t + HARD)).fold(0.0, f64::max);
            let steps = |t: f64| went.partition_point(|w| w.0 < t) as f64;
            println!(
                "  {cars:4}  {cores:5}  {hard:13.1}  {:8.1}  {:10.2}  {:10.0}",
                takes(0.0, BLOW),
                takes(QUIET[0], QUIET[1]),
                (steps(QUIET[1]) - steps(QUIET[0])) / (QUIET[1] - QUIET[0]),
            );
        }
    }
}
