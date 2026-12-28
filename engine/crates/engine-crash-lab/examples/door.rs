//! Pushes a cylinder into a car's doors, as 49 CFR 571.214 has it:
//! `door CAR.model.json [rate=16000] [out=DIR]`.
use engine_crash_lab::door::{push, LEAST};
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let find = |k: &str| {
        args.iter()
            .find_map(|a| a.strip_prefix(k)?.strip_prefix('='))
    };
    let rate = find("rate").map_or(16e3, |v| v.parse().unwrap());
    let file = std::fs::File::open(&args[0]).unwrap();
    let car = serde_json::from_reader(std::io::BufReader::new(file)).unwrap();
    let car = &car;
    std::thread::scope(|scope| {
        let doors =
            ["door_front", "door_rear"].map(|d| (d, scope.spawn(move || push(car, d, rate))));
        for (door, run) in doors {
            let p = run.join().unwrap();
            println!("{door}: energy off by {:.2} %", 1e2 * p.gap);
            for (what, (f, least)) in ["to 152 mm", "to 305 mm", "at most"]
                .iter()
                .zip(p.force.iter().zip(LEAST))
            {
                println!(
                    "  {what}: {:.1} kN, for {:.1} at least",
                    f / 1e3,
                    least / 1e3
                );
            }
            let curve: Vec<String> = p.curve.iter().map(|f| format!("{:.0}", f / 1e3)).collect();
            println!("  every cm (kN): {}", curve.join(" "));
            if let Some(dir) = find("out") {
                p.film
                    .save(&Path::new(dir).join(format!("{door}.json")))
                    .unwrap();
            }
        }
    });
}
