//! A cone through a clamped plate, against the test: `plate [cell=0.05] [speed=2] [far=0.23]
//! [out=FILE.json]`.
use engine_crash_lab::punch::{Punch, MEASURED};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let find = |k: &str| {
        args.iter()
            .find_map(|a| a.strip_prefix(k)?.strip_prefix('='))
    };
    let num = |k: &str, d: f64| find(k).map_or(d, |v| v.parse().unwrap());
    let p = Punch {
        cell: num("cell", 0.05),
        speed: num("speed", 2.0),
        far: num("far", 0.23),
    };
    let start = Instant::now();
    let r = p.press(|_| {});
    println!(
        "{:.0} mm cells: first tear at {:.0} mm, most {:.0} kN at {:.0} mm, {} tears, books out by {:.2} %, {:.0} s",
        p.cell * 1e3, r.tore * 1e3, r.peak.1 / 1e3, r.peak.0 * 1e3, r.tears, r.gap * 100.0, start.elapsed().as_secs_f64()
    );
    for (far, force) in MEASURED {
        println!(
            "  {:.0} mm: {:.0} kN, measured {:.0}",
            far * 1e3,
            r.at(far) / 1e3,
            force / 1e3
        );
    }
    println!("  at the end {:.0} kN", r.force.last().unwrap().1 / 1e3);
    if let Some(out) = find("out") {
        r.film.save(out.as_ref()).unwrap();
    }
}
