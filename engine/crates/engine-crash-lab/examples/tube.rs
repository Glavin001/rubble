//! Square tubes in a press, or bent, on several meshes at once:
//! `tube [side=0.05] [thick=0.0015] [length=0.15] [mesh=4,12f,b3] [yield=MPA] [ultimate=MPA]
//! [speed=10] [step=0.9] [waves=0.3] [pair=1] [bend=DEGREES [time=0.02]] [out=DIR]`.
//! In `mesh`, `4` is so many cells to a side, `12f` cells that must show every fold themselves,
//! and `b3` a member in so many lengths.
use engine_crash::Material;
use engine_crash_lab::bend::Bend;
use engine_crash_lab::press::{Metal, Press};
use std::path::Path;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let find = |k: &str| {
        args.iter()
            .find_map(|a| a.strip_prefix(k)?.strip_prefix('='))
    };
    let num = |k: &str, d: f64| find(k).map_or(d, |v| v.parse().unwrap());
    let mut p = Press {
        side: num("side", 0.05),
        thick: num("thick", 0.0015),
        length: num("length", 0.15),
        speed: num("speed", 10.0),
        waves: num("waves", 0.3),
        pair: num("pair", 0.0) != 0.0,
        ..Press::small(1)
    };
    let (y, u) = (num("yield", 300.0), num("ultimate", 400.0));
    p.steel = Material::steel("tube", y * 1e6, u * 1e6);
    p.steel.flow.rate = 0.0;
    let mesh: Vec<Metal> = find("mesh")
        .unwrap_or("4,8f,b3")
        .split(',')
        .map(|n| n.parse().unwrap())
        .collect();
    let save = |name: String, film: &engine_crash_lab::record::Recording| {
        if let Some(dir) = find("out") {
            film.save(&Path::new(dir).join(name)).unwrap();
        }
    };
    if find("bend").is_some() {
        let b = Bend {
            steel: p.steel.clone(),
            side: p.side,
            thick: p.thick,
            length: p.length,
            angle: num("bend", 50.0),
            time: num("time", 0.02),
            ..Bend::small(mesh[0])
        };
        let full = b.plastic();
        println!("Plastic moment: {full:.0} N m. Mean moments, as shares of it:");
        println!("  mesh    peak   0-5°  5-10° 10-20° 20-30° 30-40° 40-50°    all  gap %       s");
        std::thread::scope(|scope| {
            for metal in mesh {
                let b = Bend { metal, ..b.clone() };
                scope.spawn(move || {
                    let clock = Instant::now();
                    let r = b.bend(num("step", 0.9));
                    save(format!("bend-{metal}.json"), &r.film);
                    let end = r.work.len() - 1;
                    let mut row = format!("{:>6} {:7.2}", metal.to_string(), r.peak / full);
                    for (a, b) in [
                        (0, 5),
                        (5, 10),
                        (10, 20),
                        (20, 30),
                        (30, 40),
                        (40, 50),
                        (0, end),
                    ] {
                        let share = if b <= end {
                            r.mean(a, b) / full
                        } else {
                            f64::NAN
                        };
                        row += &format!(" {share:6.2}");
                    }
                    let clock = clock.elapsed().as_secs_f64();
                    println!("{row} {:6.2} {clock:7.1}", 100.0 * r.gap);
                });
            }
        });
        return;
    }
    println!("Abramowicz and Jones: {:.1} kN", p.theory() / 1e3);
    println!(
        "{:>6} {:>8} {:>9} {:>9} {:>8} {:>8} {:>8} {:>7}",
        "mesh", "tris", "mean kN", "of theory", "peak kN", "bent %", "gap %", "s"
    );
    std::thread::scope(|scope| {
        for metal in mesh {
            let p = Press { metal, ..p.clone() };
            scope.spawn(move || {
                let clock = Instant::now();
                let r = p.crush(num("step", 0.9));
                save(format!("tube-{metal}.json"), &r.film);
                println!(
                    "{:>6} {:8} {:9.1} {:9.2} {:8.1} {:8.1} {:8.2} {:7.1}",
                    metal.to_string(),
                    r.tris,
                    r.mean / 1e3,
                    r.mean / p.theory(),
                    r.peak / 1e3,
                    100.0 * r.bent,
                    100.0 * r.gap,
                    clock.elapsed().as_secs_f64()
                );
            });
        }
    });
}
