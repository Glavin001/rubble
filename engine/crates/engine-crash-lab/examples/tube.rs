//! Square tubes in a press on several meshes at once ([`engine_crash_lab::press`]):
//! `tube [side=0.05] [thick=0.0015] [length=0.15] [cells=4,8] [yield=MPA] [ultimate=MPA] [speed=10]
//! [step=0.9] [waves=0.3] [pair=1] [law=0] [out=DIR]`. `law=0` leaves the folds to the mesh.
use engine_crash::Material;
use engine_crash_lab::press::Press;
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
        resolved: num("law", 1.0) == 0.0,
        ..Press::small(1)
    };
    let (y, u) = (num("yield", 300.0), num("ultimate", 400.0));
    p.steel = Material::steel("tube", y * 1e6, u * 1e6);
    p.steel.flow.rate = 0.0;
    println!("Abramowicz and Jones: {:.1} kN", p.theory() / 1e3);
    println!(
        "{:>6} {:>8} {:>9} {:>9} {:>8} {:>8} {:>8} {:>7}",
        "cells", "tris", "mean kN", "of theory", "peak kN", "bent %", "gap %", "s"
    );
    std::thread::scope(|scope| {
        for n in find("cells").unwrap_or("4,8").split(',') {
            let cells = n.parse().unwrap();
            let p = Press { cells, ..p.clone() };
            scope.spawn(move || {
                let clock = Instant::now();
                let r = p.crush(num("step", 0.9));
                if let Some(dir) = find("out") {
                    let name = format!("tube-{n}{}.json", if p.resolved { "-plain" } else { "" });
                    r.film.save(&Path::new(dir).join(name)).unwrap();
                }
                println!(
                    "{n:>6} {:8} {:9.1} {:9.2} {:8.1} {:8.1} {:8.2} {:7.1}",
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
