//! Cuts the Kit car's outer panels finely, for `drape` (in the soft-body lab) to hang on a crash of
//! the node-beam solver: `panels CAR.model.json CELL OUT [kit_midsize]`. `CAR.model.json` is the car from the `car`
//! example. Writes `OUT.panels.json`, and `OUT.model.json` for the `paint` example to dress.
use engine_crash::Model;
use engine_crash_lab::car::panels::panels;
use engine_drape::Sheet;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let car: Model = serde_json::from_slice(&std::fs::read(&args[0]).unwrap()).unwrap();
    let name = args.get(3).map_or("kit_midsize", |s| s);
    let t = Instant::now();
    let (m, cuts) = panels(name, &car, args[1].parse().unwrap()).unwrap();
    let count =
        |f: fn(&engine_drape::Panel) -> usize| cuts.iter().map(|c| f(&c.panel)).sum::<usize>();
    println!(
        "{} panels of {} triangles and {} points cut in {:.1} s; the car has {} triangles",
        cuts.len(),
        count(|p| p.t.len()),
        count(|p| p.x.len()),
        t.elapsed().as_secs_f64(),
        m.tris.len()
    );
    for c in &cuts {
        let metal = c.panel.metal;
        println!(
            "  {:26} {:5} points on {:3} cells, {:.2} mm of {:4.0} MPa, {:.2} m²",
            c.part,
            c.points.len(),
            c.panel.cage.t.len(),
            1e3 * metal.thick,
            metal.yields / 1e6,
            Sheet::new(&c.panel).surface()
        );
    }
    let save = |end: &str, b: Vec<u8>| std::fs::write(format!("{}.{end}", args[2]), b).unwrap();
    save("model.json", serde_json::to_vec(&m).unwrap());
    save("panels.json", serde_json::to_vec(&(&m, &cuts)).unwrap());
}
