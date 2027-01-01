//! Dresses a built car (see the `car` example) in the Kit's drawing for the replay page:
//! `paint CAR.model.json CAR.glb OUT [whole=1] [folds=1] [less=NAME,...]`. The drawing is the `.glb` that
//! `vehicle_gen_rig -- kit_midsize` writes; `whole` keeps every triangle of it, and `folds` enough of
//! its panels to show the folds that the `fold` example puts into a recording. What has a `NAME` in its own
//! is left out: `less=_crew` is a car that nobody is in.
use engine_crash::Model;
use engine_crash_lab::{
    paint::{dress, Keep},
    record::base64,
};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let read = |k: usize| std::fs::read(&args[k]).unwrap();
    let car: Model = serde_json::from_slice(&read(0)).unwrap();
    let t = Instant::now();
    let on = |s: &str| args.iter().any(|a| a == s);
    let keep = match (on("whole=1"), on("folds=1")) {
        (true, _) => Keep::All,
        (_, true) => Keep::Folds,
        _ => Keep::Thin,
    };
    let less = args.iter().find_map(|a| a.strip_prefix("less="));
    let less: Vec<&str> = less.into_iter().flat_map(|l| l.split(',')).collect();
    let p = dress(&car, &read(1), keep, &less).unwrap();
    let off = p.off();
    let at = |share: f64| 1e3 * off[((off.len() - 1) as f64 * share) as usize];
    println!(
        "{} triangles, {} of them clear, with {} corners, in {:.1} s",
        p.solid.len() + p.clear.len(),
        p.clear.len(),
        p.corners.len(),
        t.elapsed().as_secs_f64()
    );
    println!(
        "off the metal by {:.0} mm (half), {:.0} (nine in ten), {:.0} (all)",
        at(0.5),
        at(0.9),
        at(1.0)
    );
    let mut most: Vec<_> = p.count.iter().collect();
    most.sort_by_key(|c| std::cmp::Reverse(c.2));
    for (name, _, n, was) in most.iter().take(12) {
        println!("  {n:6} of {was:6} {name}");
    }
    let bytes = p.pack();
    println!(
        "{} hangers, {} triangles of them; {:.1} MB",
        p.net.hangers.len(),
        p.net.tris.len(),
        bytes.len() as f64 / 1e6
    );
    // As text, which a web server packs on the way.
    let text = format!("{{\"paint\":\"{}\"}}\n", base64(&bytes));
    std::fs::write(&args[2], text).unwrap();
}
