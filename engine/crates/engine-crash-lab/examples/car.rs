//! Builds the Kit's car, or one from a list of parts, reports what it is made of, and saves it as a
//! model for the other examples: `car [CELL] [OUT] [kit=kit_midsize] [parts=1] [from=LIST.json]`.
use engine_crash::{crossing::standing, model::SKIN, Sim};
use engine_crash_lab::{car, record::Recording};
use glam::DVec3;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let plain: Vec<&String> = args.iter().filter(|a| !a.contains('=')).collect();
    let cell: f64 = plain.first().map_or(car::CELL, |s| s.parse().unwrap());
    let out = PathBuf::from(plain.get(1).map_or("out/crash-replay", |s| s));
    let t = Instant::now();
    let from = args.iter().find_map(|a| a.strip_prefix("from="));
    let (m, report) = match from {
        Some(list) => car::listed(&std::fs::read(list).unwrap(), cell).unwrap(),
        None => {
            let name = args.iter().find_map(|a| a.strip_prefix("kit="));
            car::kit(name.unwrap_or("kit_midsize"), cell).unwrap()
        }
    };
    println!(
        "built in {:.1} s: {:.3?}, {} moved, {} dropped, off by {:.3}",
        t.elapsed().as_secs_f64(),
        report.cleared,
        report.moved,
        report.dropped,
        report.off
    );
    slits(&report.seams, cell);
    println!("parts with a fastener further from any hold than a third of their reach:");
    for h in report.hung.iter().filter(|h| h.far > h.reach / 3.0) {
        println!(
            "  {} reaches {:.2} m, {} holds, one {:.2} m off",
            h.part, h.reach, h.holds, h.far
        );
    }
    let metal = m.tris.iter().filter(|t| t.material != SKIN);
    println!(
        "{} points, {} triangles of metal and {} of skin, {} lengths, {} bodies, {} ties, {} welds, {} mounts",
        m.points.len(),
        metal.clone().count(),
        m.tris.iter().filter(|t| t.material == SKIN).count(),
        m.members.len(),
        m.bodies.len(),
        m.ties.len(),
        m.welds.len(),
        m.mounts.len()
    );
    println!("{:.2?}", car::scale::weigh(&m));
    // How many triangles each panel has, for how many it would take to cover it evenly.
    let mut per = BTreeMap::<u16, (usize, f64)>::new();
    for t in metal {
        let [a, b, c] = t.v.map(|i| DVec3::from(m.points[i as usize]));
        let e = per.entry(t.part).or_default();
        *e = (e.0 + 1, e.1 + 0.5 * (b - a).cross(c - a).length());
    }
    let even = 3f64.sqrt() / 4.0 * cell * cell;
    let area: f64 = per.values().map(|p| p.1).sum();
    println!(
        "{area:.1} m² of sheet, which {:.0} even triangles would cover",
        area / even
    );
    if args.iter().any(|a| a == "parts=1") {
        for (p, (n, area)) in &per {
            println!("  {n:4} for {:4.0} {}", area / even, m.parts[*p as usize]);
        }
    }
    let x: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
    let t: Vec<[u32; 3]> = m.tris.iter().map(|t| t.v).collect();
    println!(
        "{} pairs of triangles pass through each other",
        standing(&t, &x).len()
    );
    std::fs::create_dir_all(&out).unwrap();
    let file = std::fs::File::create(out.join("kit.model.json")).unwrap();
    serde_json::to_writer(std::io::BufWriter::new(file), &m).unwrap();
    // Two frames, as the page needs.
    let mut s = Sim::new(&m);
    let mut r = Recording::new(
        from.map_or("The Kit's midsize car", |_| "A car"),
        "As the solver has it",
        &m,
    );
    r.paint_cars();
    r.car(&(0..m.points.len()));
    r.frame(&s);
    s.time = 0.001;
    r.frame(&s);
    r.save(&out.join("kit.json")).unwrap();
}

/// The seams with fasteners more than a cell from where their parts are held together.
fn slits(seams: &[car::gaps::Seam], cell: f64) {
    let open = |s: &&car::gaps::Seam| s.far[0] > cell;
    println!(
        "{} seams, {} with fasteners more than {cell} m from a hold:",
        seams.len(),
        seams.iter().filter(open).count()
    );
    for s in seams.iter().filter(open) {
        println!(
            "  {} to {}: {} of {}, up to {:.2} m",
            s.parts[0],
            s.parts[1],
            s.far.iter().filter(|&&f| f > cell).count(),
            s.far.len(),
            s.far[0]
        );
    }
}
