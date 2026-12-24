//! The same crash at several step rates: `rates [scene=tubes] [speed=KMH] [ms=T] [runs=N] [fine=N] [khz=2,4,8,..] [law=0]`, `law=0`
//! without the law for folds too small for the mesh.
//! Each rate runs several times with every point shifted at random by up to 0.1 mm, so a real
//! difference can be told from the scatter any crash has.
use engine_crash::{Material, Sim};
use engine_crash_lab::scenes::scene;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str, d: &str| {
        args.iter()
            .find_map(|a| a.strip_prefix(&format!("{k}=")))
            .unwrap_or(d)
            .to_string()
    };
    let num = |k: &str, d: &str| opt(k, d).parse::<f64>().unwrap();
    let (name, speed, ms, runs, fine) = (
        opt("scene", "tubes"),
        num("speed", "60") / 3.6,
        num("ms", "40"),
        num("runs", "4") as u64,
        num("fine", "1") as usize,
    );
    let mut set = scene(&name, speed, fine, Material::mild());
    set.model.resolved = num("law", "1") == 0.0;
    println!(
        "{:>7} {:>16} {:>16} {:>16} {:>9} {:>9} {:>8} {:>7} {:>9}",
        "kHz",
        "crushed mm",
        "rebound m/s",
        "bent metal %",
        "contact %",
        "gap %",
        "soft %",
        "by",
        "s a run"
    );
    for khz in opt("khz", "2,4,8,16,32,64,128")
        .split(',')
        .map(|v| v.parse::<f64>().unwrap())
    {
        let mut got: Vec<[f64; 7]> = Vec::new();
        let mut spent = 0.0;
        std::thread::scope(|scope| {
            let all: Vec<_> = (0..runs)
                .map(|run| {
                    let set = &set;
                    scope.spawn(move || {
                        let mut m = set.model.clone();
                        let mut seed = run.wrapping_mul(0x9e37_79b9_7f4a_7c15) + 1;
                        for p in m.points.iter_mut().flatten() {
                            seed = seed
                                .wrapping_mul(6364136223846793005)
                                .wrapping_add(1442695040888963407);
                            *p += ((seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5)
                                * 2e-4
                                * (run > 0) as u64 as f64;
                        }
                        let mut s = Sim::new(&m);
                        // How far apart the two heavy ends are.
                        let ends = |s: &Sim| {
                            let half = m.lumps.len() / 2;
                            let mean = |l: &[(u32, f64)]| {
                                l.iter().map(|&(i, _)| s.x[i as usize].x).sum::<f64>()
                                    / l.len() as f64
                            };
                            mean(&m.lumps[half..]) - mean(&m.lumps[..half])
                        };
                        let (start, t) = (ends(&s), Instant::now());
                        let (mut least, mut last, mut rate) = (start, start, 0.0);
                        while s.time < ms / 1e3 {
                            s.step(1e-3 / khz);
                            let now = ends(&s);
                            least = least.min(now);
                            rate = (now - last) * khz * 1e3;
                            last = now;
                        }
                        let l = s.ledger;
                        let (soft, by, _) = s.softened();
                        (
                            [
                                (start - least) * 1e3,
                                rate,
                                100.0 * l.plastic / l.start,
                                100.0 * l.contact / l.start,
                                100.0 * l.gap() / l.start,
                                100.0 * soft,
                                by,
                            ],
                            t.elapsed().as_secs_f64(),
                        )
                    })
                })
                .collect();
            for h in all {
                let (g, t) = h.join().unwrap();
                got.push(g);
                spent += t;
            }
        });
        let n = got.len() as f64;
        let mean = |k: usize| got.iter().map(|g| g[k]).sum::<f64>() / n;
        let sd = |k: usize| {
            (got.iter().map(|g| (g[k] - mean(k)).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt()
        };
        println!("{khz:7} {:9.1} ±{:5.1} {:9.2} ±{:5.2} {:9.1} ±{:5.1} {:9.2} {:9.2} {:8.1} {:7.1} {:9.2}", mean(0), sd(0), mean(1), sd(1), mean(2), sd(2), mean(3), mean(4), mean(5), mean(6), spent / n);
    }
}
