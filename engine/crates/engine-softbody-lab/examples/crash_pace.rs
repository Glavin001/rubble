//! How long the CPU solver takes over each 1/60 s of a crash, on one core and with nothing drawn or measured:
//! `crash_pace ID [--contact discrete] [--runs 3] [--seconds 1] [--each] [--set key=value ...]`, as `crash_outlines` takes them.
//!
//! The worst sixtieth is the one that counts. Each is the quickest of the runs, which go the same way every
//! time, so what is left out is what else the machine was doing.
use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter, Runner};
use engine_softbody_authoring::crash_templates::templates_for_with;

/// Steps a second (the solver's 2 kHz).
const RATE: f64 = 2000.0;

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let flag = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1));
    let num = |k: &str, or: f64| {
        flag(k).map_or(Ok(or), |x| {
            x.parse::<f64>().map_err(|e| format!("{k}: {e}"))
        })
    };
    let id = a.first().ok_or("crash_pace ID [--set key=value ...]")?;
    let s = cr::get(id).ok_or(format!("no scenario {id}"))?;
    let sets: Vec<(String, String)> = (a.windows(2).filter(|w| w[0] == "--set"))
        .filter_map(|w| w[1].split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    let (f, base) = s.family().ok_or(format!("{id} has no family"))?;
    let s = s.with_values(&f.parse_onto(base, &sets)?)?;
    let contact = flag("--contact").map_or("discrete", |x| x);
    let contact = Contact::from_name(contact).ok_or(format!("no contact setting {contact}"))?;
    let built = s.build(&templates_for_with(&s, &[])?, Jitter::run(0), contact)?;
    let frames = (num("--seconds", 1.0)? * 60.0) as usize;
    let mut ms = vec![f64::INFINITY; frames];
    for _ in 0..num("--runs", 3.0)? as usize {
        let mut runner = CpuRunner::new(&built);
        let mut done = 0;
        for (k, ms) in ms.iter_mut().enumerate() {
            let steps = ((k + 1) as f64 * RATE / 60.0).round() as u32 - done;
            done += steps;
            let t = std::time::Instant::now();
            runner.frame(steps)?;
            *ms = ms.min(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    for b in &built.fleet {
        print!("{} nodes, {} beams; ", b.nodes.len(), b.beams.len());
    }
    if a.iter().any(|x| x == "--each") {
        println!(
            "{}",
            ms.iter()
                .map(|m| format!("{m:.1}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    let worst = (0..frames)
        .max_by(|&i, &j| ms[i].total_cmp(&ms[j]))
        .unwrap_or(0);
    let mut sorted = ms.clone();
    sorted.sort_by(f64::total_cmp);
    println!(
        "ms for each 16.7: middle {:.1}, worst {:.1} at {:.0} ms; {:.2} s for {:.2}",
        sorted[frames / 2],
        ms[worst],
        1e3 * worst as f64 / 60.0,
        ms.iter().sum::<f64>() * 1e-3,
        frames as f64 / 60.0
    );
    Ok(())
}
