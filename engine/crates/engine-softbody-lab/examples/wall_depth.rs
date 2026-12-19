//! Attribute brief wall incursions to specific nodes, including hidden braces.
//! CPU reference, one JSON line per approach. From engine/ after exporting a kit:
//! RUBBLE_LOCAL_MODS="$PWD/out" RUBBLE_SERIES_BAR=1 cargo run --profile fast -p engine-softbody-lab --example wall_depth -- S01 local:front-trial/kit_midsize/kit_midsize.pc 64 0.4 continuous 8
//! For the half wall use S11 CAR 108 0.5 edge 8. Times are from launch. Positive depth
//! means the node centre lies inside the box. This says nothing about triangle
//! crossings, the painted surface or the net work of static wall contact.
use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter, Runner};
use serde_json::{json, Value};

#[derive(Default)]
struct Depth {
    peak: f32,
    peak_step: usize,
    sampled: f32,
    streak: usize,
    longest: usize,
    last: usize,
}

impl Depth {
    fn observe(&mut self, step: usize, depth: f32) {
        if depth <= 0. {
            self.streak = 0;
            return;
        }
        self.last = step;
        self.streak += 1;
        self.longest = self.longest.max(self.streak);
        if depth > self.peak {
            self.peak = depth;
            self.peak_step = step;
        }
        if step % cr::SAMPLE_STEPS as usize == 0 {
            self.sampled = self.sampled.max(depth);
        }
    }
}

fn observe(cpu: &mut CpuRunner, built: &cr::Built, frames: usize) -> Result<Vec<Depth>, String> {
    if built.layout.boxes.len() != 1
        || built.layout.yaw_of(0) != 0.
        || cpu.0.vehicles.len() != 1
        || cpu.0.sleep.is_some()
    {
        return Err("expected one awake vehicle, sleep disabled and one axis-aligned wall".into());
    }
    let (centre, half) = built.layout.boxes[0];
    let mut depths: Vec<_> = cpu.0.vehicles[0]
        .nodes
        .iter()
        .map(|_| Depth::default())
        .collect();
    let stride = cr::SAMPLE_STEPS as usize;
    for step in 0..=frames * stride {
        if step > 0 {
            // Retain the recorder's frame boundaries. Calling frame(1) every
            // step would rebase the origin more often and change the results.
            if (step - 1) % stride == 0 {
                cpu.frame(0)?;
            }
            cpu.0.step();
        }
        let car = &cpu.0.vehicles[0];
        for (i, (n, d)) in car.nodes.iter().zip(&mut depths).enumerate() {
            let p = car.origin + n.pos;
            if !p.is_finite() {
                return Err(format!("nonfinite node {i} at step {step}"));
            }
            d.observe(step, (half - (p - centre).abs()).min_element());
        }
    }
    Ok(depths)
}

fn main() -> Result<(), String> {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 6 || !matches!(args[0].as_str(), "S01" | "S11") {
        return Err("usage: wall_depth S01|S11 CAR SPEED_KMH OVERLAP CONTACT N_RUNS".into());
    }
    let preset = args.remove(0);
    let mode = Contact::from_name(&args[3]).ok_or("expected discrete, edge or continuous")?;
    let runs: usize = args[4]
        .parse()
        .ok()
        .filter(|n| (1..=8).contains(n))
        .ok_or("expected 1..8 runs")?;
    let s = cr::get(&preset).unwrap();
    let (family, base) = s.family().unwrap();
    let sets = [
        ("car".into(), args[0].clone()),
        ("speed".into(), args[1].clone()),
        ("overlap".into(), args[2].clone()),
    ];
    let s = s.with_values(&family.parse_onto(base, &sets)?)?;
    let templates = engine_softbody_authoring::crash_templates::templates_for(&s)?;
    let ms = |steps: usize| steps as f64 * f64::from(cr::DT) * 1000.;
    for run in 0..runs {
        let built = s.build(&templates, Jitter::run(run), mode)?;
        let mut cpu = CpuRunner::new(&built);
        let nodes = &templates[&built.layout.bodies[0].design].desc.nodes;
        let frames = s.samples(&built.layout);
        let depths = observe(&mut cpu, &built, frames)?;
        if nodes.len() != depths.len() {
            return Err("node count differs from template".into());
        }
        let mut hits: Vec<_> = depths
            .iter()
            .enumerate()
            .filter(|(_, d)| d.peak > 0.)
            .collect();
        hits.sort_by(|a, b| b.1.peak.total_cmp(&a.1.peak));
        let rows: Vec<Value> = hits
            .into_iter()
            .map(|(i, d)| {
                json!({
                    "node":nodes[i].name,"collision":nodes[i].collision,
                    "peak_mm":d.peak*1000., "recorder_peak_mm":d.sampled*1000.,
                    "peak_ms":ms(d.peak_step),"last_inside_ms":ms(d.last),
                    "longest_inside_ms":ms(d.longest),"inside_at_end":d.streak>0
                })
            })
            .collect();
        println!(
            "{}",
            json!({"preset":preset,"run":run,"car":args[0],"speed_kmh":args[1],"overlap":args[2],
            "contact":args[3],"series_bar":built.fleet[0].series_bar,
            "height_m":built.layout.boxes[0].1.y*2.,"impact_ms":built.layout.impact_s*1000.,"step_ms":ms(1),
            "end_ms":ms(frames*cr::SAMPLE_STEPS as usize),"ccd_removed_j":cpu.contact_removed(),
            "hits":rows})
        );
    }
    Ok(())
}

#[test]
fn distinguishes_a_missed_peak_from_a_sustained_overlap() {
    let mut depth = Depth::default();
    for (i, x) in [0., 0.002, 0.001, 0., 0.001, 0., 0., 0., 0.0005]
        .into_iter()
        .enumerate()
    {
        depth.observe(i, x);
    }
    assert_eq!((depth.peak, depth.sampled), (0.002, 0.0005));
    assert_eq!(
        (depth.peak_step, depth.last, depth.longest, depth.streak),
        (1, 8, 2, 1)
    );
}

#[test]
fn observation_preserves_the_recorders_frame_boundaries() {
    let s = cr::get("S11").unwrap();
    let templates = engine_softbody_authoring::crash_templates::templates_for(&s).unwrap();
    let built = s
        .build(&templates, Jitter::run(0), Contact::Continuous)
        .unwrap();
    let mut baseline = CpuRunner::new(&built);
    let mut traced = CpuRunner::new(&built);
    let frames =
        ((built.layout.impact_s + 0.08) / (cr::DT * cr::SAMPLE_STEPS as f32)).ceil() as usize;
    for _ in 0..frames {
        baseline.frame(cr::SAMPLE_STEPS).unwrap();
    }
    observe(&mut traced, &built, frames).unwrap();
    let a = baseline.sample().unwrap();
    let b = traced.sample().unwrap();
    assert_eq!(a.pos, b.pos);
    assert_eq!(a.vel, b.vel);
    assert_eq!(baseline.contact_removed(), traced.contact_removed());
}
