//! How deep crashing cars go through each other, step by step, and why:
//! `crossing_cause ID|--scenario FILE.json [--contact discrete] [--run 0] [--seconds 1] [--reverse 1 [--free]] [--each] [--first 20] [--set key=value ...]`,
//! as `crash_outlines` takes them. CPU reference, every 0.5 ms step looked at.
//!
//! Prints, for the edges of one vehicle through another's live triangles: how many there are over
//! time, and with `CROSSING_CAUSE=1 EDGE_TRACE=1` what the contact pass had made of each pair just
//! before it crossed (`engine_softbody::explicit_contact::Cause`). Then momentum, energy, and time a step.
use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter};
use engine_softbody::explicit_beams::ExplicitBeams;
use engine_softbody::explicit_contact::{Cause, ExplicitBeamsWorld};
use engine_softbody::explicit_drive::DriveInput;
use engine_softbody_authoring::crash_templates::templates_for_with;
use glam::{DVec3, Vec3};
use std::collections::BTreeMap;

/// Steps a second (the solver's 2 kHz).
const RATE: f64 = 2000.0;

/// Every node's position and velocity bits, hashed (FNV-1a): equal between two builds when nothing differs.
fn state(w: &ExplicitBeamsWorld) -> u64 {
    let nodes = w
        .vehicles
        .iter()
        .flat_map(|v| v.nodes.iter().map(move |n| (v.origin + n.pos, n.vel)));
    nodes
        .flat_map(|(p, v)| [p.x, p.y, p.z, v.x, v.y, v.z])
        .fold(0xcbf2_9ce4_8422_2325, |h, f| {
            (h ^ u64::from(f.to_bits())).wrapping_mul(0x100_0000_01b3)
        })
}

/// The tallies of why each crossing began, and the first ones by name.
fn causes(c: &Cause, names: &[Vec<String>], first: usize) {
    for only_first in [true, false] {
        let mut by: BTreeMap<(&str, &str), (u32, f32, f32)> = BTreeMap::new();
        for f in c.found.iter().filter(|f| !only_first || !f.after_others) {
            let e = by.entry((f.how, f.why)).or_default();
            *e = (e.0 + 1, e.1 + f.gap, e.2 + f.approach);
        }
        println!(
            "{}",
            if only_first {
                "crossings that began with none between the two:"
            } else {
                "every crossing's start:"
            }
        );
        for ((how, why), (n, g, d)) in by {
            println!(
                "  {n:5} {how:10} {why:32} gap before {:5.1} mm, approach {:5.1} mm (means)",
                1e3 * g / n as f32,
                1e3 * d / n as f32
            );
        }
    }
    let name = |v: usize, i: u32| {
        names[v]
            .get(i as usize)
            .cloned()
            .unwrap_or_else(|| i.to_string())
    };
    for f in c.found.iter().take(first) {
        println!(
            "  {:7.1} ms {} {} {}: {}{} through {}{}; gap {:.1}, approach {:.1} mm",
            f.step as f64 * 1e3 / RATE,
            f.how,
            f.why,
            if f.from_behind { "(from behind)" } else { "" },
            f.edge.0,
            f.edge.1.map(|i| name(f.edge.0, i)).join("-"),
            f.tri.0,
            f.tri.1.map(|i| name(f.tri.0, i)).join("-"),
            1e3 * f.gap,
            1e3 * f.approach
        );
    }
}

/// Every vehicle in full reverse for `secs`: how far apart each two are before and after, and the
/// crossings left. Two cars locked together stay where they are, and so do two that cannot drive:
/// `free` switches all vehicle contact off for it, to tell them apart.
fn reverse(w: &mut ExplicitBeamsWorld, secs: f64, free: bool) {
    if free {
        w.contact = false;
        w.continuous = None;
    }
    let centres = |w: &ExplicitBeamsWorld| -> Vec<DVec3> {
        let centre = |v: &ExplicitBeams| {
            let sum = v.nodes.iter().fold((DVec3::ZERO, 0.0), |s, n| {
                let m = f64::from(n.mass);
                (s.0 + m * (v.origin + n.pos).as_dvec3(), s.1 + m)
            });
            sum.0 / sum.1
        };
        w.vehicles.iter().map(centre).collect()
    };
    let before = (centres(w), w.mesh_crossings());
    for v in &mut w.vehicles {
        v.set_drive_input(DriveInput {
            forward: -1.0,
            ..Default::default()
        });
    }
    let settled = |w: &ExplicitBeamsWorld| w.continuous.as_ref().map_or(0, |d| d.total.ccd.unresolved);
    let mut was = before.1;
    for k in 1..=(secs * RATE) as u32 {
        let left = settled(w);
        w.frame(1);
        let (now, mut at) = (w.mesh_crossings(), Vec::new());
        if now > was {
            w.visit_mesh_crossings(|a, e, b, t| at.push(format!("{a}:{e:?} through {b}:{t:?}")));
            println!("reverse, {:.1} ms: {now} edges through skins, {} contacts unsettled: {}", f64::from(k) * 1e3 / RATE, settled(w) - left, at.join(", "));
        }
        was = now;
    }
    let after = (centres(w), w.mesh_crossings());
    for a in 0..w.vehicles.len() {
        for b in a + 1..w.vehicles.len() {
            let gap = |c: &[DVec3]| (c[a] - c[b]).length();
            println!(
                "reverse {secs} s: {a} and {b} from {:.2} to {:.2} m apart",
                gap(&before.0),
                gap(&after.0)
            );
        }
    }
    println!(
        "reverse: {} edges through skins before, {} after",
        before.1, after.1
    );
}

/// The most rounds, row iterations and exact pivots in a step and in a frame's 33 steps, from
/// their running totals.
fn busiest(work: &[[u64; 3]]) -> String {
    let most = |n: usize| {
        [0, 1, 2].map(|c| {
            let over = work.windows(n + 1).map(|w| w[n][c] - w[0][c]);
            over.max().unwrap_or(0)
        })
    };
    format!(
        "most rounds, iterations, pivots: {:?} in a step, {:?} in 33",
        most(1),
        most(33)
    )
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let flag = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1));
    let num = |k: &str, or: f64| {
        flag(k).map_or(Ok(or), |x| {
            x.parse::<f64>().map_err(|e| format!("{k}: {e}"))
        })
    };
    let s = match flag("--scenario") {
        Some(f) => {
            let text = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?;
            let d: cr::ScenarioDesc =
                serde_json::from_str(&text).map_err(|e| format!("{f}: {e}"))?;
            d.check()?;
            d.scenario()
        }
        None => {
            let id = a
                .first()
                .ok_or("crossing_cause ID|--scenario FILE [--set key=value ...]")?;
            let s = cr::get(id).ok_or(format!("no scenario {id}"))?;
            let sets: Vec<(String, String)> = (a.windows(2).filter(|w| w[0] == "--set"))
                .filter_map(|w| w[1].split_once('='))
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();
            let (f, base) = s.family().ok_or(format!("{id} has no family"))?;
            s.with_values(&f.parse_onto(base, &sets)?)?
        }
    };
    let contact = flag("--contact").map_or("discrete", |x| x);
    let contact = Contact::from_name(contact).ok_or(format!("no contact setting {contact}"))?;
    let templates = templates_for_with(&s, &[])?;
    let built = s.build(
        &templates,
        Jitter::run(num("--run", 0.0)? as usize),
        contact,
    )?;
    let mut w = CpuRunner::new(&built).0;
    let v = &w.vehicles[0];
    println!(
        "{} nodes, {} beams, {} triangles, {} contact points; band {:?}, throttle {}, two-body {}, dissipative {}, anti-clip {}, outward skin {}, edges {}, offsets to {:.0} mm",
        v.nodes.len(), v.beams.len(), v.triangles.len(), v.contact_points.len(), v.vv_band(), v.settings.triangle_throttle, v.two_body_contact, v.dissipative_contact,
        v.anti_clip, v.outward_skin, v.edge_contact, 1e3 * v.contact_offset.iter().fold(0.0f32, |a, &b| a.max(b))
    );
    let momentum = |w: &ExplicitBeamsWorld| {
        let mut m = (DVec3::ZERO, 0.0, 0.0);
        for n in w.vehicles.iter().flat_map(|v| &v.nodes) {
            m.0 += f64::from(n.mass) * n.vel.as_dvec3();
            m.1 += 0.5 * f64::from(n.mass) * f64::from(n.vel.length_squared());
            m.2 += f64::from(n.mass);
        }
        m
    };
    let start = momentum(&w);
    let steps = (num("--seconds", 1.0)? * RATE) as u32;
    let every = num("--every", 10.0)? as u32;
    let each = a.iter().any(|x| x == "--each");
    let mut work = vec![[0u64; 3]];
    let (mut worst, mut crossed, mut ms) = (0.0f64, 0u32, Vec::new());
    for k in 1..=steps {
        let t = std::time::Instant::now();
        w.frame(1);
        ms.push(1e3 * t.elapsed().as_secs_f64());
        if let Some(d) = &w.continuous {
            let c = &d.total.ccd;
            work.push([c.rounds, c.row_iters, c.exact_pivots]);
        }
        if w.cause.is_none() && k % 4 != 0 {
            continue;
        }
        let x: Vec<Vec<Vec3>> = w
            .vehicles
            .iter()
            .map(|v| v.nodes.iter().map(|n| v.origin + n.pos).collect())
            .collect();
        let mut deep = 0.0f64;
        let n = w.visit_mesh_crossings(|a, e, b, t| {
            let c = t.map(|j| x[b][j as usize]);
            let n = (c[1] - c[0]).cross(c[2] - c[0]).normalize_or_zero();
            deep = deep.max(
                e.iter()
                    .map(|&i| f64::from(n.dot(x[a][i as usize] - c[0]).abs()))
                    .fold(f64::INFINITY, f64::min),
            );
        });
        if n > 0 && crossed == 0 {
            let mut at = Vec::new();
            w.visit_mesh_crossings(|a, e, b, t| {
                let v = &w.vehicles[a];
                let on = |t: usize| e.iter().all(|i| v.triangles[t].nodes.contains(i));
                let live = (0..v.triangles.len()).any(|t| on(t) && !v.tri_torn(t));
                at.push(format!("{a}:{e:?}{} through {b}:{t:?}", if live { "" } else { " (beside a tear)" }));
            });
            println!("first crossing at {:.1} ms: {}", f64::from(k) * 1e3 / RATE, at.join(", "));
        }
        worst = worst.max(deep);
        crossed += u32::from(n > 0);
        if each && k % every == 0 {
            println!(
                "{:7.1} ms: {n:3} through, {:5.1} cm",
                f64::from(k) * 1e3 / RATE,
                1e2 * deep
            );
        }
    }
    let end = momentum(&w);
    let busy = busiest(&work);
    if let Some(c) = &w.cause {
        let names: Vec<Vec<String>> = built
            .layout
            .bodies
            .iter()
            .map(|b| b.design.clone())
            .map(|d| {
                templates[&d]
                    .desc
                    .nodes
                    .iter()
                    .map(|n| n.name.clone())
                    .collect()
            })
            .collect();
        causes(c, &names, num("--first", 20.0)? as usize);
    }
    println!(
        "looked-at steps with a crossing {crossed}, deepest {:.1} cm",
        1e2 * worst
    );
    println!(
        "momentum changed {:.4} N s (ground and air included), kinetic {:.1} -> {:.1} kJ",
        (end.0 - start.0).length(),
        start.1 * 1e-3,
        end.1 * 1e-3
    );
    let beams = w
        .vehicles
        .iter()
        .flat_map(|v| &v.beams)
        .filter(|b| b.rest0.is_finite());
    let set: f64 = beams
        .clone()
        .filter(|b| !b.broken)
        .map(|b| f64::from((b.rest - b.rest0).abs()))
        .sum();
    println!(
        "beams: permanent set {set:.2} m in all, {} broken",
        beams.filter(|b| b.broken).count()
    );
    if let Some(d) = w.continuous.as_ref().filter(|d| d.measure_energy) {
        println!(
            "contact's work {:.2} kJ, {:.1} % of the start's kinetic energy (below zero: removed)",
            1e-3 * d.total.contact_work,
            100.0 * d.total.contact_work / start.1
        );
    }
    if let Some(d) = &w.continuous {
        let n = d.total.steps.max(1);
        println!(
            "a step: {} point-face and {} edge-edge pairs near, {} to look at closely",
            d.total.pairs_vt / n,
            d.total.pairs_ee / n,
            d.total.pairs_ccd / n
        );
        let c = &d.total.ccd;
        println!(
            "exact: {} clusters, {} rows, {} pivots, too big {}, left {}",
            c.exact, c.exact_rows, c.exact_pivots, c.exact_big, c.exact_left
        );
        println!("{busy}");
        println!("continuous: kinetic removed {:.2} kJ, worst momentum slip a step {:.2e} N s, spin {:.2e} N m s, zones {}, unresolved {}, rounds {}, iterations {}", -d.total.ccd.ke * 1e-3, d.total.ccd.dp, d.total.ccd.dl, d.total.ccd.zones, d.total.ccd.unresolved, d.total.ccd.rounds, d.total.ccd.row_iters);
    }
    println!(
        "state {:016x} (every node's place and velocity, to the bit)",
        state(&w)
    );
    let back = num("--reverse", 0.0)?;
    if back > 0.0 {
        reverse(&mut w, back, a.iter().any(|x| x == "--free"));
    }
    let mut sorted = ms.clone();
    sorted.sort_by(f64::total_cmp);
    println!(
        "ms a step: mean {:.3}, median {:.3}, worst {:.3}",
        ms.iter().sum::<f64>() / ms.len() as f64,
        sorted[ms.len() / 2],
        sorted[ms.len() - 1]
    );
    Ok(())
}
