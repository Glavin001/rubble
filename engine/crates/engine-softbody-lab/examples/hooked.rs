//! What holds two crashed cars together:
//! `hooked --scenario FILE.json [--run 0] [--seconds 0.6] [--pull G] [--back 1] [--zones 16] [--first 12]`,
//! as `crash_outlines` takes it. CPU reference, continuous contact (`DAT_RESPONSE=vel`).
//!
//! After the crash both cars reverse for `--back` s, or are pulled straight apart at `--pull` g, the
//! same on every node, so the pull itself bends nothing. Printed: how far they part, the impulse that
//! held them, by what carried it (a row, a rigid zone), and the pairs that carried most of it by name.
use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter};
use engine_softbody::explicit_beams::ExplicitBeams;
use engine_softbody::explicit_contact::ExplicitBeamsWorld;
use engine_softbody::explicit_drive::DriveInput;
use engine_softbody_authoring::crash_templates::templates_for_with;
use glam::{DVec3, Vec3};
use std::collections::BTreeMap;

const STEP: f64 = 1.0 / 2000.0;

fn centre(v: &ExplicitBeams) -> DVec3 {
    let (sum, m) = v.nodes.iter().fold((DVec3::ZERO, 0.0), |s, n| {
        let m = f64::from(n.mass);
        (s.0 + m * (v.origin + n.pos).as_dvec3(), s.1 + m)
    });
    sum / m
}

/// The closest points of a pair, its first car's side first.
fn sides(w: &ExplicitBeamsWorld, k: &[(usize, u32); 4]) -> Option<(Vec3, Vec3)> {
    let at = |(v, i): (usize, u32)| w.vehicles[v].origin + w.vehicles[v].nodes[i as usize].pos;
    let side = |c: usize| -> Vec<Vec3> { k.iter().filter(|x| x.0 == c).copied().map(at).collect() };
    let (a, b) = (side(0), side(1));
    let (near, segs) = (
        engine_softbody::explicit_contact::closest_on_triangle,
        engine_softbody::explicit_contact::closest_segments,
    );
    match (a.len(), b.len()) {
        (1, 3) => Some((a[0], near(a[0], b[0], b[1], b[2]))),
        (3, 1) => Some((near(b[0], a[0], a[1], a[2]), b[0])),
        (2, 2) => Some(segs(a[0], a[1], b[0], b[1])),
        _ => None,
    }
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let flag = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1));
    let num = |k: &str, or: f64| {
        flag(k).map_or(Ok(or), |x| {
            x.parse::<f64>().map_err(|e| format!("{k}: {e}"))
        })
    };
    let file = flag("--scenario").ok_or("hooked --scenario FILE.json")?;
    let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let d: cr::ScenarioDesc = serde_json::from_str(&text).map_err(|e| format!("{file}: {e}"))?;
    d.check()?;
    let s = d.scenario();
    let templates = templates_for_with(&s, &[])?;
    let built = s.build(
        &templates,
        Jitter::run(num("--run", 0.0)? as usize),
        Contact::Continuous,
    )?;
    let names: Vec<Vec<String>> = built
        .layout
        .bodies
        .iter()
        .map(|b| {
            let nodes = &templates[&b.design].desc.nodes;
            nodes.iter().map(|n| n.name.clone()).collect()
        })
        .collect();
    let mut w = CpuRunner::new(&built).0;
    if w.vehicles.len() != 2 {
        return Err("hooked wants two cars".into());
    }
    w.frame((num("--seconds", 0.6)? / STEP) as u32);
    let pull = num("--pull", 0.0)? as f32 * 9.81 * STEP as f32;
    let dat = w.continuous.as_mut().ok_or("no continuous contact")?;
    dat.trace_rigid_zones(true);
    dat.zone_rounds = num("--zones", f64::from(dat.zone_rounds))? as u32;
    if pull == 0.0 {
        for v in &mut w.vehicles {
            v.set_drive_input(DriveInput {
                forward: -1.0,
                ..Default::default()
            });
        }
    }
    let gap = |w: &ExplicitBeamsWorld| (centre(&w.vehicles[0]) - centre(&w.vehicles[1])).length();
    let from = gap(&w);
    // Impulses on the first car along the way out: rows that hold, rows that push out, zones.
    let mut sum = [0.0f64; 3];
    let (mut zones, mut across) = (0usize, 0usize);
    let mut by: BTreeMap<[(usize, u32); 4], (f64, u32)> = BTreeMap::new();
    let steps = (num("--back", 1.0)? / STEP) as u32;
    let every = (steps / 5).max(1);
    for k in 1..=steps {
        let out = (centre(&w.vehicles[0]) - centre(&w.vehicles[1])).normalize_or_zero();
        if pull > 0.0 {
            for (v, sign) in w.vehicles.iter_mut().zip([1.0f32, -1.0]) {
                let dv = out.as_vec3() * (sign * pull);
                v.nodes.iter_mut().for_each(|n| n.vel += dv);
            }
        }
        w.frame(1);
        let dat = w.continuous.as_ref().ok_or("no continuous contact")?;
        for (key, l) in dat.loads() {
            let Some((p, q)) = sides(&w, key) else {
                continue;
            };
            let j = f64::from(l) * f64::from((p - q).normalize_or_zero().dot(out.as_vec3()));
            sum[usize::from(j > 0.0)] += j;
            let e = by.entry(*key).or_default();
            *e = (e.0 + j, e.1 + 1);
        }
        for z in dat.rigid_zone_trace() {
            zones += 1;
            across += usize::from(
                [0, 1]
                    .iter()
                    .all(|&b| z.members.iter().any(|m| m.body == b)),
            );
            sum[2] += (z.members.iter().filter(|m| m.body == 0))
                .map(|m| {
                    f64::from(m.mass) * (m.velocities[3] - m.velocities[2]).as_dvec3().dot(out)
                })
                .sum::<f64>();
        }
        if k % every == 0 {
            println!(
                "{:4.0} ms: {:.2} m apart, rows hold {:7.0} N s, push out {:7.0}, zones {:7.0}",
                1e3 * f64::from(k) * STEP,
                gap(&w),
                sum[0],
                sum[1],
                sum[2]
            );
        }
    }
    println!(
        "from {from:.2} to {:.2} m; {zones} rigid zones, {across} with nodes of both cars; {} edges through skins",
        gap(&w),
        w.mesh_crossings()
    );
    let mut most: Vec<_> = by.into_iter().collect();
    most.sort_by(|a, b| a.1 .0.total_cmp(&b.1 .0));
    for (key, (j, n)) in most.iter().take(num("--first", 12.0)? as usize) {
        let side = |c: usize| {
            let i: Vec<u32> = key.iter().filter(|x| x.0 == c).map(|x| x.1).collect();
            let v = &w.vehicles[c];
            let has = |t: usize| i.iter().all(|x| v.triangles[t].nodes.contains(x));
            let (live, torn) = (0..v.triangles.len())
                .filter(|&t| has(t))
                .fold((0, 0), |c, t| {
                    if v.tri_torn(t) {
                        (c.0, c.1 + 1)
                    } else {
                        (c.0 + 1, c.1)
                    }
                });
            let name: Vec<&str> = i.iter().map(|&i| names[c][i as usize].as_str()).collect();
            format!("{} ({live} live, {torn} torn faces)", name.join("-"))
        };
        println!("  {j:7.0} N s in {n:4} steps: {} | {}", side(0), side(1));
    }
    Ok(())
}
