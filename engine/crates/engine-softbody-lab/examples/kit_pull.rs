//! One-sided component pull on a free vehicle. No constraints or forced breaks.
//! Uses an exported kit folder so a force sweep need not regenerate the car.
//! cargo run --profile fast -p engine-softbody-lab --example kit_pull -- out/rig bpf3l 0.5
//! Joining two nodes as bpf3l+bpf1l spreads the same spring budget over a yoke.
//! KIT_PULL_GAPS=a:b,c:d logs node distances at every solver step, including the free tail.
//! Distance in metres, optional duration in seconds (default 0.1). Zero is an
//! unforced control. Test fixture parameters are not physical fastener ratings.
//! Use EXPORT_DIR --peel l|r STROKE_M [SECONDS] to measure the outer arch
//! bolt and two lamp seats during a transverse pull on the lower return.
//! Needs the matching audit/reduce_report.json. The tool moment is not
//! the torque reacted by an individual fastener.
//! Append --tabs to replace the three arch attachments on BOTH sides
//! with point-to-point laws in this CPU experiment. Never a lab default.
#[cfg(test)]
#[path = "kit_pull/offset.rs"]
mod offset;
#[path = "kit_pull/peel.rs"]
mod peel;
#[path = "kit_pull/tabs.rs"]
mod tabs;
use engine_softbody::{
    crash_reference::Extent,
    explicit_beams::{ExplicitBeams, ExplicitKind, Grab, STEP},
    explicit_contact::ExplicitBeamsWorld,
};
use engine_softbody_authoring::crash_templates::template_from_files;
use glam::Vec3;
use serde_json::json;
use std::{fs, path::Path};

fn read_export(dir: &Path) -> Result<Vec<(String, Vec<u8>)>, String> {
    let read = |name: &str| fs::read(dir.join(name)).map_err(|e| format!("{name}: {e}"));
    let list: Vec<String> =
        serde_json::from_slice(&read("files.json")?).map_err(|e| e.to_string())?;
    let mut files = Vec::new();
    for p in list
        .into_iter()
        .filter(|p| p.ends_with(".jbeam") || p.ends_with(".pc"))
    {
        files.push((p.clone(), read(&p)?));
    }
    if files.iter().filter(|(p, _)| p.ends_with(".pc")).count() != 1 {
        return Err("expected one kit configuration".into());
    }
    Ok(files)
}

#[cfg(test)]
fn run(
    dir: &Path,
    node: &str,
    stroke: f32,
    seconds: f32,
    peel_side: Option<&str>,
) -> Result<serde_json::Value, String> {
    experiment(dir, node, stroke, seconds, peel_side, false)
}

fn experiment(
    dir: &Path,
    node: &str,
    stroke: f32,
    seconds: f32,
    peel_side: Option<&str>,
    virtual_tabs: bool,
) -> Result<serde_json::Value, String> {
    if !(0.0..=5.0).contains(&stroke) || !(0.01..=2.0).contains(&seconds) {
        return Err("expected 0–5 m and 0.01–2 s".into());
    }
    let files = read_export(dir)?;
    let t = template_from_files("pull", &files)?;
    let d = &t.desc;
    let (first, second) = node
        .split_once('+')
        .map_or((node, None), |(a, b)| (a, Some(b)));
    let index = d
        .nodes
        .iter()
        .position(|n| n.name == first)
        .ok_or("unknown pull node")?;
    let owner = d.nodes[index].self_group;
    if owner == 0 {
        return Err("pull node needs a component group".into());
    }
    let other_index = second
        .map(|name| {
            let j = d
                .nodes
                .iter()
                .position(|n| n.name == name)
                .ok_or("unknown yoke node")?;
            if index == j || d.nodes[j].self_group != owner {
                return Err("yoke requires two distinct nodes on one component");
            }
            Ok(j)
        })
        .transpose()?;
    let ext = Extent::of(d);
    let low = ext.wheel_low.unwrap_or(ext.lo.y).min(ext.lo.y);
    let (mut car, _) =
        ExplicitBeams::from_desc_jbeam_raycast(d, -low * Vec3::Y, Vec3::ZERO, t.settings)?;
    car.surface_contact = true;
    car.edge_contact = true;
    car.series_bar = true;
    car.finish();
    let mut attachment = if virtual_tabs {
        Some(tabs::Fixture::install(dir, &mut car, d)?)
    } else {
        None
    };
    let mut gaps = std::collections::BTreeMap::new();
    let requested = std::env::var("KIT_PULL_GAPS").unwrap_or_default();
    let find = |s: &str| {
        d.nodes
            .iter()
            .position(|n| n.name == s)
            .ok_or_else(|| format!("unknown gap endpoint {s}"))
    };
    for key in requested.split(',').filter(|k| !k.is_empty()) {
        let (a, b) = key.split_once(':').ok_or("expected node:node")?;
        let (i, j) = (find(a)?, find(b)?);
        if i == j || gaps.contains_key(key) {
            return Err(format!("invalid or repeated gap {key}"));
        }
        let initial = car.nodes[i].pos.distance(car.nodes[j].pos);
        gaps.insert(key, (i, j, vec![initial]));
    }
    let member = |i: u32| d.nodes[i as usize].self_group == owner;
    let mut links = Vec::new();
    for (i, b) in car.beams.iter().enumerate() {
        // Compression-only stops cannot retain a pulled part in tension.
        if !b.broken && b.kind != ExplicitKind::JbeamSupport && member(b.a) != member(b.b) {
            let (a, other) = if member(b.a) { (b.a, b.b) } else { (b.b, b.a) };
            links.push((i, a as usize, other as usize));
        }
    }
    if links.is_empty() {
        return Err("no live beams cross this component boundary".into());
    }
    let mut world = ExplicitBeamsWorld::new(vec![car]);
    world.enable_ledger();
    let position = |c: &ExplicitBeams| c.origin + c.nodes[index].pos;
    let start = position(&world.vehicles[0]);
    let centre = (ext.lo.x + ext.hi.x) * 0.5;
    let side = (start.x - centre).signum();
    let direction = Vec3::X * side;
    let other =
        |car: &ExplicitBeams| other_index.map_or(Vec3::ZERO, |j| car.origin + car.nodes[j].pos);
    let other_start = other(&world.vehicles[0]);
    if other_index.is_some() && (start.x - centre) * (other_start.x - centre) <= 0. {
        return Err("yoke nodes must be on the same side".into());
    }
    let mut probe = peel_side
        .map(|label| peel::Probe::new(dir, label, &world.vehicles[0], d, &links, side, start))
        .transpose()?;
    let share = if other_index.is_some() { 0.5 } else { 1. };
    let steps = (seconds / STEP).round() as usize;
    let mut alive = vec![true; links.len()];
    let mut events = Vec::new();
    let mut trace = Vec::new();
    let mut peak = 0.0f32;
    let mut work = 0.0f64;
    let mut applied = Vec3::ZERO;
    let mut other_applied = Vec3::ZERO;
    // Release the tool at the end of the stroke. Include a free tail for group
    // propagation and load redistribution. The node pass stages next step's force.
    for i in 1..=steps + (0.1 / STEP).round() as usize {
        let c = &mut world.vehicles[0];
        let before = position(c);
        let other_before = other(c);
        let fraction = (i as f32 / steps as f32).min(1.0);
        let tool = (stroke > 0.0 && i <= steps).then_some(Grab {
            node: index as u32,
            target: start + direction * (stroke * fraction),
            k: 100_000.0 * share,
            c: 100.0 * share,
        });
        c.grab = tool.filter(|_| other_index.is_none());
        if let Some(t) = &mut attachment {
            t.stage(c, i)?;
        }
        world.step();
        let c = &mut world.vehicles[0];
        if c.nodes
            .iter()
            .any(|n| !n.pos.is_finite() || !n.vel.is_finite())
        {
            return Err(format!("non-finite state on step {i}"));
        }
        for (a, b, values) in gaps.values_mut() {
            values.push(c.nodes[*a].pos.distance(c.nodes[*b].pos));
        }
        if let Some(t) = &mut attachment {
            t.observe(c)?;
        }
        let now = position(c);
        work += applied.as_dvec3().dot((now - before).as_dvec3());
        work += other_applied
            .as_dvec3()
            .dot((other(c) - other_before).as_dvec3());
        if let Some(p) = &mut probe {
            p.sample(i, c, before, applied);
        }
        let force = (applied + other_applied).length();
        peak = peak.max(force);
        let ms = i as f32 * STEP * 1000.0;
        for (j, &(bi, a, b)) in links.iter().enumerate() {
            let beam = &c.beams[bi];
            if alive[j] && beam.broken {
                alive[j] = false;
                let group = beam
                    .group
                    .unsigned_abs()
                    .checked_sub(1)
                    .and_then(|g| d.break_groups.get(g as usize));
                events.push(
                    json!({"step":i,"ms":ms,"group":group,"partNode":d.nodes[a].name,
                    "otherNode":d.nodes[b].name,"restSideM":side*(d.nodes[a].position[0]-centre),"forceN":force,"beam":bi}),
                );
            }
        }
        if i % 10 == 0 || i == steps {
            let displacement = ((now - start) + (other(c) - other_start)) * share;
            trace.push(json!({"ms":ms,"outwardM":direction.dot(displacement),
                "forceN":force,"remaining":links.len()-events.len()}));
        }
        // The ordinary grab stages itself in the node pass. A two-point
        // yoke stages both forces together for the next integration pass.
        applied = tool.map_or(Vec3::ZERO, |g| g.force(now, c.nodes[index].vel));
        other_applied = Vec3::ZERO;
        if let (Some(j), Some(main)) = (other_index, tool) {
            let g = Grab {
                node: j as u32,
                target: other_start + direction * (stroke * fraction),
                ..main
            };
            other_applied = g.force(other(c), c.nodes[j].vel);
            c.nodes[index].force += applied;
            c.nodes[j].force += other_applied;
        }
    }
    let gap_m: std::collections::BTreeMap<_, _> =
        gaps.into_iter().map(|(k, (_, _, v))| (k, v)).collect();
    let l = world.ledger.as_ref().unwrap();
    let mut result = json!({"node":node, "owner":d.node_groups[(owner-1) as usize],
        "gapM":gap_m,"strokeM":stroke, "steps":steps,"dt":STEP, "directionX":side,
        "initialLinks":links.len(),"remainingLinks":links.len()-events.len(),
        "peakPullN":peak,"pullWorkJ":work, "selfSurfaceWorkJ":l.w_self_contact,
        "contactShiftEstimateJ":l.w_contact_shift,"events":events,"trace":trace});
    if let Some(p) = probe {
        result["peel"] = p.report();
    }
    if let Some(t) = attachment {
        result["tabs"] = t.report(steps + (0.1 / STEP).round() as usize);
    }
    Ok(result)
}

fn main() -> Result<(), String> {
    let mut args: Vec<_> = std::env::args().collect();
    let tabs = args.last().is_some_and(|a| a == "--tabs");
    if tabs {
        args.pop();
    }
    let peel = args.get(2).is_some_and(|arg| arg == "--peel");
    let i = 3 + usize::from(peel);
    if !(i + 1..=i + 2).contains(&args.len()) {
        return Err(
            "kit_pull EXPORT_DIR (NODE[+NODE] | --peel l|r) STROKE_M [SECONDS] [--tabs]".into(),
        );
    }
    let label = peel.then(|| args[3].as_str());
    let node = match label {
        None => &args[2],
        Some("l") => "bpfs4l",
        Some("r") => "bpfs4r",
        _ => return Err("expected --peel l or --peel r".into()),
    };
    let stroke = args[i].parse().map_err(|_| "invalid stroke")?;
    let seconds = args
        .get(i + 1)
        .map_or(Ok(0.1), |v| v.parse().map_err(|_| "invalid duration"))?;
    println!(
        "{}",
        experiment(Path::new(&args[1]), node, stroke, seconds, label, tabs)?
    );
    Ok(())
}
