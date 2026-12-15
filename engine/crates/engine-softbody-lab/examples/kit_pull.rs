//! One-sided component pull on a free vehicle. No constraints or forced breaks.
//! Uses an exported kit folder so a force sweep need not regenerate the car.
//! cargo run --profile fast -p engine-softbody-lab --example kit_pull -- out/rig bpf3l 0.5
//! Distance in metres, optional duration in seconds (default 0.1). Zero is an
//! unforced control. Test fixture parameters are not physical fastener ratings.
use engine_softbody::{
    crash_reference::Extent,
    explicit_beams::{ExplicitBeams, ExplicitKind, Grab, STEP},
    explicit_contact::ExplicitBeamsWorld,
};
use engine_softbody_authoring::crash_templates::template_from_files;
use glam::Vec3;
use serde_json::json;
use std::{fs, path::Path};

fn run(dir: &Path, node: &str, stroke: f32, seconds: f32) -> Result<serde_json::Value, String> {
    if !(0.0..=5.0).contains(&stroke) || !(0.01..=2.0).contains(&seconds) {
        return Err("expected 0–5 m and 0.01–2 s".into());
    }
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
    let t = template_from_files("pull", &files)?;
    let d = &t.desc;
    let index = d
        .nodes
        .iter()
        .position(|n| n.name == node)
        .ok_or("unknown pull node")?;
    let owner = d.nodes[index].self_group;
    if owner == 0 {
        return Err("pull node needs a component group".into());
    }
    let ext = Extent::of(d);
    let low = ext.wheel_low.unwrap_or(ext.lo.y).min(ext.lo.y);
    let (mut car, _) =
        ExplicitBeams::from_desc_jbeam_raycast(d, -low * Vec3::Y, Vec3::ZERO, t.settings)?;
    car.surface_contact = true;
    car.edge_contact = true;
    car.series_bar = true;
    car.finish();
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
    let dir = Vec3::X * side;
    let steps = (seconds / STEP).round() as usize;
    let mut alive = vec![true; links.len()];
    let mut events = Vec::new();
    let mut trace = Vec::new();
    let mut peak = 0.0f32;
    let mut work = 0.0f64;
    let mut applied = Vec3::ZERO;
    // Release the tool at the end of the stroke. Include a free tail for group
    // propagation and load redistribution. The node pass stages next step's force.
    for i in 1..=steps + (0.1 / STEP).round() as usize {
        let c = &mut world.vehicles[0];
        let before = position(c);
        let fraction = (i as f32 / steps as f32).min(1.0);
        c.grab = (stroke > 0.0 && i <= steps).then_some(Grab {
            node: index as u32,
            target: start + dir * (stroke * fraction),
            k: 100_000.0,
            c: 100.0,
        });
        world.step();
        let c = &world.vehicles[0];
        if c.nodes
            .iter()
            .any(|n| !n.pos.is_finite() || !n.vel.is_finite())
        {
            return Err(format!("non-finite state on step {i}"));
        }
        let now = position(c);
        work += applied.as_dvec3().dot((now - before).as_dvec3());
        peak = peak.max(applied.length());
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
                    "otherNode":d.nodes[b].name,"restSideM":side*(d.nodes[a].position[0]-centre),"forceN":applied.length(),"beam":bi}),
                );
            }
        }
        if i % 10 == 0 || i == steps {
            trace.push(json!({"ms":ms,"outwardM":dir.dot(now-start),
                "forceN":applied.length(),"remaining":links.len()-events.len()}));
        }
        applied = c
            .grab
            .map_or(Vec3::ZERO, |g| g.force(now, c.nodes[index].vel));
    }
    let l = world.ledger.as_ref().unwrap();
    Ok(
        json!({"node":node, "owner":d.node_groups[(owner-1) as usize],
        "strokeM":stroke, "steps":steps,"dt":STEP, "directionX":side,
        "initialLinks":links.len(),"remainingLinks":links.len()-events.len(),
        "peakPullN":peak,"pullWorkJ":work, "selfSurfaceWorkJ":l.w_self_contact,
        "contactShiftEstimateJ":l.w_contact_shift,"events":events,"trace":trace}),
    )
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    if !(4..=5).contains(&args.len()) {
        return Err("kit_pull EXPORT_DIR NODE STROKE_M [SECONDS]".into());
    }
    let stroke = args[3].parse().map_err(|_| "invalid stroke")?;
    let seconds = args
        .get(4)
        .map_or(Ok(0.1), |v| v.parse().map_err(|_| "invalid duration"))?;
    println!("{}", run(Path::new(&args[1]), &args[2], stroke, seconds)?);
    Ok(())
}
