//! Presses a vehicle flat, slowly (`engine_softbody::press`), and says what it took:
//! `vehicle_press DESIGN [top|nose|side] [to=0.25] [speed=2] [lines=20] [out=FILE] [why]`
//!
//! A line each time the gap has closed by a twentieth of the car: the gap, the force, the work done and
//! the deepest node past a plate. `to` is the gap at the end as a share of the car's size, `out` gets
//! the nodes' places at each line (as `crash_outlines --positions` writes them), `why` names the links
//! that carry the most.
use engine_softbody::explicit_beams::STEP;
use engine_softbody::press::{Press, Way};
use serde_json::json;

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let design = a.first().ok_or("vehicle_press DESIGN [top|nose|side] [to=0.25] [speed=2] [out=FILE]")?;
    let val = |k: &str| a.iter().find_map(|x| x.strip_prefix(k)?.strip_prefix('='));
    let num = |k: &str, d: f32| val(k).map_or(Ok(d), |v| v.parse().map_err(|e| format!("{k}: {e}")));
    let way = match a.get(1).map(String::as_str) {
        Some("nose") => Way::Nose,
        Some("side") => Way::Side,
        _ => Way::Top,
    };
    let (to, speed) = (num("to", 0.25)?, num("speed", 2.0)?);
    let t = engine_softbody_authoring::crash_templates::template(design)?;
    let mut p = Press::new(&t, way, speed)?;
    let steps = (p.size / num("lines", 20.0)? / speed / STEP).round() as usize;
    let mut moments = Vec::new();
    let mut shove: Vec<f32> = vec![0.0; t.desc.nodes.len()];
    let mut k = 0;
    loop {
        let car = &p.world.vehicles[0];
        assert!(car.nodes.iter().all(|n| n.pos.is_finite()), "the car's state is not finite");
        let broken = car.beams.iter().filter(|b| b.broken).count();
        println!("gap {:.3} m ({:3.0} %)  {:7.0} kN  {:6.0} kJ  {:6.1} mm past, {broken} links broken, {} crossings", p.gap(), 100.0 * p.gap() / p.size, p.force * 1e-3, p.work * 1e-3, p.past() * 1e3, p.world.mesh_crossings());
        if a.iter().any(|x| x == "why") {
            let mut load: Vec<_> = car.beams.iter().filter(|b| !b.broken).map(|b| (b.force, b)).collect();
            load.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
            for (f, b) in &load[..8] {
                let n = |i: u32| (&t.desc.nodes[i as usize].name, (car.nodes[i as usize].pos + car.origin).to_array());
                println!("    {:9.0} kN {:?} {:?} rest {:.3} of {:.3}, {:.3} long, gives {:.0} kN", f * 1e-3, n(b.a), n(b.b), b.rest, b.rest0, car.nodes[b.a as usize].pos.distance(car.nodes[b.b as usize].pos), b.gate * 1e-3);
            }
            // what each part puts on the two plates, by the nodes that touch one
            let mut on: std::collections::BTreeMap<&str, [f32; 2]> = Default::default();
            for (i, n) in car.nodes.iter().enumerate() {
                let far = (n.pos + car.origin)[way.axis()] - p.face;
                let plate = [far, p.gap() - far].iter().position(|d| *d < 2.0e-3);
                let part = t.desc.parts.iter().find(|x| x.nodes.contains(&(i as u32))).map_or("other", |x| x.name.as_str());
                if let Some(k) = plate {
                    on.entry(part).or_default()[k] += shove[i] * 1e-3;
                }
            }
            let mut on: Vec<_> = on.into_iter().collect();
            on.sort_by(|a, b| b.1[1].total_cmp(&a.1[1]));
            for (part, [still, moving]) in on.iter().filter(|x| x.1[0].max(x.1[1]) > 20.0) {
                println!("    {part}: {still:.0} kN on the still plate, {moving:.0} on the moving one");
            }
            // what presses on each node that is no link: its change of speed less its links' and its weight
            let mut push: Vec<(f32, usize)> = shove.iter().copied().enumerate().map(|(i, f)| (f, i)).collect();
            push.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (f, i) in &push[..12] {
                println!("    {:9.0} kN by contact on {} {:?}", f * 1e-3, t.desc.nodes[*i].name, (car.nodes[*i].pos + car.origin).to_array());
            }
        }
        let at = |v: usize| p.world.vehicles[v].nodes.iter().map(|n| (n.pos + p.world.vehicles[v].origin).to_array()).collect::<Vec<_>>();
        moments.push(json!({ "name": format!("p{k:02}"), "after_impact_ms": k as f32 * steps as f32 * 0.5, "gap": p.gap(), "force": p.force, "work": p.work, "positions": [at(0)] }));
        if p.gap() <= to * p.size {
            break;
        }
        p.run(steps - 1);
        let before = p.world.vehicles[0].clone();
        p.run(1);
        let after = &p.world.vehicles[0];
        shove = (0..before.nodes.len()).map(|i| ((after.nodes[i].vel - before.nodes[i].vel) * before.nodes[i].mass / STEP - before.nodes[i].force).length()).collect();
        k += 1;
    }
    if let Some(f) = val("out") {
        let names: Vec<&str> = t.desc.nodes.iter().map(|n| n.name.as_str()).collect();
        let car = &p.world.vehicles[0];
        let tris: Vec<_> = (0..car.triangles.len()).filter(|&i| !car.tri_anti_only(i)).map(|i| car.triangles[i].nodes).map(|n| json!([n[0], n[1], n[2], ""])).collect();
        std::fs::write(f, json!({ "moments": moments, "node_names": [names], "triangles": [tris], "boxes": [] }).to_string()).map_err(|e| format!("{f}: {e}"))?;
    }
    Ok(())
}
