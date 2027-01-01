//! Films crashes staged after other people's videos (`engine_softbody::footage`) on the CPU reference, for
//! `tools/crash-footage/render.mjs` to draw, and says how long each took and where its energy went.
//!
//! `footage OUT [--only id,id] [--contact discrete|edge|continuous] [--surface 0|1] [--jobs 1] [--dry]`
//! OUT/<id>/ holds `mesh.bin`, `look.bin`, `frame_NNNN.bin`, `look_NNNN.bin` as `vehicle_film` writes them
//! (`FILM_LOOK=1`), and `scene.json`. 240 frames a second from just before the touch to 0.5 s after it, and
//! then 60. `--dry` simulates and measures alone. Core times are worth reading with `--jobs 1` only.
use engine_softbody::crash_reference::{Contact, CpuRunner, Extent, Template};
use engine_softbody::explicit_beams::{Beam, ExplicitBeams, ExplicitKind, StaticShape, STEP};
use engine_softbody::explicit_contact::ExplicitBeamsWorld;
use engine_softbody::explicit_debris::Pieces;
use engine_softbody::footage;
use engine_softbody_authoring::vehicle_compare::settings;
use glam::Vec3;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Instant;

mod film_out;
mod stock;

fn flag(k: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned())
}

fn shape(s: &StaticShape) -> Value {
    match *s {
        StaticShape::OrientedBox { centre, half, rotation, .. } => json!({"box": {"centre": centre.to_array(), "half": half.to_array(), "turn": rotation.to_array()}}),
        StaticShape::Cylinder { centre, radius, half_height } => json!({"cylinder": {"centre": centre.to_array(), "radius": radius, "half_height": half_height}}),
        _ => json!(null),
    }
}

fn kinetic(s: &ExplicitBeams) -> f64 {
    s.nodes.iter().map(|n| 0.5 * f64::from(n.mass) * f64::from(n.vel.length_squared())).sum()
}

/// A car's size (m) along its own length at rest: between the nodes that were foremost and rearmost.
fn ends(s: &ExplicitBeams, along: Vec3) -> (usize, usize) {
    let by = |i: &usize, j: &usize| s.nodes[*i].pos.dot(along).total_cmp(&s.nodes[*j].pos.dot(along));
    ((0..s.nodes.len()).max_by(by).unwrap(), (0..s.nodes.len()).min_by(by).unwrap())
}

fn main() -> Result<(), String> {
    let out = std::path::PathBuf::from(std::env::args().nth(1).ok_or("footage OUT")?);
    let contact = flag("--contact").unwrap_or_else(|| "discrete".into());
    let contact = Contact::from_name(&contact).ok_or("--contact discrete|edge|continuous")?;
    let surface = flag("--surface").as_deref() != Some("0");
    let only = flag("--only");
    let dry = std::env::args().any(|a| a == "--dry");
    let mut cars = BTreeMap::new();
    let load = |d: &'static str| stock::load(d).map(|l| (d, l));
    let (a, b) = std::thread::scope(|s| {
        let a = s.spawn(|| load("kit_midsize"));
        (load("kit_rally"), a.join().expect("kit_midsize"))
    });
    cars.extend([a?, b?]);
    let template = |d: &str| Template { desc: cars[d].desc.clone(), settings: settings(), zones: Default::default() };
    let mut scenes = footage::all(&|d| Extent::of(&cars[d].desc));
    scenes.retain(|s| only.as_ref().is_none_or(|o| o.split(',').any(|x| x == s.id)));
    let jobs = flag("--jobs").map_or(Ok(1), |x| x.parse::<usize>()).map_err(|e| e.to_string())?;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let film = |scene: &footage::Scene| -> Result<(), String> {
        let dir = out.join(scene.id);
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let built = scene.build(&template, contact, surface)?;
        let mut vis = Vec::new();
        for c in &scene.cars {
            let l = &cars[c.design];
            let (probe, _) = ExplicitBeams::from_desc_jbeam_raycast(&l.desc, Vec3::ZERO, Vec3::ZERO, settings())?;
            vis.push(stock::visual(l, &l.desc, &probe)?);
        }
        if !dry {
            film_out::write_mesh(&dir, &vis).map_err(|e| e.to_string())?;
            film_out::write_looks(&dir, &vis).map_err(|e| e.to_string())?;
        }
        let mut w = CpuRunner::new(&built).0;
        let (from, count) = (kinetic_all(&w.vehicles), scene.cars.len());
        let tips: Vec<_> = scene.cars.iter().zip(&w.vehicles).map(|(c, v)| ends(v, c.turn * Vec3::Z)).collect();
        let long = |v: &ExplicitBeams, t: (usize, usize)| v.nodes[t.0].pos.distance(v.nodes[t.1].pos);
        let before: Vec<f32> = w.vehicles.iter().zip(&tips).map(|(v, t)| long(v, *t)).collect();
        let at = |secs: f32| (secs / STEP).round() as u64;
        let (fast, slow) = (at(scene.touch + 0.5), at(scene.touch - 0.03));
        let (mut times, mut solid, mut shortest) = (Vec::new(), Vec::new(), before.clone());
        let (mut spent, mut worst, mut step, mut k, mut clock) = (0.0, 0.0f64, 0u64, 0usize, 0.0f32);
        while step < at(scene.secs) {
            if !dry {
                film_out::write_look(&dir, k, &w, &vis[..]).map_err(|e| e.to_string())?;
            }
            times.push(step as f32 * STEP);
            if let Some(s) = w.vehicles.get(count) {
                solid.push(s.nodes.iter().map(|n| (n.pos + s.origin).to_array()).collect::<Vec<_>>());
            }
            // 1/240 s is 8 or 9 steps.
            let every = if step >= slow && step < fast { 1.0 / 240.0 } else { 1.0 / 60.0 };
            k += 1;
            clock += every;
            let next = at(clock);
            let t = Instant::now();
            for _ in step..next {
                w.step();
            }
            let took = t.elapsed().as_secs_f64();
            spent += took;
            worst = worst.max(took * f64::from(1.0 / ((next - step) as f32 * STEP)));
            step = next;
            for ((s, v), t) in shortest.iter_mut().zip(&w.vehicles).zip(&tips) {
                *s = s.min(long(v, *t));
            }
        }
        let broken: Vec<usize> = w.vehicles.iter().map(|s| s.beams.iter().filter(|b| b.broken).count()).collect();
        let bent: Vec<usize> = w.vehicles.iter().map(|s| s.beams.iter().filter(|b| !b.broken && (b.rest - b.rest0).abs() > 1e-3).count()).collect();
        // Pieces as the page counts them, and without what cannot pull: air-drag records and supports (push only).
        let pieces = |w: &ExplicitBeamsWorld| -> Vec<[usize; 2]> {
            let count = |s: &ExplicitBeams, all: bool| {
                let holds = |b: &&Beam| all || !matches!(b.kind, ExplicitKind::JbeamAeroTri | ExplicitKind::JbeamSupport);
                let mass: Vec<f32> = s.nodes.iter().map(|n| n.mass).collect();
                Pieces::from_beams(&mass, s.beams.iter().filter(holds).map(|b| (b.a, b.b, b.broken))).mass.len()
            };
            w.vehicles.iter().map(|s| [count(s, true), count(s, false)]).collect()
        };
        let (whole, parted) = (pieces(&CpuRunner::new(&built).0), pieces(&w));
        let size: Vec<[usize; 2]> = w.vehicles.iter().map(|s| [s.nodes.len(), s.beams.len()]).collect();
        let finite = w.vehicles.iter().all(|s| s.nodes.iter().all(|n| n.pos.is_finite()));
        let crush: Vec<f32> = before.iter().zip(&shortest).map(|(a, b)| a - b).collect();
        let about = json!({
            "id": scene.id, "video": scene.video, "shows": scene.shows, "guess": scene.guess,
            "contact": contact.name(), "surface": surface, "times": times, "touch": scene.touch,
            "eye": scene.eye, "target": scene.target, "fixed": scene.fixed.iter().map(shape).collect::<Vec<_>>(),
            "solid": solid, "boxes": scene.solid.as_ref().map_or(0, |s| s.boxes.len()),
            "cars": scene.cars.iter().zip(&vis).map(|(c, v)| json!({"design": c.design, "paint": c.paint, "verts": v.positions.len()})).collect::<Vec<_>>(),
            "size": size, "broken": broken, "pieces": [whole, parted], "bent": bent, "crush_m": crush, "finite": finite,
            "kinetic_kj": [from * 1e-3, kinetic_all(&w.vehicles) * 1e-3],
            "cpu_s_per_s": spent / f64::from(scene.secs), "cpu_worst": worst,
        });
        std::fs::write(dir.join("scene.json"), about.to_string()).map_err(|e| e.to_string())?;
        println!("{:13} {} frames, nodes and beams {size:?}, broken {broken:?}, bent {bent:?}, pieces {whole:?} -> {parted:?}, shorter by {crush:.2?} m, kinetic {:.0} -> {:.0} kJ, finite {finite}; one core: {:.2} s a second, worst {worst:.2}", scene.id, times.len(), from * 1e-3, kinetic_all(&w.vehicles) * 1e-3, spent / f64::from(scene.secs));
        Ok(())
    };
    let work = || -> Result<(), String> {
        while let Some(s) = scenes.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            film(s).map_err(|e| format!("{}: {e}", s.id))?;
        }
        Ok(())
    };
    std::thread::scope(|s| {
        let all: Vec<_> = (0..jobs).map(|_| s.spawn(work)).collect();
        all.into_iter().try_for_each(|j| j.join().expect("a scene"))
    })
}

fn kinetic_all(v: &[ExplicitBeams]) -> f64 {
    v.iter().map(kinetic).sum()
}
