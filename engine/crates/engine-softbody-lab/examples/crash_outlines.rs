//! Part outlines of a crash reference scenario on the CPU reference, for comparing shapes
//! with the reference footage (`engine_softbody::crash_reference::outline`,
//! `engine/tools/crash-reference/outlines.py`).
//!
//! `crash_outlines -- ID [--contact edge] [--size 1280x720] [--out DIR] [--no-render] [--cameras FILE] [--params design=FILE] [--set key=value ...] [--reverse MS]`
//!
//! Runs scenario ID (run 0, nominal) to each of its moments (ms after first contact, at the
//! exact solver step the web recorder stops on) and writes `DIR/outlines.json`: per moment,
//! per body, per part group its outline as each scenario camera sees it (pixels, the page's
//! projection) and as the ghost (its rest shape carried rigidly with the cabin and rear),
//! the hood's centreline, the wheels (centre and radius), and the same in the car's own
//! side frame (x along the car, y up, metres, origin at the rear axle on the ground).
//! Unless `--no-render`, also `DIR/<moment>-<camera>.png`: the collision surface drawn
//! from the same camera (flat shaded, each part group its colour), so the outlines line
//! up with a still exactly. Default DIR: `out/crash-reference/outlines/<ID>-<contact>`.
//! `--cameras FILE` adds explicit cameras (a JSON list of `outline::FreeCamera` with an
//! optional `width` and `height` of the image they apply to): each is projected and
//! rendered like a scenario camera, under its own name.
//! `--reverse MS`: every vehicle in full reverse from then on (ms after first contact), to see whether wrecks part.
//! The census of a design's parts: `crash_outlines -- --census sedan`.

use engine_softbody::crash_reference::outline::{self, BodyParts, View};
use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter, Runner, DT};
use glam::Vec3;
use serde_json::{json, Value};

/// Each group's colour in the rendered still.
fn colour(group: &str) -> [f32; 3] {
    match group {
        "hood" => [0.95, 0.55, 0.10],
        "fender_l" | "fender_r" => [0.20, 0.70, 0.95],
        "bumper_f" | "bumper_r" => [0.85, 0.25, 0.85],
        "door_fl" | "door_fr" => [0.35, 0.85, 0.35],
        "door_rl" | "door_rr" => [0.20, 0.55, 0.30],
        "trunk" => [0.80, 0.80, 0.25],
        "roof" => [0.70, 0.70, 0.95],
        "greenhouse" => [0.55, 0.55, 0.75],
        "sill_l" | "sill_r" => [0.95, 0.30, 0.30],
        _ => [0.62, 0.62, 0.62],
    }
}

fn srgb(x: f32) -> u8 {
    (x.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8
}

/// Z-buffered flat-shaded triangles (world corners, linear colour) from `v`.
fn raster(v: &View, tris: &[([Vec3; 3], [f32; 3])]) -> Vec<[u8; 3]> {
    let (w, h) = (v.width as usize, v.height as usize);
    let mut zb = vec![f32::MAX; w * h];
    let mut img: Vec<[u8; 3]> = (0..w * h)
        .map(|k| {
            let c = 0.05 + 0.06 * (1.0 - (k / w) as f32 / h as f32);
            [srgb(c * 0.7), srgb(c * 0.8), srgb(c * 1.1)]
        })
        .collect();
    let light = Vec3::new(0.4, 0.8, 0.45).normalize();
    for (p, col) in tris {
        let Some(s) = p
            .iter()
            .map(|&q| v.project(q).map(|x| (x, v.depth(q))))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let area = (s[1].0[0] - s[0].0[0]) * (s[2].0[1] - s[0].0[1])
            - (s[2].0[0] - s[0].0[0]) * (s[1].0[1] - s[0].0[1]);
        if area.abs() < 1e-9 {
            continue;
        }
        let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
        let shade = 0.3 + 0.7 * n.dot(light).abs();
        let c = [
            srgb(col[0] * shade),
            srgb(col[1] * shade),
            srgb(col[2] * shade),
        ];
        let x0 = s.iter().map(|q| q.0[0]).fold(f32::MAX, f32::min).max(0.0) as usize;
        let x1 = s
            .iter()
            .map(|q| q.0[0])
            .fold(f32::MIN, f32::max)
            .min(w as f32 - 1.0);
        let y0 = s.iter().map(|q| q.0[1]).fold(f32::MAX, f32::min).max(0.0) as usize;
        let y1 = s
            .iter()
            .map(|q| q.0[1])
            .fold(f32::MIN, f32::max)
            .min(h as f32 - 1.0);
        if x1 < 0.0 || y1 < 0.0 {
            continue;
        }
        for y in y0..=y1 as usize {
            for x in x0..=x1 as usize {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let e = |a: usize, b: usize| {
                    ((s[a].0[0] - px) * (s[b].0[1] - py) - (s[b].0[0] - px) * (s[a].0[1] - py))
                        / area
                };
                let (w0, w1) = (e(1, 2), e(2, 0));
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let d = 1.0 / (w0 / s[0].1 + w1 / s[1].1 + w2 / s[2].1);
                let k = y * w + x;
                if d < zb[k] {
                    zb[k] = d;
                    img[k] = c;
                }
            }
        }
    }
    img
}

fn write_png(img: &[[u8; 3]], w: usize, h: usize, path: &str) -> Result<(), String> {
    let f = std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?;
    let mut e = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    e.write_header()
        .and_then(|mut wr| wr.write_image_data(&img.concat()))
        .map_err(|e| e.to_string())
}

/// A box's 12 triangles (centre, half extents).
fn box_tris(c: Vec3, h: Vec3) -> Vec<[Vec3; 3]> {
    let k = |i: u32| {
        c + h * Vec3::new(
            if i & 1 == 1 { 1.0 } else { -1.0 },
            if i & 2 == 2 { 1.0 } else { -1.0 },
            if i & 4 == 4 { 1.0 } else { -1.0 },
        )
    };
    let faces = [
        [0, 1, 3, 2],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [0, 2, 6, 4],
        [1, 3, 7, 5],
    ];
    faces
        .iter()
        .flat_map(|f| [[k(f[0]), k(f[1]), k(f[2])], [k(f[0]), k(f[2]), k(f[3])]])
        .collect()
}

fn census(design: &str) -> Result<(), String> {
    let t = engine_softbody_authoring::crash_templates::template(design)?;
    let rest: Vec<Vec3> = t
        .desc
        .nodes
        .iter()
        .map(|n| Vec3::from(n.position))
        .collect();
    let tris: Vec<[u32; 3]> = t
        .desc
        .triangles
        .iter()
        .filter(|x| x.collision)
        .map(|x| x.nodes)
        .collect();
    let p = outline::groups(&t, &rest, &tris);
    println!(
        "{design}: {} nodes, {} collision triangles",
        rest.len(),
        tris.len()
    );
    for g in &p.groups {
        println!(
            "  {:12} {:4} nodes, {} chains ({})",
            g.name,
            g.nodes.len(),
            g.chains.len(),
            if g.boundary { "boundary" } else { "hull" }
        );
    }
    println!(
        "  hood centreline rows {}: {:?}",
        p.hood_centreline.len(),
        p.hood_centreline
            .iter()
            .map(|r| r
                .iter()
                .map(|&i| t.desc.nodes[i].name.clone())
                .collect::<Vec<_>>())
            .collect::<Vec<_>>()
    );
    println!(
        "  wheels {:?}",
        p.wheels
            .iter()
            .map(|w| (&w.name, w.radius))
            .collect::<Vec<_>>()
    );
    println!("  rigid fit over {} nodes", p.rigid.len());
    Ok(())
}

/// The step from which `--reverse MS` holds, `impact` being the step of first contact.
fn reverse_at(ms: Option<String>, impact: i64) -> Result<Option<u32>, String> {
    let ms = ms.map(|x| x.parse::<f64>().map_err(|e| format!("--reverse: {e}"))).transpose()?;
    Ok(ms.map(|ms| (impact + (ms * 2.0).round() as i64).max(0) as u32))
}

/// Puts every vehicle in full reverse once `back` lies before `step`; the step the run is at then.
fn reverse_from(runner: &mut CpuRunner, back: &mut Option<u32>, at: u32, step: u32) -> Result<u32, String> {
    let Some(from) = back.take_if(|from| *from < step) else { return Ok(at) };
    runner.frame(from.saturating_sub(at))?;
    for v in &mut runner.0.vehicles {
        v.set_drive_input(engine_softbody::explicit_drive::DriveInput { forward: -1.0, ..Default::default() });
    }
    Ok(at.max(from))
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let flag = |k: &str| {
        a.iter()
            .position(|x| x == k)
            .and_then(|i| a.get(i + 1))
            .cloned()
    };
    if let Some(d) = flag("--census") {
        return census(&d);
    }
    let usage = "usage: crash_outlines ID|--scenario FILE.json [--contact edge] [--size 1280x720] [--out DIR] [--no-render] [--cameras FILE]";
    // `--scenario FILE`: a data scenario (`crash_reference::ScenarioDesc`), as `crash_ref` takes it.
    let s = match flag("--scenario") {
        Some(file) => {
            let text = std::fs::read_to_string(&file).map_err(|e| format!("{file}: {e}"))?;
            let d: cr::ScenarioDesc = serde_json::from_str(&text).map_err(|e| format!("{file}: {e}"))?;
            d.check()?;
            d.scenario()
        }
        None => {
            let id = a.first().filter(|x| !x.starts_with("--")).ok_or(usage)?;
            cr::get(id).ok_or(format!("no scenario {id}"))?
        }
    };
    // `--set key=value` (repeatable): the scenario's own parameters, as `crash_ref` takes
    // them (`--set car=local:camry/car.pc --set speed=80`, with RUBBLE_LOCAL_MODS).
    let sets: Vec<(String, String)> = a.windows(2).filter(|w| w[0] == "--set").filter_map(|w| w[1].split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect();
    let mut s = if sets.is_empty() {
        s
    } else {
        let (f, base) = s.family().ok_or_else(|| format!("{} has no family", s.id))?;
        s.with_values(&f.parse_onto(base, &sets)?)?
    };
    // `--moments 0,20,40`: these moments (ms after first contact, named `tN`) in place of the
    // scenario's, for time histories of positions with `--positions`.
    if let Some(list) = flag("--moments") {
        s.moments = list.split(',').map(|x| x.trim().parse::<f32>().map(|t| cr::Moment { name: format!("t{t}"), after_impact_ms: t })).collect::<Result<_, _>>().map_err(|e| format!("--moments: {e}"))?;
    }
    let contact = flag("--contact").map_or(Ok(Contact::Edge), |x| {
        Contact::from_name(&x).ok_or(format!("no contact setting {x}"))
    })?;
    let size = flag("--size").unwrap_or("1280x720".into());
    let (w, h) = size
        .split_once('x')
        .and_then(|(w, h)| Some((w.parse::<usize>().ok()?, h.parse::<usize>().ok()?)))
        .ok_or("--size WxH")?;
    let out = flag("--out").unwrap_or(format!(
        "out/crash-reference/outlines/{}-{}",
        s.id,
        contact.name()
    ));
    let render = !a.iter().any(|x| x == "--no-render");
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let params = flag("--params").map_or(Ok(Vec::new()), |v| engine_softbody_authoring::crash_templates::params_from_list(&v))?;
    let templates = engine_softbody_authoring::crash_templates::templates_for_with(&s, &params)?;
    let built = s.build(&templates, Jitter::run(0), contact)?;
    let mut runner = CpuRunner::new(&built);
    // Per body: its groups and start state (`outline::BodyParts`, as the Reference Studio
    // computes them from a recording).
    let bodies: Vec<BodyParts> = built
        .layout
        .bodies
        .iter()
        .zip(&built.fleet)
        .map(|(b, f)| BodyParts::new(b, f, &templates[&b.design]))
        .collect();
    // The scenario's cameras, then any explicit ones (--cameras FILE: a JSON list of
    // { name, eye, target, up?, fov_y_deg?, width?, height? } in the scenario's world frame,
    // a reference image's own camera set in the Reference Studio).
    let mut views: Vec<(String, View)> = s
        .cameras
        .iter()
        .map(|c| (c.name.to_string(), View::new(c, w as f32, h as f32)))
        .collect();
    let mut extra = Vec::new();
    if let Some(file) = flag("--cameras") {
        let text = std::fs::read_to_string(&file).map_err(|e| format!("{file}: {e}"))?;
        let list: Vec<Value> = serde_json::from_str(&text).map_err(|e| format!("{file}: {e}"))?;
        for c in list {
            let fc: outline::FreeCamera =
                serde_json::from_value(c.clone()).map_err(|e| format!("{file}: {e}"))?;
            let cw = c["width"].as_f64().unwrap_or(w as f64) as f32;
            let ch = c["height"].as_f64().unwrap_or(h as f64) as f32;
            if views.iter().any(|(n, _)| *n == fc.name) {
                return Err(format!("{file}: camera {} is already a scenario camera", fc.name));
            }
            views.push((fc.name.clone(), View::look(&fc, cw, ch)));
            extra.push(json!({ "camera": fc, "width": cw, "height": ch }));
        }
    }
    let impact = (built.layout.impact_s / DT).round() as i64;
    let mut moments: Vec<(&cr::Moment, u32)> = s
        .moments
        .iter()
        .map(|m| {
            (
                m,
                (impact + (m.after_impact_ms * 2.0).round() as i64).max(0) as u32,
            )
        })
        .collect();
    moments.sort_by_key(|m| m.1);
    let (mut at, mut back) = (0u32, reverse_at(flag("--reverse"), impact)?);
    let mut out_moments = Vec::new();
    for (m, step) in moments {
        at = reverse_from(&mut runner, &mut back, at, step)?;
        if step > at {
            runner.frame(step - at)?;
            at = step;
        }
        let sample = runner.sample()?;
        let mut jb = Vec::new();
        let mut render_tris: Vec<([Vec3; 3], [f32; 3])> = built
            .layout
            .boxes
            .iter()
            .flat_map(|&(c, hh)| box_tris(c, hh))
            .map(|t| (t, [0.32, 0.34, 0.40]))
            .collect();
        for (k, bp) in bodies.iter().enumerate() {
            let now = &sample.pos[k];
            let parts = &bp.parts;
            jb.push(bp.outlines(now, &views));
            // The still: every collision triangle, coloured by its group.
            let f = &built.fleet[k];
            let mut owner = vec![""; now.len()];
            for g in &parts.groups {
                for &i in &g.nodes {
                    // (the roof over the greenhouse it is part of)
                    if owner[i].is_empty() || owner[i] == "greenhouse" {
                        owner[i] = g.name.as_str();
                    }
                }
            }
            for (t, x) in f.triangles.iter().enumerate() {
                if f.tri_anti_only(t) {
                    continue;
                }
                let ids = x.nodes.map(|i| i as usize);
                let grp = if ids.iter().all(|&i| owner[i] == owner[ids[0]]) {
                    owner[ids[0]]
                } else {
                    ""
                };
                render_tris.push((ids.map(|i| now[i]), colour(grp)));
            }
        }
        if render {
            for (c, v) in &views {
                let path = format!("{out}/{}-{c}.png", m.name);
                write_png(&raster(v, &render_tris), v.width as usize, v.height as usize, &path)?;
            }
        }
        eprintln!("  {} ({} ms, step {step})", m.name, m.after_impact_ms);
        let mut mo = json!({ "name": m.name, "after_impact_ms": m.after_impact_ms, "step": step, "t": step as f32 * DT, "bodies": jb });
        // (--positions: every body's node positions in the world frame, for gauges of one's own)
        if a.iter().any(|x| x == "--positions") {
            mo["positions"] = json!(sample.pos.iter().map(|b| b.iter().map(|p| [p.x, p.y, p.z]).collect::<Vec<_>>()).collect::<Vec<_>>());
        }
        out_moments.push(mo);
    }
    let mut doc = json!({
        "scenario": s.id, "title": s.title, "contact": contact.name(), "run": 0,
        "projection": { "width": w, "height": h, "fov_y_deg": outline::FOV_Y_DEG, "up": "+Y", "pixels": "x right, y down, from the top-left corner" },
        "car_frame": "x along the car's current heading (horizontal, its rear's turn), y up, metres; origin the rear axle's centre on the ground (y = 0)",
        "ghost": "rest shape carried rigidly with the cabin and rear (mass-weighted robust fit over cabin and rear section nodes)",
        "cameras": s.cameras, "explicit_cameras": extra, "moments": out_moments,
    });
    // (--positions: each body's node names, in the order of its positions: the spawned
    // design's, which is not the reduced car's `coarse.json` order)
    if a.iter().any(|x| x == "--positions") {
        doc["node_names"] = json!(built.layout.bodies.iter().map(|b| templates[&b.design].desc.nodes.iter().map(|n| n.name.as_str()).collect::<Vec<_>>()).collect::<Vec<_>>());
        // the static boxes (centre, half extents) and each body's collision triangles with their group, to draw the positions
        doc["boxes"] = json!(built.layout.boxes.iter().map(|(c, hh)| [[c.x, c.y, c.z], [hh.x, hh.y, hh.z]]).collect::<Vec<_>>());
        doc["triangles"] = json!(bodies
            .iter()
            .zip(&built.fleet)
            .map(|(bp, f)| {
                let mut owner = vec![""; f.nodes.len()];
                for g in &bp.parts.groups {
                    for &i in &g.nodes {
                        if owner[i].is_empty() || owner[i] == "greenhouse" {
                            owner[i] = g.name.as_str();
                        }
                    }
                }
                (0..f.triangles.len()).filter(|t| !f.tri_anti_only(*t)).map(|t| f.triangles[t].nodes.map(|i| i as usize)).map(|ids| json!([ids[0], ids[1], ids[2], if ids.iter().all(|&i| owner[i] == owner[ids[0]]) { owner[ids[0]] } else { "" }])).collect::<Vec<_>>()
            })
            .collect::<Vec<_>>());
    }
    let path = format!("{out}/outlines.json");
    std::fs::write(
        &path,
        serde_json::to_string(&doc).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    println!("{path}");
    Ok(())
}
