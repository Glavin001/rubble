//! What a crash leaves of the sheet that tears, and what goes through it:
//! `torn_faces --scenario FILE.json [--seconds 1.3]`, as `crash_outlines` takes it. CPU reference,
//! continuous contact.
//!
//! Every collision face is counted by how many of its three sides still hold (3: torn off by a
//! break group alone), with its area as built. Then the strips of one car's sheet (a side beam that
//! still holds) that lie across the other car's faces, by the same count, whether contact still sees
//! the face or not: metal through metal that is drawn, which the crossing check of live faces misses.
use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter};
use engine_softbody::explicit_beams::ExplicitBeams;
use engine_softbody_authoring::crash_templates::templates_for_with;
use glam::Vec3;
use std::collections::BTreeSet;

/// Sides of face `t` that still hold (one with no beam of its own counts as held).
fn held(v: &ExplicitBeams, t: usize) -> usize {
    let Some(l) = v.tri_breaks.get(t) else {
        return 3;
    };
    l[..3]
        .iter()
        .filter(|&&k| v.beams.get(k as usize).is_none_or(|b| !b.broken))
        .count()
}

/// The strips of `v`'s sheet: the sides of its faces that hold and whose beam is whole.
fn strips(v: &ExplicitBeams) -> BTreeSet<[u32; 2]> {
    let mut s = BTreeSet::new();
    for (t, tri) in v.triangles.iter().enumerate() {
        let l = v.tri_breaks.get(t).copied().unwrap_or([u32::MAX; 4]);
        for k in 0..3 {
            if v.beams.get(l[k] as usize).is_some_and(|b| !b.broken) {
                let (a, b) = (tri.nodes[k], tri.nodes[(k + 1) % 3]);
                s.insert([a.min(b), a.max(b)]);
            }
        }
    }
    s
}

/// How far the nearer end of `p`-`q` is behind the face it goes through, if it does.
fn through(p: Vec3, q: Vec3, [a, b, c]: [Vec3; 3]) -> Option<f32> {
    let (e, f, d) = (b - a, c - a, q - p);
    let h = d.cross(f);
    let det = e.dot(h);
    if det.abs() < 1e-12 {
        return None;
    }
    let s = p - a;
    let (u, w) = (s.dot(h) / det, s.cross(e));
    let (v, t) = (d.dot(w) / det, f.dot(w) / det);
    let n = e.cross(f).normalize_or_zero();
    (u > 1e-6 && v > 1e-6 && u + v < 1.0 - 1e-6 && t > 1e-6 && t < 1.0 - 1e-6)
        .then(|| s.dot(n).abs().min((q - a).dot(n).abs()))
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let flag = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1));
    let file = flag("--scenario").ok_or("torn_faces --scenario FILE.json [--seconds 1.3]")?;
    let seconds =
        flag("--seconds").map_or(Ok(1.3), |x| x.parse::<f64>().map_err(|e| e.to_string()))?;
    let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let d: cr::ScenarioDesc = serde_json::from_str(&text).map_err(|e| format!("{file}: {e}"))?;
    d.check()?;
    let s = d.scenario();
    let built = s.build(
        &templates_for_with(&s, &[])?,
        Jitter::run(0),
        Contact::Continuous,
    )?;
    let mut w = CpuRunner::new(&built).0;
    let rest: Vec<Vec<f32>> = (w.vehicles.iter())
        .map(|v| {
            let p = |i: u32| v.nodes[i as usize].pos;
            v.triangles
                .iter()
                .map(|t| {
                    0.5 * (p(t.nodes[1]) - p(t.nodes[0]))
                        .cross(p(t.nodes[2]) - p(t.nodes[0]))
                        .length()
                })
                .collect()
        })
        .collect();
    // By sides held (0 to 3) for torn faces, then the faces that still collide.
    let mut looks = [0u32; 5];
    let mut most = [(0u32, 0.0f32); 5];
    let mut last = [(0u32, 0.0f32); 5];
    let steps = (seconds * 2000.0) as u32;
    for k in 1..=steps {
        w.frame(1);
        if k % 4 != 0 && k != steps {
            continue;
        }
        let x: Vec<Vec<Vec3>> = w
            .vehicles
            .iter()
            .map(|v| v.nodes.iter().map(|n| v.origin + n.pos).collect())
            .collect();
        let mut now = [(0u32, 0.0f32); 5];
        for (i, v) in w.vehicles.iter().enumerate() {
            for (j, o) in w.vehicles.iter().enumerate().filter(|&(j, _)| j != i) {
                let strips = strips(o);
                for (t, tri) in v
                    .triangles
                    .iter()
                    .enumerate()
                    .filter(|&(t, _)| !v.tri_anti_only(t))
                {
                    let c = tri.nodes.map(|n| x[i][n as usize]);
                    let (lo, hi) = (c[0].min(c[1]).min(c[2]), c[0].max(c[1]).max(c[2]));
                    let b = if v.tri_torn(t) { held(v, t) } else { 4 };
                    for e in &strips {
                        let (p, q) = (x[j][e[0] as usize], x[j][e[1] as usize]);
                        if p.min(q).cmple(hi).all() && p.max(q).cmpge(lo).all() {
                            if let Some(d) = through(p, q, c) {
                                now[b] = (now[b].0 + 1, now[b].1.max(d));
                            }
                        }
                    }
                }
            }
        }
        for b in 0..5 {
            looks[b] += u32::from(now[b].0 > 0);
            most[b] = (most[b].0.max(now[b].0), most[b].1.max(now[b].1));
        }
        last = now;
    }
    let mut left = [(0u32, 0.0f32); 5];
    for (v, r) in w.vehicles.iter().zip(&rest) {
        for (t, &area) in r.iter().enumerate().filter(|&(t, _)| !v.tri_anti_only(t)) {
            let b = if v.tri_torn(t) { held(v, t) } else { 4 };
            left[b] = (left[b].0 + 1, left[b].1 + area);
        }
    }
    println!("faces                       at the end        strips of the other car through them");
    for b in (0..5).rev() {
        let name = [
            "torn, no side holds",
            "torn, one side holds",
            "torn, two sides hold",
            "torn by its group alone",
            "still collide",
        ][b];
        println!(
            "{name:25} {:4} of {:5.2} m²   {:4} looks, at most {:3}, {:5.1} cm deep; at the end {:3}, {:5.1} cm",
            left[b].0, left[b].1, looks[b], most[b].0, 1e2 * most[b].1, last[b].0, 1e2 * last[b].1
        );
    }
    Ok(())
}
