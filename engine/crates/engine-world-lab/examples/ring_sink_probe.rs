//! Why the ring sinks (measurement only): the drive's ring (`drive_ring`, no car, no ball)
//! stepped from rest. Each step: the rigid step's GPU ms, awake bodies and contacts (CSV).
//! At samples (and at the end) every brick is read back: how many move at or above the
//! sleep speed, and per course (bottom 0) the drop, the outward and along-ring shift, the
//! tilt, and each interface's depth (the brick below's top face to this brick's bottom face
//! along the lower brick's up axis; course 0: the ground) against the load above it.
//!
//! cargo run --release -p engine-world-lab --example ring_sink_probe
//! (one at a time on a quiet GPU; under `perl -e 'alarm 600; exec @ARGV'`).
//! Environment: RS_SECS (3), RS_SLEEP (sleep time s, 0.5 = the page's; 0 = no sleep),
//! RS_REST=1 (lay the ring at the solver's resting depth: `RingSpec::resting`),
//! RS_ITERS, RS_FLAGS_OR (bits added to solver.flags; 32 = FLAG_CONTACT_GAP), RS_RADIUS,
//! RS_COURSES, RS_TIER, RS_ROWS (the ring's layout), RS_TAG (out/ring-sink/TAG.csv).

use rubble::brick_ring_drive::{brick_ring_drive, drive_ring, ring_coupling, RingSpec, GROUND};
use rubble::*;
use std::io::Write as _;

fn env_f(k: &str, d: f32) -> f32 {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

const SLEEPING: u32 = 4;

/// Per brick in `RingSpec::bricks`' order: (course, radial row, arc angle, radius).
fn layout(ring: &RingSpec) -> Vec<(u32, u32, f32, f32)> {
    let mut out = Vec::new();
    for c in 0..ring.courses {
        let depth = ring.rows.saturating_sub(c / ring.tier.max(1)).max(1);
        for j in 0..depth {
            let r = ring.radius + 0.25 + 0.52 * j as f32;
            let n = ((2.0 * std::f32::consts::PI * (r - 0.25)) / 1.02)
                .floor()
                .max(1.0) as u32;
            for i in 0..n {
                let a = ((i as f32 + if c % 2 == 1 { 0.5 } else { 0.0 }) / n as f32)
                    * std::f32::consts::TAU;
                out.push((c, j, a, r));
            }
        }
    }
    out
}

/// Each brick's resting supports: the bricks of the course below in its row that overlap
/// it along the arc.
fn below(l: &[(u32, u32, f32, f32)]) -> Vec<Vec<u32>> {
    let mut by: std::collections::HashMap<(u32, u32), Vec<u32>> = Default::default();
    for (i, b) in l.iter().enumerate() {
        by.entry((b.0, b.1)).or_default().push(i as u32);
    }
    l.iter()
        .map(|b| {
            if b.0 == 0 {
                return Vec::new();
            }
            by.get(&(b.0 - 1, b.1))
                .map(|v| {
                    v.iter()
                        .copied()
                        .filter(|&k| {
                            let mut d = (l[k as usize].2 - b.2).abs();
                            d = d.min(std::f32::consts::TAU - d);
                            d * b.3 < 0.999
                        })
                        .collect()
                })
                .unwrap_or_default()
        })
        .collect()
}

fn pct(v: &mut [f32], p: f32) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    v.sort_by(f32::total_cmp);
    v[((v.len() - 1) as f32 * p).round() as usize]
}

fn main() -> anyhow::Result<()> {
    let d = drive_ring();
    let mut ring = RingSpec {
        radius: env_f("RS_RADIUS", d.radius),
        courses: env_f("RS_COURSES", d.courses as f32) as u32,
        tier: env_f("RS_TIER", d.tier as f32) as u32,
        rows: env_f("RS_ROWS", d.rows as f32) as u32,
        ..d
    };
    let sleep = env_f("RS_SLEEP", 0.5);
    let iters = std::env::var("RS_ITERS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok());
    let flags_or = env_f("RS_FLAGS_OR", 0.0) as u32;
    let tweak = move |w: &mut WorldDef| {
        w.gpu_timing = GpuTiming::Step;
        w.solver.sleep_time = if sleep > 0.0 { sleep } else { 1.0e6 };
        w.solver.sleep_lin = 0.15;
        w.solver.sleep_ang = 0.15;
        if let Some(i) = iters {
            w.solver.iterations = i;
        }
        w.solver.flags |= flags_or;
    };
    if std::env::var("RS_REST").as_deref() == Ok("1") {
        let mut def = rubble::brick_ring_drive::ring_world_def(110_442);
        tweak(&mut def);
        ring = ring.resting(&def);
    }
    let tag = std::env::var("RS_TAG").unwrap_or_else(|_| "run".into());
    let mut s = brick_ring_drive(
        GpuContext::Default,
        ring,
        tweak,
        &[],
        &[],
        &ring_coupling(1024),
    )?;
    let lay = layout(&ring);
    assert_eq!(lay.len(), s.bricks);
    let sup = below(&lay);
    let slot: Vec<usize> = s.brick_ids.iter().map(|id| id.index() as usize).collect();
    let x0: Vec<glam::Vec3> = ring.bricks().iter().map(|b| b.0).collect();
    let w = &mut s.world;
    let p = w.solver();
    println!(
        "{} bricks, rest_depth {} m (pitch {} m); solver: iterations {} flags {:#x} alpha {} gamma {} contact_offset {} sleep {} s below {}",
        s.bricks, ring.rest_depth, ring.pitch(), p.iterations, p.flags, p.alpha, p.gamma, p.contact_offset, p.sleep_time, p.sleep_lin
    );
    let dt = p.dt;
    let steps = (env_f("RS_SECS", 3.0) / dt).round() as u32;
    std::fs::create_dir_all("out/ring-sink")?;
    let mut csv = std::fs::File::create(format!("out/ring-sink/{tag}.csv"))?;
    writeln!(csv, "step,t,gpu_ms,awake,contacts")?;
    let samples: Vec<u32> = [0.5f32, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0]
        .iter()
        .map(|t| (t / dt).round() as u32)
        .collect();
    let mut rows: Vec<(u32, f32, f32, u32)> = Vec::new();
    for k in 1..=steps {
        w.step()?;
        let frames = w.poll_blocking()?;
        let f = frames.last();
        let c = f.and_then(|f| f.counters).unwrap_or_default();
        let g = f.and_then(|f| f.gpu_time.clone()).unwrap_or_default();
        writeln!(
            csv,
            "{k},{:.4},{:.3},{},{}",
            k as f32 * dt,
            g.total_ms,
            c.awake_count,
            c.contact_count
        )?;
        rows.push((k, k as f32 * dt, g.total_ms as f32, c.awake_count));
        if k == 1 || samples.contains(&k) || k == steps {
            let all = w.sim().download_bodies();
            let (mut moving, mut asleep, mut vmax) = (0u32, 0u32, 0.0f32);
            for &i in &slot {
                let b = all[i];
                if b.flags & SLEEPING != 0 {
                    asleep += 1;
                    continue;
                }
                let v = glam::Vec3::from(b.linear_vel)
                    .length()
                    .max(glam::Vec3::from(b.angular_vel).length());
                vmax = vmax.max(v);
                moving += u32::from(v >= 0.15);
            }
            println!(
                "t {:.2}: gpu {:.2} ms, awake {}, contacts {}; bricks at or above the sleep speed {moving}, asleep {asleep}, fastest {vmax:.4} m/s",
                k as f32 * dt,
                g.total_ms,
                c.awake_count,
                c.contact_count
            );
        }
    }
    // Medians of each half second's steps (the half second starting at the time shown).
    let half = (0.5 / dt).round() as usize;
    let mut line = Vec::new();
    for t0 in [0.0f32, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0] {
        let a = (t0 / dt).round() as usize;
        if a + half > rows.len() {
            break;
        }
        let mut ms: Vec<f32> = rows[a..a + half].iter().map(|r| r.2).collect();
        let mut aw: Vec<f32> = rows[a..a + half].iter().map(|r| r.3 as f32).collect();
        line.push(format!(
            "{t0:.1}s {:.2} ms / {:.0} awake",
            pct(&mut ms, 0.5),
            pct(&mut aw, 0.5)
        ));
    }
    println!("half-second medians: {}", line.join(", "));
    let at = |t: f32| {
        rows.iter()
            .find(|r| (r.1 - t).abs() < 0.5 * dt)
            .map(|r| format!("{t}s {:.2} ms {} awake", r.2, r.3))
    };
    println!(
        "at: {}",
        [0.5f32, 1.0, 2.0, 3.0]
            .iter()
            .filter_map(|&t| at(t))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let over = rows.iter().filter(|r| r.2 > 5.5).count();
    let last_over = rows
        .iter()
        .filter(|r| r.2 > 5.5)
        .map(|r| r.1)
        .fold(0.0f32, f32::max);
    println!("steps over 5.5 ms: {over}, last at {last_over:.2} s");

    // Per course: drop, outward and along-ring shift, tilt, interface depth.
    let all = w.sim().download_bodies();
    let state = |b: usize| {
        let st = all[slot[b]];
        (
            glam::Vec3::from(st.position),
            glam::Quat::from_array(st.orientation),
        )
    };
    let mass = ring.density * 0.25;
    println!("course | rows | load above (N, row 0) | drop p50 (mm) | out p50 | along |.| p50 | tilt p50/p90 (deg) | interface depth p10/p50/p90 (mm) | row 0 depth | row 0 drop");
    let tallest = |j: u32| {
        (0..ring.courses)
            .filter(|&c| ring.rows.saturating_sub(c / ring.tier.max(1)).max(1) > j)
            .count() as u32
    };
    for c in 0..ring.courses {
        let (mut drop, mut out, mut along, mut tilt, mut depth, mut d0, mut drop0) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let mut nrows = 0;
        for (b, l) in lay.iter().enumerate() {
            if l.0 != c {
                continue;
            }
            nrows = nrows.max(l.1 + 1);
            let (p, q) = state(b);
            let q0 = x0[b];
            let u = glam::Vec3::new(q0.x, 0.0, q0.z).normalize();
            let dp = p - q0;
            drop.push(1e3 * -dp.y);
            out.push(1e3 * dp.dot(u));
            along.push(1e3 * dp.cross(u).y.abs());
            let up = q * glam::Vec3::Y;
            tilt.push(up.y.clamp(-1.0, 1.0).acos().to_degrees());
            // Depth of this brick into each support (the ground for course 0).
            let mut ds = Vec::new();
            if c == 0 {
                ds.push(GROUND - (p.y - 0.25 * up.y.abs()));
            } else {
                for &k in &sup[b] {
                    let (pl, ql) = state(k as usize);
                    let n = ql * glam::Vec3::Y;
                    ds.push(0.5 - (p - pl).dot(n));
                }
            }
            for &x in &ds {
                depth.push(1e3 * x);
                if l.1 == 0 {
                    d0.push(1e3 * x);
                }
            }
            if l.1 == 0 {
                drop0.push(1e3 * -dp.y);
            }
        }
        println!(
            "{c:3} | {nrows:2} | {:6.0} | {:6.1} | {:5.1} | {:5.1} | {:.2}/{:.2} | {:.2}/{:.2}/{:.2} | {:.2} | {:.1}",
            mass * 10.0 * (tallest(0) - c) as f32,
            pct(&mut drop, 0.5),
            pct(&mut out, 0.5),
            pct(&mut along, 0.5),
            pct(&mut tilt.clone(), 0.5),
            pct(&mut tilt, 0.9),
            pct(&mut depth.clone(), 0.1),
            pct(&mut depth.clone(), 0.5),
            pct(&mut depth, 0.9),
            pct(&mut d0, 0.5),
            pct(&mut drop0, 0.5)
        );
    }
    // Hovering bricks: every support (or the ground) more than 5 mm below the brick's
    // bottom face (a brick that slept while what held it sank away; nothing wakes it).
    let mut hover_by_c = std::collections::BTreeMap::<u32, u32>::new();
    let mut hover_by_r = std::collections::BTreeMap::<u32, u32>::new();
    let mut gaps: Vec<f32> = Vec::new();
    let mut hover_asleep = 0;
    for (b, l) in lay.iter().enumerate() {
        let (p, q) = state(b);
        let up = q * glam::Vec3::Y;
        let deepest = if l.0 == 0 {
            GROUND - (p.y - 0.25 * up.y.abs())
        } else {
            sup[b]
                .iter()
                .map(|&k| {
                    let (pl, ql) = state(k as usize);
                    0.5 - (p - pl).dot(ql * glam::Vec3::Y)
                })
                .fold(f32::NEG_INFINITY, f32::max)
        };
        if deepest < -0.005 {
            *hover_by_c.entry(l.0).or_default() += 1;
            *hover_by_r.entry(l.1).or_default() += 1;
            gaps.push(-1e3 * deepest);
            hover_asleep += u32::from(all[slot[b]].flags & SLEEPING != 0);
        }
    }
    println!(
        "hovering bricks (gap > 5 mm under every support): {} ({} asleep), gap p50 {:.1} p90 {:.1} max {:.1} mm; by course {:?}, by row {:?}",
        gaps.len(),
        hover_asleep,
        pct(&mut gaps.clone(), 0.5),
        pct(&mut gaps.clone(), 0.9),
        pct(&mut gaps, 1.0),
        hover_by_c,
        hover_by_r
    );
    // The ground contact by row: each row is its own sheet, `tallest(j)` courses high, so
    // the load on its bottom course differs by row while the contact is the same.
    println!("row | courses | load on its ground contact (N a brick) | ground depth p50 (mm) | top course drop p50 (mm)");
    for j in 0..ring.rows {
        let h = tallest(j);
        let (mut g, mut top) = (Vec::new(), Vec::new());
        for (b, l) in lay.iter().enumerate() {
            if l.1 != j {
                continue;
            }
            let (p, q) = state(b);
            if l.0 == 0 {
                let up = q * glam::Vec3::Y;
                g.push(1e3 * (GROUND - (p.y - 0.25 * up.y.abs())));
            }
            if l.0 + 1 == h {
                top.push(1e3 * (x0[b].y - p.y));
            }
        }
        println!(
            "{j:2} | {h:2} | {:6.0} | {:.2} | {:.1}",
            mass * 10.0 * h as f32,
            pct(&mut g, 0.5),
            pct(&mut top, 0.5)
        );
    }
    Ok(())
}
