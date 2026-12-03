//! The brick ring's opening (measurement only): the drive's ring (`drive_ring`, no car, no
//! ball) with the page's sleep (0.5 s still), stepped from rest. Each step: the awake
//! bodies, contacts, manifolds, sleep and wake events and the rigid step's GPU ms (with
//! RO_PHASES=1 its phases). With RO_BODIES=1 every brick's state is read back each step
//! (slow: the timing then is not the page's) and each awake brick classed: moving (at or
//! above the sleep speeds), dwelling (slower, its timer under the sleep time: never slept
//! or woken again) or held (a sleep candidate the island gate kept awake), with the held
//! ones' contact hops to the nearest awake non-candidate and the awake bricks' islands.
//!
//! cargo run --release -p engine-world-lab --example ring_opening_probe
//! (one at a time on a quiet GPU; under `perl -e 'alarm 600; exec @ARGV'`).
//! Environment: RO_SECS (6.5), RO_PHASES=1, RO_BODIES=1, RO_SLEEP_TIME (s, 0.5; a
//! labelled comparison only), RO_SLEEP_LIN (m/s and rad/s, 0.15; comparison only),
//! RO_TAG (the CSV's name: out/ring-opening/TAG.csv), RUBBLE_KERNEL_REPLAY_AT=N.

use rubble::brick_ring_drive::{brick_ring_drive, drive_ring, ring_coupling};
use rubble::*;
use std::collections::VecDeque;
use std::io::Write as _;

fn env_f(k: &str, d: f32) -> f32 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

const SLEEPING: u32 = 4;

/// Per brick: (course, radial row, arc position in m) in `RingSpec::bricks`' order.
fn layout(ring: &rubble::brick_ring_drive::RingSpec) -> Vec<(u32, u32, f32, f32)> {
    let mut out = Vec::new();
    for c in 0..ring.courses {
        let depth = ring.rows.saturating_sub(c / ring.tier.max(1)).max(1);
        for j in 0..depth {
            let r = ring.radius + 0.25 + 0.52 * j as f32;
            let n = ((2.0 * std::f32::consts::PI * (r - 0.25)) / 1.02).floor().max(1.0) as u32;
            for i in 0..n {
                let a = ((i as f32 + if c % 2 == 1 { 0.5 } else { 0.0 }) / n as f32) * std::f32::consts::TAU;
                out.push((c, j, a, r));
            }
        }
    }
    out
}

/// Contact neighbours at rest: the same radial row, the course above or below, overlapping
/// along the arc (bricks 1 m long; the rows 2 cm apart and the ends 2 cm apart do not touch).
fn neighbours(l: &[(u32, u32, f32, f32)]) -> Vec<Vec<u32>> {
    let mut by: std::collections::HashMap<(u32, u32), Vec<u32>> = Default::default();
    for (i, b) in l.iter().enumerate() {
        by.entry((b.0, b.1)).or_default().push(i as u32);
    }
    let mut nb = vec![Vec::new(); l.len()];
    for (i, b) in l.iter().enumerate() {
        for dc in [-1i32, 1] {
            let c = b.0 as i32 + dc;
            if c < 0 {
                continue;
            }
            if let Some(v) = by.get(&(c as u32, b.1)) {
                for &k in v {
                    let o = l[k as usize];
                    let mut d = (o.2 - b.2).abs();
                    d = d.min(std::f32::consts::TAU - d);
                    if d * b.3 < 0.999 {
                        nb[i].push(k);
                    }
                }
            }
        }
    }
    nb
}

fn pct(v: &mut [f32], p: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    v[((v.len() - 1) as f32 * p).round() as usize]
}

#[derive(Clone, Copy, Default)]
struct Track {
    slept: bool,
    wakes: u32,
    last_moving: i32,
    first_sleep: i32,
    max_disp: f32,
}

fn main() -> anyhow::Result<()> {
    let ring = drive_ring();
    let phases = std::env::var("RO_PHASES").as_deref() == Ok("1");
    let bodies_on = std::env::var("RO_BODIES").as_deref() == Ok("1");
    let sleep_time = env_f("RO_SLEEP_TIME", 0.5);
    let sleep_lin = env_f("RO_SLEEP_LIN", 0.15);
    let tag = std::env::var("RO_TAG").unwrap_or_else(|_| "run".into());
    let mut s = brick_ring_drive(
        GpuContext::Default,
        ring,
        |d| {
            d.gpu_timing = if phases { GpuTiming::Phases } else { GpuTiming::Step };
            d.solver.sleep_time = sleep_time;
            d.solver.sleep_lin = sleep_lin;
            d.solver.sleep_ang = sleep_lin;
        },
        &[],
        &[],
        &ring_coupling(1024),
    )?;
    let lay = layout(&ring);
    assert_eq!(lay.len(), s.bricks);
    let nb = neighbours(&lay);
    let edges: usize = nb.iter().map(|v| v.len()).sum::<usize>() / 2;
    println!("{} bricks, {} resting contacts between them; sleep {sleep_time} s below {sleep_lin}", s.bricks, edges);
    let slot: Vec<usize> = s.brick_ids.iter().map(|id| id.index() as usize).collect();
    let w = &mut s.world;
    let dt = w.solver().dt;
    let steps = (env_f("RO_SECS", 6.5) / dt).round() as u32;
    std::fs::create_dir_all("out/ring-opening")?;
    let mut csv = std::fs::File::create(format!("out/ring-opening/{tag}.csv"))?;
    writeln!(csv, "step,t,gpu_ms,awake,contacts,manifolds,sleep_ev,wake_ev,moving,dwell_new,dwell_woken,held,woke_bricks,segments")?;
    let mut track = vec![Track { last_moving: -1, first_sleep: -1, ..Default::default() }; s.bricks];
    let mut x0: Vec<[f32; 3]> = Vec::new();
    let mut prev_sleep = vec![false; s.bricks];
    let samples: Vec<u32> = [0.25f32, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]
        .iter()
        .map(|t| (t / dt).round() as u32)
        .collect();
    let mut seg_sum: std::collections::BTreeMap<&'static str, f64> = Default::default();
    for k in 1..=steps {
        engine_webgpu::replay::env_hook(w.sim_mut());
        w.step()?;
        let frames = w.poll_blocking()?;
        let f = frames.last();
        let c = f.and_then(|f| f.counters).unwrap_or_default();
        let g = f.and_then(|f| f.gpu_time.clone()).unwrap_or_default();
        let segs: Vec<String> = g.segments.iter().map(|(n, t)| format!("{n}:{t:.3}")).collect();
        if phases && k > 30 {
            for (n, t) in &g.segments {
                *seg_sum.entry(n).or_default() += t;
            }
        }
        let (mut moving, mut dwell_new, mut dwell_woken, mut held, mut woke) = (0u32, 0u32, 0u32, 0u32, 0u32);
        if bodies_on {
            let all = w.sim().download_bodies();
            if x0.is_empty() {
                x0 = slot.iter().map(|&i| all[i].position).collect();
            }
            let mut class = vec![0u8; s.bricks]; // 0 asleep, 1 moving, 2 dwell, 3 held
            for (b, &i) in slot.iter().enumerate() {
                let st = all[i];
                let asleep = st.flags & SLEEPING != 0;
                let t = &mut track[b];
                if asleep && !prev_sleep[b] {
                    if t.first_sleep < 0 {
                        t.first_sleep = k as i32;
                    }
                    t.slept = true;
                }
                if !asleep && prev_sleep[b] {
                    t.wakes += 1;
                    woke += 1;
                }
                prev_sleep[b] = asleep;
                let p = st.position;
                let d = ((p[0] - x0[b][0]).powi(2) + (p[1] - x0[b][1]).powi(2) + (p[2] - x0[b][2]).powi(2)).sqrt();
                t.max_disp = t.max_disp.max(d);
                if asleep {
                    continue;
                }
                let lin = glam::Vec3::from(st.linear_vel).length();
                let ang = glam::Vec3::from(st.angular_vel).length();
                class[b] = if lin >= sleep_lin || ang >= sleep_lin {
                    t.last_moving = k as i32;
                    moving += 1;
                    1
                } else if st.sleep_timer < sleep_time {
                    if t.slept {
                        dwell_woken += 1;
                    } else {
                        dwell_new += 1;
                    }
                    2
                } else {
                    held += 1;
                    3
                };
            }
            if samples.contains(&k) {
                report(k, dt, &class, &track, &nb, &all, &slot, &x0, sleep_lin);
            }
        }
        writeln!(
            csv,
            "{k},{:.4},{:.3},{},{},{},{},{},{moving},{dwell_new},{dwell_woken},{held},{woke},{}",
            k as f32 * dt,
            g.total_ms,
            c.awake_count,
            c.contact_count,
            c.manifold_count,
            c.sleep_events,
            c.wake_events,
            segs.join(" ")
        )?;
        if k % 15 == 0 {
            println!(
                "t {:.2}: gpu {:.2} ms, awake {}, contacts {}, manifolds {}, sleep {} wake {}{}",
                k as f32 * dt,
                g.total_ms,
                c.awake_count,
                c.contact_count,
                c.manifold_count,
                c.sleep_events,
                c.wake_events,
                if bodies_on { format!("; moving {moving}, dwell {dwell_new}+{dwell_woken} woken, held {held}, woke {woke}") } else { String::new() }
            );
        }
    }
    if phases {
        let n = f64::from(steps.saturating_sub(30).max(1));
        let v: Vec<String> = seg_sum.iter().map(|(k, t)| format!("{k} {:.2}", t / n)).collect();
        println!("phases (mean ms a step after the first 30): {}", v.join(", "));
    }
    if bodies_on {
        let mut first: Vec<f32> = track.iter().filter(|t| t.first_sleep > 0).map(|t| t.first_sleep as f32 * dt).collect();
        let never = track.iter().filter(|t| t.first_sleep < 0).count();
        let woken = track.iter().filter(|t| t.wakes > 0).count();
        let wakes: u32 = track.iter().map(|t| t.wakes).sum();
        let mut lastm: Vec<f32> = track.iter().filter(|t| t.last_moving > 0).map(|t| t.last_moving as f32 * dt).collect();
        let mut disp: Vec<f32> = track.iter().map(|t| t.max_disp).collect();
        println!(
            "first sleep (s): p10 {:.2} p50 {:.2} p90 {:.2} p99 {:.2}; never slept {never}; woken again {woken} bricks ({wakes} wakes)",
            pct(&mut first, 0.1),
            pct(&mut first, 0.5),
            pct(&mut first, 0.9),
            pct(&mut first, 0.99)
        );
        println!(
            "last step at or above the sleep speed (s), {} bricks ever: p50 {:.2} p90 {:.2} p99 {:.2} max {:.2}",
            lastm.len(),
            pct(&mut lastm, 0.5),
            pct(&mut lastm, 0.9),
            pct(&mut lastm, 0.99),
            pct(&mut lastm, 1.0)
        );
        println!(
            "largest displacement from the start (mm): p50 {:.2} p90 {:.2} p99 {:.2} max {:.2}",
            1e3 * pct(&mut disp, 0.5),
            1e3 * pct(&mut disp, 0.9),
            1e3 * pct(&mut disp, 0.99),
            1e3 * pct(&mut disp, 1.0)
        );
        // The delay from a brick's last motion (or the start) to its first sleep, bricks never
        // woken again: the sleep time is the floor; past it, the island gate held it.
        let (mut lag_m, mut lag_s) = (Vec::new(), Vec::new());
        for t in track.iter().filter(|t| t.wakes == 0 && t.first_sleep > 0) {
            if t.last_moving > 0 {
                lag_m.push((t.first_sleep - t.last_moving) as f32 * dt);
            } else {
                lag_s.push(t.first_sleep as f32 * dt);
            }
        }
        let over = |v: &[f32]| v.iter().filter(|&&x| x > sleep_time + 2.5 * dt).count();
        println!(
            "last motion to first sleep (s), {} bricks: p10 {:.2} p50 {:.2} p90 {:.2} p99 {:.2}; past the sleep time + 2 steps {}",
            lag_m.len(),
            pct(&mut lag_m, 0.1),
            pct(&mut lag_m, 0.5),
            pct(&mut lag_m, 0.9),
            pct(&mut lag_m, 0.99),
            over(&lag_m)
        );
        println!(
            "never at the sleep speed, start to first sleep (s), {} bricks: p10 {:.2} p50 {:.2} p90 {:.2} p99 {:.2}; past the sleep time + 2 steps {}",
            lag_s.len(),
            pct(&mut lag_s, 0.1),
            pct(&mut lag_s, 0.5),
            pct(&mut lag_s, 0.9),
            pct(&mut lag_s, 0.99),
            over(&lag_s)
        );
        // Where the bricks went: final displacement by course group (down, out from the axis,
        // along the ring), medians in mm.
        let all = w.sim().download_bodies();
        let mut by: std::collections::BTreeMap<u32, (Vec<f32>, Vec<f32>, Vec<f32>)> = Default::default();
        for (b, &i) in slot.iter().enumerate() {
            let p = all[i].position;
            let q = x0[b];
            let r0 = (q[0] * q[0] + q[2] * q[2]).sqrt();
            let (ux, uz) = (q[0] / r0, q[2] / r0);
            let (dx, dz) = (p[0] - q[0], p[2] - q[2]);
            let e = by.entry(lay[b].0 / 5 * 5).or_default();
            e.0.push(1e3 * (q[1] - p[1]));
            e.1.push(1e3 * (dx * ux + dz * uz));
            e.2.push(1e3 * (dz * ux - dx * uz).abs());
        }
        for (c, (mut d, mut r, mut a)) in by {
            println!(
                "  courses {c}..{}: drop p50 {:.1} p90 {:.1}, outward p10 {:.1} p50 {:.1} p90 {:.1}, along |.| p50 {:.1} p90 {:.1}",
                c + 4,
                pct(&mut d, 0.5),
                pct(&mut d, 0.9),
                pct(&mut r, 0.1),
                pct(&mut r, 0.5),
                pct(&mut r, 0.9),
                pct(&mut a, 0.5),
                pct(&mut a, 0.9)
            );
        }
    }
    Ok(())
}

/// A sample's classes: the moving bricks' speeds and courses, the dwelling ones' time since
/// they last moved, the held ones' hops (over awake bricks' resting contacts) to the nearest
/// awake non-candidate, and the awake bricks' islands.
#[allow(clippy::too_many_arguments)]
fn report(
    k: u32,
    dt: f32,
    class: &[u8],
    track: &[Track],
    nb: &[Vec<u32>],
    all: &[engine_schema::BodyState],
    slot: &[usize],
    x0: &[[f32; 3]],
    sleep_lin: f32,
) {
    let n = class.len();
    let count = |c: u8| class.iter().filter(|&&x| x == c).count();
    println!("== sample t {:.2} s (step {k}): asleep {}, moving {}, dwell {}, held {}", k as f32 * dt, count(0), count(1), count(2), count(3));
    // Moving: speeds, and where they are (course).
    let mut lin: Vec<f32> = Vec::new();
    let mut courses = [0u32; 40];
    for b in 0..n {
        if class[b] == 1 {
            let st = all[slot[b]];
            lin.push(glam::Vec3::from(st.linear_vel).length().max(glam::Vec3::from(st.angular_vel).length()));
        }
    }
    let _ = &mut courses;
    if !lin.is_empty() {
        println!(
            "  moving: max(|v|, |w|) p50 {:.3} p90 {:.3} p99 {:.3} max {:.3} (threshold {sleep_lin})",
            pct(&mut lin, 0.5),
            pct(&mut lin, 0.9),
            pct(&mut lin, 0.99),
            pct(&mut lin, 1.0)
        );
    }
    // Dwell: steps since the brick last moved (never: since the start), and its own speed.
    let mut since: Vec<f32> = Vec::new();
    let mut dsp: Vec<f32> = Vec::new();
    let mut dwell_moved = 0;
    for b in 0..n {
        if class[b] == 2 {
            let t = track[b];
            if t.last_moving > 0 {
                dwell_moved += 1;
                since.push((k as i32 - t.last_moving) as f32 * dt);
            }
            let st = all[slot[b]];
            dsp.push(glam::Vec3::from(st.linear_vel).length().max(glam::Vec3::from(st.angular_vel).length()));
        }
    }
    if count(2) > 0 {
        println!(
            "  dwell: {} moved before (s since: p50 {:.2} p90 {:.2}), {} never at the sleep speed; their speed p50 {:.4} p90 {:.4}",
            dwell_moved,
            pct(&mut since, 0.5),
            pct(&mut since, 0.9),
            count(2) - dwell_moved,
            pct(&mut dsp, 0.5),
            pct(&mut dsp, 0.9)
        );
    }
    // Held: multi-source BFS from the awake non-candidates over awake bricks.
    let mut hop = vec![u32::MAX; n];
    let mut q = VecDeque::new();
    for b in 0..n {
        if class[b] == 1 || class[b] == 2 {
            hop[b] = 0;
            q.push_back(b);
        }
    }
    while let Some(b) = q.pop_front() {
        for &o in &nb[b] {
            let o = o as usize;
            if class[o] != 0 && hop[o] == u32::MAX {
                hop[o] = hop[b] + 1;
                q.push_back(o);
            }
        }
    }
    if count(3) > 0 {
        let mut hist = [0u32; 12];
        let mut unreached = 0;
        for b in 0..n {
            if class[b] == 3 {
                if hop[b] == u32::MAX {
                    unreached += 1;
                } else {
                    hist[(hop[b] as usize).min(11)] += 1;
                }
            }
        }
        println!("  held: hops to the nearest awake non-candidate 1..10, 11+: {:?}; no awake path {unreached}", &hist[1..]);
    }
    // Awake islands over resting contacts (awake bricks only; a sleeper splits them).
    let mut comp = vec![u32::MAX; n];
    let mut sizes: Vec<u32> = Vec::new();
    let mut mixed = 0;
    for b in 0..n {
        if class[b] == 0 || comp[b] != u32::MAX {
            continue;
        }
        let id = sizes.len() as u32;
        let (mut size, mut moving) = (0u32, false);
        comp[b] = id;
        q.push_back(b);
        while let Some(v) = q.pop_front() {
            size += 1;
            moving |= class[v] == 1;
            for &o in &nb[v] {
                let o = o as usize;
                if class[o] != 0 && comp[o] == u32::MAX {
                    comp[o] = id;
                    q.push_back(o);
                }
            }
        }
        mixed += u32::from(moving);
        sizes.push(size);
    }
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    println!(
        "  awake islands {} ({} with a moving brick), largest {:?}",
        sizes.len(),
        mixed,
        &sizes[..sizes.len().min(6)]
    );
    // Where the motion is: courses of moving bricks (bottom 0), and the drop of the top.
    let mut by_c = std::collections::BTreeMap::<u32, u32>::new();
    let l = x0;
    for b in 0..n {
        if class[b] == 1 {
            let c = ((l[b][1] - 0.5 - 0.25) / 0.5).round().max(0.0) as u32;
            *by_c.entry(c / 5 * 5).or_default() += 1;
        }
    }
    println!("  moving by course (groups of 5 from the ground): {by_c:?}");
}
