//! Physics evidence for a contact-order option (docs/measurements/contact-order-options.md):
//! one saved moment (a portable fixture, as `explicit_replay`) run for many frames three
//! ways from the same state: the reference (today's levels), the option, and the reference
//! with one node nudged by `--nudge-mm` (default 0.02 mm), the scene's own sensitivity.
//!
//! `--fixture FILE --order SPEC [--frames N] [--every E] [--perf-both MASK] [--steps S]`
//!
//! Every E frames, per run: kinetic and gravitational energy, momentum, broken and bent
//! beams, the collision skins' edges through another car's triangles (crossings), the
//! levels the last pass used, each car's centre of mass. And the contact ledger of one
//! substep from that state: the substep with vehicle contact off and on (with the run's
//! order), the difference being what car-to-car contact did in it: its net impulse
//! (linear and angular; 0 to rounding when momentum is conserved), its work on the
//! kinetic energy (at most 0 when contact creates none) and its gross impulse.
//! The explicit frame alone: no World (rigid props stand still, drive inputs frozen), the
//! same for every run.
//!
//! Lines start `EV ` (matrix.py prints them).

use engine_cuda::{CudaExplicitBeams, CudaSnapshot};
use engine_exec::explicit_plan::{self as plan, portable::Portable};
use glam::{DVec3, Vec3};

fn arg(name: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned())
}

/// What a sample reads from the state.
#[derive(Clone, Default)]
struct Sample {
    ke: f64,
    pe: f64,
    p: DVec3,
    broken: usize,
    bent: usize,
    cross: usize,
    top: u32,
    owners: usize,
    com: Vec<DVec3>,
    pos: Vec<Vec<Vec3>>,
}

struct Fleet {
    /// Per vehicle its triangles (local node indices) and its skin's edges.
    tris: Vec<Vec<[usize; 3]>>,
    edges: Vec<Vec<[usize; 2]>>,
    mass: Vec<Vec<f32>>,
}

fn fleet(x: &mut CudaExplicitBeams) -> anyhow::Result<Fleet> {
    let lay = x.layout().clone();
    let st = x.download_words(plan::BIND_STATIC)?;
    let nodes: Vec<f32> = x.download_words(plan::BIND_NODES)?.into_iter().map(f32::from_bits).collect();
    let tri_base = lay.words[4] as usize;
    let mut tris = Vec::new();
    let mut edges = Vec::new();
    let mut mass = Vec::new();
    for (v, s) in lay.spans.iter().enumerate() {
        let off = st[(v * 4 + 1) * 4] as usize;
        let n0 = s.node_off as usize;
        let mut t = Vec::new();
        let mut e = std::collections::BTreeSet::new();
        for k in 0..s.tris as usize {
            let r = (tri_base + off + k) * 4;
            let tn = [st[r] as usize - n0, st[r + 1] as usize - n0, st[r + 2] as usize - n0];
            if tn.iter().any(|&i| i >= s.nodes as usize) {
                continue;
            }
            t.push(tn);
            for (a, b) in [(tn[0], tn[1]), (tn[1], tn[2]), (tn[2], tn[0])] {
                e.insert([a.min(b), a.max(b)]);
            }
        }
        tris.push(t);
        edges.push(e.into_iter().collect());
        mass.push((0..s.nodes as usize).map(|i| nodes[(n0 + i) * 12 + 3]).collect());
    }
    Ok(Fleet { tris, edges, mass })
}

/// Segment p0-p1 through triangle a b c (Möller–Trumbore on the segment).
fn seg_tri(p0: Vec3, p1: Vec3, a: Vec3, b: Vec3, c: Vec3) -> bool {
    let d = p1 - p0;
    let (e1, e2) = (b - a, c - a);
    let h = d.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-12 {
        return false;
    }
    let f = 1.0 / det;
    let s = p0 - a;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let q = s.cross(e1);
    let w = f * d.dot(q);
    if w < 0.0 || u + w > 1.0 {
        return false;
    }
    let t = f * e2.dot(q);
    t > 0.0 && t < 1.0
}

fn bbox(p: &[Vec3]) -> (Vec3, Vec3) {
    p.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(lo, hi), q| (lo.min(*q), hi.max(*q)))
}

/// Every (edge of car a, triangle of car b) crossing, a ≠ b.
fn crossings(f: &Fleet, pos: &[Vec<Vec3>]) -> usize {
    let boxes: Vec<(Vec3, Vec3)> = pos.iter().map(|p| bbox(p)).collect();
    let mut n = 0;
    for a in 0..pos.len() {
        for b in 0..pos.len() {
            if a == b {
                continue;
            }
            let (lo, hi) = (boxes[a].0.max(boxes[b].0), boxes[a].1.min(boxes[b].1));
            if lo.cmpgt(hi).any() {
                continue;
            }
            let inside = |p: Vec3| p.cmpge(lo - 0.05).all() && p.cmple(hi + 0.05).all();
            let es: Vec<(Vec3, Vec3)> = f.edges[a]
                .iter()
                .map(|e| (pos[a][e[0]], pos[a][e[1]]))
                .filter(|(p, q)| inside(*p) || inside(*q))
                .collect();
            if es.is_empty() {
                continue;
            }
            for t in &f.tris[b] {
                let (ta, tb, tc) = (pos[b][t[0]], pos[b][t[1]], pos[b][t[2]]);
                let (tlo, thi) = (ta.min(tb).min(tc), ta.max(tb).max(tc));
                if !(inside(ta) || inside(tb) || inside(tc)) {
                    continue;
                }
                for (p, q) in &es {
                    if p.min(*q).cmpgt(thi).any() || p.max(*q).cmplt(tlo).any() {
                        continue;
                    }
                    if seg_tri(*p, *q, ta, tb, tc) {
                        n += 1;
                    }
                }
            }
        }
    }
    n
}

/// The levels the last pass used (contact_levels' words): the highest, and the owners.
fn levels(x: &mut CudaExplicitBeams) -> anyhow::Result<(u32, usize)> {
    let w = x.planner_mut().words;
    if w[plan::W_VV_FLEET_NEXT] == 0 {
        return Ok((0, 0));
    }
    let next = x.download_words(plan::BIND_NEXT)?;
    let (nv, pair_cap) = (w[1] as usize, w[49] as usize);
    let at = w[plan::W_VV_FLEET_NEXT] as usize + (nv + 1) + 6 * pair_cap + 5 * (nv + 1);
    let lv: Vec<(u32, u32)> = (0..nv).map(|v| (next[at + 2 * nv + v], next[at + 5 * nv + v])).filter(|&(h, l)| h > 0 && l > 0).collect();
    Ok((lv.iter().map(|p| p.1).max().unwrap_or(0), lv.len()))
}

fn sample(x: &mut CudaExplicitBeams, f: &Fleet, with_cross: bool) -> anyhow::Result<Sample> {
    let pos = x.positions()?;
    let vel = x.velocities()?;
    let beams = x.beams()?;
    let mut s = Sample::default();
    for v in 0..pos.len() {
        let (mut m, mut c) = (0.0f64, DVec3::ZERO);
        for i in 0..pos[v].len() {
            let mi = f64::from(f.mass[v][i]);
            let (p, q) = (pos[v][i].as_dvec3(), vel[v][i].as_dvec3());
            s.ke += 0.5 * mi * q.length_squared();
            s.pe += mi * 9.81 * p.y;
            s.p += mi * q;
            m += mi;
            c += mi * p;
        }
        s.com.push(c / m.max(1e-9));
        s.broken += beams[v].iter().filter(|b| b.broken).count();
        s.bent += beams[v].iter().filter(|b| b.bent()).count();
    }
    if with_cross {
        s.cross = crossings(f, &pos);
    }
    (s.top, s.owners) = levels(x)?;
    s.pos = pos;
    Ok(s)
}

/// One substep's car-to-car contact from the state now: (net impulse |N s|, gross
/// impulse N s, angular net |N m s|, its work on the kinetic energy J). Leaves the state as it was.
fn ledger(x: &mut CudaExplicitBeams, f: &Fleet, order: u32, perf: u32) -> anyhow::Result<(f64, f64, f64, f64)> {
    let snap = x.snapshot()?;
    let one = |x: &mut CudaExplicitBeams, on: bool| -> anyhow::Result<(Vec<Vec<Vec3>>, Vec<Vec<Vec3>>)> {
        x.restore(&snap)?;
        x.planner_mut().set_perf_flags(perf);
        x.planner_mut().set_contact_order(order);
        x.set_vehicle_contact(on);
        x.frame(1)?;
        Ok((x.positions()?, x.velocities()?))
    };
    let (p0, v0) = one(x, false)?;
    let (_, v1) = one(x, true)?;
    x.restore(&snap)?;
    x.set_vehicle_contact(true);
    let (mut m_all, mut c) = (0.0, DVec3::ZERO);
    for v in 0..p0.len() {
        for i in 0..p0[v].len() {
            let m = f64::from(f.mass[v][i]);
            m_all += m;
            c += m * p0[v][i].as_dvec3();
        }
    }
    c /= m_all.max(1e-9);
    let (mut net, mut gross, mut ang, mut work) = (DVec3::ZERO, 0.0, DVec3::ZERO, 0.0);
    for v in 0..p0.len() {
        for i in 0..p0[v].len() {
            let m = f64::from(f.mass[v][i]);
            let (a, b) = (v0[v][i].as_dvec3(), v1[v][i].as_dvec3());
            let dp = m * (b - a);
            net += dp;
            gross += dp.length();
            ang += (p0[v][i].as_dvec3() - c).cross(dp);
            work += 0.5 * m * (b.length_squared() - a.length_squared());
        }
    }
    Ok((net.length(), gross, ang.length(), work))
}

fn main() -> anyhow::Result<()> {
    let file = arg("--fixture").ok_or_else(|| anyhow::anyhow!("--fixture FILE"))?;
    let spec = arg("--order").unwrap_or_else(|| "colour".into());
    let order = plan::contact_order_from(&spec).ok_or_else(|| anyhow::anyhow!("--order {spec}: none"))?;
    let frames: u32 = arg("--frames").and_then(|v| v.parse().ok()).unwrap_or(120);
    let every: u32 = arg("--every").and_then(|v| v.parse().ok()).unwrap_or(10).max(1);
    let steps: u32 = arg("--steps").and_then(|v| v.parse().ok()).unwrap_or(34);
    let nudge_mm: f32 = arg("--nudge-mm").and_then(|v| v.parse().ok()).unwrap_or(0.02);
    let cross_every: u32 = arg("--cross-every").and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let p = Portable::from_bytes(&std::fs::read(&file)?).map_err(|e| anyhow::anyhow!("{file}: {e}"))?;
    let mut x = CudaExplicitBeams::from_portable(&p)?;
    let perf_both: u32 = arg("--perf-both").and_then(|v| v.parse().ok()).unwrap_or(plan::PERF_LEVELS_ONCE | plan::PERF_LEVELS_ONCE_OFFSETS);
    let perf = x.planner_mut().perf_flags() | perf_both;
    let f = fleet(&mut x)?;
    let snap = x.snapshot()?;
    println!(
        "EV fixture {file} ({} vehicles, t {:.3}) on {}; option {spec} ({order}); {frames} frames of {steps} steps, a sample every {every}; nudge {nudge_mm} mm",
        p.header.layout.spans.len(),
        p.header.t,
        x.device_name()
    );
    let runs: [(&str, u32, bool); 3] = [("ref", 0, false), ("opt", order, false), ("nudge", 0, true)];
    let mut all: Vec<Vec<Sample>> = Vec::new();
    for (name, o, nudge) in runs {
        x.restore(&snap)?;
        if nudge {
            let mut n: CudaSnapshot = x.snapshot()?;
            n.nudge_node(p.header.layout.spans[0].node_off as usize, Vec3::Y * nudge_mm * 1e-3);
            x.restore(&n)?;
        }
        x.planner_mut().set_perf_flags(perf);
        x.planner_mut().set_contact_order(o);
        let mut out = Vec::new();
        let (mut work_sum, mut work_max, mut net_rel_max, mut ang_rel_max, mut created) = (0.0, f64::MIN, 0.0f64, 0.0f64, 0usize);
        let t0 = std::time::Instant::now();
        let mut tops: Vec<u32> = Vec::new();
        for fr in 0..=frames {
            if fr % every == 0 || fr == frames {
                let k = fr / every;
                let smp = sample(&mut x, &f, k % cross_every == 0 || fr == frames)?;
                let (net, gross, ang, work) = ledger(&mut x, &f, o, perf)?;
                x.planner_mut().set_perf_flags(perf);
                x.planner_mut().set_contact_order(o);
                work_sum += work;
                work_max = work_max.max(work);
                if gross > 1e-6 {
                    net_rel_max = net_rel_max.max(net / gross);
                    ang_rel_max = ang_rel_max.max(ang / gross);
                }
                if work > 1e-3 {
                    created += 1;
                }
                let top_eff = if order & 7 == plan::CONTACT_ORDER_CAP && o != 0 { smp.top.min(order >> 3) } else { smp.top };
                println!(
                    "EV {name} frame {fr} t {:.3}: KE {:.1} J, PE {:.1} J, KE+PE {:.1} J, |P| {:.3} Ns, broken {}, bent {}, crossings {}, levels {} (owners {}); substep contact: net {net:.3e} of gross {gross:.3e} Ns, angular {ang:.3e} Nms, work {work:+.4} J",
                    p.header.t + f64::from(fr * steps) / 2040.0,
                    smp.ke,
                    smp.pe,
                    smp.ke + smp.pe,
                    smp.p.length(),
                    smp.broken,
                    smp.bent,
                    smp.cross,
                    top_eff,
                    smp.owners
                );
                tops.push(top_eff);
                out.push(smp);
            }
            if fr < frames {
                x.frame(steps)?;
            }
        }
        x.wait()?;
        println!(
            "EV {name} done in {:.1} s: substep ledger over {} samples: contact work sum {work_sum:+.3} J, max {work_max:+.4} J, samples creating > 1 mJ {created}; net/gross impulse max {net_rel_max:.2e}, angular/gross max {ang_rel_max:.2e}; levels at samples {:?}",
            t0.elapsed().as_secs_f64(),
            out.len(),
            tops
        );
        all.push(out);
    }
    // Divergence: the option from the reference, against the nudged reference's.
    let (r, o, n) = (&all[0], &all[1], &all[2]);
    for k in 0..r.len() {
        let d = |a: &Sample, b: &Sample| {
            let com = a.com.iter().zip(&b.com).map(|(p, q)| (*p - *q).length()).fold(0.0, f64::max);
            let node = a
                .pos
                .iter()
                .zip(&b.pos)
                .flat_map(|(p, q)| p.iter().zip(q).map(|(u, w)| (*u - *w).length()))
                .fold(0.0f32, f32::max);
            (com, node)
        };
        let (oc, on) = d(&o[k], &r[k]);
        let (nc, nn) = d(&n[k], &r[k]);
        println!(
            "EV spread sample {k}: option vs ref: largest car centre {:.4} m, node {:.4} m, KE {:+.1} J, broken {:+}, crossings {} / ref {}; nudge vs ref: centre {:.4} m, node {:.4} m, KE {:+.1} J, broken {:+}, crossings {}",
            oc,
            on,
            o[k].ke - r[k].ke,
            o[k].broken as i64 - r[k].broken as i64,
            o[k].cross,
            r[k].cross,
            nc,
            nn,
            n[k].ke - r[k].ke,
            n[k].broken as i64 - r[k].broken as i64,
            n[k].cross
        );
    }
    Ok(())
}
