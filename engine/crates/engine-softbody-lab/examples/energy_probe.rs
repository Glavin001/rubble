//! Where a crash scenario's energy comes from: the scenario run on the CPU reference one step
//! at a time, the mechanical energy (kinetic + gravitational + stored in the beams, as
//! `crash_reference::metrics` counts it, without the raycast wheels' springs and spin) after
//! every step, and the steps in which it rises, split by term, by beam and by node.
//!
//! `energy_probe -- ID [--set name=value ...] [--run K] [--top N] [--from MS] [--to MS]`
//!
//! Prints: per 4 ms the terms; then each step with a rise over 0.01 J (time, ΔKE, ΔPE,
//! Δelastic) and, for the `--top` largest rises, the beams whose stored energy grew most and
//! the nodes whose kinetic energy grew most (with their mass and the beams' kind, stiffness,
//! rest length, group).
use engine_softbody::crash_reference::metrics::beams::elastic;
use engine_softbody::crash_reference::{self as cr, family, Contact, CpuRunner, Jitter, Runner, DT};

const G: f64 = 9.81;

fn terms(v: &engine_softbody::explicit_beams::ExplicitBeams, x: &cr::Sample) -> (f64, f64, Vec<f64>, Vec<f64>) {
    let pos = &x.pos[0];
    let vel = &x.vel[0];
    let st = &x.beams[0];
    let ke: Vec<f64> = v.nodes.iter().zip(vel).map(|(n, u)| 0.5 * f64::from(n.mass) * f64::from(u.length_squared())).collect();
    let pe: f64 = v.nodes.iter().zip(pos).map(|(n, p)| f64::from(n.mass) * G * f64::from(p.y)).sum();
    let el: Vec<f64> = (0..v.beams.len().min(st.len())).map(|j| elastic(&v.beams, Some(v), j, st[j].rest, st[j].broken, pos)).collect();
    (ke.iter().sum(), pe, ke, el)
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let flag = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let sets: Vec<(String, String)> = a.windows(2).filter(|w| w[0] == "--set").filter_map(|w| w[1].split_once('=').map(|(k, v)| (k.to_string(), v.to_string()))).collect();
    let id = a.first().ok_or("ID")?;
    let mut s = cr::get(id).ok_or(format!("no scenario {id}"))?;
    if !sets.is_empty() {
        let (f, base) = s.family().ok_or("no family")?;
        let v = f.parse_onto(base, &sets)?;
        s = s.with_values(&v)?;
    }
    let _ = family::get;
    let run: usize = flag("--run").and_then(|x| x.parse().ok()).unwrap_or(0);
    let top: usize = flag("--top").and_then(|x| x.parse().ok()).unwrap_or(5);
    let from: f64 = flag("--from").and_then(|x| x.parse().ok()).unwrap_or(-1e9);
    let to: f64 = flag("--to").and_then(|x| x.parse().ok()).unwrap_or(1e9);
    let watch: Option<usize> = flag("--watch").and_then(|x| x.parse().ok());
    let templates =engine_softbody_authoring::crash_templates::templates_for(&s)?;
    let built = s.build(&templates, Jitter::run(run), Contact::Edge)?;
    let mut r = CpuRunner::new(&built);
    let ledger = a.iter().any(|x| x == "--ledger");
    if ledger {
        r.0.enable_ledger();
    }
    let lg = |r: &CpuRunner| r.0.ledger.as_ref().map(|l| [l.w_gravity, l.w_air, l.w_beams, l.w_self_contact, l.w_slides, l.w_contact_normal, l.w_contact_friction, l.w_ground_vertical, l.w_ground_horizontal, l.w_contact_shift, l.w_ground_shift, l.discretisation, l.mechanical(), l.elastic, l.kinetic]);
    let mut pl = lg(&r);
    let n = s.samples(&built.layout) as usize * cr::SAMPLE_STEPS as usize;
    let v0 = built.fleet[0].clone();
    let mut prev = r.sample()?;
    let (mut pk, mut pp, mut pkn, mut pel) = terms(&v0, &prev);
    let mut emin = pk + pp + pel.iter().sum::<f64>();
    let mut gain = 0.0f64;
    let mut rises: Vec<(f64, usize, f64, f64, f64, Vec<(f64, usize)>, Vec<(f64, usize)>)> = Vec::new();
    for k in 1..=n {
        r.frame(1)?;
        let x = r.sample()?;
        let (ke, pe, kn, el) = terms(&v0, &x);
        let es: f64 = el.iter().sum();
        let e = ke + pe + es;
        let t_ms = k as f64 * f64::from(DT) * 1e3;
        let de = e - (pk + pp + pel.iter().sum::<f64>());
        if k % 8 == 0 && t_ms >= from && t_ms <= to {
            println!("t {t_ms:7.1} ms  E {e:12.2}  KE {ke:12.2}  PE {pe:10.2}  el {es:10.2}  gain {gain:7.2}");
        }
        let l = lg(&r);
        if let (Some(a), Some(b)) = (l, pl) {
            if t_ms >= from && t_ms <= to {
                let d: Vec<String> = a.iter().zip(&b).map(|(x, y)| format!("{:+.2}", x - y)).collect();
                println!("ledger t {t_ms:7.2} [grav air beams self slides cnorm cfric gvert ghor cshift gshift disc | mech el ke] {}", d.join(" "));
            }
        }
        pl = l;
        if let Some(w) = watch {
            if t_ms >= from && t_ms <= to {
                let p = x.pos[0][w];
                let u = x.vel[0][w];
                println!("watch t {t_ms:7.2} node {w} m {:.3} pos {:.4?} vel {:.3?} dE {de:+.3}", v0.nodes[w].mass, p, u);
                for (ti, t) in v0.triangles.iter().enumerate() {
                    if t.nodes.contains(&(w as u32)) {
                        continue;
                    }
                    let [a0, a1, a2] = t.nodes.map(|k| x.pos[0][k as usize]);
                    let nrm = (a1 - a0).cross(a2 - a0);
                    if nrm.length() < 1e-9 {
                        continue;
                    }
                    let nrm = nrm.normalize();
                    let d = (p - a0).dot(nrm);
                    let q = p - nrm * d;
                    let inside = [(a0, a1), (a1, a2), (a2, a0)].iter().all(|(u, v)| (*v - *u).cross(q - *u).dot(nrm) >= -1e-4);
                    if inside && d.abs() < 0.15 {
                        println!("   tri {ti} nodes {:?} masses {:?} depth {d:+.4} rest {:?}", t.nodes, t.nodes.map(|k| v0.nodes[k as usize].mass), t.nodes.map(|k| v0.nodes[k as usize].pos));
                    }
                }
                for (j, b) in v0.beams.iter().enumerate().filter(|(_, b)| b.a as usize == w || b.b as usize == w) {
                    let st = x.beams[0][j];
                    let len = x.pos[0][b.a as usize].distance(x.pos[0][b.b as usize]);
                    println!("   beam {j} {:?} {}-{} k {:.3e} rest0 {:.3} rest {:.4} len {:.4} broken {} el {:.2} strength {:.0} group {}", b.kind, b.a, b.b, b.k, b.rest0, st.rest, len, st.broken, el[j], b.strength, b.group);
                }
            }
        }
        gain = gain.max(e - emin);
        emin = emin.min(e);
        if de > 0.01 && t_ms >= from && t_ms <= to {
            let mut bb: Vec<(f64, usize)> = el.iter().zip(&pel).enumerate().map(|(j, (a, b))| (a - b, j)).collect();
            bb.sort_by(|a, b| b.0.total_cmp(&a.0));
            bb.truncate(8);
            let mut nn: Vec<(f64, usize)> = kn.iter().zip(&pkn).enumerate().map(|(j, (a, b))| (a - b, j)).collect();
            nn.sort_by(|a, b| b.0.total_cmp(&a.0));
            nn.truncate(8);
            rises.push((t_ms, k, ke - pk, pe - pp, es - pel.iter().sum::<f64>(), bb, nn));
        }
        prev = x;
        (pk, pp, pkn, pel) = (ke, pe, kn, el);
    }
    let _ = prev;
    if let Some(l) = &r.0.ledger {
        println!("ledger total: grav {:.1} air {:.1} beams {:.1} self {:.1} cnorm {:.1} cfric {:.1} gvert {:.1} ghor {:.1} cshift {:.1} gshift {:.1} mech {:.1} start {:.1} beam_dissipation {:.1}", l.w_gravity, l.w_air, l.w_beams, l.w_self_contact, l.w_contact_normal, l.w_contact_friction, l.w_ground_vertical, l.w_ground_horizontal, l.w_contact_shift, l.w_ground_shift, l.mechanical(), l.start, l.beam_dissipation());
    }
    println!("gain {gain:.3} J; {} steps with a rise over 0.01 J", rises.len());
    for x in &rises {
        println!("rise t {:7.2} ms  dKE {:+9.3}  dPE {:+9.3}  del {:+9.3}  sum {:+8.3}", x.0, x.2, x.3, x.4, x.2 + x.3 + x.4);
    }
    rises.sort_by(|a, b| (b.2 + b.3 + b.4).total_cmp(&(a.2 + a.3 + a.4)));
    for x in rises.iter().take(top) {
        println!("== t {:.2} ms rise {:+.3} J", x.0, x.2 + x.3 + x.4);
        for (d, j) in &x.5 {
            let b = &v0.beams[*j];
            println!("  beam {j:5} {:?} {}-{} k {:.3e} rest0 {:.3} group {} dE {d:+.3}", b.kind, b.a, b.b, b.k, b.rest0, b.group);
        }
        for (d, i) in &x.6 {
            let nd = &v0.nodes[*i];
            println!("  node {i:5} m {:.3} pos {:?} dKE {d:+.3}", nd.mass, nd.pos);
        }
    }
    Ok(())
}
