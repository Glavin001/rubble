//! Springs and dampers for a coarse car at the fixed 2 kHz step, by the generator's own fit
//! for defined beams (the parts-only rigger's path, `gen2::parts_rig::rig`), not a second
//! implementation:
//!
//! * the coarse car becomes a `gen2::build::Car` of defined beams (`build::Fixed`): each
//!   node's real mass, each beam's yield, strength, kind, groups and limits as given;
//! * `Car::assign_springs`: a beam with no spring of its own takes its nodes' budget
//!   (Σk/m ≤ `build::NODE_BUDGET`, 8.5e6 s⁻², shared by the bilateral beams at its fuller
//!   end), the Gershgorin row cap, then the power iteration softens the beams that carry the
//!   highest mode until ω·h ≤ `build::OMEGA_H` (1.85; centred damping, damping not counted);
//! * a beam that asked for a softer spring gets it (lowering a spring never raises ω);
//! * every damper at the generator's ratio `build::ZETA` of its pair (`build::defined_damping`;
//!   push-only and bounded beams, which the generator defines with their own damping, at the
//!   same ratio here);
//! * `parts_rig::mirror_springs`: a mirrored pair of beams takes the lower spring of the two.

use super::coarse::*;
use crate::authoring::gen2::body2::MOUNT_LIMIT_K;
use crate::authoring::gen2::build::{self, Beam, Car, Fixed, FixedKind, Part, Role, Tri, Wheel};
use crate::authoring::gen2::parts_rig::mirror_springs;
use crate::authoring::gen2::rig::Rig;
use engine_softbody::explicit_beams::MIN_REST;
use glam::Vec3;
use std::collections::HashMap;

/// A coarse car's rig: the generator's car, fitted.
pub struct Fitted {
    pub rig: Rig,
    /// Each hub node's share of its raycast wheel (kg), as the solver adds it.
    pub hub_extra: HashMap<usize, f32>,
    pub report: FitReport,
}

/// One beam in the report.
#[derive(Clone, Debug)]
pub struct BeamNote {
    pub a: String,
    pub b: String,
    /// Fitted spring (N/m) and what the budget asked for before the step's bound (N/m).
    pub k: f32,
    pub k_rule: f32,
    pub len: f32,
}

/// What the fit did.
#[derive(Clone, Debug, Default)]
pub struct FitReport {
    /// The highest spring mode (ω_max·h) after the fit.
    pub omega_h: f32,
    /// The stiffest and the softest beams (by spring), five each.
    pub stiffest: Vec<BeamNote>,
    pub softest: Vec<BeamNote>,
    /// Beams the step's bound softened below their budget (more than 1 %).
    pub softened: usize,
    /// Beams given their own (softer) requested spring.
    pub requested: usize,
    /// Mirrored beams lowered to their twin's spring.
    pub mirrored: usize,
    /// The largest Σk/m (s⁻²) at a node over the beams that share the budget (NORMAL), and
    /// over all its beams, with the node's name.
    pub max_k_over_m: (String, f64),
    pub max_k_over_m_all: (String, f64),
    /// Beams whose yield in compression comes later than the solver's least rest length
    /// (`MIN_REST`, 0.1 m): L − F_y/k ≤ MIN_REST, so the rest length locks at MIN_REST
    /// before the force reaches the yield (name pair, length, shortening to yield).
    pub min_rest_locked: Vec<(String, f32, f32)>,
}

/// A coarse part's place in the generator's car: one of its standard parts by name
/// (`body`, `door_FL`, ...), else a definition part of its own (`Part::Engine` with `sub`,
/// as the parts-only rigger writes its parts).
pub fn unit(part: &str) -> (Part, Option<String>) {
    match Part::ALL
        .iter()
        .find(|p| p.name().strip_prefix("gen2_") == Some(part))
    {
        Some(&p) => (p, None),
        None => (Part::Engine, Some(part.to_string())),
    }
}

/// A part's JBeam part name before the emitter's rename (`gen2_<part>`).
pub fn gen2_name(part: &str) -> String {
    format!("gen2_{part}")
}

fn role(r: BeamRole) -> Role {
    match r {
        BeamRole::Structure => Role::Rail,
        BeamRole::Brace => Role::Web,
        BeamRole::Panel => Role::Sheet,
        BeamRole::Mount => Role::Mount,
        BeamRole::Hinge => Role::Hinge,
        BeamRole::Latch => Role::Bolt,
        BeamRole::Stop => Role::Bearing,
    }
}

fn wheel_name(n: &str) -> &'static str {
    match n {
        "FL" => "FL",
        "FR" => "FR",
        "RL" => "RL",
        "RR" => "RR",
        // (`build::Wheel` names are static; a converter's other names live for the run)
        _ => Box::leak(n.to_string().into_boxed_str()),
    }
}

fn mu(m: &[f32], b: &Beam) -> f32 {
    m[b.a] * m[b.b] / (m[b.a] + m[b.b])
}

/// The generator's car for a (validated) coarse car, before the fit.
pub fn car_of(cc: &CoarseCar) -> (Rig, HashMap<usize, f32>) {
    let mut r = Rig {
        car: Car::default(),
        member: Vec::new(),
        skin: Vec::new(),
        axle_f: 0.0,
    };
    let parts: HashMap<&str, &CoarsePart> = cc.parts.iter().map(|p| (p.name.as_str(), p)).collect();
    let mut id: HashMap<&str, usize> = HashMap::new();
    for n in &cc.nodes {
        let (part, sub) = unit(&n.part);
        let p = Vec3::new(n.pos[0] as f32, n.pos[1] as f32, n.pos[2] as f32);
        let i = r.car.node(&n.name, r.to_jbeam(p), part);
        r.member.push(None);
        r.skin.push(false);
        let nd = &mut r.car.nodes[i];
        nd.sub = sub;
        nd.mass = n.mass as f32;
        nd.fixed_mass = n.mass as f32;
        nd.self_collision = n.contact;
        if !n.contact {
            nd.opts.push(("collision".into(), serde_json::json!(false)));
        }
        if parts[n.part.as_str()].class == PartClass::Tyre {
            nd.opts.push(("frictionCoef".into(), serde_json::json!(0.0)));
        } else if let Some(mu) = cc.friction {
            nd.opts.push(("frictionCoef".into(), serde_json::json!(mu)));
        }
        if let Some(g) = parts[n.part.as_str()]
            .self_group
            .as_deref()
            .filter(|g| *g != n.part)
        {
            // (the self-collision group first: the loader's self group is a node's first)
            nd.opts
                .push(("group".into(), serde_json::json!([g, gen2_name(&n.part)])));
        }
        id.insert(n.name.as_str(), i);
    }
    let m: Vec<f32> = r.car.nodes.iter().map(|n| n.mass).collect();
    for b in &cc.beams {
        let (part, sub) = unit(&b.part);
        let j = r
            .car
            .beam(id[b.a.as_str()], id[b.b.as_str()], role(b.role), part);
        let kind = match b.kind {
            BeamKind::Normal => FixedKind::Normal,
            BeamKind::Support => FixedKind::Support,
            BeamKind::Bounded { travel, limit_k } => {
                let lk = limit_k.map_or(MOUNT_LIMIT_K, |k| k as f32);
                let bm = &r.car.beams[j];
                FixedKind::Bounded {
                    travel: travel as f32,
                    limit_k: lk,
                    limit_c: 2.0 * build::ZETA * (lk * mu(&m, bm)).sqrt(),
                }
            }
        };
        let bm = &mut r.car.beams[j];
        bm.sub = sub;
        bm.strength = b.break_n.map_or(f32::INFINITY, |x| x as f32);
        bm.break_group = b.break_group.clone();
        r.car.fixed.insert(
            j,
            Fixed {
                k: None,
                c: 0.0,
                deform: b.yield_n.map_or(f32::INFINITY, |x| x as f32),
                kind,
                limit_expansion: b.deform_limit_expansion.unwrap_or(0.0) as f32,
                deform_group: b
                    .deform_group
                    .as_ref()
                    .map(|d| (d.name.clone(), d.trigger_ratio as f32)),
            },
        );
        if let Some(t) = b.tension_yield_n {
            r.car.crush_keys.entry(j).or_default()
                .insert("rubbleTensionYield".into(), serde_json::json!(t));
        }
        if b.break_at_expansion {
            r.car.crush_keys.entry(j).or_default()
                .insert("rubbleBreakAtExpansion".into(), serde_json::Value::Bool(true));
        }
        if let Some(sites) = &b.sheet_sites {
            let props = r.car.crush_keys.entry(j).or_default();
            match sites {
                SheetSites::Edge(g) => {
                    props.insert("breakGroup".into(), serde_json::json!(g));
                }
                SheetSites::Follows(gs) => {
                    props.insert("breakGroup".into(), serde_json::json!(gs));
                    props.insert("breakGroupType".into(), serde_json::json!(1));
                }
            }
        }
        if let Some(d) = b.deform_limit {
            r.car.fixed_limits.insert(j, (d as f32, f32::INFINITY));
        }
        if let Some(p) = b.precompression {
            r.car.precomp.insert(j, p as f32);
        }
    }
    for t in &cc.triangles {
        let (part, sub) = unit(&t.part);
        let n = [0, 1, 2].map(|k| id[t.nodes[k].as_str()]);
        r.car.tris.push(Tri {
            n,
            part,
            group: t.break_group.clone(),
            sub,
            inner: t.inner,
        });
    }
    let mut hub_extra: HashMap<usize, f32> = HashMap::new();
    for w in &cc.wheels {
        let (n1, n2) = (id[w.hub[0].as_str()], id[w.hub[1].as_str()]);
        r.car.wheels.push(Wheel {
            name: wheel_name(&w.name),
            n1,
            n2,
            arm: w.arm.as_deref().map_or(n1, |a| id[a]),
            dir: if w.center[0] >= 0.0 { 1.0 } else { -1.0 },
            size: Some((w.radius as f32, w.width as f32)),
        });
        for n in [n1, n2] {
            *hub_extra.entry(n).or_insert(0.0) += 0.5 * w.mass as f32;
        }
    }
    // (one raycastWheelMass for the section; the emitter writes each wheel's own on its row)
    r.car.raycast_wheel_kg = cc.wheels.first().map(|w| w.mass as f32);
    let rf = &cc.refs;
    r.car.refs = [&rf.origin, &rf.back, &rf.left, &rf.up].map(|n| id[n.as_str()]);
    r.car.tri_aero = cc.tri_aero.map(|a| (a[0] as f32, a[1] as f32));
    // The parts-only rigger's settings, at the cars' node budget.
    r.car.centred_damping = true;
    r.car.stops_in_bound = false;
    r.car.row_cap_contact_only = false;
    r.car.node_budget = node_budget();
    r.car.node_budget_at = front_budget(cc);
    r.car.omega_limit = Some(build::OMEGA_H);
    (r, hub_extra)
}

/// The nodes' Σk/m budget (s⁻²): `build::NODE_BUDGET`, or `FE_NODE_BUDGET` (off by default), a
/// reference's own level for a twin (its body nodes' median Σk/m, `kit_stiffness`). The step's
/// bound (ω·h ≤ `build::OMEGA_H`) still softens whatever the budget lets past it.
pub fn node_budget() -> f32 {
    build::env_f("FE_NODE_BUDGET", build::NODE_BUDGET).max(1.0)
}

/// `FE_NODE_BUDGET_FRONT=B` (off by default): the body's nodes ahead of the front axle take the
/// budget B (s⁻²), the rest `node_budget()`. A twin's reference can run its front frame at a
/// higher Σk/m than the rest of its body (`kit_stiffness` prints a plate's median); this fits
/// the twin's front to it without stiffening its cabin. The step's bound still applies.
fn front_budget(cc: &CoarseCar) -> Vec<f32> {
    let Some(b) = std::env::var("FE_NODE_BUDGET_FRONT").ok().and_then(|v| v.parse::<f32>().ok()).filter(|v| *v > 0.0) else {
        return Vec::new();
    };
    let Some(axle) = cc.wheels.iter().map(|w| w.center[2]).reduce(f64::max) else {
        return Vec::new();
    };
    let mut out = vec![0.0; cc.nodes.len()];
    for (i, n) in cc.nodes.iter().enumerate() {
        if n.pos[2] > axle && n.part == "body" {
            out[i] = b;
        }
    }
    out
}

/// Fit a (validated) coarse car: see the module docs.
pub fn fit(cc: &CoarseCar) -> Fitted {
    let (mut r, hub_extra) = car_of(cc);
    r.car.assign_springs(&hub_extra);
    let m: Vec<f32> = (0..r.car.nodes.len())
        .map(|i| r.car.nodes[i].mass + hub_extra.get(&i).copied().unwrap_or(0.0))
        .collect();
    let mut requested = 0;
    // FE_RUBBER_MOUNTS=K,ZETA (off; a measurement): the beams that ask their own spring (the
    // engine's rubber mounts, `hardware`) take K N/m each and dampers at ZETA of their pair
    // instead of the 5e5 N/m and the generator's 0.04: a rubber mount's stiffness and its loss
    // (ζ about half the rubber's loss factor, 0.1-0.3), so it gives up part of what it takes
    let rubber: Option<(f32, f32)> = std::env::var("FE_RUBBER_MOUNTS").ok().and_then(|v| {
        let (k, z) = v.split_once(',')?;
        Some((k.parse().ok()?, z.parse().ok()?))
    });
    for (j, b) in cc.beams.iter().enumerate() {
        let bm = &mut r.car.beams[j];
        let normal = matches!(b.kind, BeamKind::Normal);
        let asked = b.k.map(|k| rubber.map_or(k as f32, |r| r.0));
        if let Some(k) = asked.filter(|&k| k < bm.k) {
            requested += 1;
            bm.k = k;
            bm.c = match rubber {
                Some((_, z)) if normal => 2.0 * z * (k * mu(&m, bm)).sqrt(),
                _ => build::defined_damping(0.0, normal, k, mu(&m, bm)),
            };
        }
        if !normal {
            // (the generator's ratio on the push-only and bounded beams too)
            bm.c = build::defined_damping(0.0, true, bm.k, mu(&m, bm));
        }
        // A bounded beam's limit spring, when not given, is never below its own spring: a
        // softer one is a force drop at the bound (`lint::energy_bombs`).
        if let BeamKind::Bounded { limit_k: None, .. } = b.kind {
            let (k, mu_j) = (bm.k, mu(&m, bm));
            if let Some(Fixed {
                kind:
                    FixedKind::Bounded {
                        limit_k, limit_c, ..
                    },
                ..
            }) = r.car.fixed.get_mut(&j)
            {
                if *limit_k < k {
                    *limit_k = k;
                    *limit_c = 2.0 * build::ZETA * (k * mu_j).sqrt();
                }
            }
        }
    }
    let mirrored = mirror_springs(&mut r);
    let report = report(cc, &r.car, &m, requested, mirrored);
    Fitted {
        rig: r,
        hub_extra,
        report,
    }
}

fn report(cc: &CoarseCar, car: &Car, m: &[f32], requested: usize, mirrored: usize) -> FitReport {
    let len: Vec<f32> = car
        .beams
        .iter()
        .map(|b| car.p(b.a).distance(car.p(b.b)))
        .collect();
    let note = |j: usize| BeamNote {
        a: cc.beams[j].a.clone(),
        b: cc.beams[j].b.clone(),
        k: car.beams[j].k,
        k_rule: car.k_rule.get(j).copied().unwrap_or(f32::NAN),
        len: len[j],
    };
    let mut order: Vec<usize> = (0..car.beams.len()).collect();
    order.sort_by(|&x, &y| car.beams[y].k.total_cmp(&car.beams[x].k).then(x.cmp(&y)));
    let stiffest = order.iter().take(5).map(|&j| note(j)).collect();
    let softest = order.iter().rev().take(5).map(|&j| note(j)).collect();
    // (below its budget and below its own request, if any)
    let softened = (0..car.beams.len())
        .filter(|&j| {
            let asked = cc.beams[j].k.map_or(f32::INFINITY, |k| k as f32);
            car.beams[j].k < 0.99 * car.k_rule.get(j).copied().unwrap_or(0.0).min(asked)
        })
        .count();
    let (mut normal, mut all) = (vec![0.0f64; m.len()], vec![0.0f64; m.len()]);
    for (j, b) in car.beams.iter().enumerate() {
        for e in [b.a, b.b] {
            all[e] += b.k as f64;
            if matches!(cc.beams[j].kind, BeamKind::Normal) {
                normal[e] += b.k as f64;
            }
        }
    }
    let worst = |s: &[f64]| {
        (0..m.len())
            .map(|i| (s[i] / m[i] as f64, i))
            .fold((0.0, 0), |a, x| if x.0 > a.0 { x } else { a })
    };
    let (wn, iw) = worst(&normal);
    let (wa, ia) = worst(&all);
    let min_rest_locked = car
        .beams
        .iter()
        .enumerate()
        .filter(|(j, b)| {
            b.deform.is_finite() && b.k > 0.0 && matches!(cc.beams[*j].kind, BeamKind::Normal)
        })
        .filter_map(|(j, b)| {
            let to_yield = b.deform / b.k;
            (len[j] - to_yield <= MIN_REST).then(|| {
                (
                    format!("{}-{}", cc.beams[j].a, cc.beams[j].b),
                    len[j],
                    to_yield,
                )
            })
        })
        .collect();
    FitReport {
        omega_h: car.omega_h,
        stiffest,
        softest,
        softened,
        requested,
        mirrored,
        max_k_over_m: (car.nodes[iw].name.clone(), wn),
        max_k_over_m_all: (car.nodes[ia].name.clone(), wa),
        min_rest_locked,
    }
}

impl FitReport {
    /// The report as text, one fact a line.
    pub fn text(&self) -> String {
        let row = |b: &BeamNote| {
            format!(
                "    {}-{}: k {:.3e} N/m (budget {:.3e}), {:.3} m, k·L {:.3e} N",
                b.a,
                b.b,
                b.k,
                b.k_rule,
                b.len,
                b.k * b.len
            )
        };
        let mut s = format!(
            "fit: omega_max*h {:.3} (bound {})\n",
            self.omega_h,
            build::OMEGA_H
        );
        s += &format!(
            "  sum k/m: largest {:.3e} s^-2 at {} over the NORMAL beams (budget {:.2e}), {:.3e} at {} over all beams\n",
            self.max_k_over_m.1,
            self.max_k_over_m.0,
            node_budget(),
            self.max_k_over_m_all.1,
            self.max_k_over_m_all.0
        );
        s += &format!(
            "  {} beams softened by the step's bound, {} at their own softer request, {} lowered to their mirror twin\n",
            self.softened, self.requested, self.mirrored
        );
        s += "  stiffest:\n";
        s += &self.stiffest.iter().map(row).collect::<Vec<_>>().join("\n");
        s += "\n  softest:\n";
        s += &self.softest.iter().map(row).collect::<Vec<_>>().join("\n");
        s += &format!(
            "\n  {} beams cannot yield in compression before the rest length locks at {MIN_REST} m",
            self.min_rest_locked.len()
        );
        for (n, l, d) in self.min_rest_locked.iter().take(20) {
            s += &format!("\n    {n}: {l:.3} m long, yields after {d:.3} m of shortening");
        }
        if self.min_rest_locked.len() > 20 {
            s += &format!("\n    ... and {} more", self.min_rest_locked.len() - 20);
        }
        s.push('\n');
        s
    }
}
