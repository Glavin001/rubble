//! `reduce_report.json`: the classification, the node budget per group, the mass, CG and
//! inertia against the summary, beams per node, the topology checks, every rulebook row
//! the reduction can evaluate (`fe-import-rules.md` §10: id, value, band, pass), every
//! substitution and everything dropped.

use super::classify::{Classification, Decision, Host, Kind};
use super::coarse::{BeamKind, BeamRole, CoarseCar};
use super::connect::{zone_at, Topo};
use super::draft::Draft;
use super::hardware::{Site, SiteKind};
use super::mass::MassReport;
use super::nodes::Cands;
use super::skin::SkinReport;
use super::summary::Summary;
use engine_vehiclegen::crash::Zone;
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize)]
pub struct Rule {
    pub id: String,
    pub quantity: String,
    pub value: String,
    pub band: String,
    /// None: reported, no pass band.
    pub pass: Option<bool>,
}

#[derive(Clone, Debug, Serialize)]
pub struct GroupRow {
    pub name: String,
    pub kind: Kind,
    pub fe_parts: usize,
    pub kg: f64,
    pub nodes: usize,
    pub node_kg_p50: f64,
    pub node_kg_min: f64,
    pub node_kg_max: f64,
}

/// One body's or frame's nodes by use: its count (rulebook N2), its structure and skin
/// shares, each seed kind the placement took (units: an off-centre node and its image count
/// two) and the fill the farthest-point sample placed.
#[derive(Clone, Debug, Default, Serialize)]
pub struct NodeUse {
    pub group: String,
    pub count: usize,
    pub structure: usize,
    pub skin: usize,
    pub fill: usize,
    pub by: Vec<(String, usize)>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub format: u32,
    pub model: String,
    pub car: String,
    /// Per class: parts and kg.
    pub classes: BTreeMap<String, (usize, f64)>,
    pub groups: Vec<GroupRow>,
    pub driven: String,
    /// A body on a ladder frame: frame, cab, bed and the evidence (rulebook §12.t).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub body_on_frame: Option<super::classify::BodyOnFrame>,
    /// Facts about the deck (an asymmetric deck: a door welded shut on one side).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub deck_notes: Vec<String>,
    pub mass: MassReport,
    pub counts: BTreeMap<String, usize>,
    /// Beams at a node (all its beams) -> nodes with that many.
    pub beams_per_node: BTreeMap<usize, usize>,
    pub topology: Vec<Topo>,
    pub sites: Vec<Site>,
    pub rules: Vec<Rule>,
    pub substitutions: Vec<String>,
    pub dropped: Vec<(String, f64)>,
    pub decisions: Vec<Decision>,
    /// The collision skin per part, against the v1 hull.
    pub skin: SkinReport,
    /// The strength module's rows and the station-force table.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strength: Option<super::strength_wire::StrengthReport>,
    /// The node budget per part and the rules it yields.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget: Option<super::budget::Budget>,
    /// The bumpers' strengths and the stops' gaps and yields (`hardware::after_strength`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub front: Option<super::hardware::FrontReport>,
    /// Each lump's parked sag on its mounts (P16, `lump_sag`).
    pub lump_sag: Vec<super::lump_sag::LumpSag>,
    /// Where each body's and frame's nodes went, by use (`reduce::node_use`).
    pub node_use: Vec<NodeUse>,
    /// Failed band rules the hints file waives: (id, quantity, value, band, reason).
    pub waived: Vec<(String, String, String, String, String)>,
    /// Failed band rules nothing waives (the conversion fails on them).
    pub failed: Vec<String>,
}

fn p50(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn rule(id: &str, q: &str, value: String, band: &str, pass: Option<bool>) -> Rule {
    Rule { id: id.into(), quantity: q.into(), value, band: band.into(), pass }
}

/// Rulebook N8 on the side frame (`members::side_frame`, `connect::side_frame`): each side-frame
/// member found, its section's depth and its nodes a side (both rows), and the joints gusseted.
/// Reported, not judged: a member the finder misses is the FE section's (its cell read as strips),
/// not a placement the rule can make.
pub fn side_frame_rule(sf: &super::members::SideFrame, nodes_a_side: &[usize], joints: usize) -> Rule {
    let v: Vec<String> = sf.members.iter().zip(nodes_a_side).map(|(m, n)| format!("{:?} {:.2} m deep {n} nodes", m.kind, m.depth)).chain(sf.shallow.iter().map(|(k, dp)| format!("{k:?} {dp:.2} m deep: one row"))).collect();
    rule("N8", "side frame: members on two rows of their own section (depth >= 0.08 m), nodes a side; joints gusseted", format!("{}; {joints} of {} joints", v.join(", "), sf.joints.len()), "reported", None)
}

#[allow(clippy::too_many_arguments)]
pub fn report(
    s: &Summary,
    cls: &Classification,
    d: &Draft,
    car: &CoarseCar,
    sites: &[Site],
    mass: MassReport,
    topology: Vec<Topo>,
    skin: SkinReport,
    driven: String,
    cands: &[Option<Cands>],
) -> Report {
    let mut classes: BTreeMap<String, (usize, f64)> = BTreeMap::new();
    for dc in &cls.decisions {
        let e = classes.entry(format!("{:?}", dc.class).to_lowercase()).or_insert((0, 0.0));
        e.0 += 1;
        e.1 += dc.kg;
    }
    let groups: Vec<GroupRow> = cls
        .groups
        .iter()
        .enumerate()
        .map(|(g, gr)| {
            let mut m: Vec<f64> = d.of(g).iter().map(|&i| d.nodes[i].mass).collect();
            GroupRow {
                name: gr.name.clone(),
                kind: gr.kind,
                fe_parts: gr.parts.len(),
                kg: gr.mass_kg,
                nodes: m.len(),
                node_kg_min: m.iter().copied().fold(f64::MAX, f64::min),
                node_kg_max: m.iter().copied().fold(0.0, f64::max),
                node_kg_p50: p50(&mut m),
            }
        })
        .collect();
    let mut deg = vec![0usize; d.nodes.len()];
    for b in &d.beams {
        deg[b.a] += 1;
        deg[b.b] += 1;
    }
    let mut beams_per_node = BTreeMap::new();
    for x in deg {
        *beams_per_node.entry(x).or_insert(0) += 1;
    }
    let mut counts = BTreeMap::new();
    counts.insert("nodes".into(), car.nodes.len());
    counts.insert("beams".into(), car.beams.len());
    counts.insert("triangles".into(), car.triangles.len());
    counts.insert("wheels".into(), car.wheels.len());
    counts.insert("skin_nodes_left_out".into(), skin.left_out.len());
    counts.insert("rigidifiers".into(), d.rigid.len());
    let mut rules = rules(cls, d, car, sites, &mass, &topology, cands);
    rules.extend(skin_rules(&skin));
    let physical_braces = d.rigid.iter().filter(|&&i| d.nodes[i].contact).count();
    let mut subs = vec![
        "wheels: raycast wheels at the summary's axles (centres symmetric per axle) with the FE tyres' and rims' mass, on 4-node hubs held by 8 links (rulebook: 6 named members)".to_string(),
        format!("collision skin: {} (one patch per part on the FE outer surface; glass stands in as skin; open underneath)", skin.method),
        "yield: a placeholder by group and zone (connect::yield_for) until the strength module sets each member's from its section".into(),
        "hardware strengths: the rulebook's defaults (the FE models give none)".into(),
        if physical_braces == 0 {
            format!("rigidifiers: {} nodes 0.22 m behind the closures' and bumpers' skin carry {:.1} kg taken from their groups' nodes", d.rigid.len(), mass.rigidifier_kg)
        } else {
            format!("rigidifiers: {} nodes carry {:.1} kg from their groups, including {physical_braces} colliding braces on the reinforcement's rear wall", d.rigid.len(), mass.rigidifier_kg)
        },
        "trim (interior, glass, seats' foam, wiring ...): mass only, on the nodes of the group it is joined to".into(),
        "lumps: 8 nodes at the centroid ± the standard deviation of their FE nodes; lumps joined together are one".into(),
    ];
    if !mass.topped_up.is_empty() {
        subs.push(format!("{} nodes under 0.2 kg topped up from their group's nearest node ({:.2} kg in all)", mass.topped_up.len(), mass.topped_up.iter().map(|x| x.1).sum::<f64>()));
    }
    for st in sites.iter().filter(|x| !x.from_fe) {
        subs.push(format!("site {}: no FE join, the rulebook's layout at ({:.2}, {:.2}, {:.2})", st.name, st.at[0], st.at[1], st.at[2]));
    }
    let dropped: Vec<(String, f64)> = cls
        .host
        .iter()
        .enumerate()
        .filter(|(p, h)| **h == Host::None && s.part_node_mass(*p) > 0.0)
        .map(|(p, _)| (format!("{} {}", s.model.parts[p].id, s.model.parts[p].name), s.part_node_mass(p)))
        .collect();
    Report {
        format: 1,
        model: s.model.name.clone(),
        car: car.name.clone(),
        classes,
        groups,
        driven,
        body_on_frame: cls.body_on_frame.clone(),
        deck_notes: cls.deck_notes.clone(),
        mass,
        counts,
        beams_per_node,
        topology,
        sites: sites.to_vec(),
        rules,
        substitutions: subs,
        dropped,
        decisions: cls.decisions.clone(),
        skin,
        strength: None,
        budget: None,
        front: None,
        lump_sag: Vec::new(),
        node_use: Vec::new(),
        waived: Vec::new(),
        failed: Vec::new(),
    }
}

fn rules(cls: &Classification, d: &Draft, car: &CoarseCar, sites: &[Site], mass: &MassReport, topo: &[Topo], cands: &[Option<Cands>]) -> Vec<Rule> {
    let mut r = Vec::new();
    let band = |x: f64, lo: f64, hi: f64| Some(x >= lo && x <= hi);
    let n = car.nodes.len() as f64;
    // N1's band for the parts this car has: the sum of their own bands (N2-N4: the study's
    // 460-680 counts seats, exhaust, radiator, tank, fenders and wheel nodes, which a
    // converted car carries as mass on the parts they are joined to)
    let (mut n_lo, mut n_hi) = (d.rigid.len() as f64, d.rigid.len() as f64);
    for (g, gr) in cls.groups.iter().enumerate() {
        let own = d.of(g).into_iter().filter(|i| !d.rigid.contains(i)).count() as f64;
        let (lo, hi) = match super::bumper::bands(gr.kind, &gr.name, gr.mass_kg) {
            Some((b, _)) => (b[0], b[1]),
            None => (own, own),
        };
        n_lo += lo;
        n_hi += hi;
    }
    r.push(rule("N1", "nodes (band: the sum of the parts' bands; the study's whole car 460-680)", format!("{n}"), &format!("{n_lo}-{n_hi}"), band(n, n_lo, n_hi)));
    let total = mass.coarse_kg;
    for (g, gr) in cls.groups.iter().enumerate() {
        let ns: Vec<usize> = d.of(g).into_iter().filter(|i| !d.rigid.contains(i)).collect();
        let c = ns.len() as f64;
        let mut m: Vec<f64> = ns.iter().map(|&i| d.nodes[i].mass).collect();
        let mp = p50(&mut m);
        let (cb, mb) = match super::bumper::bands(gr.kind, &gr.name, gr.mass_kg) {
            Some((c, m)) => (Some((c[0], c[1])), Some((m[0], m[1]))),
            None => (None, None),
        };
        if let Some((lo, hi)) = cb {
            r.push(rule(if gr.kind == Kind::Body { "N2" } else { "N3" }, &format!("{} nodes", gr.name), format!("{c}"), &format!("{lo}-{hi}"), band(c, lo, hi)));
        }
        if let (Some((lo, hi)), Some((clo, chi))) = (mb, cb) {
            // rulebook N5's FE column: it follows from N2-N3 and the part's real mass, so the
            // band takes in the real mass over the count band ([m / count_hi, m / count_lo])
            let m = gr.mass_kg;
            // Judged on the mean: a node carries the FE mass nearest it (M4, M5), so the skin's
            // nodes on an outer panel are lighter than the members' behind them; raising them
            // to the census p50 moved the five cars' CG 31-46 mm and their inertia up to +21 %
            // (fe-import-rules.md N5). The p50 is reported.
            let (lo2, hi2) = (lo.min(m / chi), hi.max(m / clo));
            let mean = ns.iter().map(|&i| d.nodes[i].mass).sum::<f64>() / ns.len().max(1) as f64;
            r.push(rule("N5", &format!("{} node kg mean (census {lo}-{hi}; real {m:.1} kg over {clo}-{chi} nodes)", gr.name), format!("{mean:.2}"), &format!("{lo2:.2}-{hi2:.2}"), band(mean, lo2, hi2)));
            r.push(rule("N5", &format!("{} node kg p50 (census {lo}-{hi})", gr.name), format!("{mp:.2}"), "reported", None));
        }
        if gr.kind == Kind::Lump || gr.kind == Kind::Subframe {
            // 8 corners at the lump's real extent, a centre and at most 4 axis nodes, so its
            // mass, centre and second moments are its FE nodes' (`mass::lump_frame`)
            r.push(rule("N4", &format!("{} nodes, kg each p50", gr.name), format!("{c}, {mp:.1}"), "8 corners + centre (+ 0-4 axis nodes)", Some((9.0..=13.0).contains(&c))));
        }
        if let Some(cd) = &cands[g] {
            let dist: Vec<f64> = ns.iter().map(|&i| cd.grid.dist(d.p(i), 0.2)).collect();
            let near = dist.iter().filter(|&&x| x <= 0.02).count() as f64 / dist.len().max(1) as f64;
            let far = dist.iter().filter(|&&x| x > 0.05).count();
            if std::env::var("FE_N6_DEBUG").is_ok() {
                for (k, &x) in dist.iter().enumerate().filter(|(_, &x)| x > 0.05) {
                    eprintln!("N6 {}: {} {:.3} m at {:.2}", gr.name, d.nodes[ns[k]].name, x, d.p(ns[k]));
                }
            }
            r.push(rule("N6", &format!("{} nodes within 2 cm of its FE surface; over 5 cm", gr.name), format!("{:.0} %; {far}", 100.0 * near), ">= 80 %; 0", Some(near >= 0.8 && far == 0)));
        }
    }
    // N9: nearest-neighbour p50 in the body
    let body = d.of(0);
    let mut nn: Vec<f64> = body.iter().map(|&a| body.iter().filter(|&&b| b != a).map(|&b| d.len(a, b)).fold(f64::MAX, f64::min)).collect();
    let v = p50(&mut nn);
    r.push(rule("N9", "body nearest-neighbour p50 (m)", format!("{v:.3}"), "0.16-0.22", band(v, 0.16, 0.22)));
    let flat: usize = topo.iter().map(|t| t.flat_nodes.len()).sum();
    // judged on the finished car (the skin's nodes and the holds in), as B3
    let nt = no_tetra_nodes(d);
    let tet = nt.len();
    let names = if nt.is_empty() { String::new() } else { format!(" ({})", nt.iter().take(6).cloned().collect::<Vec<_>>().join(", ")) };
    r.push(rule("B2", "sheet nodes in no non-flat beamed tetrahedron", format!("{tet}{names}"), "0", Some(tet == 0)));
    let _ = flat;
    let flat = flat_nodes(d);
    r.push(rule("B3", "sheet nodes whose own part's beams spread under 0.02 (built to 0.03)", if flat.is_empty() { "0".into() } else { format!("{} ({})", flat.len(), flat.iter().take(8).cloned().collect::<Vec<_>>().join(", ")) }, "0", Some(flat.is_empty())));
    let in_body = |b: &super::draft::DBeam| d.nodes[b.a].group == 0 && d.nodes[b.b].group == 0;
    let bb = d.beams.iter().filter(|b| in_body(b)).count() as f64;
    let bpn = bb / body.len().max(1) as f64;
    r.push(rule("B4", "body beams per node", format!("{bpn:.2}"), "5.0-5.8", band(bpn, 5.0, 5.8)));
    let tall = super::connect::cabin_scale(cls);
    let long = d.beams.iter().filter(|b| in_body(b) && b.role == BeamRole::Brace && d.len(b.a, b.b) > 0.9 * tall && zone_at(cls, 0.5 * (d.p(b.a) + d.p(b.b))) == Zone::Cabin).count();
    r.push(rule("B6", &format!("body braces over {:.2} m (0.9 m x the cabin's height over 1.07 m) in the cabin", 0.9 * tall), format!("{long}"), "<= 6", Some(long <= 6)));
    let short = d.beams.iter().filter(|b| d.len(b.a, b.b) < 0.12).count();
    r.push(rule("B10", "beams under 0.12 m", format!("{short}"), "0", Some(short == 0)));
    let sup = car.beams.iter().filter(|b| b.kind == BeamKind::Support).count() as f64 / car.beams.len().max(1) as f64;
    r.push(rule("B12", "SUPPORT share", format!("{:.1} %", 100.0 * sup), "7-11 %", band(100.0 * sup, 7.0, 11.0)));
    let me = 100.0 * (mass.coarse_kg / mass.summary_kg - 1.0);
    r.push(rule("M1", "mass error", format!("{me:+.6} %"), "+-3 %", Some(me.abs() <= 3.0)));
    // M2, M3, W6: the shares of the real car. Rulebook M4 (hard) makes every coarse part's
    // mass its FE parts' own, so a converted car's split is the FE model's: the band is the
    // FE model's own share (± 0.5 points), the census's BeamNG band beside it for comparison
    // (five FE cars' bodies are 27-47 % of their mass, their closures 7-11 %: the census's
    // bands describe hand-made BeamNG cars, not these)
    let kg = |f: &dyn Fn(Kind) -> bool| car.nodes.iter().zip(&d.nodes).filter(|(_, dn)| f(d.groups[dn.group].kind)).map(|(n, _)| n.mass).sum::<f64>();
    let fe = |f: &dyn Fn(Kind) -> bool| cls.groups.iter().filter(|g| f(g.kind)).map(|g| g.mass_kg).sum::<f64>();
    let share = |x: f64| 100.0 * x / total;
    let fe_share = |x: f64| 100.0 * x / mass.summary_kg;
    let mut split = |id: &str, what: &str, census: &str, f: &dyn Fn(Kind) -> bool, extra: f64, fe_extra: f64| {
        let (c, e) = (share(kg(f) + extra), fe_share(fe(f) + fe_extra));
        r.push(rule(id, &format!("{what} share of the mass (census {census})"), format!("{c:.1} %"), &format!("FE {e:.1} +-0.5 %"), band(c, e - 0.5, e + 0.5)));
    };
    split("M2", "body", "23-38 %", &|k| k == Kind::Body, 0.0, 0.0);
    split("M3", "closures'", "9-11 %", &|k| matches!(k, Kind::Door | Kind::Hood | Kind::Trunk), 0.0, 0.0);
    let wheels: f64 = car.wheels.iter().map(|w| w.mass).sum();
    let fe_wheels: f64 = cls.wheels.iter().map(|w| w.wheel_kg).sum();
    split("W6", "running gear's (hubs, subframes, tyres and rims)", "17-19 % without tyres", &|k| matches!(k, Kind::Hub(_) | Kind::Subframe), wheels, fe_wheels);
    let eng = share(car.nodes.iter().filter(|x| x.part == "engine").map(|x| x.mass).sum::<f64>());
    let fe_eng = fe_share(cls.groups.iter().filter(|g| g.name == "engine").map(|g| g.mass_kg).sum::<f64>());
    r.push(rule("M3", "engine's share (with what is joined to it; census 10-13 %, driveline 4-5 %)", format!("{eng:.1} %"), &format!("FE {fe_eng:.1} +-0.5 %"), band(eng, fe_eng - 0.5, fe_eng + 0.5)));
    r.push(rule("CG", "CG error (mm)", format!("{:.1}", mass.cg_error_mm), "no number in the sources", None));
    r.push(rule("I", "inertia error xx, yy, zz", format!("{:+.1} %, {:+.1} %, {:+.1} %", 100.0 * mass.inertia_error[0], 100.0 * mass.inertia_error[1], 100.0 * mass.inertia_error[2]), "no number in the sources", None));
    let nt = car.triangles.len() as f64;
    // C9's count by the census's triangles per node, reported (the band is by area: `skin_rules`)
    let (tlo, thi) = (n * 519.0 / 680.0, n * 611.0 / 457.0);
    r.push(rule("C9", "collision triangles per node (census 519-611 on 457-680 nodes: 0.76-1.34 a node; reported, rulebook §12)", format!("{nt} on {n:.0} nodes"), &format!("{tlo:.0}-{thi:.0}"), None));
    let ct = 100.0 * car.nodes.iter().filter(|x| x.contact).count() as f64 / n.max(1.0);
    // a body on a frame: every frame node collides (the frame tips lead into a wall), so
    // only the hubs and rigidifiers do not (rulebook §12)
    let (clo, chi) = if cls.groups.iter().any(|g| g.kind == Kind::Frame) { (88.0, 95.0) } else { (88.0, 92.0) };
    r.push(rule("C12", "contacter share", format!("{ct:.1} %"), &format!("{clo:.0}-{chi:.0} %"), band(ct, clo, chi)));
    for (g, gr) in cls.groups.iter().enumerate() {
        let groups_of = |k: SiteKind| sites.iter().filter(|s| s.g == g && s.kind == k).map(|s| (s.name.clone(), car.beams.iter().filter(|b| b.break_group.as_deref() == Some(&s.name)).count())).collect::<Vec<_>>();
        if gr.kind == Kind::Door {
            let h = groups_of(SiteKind::Hinge);
            let ok = h.len() >= 2 && h.iter().all(|x| (4..=14).contains(&x.1));
            r.push(rule("P4", &format!("{} hinge groups (beams)", gr.name), format!("{h:?}"), ">= 2 of 4-14", Some(ok)));
            let seals = car.beams.iter().zip(&d.beams).filter(|(b, db)| b.kind == BeamKind::Support && db.group == g).count();
            r.push(rule("P6", &format!("{} seals", gr.name), format!("{seals}"), "4-30", Some((4..=30).contains(&seals))));
        }
        if matches!(gr.kind, Kind::Door | Kind::Hood | Kind::Trunk) {
            let l = groups_of(SiteKind::Latch);
            r.push(rule("P5", &format!("{} latch group (beams)", gr.name), format!("{l:?}"), "1 group", Some(l.len() == 1 && l[0].1 > 0)));
        }
        if gr.name == "engine" {
            let st = d.beams.iter().filter(|b| b.group == g && b.kind == BeamKind::Support).count();
            r.push(rule("P8", "engine stops", format!("{st}"), ">= 36", Some(st >= 36)));
        }
        if !matches!(gr.kind, Kind::Body | Kind::Hub(_)) {
            let held = d.beams.iter().any(|b| b.break_group.is_some() && (d.nodes[b.a].group == g || d.nodes[b.b].group == g) && d.nodes[b.a].group != d.nodes[b.b].group);
            r.push(rule("P2", &format!("{} has a breakable named mount", gr.name), format!("{held}"), "true", Some(held)));
        }
        if let Kind::Hub(_) = gr.kind {
            let links = d.beams.iter().filter(|b| b.group == g && d.nodes[b.a].group != d.nodes[b.b].group).count();
            r.push(rule("W1", &format!("{} nodes; links", gr.name), format!("{}; {links}", d.of(g).len()), "4; 6", Some(links >= 6)));
        }
    }
    let fin = d.beams.iter().filter(|b| in_body(b) && b.break_n.is_some()).count();
    r.push(rule("Y10", "body beams with a break force", format!("{fin}"), "<= 3 %", Some((fin as f64) <= 0.03 * bb)));
    r
}

/// Rulebook N6 on a skinned panel (closure or bumper cover): its nodes on its OUTER surface
/// (within 2 cm of the part's outer samples, glass left out), not only on its FE surface; the
/// nodes its hinges, latch and bolts hold (a break group's beams) stay at their FE joins and
/// are counted apart. Judged: every node held by no hardware on the outer surface, by
/// construction (`nodes::panel_fps`).
pub fn panel_face_rules(cls: &Classification, d: &Draft, outer: &[Vec<glam::DVec3>]) -> Vec<Rule> {
    let mut r = Vec::new();
    for (g, gr) in cls.groups.iter().enumerate() {
        if !super::nodes::is_panel(gr.kind, &gr.name) {
            continue;
        }
        let src = gr.mirror.unwrap_or(g);
        let Some(o) = outer.get(src).filter(|o| !o.is_empty()) else { continue };
        let flip = gr.mirror.is_some();
        let og = super::summary::Grid::new(o.iter().map(|p| if flip { glam::DVec3::new(-p.x, p.y, p.z) } else { *p }).collect(), 0.05);
        let ns: Vec<usize> = d.of(g).into_iter().filter(|i| !d.rigid.contains(i)).collect();
        let hw = |i: usize| d.beams.iter().any(|b| b.break_group.is_some() && (b.a == i || b.b == i));
        let on = |i: usize| og.dist(d.p(i), 0.03) <= 0.02;
        let free: Vec<usize> = ns.iter().copied().filter(|&i| !hw(i)).collect();
        let free_on = free.iter().filter(|&&i| on(i)).count();
        let hw_on = ns.iter().filter(|&&i| hw(i) && on(i)).count();
        let off: Vec<String> = free.iter().filter(|&&i| !on(i)).take(6).map(|&i| d.nodes[i].name.clone()).collect();
        r.push(rule(
            "N6",
            &format!("{} nodes on its outer surface (within 2 cm): free; held by hardware", gr.name),
            format!("{free_on} of {}; {hw_on} of {}{}", free.len(), ns.len() - free.len(), if off.is_empty() { String::new() } else { format!(" (off: {})", off.join(", ")) }),
            "reported",
            None,
        ));
    }
    r
}

/// The collision skin's rows (rulebook C1-C10): coverage against the FE outer surface (no
/// render mesh yet), the hard rules as the lint runs them on the draft, slivers, the edge
/// length.
/// The census's body triangle area, p50 range over its cars (m², rulebook §12).
pub const CENSUS_TRI_M2: [f64; 2] = [0.045, 0.079];

/// C1's band (m): the FE outer surface to the skin, p99.
pub const C1_BAND: f64 = 0.127;

fn skin_rules(k: &SkinReport) -> Vec<Rule> {
    let mut r = Vec::new();
    let [mean, p99, max] = k.fe_to_skin;
    r.push(rule("C1", "coverage: FE outer surface to the skin p99 (m; mean, max)", format!("{p99:.3} ({mean:.3}, {max:.3}); v1 hull {:.3}", k.hull_fe_to_skin[1]), "<= 0.127", Some(p99 <= C1_BAND)));
    for (id, name) in [("C2", "skin_winding"), ("C3", "skin_facing"), ("C4", "skin_self_crossing"), ("C5", "skin_clearance"), ("C6", "skin_holes"), ("C7", "rest_penetration")] {
        let bad = k.failing.iter().any(|f| f.starts_with(name));
        r.push(rule(id, name, if bad { "fails".into() } else { "0".into() }, "0", Some(!bad)));
    }
    let sl: usize = k.parts.iter().map(|p| p.slivers).sum();
    r.push(rule("C8", "skin slivers", format!("{sl}"), "0", Some(sl == 0)));
    // C9's count: the skinned area at the census's body triangle area (p50 0.045-0.079 m²,
    // `beamng-authoring-census.md` §4), rulebook §12
    let (nt, a) = (k.triangles as f64, k.skinned_m2);
    let (tlo, thi) = (a / CENSUS_TRI_M2[1], a / CENSUS_TRI_M2[0]);
    r.push(rule("C9", &format!("collision triangles on the skinned {a:.1} m2 (census triangle 0.045-0.079 m2)"), format!("{nt}"), &format!("{tlo:.0}-{thi:.0}"), Some(nt >= tlo && nt <= thi)));
    let ep = k.edge_p50_m;
    r.push(rule("C9", "skin edge p50 (m)", format!("{ep:.3}"), "0.36-0.54", Some((0.36..=0.54).contains(&ep))));
    let holes: usize = k.parts.iter().map(|p| p.holes).sum();
    r.push(rule("C10", "skin: surface patches per part; holes under 2.5 m", format!("{}; {holes}", k.method), "surface; 0", Some(k.method == "surface" && holes == 0)));
    r
}

/// Sheet nodes (rigidifiers included) whose beams within their own part spread under the
/// rulebook's B3 (0.02): every beam of the part at the node, the skin's holds too.
pub fn flat_nodes(d: &Draft) -> Vec<String> {
    let mut dirs: Vec<Vec<glam::DVec3>> = vec![Vec::new(); d.nodes.len()];
    for b in &d.beams {
        if d.nodes[b.a].group == d.nodes[b.b].group {
            dirs[b.a].push(d.p(b.b) - d.p(b.a));
            dirs[b.b].push(d.p(b.a) - d.p(b.b));
        }
    }
    if std::env::var("FE_B3_DEBUG").is_ok() {
        for i in (0..d.nodes.len()).filter(|&i| d.groups[d.nodes[i].group].kind.sheet()) {
            let (sp, weak) = super::draft::spread(super::draft::dir_tensor(dirs[i].iter().copied()));
            if sp < B3_SPREAD {
                let g = d.nodes[i].group;
                let pi = d.p(i);
                let off = d.of(g).into_iter().filter(|&m| m != i && !d.has(i, m) && (0.1..=1.6).contains(&d.len(i, m)) && ((d.p(m) - pi) / d.len(i, m)).dot(weak).abs() >= 0.3).count();
                eprintln!("B3 {} ({}): spread {sp:.4} at {pi:.3}, {} own beams, weak {weak:.2}, {off} off-plane candidates of {}", d.nodes[i].name, d.groups[g].name, dirs[i].len(), d.of(g).len());
            }
        }
    }
    (0..d.nodes.len())
        .filter(|&i| d.groups[d.nodes[i].group].kind.sheet())
        .filter(|&i| super::draft::spread(super::draft::dir_tensor(dirs[i].iter().copied())).0 < B3_SPREAD)
        .map(|i| d.nodes[i].name.clone())
        .collect()
}

/// Rulebook B2 on the finished car: the sheet nodes that are no corner of a beamed
/// tetrahedron of their own group (its four nodes beamed pairwise, volume over
/// `connect::TETRA_MIN` of its longest edge cubed).
pub fn no_tetra_nodes(d: &Draft) -> Vec<String> {
    (0..d.nodes.len()).filter(|&i| d.groups[d.nodes[i].group].kind.sheet() && !in_tetra(d, i)).map(|i| d.nodes[i].name.clone()).collect()
}

/// Is node `n` a corner of a beamed tetrahedron of its own group (B2)?
pub fn in_tetra(d: &Draft, n: usize) -> bool {
    let g = d.nodes[n].group;
    let nb: Vec<usize> = d.beams.iter().filter(|b| b.a == n || b.b == n).map(|b| if b.a == n { b.b } else { b.a }).filter(|&m| d.nodes[m].group == g).collect();
    for (i, &a) in nb.iter().enumerate() {
        for (j, &b) in nb.iter().enumerate().skip(i + 1) {
            if !d.has(a, b) {
                continue;
            }
            for &c in nb.iter().skip(j + 1) {
                if c == a || !d.has(a, c) || !d.has(b, c) {
                    continue;
                }
                let (pn, pa, pb, pc) = (d.p(n), d.p(a), d.p(b), d.p(c));
                let v = (pa - pn).dot((pb - pn).cross(pc - pn)).abs() / 6.0;
                let l = [pa - pn, pb - pn, pc - pn, pb - pa, pc - pa, pc - pb].iter().map(|e| e.length()).fold(0.0, f64::max);
                if v > super::connect::TETRA_MIN * l.powi(3) {
                    return true;
                }
            }
        }
    }
    false
}

/// Rulebook B3's least beam-direction spread.
pub const B3_SPREAD: f64 = 0.02;
