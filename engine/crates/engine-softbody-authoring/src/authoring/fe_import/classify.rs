//! Every FE part into a class, from data (materials, joins, geometry); names only label.
//!
//! 1. **Running gear**: the parts inside each wheel's cylinder (the summary's axles): those
//!    reaching past 0.55 of the tyre radius are the wheel (tyre, rim: the raycast wheel's
//!    mass), the rest the hub; then the parts joined to them within 0.9 m of the wheel's
//!    centre, light and small (arms, struts, knuckles): the hub's mass.
//! 2. **Welded components**: metal sheets ([`FePart::is_metal_shell`]) joined by spot welds,
//!    weld beams, shared nodes or tied contacts. The heaviest is the **body**.
//! 3. Each other component by position against the car's extents: **doors** (on the side,
//!    between the axles), **hood** (top front), **trunk** (top or back at the rear),
//!    **bumpers** (wide, low, past an axle; plastic covers included), **subframes** (low,
//!    joined to the running gear, near an axle), a **frame** (a second long heavy component
//!    under the body: body-on-frame trucks). A closure or bumper weighs at most 0.12 of the
//!    body's component.
//! 4. The rest: compact and heavy (8 kg, 1.3 m) is a **lump**; joined to the body is the
//!    body's (fenders, brackets, panels bolted or riveted); else trim.
//! 5. Solids and rigid parts of 8 kg or more are **lumps** (lumps joined together are one).
//! 6. **Trim** (everything else) is carried as mass by the group it is joined to, fewest
//!    joins away (ties: lump, closure, bumper, subframe, frame, body); unjoined trim goes to
//!    the nearest body or closure node.
//!
//! A hints file overrides a part's class by id (`{"class": {"<id>": "trim"}}`).

use super::summary::{FePart, Summary};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Class {
    Body,
    Closure,
    Frame,
    Lump,
    Bumper,
    RunningGear,
    Trim,
    Excluded,
}

/// What a coarse group is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Body,
    Frame,
    Door,
    Hood,
    Trunk,
    Bumper,
    /// An individually fastened exterior shell (fender or lamp housing).
    Panel,
    Subframe,
    Lump,
    /// The hub of wheel n.
    Hub(usize),
}

impl Kind {
    pub fn class(self) -> Class {
        match self {
            Kind::Body => Class::Body,
            Kind::Frame => Class::Frame,
            Kind::Door | Kind::Hood | Kind::Trunk => Class::Closure,
            Kind::Bumper => Class::Bumper,
            Kind::Panel => Class::Trim,
            Kind::Subframe | Kind::Lump => Class::Lump,
            Kind::Hub(_) => Class::RunningGear,
        }
    }
    /// A sheet group: nodes placed on its FE surface, beams where its steel runs.
    pub fn sheet(self) -> bool {
        matches!(self, Kind::Body | Kind::Frame | Kind::Door | Kind::Hood | Kind::Trunk | Kind::Bumper | Kind::Panel)
    }
}

/// A coarse group (one coarse part).
#[derive(Clone, Debug)]
pub struct Group {
    pub name: String,
    pub kind: Kind,
    /// Its own FE parts (their surfaces and nodes are its geometry).
    pub parts: Vec<usize>,
    /// Of `parts`, the components joined on to its welded one (bolted, riveted: fenders,
    /// brackets, seat rails, the exhaust): its geometry and mass, but not its section steel,
    /// since a bolted part passes along the car at most what its joins hold (rulebook §12, Y1).
    pub joined: Vec<usize>,
    /// Every part it carries the mass of (its own and its trim).
    pub mass_kg: f64,
    pub cg: DVec3,
    pub lo: DVec3,
    pub hi: DVec3,
    /// Its mirror image's group (door_FL and door_FR).
    pub mirror: Option<usize>,
}

/// A pickup's bed: a frame-class group (its nodes, beams, skin and sections are made as the
/// frame's: a welded sheet structure bolted to the ladder frame), hung on the frame by its
/// own bolts (`hardware`), never a hub's carrier (rulebook §12.t).
pub const BED: &str = "bed";

impl Group {
    pub fn is_bed(&self) -> bool {
        self.kind == Kind::Frame && self.name == BED
    }
}

/// A body on a ladder frame (rulebook §12.t), decided from the data: the frame group, the
/// cab (the body group) and the bed, if any, and the evidence.
#[derive(Clone, Debug, Serialize)]
pub struct BodyOnFrame {
    pub frame: String,
    pub cab: String,
    pub bed: Option<String>,
    pub why: Vec<String>,
}

/// A wheel: the axle's centre, the tyre, the FE parts of the wheel and of its hub.
#[derive(Clone, Debug)]
pub struct WheelDef {
    pub name: String,
    pub centre: DVec3,
    pub radius: f64,
    pub width: f64,
    pub front: bool,
    pub wheel_kg: f64,
    pub hub_kg: f64,
}

/// Where a part's mass goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Host {
    Group(usize),
    /// The raycast wheel n (tyre and rim).
    Wheel(usize),
    /// Wheel n's hub nodes.
    Hub(usize),
    /// The nearest body or closure node.
    Nearest,
    None,
}

/// One part's decision, for the report.
#[derive(Clone, Debug, Serialize)]
pub struct Decision {
    pub id: i64,
    pub name: String,
    pub class: Class,
    pub host: String,
    pub kg: f64,
    pub reason: String,
}

pub struct Classification {
    pub groups: Vec<Group>,
    pub wheels: Vec<WheelDef>,
    pub host: Vec<Host>,
    pub decisions: Vec<Decision>,
    /// The car's extents: front and rear axle z, width, height, lowest and highest z.
    pub zf: f64,
    pub zr: f64,
    pub width: f64,
    pub height: f64,
    /// A body on a ladder frame, when the model is one.
    pub body_on_frame: Option<BodyOnFrame>,
    /// Facts about the deck the conversion reports (an asymmetric deck: a door welded shut on
    /// one side whose twin is a closure on the other).
    pub deck_notes: Vec<String>,
    /// The lumps' bolted parts rule (`classify_parts::lump_bolts_on`).
    pub lump_bolts: bool,
    /// Light lumps riding as mass on their carrier (rulebook P17, `classify_parts::LIGHT_LUMP_KG`).
    pub riding: Vec<Riding>,
    /// The hints' `tyre_stops`.
    pub tyre_stops: bool,
    /// The hints' `sheet_shear`.
    pub sheet_shear: bool,
    /// The hints' `lump_half`.
    pub lump_half: BTreeMap<String, [f64; 3]>,
    /// The hints' `depth_shift`.
    pub depth_shift: BTreeMap<String, [f64; 3]>,
}

/// A light lump that rides as mass (rulebook P17): its FE parts (now its carrier's trim), the
/// carrier group, its mass and centre of mass, its FE join points to the carrier.
#[derive(Clone, Debug, Serialize)]
pub struct Riding {
    pub name: String,
    #[serde(skip)]
    pub parts: Vec<usize>,
    pub carrier: usize,
    /// Carried by a lump that stays one (its frame takes the mass and moments exactly,
    /// `mass::lump_frame`), not by a sheet group's nodes (`mass::ride`).
    pub on_lump: bool,
    pub kg: f64,
    #[serde(skip)]
    pub cg: DVec3,
    #[serde(skip)]
    pub joins: Vec<DVec3>,
    pub why: String,
}

/// A hints file (`--hints`): every key optional.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hints {
    /// Part id (as a string) to class: body, closure, frame, lump, bumper, running_gear,
    /// trim, excluded.
    #[serde(default)]
    pub class: BTreeMap<String, Class>,
    #[serde(default)]
    pub note: String,
    /// Rulebook band rules this model may fail, each with its physical reason
    /// (`rule_gate`).
    #[serde(default)]
    pub waive: Vec<super::rule_gate::Waiver>,
    /// The lumps' bolted parts rule on (`classify_parts::lump_bolts_on`; off by default).
    #[serde(default)]
    pub lump_bolts: bool,
    /// Light lumps ride as mass (rulebook P17, `classify_parts::light_lump_kg`; off by default).
    #[serde(default)]
    pub light_lumps: bool,
    /// The share of the body's welded steel a closure or bumper may weigh (default
    /// [`super::classify_parts::CLOSURE_SHARE`]). A kit car's riding mass is its own pieces, not
    /// part of its welded body, so a door that carries its own trim, glass and mirror outweighs
    /// 0.12 of the steel it hangs on.
    #[serde(default)]
    pub closure_share: Option<f64>,
    /// Parts hinted `body` join the body group (off by default): they go into the heaviest
    /// welded component before the groups are made. Without it a part hinted body is classed
    /// body and hosted by no group, so its steel, mass, outer surface and hard points are in no
    /// group (a kit car's fenders: their surface had no skin node and their declared nodes were
    /// dropped).
    #[serde(default)]
    pub body_host: bool,
    /// Named front panels to carry on their own fasteners after placing the frame.
    #[serde(default)]
    pub front_panels: Vec<String>,
    /// A finished midsize lens and housing share a nine-node contact
    /// volume. Anchor the three extremities before fitting its back wall.
    #[serde(default)]
    pub lens_span: bool,
    /// With `body_host`, the hosted parts are the body's joined parts (off by default): bolted
    /// on, as the classifier reads a reference's fender (a welded group joined to the body by
    /// bolts), so they carry the body's mass, skin and nodes but not its strength
    /// (`strength_wire::assign`'s masks). Hosted as welded body, a kit fender's steel went into
    /// the upper rail's chords ahead of the axle (about 100 kN that the reference's never gets).
    #[serde(default)]
    pub body_joined: bool,
    /// The tyre as a solid (`wheels::tyre_stops`; off by default, as `FE_TYRE_STOPS=1`): a car
    /// built with it carries it here, so its conversion does not depend on the environment.
    #[serde(default)]
    pub tyre_stops: bool,
    /// The beams of the body's panels carry their sheet's shear (`strength_wire::sheet_shear`; off by
    /// default, and `FE_SHEET_SHEAR` overrides it).
    #[serde(default)]
    pub sheet_shear: bool,
    /// The most a lump's frame may reach from its centre (m, half extents by lump group), where the
    /// car leaves it no more room (`mass::lump_frame`; none by default).
    #[serde(default)]
    pub lump_half: BTreeMap<String, [f64; 3]>,
    /// How far a panel's rigidifiers stand from their halves' middles, along the panel (m, by group, +x
    /// outward on both sides; `reduce::rigidifiers`; none by default).
    #[serde(default)]
    pub depth_shift: BTreeMap<String, [f64; 3]>,
    /// Each reflected bumper fastening releases with its own side. Enabled for
    /// kit assemblies, overridable for comparisons with FE_LOCAL_BUMPER_GROUPS.
    #[serde(default)]
    pub local_bumper_groups: bool,
    /// Divide the effective front clip strength across its reduction links.
    #[serde(default)]
    pub front_cover_sites: bool,
    /// Draw a far body piece on a bumper group's nodes when they are nearer than this share of
    /// the body's (`bind::nearest_bumper`; off by default, as `FE_BIND_NEAREST`, which overrides
    /// it): drawing only, the car's physics is the same.
    #[serde(default)]
    pub bind_nearest: Option<f64>,
    /// The laminated windscreen drawn as the painted body is, a sheet over its part's skin
    /// nodes (`bind`; off by default, as `FE_SCREEN_SHEET=1`): bonded in, it follows the
    /// pillars, header and cowl round it. Drawing only.
    #[serde(default)]
    pub screen_sheet: bool,
    /// A painted vertex's reach also measured to its part's outer skin surface (`bind`, V10;
    /// off by default, as `FE_BIND_REACH_SURFACE=1`): a panel corner far from every skin
    /// triangle of its part is drawn on the part's nodes, not extrapolated from a far skin
    /// triangle. Drawing only.
    #[serde(default)]
    pub reach_surface: bool,
}

pub(super) struct Ctx<'a> {
    pub s: &'a Summary,
    pub adj: Vec<Vec<(usize, usize)>>,
}

impl Ctx<'_> {
    fn part(&self, i: usize) -> &FePart {
        &self.s.model.parts[i]
    }
}

/// The parts' join graph: per part, (other part, join index), excluded parts left out.
fn graph(s: &Summary) -> Vec<Vec<(usize, usize)>> {
    let mut adj = vec![Vec::new(); s.model.parts.len()];
    for (j, jn) in s.model.joins.iter().enumerate() {
        let (Some(&a), Some(&b)) = (s.part_index.get(&jn.a), s.part_index.get(&jn.b)) else { continue };
        if a == b || s.model.parts[a].excluded.is_some() || s.model.parts[b].excluded.is_some() {
            continue;
        }
        adj[a].push((b, j));
        adj[b].push((a, j));
    }
    adj
}

const WELDS: [&str; 4] = ["spotweld", "weld_beam", "shared_nodes", "tied_contact"];

fn union(c: &mut [usize], mut a: usize) -> usize {
    while c[a] != a {
        c[a] = c[c[a]];
        a = c[a];
    }
    a
}

pub fn classify(s: &Summary, hints: &Hints) -> Result<Classification, String> {
    let n = s.model.parts.len();
    let cx = Ctx { s, adj: graph(s) };
    let mut class: Vec<Option<Class>> = vec![None; n];
    let mut host = vec![Host::None; n];
    let mut reason = vec![String::new(); n];
    for (k, c) in &hints.class {
        let id: i64 = k.parse().map_err(|_| format!("hints: part id `{k}` is not a number"))?;
        let &pi = s.part_index.get(&id).ok_or(format!("hints: no part {id}"))?;
        class[pi] = Some(*c);
        reason[pi] = format!("hint: {c:?}");
    }
    for (pi, p) in s.model.parts.iter().enumerate() {
        if p.excluded.is_some() || p.node_count == 0 {
            class[pi] = Some(Class::Excluded);
            reason[pi] = format!("excluded by the reader ({})", p.excluded.clone().unwrap_or("no nodes".into()));
        }
    }
    let wheels = super::classify_gear::wheels(&cx, &mut class, &mut host, &mut reason);
    // welded components of metal sheets
    let mut uf: Vec<usize> = (0..n).collect();
    let metal = |pi: usize, class: &[Option<Class>]| {
        class[pi].is_none_or(|c| c == Class::Body) && cx.part(pi).is_metal_shell()
    };
    for (j, jn) in s.model.joins.iter().enumerate() {
        let _ = j;
        if !WELDS.contains(&jn.kind.as_str()) {
            continue;
        }
        let (Some(&a), Some(&b)) = (s.part_index.get(&jn.a), s.part_index.get(&jn.b)) else { continue };
        if metal(a, &class) && metal(b, &class) {
            let (ra, rb) = (union(&mut uf, a), union(&mut uf, b));
            uf[ra.max(rb)] = ra.min(rb);
        }
    }
    let mut comps: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for pi in 0..n {
        if metal(pi, &class) && class[pi].is_none() {
            comps.entry(union(&mut uf, pi)).or_default().push(pi);
        }
    }
    let mut comps: Vec<Vec<usize>> = comps.into_values().collect();
    let kg = |c: &[usize]| c.iter().map(|&p| s.model.parts[p].total_kg()).sum::<f64>();
    comps.sort_by(|a, b| kg(b).total_cmp(&kg(a)).then(a[0].cmp(&b[0])));
    if comps.is_empty() {
        return Err("no welded metal sheet in the model: no body".into());
    }
    let hinted: Vec<usize> = if hints.body_host { (0..n).filter(|&p| class[p] == Some(Class::Body) && reason[p].starts_with("hint:")).collect() } else { Vec::new() };
    for &pi in &hinted {
        class[pi] = None;
        comps[0].push(pi);
    }
    super::classify_gear::suspension(&cx, &comps, &wheels, &mut class, &mut host, &mut reason);
    let mut c = super::classify_parts::Sorter::new(&cx, wheels, class, host, reason);
    c.lump_bolts = super::classify_parts::lump_bolts_on(hints.lump_bolts);
    c.light_lumps = hints.light_lumps;
    c.closure_share = hints.closure_share.unwrap_or(super::classify_parts::CLOSURE_SHARE);
    c.components(comps);
    c.lumps();
    c.trim();
    c.ride_light();
    let mut out = c.finish();
    if let Some(g) = out.groups.iter_mut().find(|g| g.kind == Kind::Body).filter(|_| hints.body_joined) {
        g.joined.extend(hinted);
    }
    out.tyre_stops = hints.tyre_stops;
    out.sheet_shear = hints.sheet_shear;
    out.lump_half = hints.lump_half.clone();
    out.depth_shift = hints.depth_shift.clone();
    Ok(out)
}

/// Box and mass-weighted centroid of parts.
pub(super) fn extent(s: &Summary, parts: &[usize]) -> (f64, DVec3, DVec3, DVec3) {
    let (mut m, mut cg) = (0.0, DVec3::ZERO);
    let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
    for &p in parts {
        let fp = &s.model.parts[p];
        let w = fp.total_kg().max(1e-9);
        m += fp.total_kg();
        cg += w * fp.centroid();
        lo = lo.min(fp.lo());
        hi = hi.max(fp.hi());
    }
    let wsum: f64 = parts.iter().map(|&p| s.model.parts[p].total_kg().max(1e-9)).sum();
    (m, cg / wsum.max(1e-12), lo, hi)
}

/// BFS distances (in joins) from `src` parts over the join graph.
pub(super) fn hops(cx: &Ctx, src: &[(usize, usize)], n: usize) -> Vec<Option<(usize, usize)>> {
    // (hops, source label) per part
    let mut best: Vec<Option<(usize, usize)>> = vec![None; n];
    let mut q = VecDeque::new();
    for &(p, lab) in src {
        if best[p].is_none_or(|(h, l)| h > 0 || lab < l) {
            best[p] = Some((0, lab));
            q.push_back(p);
        }
    }
    while let Some(p) = q.pop_front() {
        let (h, lab) = best[p].unwrap();
        for &(o, _) in &cx.adj[p] {
            match best[o] {
                None => {
                    best[o] = Some((h + 1, lab));
                    q.push_back(o);
                }
                Some((ho, lo)) if ho == h + 1 && lab < lo => best[o] = Some((h + 1, lab)),
                _ => {}
            }
        }
    }
    best
}

/// Lowercase letters of an FE name's first word of letters (`855_engine` -> `engine`).
pub(super) fn label(name: &str) -> String {
    let w: String = name
        .split(|c: char| !c.is_ascii_alphabetic())
        .filter(|w| w.len() >= 3)
        .max_by_key(|w| w.len())
        .unwrap_or("part")
        .to_ascii_lowercase();
    w.chars().take(16).collect()
}
