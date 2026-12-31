//! The node budget: one count per part, decided before any node is placed, the collision
//! skin's surface nodes inside it (rulebook N1-N5, N15, N16; `fe-import-rules.md` §1 "The
//! budget").
//!
//! **A sheet part's count.** From its real outer surface (the FE triangles seen from outside
//! the car, [`super::skin_surface::outer_samples`]):
//!
//! ```text
//! n_geom = A / (√3/2 · e²) + L / (2 e)        e = EDGE (0.40 m)
//! n_bind = 5 A / (π r²)                        r = flexskin::R_MIN (0.42 m)
//! n      = clamp(max(n_geom, n_bind), max(lo, m / kg_hi), min(hi, m / kg_lo))
//! ```
//!
//! `A` the outer area (one side, glass left out), `L` its character lines' length (outer
//! samples whose normal turns more than 30° within [`CREASE_REACH`]: rulebook N7's crease,
//! a band two samples wide, so L = their count × the sample size / 2). `n_geom` is the node
//! count of an equilateral lattice of edge `e` over the area (the collision skin's edge,
//! C9's 0.36-0.54 m at its lower end; N16's 4.5-11 nodes per m² at 7.2) plus a node every
//! second edge along each character line, which a lattice would cross rather than follow.
//! `n_bind` is the paint binding's need (N15): every vertex has at least five nodes of its
//! part within a kernel's least radius. `[lo, hi]` is the part's count band (N2 body, N3
//! closures and bumpers), `[m / kg_hi, m / kg_lo]` the counts its real mass `m` allows at
//! N5's node-mass band. When the two bands do not meet, the count band holds and N5 yields
//! (its nodes are heavier or lighter than N5 says), recorded with the numbers: at 2 kHz a
//! heavier node costs no stability (stiffness is bought with node mass, rulebook §3).
//!
//! **The skin's share.** The skin's surface nodes ([`super::skin_nodes`]) are part of the
//! count: the placement gives the structure `n − s` nodes where `s` is what the skin still
//! needs on the placed structure ([`super::skin_surface::surface_nodes`]), at most
//! [`SKIN_SHARE`] (0.2) of `n`, iterated until `s` stops falling; [`Budget::room`] is what the
//! skin may add, and `skin_nodes::add` takes no more.
//!
//! **The whole car (N1).** The sum of the parts, lumps (8), hubs (4) and rigidifiers. When it
//! is under N1's 460, N1 yields: the parts the FE model's cars have and a converted car
//! carries as mass only (seats, exhaust, radiator, fenders welded into the body), whose nodes
//! the study counts, are not made.

use super::classify::{Classification, Kind};
use super::skin_surface::{Sample, GLASS};
use super::summary::Grid;
use serde::Serialize;

/// The lattice's target edge (m).
pub const EDGE: f64 = 0.40;
/// Two outer samples this close (m) whose normals are over 30° apart mark a crease.
pub const CREASE_REACH: f64 = 0.03;
/// The most of a part's count the skin's surface nodes may take: the structure first. At half
/// the count the Yaris's rear door kept a window-frame node held only by skin nodes and its
/// rigidifiers (parked 115 mm off), at 0.3 10 mm, at 0.2 3.7 mm (rulebook P14: 5 mm).
pub const SKIN_SHARE: f64 = 0.2;

/// The most of a part's count its skin's surface nodes may take, by what the part's structure
/// needs (see [`SKIN_SHARE`]; `FE_SKIN_SHARE_<KIND>` overrides it for a measurement).
pub fn skin_share(kind: Kind, name: &str) -> f64 {
    let (key, v) = match kind {
        Kind::Body => ("BODY", SKIN_SHARE),
        Kind::Door => ("DOOR", SKIN_SHARE),
        Kind::Hood | Kind::Trunk => ("LID", SKIN_SHARE),
        Kind::Bumper if super::bumper::is_cover(kind, name) => ("COVER", 0.5),
        _ => ("OTHER", SKIN_SHARE),
    };
    std::env::var(format!("FE_SKIN_SHARE_{key}")).ok().and_then(|x| x.parse().ok()).unwrap_or(v)
}

/// One part's budget.
#[derive(Clone, Debug, Default, Serialize)]
pub struct PartBudget {
    pub group: String,
    /// The group whose count this one shares (a mirrored door's twin; else itself).
    pub src: String,
    /// Nodes (rigidifiers not counted).
    pub count: usize,
    pub area_m2: f64,
    pub crease_m: f64,
    pub n_geom: f64,
    pub n_bind: f64,
    /// The count band (N2, N3) and the counts the mass allows at N5.
    pub band: [f64; 2],
    pub by_mass: [f64; 2],
    /// Placed as structure; the skin's share.
    pub structure: usize,
    pub skin: usize,
    /// The most of `count` the skin may take ([`skin_share`]) past [`SKIN_SHARE`], leaving the
    /// structure at least `structure_least` ([`least`]).
    pub skin_share: f64,
    pub structure_least: usize,
    /// No skin of its own: its count is its declared nodes alone (`seed_takes::declared_only`).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub skin_none: bool,
    /// Body nodes past the count band, all the skin (rulebook 12.ai, `skin_fit`; 0: none).
    pub skin_extra: usize,
    /// Nodes past the count band that the design itself puts at `local_points` (0: none).
    #[serde(skip_serializing_if = "super::budget::none")]
    pub local_extra: usize,
    /// Rules this part's count does not meet, with why.
    pub yields: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Budget {
    /// Per group (None: not a sheet part).
    pub parts: Vec<Option<PartBudget>>,
    /// Rules the whole car's count does not meet, with why.
    pub yields: Vec<String>,
    /// The body's and frame's skin from their structure first (rulebook §12.af,
    /// `reduce::Options::shell_skin`): [`Budget::skin_most_after`].
    pub shell_skin: bool,
}

/// N2/N3 count bands and N5's node-mass band by part kind (rulebook §1; the report's rows).
/// The body's is N2's shell (110-140) and its two front fenders (N3: 10-13 each): the five
/// FE models' fenders are bolted to the body, which the classification makes one welded
/// group with it (the Camry's 385/384_fenderfront, the Taurus's `OB - fender`, the
/// Silverado's `ob-fender`), so the converted body carries them.
pub fn bands(k: Kind) -> Option<([f64; 2], [f64; 2])> {
    Some(match k {
        Kind::Body => ([130.0, 166.0], [2.4, 4.0]),
        Kind::Door => ([13.0, 17.0], [1.2, 1.9]),
        Kind::Hood => ([21.0, 30.0], [0.55, 1.5]),
        Kind::Trunk => ([12.0, 17.0], [0.6, 1.6]),
        Kind::Bumper => ([19.0, 38.0], [0.3, 0.9]),
        _ => return None,
    })
}

/// The least nodes a part is built of whatever its mass: its hardware's nodes (a door's two
/// hinges of 3 and latch of 2) and a shape with depth (the reduction's earlier minima).
pub fn least(k: Kind) -> f64 {
    match k {
        Kind::Body => 40.0,
        Kind::Door => 9.0,
        Kind::Hood => 12.0,
        Kind::Trunk => 10.0,
        Kind::Bumper => 12.0,
        _ => 8.0,
    }
}

/// Outer area (m², glass left out) and character-line length (m) of a part's samples.
pub fn surface_measure(samples: &[Sample]) -> (f64, f64) {
    let own: Vec<&Sample> = samples.iter().filter(|s| s.kind != GLASS).collect();
    let area: f64 = own.iter().map(|s| s.area).sum();
    let g = Grid::new(own.iter().map(|s| s.p).collect(), 0.05);
    let cos30 = 30f64.to_radians().cos();
    let mut crease = 0usize;
    for s in &own {
        let mut turn = false;
        g.within(s.p, CREASE_REACH, |j, _| turn |= own[j as usize].n.dot(s.n) < cos30);
        crease += turn as usize;
    }
    (area, crease as f64 * super::skin_voxels::VOXEL * 0.5)
}

/// The count for a sheet part (see the module docs).
pub fn part(name: &str, kind: Kind, mass_kg: f64, samples: &[Sample]) -> PartBudget {
    let (area, crease) = surface_measure(samples);
    let n_geom = area / (0.75f64.sqrt() * EDGE * EDGE) + crease / (2.0 * EDGE);
    let r = crate::flexskin::R_MIN;
    let n_bind = 5.0 * area / (std::f64::consts::PI * r * r);
    let mut pb = PartBudget { group: name.into(), area_m2: area, crease_m: crease, n_geom, n_bind, skin_share: skin_share(kind, name), structure_least: if super::bumper::is_cover(kind, name) { super::bumper::COVER_LEAST as usize } else { least(kind) as usize }, ..Default::default() };
    let want = n_geom.max(n_bind);
    let Some((band, kg)) = bands(kind) else {
        // a frame: its mass at 6 kg a node, at least 30 (no band in the rulebook)
        pb.count = (mass_kg / 6.0).round().max(30.0) as usize;
        pb.band = [30.0, f64::INFINITY];
        // (the most its mass allows: at the body's least node mass, N5's 2.4 kg; `skin_fit`
        // may grow a bed's or a frame's skin up to it)
        pb.by_mass = [mass_kg / 6.0, mass_kg / 2.4];
        return pb;
    };
    let by_mass = [mass_kg / kg[1], mass_kg / kg[0]];
    pb.band = band;
    pb.by_mass = by_mass;
    let (lo, hi) = (band[0].max(by_mass[0].ceil()), band[1].min(by_mass[1].floor()));
    // one inside each end when the band allows: a symmetric part's nodes come in pairs, so
    // its skin may stop one short of the count
    let sym = kind != Kind::Door;
    let pad = if sym { 1.0 } else { 0.0 };
    let n = if lo + 2.0 * pad <= hi {
        want.round().clamp(lo + pad, hi - pad)
    } else if lo <= hi {
        want.round().clamp(lo, hi)
    } else if by_mass[0] > band[1] {
        pb.yields.push(format!(
            "N5: {mass_kg:.1} kg on N2/N3's most {} nodes (one inside the band) is {:.2} kg a node, over N5's {}: the count band holds (stiffness is bought with node mass; a heavier node costs no stability)",
            band[1] - pad, mass_kg / (band[1] - pad), kg[1]
        ));
        band[1] - pad
    } else {
        // too light for the count band at N5's least node mass: the node mass holds and the
        // count yields (more, lighter nodes make a car softer, not more detailed: Lessons §3;
        // on the box car 131 body nodes of 1.5 kg parked 6.4 mm off against 2.5)
        let n = by_mass[1].floor().max(least(kind));
        pb.yields.push(format!(
            "{}: {mass_kg:.1} kg at N5's least {} kg a node is {n} nodes, under the count band's {}: N5 holds (stiffness at 2 kHz is bought with node mass)",
            if kind == Kind::Body { "N2" } else { "N3" }, kg[0], band[0]
        ));
        n
    };
    pb.count = n as usize;
    pb
}

/// Whether a count is nought (left out of the report).
pub fn none(n: &usize) -> bool {
    *n == 0
}

impl Budget {
    /// Every sheet part's count (mirrored parts take their twin's).
    pub fn plan(cls: &Classification, surface: &[Vec<Sample>]) -> Budget {
        let mut parts: Vec<Option<PartBudget>> = Vec::new();
        for (g, gr) in cls.groups.iter().enumerate() {
            if !gr.kind.sheet() {
                parts.push(None);
                continue;
            }
            let src = gr.mirror.unwrap_or(g);
            let s = surface.get(src).map(|v| v.as_slice()).unwrap_or(&[]);
            // N5's node-mass band counts the part's own mass: a light lump riding on its nodes
            // (rulebook P17) adds weight to a few of them and no node to the count
            let riding: f64 = cls.riding.iter().filter(|r| r.carrier == src && !r.on_lump).map(|r| r.kg).sum();
            let mut pb = part(&gr.name, gr.kind, cls.groups[src].mass_kg - riding, s);
            pb.group = gr.name.clone();
            pb.src = cls.groups[src].name.clone();
            parts.push(Some(pb));
        }
        Budget { parts, yields: Vec::new(), shell_skin: false }
    }
    /// The body's skin nodes past its count (`skin_fit`, rulebook 12.ai).
    pub fn body_extra(&mut self, cls: &Classification, extra: usize) {
        for (g, gr) in cls.groups.iter().enumerate() {
            if let (Kind::Body, Some(Some(p))) = (gr.kind, self.parts.get_mut(g)) {
                p.skin_extra = extra;
                p.count += extra;
            }
        }
    }
    /// Skin nodes past its count for the part named `name` (and its mirror twin), as
    /// [`Budget::body_extra`] for the body (`skin_fit`).
    pub fn part_extra(&mut self, cls: &Classification, name: &str, extra: usize) {
        for (g, gr) in cls.groups.iter().enumerate() {
            let src = &cls.groups[gr.mirror.unwrap_or(g)].name;
            if let (true, Some(Some(p))) = (src == name && gr.kind != Kind::Body, self.parts.get_mut(g)) {
                p.skin_extra += extra;
                p.count += extra;
            }
        }
    }
    pub fn count(&self, g: usize) -> Option<usize> {
        self.parts.get(g).and_then(|p| p.as_ref()).map(|p| p.count)
    }
    /// The skin's most for a part's structure of `structure` nodes.
    pub fn skin_most(&self, g: usize) -> usize {
        self.parts.get(g).and_then(|p| p.as_ref()).filter(|p| !p.skin_none).map_or(0, |p| {
            let n = p.count - p.skin_extra;
            let base = (SKIN_SHARE * n as f64).floor() as usize;
            p.skin_extra + base.max(((p.skin_share * n as f64).floor() as usize).min(n.saturating_sub(p.structure_least)))
        })
    }
    /// The skin's most for a body or frame whose seeds (its sites, mounts, hub links, members
    /// and side frame, in that order) take `seeded` units of its count: with the shell skin on
    /// (§12.af) the separate surface nodes come after every seed, so they take at most what the
    /// seeds leave ([`Budget::skin_most`] at the most); off, [`Budget::skin_most`].
    pub fn skin_most_after(&self, g: usize, seeded: usize) -> usize {
        let most = self.skin_most(g);
        if !self.shell_skin {
            return most;
        }
        most.min(self.count(g).unwrap_or(0).saturating_sub(seeded))
    }
    /// Group `g`'s count set to `n`, with why (a part with no count band: a frame).
    pub fn grow(&mut self, g: usize, n: usize, why: String) {
        if let Some(b) = self.parts[g].as_mut() {
            b.count = n;
            b.yields.push(why);
        }
    }
    /// Group `g`'s count set to `n` with no skin of its own (a measurement, `FE_DECLARED_ONLY`).
    pub fn only(&mut self, g: usize, n: usize, why: String) {
        if let Some(b) = self.parts[g].as_mut() {
            (b.count, b.skin_extra, b.skin_none) = (n, 0, true);
            b.yields.push(why);
        }
    }
    /// How many more nodes group `g` may take with `have` (rigidifiers not counted); a group
    /// with no budget takes none.
    pub fn room(&self, g: usize, have: usize) -> usize {
        self.count(g).map_or(0, |n| n.saturating_sub(have))
    }
    /// The whole car's count against N1 (`n`: nodes, tyres excluded), recorded.
    pub fn whole(&mut self, n: usize) {
        if n < 460 {
            self.yields.push(format!(
                "N1: {n} nodes, under 460: the parts' counts are each in their bands; the study's cars also have nodes on seats, exhaust, radiator, fuel tank and fenders, which a converted car carries as mass on the parts they are joined to (rulebook P1)"
            ));
        } else if n > 680 {
            self.yields.push(format!("N1: {n} nodes, over 680"));
        }
    }
    /// Every rule a part or the car yields, `id: why`.
    pub fn all_yields(&self) -> Vec<String> {
        let mut v: Vec<String> = self.parts.iter().flatten().flat_map(|p| p.yields.iter().map(move |y| format!("{} {y}", p.group))).collect();
        v.extend(self.yields.iter().cloned());
        v
    }
}
