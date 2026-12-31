//! The classification's steps 3-6 (see `classify.rs`): welded components by position, lumps,
//! trim.

use super::classify::{extent, hops, label, Class, Classification, Ctx, Decision, Group, Host, Kind, WheelDef};
use glam::DVec3;

/// A closure or a bumper weighs at most this share of the body's welded component.
pub const CLOSURE_SHARE: f64 = 0.12;
/// A welded group of 8 kg or more no longer than this (m) is a lump.
pub const LUMP_SIZE: f64 = 1.3;
/// Trim rides a lump (a rigid frame) when its centroid lies in the lump's box grown by this
/// (m): the painted-mesh check's 0.3 m (rulebook W8; the Silverado's 2 m drive shaft, two
/// joins from the rear axle, sat on the axle's frame 2.03 m from it).
pub const LUMP_TRIM_REACH: f64 = 0.3;
/// Joins that bolt a part to a lump (nodal rigid bodies and their extra nodes: bolts and
/// clinches). A welded component bolted to a lump's solids is the lump's trim (rulebook §12,
/// P16): the 2001 Taurus's intake and exhaust manifolds, alternator mount and engine mount
/// support, bolted to `engine_solids`, were the body's, so the engine's links landed on the
/// light body nodes placed on them in the engine bay.
pub const LUMP_BOLTS: [&str; 2] = ["rigid_body", "extra_nodes"];

/// Whether the lumps' bolted parts rule is on (`FE_LUMP_BOLTS=1`; built, measured, off by
/// default: rulebook §12 "Parts bolted to a lump"). Three rules together: a component bolted
/// to a lump's solids is that lump's own part; a component joined to the body or frame only by
/// springs or joints (an exhaust on its hangers) is not the body's but trim; and a lump hangs
/// only on what its carrier holds (`hardware::fastened`: not on trim the carrier carries as
/// mass, such as an anti-roll bar, a drive shaft or an exhaust). With them the five models'
/// engines, cradles and seats lose mounts the deck does not have, and P16 fails on three.
pub fn lump_bolts_on(hint: bool) -> bool {
    hint || std::env::var("FE_LUMP_BOLTS").is_ok_and(|v| v == "1")
}

/// A lump lighter than this (kg) that is bolted to the body or the frame and is not in the
/// front's stack-up ([`Sorter::stack_up`]) carries no node cluster and no mount of its own: it
/// rides as mass on its carrier's nodes nearest its FE joins, its mass and centre of mass exact
/// (`mass::ride`; rulebook P17, §12.ad). The five FE models' lumps fall into two sets with a gap
/// between 22.4 and 28.9 kg: under it batteries (14-21 kg), empty fuel tanks (13-16), a steering
/// rack (9.6), alternator, A/C compressor, heater, pump (11-14), seat brackets and legs (21-22),
/// a radiator (11), a seat cushion and an airbag housing (8); over it engines with their
/// transmissions, cradles, seats with their foam, the HVAC module. At 25 kg over at least two
/// carrier nodes a lump adds at most 12.5 kg a node, within the heaviest shell nodes the
/// study's cars build (13-15 kg of dash ballast, study §3), which carry their batteries and
/// accessories as node weight with no node of their own (study §2.3). `FE_LIGHT_LUMP_KG`
/// overrides it for measuring (0: every lump keeps its cluster, as before).
pub const LIGHT_LUMP_KG: f64 = 25.0;

/// The light-lump threshold in force (kg; 0: off). Built, measured, OFF by default (rulebook
/// §12.ad): with the batteries riding the 2012 Camry created 21-27 J in one of four S11 runs and
/// its restitution rose 0.18 to 0.26 (deciding-tradeoffs rule 1). The hints key
/// `"light_lumps": true` or `FE_LIGHT_LUMPS=1` turns it on at [`LIGHT_LUMP_KG`];
/// `FE_LIGHT_LUMP_KG` sets another threshold for measuring.
pub fn light_lump_kg(hint: bool) -> f64 {
    if let Some(v) = std::env::var("FE_LIGHT_LUMP_KG").ok().and_then(|v| v.parse().ok()) {
        return v;
    }
    if hint || std::env::var("FE_LIGHT_LUMPS").is_ok_and(|v| v == "1") {
        LIGHT_LUMP_KG
    } else {
        0.0
    }
}

pub(super) struct Sorter<'a> {
    cx: &'a Ctx<'a>,
    wheels: Vec<WheelDef>,
    class: Vec<Option<Class>>,
    host: Vec<Host>,
    reason: Vec<String>,
    groups: Vec<Group>,
    lump_seeds: Vec<Vec<usize>>,
    /// Components bolted to a lump's solids ([`LUMP_BOLTS`]) and the lump parts they are
    /// bolted to: the lump's trim once the lumps are made.
    lump_bolted: Vec<(Vec<usize>, Vec<usize>)>,
    /// [`lump_bolts_on`].
    pub lump_bolts: bool,
    /// Light lumps that ride as mass on their carrier ([`light_lump_kg`]).
    riding: Vec<super::classify::Riding>,
    /// The hints' `light_lumps` ([`light_lump_kg`]).
    pub light_lumps: bool,
    /// [`CLOSURE_SHARE`], or the hints' `closure_share`.
    pub closure_share: f64,
    zf: f64,
    zr: f64,
    w: f64,
    h: f64,
    /// The windscreen's base along the car ([`windscreen_base`]), when the model has one.
    cowl_z: Option<f64>,
}

/// A hood's height over its lesser plan extent at most this: a panel (the five models' hoods
/// 0.21-0.26 of it), not a bar or a box.
pub const HOOD_DEPTH: f64 = 0.6;

/// The windscreen's base along the car (m): the front end of the largest glass part that is
/// centred and high (half the car's height and up, its centroid within a tenth of the width of
/// the centre plane, in the front half of the wheelbase, 0.4 m2 or more); its frontmost point is
/// where it meets the cowl, and a hood lies ahead. None when no pane is found (the rule then
/// stands without it).
fn windscreen_base(s: &super::summary::Summary, w: f64, h: f64, mid_z: f64) -> Option<f64> {
    let mut best: Option<(f64, f64)> = None;
    for fp in &s.model.parts {
        if !fp.is_glass() || fp.excluded.is_some() {
            continue;
        }
        let c = fp.centroid();
        let a = fp.area_m2.unwrap_or(0.0);
        if c.x.abs() >= 0.1 * w || c.y < 0.5 * h || a < 0.4 || c.z < mid_z {
            continue;
        }
        // the front one of the two big centred panes (windscreen, backlight)
        let score = c.z;
        if std::env::var("FE_CLASS_DEBUG").is_ok() {
            eprintln!("windscreen candidate {}: {a:.2} m2 at {c:.2}, front {:.2}", fp.name, fp.hi().z);
        }
        if best.is_none_or(|(b, _)| score > b) {
            best = Some((score, fp.hi().z));
        }
    }
    best.map(|b| b.1)
}

/// A component's mass, centroid, box.
struct Ext {
    m: f64,
    cg: DVec3,
    lo: DVec3,
    hi: DVec3,
}

impl Ext {
    fn size(&self) -> DVec3 {
        self.hi - self.lo
    }
}

impl<'a> Sorter<'a> {
    pub fn new(cx: &'a Ctx<'a>, wheels: Vec<WheelDef>, class: Vec<Option<Class>>, host: Vec<Host>, reason: Vec<String>) -> Self {
        let m = &cx.s.model;
        let zf = wheels.iter().map(|w| w.centre.z).fold(f64::MIN, f64::max);
        let zr = wheels.iter().map(|w| w.centre.z).fold(f64::MAX, f64::min);
        let (w, h) = (m.width_m.max(1.0), m.height_m.max(0.8));
        let cowl_z = windscreen_base(cx.s, w, h, 0.5 * (zf + zr));
        Sorter { cx, wheels, class, host, reason, groups: Vec::new(), lump_seeds: Vec::new(), lump_bolted: Vec::new(), lump_bolts: false, riding: Vec::new(), light_lumps: false, closure_share: CLOSURE_SHARE, zf, zr, w, h, cowl_z }
    }

    fn ext(&self, parts: &[usize]) -> Ext {
        let (m, cg, lo, hi) = extent(self.cx.s, parts);
        Ext { m, cg, lo, hi }
    }

    fn group(&mut self, name: &str, kind: Kind, parts: &[usize], why: &str) -> usize {
        let g = self.groups.len();
        let e = self.ext(parts);
        self.groups.push(Group { name: name.into(), kind, parts: parts.to_vec(), joined: Vec::new(), mass_kg: 0.0, cg: e.cg, lo: e.lo, hi: e.hi, mirror: None });
        for &p in parts {
            self.class[p] = Some(kind.class());
            self.host[p] = Host::Group(g);
            self.reason[p] = why.to_string();
        }
        g
    }

    fn join_to(&self, parts: &[usize], want: impl Fn(Class) -> bool) -> Vec<String> {
        let mut kinds: Vec<String> = Vec::new();
        for &p in parts {
            for &(o, j) in &self.cx.adj[p] {
                if self.class[o].is_some_and(&want) {
                    let k = &self.cx.s.model.joins[j].kind;
                    if !kinds.contains(k) {
                        kinds.push(k.clone());
                    }
                }
            }
        }
        kinds
    }

    /// The slot a welded component takes by its position, if any.
    fn slot(&self, e: &Ext, gear: bool, body_kg: f64) -> Option<(&'static str, String)> {
        let (w, h, zf, zr) = (self.w, self.h, self.zf, self.zr);
        let sz = e.size();
        let c = e.cg;
        // (a closure or bumper is light against the body: a pickup's bed or a test
        // equipment plate in a bumper's place is not one)
        let light = e.m <= self.closure_share * body_kg;
        let at = format!(
            "{:.1} kg at ({:.2}, {:.2}, {:.2}), {:.2} x {:.2} x {:.2} m",
            e.m, c.x, c.y, c.z, sz.x, sz.y, sz.z
        );
        if light && e.m >= 3.0 && c.x.abs() >= 0.3 * w && sz.y >= 0.35 && sz.z >= 0.45 && c.z < zf - 0.2 && c.z > zr + 0.2 && c.y > 0.25 * h {
            return Some(("door", format!("{at}: on the side between the axles (door)")));
        }
        let centred = c.x.abs() < 0.1 * w;
        // a hood is a panel ahead of the windscreen's base (the cowl): the 2010 Yaris's
        // instrument-panel cross-car beam (23 kg, 1.35 x 0.62 x 0.45 m, under the windscreen
        // inside the cabin) passed the rest of the rule and took the slot from its real hood
        let panel = sz.y <= HOOD_DEPTH * sz.x.min(sz.z);
        let ahead = self.cowl_z.is_none_or(|zc| c.z > zc);
        if light && e.m >= 3.0 && centred && c.z > zf - 0.5 && c.y >= 0.5 * h && sz.x >= 0.45 * w && sz.z >= 0.35 && panel && ahead {
            return Some(("hood", format!("{at}: wide, on top, ahead of the front axle less 0.5 m (hood)")));
        }
        if light && e.m >= 3.0 && centred && c.z < zr + 0.4 && c.y >= 0.4 * h && sz.x >= 0.4 * w && (sz.z >= 0.3 || sz.y >= 0.3) {
            return Some(("trunk", format!("{at}: wide, high, behind the rear axle plus 0.4 m (boot lid or tailgate)")));
        }
        if light && e.m >= 1.0 && centred && sz.x >= 0.4 * w && c.y < 0.55 * h && (c.z > zf + 0.4 || c.z < zr - 0.4) {
            let fr = if c.z > zf + 0.4 { "F" } else { "R" };
            return Some((if fr == "F" { "bumper_F" } else { "bumper_R" }, format!("{at}: wide, low, past an axle by 0.4 m (bumper)")));
        }
        let wy = self.wheels.iter().map(|x| x.centre.y).fold(0.0, f64::max);
        let dz_f = (c.z - zf).abs();
        let dz_r = (c.z - zr).abs();
        if gear && e.m >= 5.0 && c.y < wy + 0.25 && c.x.abs() < 0.15 * w && sz.x >= 0.4 && dz_f.min(dz_r) < 0.9 {
            let fr = if dz_f <= dz_r { "subframe_F" } else { "subframe_R" };
            return Some((fr, format!("{at}: low, near an axle, joined to the running gear (subframe)")));
        }
        None
    }

    /// Steps 3-4: each welded component other than the body.
    pub fn components(&mut self, comps: Vec<Vec<usize>>) {
        let body = self.group("body", Kind::Body, &comps[0], "the heaviest welded component of metal sheets (body)");
        let be = self.ext(&comps[0]);
        let wb = (self.zf - self.zr).max(1.0);
        let mut slots: Vec<(String, usize, String)> = Vec::new();
        let mut rest: Vec<usize> = Vec::new();
        for (ci, c) in comps.iter().enumerate().skip(1) {
            let e = self.ext(c);
            let gear = !self.join_to(c, |k| k == Class::RunningGear).is_empty();
            if std::env::var("FE_CLASS_DEBUG").is_ok() && e.m >= 1.0 {
                let names: Vec<&str> = c.iter().take(4).map(|&p| self.cx.s.model.parts[p].name.as_str()).collect();
                eprintln!("component {ci} (cowl {:?}): {:.1} kg cg {:.2} size {:.2} zf {:.2} zr {:.2} w {:.2} h {:.2} body {:.1}: {:?} -> {:?}", self.cowl_z, e.m, e.cg, e.size(), self.zf, self.zr, self.w, self.h, be.m, names, self.slot(&e, gear, be.m).map(|x| x.0));
            }
            if e.m >= 0.25 * be.m && e.size().z >= 0.6 * wb && e.cg.y < be.cg.y - 0.1 {
                slots.push(("frame".into(), ci, format!("{:.1} kg, {:.2} m long, under the body: a second heavy welded component (frame)", e.m, e.size().z)));
            } else if let Some((s, why)) = self.slot(&e, gear, be.m) {
                slots.push((s.into(), ci, why));
            } else {
                rest.push(ci);
            }
        }
        // plastic covers: non-metal sheets in a bumper's place
        let covers: Vec<usize> = (0..self.class.len())
            .filter(|&p| {
                let fp = &self.cx.s.model.parts[p];
                self.class[p].is_none() && fp.kind == "shell" && !fp.is_metal_shell() && !fp.is_glass() && fp.mat().model != "RIGID" && fp.mat().model != "NULL"
            })
            .collect();
        let mut cover_slots: Vec<(String, usize, String)> = Vec::new();
        for p in covers {
            if let Some((s, why)) = self.slot(&self.ext(&[p]), false, be.m).filter(|(s, _)| s.starts_with("bumper")) {
                cover_slots.push((s.into(), p, format!("{why} (a cover)")));
            }
        }
        super::audit::face_only(&mut cover_slots, super::audit::cover_face_on(), |p| (self.ext(&[p]).lo.z, self.ext(&[p]).hi.z));
        // the heaviest component takes a slot; doors by side, front to back
        let frame = slots.iter().find(|x| x.0 == "frame").map(|x| (x.1, x.2.clone()));
        if let Some((ci, why)) = frame {
            self.group("frame", Kind::Frame, &comps[ci], &why);
        }
        let mut doors: Vec<(usize, String, f64, f64)> = slots
            .iter()
            .filter(|x| x.0 == "door")
            .map(|x| {
                let e = self.ext(&comps[x.1]);
                (x.1, x.2.clone(), e.cg.x, e.cg.z)
            })
            .collect();
        doors.sort_by(|a, b| b.3.total_cmp(&a.3));
        let mut made: Vec<(String, usize)> = Vec::new();
        for (side, left) in [("L", true), ("R", false)] {
            let mine: Vec<&(usize, String, f64, f64)> = doors.iter().filter(|d| (d.2 > 0.0) == left).collect();
            for (k, d) in mine.iter().enumerate() {
                if k >= 2 {
                    rest.push(d.0);
                    continue;
                }
                let name = format!("door_{}{side}", if k == 0 { "F" } else { "R" });
                let g = self.group(&name, Kind::Door, &comps[d.0], &d.1);
                made.push((name, g));
            }
        }
        for (a, b) in [("door_FL", "door_FR"), ("door_RL", "door_RR")] {
            let ga = made.iter().find(|x| x.0 == a).map(|x| x.1);
            let gb = made.iter().find(|x| x.0 == b).map(|x| x.1);
            if let (Some(ga), Some(gb)) = (ga, gb) {
                self.groups[gb].mirror = Some(ga);
            }
        }
        for (slot, kind) in [("hood", Kind::Hood), ("trunk", Kind::Trunk), ("bumper_F", Kind::Bumper), ("bumper_R", Kind::Bumper), ("subframe_F", Kind::Subframe), ("subframe_R", Kind::Subframe)] {
            let mut mine: Vec<&(String, usize, String)> = slots.iter().filter(|x| x.0 == slot).collect();
            mine.sort_by(|a, b| self.ext(&comps[b.1]).m.total_cmp(&self.ext(&comps[a.1]).m).then(a.1.cmp(&b.1)));
            let mut parts: Vec<usize> = Vec::new();
            let mut why = String::new();
            if let Some(first) = mine.first() {
                parts.extend(&comps[first.1]);
                why = first.2.clone();
            }
            for x in mine.iter().skip(1) {
                if kind == Kind::Bumper {
                    parts.extend(&comps[x.1]);
                } else {
                    rest.push(x.1);
                }
            }
            // a bumper is two parts (rulebook P1, N3): the steel beam (its welded components)
            // and the plastic cover, each with its own nodes and strength
            if kind == Kind::Bumper {
                let end = &slot[slot.len() - 1..];
                let mut cover: Vec<usize> = cover_slots.iter().filter(|x| x.0 == slot).map(|x| x.1).collect();
                // a cover too light for its own nodes at N5's least node mass (a display shell
                // of no mass) stays the beam's
                if !parts.is_empty() && self.ext(&cover).m < super::bumper::COVER_LEAST * super::bumper::COVER_KG_LO {
                    parts.append(&mut cover);
                }
                if !parts.is_empty() {
                    self.group(&super::bumper::beam_name(end), kind, &parts, &format!("{why} (the beam)"));
                }
                if let Some(x) = cover_slots.iter().find(|x| x.0 == slot).filter(|_| !cover.is_empty()) {
                    self.group(slot, kind, &cover, &x.2);
                }
                continue;
            }
            for x in cover_slots.iter().filter(|x| x.0 == slot) {
                parts.push(x.1);
                if why.is_empty() {
                    why = x.2.clone();
                }
            }
            if !parts.is_empty() {
                self.group(slot, kind, &parts, &why);
            }
        }
        self.rest(&comps, rest, body);
    }

    /// A pickup's bed (rulebook §12.t): a welded component bolted to the frame (joined to the
    /// frame's own parts, not to the cab), too heavy for a closure (over [`CLOSURE_SHARE`] of
    /// the cab), wide (0.6 of the car's width), long (0.3 of the wheelbase), on the frame
    /// (its centroid above the frame's) and behind the cab (its centroid behind the cab's
    /// rear end). The Silverado's 138 kg of `bd-*` sheets are one such component, bolted to
    /// the rear rails at eight points.
    fn bed_test(&self, c: &[usize], e: &Ext, body: usize, frame: usize) -> Option<String> {
        let (cab, fr) = (&self.groups[body], &self.groups[frame]);
        let fparts: std::collections::HashSet<usize> = fr.parts.iter().copied().collect();
        let cparts: std::collections::HashSet<usize> = cab.parts.iter().copied().collect();
        let joined = |set: &std::collections::HashSet<usize>| c.iter().any(|&p| self.cx.adj[p].iter().any(|&(o, _)| set.contains(&o)));
        let wb = (self.zf - self.zr).max(1.0);
        let sz = e.size();
        let ok = joined(&fparts) && !joined(&cparts) && e.m > CLOSURE_SHARE * cab.mass_kg.max(self.ext(&cab.parts).m) && sz.x >= 0.6 * self.w && sz.z >= 0.3 * wb && e.cg.y > fr.cg.y && e.cg.z < cab.lo.z;
        ok.then(|| {
            format!(
                "{:.1} kg welded group bolted to the frame behind the cab ({:.2} x {:.2} x {:.2} m, centroid z {:.2} behind the cab's end {:.2}): the bed",
                e.m, sz.x, sz.y, sz.z, e.cg.z, cab.lo.z
            )
        })
    }

    /// Whether part `p` will be a lump's (step 5's seeds: an unclassified solid or rigid part
    /// of 8 kg or more, or a part of a compact heavy component).
    fn lump_part(&self, p: usize, heavy: &std::collections::HashSet<usize>) -> bool {
        let fp = &self.cx.s.model.parts[p];
        heavy.contains(&p) || (self.class[p].is_none() && (fp.kind == "solid" || fp.mat().model == "RIGID") && fp.total_kg() >= 8.0)
    }

    /// The lump parts a component is bolted to ([`LUMP_BOLTS`]), if any.
    fn bolted_to_lump(&self, c: &[usize], heavy: &std::collections::HashSet<usize>) -> Vec<usize> {
        let mut out: Vec<usize> = Vec::new();
        for &p in c {
            for &(o, j) in &self.cx.adj[p] {
                if !c.contains(&o) && LUMP_BOLTS.contains(&self.cx.s.model.joins[j].kind.as_str()) && self.lump_part(o, heavy) && !out.contains(&o) {
                    out.push(o);
                }
            }
        }
        out
    }

    /// Step 4: compact heavy components are lumps (later); a component bolted to a lump's
    /// solids is that lump's (rulebook §12, P16: its mass on the lump, no node of its own);
    /// those joined to the body (or the frame) are its; the rest are trim.
    fn rest(&mut self, comps: &[Vec<usize>], mut rest: Vec<usize>, body: usize) {
        rest.sort_unstable();
        let frame = self.groups.iter().position(|g| g.kind == Kind::Frame);
        let mut lumps: Vec<usize> = Vec::new();
        let compact = |e: &Ext| e.m >= 8.0 && e.size().max_element() <= LUMP_SIZE;
        let heavy: std::collections::HashSet<usize> = rest.iter().filter(|&&ci| self.class[comps[ci][0]].is_none() && compact(&self.ext(&comps[ci]))).flat_map(|&ci| comps[ci].iter().copied()).collect();
        for &ci in &rest {
            let c = &comps[ci];
            if self.class[c[0]].is_some() || heavy.contains(&c[0]) {
                continue;
            }
            let on = if self.lump_bolts { self.bolted_to_lump(c, &heavy) } else { Vec::new() };
            if !on.is_empty() {
                let e = self.ext(c);
                let why = format!(
                    "{:.1} kg welded group bolted ({}) to a lump's solid ({}), not welded to the body: the lump's own part (its mass on the lump, no node of its own)",
                    e.m,
                    LUMP_BOLTS.join(" or "),
                    on.iter().map(|&o| self.cx.s.model.parts[o].name.clone()).collect::<Vec<_>>().join(", ")
                );
                for &p in c {
                    self.reason[p] = why.clone();
                }
                self.lump_bolted.push((c.clone(), on));
            }
        }
        let bolted: std::collections::HashSet<usize> = self.lump_bolted.iter().flat_map(|x| x.0.iter().copied()).collect();
        loop {
            let mut changed = false;
            for &ci in &rest {
                let c = &comps[ci];
                if self.class[c[0]].is_some() || lumps.contains(&ci) || bolted.contains(&c[0]) {
                    continue;
                }
                let e = self.ext(c);
                if compact(&e) {
                    lumps.push(ci);
                    continue;
                }
                if let Some(f) = frame {
                    if let Some(why) = self.bed_test(c, &e, body, f) {
                        let bed = match self.groups.iter().position(|g| g.is_bed()) {
                            Some(b) => {
                                for &p in c {
                                    self.class[p] = Some(Class::Frame);
                                    self.host[p] = Host::Group(b);
                                    self.reason[p] = why.clone();
                                }
                                self.groups[b].parts.extend(c.iter().copied());
                                let e2 = self.ext(&self.groups[b].parts.clone());
                                (self.groups[b].lo, self.groups[b].hi, self.groups[b].cg) = (e2.lo, e2.hi, e2.cg);
                                b
                            }
                            None => self.group(super::classify::BED, Kind::Frame, c, &why),
                        };
                        let _ = bed;
                        changed = true;
                        continue;
                    }
                }
                for (target, cl) in [(Some(body), Class::Body), (frame, Class::Frame)] {
                    let Some(g) = target else { continue };
                    // fastened to it (welds, bolts): a component hung on the body by springs
                    // or joints only (an exhaust on its hangers, bolted to the engine's
                    // manifolds) is not its structure but trim
                    let kinds: Vec<String> = self.join_to(c, |k| k == cl).into_iter().filter(|k| !self.lump_bolts || super::classify_gear::FASTENINGS.contains(&k.as_str())).collect();
                    if kinds.is_empty() {
                        continue;
                    }
                    let why = format!("{:.1} kg welded group joined to the {} by {}: part of it", e.m, self.groups[g].name, kinds.join(", "));
                    for &p in c {
                        self.class[p] = Some(cl);
                        self.host[p] = Host::Group(g);
                        self.reason[p] = why.clone();
                    }
                    self.groups[g].parts.extend(c.iter().copied());
                    self.groups[g].joined.extend(c.iter().copied());
                    changed = true;
                    break;
                }
            }
            if !changed {
                break;
            }
        }
        for ci in lumps {
            for &p in &comps[ci] {
                self.reason[p] = "a compact heavy welded group (8 kg, 1.3 m): a lump".into();
            }
            self.lump_seeds.push(comps[ci].clone());
        }
    }
}

impl<'a> Sorter<'a> {
    /// Step 5: lumps (solids and rigid parts of 8 kg or more, and the compact heavy welded
    /// groups); lumps joined together are one; the heaviest in the front half is `engine`.
    pub fn lumps(&mut self) {
        let s = self.cx.s;
        let n = self.class.len();
        let mut seeds = std::mem::take(&mut self.lump_seeds);
        // the components bolted to a lump's solids are its own parts (their mass on its nodes,
        // no node of their own; what they are joined to holds the lump): seeds, merged below
        // with the lumps they are bolted to (an alternator on its mount bracket is the engine's)
        let bolted: std::collections::HashSet<usize> = self.lump_bolted.iter().flat_map(|x| x.0.iter().copied()).collect();
        for (c, _) in std::mem::take(&mut self.lump_bolted) {
            seeds.push(c.into_iter().filter(|&p| self.class[p].is_none()).collect());
        }
        seeds.retain(|x| !x.is_empty());
        for p in 0..n {
            let fp = &s.model.parts[p];
            if self.class[p].is_none() && (fp.kind == "solid" || fp.mat().model == "RIGID") && fp.total_kg() >= 8.0 {
                seeds.push(vec![p]);
                self.reason[p] = format!("a {} of {:.1} kg ({}): a lump", fp.kind, fp.total_kg(), fp.mat().model);
            }
        }
        // merge seeds joined to each other
        let mut owner = vec![usize::MAX; n];
        for (k, sd) in seeds.iter().enumerate() {
            for &p in sd {
                owner[p] = k;
            }
        }
        let mut uf: Vec<usize> = (0..seeds.len()).collect();
        let find = |uf: &mut Vec<usize>, mut a: usize| {
            while uf[a] != a {
                a = uf[a];
            }
            a
        };
        for (k, sd) in seeds.iter().enumerate() {
            for &p in sd {
                for &(o, _) in &self.cx.adj[p] {
                    if owner[o] != usize::MAX {
                        let (a, b) = (find(&mut uf, k), find(&mut uf, owner[o]));
                        uf[a.max(b)] = a.min(b);
                    }
                }
            }
        }
        let mut merged: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for (k, sd) in seeds.iter().enumerate() {
            merged.entry(find(&mut uf, k)).or_default().extend(sd);
        }
        let mut lumps: Vec<Vec<usize>> = merged.into_values().collect();
        lumps.sort_by(|a, b| self.ext(b).m.total_cmp(&self.ext(a).m).then(a[0].cmp(&b[0])));
        let mid = 0.5 * (self.zf + self.zr);
        let mut engine = false;
        let mut names: Vec<String> = Vec::new();
        for l in lumps {
            let e = self.ext(&l);
            // (named by its heaviest part not bolted on)
            let own: Vec<usize> = l.iter().copied().filter(|p| !bolted.contains(p)).collect();
            let named = if own.is_empty() { &l } else { &own };
            let heaviest = *named.iter().max_by(|&&a, &&b| s.model.parts[a].total_kg().total_cmp(&s.model.parts[b].total_kg())).unwrap();
            let mut name = if !engine && e.cg.z > mid && e.m >= 50.0 {
                engine = true;
                "engine".to_string()
            } else {
                format!("lump_{}", label(&s.model.parts[heaviest].name))
            };
            let base = name.clone();
            let mut k = 2;
            while names.contains(&name) {
                name = format!("{base}{k}");
                k += 1;
            }
            names.push(name.clone());
            let why: Vec<String> = l.iter().map(|&p| self.reason[p].clone()).collect();
            let g = self.group(&name, Kind::Lump, &l, "");
            for (&p, w) in l.iter().zip(why) {
                self.reason[p] = format!("{w} (group {})", self.groups[g].name);
            }
        }
    }

    /// Whether lump `l` (its parts) is in the front's stack-up: ahead of the engine's front face,
    /// its box overlapping the engine's across the car and in height, so the front crushes it
    /// against the engine (a radiator pack in front of the block). Such a lump keeps its cluster
    /// whatever its mass: its depth stacks up in the crush.
    fn stack_up(&self, e: &Ext, engine: Option<&Ext>) -> bool {
        let Some(en) = engine else { return false };
        let fwd = (self.zf - self.zr).signum();
        let ahead = fwd * (e.cg.z - if fwd > 0.0 { en.hi.z } else { en.lo.z }) > -super::nodes::LUMP_HALF;
        let over = |k: usize| e.lo[k] < en.hi[k] && e.hi[k] > en.lo[k];
        ahead && over(0) && over(1)
    }

    /// Step 7 (after the trim): every lump group lighter than [`light_lump_kg`] with its trim, out
    /// of the front's stack-up ([`Sorter::stack_up`]) and fastened (`classify_gear::FASTENINGS`)
    /// to the body or the frame, rides as mass on that group (rulebook P17): its parts and its
    /// trim become that group's trim, recorded with their FE join points to it for `mass::ride`,
    /// and the lump's group is removed.
    pub fn ride_light(&mut self) {
        let light = light_lump_kg(self.light_lumps);
        let s = self.cx.s;
        let mut g = 0;
        while g < self.groups.len() {
            if self.groups[g].kind != Kind::Lump || self.groups[g].name == "engine" {
                g += 1;
                continue;
            }
            let parts: Vec<usize> = (0..self.host.len()).filter(|&p| self.host[p] == Host::Group(g)).collect();
            let e = self.ext(&parts);
            let engine = self.groups.iter().position(|x| x.name == "engine").map(|k| self.ext(&self.groups[k].parts));
            if e.m >= light || self.stack_up(&e, engine.as_ref()) {
                g += 1;
                continue;
            }
            let mut on: Vec<(usize, DVec3)> = Vec::new();
            for &p in &parts {
                for &(o, j) in &self.cx.adj[p] {
                    let jn = &s.model.joins[j];
                    if parts.contains(&o) || !super::classify_gear::FASTENINGS.contains(&jn.kind.as_str()) {
                        continue;
                    }
                    let Host::Group(t) = self.host[o] else { continue };
                    let sheet = matches!(self.groups[t].kind, Kind::Body | Kind::Frame) && matches!(self.class[o], Some(Class::Body | Class::Frame));
                    // or a lump that stays one (heavier than `light`, the engine): its trim
                    let lump = t != g && self.groups[t].kind == Kind::Lump && (self.groups[t].name == "engine" || self.ext(&(0..self.host.len()).filter(|&p| self.host[p] == Host::Group(t)).collect::<Vec<_>>()).m >= light);
                    if sheet || lump {
                        on.extend(jn.points_m.iter().map(|q| (t, DVec3::from_array(*q))));
                    }
                }
            }
            // the body or frame first, else the lump, with the most join points (ties: the lower group)
            let rank = |t: usize| (matches!(self.groups[t].kind, Kind::Body | Kind::Frame), on.iter().filter(|x| x.0 == t).count(), std::cmp::Reverse(t));
            let Some(t) = (0..self.groups.len()).filter(|&t| on.iter().any(|x| x.0 == t)).max_by_key(|&t| rank(t)) else {
                g += 1;
                continue;
            };
            let on_lump = self.groups[t].kind == Kind::Lump;
            let joins: Vec<DVec3> = on.iter().filter(|x| x.0 == t).map(|x| x.1).collect();
            let name = self.groups[g].name.clone();
            let why = if on_lump {
                format!(
                    "a {:.1} kg lump with its trim (under {light} kg, out of the front's stack-up) fastened to the lump {} at {} FE join points: its trim, in its frame's mass and moments exactly (rulebook P17; was group {name})",
                    e.m,
                    self.groups[t].name,
                    joins.len()
                )
            } else {
                format!(
                    "a {:.1} kg lump with its trim (under {light} kg, out of the front's stack-up) fastened to the {} at {} FE join points: rides as mass on its nodes nearest those joins, mass and centre of mass exact (rulebook P17; was group {name})",
                    e.m,
                    self.groups[t].name,
                    joins.len()
                )
            };
            let t2 = if t > g { t - 1 } else { t };
            for &p in &parts {
                self.class[p] = Some(Class::Trim);
                self.reason[p] = why.clone();
            }
            // the group goes: every host index past it moves down one
            for h in self.host.iter_mut() {
                match *h {
                    Host::Group(k) if k == g => *h = Host::Group(t2),
                    Host::Group(k) if k > g => *h = Host::Group(k - 1),
                    _ => {}
                }
            }
            self.groups.remove(g);
            for x in self.groups.iter_mut() {
                x.mirror = x.mirror.and_then(|m| if m == g { None } else if m > g { Some(m - 1) } else { Some(m) });
            }
            for r in self.riding.iter_mut() {
                if r.carrier > g {
                    r.carrier -= 1;
                }
            }
            self.riding.push(super::classify::Riding { name, parts, carrier: t2, on_lump, kg: e.m, cg: e.cg, joins, why });
        }
    }

    /// Step 6: trim is carried by the group fewest joins away.
    pub fn trim(&mut self) {
        let n = self.class.len();
        let prio = |k: Kind| match k {
            Kind::Lump => 0,
            Kind::Door | Kind::Hood | Kind::Trunk => 1,
            Kind::Bumper | Kind::Panel => 2,
            Kind::Subframe => 3,
            Kind::Frame => 4,
            Kind::Body => 5,
            Kind::Hub(_) => 6,
        };
        let mut src = Vec::new();
        for p in 0..n {
            match self.host[p] {
                Host::Group(g) => src.push((p, prio(self.groups[g].kind) * 100_000 + g)),
                Host::Hub(w) | Host::Wheel(w) => src.push((p, 600_000 + w)),
                _ => {}
            }
        }
        let best = hops(self.cx, &src, n);
        // a hub or a lump is a rigid frame: it carries trim that rides it (rulebook W8), on
        // its wheel's side within SUSP_REACH of the wheel's centre, or with its centroid in
        // the lump's box grown by LUMP_TRIM_REACH. Other trim goes to the deformable groups
        // (body, frame, closures, bumpers, subframes), fewest joins away: an anti-roll bar to
        // the subframe it is bracketed to, a drive shaft to the frame it runs under.
        let deformable: Vec<(usize, usize)> = src.iter().copied().filter(|&(_, lab)| lab < 600_000 && lab / 100_000 > 0).collect();
        let fallback = hops(self.cx, &deformable, n);
        let s = self.cx.s;
        let rides = |p: usize, lab: usize| -> bool {
            let (pr, g) = (lab / 100_000, lab % 100_000);
            let fp = &s.model.parts[p];
            if pr >= 6 {
                return super::classify_gear::hub_may_carry(fp, &self.wheels[g]);
            }
            if pr == 0 {
                let gr = &self.groups[g];
                let c = fp.centroid();
                let m = DVec3::splat(LUMP_TRIM_REACH);
                return fp.box_lo_m.is_some() && c.cmpge(gr.lo - m).all() && c.cmple(gr.hi + m).all();
            }
            true
        };
        // a bumper beam's walls (`bumper::Wall`), made when trim first lands on the beam
        let mut walls: std::collections::HashMap<usize, super::bumper::Wall> = Default::default();
        let face_off = std::env::var("FE_TRIM_FACE").is_ok_and(|v| v == "0");
        for p in 0..n {
            if self.class[p].is_some() {
                continue;
            }
            self.class[p] = Some(Class::Trim);
            let pick = match best[p] {
                Some((_, lab)) if !rides(p, lab) => fallback[p].or(best[p]),
                b => b,
            };
            match pick {
                Some((h, lab)) => {
                    let (pr, g) = (lab / 100_000, lab % 100_000);
                    let (hst, nm) = if pr >= 6 {
                        (Host::Hub(g), format!("hub {}", self.wheels[g].name))
                    } else {
                        (Host::Group(g), self.groups[g].name.clone())
                    };
                    self.host[p] = hst;
                    self.reason[p] = format!("trim: carried by {nm} ({h} joins away)");
                    // trim at a car's end (rulebook §12.ag): trim whose carrier fewest joins away
                    // is a bumper beam, lying out past the beam's outer wall (its FE nodes' mass-
                    // weighted mean lead past the beam's own front-most steel in their lateral strip,
                    // behind its rear-most for a rear beam: `bumper::lead_past_beam`), is the car's face there
                    // and rides the end's cover when the car has one: the cover is the surface
                    // there, with its skin nodes on it; on the beam's frame it led the beam's nodes
                    // into the wall (the 2012 Camry's foam absorber 88 mm, 5-15 cm ahead of them)
                    if pr < 6 && super::bumper::is_beam(&nm) && !face_off {
                        let cover = super::bumper::cover_name(&nm).and_then(|c| self.groups.iter().position(|x| x.name == c && x.kind == Kind::Bumper));
                        if let Some(cv) = cover {
                            let front = nm.ends_with('F');
                            let wall = walls.entry(g).or_insert_with(|| super::bumper::Wall::new(s, &self.groups[g].parts, front));
                            let lead = super::bumper::lead_past_beam(s, wall, p);
                            if std::env::var("FE_CLASS_DEBUG").is_ok() {
                                eprintln!("trim on {nm}: {} {:.2} kg, mean lead past its wall {:?}", s.model.parts[p].name, s.model.parts[p].total_kg(), lead);
                            }
                            if let Some(lead) = lead.filter(|&l| l > 0.0) {
                                self.host[p] = Host::Group(cv);
                                self.reason[p] = format!(
                                    "trim joined to {nm} ({h} joins away), {:.0} mm (mean) {} the beam's {} wall: the car's face, carried by the cover {} (rulebook §12.ag)",
                                    lead * 1e3,
                                    if front { "ahead of" } else { "behind" },
                                    if front { "front" } else { "rear" },
                                    self.groups[cv].name
                                );
                            }
                        }
                    }
                }
                None => {
                    self.host[p] = Host::Nearest;
                    self.reason[p] = "trim joined to nothing: its mass to the nearest body or closure node".into();
                }
            }
        }
    }

    pub fn finish(mut self) -> Classification {
        let s = self.cx.s;
        // the hubs: one group per wheel, mirrored right to left
        for wi in 0..self.wheels.len() {
            let parts: Vec<usize> = (0..self.class.len()).filter(|&p| self.host[p] == Host::Hub(wi)).collect();
            let name = format!("hub_{}", self.wheels[wi].name.to_ascii_lowercase());
            let c = self.wheels[wi].centre;
            self.groups.push(Group { name, kind: Kind::Hub(wi), parts, joined: Vec::new(), mass_kg: 0.0, cg: c, lo: c, hi: c, mirror: None });
        }
        for g in 0..self.groups.len() {
            if let Kind::Hub(w) = self.groups[g].kind {
                let c = self.wheels[w].centre;
                let twin = self.groups.iter().position(|o| matches!(o.kind, Kind::Hub(v) if v != w && (self.wheels[v].centre.z - c.z).abs() < 0.05 && self.wheels[v].centre.x > 0.0));
                if c.x < 0.0 {
                    self.groups[g].mirror = twin;
                }
            }
        }
        for p in 0..self.class.len() {
            let kg = s.model.parts[p].total_kg();
            match self.host[p] {
                Host::Group(g) => self.groups[g].mass_kg += kg,
                Host::Hub(w) => {
                    let g = self.groups.iter().position(|x| x.kind == Kind::Hub(w)).unwrap();
                    self.groups[g].mass_kg += kg;
                }
                _ => {}
            }
        }
        let body_on_frame = self.body_on_frame();
        let deck_notes = self.deck_notes();
        let mut wheels = self.wheels;
        for w in wheels.iter_mut() {
            w.wheel_kg = 0.0;
        }
        for p in 0..self.class.len() {
            if let Host::Wheel(w) = self.host[p] {
                wheels[w].wheel_kg += s.model.parts[p].total_kg();
            }
        }
        let decisions = (0..self.class.len())
            .map(|p| {
                let fp = &s.model.parts[p];
                let host = match self.host[p] {
                    Host::Group(g) => self.groups[g].name.clone(),
                    Host::Wheel(w) => format!("wheel {}", wheels[w].name),
                    Host::Hub(w) => format!("hub {}", wheels[w].name),
                    Host::Nearest => "nearest body or closure node".into(),
                    Host::None => "-".into(),
                };
                Decision { id: fp.id, name: fp.name.clone(), class: self.class[p].unwrap_or(Class::Trim), host, kg: kg_of(fp), reason: self.reason[p].clone() }
            })
            .collect();
        Classification { lump_bolts: self.lump_bolts, riding: self.riding, tyre_stops: false, sheet_shear: false, lump_half: Default::default(), depth_shift: Default::default(), groups: self.groups, wheels, host: self.host, decisions, zf: self.zf, zr: self.zr, width: self.w, height: self.h, body_on_frame, deck_notes }
    }

    /// A body on a ladder frame (rulebook §12.t), from the data: a frame group, the cab bolted
    /// to it by its own mounts, the bed if one was found; the evidence for the report.
    fn body_on_frame(&self) -> Option<super::classify::BodyOnFrame> {
        let s = self.cx.s;
        let f = self.groups.iter().position(|g| g.kind == Kind::Frame && !g.is_bed())?;
        let b = self.groups.iter().position(|g| g.kind == Kind::Body)?;
        let of = |p: usize| match self.host[p] {
            Host::Group(g) => Some(g),
            _ => None,
        };
        let (mut cab_joins, mut lumps) = (0usize, std::collections::BTreeSet::new());
        for j in &s.model.joins {
            let (Some(&a), Some(&c)) = (s.part_index.get(&j.a), s.part_index.get(&j.b)) else { continue };
            let (ga, gc) = (of(a), of(c));
            if (ga == Some(b) && gc == Some(f)) || (ga == Some(f) && gc == Some(b)) {
                cab_joins += j.points_m.len().max(1);
            }
            for (x, y) in [(ga, gc), (gc, ga)] {
                if let (Some(x), Some(y)) = (x, y) {
                    if x == f && self.groups[y].kind == Kind::Lump {
                        lumps.insert(self.groups[y].name.clone());
                    }
                }
            }
        }
        let fp = self.groups[f].parts[0];
        let mut why = vec![
            format!("frame: {}", self.reason[fp]),
            format!("cab: the body, joined to the frame at {cab_joins} FE join points (its mounts, clustered in `hardware`)"),
            format!("on the frame: {}", if lumps.is_empty() { "no lump".into() } else { lumps.into_iter().collect::<Vec<_>>().join(", ") }),
        ];
        let bed = self.groups.iter().find(|g| g.is_bed()).map(|g| {
            why.push(format!("bed: {}", self.reason[g.parts[0]]));
            g.name.clone()
        });
        Some(super::classify::BodyOnFrame { frame: self.groups[f].name.clone(), cab: self.groups[b].name.clone(), bed, why })
    }

    /// An asymmetric deck: a closure's part whose mirror twin (the same name, its centroid
    /// mirrored within 3 cm) is carried by a group that is not a closure (a door welded shut
    /// into the body on one side only).
    fn deck_notes(&self) -> Vec<String> {
        let s = self.cx.s;
        let mut out = Vec::new();
        for gr in self.groups.iter().filter(|g| matches!(g.kind, Kind::Door | Kind::Hood | Kind::Trunk)) {
            let mut twins: Vec<String> = Vec::new();
            let mut kg = 0.0;
            for &p in &gr.parts {
                let fp = &s.model.parts[p];
                let m = fp.centroid() * glam::DVec3::new(-1.0, 1.0, 1.0);
                for (q, fq) in s.model.parts.iter().enumerate() {
                    if q == p || fq.name != fp.name || fq.box_lo_m.is_none() || fq.centroid().distance(m) > 0.03 {
                        continue;
                    }
                    if let Host::Group(h) = self.host[q] {
                        if !matches!(self.groups[h].kind, Kind::Door | Kind::Hood | Kind::Trunk) {
                            twins.push(format!("{} {} ({})", fq.id, fq.name, self.groups[h].name));
                            kg += fq.total_kg();
                        }
                    }
                }
            }
            if !twins.is_empty() {
                out.push(format!(
                    "asymmetric deck: {}'s mirror twin parts ({kg:.1} kg) are welded into another group, so that side has no closure there: {}",
                    gr.name,
                    twins.join(", ")
                ));
            }
        }
        out
    }
}

fn kg_of(p: &super::summary::FePart) -> f64 {
    p.total_kg()
}
