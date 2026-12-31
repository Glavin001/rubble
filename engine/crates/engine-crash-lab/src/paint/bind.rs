//! Ties a drawing's corners to the metal that carries them.
//!
//! Each follows the nearest triangle of its own part: where on it, and how far off. A panel the
//! solver has as one sheet with a neighbour, or that is too small for a sheet, follows the metal
//! next to it on the same door, lid or body. Trim that has no metal of its own is told here what
//! it is fixed to, and hangs from that (see `hang`), as does all that stands off its metal.

use super::glb::{Corner, Drawn};
use super::hang::{points, Net};
use engine_crash::{model::SKIN, Model};
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

/// A corner of the drawing on the metal: the triangle, its place there (the weights of the
/// second and third corner), and how far off that it lies (m).
#[derive(Clone, Copy, Debug)]
pub struct Tied {
    pub corner: Corner,
    pub tri: u32,
    pub on: [f64; 2],
    pub off: DVec3,
    /// If it hangs, the place on the metal that it is nearest to, whose folds are its own, and how far off that is.
    pub skin: Option<(u32, [f64; 2], f64)>,
}

/// Metal further away than this from a part's own is no longer thought to carry it (m).
const OWN: f64 = 0.1;
/// What keeps its shape is fixed to the metal this close to the box round it (m).
const AROUND: f64 = 0.12;
const RIM: f64 = 0.02;
/// What is further off its metal than this hangs from it (m).
const OFF: f64 = 0.025;
/// A sheet of the drawing hangs as a whole if this much of it is that far off, or lies on metal
/// here and there: half on it and half hung, it would part along the middle.
const MUCH: f64 = 0.1;

/// What else moves as one, by the front of its name.
const WHOLE: [&str; 14] = [
    "bumper_cover_front",
    "bumper_cover_rear",
    "fender_l",
    "fender_r",
    "headlamp_l",
    "headlamp_r",
    "tail_lamp_l",
    "tail_lamp_r",
    "lump_fuel",
    "lump_powertrain",
    "lump_battery",
    "lump_steering",
    "lump_subframe_front",
    "lump_subframe_rear",
];

/// What moves as one: each door, lid, cover, wing, wheel and lump, and the rest of the car.
fn region(name: &str) -> String {
    let n = name.to_lowercase();
    let side = |s: &str| n.ends_with(s) || n.contains(&format!("{s}_"));
    let end = |s: [&str; 2]| if side(s[0]) || side(s[1]) { 'l' } else { 'r' };
    let has = |k: &str| n.contains(k);
    let starts = |all: &[&str]| all.iter().any(|k| n.starts_with(k));
    if has("door_front") || starts(&["door_trim", "handle", "mirror"]) && !has("_rl") && !has("_rr")
    {
        format!("door_f{}", end(["_l", "_fl"]))
    } else if has("door_rear") || starts(&["door_trim", "handle"]) {
        format!("door_r{}", end(["_l", "_rl"]))
    } else if starts(&["hood"]) {
        "hood".into()
    } else if starts(&["trunk"]) && has("_c") {
        // Those at its sides are the car's rear corners, or lie under its floor.
        "trunk".into()
    } else if let Some(k) = WHOLE.iter().find(|k| n.starts_with(*k)) {
        // The front of its name: what is fixed to it bears that too.
        k.to_string()
    } else if starts(&["hub_caliper"]) {
        // A caliper does not turn with the wheel.
        format!("knuckle{}", &n[n.len() - 3..])
    } else if starts(&["wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr", "rim", "hub"]) {
        format!("wheel{}", &n[n.len() - 3..])
    } else if starts(&["knuckle", "weight"]) {
        // Each by itself: a wheel that has come off leaves its knuckle behind.
        n
    } else {
        "body".into()
    }
}

/// The parts that something drawn without metal of its own is fixed to, and whether it keeps its
/// shape: then it goes where all the metal it is fixed to goes on average, and turns with it.
fn fixed_to(name: &str) -> (&'static [&'static str], bool) {
    const FLOOR: &[&str] = &["floor", "sill", "tunnel"];
    const REAR: &[&str] = &[
        "rear_floor",
        "heel_kick",
        "parcel_shelf",
        "rear_wheel_house",
    ];
    const DASH: &[&str] = &["cross_car_beam", "cowl", "firewall"];
    let known: [(&str, &[&str], bool); 13] = [
        ("seat_front", FLOOR, true),
        ("seat_rear", REAR, true),
        ("steering_wheel", DASH, true),
        ("instrument_panel", DASH, true),
        ("dashboard", DASH, true),
        ("console", &["tunnel"], false),
        ("rearview_mirror", &["glass_windshield"], true),
        ("mirror", &["door_front_outer"], true),
        ("rim", &["wheel"], true),
        ("hub_caliper", &["knuckle"], true),
        ("hub", &["wheel"], true),
        ("handle", &["door"], true),
        (
            "door_trim",
            &[
                "door_front_inner",
                "door_rear_inner",
                "door_front_beam",
                "door_rear_beam",
            ],
            false,
        ),
    ];
    let own = known.iter().find(|k| name.starts_with(k.0));
    own.map_or((&[], false), |k| (k.1, k.2))
}

/// The nearest place to `p` on a triangle: the weights of its second and third corner.
pub fn nearest([a, b, c]: [DVec3; 3], p: DVec3) -> [f64; 2] {
    let (u, v, w) = (b - a, c - a, p - a);
    let (uu, uv, vv, wu, wv) = (u.dot(u), u.dot(v), v.dot(v), w.dot(u), w.dot(v));
    let det = (uu * vv - uv * uv).max(1e-30);
    let (s, t) = ((vv * wu - uv * wv) / det, (uu * wv - uv * wu) / det);
    if s >= 0.0 && t >= 0.0 && s + t <= 1.0 {
        return [s, t];
    }
    let along = |from: DVec3, way: DVec3| {
        let way2 = way.length_squared().max(1e-30);
        ((p - from).dot(way) / way2).clamp(0.0, 1.0)
    };
    let edge = along(b, c - b);
    let all = [[along(a, u), 0.0], [0.0, along(a, v)], [1.0 - edge, edge]];
    let far = |[s, t]: &[f64; 2]| (a + u * *s + v * *t).distance_squared(p);
    all.into_iter()
        .min_by(|x, y| far(x).total_cmp(&far(y)))
        .unwrap()
}

/// The one that stands for all that `k` is joined to.
fn root(by: &mut [u32], mut k: u32) -> u32 {
    while by[k as usize] != k {
        by[k as usize] = by[by[k as usize] as usize];
        k = by[k as usize];
    }
    k
}

/// Which triangles are of one piece: sheet that hangs together, or all of a member.
fn pieces(m: &Model) -> Vec<u32> {
    let mut by: Vec<u32> = (0..m.tris.len() as u32).collect();
    let (mut points, mut members) = (BTreeMap::new(), BTreeMap::new());
    for (k, t) in m.tris.iter().enumerate() {
        let mut join = |first: u32| {
            let (a, b) = (root(&mut by, first), root(&mut by, k as u32));
            by[a as usize] = b;
        };
        if t.material == SKIN {
            join(*members.entry(t.part).or_insert(k as u32));
        } else {
            t.v.iter()
                .for_each(|&i| join(*points.entry(i).or_insert(k as u32)));
        }
    }
    (0..by.len() as u32).map(|k| root(&mut by, k)).collect()
}

/// The metal of a car.
pub struct Metal {
    tris: Vec<[DVec3; 3]>,
    /// The middle of each triangle, and how far its corners are from there.
    balls: Vec<(DVec3, f64)>,
    /// Each triangle's part and region.
    part: Vec<String>,
    region: Vec<String>,
    /// Which piece of metal it is of: a part may be cut from several sheets, and those come apart.
    piece: Vec<u32>,
    /// The corners (three to a triangle) that each thing which keeps its shape is fixed to. What is
    /// tied to the `k`th has `tri` that many past the last triangle, and `off` from their middle.
    pub whole: Vec<Vec<u32>>,
    /// What hangs from the metal has `tri` past those: `LOOSE` and more, until all are known.
    pub net: Net,
    /// Which of `whole` each door's mirror is.
    mirrors: BTreeMap<String, usize>,
}
/// The first triangle of hangers.
pub const LOOSE: u32 = 1 << 24;

impl Metal {
    pub fn new(m: &Model) -> Self {
        let at = |i: u32| DVec3::from(m.points[i as usize]);
        let part = |t: &engine_crash::model::Tri| m.parts[t.part as usize].clone();
        let part: Vec<String> = m.tris.iter().map(part).collect();
        let tris: Vec<[DVec3; 3]> = m.tris.iter().map(|t| t.v.map(at)).collect();
        let ball = |t: &[DVec3; 3]| {
            let middle = (t[0] + t[1] + t[2]) / 3.0;
            let wide = t.iter().map(|p| p.distance(middle));
            (middle, wide.fold(0.0, f64::max))
        };
        Metal {
            balls: tris.iter().map(ball).collect(),
            tris,
            region: part.iter().map(|p| region(p)).collect(),
            piece: pieces(m),
            part,
            whole: Vec::new(),
            net: Net::default(),
            mirrors: BTreeMap::new(),
        }
    }
    fn find(&self, which: impl Fn(usize) -> bool) -> Vec<u32> {
        let all = 0..self.tris.len() as u32;
        all.filter(|&k| which(k as usize)).collect()
    }
    /// The nearest of these triangles to `p`, and how far that is.
    fn close(&self, of: &[u32], p: DVec3) -> Option<(f64, u32)> {
        let mut best: Option<(f64, u32)> = None;
        for &k in of {
            let (middle, wide) = self.balls[k as usize];
            if best.is_some_and(|b| middle.distance(p) - wide > b.0) {
                continue;
            }
            let t = self.tris[k as usize];
            let far = self.at(t, nearest(t, p)).distance(p);
            if best.is_none_or(|b| far < b.0) {
                best = Some((far, k));
            }
        }
        best
    }
    fn at(&self, [a, b, c]: [DVec3; 3], [s, t]: [f64; 2]) -> DVec3 {
        a + (b - a) * s + (c - a) * t
    }
    fn tie(&self, corner: Corner, tri: u32) -> Tied {
        let (t, p) = (self.tris[tri as usize], corner.at.as_dvec3());
        let on = nearest(t, p);
        let off = p - self.at(t, on);
        Tied {
            corner,
            tri,
            on,
            off,
            skin: None,
        }
    }

    /// Tie a whole mesh: its corners, and its triangles as those number them.
    pub fn carry(&mut self, d: &Drawn) -> (Vec<Tied>, Vec<[u32; 3]>) {
        let (fixed, stiff) = fixed_to(&d.name);
        let starts = |k: usize, by: &[&str]| by.iter().any(|b| self.part[k].starts_with(b));
        let here = region(&d.name);
        // Glass falls to dice: only what is drawn of the pane itself goes with it.
        let pane = |name: &str| name.starts_with("glass");
        let like = |k: usize| pane(&self.part[k]) == pane(&d.name);
        let around = self.find(|k| like(k) && self.region[k] == here);
        let around = if around.is_empty() {
            self.find(|k| like(k) && self.region[k] == "body")
        } else {
            around
        };
        // Its own part has its name, or the most of it: `_s2` is a member's second length.
        let own = |k: usize| {
            let p = &self.part[k];
            let rest = d.name.strip_prefix(p.as_str());
            rest.is_some_and(|r| r.is_empty() || r.starts_with('_'))
        };
        let longest = self.find(own);
        let most = longest.iter().map(|&k| self.part[k as usize].len()).max();
        let mut own: Vec<u32> = longest;
        own.retain(|&k| Some(self.part[k as usize].len()) == most);
        if own.is_empty() && !fixed.is_empty() {
            own = self.find(|k| starts(k, fixed) && (self.region[k] == here || here == "body"));
        }
        if stiff {
            return (self.as_one(d, &own), d.tris.clone());
        }
        let pick = |p: DVec3| {
            let (mine, any) = (self.close(&own, p), self.close(&around, p));
            match (mine, any) {
                (Some(m), Some(a)) if m.0 > a.0 + OWN && fixed.is_empty() => a.1,
                (Some(m), _) => m.1,
                (None, a) => a.expect("a car has a body").1,
            }
        };
        let first: Vec<u32> = d.corners.iter().map(|c| pick(c.at.as_dvec3())).collect();
        let hangs = self.stands_off(d, &first, own.is_empty() || !fixed.is_empty());
        let metal = !own.is_empty() && fixed.is_empty() && !d.name.starts_with("bumper_cover");
        let mut net = std::mem::take(&mut self.net);
        // The tray under a bumper is fixed to the frame behind it.
        let mut any = around.clone();
        if WHOLE.iter().any(|w| *w == here) {
            any = self.find(|k| {
                let r = &self.region[k];
                like(k) && (r == &here || r == "body" || r.starts_with("lump"))
            });
        }
        let near = |p: DVec3| self.around(&own, &any, !fixed.is_empty(), p);
        let some = hangs.contains(&true) && !pane(&d.name);
        let some_of = |t: &&[u32; 3]| t.iter().any(|&c| hangs[c as usize]);
        let those: Vec<_> = d.tris.iter().filter(some_of).copied().collect();
        let hung = some.then(|| net.hang(points(&d.corners), &those, metal, near));
        // A triangle goes with one piece, never two: where those come apart the drawing tears, and is
        // not stretched between them.
        let mut made: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut all = Vec::new();
        let mut pieces = BTreeMap::new();
        let tris = d.tris.iter().map(|t| {
            let on = t.map(|c| self.piece[first[c as usize] as usize]);
            let with = if on[1] == on[2] { on[1] } else { on[0] };
            t.map(|c| {
                let hung = hung.as_ref().filter(|_| hangs[c as usize]);
                let with = if hung.is_some() { u32::MAX } else { with };
                *made.entry((c, with)).or_insert_with(|| {
                    if let Some(hung) = hung {
                        let corner = d.corners[c as usize];
                        let (tri, on, off) = net.tie(hung, c, corner.at.as_dvec3());
                        let tri = LOOSE + tri;
                        let under = self.tie(corner, first[c as usize]);
                        all.push(Tied {
                            corner,
                            tri,
                            on,
                            off,
                            skin: Some((under.tri, under.on, under.off.length())),
                        });
                        return all.len() as u32 - 1;
                    }
                    let (corner, mut tri) = (d.corners[c as usize], first[c as usize]);
                    if self.piece[tri as usize] != with {
                        let there = || self.find(|k| like(k) && self.piece[k] == with);
                        let there = pieces.entry(with).or_insert_with(there);
                        tri = self.close(there, corner.at.as_dvec3()).unwrap().1;
                    }
                    all.push(self.tie(corner, tri));
                    all.len() as u32 - 1
                })
            })
        });
        let tris = tris.collect();
        self.net = net;
        (all, tris)
    }

    /// The metal that something at `p` hangs from: how far each triangle is, which it is and where on
    /// it. What is not its own counts as further away, and not at all if it is told what it is on.
    fn around(&self, own: &[u32], any: &[u32], told: bool, p: DVec3) -> Vec<(f64, u32, [f64; 2])> {
        let far = |k: u32, more: f64| {
            let (t, on) = (self.tris[k as usize], nearest(self.tris[k as usize], p));
            (self.at(t, on).distance(p) + more, k, on)
        };
        let mine = own.iter().map(|&k| far(k, 0.0));
        if told && !own.is_empty() {
            return mine.collect();
        }
        let more = if own.is_empty() { 0.0 } else { OWN };
        let known: BTreeSet<u32> = own.iter().copied().collect();
        let rest = any.iter().filter(|k| !known.contains(k));
        mine.chain(rest.map(|&k| far(k, more))).collect()
    }

    /// Which corners hang from the metal instead of lying on the triangle that is closest: all of
    /// what has none of its own, those far off, and those beside one that lies on metal elsewhere.
    fn stands_off(&self, d: &Drawn, first: &[u32], all: bool) -> Vec<bool> {
        let off = |(c, &t): (&Corner, &u32)| {
            let (t, p) = (self.tris[t as usize], c.at.as_dvec3());
            all || self.at(t, nearest(t, p)).distance(p) > OFF
        };
        let (point, at) = points(&d.corners);
        let mut hangs = vec![false; at.len()];
        for (&i, o) in point.iter().zip(d.corners.iter().zip(first).map(off)) {
            hangs[i as usize] |= o;
        }
        let meet = |a: u32, b: u32| {
            let (a, b) = (self.tris[a as usize], self.tris[b as usize]);
            a.iter().any(|p| b.contains(p))
        };
        let mut joined: Vec<u32> = (0..at.len() as u32).collect();
        for t in &d.tris {
            for (i, j) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let (a, b) = (first[i as usize], first[j as usize]);
                let [i, j] = [i, j].map(|c| point[c as usize]);
                let (x, y) = (root(&mut joined, i), root(&mut joined, j));
                joined[x as usize] = y;
                // Two pieces of metal may come apart, and the drawing with them.
                let one = self.piece[a as usize] == self.piece[b as usize];
                if a != b && one && !meet(a, b) {
                    [i, j].iter().for_each(|&i| hangs[i as usize] = true);
                }
            }
        }
        let mut count: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
        let sheet: Vec<u32> = (0..at.len() as u32).map(|i| root(&mut joined, i)).collect();
        for (s, h) in sheet.iter().zip(&hangs) {
            let c = count.entry(*s).or_default();
            *c = (c.0 + 1.0, c.1 + f64::from(u8::from(*h)));
        }
        let hangs = |i: u32| {
            let (all, those) = count[&sheet[i as usize]];
            those > MUCH * all
        };
        point.iter().map(|&i| hangs(i)).collect()
    }

    /// All of it on the metal of `own` round it, which it follows without bending.
    fn as_one(&mut self, d: &Drawn, own: &[u32]) -> Vec<Tied> {
        // A mirror's housing and its foot are one thing.
        let same = d.name.starts_with("mirror").then(|| region(&d.name));
        if let Some(&k) = same.as_ref().and_then(|s| self.mirrors.get(s)) {
            let on = &self.whole[k];
            let at = |c: &u32| self.tris[*c as usize / 3][*c as usize % 3];
            let middle = on.iter().map(at).sum::<DVec3>() / on.len() as f64;
            return self.on_whole(d, k, middle);
        }
        let at = d.corners.iter().map(|c| c.at.as_dvec3());
        let (lo, hi) = at.fold((DVec3::MAX, DVec3::MIN), |b, p| (b.0.min(p), b.1.max(p)));
        // Each point of the metal once, as a corner of one of its triangles, by how far it is.
        let mut round = BTreeMap::new();
        for c in own.iter().flat_map(|&t| (0..3).map(move |k| 3 * t + k)) {
            let p = self.tris[c as usize / 3][c as usize % 3];
            let off = (p - p.clamp(lo, hi)).length();
            round
                .entry(p.to_array().map(f64::to_bits))
                .or_insert((off, c));
        }
        let mut round: Vec<(f64, u32)> = round.into_values().collect();
        round.sort_by(|a, b| a.0.total_cmp(&b.0));
        // A rim is on the metal inside it, not on the tyre, which squashes.
        let wide = if region(&d.name).starts_with("wheel") {
            RIM
        } else {
            AROUND
        };
        let most = round.partition_point(|r| r.0 < wide).max(8);
        let on: Vec<u32> = round.iter().take(most).map(|r| r.1).collect();
        let at = |c: &u32| self.tris[*c as usize / 3][*c as usize % 3];
        let middle = on.iter().map(at).sum::<DVec3>() / on.len() as f64;
        let k = self.whole.len();
        self.whole.push(on);
        if let Some(s) = same {
            self.mirrors.insert(s, k);
        }
        self.on_whole(d, k, middle)
    }
    /// All of it on the `k`th thing that keeps its shape, whose metal has this middle.
    fn on_whole(&self, d: &Drawn, k: usize, middle: DVec3) -> Vec<Tied> {
        let tri = (self.tris.len() + k) as u32;
        let tie = |&corner: &Corner| Tied {
            corner,
            tri,
            on: [0.0; 2],
            off: corner.at.as_dvec3() - middle,
            skin: None,
        };
        d.corners.iter().map(tie).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_fixed_to_a_thing_goes_with_it() {
        let same = [
            ["door_front_outer_l", "door_trim_FL", "door_fl"],
            ["door_rear_inner_r_5", "handle_RR", "door_rr"],
            ["glass_door_front_r", "mirror_R", "door_fr"],
            ["door_front_beam_l_2", "mirror_base_FL", "door_fl"],
            [
                "bumper_cover_front_c",
                "bumper_cover_front_c_grille_louvres",
                "bumper_cover_front",
            ],
            ["headlamp_l", "headlamp_l_lens", "headlamp_l"],
            ["tail_lamp_r", "tail_lamp_r_lens", "tail_lamp_r"],
            ["hood_inner_c", "hood_outer_l", "hood"],
            ["trunk_inner_c", "trunk_outer_c", "trunk"],
            ["trunk_outer_l_2", "rear_panel_c", "body"],
            ["wheel_fl", "hub_FL", "wheel_fl"],
            ["knuckle_fl", "hub_caliper_FL", "knuckle_fl"],
            ["wheel_rr", "rim_RR", "wheel_rr"],
            ["lump_fuel", "lump_fuel", "lump_fuel"],
            ["roof_panel_c", "wheel_well_l", "body"],
        ];
        for [a, b, of] in same {
            assert_eq!((region(a).as_str(), region(b).as_str()), (of, of));
        }
    }

    #[test]
    fn the_nearest_place_is_on_the_triangle() {
        let t = [DVec3::ZERO, DVec3::X, DVec3::Y];
        let at = |x: f64, y: f64| nearest(t, DVec3::new(x, y, 0.3));
        assert_eq!(at(0.2, 0.3), [0.2, 0.3]);
        assert_eq!(at(-1.0, 0.5), [0.0, 0.5]);
        assert_eq!(at(0.5, -2.0), [0.5, 0.0]);
        assert_eq!(at(1.0, 1.0), [0.5, 0.5]);
        assert_eq!(at(3.0, -1.0), [1.0, 0.0]);
    }

    /// A window's seal lies on the glass and must not fall to dice with it.
    #[test]
    fn a_seal_stays_when_the_window_goes() {
        let mut m = Model::default();
        for (x, name) in [(0.0, "glass_rear_c"), (1.0, "roof_panel_c")] {
            let part = m.part(name);
            m.sheet(
                [x, 0.0, 0.0],
                [0.99, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                2,
                2,
                1e-3,
                0,
                part,
            );
        }
        let at = [[0.4, 0.0, 0.4], [0.5, 0.0, 0.4], [0.4, 0.0, 0.5]];
        let corners = at.map(|at| Corner {
            at: at.into(),
            normal: glam::Vec3::Y,
            tint: [255; 4],
        });
        let mut metal = Metal::new(&m);
        for (name, on) in [("window_seal_c", 1), ("glass_rear_c", 0)] {
            let d = Drawn {
                name: name.into(),
                corners: corners.into(),
                tris: vec![[0, 1, 2]],
                look: Vec::new(),
            };
            let (all, _) = metal.carry(&d);
            let net = &metal.net;
            let on_part = |t: u32| match t.checked_sub(LOOSE) {
                None => m.tris[t as usize].part == on,
                Some(t) => net.tris[t as usize].iter().all(|&h| {
                    let mut own = net.hangers[h as usize].on.iter();
                    own.all(|o| m.tris[o.0 as usize].part == on)
                }),
            };
            assert!(all.iter().all(|t| on_part(t.tri)), "{name}");
        }
    }
    /// Three sheets side by side, of which two are one part, a mat over all, and a seat.
    #[test]
    fn a_drawing_lies_where_it_was_and_tears_with_the_metal() {
        use engine_crash::model::Tri;
        let mut m = Model {
            parts: vec!["floor_pan_c".into(), "rear_floor_c".into()],
            ..Default::default()
        };
        for sheet in 0..3u16 {
            let (x, first) = (sheet as f64, m.points.len() as u32);
            let all = [
                [x, 0.0, 0.0],
                [x + 0.9, 0.0, 0.0],
                [x, 0.0, 1.0],
                [x + 0.9, 0.0, 1.0],
            ];
            m.points.extend(all);
            let tri = |v: [u32; 3]| Tri {
                v: v.map(|i| first + i),
                thick: 1e-3,
                material: 0,
                part: sheet.min(1),
            };
            m.tris.extend([tri([0, 2, 1]), tri([1, 2, 3])]);
        }
        let corner = |x: f32, y: f32, z: f32| Corner {
            at: glam::Vec3::new(x, y, z),
            normal: glam::Vec3::Y,
            tint: [255; 4],
        };
        let mut d = Drawn {
            name: String::new(),
            corners: Vec::new(),
            tris: Vec::new(),
            look: Vec::new(),
        };
        for i in 0..15 {
            let (x, k) = (0.2 * i as f32, d.corners.len() as u32);
            d.corners
                .extend([corner(x, 0.01, 0.1), corner(x, 0.02, 0.8)]);
            if i > 0 {
                d.tris.extend([[k - 2, k - 1, k], [k, k - 1, k + 1]]);
            }
        }
        let mut metal = Metal::new(&m);
        for name in ["floor_pan_c_mat", "seat_front_L"] {
            d.name = name.into();
            let (all, tris) = metal.carry(&d);
            for t in &all {
                // As the page does it, before anything has moved.
                let k = t.tri as usize;
                let on = match metal.tris.get(k) {
                    Some(&tri) => metal.at(tri, t.on),
                    None => {
                        let own = &metal.whole[k - metal.tris.len()];
                        let at = |c: &u32| metal.tris[*c as usize / 3][*c as usize % 3];
                        own.iter().map(at).sum::<DVec3>() / own.len() as f64
                    }
                };
                assert!((on + t.off - t.corner.at.as_dvec3()).length() < 1e-12);
            }
            assert_eq!(tris.len(), d.tris.len());
            let sheet = |c: u32| all[c as usize].tri / 2;
            for (t, was) in tris.iter().zip(&d.tris) {
                assert!(sheet(t[0]) == sheet(t[1]) && sheet(t[1]) == sheet(t[2]));
                for (c, w) in t.iter().zip(was) {
                    assert_eq!(all[*c as usize].corner, d.corners[*w as usize]);
                }
            }
        }
        assert_eq!(metal.whole.len(), 1);
    }
}
