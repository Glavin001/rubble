//! The collision skin: one patch per physics part (body, frame, each closure, each bumper)
//! on the car's real outer surface.
//!
//! 1. The outer surface from the FE triangles ([`super::skin_surface`]): what is seen from
//!    outside the whole car from the side or above, per part, glass with the part that
//!    carries it (glass stands in as skin, as on the generated cars).
//! 2. A part's skin nodes: its colliding nodes (not rigidifiers) within [`ON_SURFACE`] of
//!    its own outer surface and no farther from it than from another part's (a body node
//!    under a door's edge is the door's place). Lumps, hubs and wheels get no skin.
//! 3. Each part's patch ([`super::skin_mesh`]): the restricted Delaunay triangulation of its
//!    skin nodes on its own outer surface, wound outward, small holes filled. The parts'
//!    patches share no node: a door's outline is an opening of the body's patch and the door
//!    has its own, the shut gap between them as the nodes stand.
//! 4. The lint's own skin rules run on the draft ([`super::skin_checks`]); while a hard one
//!    fails, the skin node it names that is the worst placed (a body or frame node before a
//!    closure's, then the farthest from its surface) is left out and the patches made
//!    again, at most [`REPAIRS`] times. If the rules still fail, the whole skin falls back to
//!    the convex hull ([`super::skin_hull`], v1), reported.
//!
//! The v1 hull is built first and measured the same way, so the report says what the
//! surface skin changed (`hull_*`). `FE_SKIN=hull` keeps the hull.

mod housing;

use super::draft::{DTri, Draft};
use super::hardware::Site;
use super::skin_checks::{self, PartSkin};
use super::skin_mesh;
use super::skin_surface::{self, Sample};
use super::summary::{Grid, Summary};
use glam::DVec3;
use serde::Serialize;
use std::collections::BTreeSet;

/// A skin node lies within this of its part's outer surface (m; rulebook C10, 3 cm).
pub const ON_SURFACE: f64 = 0.03;
/// Nodes left out to satisfy the rules, at most.
pub const REPAIRS: usize = 80;
/// A skin node this near another part's patch is on that part's skin (m).
pub const SEAM: f64 = 0.01;

#[derive(Clone, Debug, Default, Serialize)]
pub struct SkinReport {
    /// "surface", or "hull" with the reason.
    pub method: String,
    pub parts: Vec<PartSkin>,
    /// Skin nodes left out by the repairs, with the rule that named them.
    pub left_out: Vec<(String, String)>,
    /// The hull's nodes left out for clearance (v1).
    pub hull_dropped: usize,
    /// Whole car: FE outer surface to any skin triangle (m), mean, p99, max; the same for
    /// the v1 hull; collision triangles of each.
    pub fe_to_skin: [f64; 3],
    pub hull_fe_to_skin: [f64; 3],
    /// The underside (`skin_surface::Outer`'s `.2`): its area (m²) and its distance to the
    /// skin (m; mean, p99, max), not part of C1.
    pub under_m2: f64,
    pub under_to_skin: [f64; 3],
    /// Pits' floors (`skin_surface::pits`): outer surface C1 does not judge (m²).
    pub pit_m2: f64,
    /// The area the skin covers (m²): every skinned part's outer surface seen from the side or
    /// above (glass and trim standing in included) and the body's bottom (C9's count, §12).
    pub skinned_m2: f64,
    pub triangles: usize,
    pub hull_triangles: usize,
    /// The body's skin edge length p50 (m), as the census measures C9's band.
    pub edge_p50_m: f64,
    /// The hard skin rules still failing (empty: all pass).
    pub failing: Vec<String>,
    /// Glass and trim parts and the part whose skin they stand in for.
    pub glass: Vec<(String, String)>,
    /// Per symmetric part, its triangles off the centre plane whose mirror image (on the
    /// nodes' images) is not in the skin (N13; 0 by construction where every node has its image).
    pub unmirrored: Vec<(String, usize)>,
    /// How each body's and frame's nodes serve its skin ([`ShellSkin`]).
    pub shell: Vec<ShellSkin>,
}

/// Triangles of group `g` (not spanning the centre plane, every node with an image) whose
/// mirror image is not among the skin's triangles.
pub fn unmirrored(d: &Draft, g: usize) -> usize {
    let key = |t: [usize; 3]| {
        let mut k = t;
        k.sort_unstable();
        k
    };
    let all: BTreeSet<[usize; 3]> = d.tris.iter().filter(|t| t.group == g).map(|t| key(t.n)).collect();
    d.tris
        .iter()
        .filter(|t| t.group == g)
        .filter(|t| !(t.n.iter().any(|&i| d.p(i).x > 0.0) && t.n.iter().any(|&i| d.p(i).x < 0.0)))
        .filter_map(|t| t.n.iter().map(|&i| d.mirror(i)).collect::<Option<Vec<usize>>>())
        .filter(|m| !all.contains(&key([m[0], m[1], m[2]])))
        .count()
}

/// Each skinned group's candidate skin nodes (see the module docs), by group.
fn skin_nodes(d: &Draft, samples: &[Vec<Sample>]) -> (Vec<Vec<usize>>, Vec<f64>) {
    let grids: Vec<Option<Grid>> = samples.iter().map(|s| (!s.is_empty()).then(|| Grid::new(s.iter().map(|x| x.p).collect(), 0.05))).collect();
    let mut own = vec![f64::MAX; d.nodes.len()];
    let mut by = vec![Vec::new(); d.groups.len()];
    for (i, n) in d.nodes.iter().enumerate() {
        let g = n.group;
        if !n.contact || d.rigid.contains(&i) || !skin_surface::skinned(d.groups[g].kind) {
            continue;
        }
        let Some(gg) = &grids[g] else { continue };
        let mine = gg.dist(n.pos, 0.2);
        let other = grids.iter().enumerate().filter(|(h, _)| *h != g).filter_map(|(_, x)| x.as_ref()).map(|x| x.dist(n.pos, 0.2)).fold(f64::MAX, f64::min);
        own[i] = mine;
        if mine < ON_SURFACE && mine <= other + 0.005 {
            by[g].push(i);
        } else if std::env::var("FE_SKIN_DEBUG").is_ok() {
            eprintln!("not skin {} {}: own {:.3} other {:.3} at {:.2}", d.groups[g].name, n.name, mine, other, n.pos);
        }
    }
    // the right half is the left's mirror image, as the nodes are (placed on the left and
    // mirrored; a right door its left twin's mirror): a right node is a skin node when its
    // left mirror is, so the skin is as symmetric as the nodes. Judged on the right's own FE
    // panels, which lie 1-2 cm off the left's mirror, the 3 cm rule kept 7 of the Taurus's
    // left rear door's 9 skin nodes on the right door: too few for a patch.
    let left: BTreeSet<usize> = by.iter().flatten().copied().collect();
    for (g, v) in by.iter_mut().enumerate() {
        v.retain(|&i| d.nodes[i].pos.x >= 0.0 || d.mirror(i).is_none());
        for i in d.of(g) {
            let m = d.mirror(i).filter(|_| d.nodes[i].pos.x < 0.0);
            if m.is_some_and(|m| left.contains(&m) && d.nodes[m].pos.x > 0.0) && !d.rigid.contains(&i) {
                v.push(i);
            }
        }
        v.sort_unstable();
    }
    (by, own)
}

/// Every part's patch into `d.tris` (the skin replaced).
fn patches(d: &mut Draft, samples: &[Vec<Sample>], nodes: &[Vec<usize>], out: &BTreeSet<usize>, fitted: bool) {
    d.tris.clear();
    for (g, ns) in nodes.iter().enumerate() {
        if housing::housing(d, g) {
            housing::patch(d, g, out, fitted);
            continue;
        }
        let ids: Vec<usize> = ns.iter().copied().filter(|i| !out.contains(i)).collect();
        if ids.len() < 3 {
            continue;
        }
        let mut pos: Vec<DVec3> = ids.iter().map(|&i| d.p(i)).collect();
        if std::env::var("FE_SKIN_DEBUG").is_ok() {
            eprintln!(" {}:", d.groups[g].name);
        }
        // a symmetric part's patch is built mirror-symmetric (`skin_mesh::patch_mirrored`): each
        // side on its own FE surface (a mirrored left surface put the Silverado's body over its
        // right rear door, whose twin on the left is welded into the deck), the triangles taken
        // in mirror pairs where both sides have them. A right node that is its left's image
        // stands at it exactly; one moved to its own side's steel has no image
        let sym = !matches!(d.groups[g].kind, super::classify::Kind::Door | super::classify::Kind::Panel) && !std::env::var("FE_SKIN_SYM").is_ok_and(|v| v == "0");
        let p = if sym {
            let at: std::collections::HashMap<usize, usize> = ids.iter().enumerate().map(|(k, &i)| (i, k)).collect();
            let mirror: Vec<Option<usize>> = ids.iter().map(|&i| d.mirror(i).and_then(|m| at.get(&m).copied())).collect();
            for k in 0..pos.len() {
                if let Some(m) = mirror[k].filter(|_| pos[k].x < 0.0) {
                    pos[k] = DVec3::new(-pos[m].x, pos[m].y, pos[m].z);
                }
            }
            skin_mesh::patch_mirrored(&pos, &samples[g], Some(&mirror))
        } else if d.groups[g].kind == super::classify::Kind::Panel && d.groups[g].name.starts_with("fender_")
            && ids.len() == d.of(g).iter().filter(|&&i| d.nodes[i].contact).count() {
            skin_mesh::fender_patch(&pos, &samples[g])
        } else {
            skin_mesh::patch(&pos, &samples[g])
        };
        if let Ok(dir) = std::env::var("FE_SKIN_DUMP") {
            let sm: Vec<[f64; 6]> = samples[g].iter().step_by(4).map(|s| [s.p.x, s.p.y, s.p.z, s.n.x, s.n.y, s.n.z]).collect();
            let v = serde_json::json!({"pos": pos.iter().map(|p| p.to_array()).collect::<Vec<_>>(), "names": ids.iter().map(|&i| d.nodes[i].name.clone()).collect::<Vec<_>>(), "samples": sm, "cands": p.cands, "tris": p.tris, "rejected": p.rejected, "adj": p.adj});
            let _ = std::fs::write(format!("{dir}/{}.json", d.groups[g].name), v.to_string());
        }
        for t in p.tris {
            d.tris.push(DTri { inner: false, n: t.map(|k| ids[k]), group: g, break_group: None });
        }
    }
}

/// The node to leave out of those a failing rule names.
fn worst(d: &Draft, named: &[usize], own: &[f64], out: &BTreeSet<usize>) -> Option<usize> {
    let body = |i: usize| matches!(d.groups[d.nodes[i].group].kind, super::classify::Kind::Body | super::classify::Kind::Frame);
    named
        .iter()
        .copied()
        .filter(|i| !out.contains(i) && own[*i] < f64::MAX)
        .max_by(|&a, &b| (body(a), own[a]).partial_cmp(&(body(b), own[b])).unwrap().then(a.cmp(&b)))
}

/// Skin nodes lying on another part's patch (within [`SEAM`] of one of its triangles): a
/// body node under a bumper's edge, at a seam. The other part's skin is there; this node
/// leaves its own.
fn seam_nodes(d: &Draft, nodes: &[Vec<usize>], out: &BTreeSet<usize>) -> Vec<usize> {
    let world: Vec<([DVec3; 3], usize)> = d.tris.iter().map(|t| (t.n.map(|i| d.p(i)), t.group)).collect();
    let mut found = Vec::new();
    for ns in nodes {
        for &i in ns.iter().filter(|i| !out.contains(i)) {
            let (p, g) = (d.p(i), d.nodes[i].group);
            let on = world.iter().any(|(w, h)| {
                *h != g && {
                    let (lo, hi) = (w[0].min(w[1]).min(w[2]), w[0].max(w[1]).max(w[2]));
                    !(p.cmplt(lo - SEAM).any() || p.cmpgt(hi + SEAM).any())
                        && skin_checks::tri_dist(p, w[0], w[1], w[2]) < SEAM
                        && !(housing::housing(d, *h) && housing::in_front(p, *w))
                }
            });
            if on {
                found.push(i);
            }
        }
    }
    found
}

/// The apex of the first sliver triangle of the skin (the corner opposite its longest edge).
fn sliver_apex(d: &Draft, out: &BTreeSet<usize>) -> Option<usize> {
    d.tris.iter().find_map(|t| {
        let p = t.n.map(|i| d.p(i));
        if !skin_mesh::sliver(p[0], p[1], p[2]) {
            return None;
        }
        let e = (0..3).max_by(|&i, &j| p[i].distance(p[(i + 1) % 3]).total_cmp(&p[j].distance(p[(j + 1) % 3]))).unwrap();
        Some(t.n[(e + 2) % 3]).filter(|i| !out.contains(i))
    })
}

/// Leave out node `i` and its mirror image (when that is a skin node too): the skins stay
/// as symmetric as the nodes.
fn leave_out(d: &Draft, i: usize, nodes: &[Vec<usize>], out: &mut BTreeSet<usize>) -> Vec<usize> {
    let mut v = vec![i];
    if let Some(m) = d.mirror(i) {
        if m != i && nodes[d.nodes[m].group].contains(&m) {
            v.push(m);
        }
    }
    v.retain(|j| out.insert(*j));
    v
}

fn whole(samples: &[Vec<Sample>], d: &Draft) -> [f64; 3] {
    let all: Vec<Sample> = samples.iter().flatten().copied().collect();
    let world: Vec<[DVec3; 3]> = d.tris.iter().map(|t| t.n.map(|i| d.p(i))).collect();
    let dist = skin_checks::distances(&all, &world);
    if std::env::var("FE_C1_DEBUG").is_ok() {
        let mut by: std::collections::BTreeMap<(i64, i64, i64), (f64, f64)> = Default::default();
        for (x, &dd) in all.iter().zip(&dist) {
            if dd > 0.15 {
                let e = by.entry(((x.p.x * 2.0).round() as i64, (x.p.y * 2.0).round() as i64, (x.p.z * 2.0).round() as i64)).or_insert((0.0, 0.0));
                e.0 += x.area;
                e.1 = e.1.max(dd);
            }
        }
        eprintln!("C1 far (>0.15 m) by 0.5 m cell (x, y, z): {:?}", by.iter().filter(|x| x.1 .0 > 0.01).map(|(k, v)| (k.0 as f64 / 2.0, k.1 as f64 / 2.0, k.2 as f64 / 2.0, (v.0 * 100.0).round() / 100.0, (v.1 * 100.0).round() / 100.0)).collect::<Vec<_>>());
    }
    let (a, b, c) = skin_checks::weighted(&all, &dist);
    [a, b, c]
}

/// Whether node `i` is one of the skin's separately added surface nodes (`skin_nodes::add`
/// names them `<prefix>s<k>`), not a structure node.
pub fn is_added(d: &Draft, i: usize) -> bool {
    let pre = &d.groups[d.nodes[i].group].prefix;
    d.nodes[i].name.strip_prefix(pre.as_str()).and_then(|r| r.strip_prefix('s')).is_some_and(|r| r.starts_with(|c: char| c.is_ascii_digit()))
}

/// How a body's or frame's nodes serve its skin (the shell-skin rows, rulebook §12.af): its
/// structure nodes (colliding, no rigidifiers, not the skin's added ones) within 2 cm of its
/// outer surface (side, top, underside or bottom), of those in the patch's node set, of those on
/// a triangle; the same for the added surface nodes; all colliding nodes on a triangle.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ShellSkin {
    pub group: String,
    pub structure: usize,
    pub structure_on: usize,
    pub structure_in_set: usize,
    pub structure_on_tri: usize,
    pub added: usize,
    pub added_on_tri: usize,
    pub colliding: usize,
    pub colliding_on_tri: usize,
}

fn shell_skin(d: &Draft, samples: &[Vec<Sample>], nodes: &[Vec<usize>]) -> Vec<ShellSkin> {
    let on_tri: BTreeSet<usize> = d.tris.iter().flat_map(|t| t.n).collect();
    let mut out = Vec::new();
    for (g, gr) in d.groups.iter().enumerate() {
        if !matches!(gr.kind, super::classify::Kind::Body | super::classify::Kind::Frame) || samples[g].is_empty() {
            continue;
        }
        let grid = Grid::new(samples[g].iter().map(|x| x.p).collect(), 0.05);
        let mut r = ShellSkin { group: gr.name.clone(), ..Default::default() };
        for i in d.of(g) {
            if !d.nodes[i].contact || d.rigid.contains(&i) {
                continue;
            }
            r.colliding += 1;
            r.colliding_on_tri += on_tri.contains(&i) as usize;
            if is_added(d, i) {
                r.added += 1;
                r.added_on_tri += on_tri.contains(&i) as usize;
                continue;
            }
            r.structure += 1;
            if grid.dist(d.p(i), 0.05) <= 0.02 {
                r.structure_on += 1;
                r.structure_in_set += nodes[g].contains(&i) as usize;
                r.structure_on_tri += on_tri.contains(&i) as usize;
            }
        }
        if std::env::var("FE_NODE_USE").is_ok() {
            eprintln!("shell skin {}: structure {} (on the surface within 2 cm {}, in the patch's set {}, on a triangle {}); added {} (on a triangle {}); colliding on a triangle {} of {}", r.group, r.structure, r.structure_on, r.structure_in_set, r.structure_on_tri, r.added, r.added_on_tri, r.colliding_on_tri, r.colliding);
        }
        out.push(r);
    }
    out
}

/// The skin into `d.tris` (see the module docs).
/// `surface`: the outer surface per group and the stand-in parts (`skin_surface::outer_samples`).
pub fn build(d: &mut Draft, sites: &[Site], s: &Summary, surface: skin_surface::Outer) -> SkinReport {
    let skin_surface::Outer(all_samples, glass, under, bottom) = surface;
    // (a pit's floor is a place for nodes and patches, not judged by coverage: `skin_surface::pits`)
    let samples: Vec<Vec<Sample>> = all_samples.iter().map(|v| v.iter().filter(|s| s.kind != skin_surface::PIT).copied().collect()).collect();
    // the patches lie on the whole surface, the underside and the body's bottom included
    // (rulebook C11: the shell closed underneath on the nodes it has); coverage (C1) is judged
    // on what is seen from outside, as before, and the underside's reported apart
    let whole_surface: Vec<Vec<Sample>> = all_samples.iter().zip(&under).zip(&bottom).map(|((a, b), c)| a.iter().chain(b).chain(c).copied().collect()).collect();
    if std::env::var("FE_SKIN_DEBUG").is_ok() {
        eprintln!("flat sheet nodes (B3): {:?}", super::report::flat_nodes(d));
    }
    let mut rep = SkinReport::default();
    rep.glass = glass.iter().map(|(&p, &g)| (format!("{} {}", s.model.parts[p].id, s.model.parts[p].name), d.groups[g].name.clone())).collect();
    // the v1 hull, measured
    rep.hull_dropped = super::skin_hull::build(d, sites);
    rep.hull_fe_to_skin = whole(&samples, d);
    rep.hull_triangles = d.tris.len();
    let hull_tris = std::mem::take(&mut d.tris);
    let (nodes, own) = skin_nodes(d, &whole_surface);
    let mut out: BTreeSet<usize> = BTreeSet::new();
    let keep_hull = std::env::var("FE_SKIN").is_ok_and(|v| v == "hull");
    let mut fails = Vec::new();
    if !keep_hull {
        let fitted = super::kit_car::contact_skin::fit::enabled(s);
        for _ in 0..=REPAIRS {
            patches(d, &whole_surface, &nodes, &out, fitted);
            let seam = seam_nodes(d, &nodes, &out);
            if !seam.is_empty() {
                for i in seam {
                    for j in leave_out(d, i, &nodes, &mut out) {
                        rep.left_out.push((d.nodes[j].name.clone(), "on another part's skin".into()));
                    }
                }
                continue;
            }
            fails = skin_checks::failures(d);
            if fails.is_empty() {
                // a sliver left (C8): its apex lies on its longest edge, a node of a row that
                // nearly lines up (a roof rail's); the skin is the same without it
                if let Some(i) = sliver_apex(d, &out) {
                    for j in leave_out(d, i, &nodes, &mut out) {
                        rep.left_out.push((d.nodes[j].name.clone(), "sliver (C8)".into()));
                    }
                    continue;
                }
            }
            let Some((f, who)) = fails.first() else { break };
            let Some(i) = housing::seam(d, who, &out, fitted).or_else(|| worst(d, who, &own, &out)) else { break };
            if std::env::var("FE_SKIN_DEBUG").is_ok() {
                eprintln!("skin repair: {} {} {:?} -> leave out {}", f.rule, f.value, f.offenders, d.nodes[i].name);
            }
            for j in leave_out(d, i, &nodes, &mut out) {
                rep.left_out.push((d.nodes[j].name.clone(), f.rule.to_string()));
            }
        }
    }
    rep.failing = fails.iter().map(|(f, _)| format!("{}: {}", f.rule, f.value)).collect();
    if keep_hull || !fails.is_empty() {
        rep.method = if keep_hull { "hull (FE_SKIN=hull)".into() } else { format!("hull: the surface skin still fails {:?}", rep.failing) };
        d.tris = hull_tris;
        rep.failing = skin_checks::failures(d).iter().map(|(f, _)| format!("{}: {}", f.rule, f.value)).collect();
    } else {
        rep.method = "surface".into();
    }
    for (g, ns) in nodes.iter().enumerate() {
        if skin_surface::skinned(d.groups[g].kind) {
            // The housing patch also uses the unexposed rear face. Count the
            // same candidates as patch() when reporting its contact skin.
            let rear;
            let ns = if housing::housing(d, g) {
                rear = d.of(g).into_iter().filter(|&i| d.nodes[i].contact).collect::<Vec<_>>();
                &rear
            } else { ns };
            let left = ns.iter().filter(|i| out.contains(i)).count();
            let m = if rep.method == "surface" { "surface" } else { "hull" };
            let mut p = skin_checks::measure(d, g, &samples[g], m, ns.len() - left, left);
            skin_checks::measure_under(d, g, &under[g], &mut p);
            let world: Vec<[DVec3; 3]> = d.tris.iter().map(|t| t.n.map(|i| d.p(i))).collect();
            p.far_m2 = samples[g].iter().zip(skin_checks::distances(&samples[g], &world)).filter(|x| x.1 > super::report::C1_BAND).map(|x| x.0.area).sum();
            rep.parts.push(p);
        }
    }
    rep.unmirrored = (0..d.groups.len()).filter(|&g| skin_surface::skinned(d.groups[g].kind) && !matches!(d.groups[g].kind, super::classify::Kind::Door | super::classify::Kind::Panel)).map(|g| (d.groups[g].name.clone(), unmirrored(d, g))).filter(|x| x.1 > 0).collect();
    rep.fe_to_skin = whole(&samples, d);
    rep.under_to_skin = whole(&under, d);
    rep.under_m2 = under.iter().flatten().map(|s| s.area).sum();
    rep.pit_m2 = all_samples.iter().flatten().filter(|s| s.kind == skin_surface::PIT).map(|s| s.area).sum();
    rep.skinned_m2 = samples.iter().chain(&bottom).flatten().map(|s| s.area).sum();
    rep.triangles = d.tris.len();
    rep.shell = shell_skin(d, &whole_surface, &nodes);
    // C9's edge band is the census's body triangles' edge p50 (`beamng-authoring-census.md`
    // §4, "body: triangle edge p50"): measured on the body's skin, as there
    let shell = |t: &&DTri| d.groups[t.group].kind == super::classify::Kind::Body;
    let mut e: Vec<(usize, usize)> = d.tris.iter().filter(shell).flat_map(|t| [(t.n[0], t.n[1]), (t.n[1], t.n[2]), (t.n[2], t.n[0])]).map(|(a, b)| (a.min(b), a.max(b))).collect();
    e.sort_unstable();
    e.dedup();
    let mut el: Vec<f64> = e.iter().map(|&(a, b)| d.len(a, b)).collect();
    el.sort_by(|a, b| a.total_cmp(b));
    rep.edge_p50_m = el.get(el.len() / 2).copied().unwrap_or(0.0);
    rep
}
