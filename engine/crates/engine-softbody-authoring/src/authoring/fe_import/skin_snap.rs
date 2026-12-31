//! Existing nodes onto the paint: a part's colliding node that lies within [`SNAP_REACH`] of
//! its own outer surface but farther than the skin's [`super::skin::ON_SURFACE`] moves onto
//! it (the nearest outer sample), so the skin lies on the paint there with the nodes the part
//! already has (rulebook C1, C10; `deciding-tradeoffs` rule 7: placement and skin fit are free,
//! node count and mass are not the knob). A front bumper's nodes stood 5-9 cm behind its cover
//! (on the beam behind it): the cover's paint led them into the wall in S11.
//!
//! A node that mounts a lump, a hub or a subframe (their mounts, the suspension's links) stays
//! where the joint is; a closure's hinge and latch nodes, a bumper's bolted nodes and nodes
//! with seals or stops move with their beams, which keep the hardware's least length (a door's
//! hinge nodes stood 4-6 cm inside its skin and left its front 30 cm bare on the Rogue), only where the node is no
//! nearer another part's outer surface (a seam is the other part's skin), and only when every
//! beam at it keeps the solver's least length and it stays [`MIN_BEAM`] from every node. A
//! symmetric part is decided on its left half and mirrored exactly (centre-plane nodes stay on
//! it); a right door moves as its left twin's mirror. Run before the surface nodes are added,
//! after the beams are made; the reduction gives every node its FE mass again afterwards.

use super::classify::{Classification, Kind};
use super::coarse::{BeamKind, BeamRole};
use super::draft::{Draft, MIN_BEAM};
use super::nodes::{GROUND_CLEAR, SNAP};
use super::skin::ON_SURFACE;
use super::skin_surface::{self, Sample, GLASS};
use super::summary::Grid;
use glam::DVec3;

/// The farthest an existing node moves onto its part's outer surface (m): a bumper beam's
/// 5-9 cm behind its cover, a door's hem 3-10 cm under its skin.
pub const SNAP_REACH: f64 = 0.10;

/// How near a declared reference node's place a node is held (m): placement takes the
/// candidate nearest a seed, 3 cm voxels' centroids, within about this of it.
pub const HELD_NEAR: f64 = 0.03;

static HELD: std::sync::Mutex<Vec<DVec3>> = std::sync::Mutex::new(Vec::new());

/// With `FE_DECLARED_STAY=1` (off by default): a twin's declared reference nodes
/// (`declared_*` hard points) are held where placement put them, as a mount's node is. The
/// snap onto the twin's own paint moved the subcompact twin's three sill-top nodes 9 cm down
/// onto its rocker (the reference's paint runs elsewhere there), and its cabin carried about
/// half the reference's strength at the sill's mid height. Set by the reduction before placing.
pub fn set_held(s: &super::summary::Summary) {
    let on = std::env::var("FE_DECLARED_STAY").is_ok_and(|v| v == "1");
    *HELD.lock().unwrap() = if on { s.model.hard_points.iter().filter(|h| h.name.starts_with("declared_")).map(|h| DVec3::from_array(h.pos_m)).collect() } else { Vec::new() };
}

fn held(p: DVec3) -> bool {
    HELD.lock().unwrap().iter().any(|h| h.distance(p) < HELD_NEAR || h.distance(flip(p)) < HELD_NEAR)
}

fn flip(p: DVec3) -> DVec3 {
    DVec3::new(-p.x, p.y, p.z)
}

/// Move the nodes (see the module docs); returns the names of the nodes moved.
/// `under`: the underside (`skin_surface::Outer`'s `.2`), whose own nodes (the floor's, a
/// sill's, a rail's: a rocker's line stood 10 cm inside its box on the Camry) move onto it
/// the same way, so the closed underside lies on the floor with the nodes the body has.
pub fn snap(d: &mut Draft, cls: &Classification, surface: &[Vec<Sample>], under: Option<&[Vec<Sample>]>) -> Vec<String> {
    let pts = |g: usize| -> Vec<DVec3> { surface[g].iter().chain(under.map_or(&[][..], |u| &u[g][..])).filter(|s| s.kind != GLASS).map(|s| s.p).collect() };
    let n = d.nodes.len();
    let mut nb: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut foreign = vec![false; n];
    for b in &d.beams {
        nb[b.a].push(b.b);
        nb[b.b].push(b.a);
        if d.nodes[b.a].group != d.nodes[b.b].group && b.kind != BeamKind::Support {
            // what holds a lump, a hub or a subframe (their mounts, the suspension's links)
            // stays; a closure's hinges and latch and a bumper's bolts move with their node
            let bumper = |i: usize| d.groups[d.nodes[i].group].kind == Kind::Bumper;
            let holds = b.role == BeamRole::Mount && !bumper(b.a) && !bumper(b.b);
            foreign[b.a] |= holds;
            foreign[b.b] |= holds;
        }
    }
    let mut moved = Vec::new();
    // why a body's node within the reach stayed (the shell-skin measurement, `FE_NODE_USE`):
    // held by another part's mount, nearer another part's surface, a beam or node too near
    let mut why = [0usize; 3];
    for (g, gr) in cls.groups.iter().enumerate() {
        if !skin_surface::skinned(gr.kind) || gr.mirror.is_some() {
            continue;
        }
        let own_pts = pts(g);
        if own_pts.is_empty() {
            continue;
        }
        let own = Grid::new(own_pts.clone(), 0.05);
        let other_pts: Vec<DVec3> = (0..cls.groups.len()).filter(|&h| h != g && skin_surface::skinned(cls.groups[h].kind)).flat_map(pts).collect();
        let other = (!other_pts.is_empty()).then(|| Grid::new(other_pts, 0.05));
        let sym = gr.kind != Kind::Door;
        for i in d.of(g) {
            let p = d.p(i);
            if !d.nodes[i].contact || d.rigid.contains(&i) || (sym && p.x < 0.0) {
                continue;
            }
            let dbg = std::env::var("FE_SKIN_DEBUG").is_ok();
            if foreign[i] || held(p) {
                why[0] += (gr.kind == Kind::Body && own.dist(p, SNAP_REACH) < SNAP_REACH) as usize;
                if dbg {
                    let why: Vec<String> = d.beams.iter().filter(|b| (b.a == i || b.b == i) && d.nodes[b.a].group != d.nodes[b.b].group && b.kind != BeamKind::Support).map(|b| format!("{}-{} {:?} {:?} {:?}", d.nodes[b.a].name, d.nodes[b.b].name, b.kind, b.role, b.break_group)).collect();
                    eprintln!("snap {}: held by another part {why:?}", d.nodes[i].name);
                }
                continue;
            }
            let Some((k, dist)) = own.nearest(p, SNAP_REACH) else { continue };
            let o = other.as_ref().map_or(f64::MAX, |x| x.dist(p, 0.2));
            if dist < ON_SURFACE || o <= dist + 0.005 {
                why[1] += (gr.kind == Kind::Body && dist >= ON_SURFACE) as usize;
                continue;
            }
            let mut q = own_pts[k as usize];
            let centre = p.x == 0.0;
            if centre {
                if q.x.abs() > SNAP {
                    continue;
                }
                q.x = 0.0;
            }
            if q.y < GROUND_CLEAR {
                continue;
            }
            let m = d.mirror(i).filter(|&m| m != i);
            if m.is_some_and(|m| foreign[m] || d.rigid.contains(&m)) {
                continue;
            }
            // the new places: this node's and its mirror's
            let mut to: Vec<(usize, DVec3)> = vec![(i, q)];
            if let Some(m) = m {
                to.push((m, flip(q)));
            }
            let at = |j: usize| to.iter().find(|x| x.0 == j).map_or(d.p(j), |x| x.1);
            // every beam keeps the least length; the part's nodes stay MIN_BEAM apart; another
            // part's node comes no nearer than it was (or than MIN_BEAM)
            let ok = to.iter().all(|&(j, pj)| {
                nb[j].iter().all(|&b| at(b).distance(pj) >= MIN_BEAM)
                    && (0..n).filter(|&o| o != j && !to.iter().any(|x| x.0 == o)).all(|o| {
                        let e = d.p(o).distance(pj);
                        if d.nodes[o].group == d.nodes[j].group { e >= MIN_BEAM } else { e >= MIN_BEAM.min(d.p(o).distance(d.p(j))) }
                    })
            }) && (to.len() < 2 || to[0].1.distance(to[1].1) >= MIN_BEAM);
            // rulebook B3 by construction: the move leaves no node (the moved ones, their own
            // part's neighbours) with its part's beams flatter than the band (0.02), unless
            // it was flatter before (the Taurus's `b7c`, moved 0.03 m onto its paint after its
            // braces were chosen, went to 0.0195 against the band's 0.02 with nothing left to
            // brace to)
            let flat = |j: usize, now: bool| {
                let pj = if now { at(j) } else { d.p(j) };
                let own = nb[j].iter().filter(|&&b| d.nodes[b].group == d.nodes[j].group);
                super::draft::spread(super::draft::dir_tensor(own.map(|&b| (if now { at(b) } else { d.p(b) }) - pj))).0
            };
            // OFF by default (`FE_SNAP_B3=1`, rulebook 12.aj): with `b7c` left 0.03 m behind its
            // paint the Taurus created 34-42 J in a step in four S11 runs of four (0-4 J before)
            let held = !std::env::var("FE_SNAP_B3").is_ok_and(|v| v == "1")
                || to.iter().all(|&(j, _)| {
                    std::iter::once(j).chain(nb[j].iter().copied().filter(|&b| d.nodes[b].group == d.nodes[j].group)).all(|o| {
                        let s = flat(o, true);
                        s >= super::report::B3_SPREAD || s >= flat(o, false)
                    })
                });
            let ok = ok && held;
            if !ok {
                why[2] += (gr.kind == Kind::Body) as usize;
                if dbg { eprintln!("snap {}: {dist:.3} m off, a beam or node too near", d.nodes[i].name); }
                continue;
            }
            for (j, pj) in to {
                d.move_node(j, pj);
                moved.push(d.nodes[j].name.clone());
            }
        }
    }
    if std::env::var("FE_NODE_USE").is_ok() {
        eprintln!("snap: body nodes within reach left: held by a mount {}, nearer another part {}, a beam or node too near {}", why[0], why[1], why[2]);
    }
    moved
}

/// Where a placed structure's nodes will stand once [`snap`] runs (the skin's need on it, rulebook
/// §12.af): each point within [`SNAP_REACH`] of its part's outer surface or bottom (`pts`, glass
/// left out) farther than [`ON_SURFACE`] at its nearest sample, except those within `MIN_BEAM`
/// of a `fixed` point (a mount's or a hub link's seed: those stay at their joins). A prediction:
/// the snap's own checks (another part's surface nearer, a beam too short) may keep a few.
pub fn predict(have: &[DVec3], pts: &[DVec3], fixed: &[DVec3]) -> Vec<DVec3> {
    if pts.is_empty() {
        return have.to_vec();
    }
    let g = Grid::new(pts.to_vec(), 0.05);
    have.iter()
        .map(|&p| {
            let q = DVec3::new(p.x.abs(), p.y, p.z);
            if fixed.iter().any(|f| DVec3::new(f.x.abs(), f.y, f.z).distance(q) < MIN_BEAM) {
                return p;
            }
            match g.nearest(p, SNAP_REACH) {
                Some((k, e)) if e >= ON_SURFACE && pts[k as usize].y >= GROUND_CLEAR => {
                    let t = pts[k as usize];
                    if p.x == 0.0 {
                        if t.x.abs() <= SNAP { DVec3::new(0.0, t.y, t.z) } else { p }
                    } else {
                        t
                    }
                }
                _ => p,
            }
        })
        .collect()
}
