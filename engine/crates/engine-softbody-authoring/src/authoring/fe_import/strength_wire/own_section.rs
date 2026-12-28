//! `FE_CLOSURE_SECTION=1` (a trial, off by default): the beams of a bonnet or a boot lid stand for
//! its own sheet, and only those that follow it.
//!
//! A bonnet pushed end-on by itself folds: the real sheet takes 6 kN to start, under 1 kN from
//! there on and 0.36 kJ over 0.4 m (`engine-crash-lab`'s `bonnet`). The midsize's beams took 10 kN
//! all the way and 3.7 kJ (`tools/vehicle-kit/bonnet_push.py`), so in a crash the panel was pressed
//! shorter in place of folding. Three causes, all from reading a closure as a part of the body:
//!
//! - **Beams over a row of nodes** held 54 kN of the bonnet's 100. Such a beam has to be crushed before
//!   the sheet can fold along that row, though no sheet runs that way. It holds shape, as a brace
//!   does, and gets a brace's share (rulebook Y3); the sheet's steel goes to the beams between
//!   neighbours ([`braces`]).
//! - **"Members in series fold at their weakest section"** (Y1) compares cuts along one member. The
//!   whole car's cuts stood in for the closure's, so the bonnet's front beams were cut to 0.36-0.43
//!   of their steel because the *rails* end under them ([`Cuts::of`]).
//! - **"The braces across a bay carry at most a tenth of its steel"** (Y3) was a tenth of the
//!   car's. The bonnet's own carried 0.76 of its sheet's force ([`Cuts::members`]).
use super::super::classify::Kind;
use super::super::coarse::BeamRole;
use super::super::draft::Draft;
use glam::DVec3;
use std::collections::BTreeMap;

/// The closures that are one panel. A door is a box of two, with a beam in it that holds the car's
/// push: taken for a sheet it lost its braces, and in a wall at 56 km/h its rear edge came open.
fn closure(k: Kind) -> bool {
    matches!(k, Kind::Hood | Kind::Trunk)
}

fn on() -> bool {
    std::env::var("FE_CLOSURE_SECTION").as_deref() == Ok("1")
}

/// The steel (N) at each cut along the car: the whole car's and, with the switch, each
/// closure's own.
pub(super) struct Cuts {
    pub(super) all: Vec<(f64, f64)>,
    own: BTreeMap<usize, Vec<(f64, f64)>>,
    on: bool,
}

impl Cuts {
    pub(super) fn new() -> Self {
        Cuts {
            all: Vec::new(),
            own: BTreeMap::new(),
            on: on(),
        }
    }

    /// Group `g`'s own steel at a cut, one call for each cut in `all`, in order.
    pub(super) fn part(&mut self, g: usize, kind: Kind, z: f64, force: f64) {
        if self.on && closure(kind) {
            self.own.entry(g).or_default().push((z, force));
        }
    }

    /// The cuts a beam of group `g` is weakened by.
    pub(super) fn of(&self, g: usize) -> &[(f64, f64)] {
        self.own.get(&g).unwrap_or(&self.all)
    }

    /// The closure a group is, if it is judged by itself; none for all the rest of the car together.
    pub(super) fn alone(&self, g: usize) -> Option<usize> {
        self.own.contains_key(&g).then_some(g)
    }

    /// Every cut that braces are to be held against (Y3), its place and its steel: each closure's
    /// own, and those of the rest of the car, so that neither's braces use up the other's share.
    pub(super) fn members(&self) -> Vec<(Option<usize>, f64, f64)> {
        let mut rest = self.all.clone();
        let mut cuts = Vec::new();
        for (&g, own) in &self.own {
            for (r, &(z, f)) in rest.iter_mut().zip(own) {
                r.1 -= f;
                cuts.push((Some(g), z, f));
            }
        }
        cuts.extend(rest.into_iter().map(|(z, f)| (None, z, f)));
        cuts
    }
}

/// Largest circle through two neighbours, as a share of their distance: they see the empty side
/// under 30 degrees. A row of nodes along an edge is not quite straight, and without a bound its
/// two ends would count as neighbours by a huge circle on the outside.
const ROUND: f64 = 1.0;

/// Whether two nodes of a sheet are neighbours: some circle through both, no larger than [`ROUND`],
/// has none of the others inside (Delaunay's rule), seen along the sheet's normal.
fn neighbours(at: &[[f64; 2]], i: usize, j: usize) -> bool {
    let (p, q) = (at[i], at[j]);
    let half = [0.5 * (q[0] - p[0]), 0.5 * (q[1] - p[1])];
    let l = 2.0 * half[0].hypot(half[1]);
    if l < 1e-9 {
        return true;
    }
    let up = [-2.0 * half[1] / l, 2.0 * half[0] / l];
    let most = l * (ROUND * ROUND - 0.25).sqrt();
    // the circle's middle, so far along `up` from half way between them
    let (mut lo, mut hi) = (-most, most);
    for (k, r) in at.iter().enumerate() {
        if k == i || k == j {
            continue;
        }
        let d = [r[0] - p[0] - half[0], r[1] - p[1] - half[1]];
        let over = d[0] * d[0] + d[1] * d[1] - 0.25 * l * l;
        let side = 2.0 * (d[0] * up[0] + d[1] * up[1]);
        if side.abs() < 1e-9 {
            if over < 0.0 {
                return false;
            }
        } else if side > 0.0 {
            hi = hi.min(over / side);
        } else {
            lo = lo.max(over / side);
        }
    }
    // four corners of a square lie on one circle: both of its diagonals are the sheet
    lo <= hi + 1e-6 * l
}

/// Makes a brace of every beam of a closure that passes over the sheet's own nodes, and counts them.
pub(super) fn braces(d: &mut Draft, counts: &mut BTreeMap<String, usize>) {
    if on() {
        counts.insert("closure beam over a row of nodes (brace)".into(), over(d));
    }
}

fn over(d: &mut Draft) -> usize {
    let mut count = 0;
    for g in (0..d.groups.len()).filter(|&g| closure(d.groups[g].kind)) {
        let face: Vec<usize> = d
            .of(g)
            .into_iter()
            .filter(|i| !d.rigid.contains(i))
            .collect();
        if face.len() < 4 {
            continue;
        }
        let c = face.iter().map(|&i| d.p(i)).sum::<DVec3>() / face.len() as f64;
        // the way it spreads least is the way it faces
        let spread = face.iter().map(|&i| (d.p(i) - c).powf(2.0)).sum::<DVec3>();
        let (u, v) = match spread.min_element() {
            m if m == spread.x => (1, 2),
            m if m == spread.y => (0, 2),
            _ => (0, 1),
        };
        let at: Vec<[f64; 2]> = face.iter().map(|&i| [d.p(i)[u], d.p(i)[v]]).collect();
        let of: BTreeMap<usize, usize> = face.iter().enumerate().map(|(k, &i)| (i, k)).collect();
        for b in d
            .beams
            .iter_mut()
            .filter(|b| b.group == g && b.role == BeamRole::Panel)
        {
            let (Some(&i), Some(&j)) = (of.get(&b.a), of.get(&b.b)) else {
                continue;
            };
            if !neighbours(&at, i, j) {
                b.role = BeamRole::Brace;
                count += 1;
            }
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::super::span_weak;
    use super::*;

    /// A sheet of even width over a car whose rails end under it keeps its strength; the body
    /// is still weakened by the car's own cuts.
    #[test]
    fn a_closure_is_not_weakened_by_the_rails_ending_under_it() {
        let (body, hood) = (0, 1);
        let mut cuts = Cuts {
            on: true,
            ..Cuts::new()
        };
        for k in 0..10 {
            let z = 0.1 * f64::from(k);
            let rails = if k < 7 { 250e3 } else { 92e3 };
            cuts.all.push((z, rails));
            cuts.part(body, Kind::Body, z, rails - 20e3);
            cuts.part(hood, Kind::Hood, z, 20e3);
        }
        assert_eq!(span_weak(cuts.of(hood), 0.0, 1.0), 1.0);
        assert!(span_weak(cuts.of(body), 0.0, 1.0) < 0.6);
        // without the switch no closure has cuts of its own
        cuts.own.clear();
        assert_eq!(
            span_weak(cuts.of(hood), 0.0, 1.0),
            span_weak(cuts.of(body), 0.0, 1.0)
        );
    }

    /// A closure's braces answer to its own steel, the rest of the car's to the rest.
    #[test]
    fn braces_are_held_against_their_own_members_steel() {
        let mut cuts = Cuts {
            all: vec![(0.0, 250.0)],
            own: BTreeMap::new(),
            on: true,
        };
        cuts.part(3, Kind::Hood, 0.0, 12.0);
        cuts.part(4, Kind::Body, 0.0, 200.0);
        assert_eq!(cuts.members(), [(Some(3), 0.0, 12.0), (None, 0.0, 238.0)]);
        assert_eq!([cuts.alone(3), cuts.alone(4)], [Some(3), None]);
    }

    /// On a 4 x 3 sheet the sides and the diagonals of its cells are the sheet; what passes over
    /// a row is not, along the slightly bowed edge included.
    #[test]
    fn only_neighbours_are_the_sheet() {
        let at: Vec<[f64; 2]> = (0..12)
            .map(|k| {
                [
                    f64::from(k % 4),
                    f64::from(k / 4) + if k == 1 || k == 2 { 0.05 } else { 0.0 },
                ]
            })
            .collect();
        for (i, j, near) in [
            (0, 1, true),
            (5, 6, true),
            (5, 9, true),
            (4, 9, true),
            (0, 2, false),
            (0, 3, false),
            (4, 6, false),
            (1, 9, false),
            (0, 10, false),
            (3, 4, false),
        ] {
            assert_eq!(neighbours(&at, i, j), near, "{i}-{j}");
        }
    }
}
