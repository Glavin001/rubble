//! Moving skins can meet even when the offset projected on the bare
//! closest normal vanishes. Search with full radii. Those radii are
//! never used for response, only a finite surface hit can load a row.
use super::super::{surface, Grid};
use super::{CcdPair, Dat, ExplicitBeams, Vec3};
use std::collections::HashSet;

impl Dat {
    /// Search the reach of each live sheet independently of the bare
    /// closest features. Only used by moving_surface_contact.
    pub fn search_moving_skin(&mut self, enabled: bool) {
        self.warm.search_skin = enabled;
    }
}

#[derive(Clone, Copy)]
struct Bounds(Vec3, Vec3);

impl Bounds {
    fn join(self, rhs: Self) -> Self {
        Self(self.0.min(rhs.0), self.1.max(rhs.1))
    }
    fn meets(self, rhs: Self) -> bool {
        self.0.cmple(rhs.1).all() && rhs.0.cmple(self.1).all()
    }
    fn swept(x: Vec3, y: Vec3, radius: f32) -> Self {
        let delta = Vec3::splat(radius);
        Self(x.min(y) - delta, x.max(y) + delta)
    }
}

pub(super) fn extend(
    cars: &[ExplicitBeams],
    x: &[Vec<Vec3>],
    y: &[Vec<Vec3>],
    off: &[Vec<Vec3>],
    pairs: &mut Vec<CcdPair>,
) {
    let mut seen: HashSet<_> = pairs.iter().map(|p| (p.nn, p.k)).collect();
    let mut push = |nn, k| {
        if seen.insert((nn, k)) {
            pairs.push(CcdPair {
                nn,
                k,
                covered: 0,
                xi: 0.,
            });
        }
    };
    let skin: Vec<_> = cars.iter().map(surface).collect();
    let boxes: Vec<Vec<_>> = cars
        .iter()
        .enumerate()
        .map(|(v, car)| {
            (0..car.nodes.len())
                .map(|i| {
                    let r = car
                        .contact_offset
                        .get(i)
                        .copied()
                        .unwrap_or_default()
                        .abs()
                        .max(off[v].get(i).map_or(0., |d| d.length()));
                    Bounds::swept(x[v][i], y[v][i], r)
                })
                .collect()
        })
        .collect();
    let whole: Vec<_> = boxes
        .iter()
        .map(|p| p.iter().copied().reduce(Bounds::join))
        .collect();
    // Avoid a huge spatial grid when an entire car translates far in
    // a drift. Larger cells only change binning, not the bounds test.
    let cell = whole
        .iter()
        .flatten()
        .map(|b| (b.1 - b.0).max_element() / 32.)
        .fold(0.15_f32, f32::max);
    let mut found = Vec::new();
    for (a, sa) in skin.iter().enumerate() {
        let Some(ba) = whole[a] else { continue };
        let mut grid = Grid::new(cell);
        let mut bounds = Vec::new();
        for (id, t) in sa.tris.iter().enumerate() {
            let [i, j, k] = t.map(|i| boxes[a][i as usize]);
            let q = i.join(j).join(k);
            grid.insert(id as u32, q.0, q.1);
            bounds.push(q);
        }
        for (b, sb) in skin.iter().enumerate() {
            if a == b || !whole[b].is_some_and(|bb| ba.meets(bb)) {
                continue;
            }
            for &i in &sb.nodes {
                let p = boxes[b][i as usize];
                grid.query(p.0, p.1, &mut found);
                for &id in &found {
                    if p.meets(bounds[id as usize]) {
                        let [j, k, l] = sa.tris[id as usize];
                        push(3, [(a, j), (a, k), (a, l), (b, i)]);
                    }
                }
            }
        }
        let mut grid = Grid::new(cell);
        bounds.clear();
        for (id, t) in sa.edges.iter().enumerate() {
            let [i, j] = t.map(|i| boxes[a][i as usize]);
            let q = i.join(j);
            grid.insert(id as u32, q.0, q.1);
            bounds.push(q);
        }
        for (b, sb) in skin.iter().enumerate().take(a) {
            if !whole[b].is_some_and(|bb| ba.meets(bb)) {
                continue;
            }
            for &[i, j] in &sb.edges {
                let p = boxes[b][i as usize].join(boxes[b][j as usize]);
                grid.query(p.0, p.1, &mut found);
                for &id in &found {
                    if p.meets(bounds[id as usize]) {
                        let [k, l] = sa.edges[id as usize];
                        push(2, [(b, i), (b, j), (a, k), (a, l)]);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::explicit_beams::{ExplicitBeamsSettings, Node, Triangle};

    fn panel(points: &[Vec3]) -> ExplicitBeams {
        let mut car = ExplicitBeams::empty(ExplicitBeamsSettings::default());
        for &pos in points {
            car.nodes.push(Node {
                pos,
                mass: 1.,
                vel: Vec3::ZERO,
                force: Vec3::ZERO,
                friction: 0.,
                flags: 0,
            });
        }
        car.triangles.push(Triangle {
            nodes: [0, 1, 2],
            wait: 0,
            idle: 0,
        });
        car
    }

    #[test]
    fn tilted_edge_moves_contact_away_from_bare_closest_point() {
        // Bare edge [-8, 0] and a perpendicular edge at x=-1.
        // The first end moves by (6,0,2) in the collision skin. At x=-1
        // bare weights predict only 1/4 of height. True height is 1.
        // The other edge moves from height 1.125 to .875, hitting at h/2.
        let x = vec![
            vec![-8. * Vec3::X, Vec3::ZERO, Vec3::Y],
            vec![
                Vec3::new(-1., -1., 1.125),
                Vec3::new(-1., 1., 1.125),
                Vec3::new(-2., 1., 1.125),
            ],
        ];
        let mut y = x.clone();
        for v in &mut y[1] {
            v.z -= 0.25;
        }
        let off = vec![vec![Vec3::new(6., 0., 2.), Vec3::ZERO, Vec3::ZERO], vec![]];
        let mut cars = [panel(&x[0]), panel(&x[1])];
        let mut rows = Vec::new();
        extend(&cars, &x, &y, &off, &mut rows);
        let wanted = [(0, 0), (0, 1), (1, 0), (1, 1)];
        assert!(rows
            .iter()
            .any(|p| p.nn == 2 && p.k == wanted && p.xi == 0.));
        assert!(rows
            .iter()
            .any(|p| p.nn == 3 && p.k == [(0, 0), (0, 1), (0, 2), (1, 0)]));
        let count = rows.len();
        extend(&cars, &x, &y, &off, &mut rows);
        assert_eq!(rows.len(), count);
        rows.clear();
        extend(&cars, &x, &y, &[vec![], vec![]], &mut rows);
        assert!(rows.is_empty());
        cars[0].tri_dead = vec![true];
        extend(&cars, &x, &y, &off, &mut rows);
        assert!(rows.is_empty());
    }
}
