//! The long ties that stabilize a reduced sheet are not independent rods
//! through its cracks. Couple their release to the load path on the sheet.
//! Opt-in model. It samples anchors and a central span, and cannot represent
//! the continuous crack front between sites.
use super::CoarseCar;
use crate::authoring::fe_import::coarse::SheetSites;
use glam::DVec3;
use std::collections::{BTreeSet, HashMap};

mod cover;
mod terminal;

type Edge = (usize, usize);
fn pair(a: usize, b: usize) -> Edge {
    (a.min(b), a.max(b))
}

struct Sheet {
    pos: Vec<DVec3>,
    adj: Vec<Vec<usize>>,
}

impl Sheet {
    fn len(&self, i: usize, j: usize) -> f64 {
        self.pos[i].distance(self.pos[j])
    }

    // The section fit precedes the transverse alignment. Recomputing
    // shortest paths in the adjusted coordinates can switch a diagonal
    // to the other side of a crease. Keep the material coordinates for
    // anchor projection and path lengths. The graph is always the final
    // physical sheet.
    fn use_material_sample(&mut self, i: usize, p: DVec3) -> Result<(), String> {
        if self.adj[i].is_empty() || !p.is_finite() {
            return Err(format!("invalid material sample at sheet node {i}"));
        }
        self.pos[i] = p;
        Ok(())
    }

    // Project inner bracing only. Surface nodes use their own supports.
    fn anchor(&self, i: usize) -> Result<usize, String> {
        (0..self.adj.len())
            .filter(|&j| !self.adj[j].is_empty())
            .min_by(|&a, &b| self.len(i, a).total_cmp(&self.len(i, b)))
            .ok_or_else(|| "sheet has no connected surface supports".to_string())
    }

    fn sites(&self, a: usize, b: usize) -> Result<Vec<Edge>, String> {
        let (start, end) = pair(self.anchor(a)?, self.anchor(b)?);
        let mut dist = vec![f64::INFINITY; self.adj.len()];
        let mut seen = vec![false; self.adj.len()];
        let mut prev = vec![start; self.adj.len()];
        dist[start] = 0.;
        while !seen[end] {
            let u = (0..dist.len())
                .filter(|&i| !seen[i] && dist[i].is_finite())
                .min_by(|&i, &j| dist[i].total_cmp(&dist[j]))
                .ok_or_else(|| format!("tie {a}–{b} spans disconnected sheet supports"))?;
            seen[u] = true;
            for &v in &self.adj[u] {
                let d = dist[u] + self.len(u, v);
                if d < dist[v] {
                    dist[v] = d;
                    prev[v] = u;
                }
            }
        }
        let mut path = Vec::new();
        let mut j = end;
        while j != start {
            path.push(pair(j, prev[j]));
            j = prev[j];
        }
        // Two end supports plus the longest intervening span on the
        // shortest path. At a given strain that span opens the furthest.
        // These local strain samples stay the same when adding release
        // dependencies on complete cuts in the collision sheet.
        if path.len() > 3 {
            let middle = path[1..path.len() - 1]
                .iter()
                .copied()
                .max_by(|&(i, j), &(k, l)| self.len(i, j).total_cmp(&self.len(k, l)))
                .unwrap();
            return Ok(vec![path[0], middle, *path.last().unwrap()]);
        }
        Ok(path)
    }
}

pub(super) fn apply(
    car: &mut CoarseCar,
    part: &str,
    material: &[(String, [f64; 3])],
) -> Result<(), String> {
    let idx: HashMap<_, _> = car
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.name.as_str(), i))
        .collect();
    let mut surface = BTreeSet::new();
    for face in car.triangles.iter().filter(|t| t.part == part) {
        for i in 0..3 {
            surface.insert(pair(
                idx[face.nodes[i].as_str()],
                idx[face.nodes[(i + 1) % 3].as_str()],
            ));
        }
    }
    let mut sheet = Sheet {
        pos: car.nodes.iter().map(|n| DVec3::from_array(n.pos)).collect(),
        adj: vec![Vec::new(); car.nodes.len()],
    };
    let mut ties = Vec::new();
    let name = |(i, j): Edge| format!("sheet_{part}_{i}_{j}");
    for (k, beam) in car
        .beams
        .iter_mut()
        .enumerate()
        .filter(|(_, b)| b.break_at_expansion && b.part == part && b.break_group.is_none())
    {
        let (i, j) = pair(idx[beam.a.as_str()], idx[beam.b.as_str()]);
        if surface.contains(&(i, j)) {
            sheet.adj[i].push(j);
            sheet.adj[j].push(i);
            beam.sheet_sites = Some(SheetSites::Edge(name((i, j))));
        } else {
            ties.push((k, i, j));
        }
    }
    for (node, pos) in material {
        let &i = idx
            .get(node.as_str())
            .ok_or_else(|| format!("missing {part} sample {node}"))?;
        sheet.use_material_sample(i, DVec3::from_array(*pos))?;
    }
    let full = part == "bumper_F"
        && match std::env::var("FE_COVER_FULL_CUT").as_deref() {
            Err(_) | Ok("0") => false,
            Ok("1") => true,
            Ok(_) => return Err("FE_COVER_FULL_CUT expects 0 or 1".into()),
        };
    let terminal = part == "hood"
        && match std::env::var("FE_HOOD_TERMINAL").as_deref() {
            Err(_) | Ok("0") => false,
            Ok("1") => true,
            Ok(_) => return Err("FE_HOOD_TERMINAL expects 0 or 1".into()),
        };
    let faces = || {
        car.triangles
            .iter()
            .filter(|t| t.part == part)
            .map(|t| t.nodes.each_ref().map(|n| idx[n.as_str()]))
    };
    let backing = terminal.then(|| terminal::Backing::new(faces()));
    let cuts = if full
        || (part == "bumper_F" && std::env::var("FE_COVER_PATCH_RELEASE").as_deref() == Ok("1"))
    {
        cover::cuts(&faces().collect::<Vec<_>>(), &sheet.adj, full)?
    } else {
        Vec::new()
    };
    for (k, i, j) in ties {
        let mut path = sheet.sites(i, j)?;
        if let Some(backing) = &backing {
            backing.support(&mut path, &sheet.adj);
        }
        if !cuts.is_empty() && !path.is_empty() {
            if full {
                cover::complete(&mut path, &cuts, sheet.anchor(i)?, sheet.anchor(j)?);
            } else if path.len() < 3 {
                cover::supplement(&mut path, &cuts, sheet.anchor(i)?, sheet.anchor(j)?);
            }
        }
        for &(a, b) in &path {
            if !sheet.adj[a].contains(&b) || !surface.contains(&(a, b)) {
                return Err(format!("tie {i}–{j} lost physical support {a}–{b}"));
            }
        }
        let mut sites: Vec<_> = path.into_iter().map(name).collect();
        sites.sort();
        // A short through-thickness link can project to a single point.
        // Its own tensile limit remains active, as it does for every tie.
        if !sites.is_empty() {
            car.beams[k].sheet_sites = Some(SheetSites::Follows(sites));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_web_keeps_the_material_route_on_the_final_sheet() {
        // A tie can reach the rear via either shoulder (1 or 2). Moving
        // the sample at 1 changes the shortest route in physical space.
        let mut s = Sheet {
            pos: vec![
                DVec3::ZERO,
                DVec3::new(0.5, 0.3, 0.),
                DVec3::new(0.5, -0.2, 0.),
                DVec3::X,
                DVec3::Y,
            ],
            adj: vec![vec![1, 2], vec![0, 3], vec![0, 3], vec![1, 2], vec![]],
        };
        assert_eq!(s.sites(0, 3).unwrap(), vec![(2, 3), (0, 2)]);
        s.use_material_sample(1, DVec3::new(0.5, 0.1, 0.)).unwrap();
        assert_eq!(s.sites(0, 3).unwrap(), vec![(1, 3), (0, 1)]);

        // An absent edge cannot be restored by changing its geometry.
        s.adj[1].retain(|&j| j != 3);
        s.adj[3].retain(|&j| j != 1);
        assert_eq!(s.sites(0, 3).unwrap(), vec![(2, 3), (0, 2)]);
        assert!(s.use_material_sample(4, DVec3::Y).is_err());
        assert!(s.use_material_sample(1, DVec3::NAN).is_err());
    }

    #[test]
    fn tie_sites_are_local_direction_independent_and_bounded() {
        let s = Sheet {
            pos: [0., 1., 3., 4., 5., 5.1, 6., 7.]
                .map(|x| DVec3::X * x)
                .to_vec(),
            adj: vec![
                vec![1],
                vec![0, 2],
                vec![1, 3],
                vec![2, 4],
                vec![3],
                vec![],
                vec![7],
                vec![6],
            ],
        };
        // Both anchors and the longest intermediate span.
        let mut found = s.sites(0, 5).unwrap();
        assert_eq!(s.sites(5, 0).unwrap(), found);
        found.sort();
        assert_eq!(found, vec![(0, 1), (1, 2), (3, 4)]);
        assert!(s.sites(4, 5).unwrap().is_empty());
        assert!(s.sites(0, 6).is_err());
    }
}
