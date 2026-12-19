//! Retile the fitted cover over existing load-bearing edges. Sampling the
//! return alone leaves a point connection and skips lower grille anchors.
use super::{clears, CoarseCar, CoarseTri, HashMap, Vec3};

const PART: &str = "bumper_F";

fn layout() -> Vec<[String; 3]> {
    let mut out = vec![
        ["bpf4l", "bpf4r", "bpfs0c"].map(str::to_owned),
        ["bpf5l", "bpfs0c", "bpf5r"].map(str::to_owned),
    ];
    for side in ["l", "r"] {
        for row in [
            ["0", "2", "s1"],
            ["s1", "2", "3"],
            ["2", "c", "3"],
            ["3", "c", "5"],
            ["1", "c", "2"],
            ["1", "4", "c"],
        ] {
            let mut tri = row.map(|id| {
                if id == "c" {
                    "bpfs0c".to_owned()
                } else {
                    format!("bpf{id}{side}")
                }
            });
            if side == "r" {
                tri.reverse();
            }
            out.push(tri);
        }
    }
    out
}

pub(in super::super) fn apply(c: &mut CoarseCar) -> Result<(), String> {
    let pos: HashMap<_, _> = c
        .nodes
        .iter()
        .map(|n| (n.name.as_str(), Vec3::from_array(n.pos.map(|x| x as f32))))
        .collect();
    let mut faces = layout();
    // Keep shoulder facets where the original fit cleared the lamp.
    for f in c.triangles.iter().filter(|t| t.part == PART) {
        for s in ["l", "r"] {
            if (0..3).all(|i| f.nodes.contains(&format!("bpf{i}{s}"))) {
                faces.push(f.nodes.clone());
            }
        }
    }
    let face = |names: &[String; 3]| names.each_ref().map(|n| pos[n.as_str()]);
    for names in &faces {
        for i in 0..3 {
            let (a, b) = (&names[i], &names[(i + 1) % 3]);
            if !c
                .nodes
                .iter()
                .any(|n| n.name == *a && n.part == PART && n.contact)
                || !c.beams.iter().any(|e| {
                    e.part == PART && ((e.a == *a && e.b == *b) || (e.a == *b && e.b == *a))
                })
            {
                return Err(format!("missing loaded cover edge {a}–{b}"));
            }
        }
        if let Some(other) = c
            .triangles
            .iter()
            .find(|t| t.part != PART && !clears(face(names), face(&t.nodes)))
        {
            return Err(format!(
                "cover return {names:?} cuts {} {:?}",
                other.part, other.nodes
            ));
        }
    }
    c.triangles.retain(|t| t.part != PART);
    c.triangles.extend(faces.into_iter().map(|nodes| CoarseTri {
        nodes,
        part: PART.into(),
        inner: false,
        break_group: None,
    }));
    Ok(())
}

/// A contact node can be shared even when the adjacent sheet is absent.
/// Walk full edges at rest only, before any seam can legitimately fail.
pub(super) fn connected(faces: &[[u32; 3]]) -> bool {
    let Some((first, rest)) = faces.split_first() else {
        return false;
    };
    let mut found = vec![first];
    let mut remaining: Vec<_> = rest.iter().collect();
    while let Some(a) = found.pop() {
        remaining.retain(|b| {
            if a.iter().filter(|i| b.contains(i)).count() >= 2 {
                found.push(*b);
                false
            } else {
                true
            }
        });
    }
    remaining.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grip_needs_a_continuous_sheet_to_the_grille() {
        assert!(!connected(&[]));
        assert!(!connected(&[[0, 1, 2], [2, 3, 4]]));
        assert!(connected(&[[0, 1, 2], [2, 3, 4], [2, 1, 3]]));
    }

    #[test]
    fn both_returns_share_loaded_edges_without_a_foldover() {
        let mut ids = HashMap::new();
        let mut edges = std::collections::HashSet::new();
        let sheet: Vec<_> = layout()
            .into_iter()
            .map(|t| {
                let face = t.map(|name| {
                    let next = ids.len() as u32;
                    *ids.entry(name).or_insert(next)
                });
                for i in 0..3 {
                    assert!(edges.insert((face[i], face[(i + 1) % 3])));
                }
                face
            })
            .collect();
        assert_eq!(ids.len(), 15);
        assert!(connected(&sheet));
    }
}
