//! Collision triangles that can outlive the structure they stand for (static analysis,
//! `engine_softbody_authoring::authoring::tri_kill`; `docs/measurements/ghost-triangles.md`).
//!
//! ```bash
//! cargo run --profile fast -p engine-softbody-lab --example ghost_triangles -- <mod folder | file.truck | authored> [--all]
//! ```
//! A mod folder (a generated vehicle's `vehicle_gen_rig --out`) loads its `.jbeam` files and
//! `.pc` as the lab does (raycast wheels); `authored` builds the authored sedan's `.truck`.
//! Prints the totals and, per ghost triangle, its nodes, their parts, its kill beams and
//! its open edges (`--all`: every one; else the first 40).
use engine_softbody::explicit_beams::{ExplicitBeams, JbeamWheels};
use engine_softbody_authoring::authoring::tri_kill;
use engine_softbody_authoring::vehicle_compare::settings;
use glam::Vec3;
use std::path::Path;

fn walk(dir: &Path, out: &mut Vec<(String, String)>) {
    for e in std::fs::read_dir(dir).expect("folder").flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, out);
        } else if p.extension().is_some_and(|x| x == "jbeam" || x == "pc") {
            out.push((
                p.display().to_string(),
                std::fs::read_to_string(&p).unwrap(),
            ));
        }
    }
}

/// Rubble's detach conditions (§18.5) and the audit against the structure: random sets of
/// broken units, the samples where a triangle outlives its nodes' separation (ghost) or
/// dies by a condition while they are joined (early).
fn print_audit(s: &ExplicitBeams, all: bool, nm: &dyn Fn(u32) -> String) {
    use engine_softbody::explicit_tri_detach::{audit, Structure};
    let st = Structure::of(s);
    let with = s.tri_detach.iter().filter(|c| !c.is_empty()).count();
    println!(
        "detach records: most conditions on a triangle {}, longest condition {} groups, {} conditions in all",
        s.tri_detach.iter().map(Vec::len).max().unwrap_or(0),
        s.tri_detach.iter().flatten().map(Vec::len).max().unwrap_or(0),
        s.tri_detach.iter().map(Vec::len).sum::<usize>()
    );
    let samples = 3000;
    let au = audit(s, samples);
    let (gh, ea): (Vec<_>, Vec<_>) = (
        au.iter().filter(|a| a.ghost > 0).collect(),
        au.iter().filter(|a| a.early > 0).collect(),
    );
    println!(
        "structure: {} components (main {} nodes), {} joining units; {} triangles with detach conditions; audit over {samples} samples: {} triangles ever a ghost ({} samples), {} ever killed early ({} samples)",
        st.count,
        st.comp.iter().filter(|&&c| c == st.main).count(),
        st.units.len(),
        with,
        gh.len(),
        gh.iter().map(|a| a.ghost).sum::<u32>(),
        ea.len(),
        ea.iter().map(|a| a.early).sum::<u32>()
    );
    for a in au.iter().take(if all { usize::MAX } else { 12 }) {
        println!(
            "  audit tri {} {:?}: ghost {} early {}",
            a.tri,
            s.triangles[a.tri].nodes.map(nm),
            a.ghost,
            a.early
        );
    }
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let src = a
        .first()
        .cloned()
        .ok_or("a mod folder, a .truck or `authored`")?;
    let all = a.iter().any(|x| x == "--all");
    let (s, names, parts): (ExplicitBeams, Vec<String>, Vec<String>) =
        if src == "authored" || src.ends_with(".truck") {
            let text = if src == "authored" {
                use engine_softbody_authoring::authoring::{build, style, BuildParams, Resolution};
                build(
                    &style("sedan").unwrap(),
                    &BuildParams {
                        resolution: Resolution::parse("medium").unwrap(),
                        strength: 1.0,
                        paint: None,
                    },
                )?
                .truck
            } else {
                std::fs::read_to_string(&src).map_err(|e| e.to_string())?
            };
            let desc = engine_softbody::truck::load_truck(&text);
            let names = desc.nodes.iter().map(|n| n.name.clone()).collect();
            let parts = desc.nodes.iter().map(|_| String::new()).collect();
            (
                ExplicitBeams::from_truck(&text, Vec3::ZERO, Vec3::ZERO, settings())?,
                names,
                parts,
            )
        } else {
            let mut files = Vec::new();
            walk(Path::new(&src), &mut files);
            let pc = files
                .iter()
                .find(|f| f.0.ends_with(".pc"))
                .map(|f| f.1.clone());
            let jb: Vec<(&str, &str)> = files
                .iter()
                .filter(|f| f.0.ends_with(".jbeam"))
                .map(|f| (f.0.as_str(), f.1.as_str()))
                .collect();
            let desc = engine_softbody::jbeam::load_jbeam(&jb, pc.as_deref())?;
            let names = desc.nodes.iter().map(|n| n.name.clone()).collect();
            let parts = desc
                .nodes
                .iter()
                .map(|n| {
                    desc.node_groups
                        .get((n.self_group as usize).wrapping_sub(1))
                        .cloned()
                        .unwrap_or_default()
                })
                .collect();
            (
                ExplicitBeams::from_desc_jbeam_with(
                    &desc,
                    JbeamWheels::Raycast,
                    Vec3::ZERO,
                    Vec3::ZERO,
                    settings(),
                )?
                .0,
                names,
                parts,
            )
        };
    let nm = |i: u32| {
        names
            .get(i as usize)
            .cloned()
            .unwrap_or_else(|| format!("#{i}"))
    };
    let pt = |i: u32| parts.get(i as usize).cloned().unwrap_or_default();
    let g = tri_kill::ghosts(&s);
    let no_kill = g.iter().filter(|x| x.kills.is_empty()).count();
    let cross = g
        .iter()
        .filter(|x| x.nodes.iter().any(|&i| pt(i) != pt(x.nodes[0])))
        .count();
    let with_kill_tris = s
        .tri_breaks
        .iter()
        .filter(|l| l.iter().any(|&j| j != u32::MAX))
        .count();
    println!(
        "{src}: {} nodes, {} beam records, {} collision triangles ({} with a kill beam); ghosts {} ({} with no kill beam, {} with an edge open; {} joining two parts)",
        s.nodes.len(),
        s.beams.len(),
        s.triangles.len(),
        with_kill_tris,
        g.len(),
        no_kill,
        g.len() - no_kill,
        cross
    );
    // Rubble's detach conditions (§18.5) and the audit against the structure: random sets
    // of broken units, the samples where a triangle outlives its nodes' separation (ghost)
    // or dies by a condition while they are joined (early).
    print_audit(&s, all, &nm);
    // `--json FILE`: the graph (nodes and parts, beams, triangles and their kills) for
    // offline cut analysis.
    if let Some(i) = a.iter().position(|x| x == "--json") {
        use serde_json::json;
        let beams: Vec<_> = (0..s.beams.len())
            .map(|j| {
                let b = &s.beams[j];
                json!([
                    b.a,
                    b.b,
                    tri_kill::holds(&s, j),
                    tri_kill::breakable(&s, j),
                    b.group,
                    format!("{:?}", b.kind),
                    b.long_bound
                ])
            })
            .collect();
        let tris: Vec<_> = (0..s.triangles.len())
            .map(|t| {
                json!([
                    s.triangles[t].nodes,
                    s.tri_breaks.get(t).map(|l| l.to_vec()).unwrap_or_default()
                ])
            })
            .collect();
        let v = json!({"names": names, "parts": parts, "beams": beams, "tris": tris,
            "ghosts": g.iter().map(|x| x.tri).collect::<Vec<_>>()});
        std::fs::write(&a[i + 1], v.to_string()).map_err(|e| e.to_string())?;
    }
    for x in g.iter().take(if all { usize::MAX } else { 40 }) {
        let kills: Vec<String> = x
            .kills
            .iter()
            .map(|&j| {
                let b = &s.beams[j as usize];
                format!("{j} ({}-{} g{})", nm(b.a), nm(b.b), b.group)
            })
            .collect();
        let open: Vec<String> = x
            .open
            .iter()
            .map(|&(p, q)| {
                let on: Vec<String> = s
                    .beams
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| (b.a == p && b.b == q) || (b.a == q && b.b == p))
                    .map(|(j, b)| {
                        format!(
                            "{j}:{:?} k{:.0} s{:.0} g{}",
                            b.kind,
                            b.k,
                            b.strength.min(9e9),
                            b.group
                        )
                    })
                    .collect();
                format!("{}-{} [{}]", nm(p), nm(q), on.join(" "))
            })
            .collect();
        println!(
            "  tri {} {:?} parts {:?}; kills [{}]; open {}",
            x.tri,
            x.nodes.map(nm),
            x.nodes.map(pt),
            kills.join(", "),
            open.join("; ")
        );
    }
    Ok(())
}
