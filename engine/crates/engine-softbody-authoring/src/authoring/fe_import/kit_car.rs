//! A vehicle-kit design built into a car from its source alone: the kit's summary
//! ([`super::super::gen2::fe_summary::write`]), the reduction with the kit's class hints and
//! the skin fit, the kit's own drawing bound to the nodes, and the conversion (fit, lint, rule
//! gate). The steps the local build scripts ran (`gen_summary`, `kit_hints.py`, `fe_convert
//! --coarse-only`, `gen_visual.py` with `GEN_VISUAL_BIW=1`, `fe_convert --visual`), in one
//! call, so the web build and CI make the car with nothing but the committed code. Nothing
//! here reads the environment: what the car is built with is written below.

use super::bind::MeshInfo;
use super::classify::{Class, Hints};
use super::reduce;
use super::summary::Summary;
use std::path::Path;

/// The car's files (paths in a mod folder, as `fe_convert` writes them) and its `.pc` path.
pub struct KitCar {
    pub files: Vec<(String, Vec<u8>)>,
    pub pc: String,
    /// What the build reports (counts, mass, the binding), for the build log.
    pub log: String,
}

/// The kit's class hints (`tools/vehicle-kit/kit_hints.py`): a fender is a panel of the body
/// (on a short-nosed car the classifier read it as a door by its place), hosted in the body's
/// group; a closure may weigh 0.2 of the welded steel (it carries its own trim, glass and
/// mirror); the tyre is a solid the crushed structure meets (`wheels::tyre_stops`).
pub fn hints(s: &Summary) -> Hints {
    let mut h = Hints {
        closure_share: Some(0.2),
        body_host: true,
        tyre_stops: true,
        bind_nearest: Some(0.9),
        screen_sheet: true,
        reach_surface: true,
        ..Hints::default()
    };
    for p in &s.model.parts {
        if p.name.starts_with("fender") {
            h.class.insert(p.id.to_string(), Class::Body);
        }
    }
    h
}

/// How each mesh of the kit's drawing is bound (`tools/fe-import/gen_visual.py`, the kit's
/// own structure bending with its nodes): its group from the part of its name, a wheel's
/// pieces to their wheel, a door's glass, trim, handle and mirror to their door, the look
/// from the assembly's `looks.json`.
pub fn visual_meshes(
    names: &[String],
    groups: &[String],
    host: &std::collections::HashMap<String, String>,
    looks: &serde_json::Value,
) -> Vec<MeshInfo> {
    let corner = |n: &str| -> Option<String> {
        let b = n.as_bytes();
        (b.len() > 3
            && b[b.len() - 3] == b'_'
            && matches!(b[b.len() - 2], b'F' | b'R')
            && matches!(b[b.len() - 1], b'L' | b'R'))
        .then(|| n[n.len() - 2..].to_string())
    };
    let starts = |n: &str, pre: &[&str]| pre.iter().any(|p| n.starts_with(p));
    let has = |g: &str| groups.iter().any(|x| x == g);
    let mut out = Vec::new();
    for name in names {
        let c = corner(name);
        let mut part: Option<String> = host.get(name).cloned();
        if c.is_some() && starts(name, &["rim_", "tyre_", "brake_disc_", "hub_cap_"]) {
            part = Some(format!("wheel_{}", c.clone().unwrap()));
        } else if c.is_some()
            && starts(name, &["arm_", "strut_", "toe_link_", "halfshaft_", "hub_"])
        {
            part = Some(format!("hub_{}", c.clone().unwrap().to_lowercase()));
        } else if name == "body_shell" || name.starts_with("structure_") {
            part = Some("body".into());
        } else if name == "steering_wheel" {
            part = Some(
                if has("lump_dash") {
                    "lump_dash"
                } else {
                    "body"
                }
                .into(),
            );
        }
        let mut part = match part {
            Some(p) if has(&p) || p.starts_with("wheel_") => p,
            _ => "body".to_string(), // trim and light parts ride the body
        };
        let door = match &c {
            Some(c) if starts(name, &["glass_door", "door_trim_", "handle_"]) => {
                Some(format!("door_{c}"))
            }
            _ if name.len() == 8
                && name.starts_with("mirror_")
                && matches!(&name[7..], "L" | "R") =>
            {
                Some(format!("door_F{}", &name[7..]))
            }
            _ => None,
        };
        if let Some(d) = door.filter(|d| has(d)) {
            part = d;
        }
        let in_group = has(&part);
        let mut glass = name.starts_with("glass_");
        let mut paint = starts(
            name,
            &[
                "body_shell",
                "door_",
                "hood",
                "trunk_lid",
                "tailgate",
                "fender_",
                "bumper_",
            ],
        ) && !name.starts_with("door_trim")
            && in_group;
        let mut spans = starts(
            name,
            &[
                "headliner",
                "structure_",
                "door_trim_",
                "wheel_well_",
                "subframe_",
                "impact_beam_",
                "exhaust",
                "driveshaft",
                "headlight_",
                "taillight_",
                "grille",
            ],
        );
        if let Some(l) = looks.get(name).and_then(|v| v.as_str()) {
            glass = l == "glass";
            paint = l == "paint" && in_group;
            // the kit's own steel (pillars, rails, bows) bends with its nodes as the
            // body-in-white does; its lumps (blocks) stay one frame
            spans = spans || !name.starts_with("lump_");
        }
        let look = if glass {
            "glass"
        } else if paint {
            "paint"
        } else {
            "trim"
        };
        let v = serde_json::json!({"name": name, "part": part, "look": look, "material": if glass { "glass" } else { "" }, "rigid": !(paint || glass || spans)});
        out.push(serde_json::from_value(v).expect("a mesh row"));
    }
    out
}

/// Build the design `name` (a kit whole, e.g. `kit_midsize`) with `params` (JSON, `{}` for
/// its own) into a car. `work` holds the summary while it is built.
pub fn build(name: &str, params: &str, work: &Path) -> Result<KitCar, String> {
    let sdir = work.join("summary");
    super::super::gen2::fe_summary::write(name, params, &sdir)?;
    let s = Summary::load(&sdir)?;
    let o = reduce::Options {
        name: Some(name.to_string()),
        hints: hints(&s),
        skin_fit: true,
        body_skin_extra: 0,
        part_skin_extra: Vec::new(),
        ..reduce::Options::default()
    };
    let r = reduce::reduce(&s, &o)?;
    let coarse = r.car.to_json();
    let groups: Vec<String> = r.report.groups.iter().map(|g| g.name.clone()).collect();
    let host = r
        .report
        .decisions
        .iter()
        .map(|d| (d.name.clone(), d.host.clone()))
        .collect();
    let vis = sdir.join("visual");
    let glb_name = format!("{name}.glb");
    let glb = crate::glb::read(
        &std::fs::read(vis.join(&glb_name)).map_err(|e| format!("{glb_name}: {e}"))?,
    )?;
    let looks: serde_json::Value = std::fs::read_to_string(vis.join("looks.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(serde_json::Value::Null);
    let names: Vec<String> = glb.meshes.iter().map(|m| m.name.clone()).collect();
    let info = visual_meshes(&names, &groups, &host, &looks);
    let c = super::convert_drawn(&coarse, Some((&glb, &info[..])), &super::bind::DrawOpts::of(&o.hints))?;
    if c.gate.hard > 0 {
        return Err(format!("{name}: {} hard lint failures", c.gate.hard));
    }
    super::rule_gate::gate(&r.report.rules, &o.hints.waive)?;
    let log = format!(
        "{name}: {} nodes, {} beams, {} collision triangles, {:.1} kg; drawing {} meshes{}",
        c.car.nodes.len(),
        c.car.beams.len(),
        c.car.triangles.len(),
        c.car.total_mass(),
        info.len(),
        c.bind
            .as_ref()
            .map_or(String::new(), |b| format!("\n{}", b.text()))
    );
    Ok(KitCar {
        pc: super::emit::pc_path(&c.car),
        files: c.files,
        log,
    })
}
