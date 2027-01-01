//! A vehicle-kit design built into a car from its source alone: the kit's summary
//! ([`super::super::gen2::fe_summary::write`]), the reduction with the kit's class hints and
//! the skin fit, the kit's own drawing bound to the nodes, and the conversion (fit, lint, rule
//! gate). The steps the local build scripts ran (`gen_summary`, `kit_hints.py`, `fe_convert
//! --coarse-only`, `gen_visual.py` with `GEN_VISUAL_BIW=1`, `fe_convert --visual`), in one
//! call, so the web build and CI make the car with nothing but the committed code.
//! Stock coachwork binds grille and louvres to the cover (other fits can opt in via `KIT_IMPACT_BIND=1`)
//! without changing the structural summary, node layout, or beam properties.

pub(crate) mod contact_skin;
mod fender;
mod fracture;
mod grips;
mod hood_seals;
mod lamp;
mod liners;
mod loose;
mod tear;
mod mirrors;
mod rail_stop;
use super::bind::MeshInfo;
use super::super::gen2::export::ContactProfile;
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
/// group while placing the frame. The stock midsize then gives the fenders and headlamps
/// their own nodes and fasteners. A closure may weigh 0.2 of the welded steel (it carries its own trim, glass and
/// mirror); the tyre is a solid the crushed structure meets (`wheels::tyre_stops`). The stock
/// midsize's and the rally cars' roof and floor carry their sheet's shear (`strength_wire::sheet_shear`).
pub fn hints(s: &Summary) -> Hints {
    hints_for(s, s.model.name == "kit_midsize")
}

fn hints_for(s: &Summary, stock: bool) -> Hints {
    let mut h = Hints {
        closure_share: Some(0.2),
        body_host: true,
        tyre_stops: true,
        sheet_shear: stock || engine_vehiclegen::kit::rally::kin::of(&s.model.name).is_some(),
        local_bumper_groups: true,
        front_cover_sites: stock,
        lens_span: stock
            && std::env::var("KIT_HEADLAMPS").as_deref() != Ok("0")
            && std::env::var("FE_LAMP_TIP").map_or_else(
                |_| std::env::var_os("FE_HOUSING_DEPTH").is_none()
                    && std::env::var_os("FE_FITTED_COVER").is_none(),
                |mode| mode == "span",
            ),
        bind_nearest: Some(0.9),
        screen_sheet: true,
        reach_surface: true,
        ..Hints::default()
    };
    if s.model.name == "kit_midsize" {
        // Its engine, battery, tank and rack stand 0.02 to 0.1 m into the body's panels at rest.
        h.waive.push(super::rule_gate::Waiver {
            rule: "C11".into(),
            quantity: "solids".into(),
            at: Vec::new(),
            reason: "the benchmark car as approved: fitting its blocks changes every crash recorded on it, and its wrecks part by themselves".into(),
        });
    }
    // Other kit layouts can opt in once their mounting and skin checks pass.
    let enabled = |key| std::env::var(key).map_or(stock, |v| v == "1");
    let fenders = enabled("KIT_FENDERS");
    let lamps = enabled("KIT_HEADLAMPS");
    for p in &s.model.parts {
        let fender = fenders && matches!(p.name.as_str(), "fender_l" | "fender_r");
        if fender || (lamps && matches!(p.name.as_str(), "headlamp_l" | "headlamp_r")) {
            // Preserve the original frame placement, without counting a
            // separately bolted fender as the frame's welded section too.
            h.body_joined |= fender;
            h.front_panels.push(p.name.clone());
        }
        if p.name.starts_with("fender") {
            h.class.insert(p.id.to_string(), Class::Body);
        }
    }
    h
}

/// How each mesh of the kit's drawing is bound (`tools/fe-import/gen_visual.py`, the kit's
/// own structure bending with its nodes): its group from the part of its name, a wheel's
/// pieces to their wheel, a door's glass, trim, handle and mirror pad to their door, the look
/// from the assembly's `looks.json`.
pub fn visual_meshes(
    names: &[String],
    groups: &[String],
    host: &std::collections::HashMap<String, String>,
    looks: &serde_json::Value,
) -> Vec<MeshInfo> {
    visual_meshes_with_inserts(
        names,
        groups,
        host,
        looks,
        std::env::var("KIT_IMPACT_BIND").as_deref() == Ok("1"),
    )
}

fn visual_meshes_with_inserts(
    names: &[String],
    groups: &[String],
    host: &std::collections::HashMap<String, String>,
    looks: &serde_json::Value,
    inserts: bool,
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
        // Decorative pieces have no steel of their own. Their fit should use the
        // component that carries them, even where a different part is nearer.
        // In particular the grille sits in the bumper cover's opening, while
        // the beam behind that cover can move independently when it buckles.
        let lamp = name
            .strip_suffix("_bezel")
            .or_else(|| name.strip_suffix("_projector"))
            .or_else(|| name.strip_suffix("_lens"))
            .filter(|p| p.starts_with("headlamp_") || p.starts_with("tail_lamp_"));
        let insert = super::bind_draw::grille_carrier(name).filter(|_| inserts);
        let garnish = name
            .strip_suffix("_garnish")
            .filter(|p| *p == "trunk_outer_c");
        let carrier = lamp
            .or(insert)
            .or(garnish)
            .filter(|p| names.iter().any(|n| n == *p));
        if let Some(p) = carrier.and_then(|p| host.get(p)) {
            part = Some(p.clone());
        }
        // The kit calls the tyre itself wheel_FL etc. It shares the
        // raycast hub with the rim. Wheel well liners belong to the shell.
        if c.is_some()
            && (starts(name, &["rim_", "tyre_", "brake_disc_", "hub_cap_"])
                || (name.len() == 8 && name.starts_with("wheel_")))
        {
            part = Some(format!("wheel_{}", c.clone().unwrap()));
        } else if c.is_some()
            && starts(name, &["arm_", "strut_", "toe_link_", "halfshaft_", "hub_"])
        {
            part = Some(format!("hub_{}", c.clone().unwrap().to_lowercase()));
        } else if name.starts_with("wheel_liner_") && has(name) {
            part = Some(name.clone());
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
            Some(c) if starts(name, &["glass_door", "door_trim_", "handle_", "mirror_base_"]) => {
                Some(format!("door_{c}"))
            }
            _ if name.len() == 8
                && name.starts_with("mirror_")
                && matches!(&name[7..], "L" | "R") =>
            {
                let mirror = name.to_ascii_lowercase();
                if has(&mirror) {
                    part = mirror;
                    None
                } else {
                    Some(format!("door_F{}", &name[7..]))
                }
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
                "wheel_liner_",
                "subframe_",
                "impact_beam_",
                "exhaust",
                "driveshaft",
                "headlight_",
                "taillight_",
                "grille",
            ],
        );
        if let Some(l) = looks.get(carrier.unwrap_or(name)).and_then(|v| v.as_str()) {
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

fn pack_primitive(p: &mut crate::glb::Prim) {
    let mut used = vec![false; p.pos.len()];
    for &i in &p.idx {
        used[i as usize] = true;
    }
    if used.iter().all(|&x| x) {
        return;
    }
    let mut map = vec![0; used.len()];
    let mut next = 0;
    for (i, &live) in used.iter().enumerate() {
        if live {
            map[i] = next as u32;
            p.pos[next] = p.pos[i];
            p.nrm[next] = p.nrm[i];
            p.uv[next] = p.uv[i];
            if !p.col.is_empty() {
                p.col[next] = p.col[i];
            }
            next += 1;
        }
    }
    for i in &mut p.idx {
        *i = map[*i as usize];
    }
    p.pos.truncate(next);
    p.nrm.truncate(next);
    p.uv.truncate(next);
    p.col.truncate(next);
}

fn prepare_coachwork(glb: &mut crate::glb::Glb) {
    // Every material in the drawing shares its panel's position accessor.
    // The importer expands it for each primitive. Bind just its indexed
    // vertices, keeping triangle order, all material splits and attributes.
    for mesh in &mut glb.meshes {
        for prim in &mut mesh.prims {
            pack_primitive(prim);
        }
    }
    for m in &mut glb.materials {
        if m.name == "paint" {
            m.clearcoat = 0.58;
            m.clearcoat_roughness = 0.12;
        } else if m.name == "lamp_lens" {
            m.base = [0.17, 0.20, 0.23, 0.085];
            m.roughness = 0.085;
        }
    }
}

/// Build the design `name` (a kit whole, e.g. `kit_midsize`) with `params` (JSON, `{}` for
/// its own) into a car. `work` holds the summary while it is built.
pub fn build(name: &str, params: &str, work: &Path) -> Result<KitCar, String> {
    build_with_report(name, params, work).map(|(car, _)| car)
}

// The experimental front assembly has its own contact controls. Neither
// a replay directory nor the runner's wall flags select a design.
fn contact_profile(hints: &Hints, stock_inserts: bool, solid: bool) -> ContactProfile {
    if solid || hints.lens_span && stock_inserts && std::env::var_os("FE_LAMP_TIP").is_none() {
        ContactProfile::WallContact
    } else {
        ContactProfile::Default
    }
}

/// Keep the actual reduction decisions for offline audits of the emitted car.
pub fn build_with_report(name: &str, params: &str, work: &Path) -> Result<(KitCar, super::report::Report), String> {
    let stock = super::super::gen2::fe_summary::stock_midsize(name, params);
    if std::env::var("FE_LAMP_TIP").as_deref() == Ok("span") && !stock {
        return Err("FE_LAMP_TIP=span requires the finished midsize".into());
    }
    let sdir = work.join("summary");
    let openings = if let Some(w) = engine_vehiclegen::kit::wholes::whole(name) {
        super::super::gen2::fe_summary::write_assembly(w, params, &sdir)?.1
    } else {
        super::super::gen2::fe_summary::write(name, params, &sdir)?;
        None
    };
    let s = Summary::load(&sdir)?;
    let vis = sdir.join("visual");
    let glb_name = format!("{name}.glb");
    let mut glb = crate::glb::read(
        &std::fs::read(vis.join(&glb_name)).map_err(|e| format!("{glb_name}: {e}"))?,
    )?;
    let shoulder = match std::env::var("FE_HOOD_SHOULDER").as_deref() {
        Ok("1" | "span") => true,
        Ok("0") | Err(_) => false,
        Ok(_) => return Err("FE_HOOD_SHOULDER expects 0, 1 or span".into()),
    };
    let hood_corner = if shoulder {
        if !contact_skin::fit::enabled(&s) || std::env::var("FE_HOOD_CORNER").as_deref() == Ok("1") {
            return Err("FE_HOOD_SHOULDER requires fitted contact without FE_HOOD_CORNER".into());
        }
        Some(std::sync::Arc::new(glb.meshes.iter().find(|m| m.name == "hood_outer_c")
            .ok_or("missing outer hood in fitted coachwork")?.clone()))
    } else if std::env::var("FE_HOOD_CORNER").as_deref() == Ok("1") {
        if openings.is_none() || !super::super::gen2::fe_summary::stock_midsize(name, params) {
            return Err("FE_HOOD_CORNER requires finished midsize coachwork".into());
        }
        let hood = glb.meshes.iter().find(|m| m.name == "hood_outer_c")
            .ok_or("missing outer hood in finished coachwork")?;
        Some(std::sync::Arc::new(hood.clone()))
    } else {
        None
    };
    let mut o = reduce::Options {
        hood_corner,
        name: Some(name.to_string()),
        hints: hints_for(&s, stock),
        skin_fit: true,
        body_skin_extra: engine_vehiclegen::kit::wholes::whole(name).and_then(|w| w.breakaway).map_or(0, |b| b.bend_nodes),
        part_skin_extra: Vec::new(),
        ..reduce::Options::default()
    };
    if std::env::var("FE_FITTED_COVER").as_deref() == Ok("1") && o.hints.front_panels.is_empty() {
        return Err("FE_FITTED_COVER requires independently mounted fenders (KIT_FENDERS=1)".into());
    }
    let mut r = contact_skin::solid::reduced(&s, &mut o, name, stock)?;
    if std::env::var("FE_RAIL_FOOTPRINT").as_deref() == Ok("1")
        && super::super::gen2::fe_summary::stock_midsize(name, params)
    {
        rail_stop::apply(&mut r.car, &s.model.parts, &mut r.report.substitutions)?;
        r.car.validate()?;
    }
    // Sheet failure uses the generated mesh and material, independent of the
    // stock grille topology, lamp grips and cover fastener layout. Never
    // opt a fitted design into those stock-specific mechanisms by accident.
    let fitted_sheet = contact_skin::fit::enabled(&s);
    if std::env::var("FE_HOOD_FRACTURE").as_deref() == Ok("1")
        && (fitted_sheet || super::super::gen2::fe_summary::stock_midsize(name, params))
    {
        fracture::apply(&mut r.car, &r.hood_material, &s.model.parts)?;
        r.car.validate()?;
    }

    if std::env::var("FE_GRILLE_CONTACT").as_deref() == Ok("1") && o.hints.front_cover_sites {
        contact_skin::grille(&mut r.car)?;
        r.car.validate()?;
    }
    if fitted_sheet && std::env::var("FE_COVER_WRAP").as_deref() == Ok("1") {
        contact_skin::returns::apply(&mut r.car)?;
        r.car.validate()?;
    }
    if std::env::var("FE_COVER_TEAR").as_deref() == Ok("1")
        && (o.hints.front_cover_sites || fitted_sheet)
    {
        fracture::cover(&mut r.car)?;
        if std::env::var("FE_COVER_TENSION").as_deref() == Ok("1") {
            let front = r.report.front.as_ref().ok_or("missing front material survey")?;
            fracture::tension::apply(&mut r.car, &front.bumpers)?;
        }
        r.car.validate()?;
    }

    let mut host: std::collections::HashMap<String, String> = r
        .report
        .decisions
        .iter()
        .map(|d| (d.name.clone(), d.host.clone()))
        .collect();
    if std::env::var("FE_FENDER_FIT").as_deref() == Ok("1")
        && super::super::gen2::fe_summary::stock_midsize(name, params)
    {
        if openings.is_none() {
            return Err("FE_FENDER_FIT requires finished midsize coachwork".into());
        }
        fender::apply(&mut r.car, &glb, &mut r.report.substitutions, o.hints.lens_span)?;
    }
    if std::env::var("FE_LAMP_TIP").as_deref() == Ok("1")
        && super::super::gen2::fe_summary::stock_midsize(name, params)
    {
        lamp::apply(&mut r.car, &glb, &s, &mut r.report.substitutions)?;
    }
    if std::env::var("FE_LAMP_SEATS").as_deref() == Ok("paired") {
        if !o.hints.front_cover_sites || std::env::var("FE_LAMP_TAB").as_deref() != Ok("1") {
            return Err("paired lamp seats require a front cover and FE_LAMP_TAB=1".into());
        }
        grips::apply(&mut r.car, &mut r.report)?;
        r.car.validate()?;
    }
    let mut groups: Vec<String> = r.report.groups.iter().map(|g| g.name.clone()).collect();
    if stock && engine_vehiclegen::kit::coachwork::breakaway_mirrors(openings.is_some()) {
        if openings.is_none() {
            return Err("FE_MIRRORS requires finished midsize coachwork".into());
        }
        for side in ["L", "R"] {
            for name in [format!("mirror_{side}"), format!("mirror_base_F{side}")] {
                if !glb.meshes.iter().any(|m| m.name == name) {
                    return Err(format!("FE_MIRRORS requires separate {name} geometry"));
                }
            }
        }
        let before = r.car.parts.len();
        mirrors::apply(&mut r.car, &mut r.report.substitutions)?;
        groups.extend(r.car.parts[before..].iter().map(|p| p.name.clone()));
    }
    if std::env::var("FE_LINERS").as_deref() == Ok("1") && stock {
        let before = r.car.parts.len();
        liners::apply(&mut r.car, &glb, &mut r.report.substitutions)?;
        groups.extend(r.car.parts[before..].iter().map(|p| p.name.clone()));
    }
    contact_skin::generate(&mut r.car, super::super::gen2::fe_summary::stock_midsize(name, params))?;
    // What the design says comes off, each a body of its own that its drawing goes with.
    let loosened = loose::of_design(name, &mut r.car, &s, &glb, &mut host, &mut groups, &mut r.report)?;
    tear::of_design(name, &mut r.car, &s, &mut r.report)?;
    if o.hints.lens_span {
        lamp::verify_span(&r.car, &glb, &mut r.report.substitutions)?;
    }
    if super::hardware::hood_inward() {
        hood_seals::verify(&r.car, &mut r.report.substitutions)?;
    }
    let coarse = r.car.to_json();
    let looks: serde_json::Value = std::fs::read_to_string(vis.join("looks.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(serde_json::Value::Null);
    let names: Vec<String> = glb.meshes.iter().map(|m| m.name.clone()).collect();
    if openings.is_some() {
        prepare_coachwork(&mut glb);
    }
    let stock_inserts = openings.is_some() && std::env::var("KIT_IMPACT_BIND").as_deref() != Ok("0");
    let mut info = if stock_inserts {
        visual_meshes_with_inserts(&names, &groups, &host, &looks, true)
    } else {
        visual_meshes(&names, &groups, &host, &looks)
    };
    for m in info.iter_mut().filter(|m| loosened.meshes.contains(&m.name)) {
        (m.part, m.rigid) = (host[&m.name].clone(), true);
    }
    let mut drawing = super::bind::DrawOpts::of(&o.hints);
    drawing.convex_reinforcement = openings.is_some();
    drawing.front_fascia = stock_inserts;
    let c = super::convert_over_openings(
        &coarse,
        Some((&glb, &info[..])),
        &drawing,
        openings.as_ref(),
        contact_profile(&o.hints, stock_inserts, loosened.tyres),
    )?;
    contact_skin::verify(&c.car, &c.gate.desc, &loosened.points)?;
    if std::env::var("FE_COVER_WRAP").as_deref() == Ok("1") {
        contact_skin::verify_grips(&c.car, &c.gate.desc)?;
    }
    if c.gate.hard > 0 {
        return Err(format!("{name}: {} hard lint failures\n{}", c.gate.hard, c.gate.failure_detail()));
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
    let car = KitCar {
        pc: super::emit::pc_path(&c.car),
        files: c.files,
        log,
    };
    Ok((car, r.report))
}

#[cfg(test)]
mod tests {
    use super::visual_meshes;

    #[test]
    fn replacement_fits_do_not_inherit_stock_panel_defaults() {
        use crate::authoring::gen2::fe_summary::stock_midsize;
        assert!(stock_midsize("kit_midsize", ""));
        assert!(stock_midsize("kit_midsize", "{ }"));
        assert!(!stock_midsize("kit_midsize", r#"{"fit":{}}"#));
        assert!(!stock_midsize("kit_midsize", "null"));
        assert!(!stock_midsize("kit_compact", "{}"));
    }

    #[test]
    fn binding_only_indexed_vertices_preserves_all_corners() {
        let mut p = crate::glb::Prim {
            material: 3,
            pos: (0..8).map(|i| [i as f32, 0., 0.]).collect(),
            nrm: (0..8).map(|i| [0., i as f32, 1.]).collect(),
            col: (0..8).map(|i| [0., 1., i as f32]).collect(),
            uv: (0..8).map(|i| [1., i as f32]).collect(),
            idx: vec![6, 4, 2, 4, 1, 2],
        };
        let corners = |p: &crate::glb::Prim| {
            p.idx
                .iter()
                .map(|&i| {
                    let j = i as usize;
                    (p.pos[j], p.nrm[j], p.col[j], p.uv[j])
                })
                .collect::<Vec<_>>()
        };
        let before = corners(&p);
        super::pack_primitive(&mut p);
        assert_eq!(p.pos.len(), 4);
        assert_eq!(corners(&p), before);
    }

    #[test]
    fn mirror_pad_stays_on_the_door_when_the_housing_has_its_own_group() {
        for side in ["L", "R"] {
            let names = [format!("mirror_{side}"), format!("mirror_base_F{side}")];
            let door = format!("door_F{side}");
            let mut groups = vec!["body".into(), door.clone()];
            let bind = |groups: &[String]| {
                visual_meshes(&names, groups, &Default::default(), &serde_json::json!({}))
            };
            assert_eq!(bind(&groups)[0].part, door);
            let housing = names[0].to_ascii_lowercase();
            groups.push(housing.clone());
            let bound = bind(&groups);
            assert_eq!(bound[0].part, housing);
            assert_eq!(bound[1].part, door);
        }
    }

    #[test]
    fn tyre_and_rim_ride_the_same_hub() {
        for c in ["FL", "FR", "RL", "RR"] {
            let names = ["wheel", "rim", "wheel_well"].map(|n| format!("{n}_{c}"));
            let m = visual_meshes(
                &names,
                &["body".into()],
                &Default::default(),
                &serde_json::json!({}),
            );
            assert_eq!(m[0].part, format!("wheel_{c}"));
            assert_eq!(m[1].part, m[0].part);
            assert_eq!(m[2].part, "body");
        }
    }

    #[test]
    fn lens_and_garnish_share_their_hosts() {
        let names = [
            "tail_lamp_l",
            "tail_lamp_l_lens",
            "trunk_outer_c",
            "trunk_outer_c_garnish",
            "bumper_cover_front_c",
            "bumper_cover_front_c_grille",
        ]
        .map(str::to_owned);
        let groups = ["body", "trunk", "bumper_F"].map(str::to_owned);
        let host = [
            (names[0].clone(), groups[0].clone()),
            (names[2].clone(), groups[1].clone()),
            (names[4].clone(), groups[2].clone()),
        ]
        .into();
        let looks = serde_json::json!({"tail_lamp_l":"paint","trunk_outer_c":"paint","bumper_cover_front_c":"paint"});
        let info = super::visual_meshes_with_inserts(&names, &groups, &host, &looks, true);
        for (pair, group) in info.chunks_exact(2).zip(groups) {
            assert_eq!(pair[1].part, group);
            assert_eq!(pair[1].look, "paint");
        }
    }

    #[test]
    fn trim_follows_its_carrier() {
        let names = [
            "bumper_cover_front_c",
            "bumper_cover_front_c_grille",
            "bumper_cover_front_c_grille_louvres",
            "headlamp_l",
            "headlamp_l_bezel",
            "headlamp_l_projector",
            "unrelated_grille",
        ]
        .map(str::to_owned);
        let groups = ["body", "bumper_F"].map(str::to_owned);
        let host = [
            (names[0].clone(), groups[1].clone()),
            (names[3].clone(), groups[1].clone()),
        ]
        .into();
        let looks = serde_json::json!({
            "bumper_cover_front_c":"paint","bumper_cover_front_c_grille":"trim",
            "bumper_cover_front_c_grille_louvres":"trim","headlamp_l":"paint",
            "headlamp_l_bezel":"trim","headlamp_l_projector":"trim",
        });
        let meshes = visual_meshes(&names, &groups, &host, &looks);
        let inserts = std::env::var("KIT_IMPACT_BIND").as_deref() == Ok("1");
        for i in [1, 2] {
            assert_eq!(meshes[i].part, if inserts { "bumper_F" } else { "body" });
            assert_eq!(meshes[i].look, if inserts { "paint" } else { "trim" });
        }
        for i in [4, 5] {
            assert_eq!(meshes[i].part, "bumper_F");
            assert_eq!(meshes[i].look, "paint");
        }
        assert_eq!(meshes[6].part, "body");
    }
}
