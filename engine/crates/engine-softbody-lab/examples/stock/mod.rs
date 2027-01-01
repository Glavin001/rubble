//! CPU demos bind the same JBeam, GLB and packed weights as the web build.
use engine_softbody::{desc::SoftVehicleDesc, explicit_beams::ExplicitBeams, jbeam};
use engine_softbody_authoring::{
    authoring::{fe_import::kit_car, rig, skin::ShowcaseVisual},
    crash_templates, flexmesh, flexskin, glb,
};

pub struct Loaded {
    pub desc: SoftVehicleDesc,
    pub glb: glb::Glb,
    files: Vec<(String, Vec<u8>)>,
}

/// `KIT_CORNER_RIG`: an export of `kit_midsize` to read instead of building it. `KIT_EXPORTS`: a folder of exports
/// of any design (`vehicle_gen_rig DESIGN --out DIR/DESIGN_new`).
pub fn load(design: &str) -> Result<Loaded, String> {
    let all = || Some(std::path::Path::new(&std::env::var_os("KIT_EXPORTS")?).join(format!("{design}_new")).into_os_string());
    let cache = std::env::var_os("KIT_CORNER_RIG").filter(|_| design == "kit_midsize").or_else(all);
    let files = if let Some(root) = cache {
        let dir = std::path::PathBuf::from(root);
        let read = |p: &str| std::fs::read(dir.join(p)).map_err(|e| format!("{p}: {e}"));
        let list: Vec<String> =
            serde_json::from_slice(&read("files.json")?).map_err(|e| e.to_string())?;
        let pc = format!("{design}/{design}.pc");
        if !list
            .iter()
            .filter(|f| f.ends_with(".pc"))
            .map(String::as_str)
            .eq([pc.as_str()])
        {
            return Err(format!("expected only {pc}"));
        }
        let config: serde_json::Value =
            serde_json::from_slice(&read(&pc)?).map_err(|e| e.to_string())?;
        if config["model"] != design
            || config["mainPartName"] != design
            || config["parts"][format!("{design}_body")] != format!("{design}_body")
        {
            return Err("wrong stock kit identity".into());
        }
        for ext in ["glb", "rskin"] {
            if list
                .iter()
                .find(|p| p.ends_with(&format!(".{ext}")) && !p.ends_with(&format!(".lite.{ext}")))
                != Some(&format!("{design}/{design}.{ext}"))
            {
                return Err(format!("missing or mismatched {ext}"));
            }
        }
        list.into_iter()
            .map(|n| read(&n).map(|bytes| (n, bytes)))
            .collect::<Result<Vec<_>, _>>()?
    } else if engine_vehiclegen::kit::wholes::SHIPPED.contains(&design) {
        let dir = std::env::temp_dir().join(format!("rubble-demo-{}", std::process::id()));
        std::fs::create_dir(&dir).map_err(|e| e.to_string())?;
        let build = kit_car::build(design, "{}", &dir);
        let _ = std::fs::remove_dir_all(dir);
        build?.files
    } else {
        rig::mod_files(&rig::rig_vehicle(design, None, None)?)
    };
    let desc = crash_templates::template_from_files(design, &files)?.desc;
    let glb = glb::read(asset(&files, ".glb")?)?;
    eprintln!(
        "Loaded {design} ({} nodes, {} authored beams before assembly)",
        desc.nodes.len(),
        desc.beams.len()
    );
    Ok(Loaded { desc, glb, files })
}

fn asset<'a>(files: &'a [(String, Vec<u8>)], suffix: &str) -> Result<&'a [u8], String> {
    files
        .iter()
        .find(|(p, _)| p.ends_with(suffix) && !p.ends_with(&format!(".lite{suffix}")))
        .map(|(_, b)| b.as_slice())
        .ok_or_else(|| format!("missing {suffix}"))
}

pub fn visual(
    l: &Loaded,
    desc: &SoftVehicleDesc,
    sim: &ExplicitBeams,
) -> Result<ShowcaseVisual, String> {
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    let parts: Vec<_> = l
        .files
        .iter()
        .filter(|(p, _)| p.ends_with(".jbeam"))
        .map(|(p, b)| (p.as_str(), text(b)))
        .collect();
    let refs: Vec<_> = parts.iter().map(|(p, b)| (*p, b.as_str())).collect();
    let pc = text(asset(&l.files, ".pc")?);
    let rows = |k| jbeam::assembled_rows(&refs, Some(&pc), k);
    let meshes: Vec<_> = l
        .glb
        .meshes
        .iter()
        .map(|m| flexskin::glb_mesh(&l.glb, m))
        .collect();
    let skin = flexskin::SkinBytes::parse(asset(&l.files, ".rskin")?)?;
    let materials = l
        .files
        .iter()
        .filter(|(p, _)| p.ends_with("materials.json"))
        .flat_map(|(_, b)| flexmesh::read_materials(&text(b)))
        .collect();
    let (v, report) = flexmesh::jbeam_visual_skin(
        &rows("flexbodies")?,
        &rows("props")?,
        desc,
        sim,
        &meshes,
        &materials,
        glb::paint_of(&l.glb).unwrap_or([0.016, 0.195, 0.46]),
        Some(flexskin::SkinRef::Bytes(&skin)),
    )?;
    if !report.missing.is_empty() || report.unbound != 0 {
        return Err(format!(
            "incomplete flexbody: {:?}, {} unbound",
            report.missing, report.unbound
        ));
    }
    Ok(v)
}
