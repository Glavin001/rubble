//! One stock export and loader across the native lab, probes and benchmarks.
//! From engine/ run `cargo run --release -p engine-softbody-lab --example
//! vehicle_gen_rig -- kit_midsize --out out/gen/kit_midsize_new` first.
use anyhow::{ensure, Context, Result};
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, JbeamWheels};
use std::path::{Path, PathBuf};

pub const STOCK: &str = "kit_midsize";
pub const STOCK_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../out/gen/kit_midsize_new");
pub const STOCK_PC: &str = "kit_midsize/kit_midsize.pc";

/// Modal stages the stock export in a read-only volume.
pub fn stock_dir() -> Result<String> {
    match std::env::var("SEDAN") {
        Ok(path) => Ok(path),
        Err(std::env::VarError::NotPresent) => Ok(STOCK_DIR.into()),
        Err(e) => Err(e).context("invalid SEDAN path"),
    }
}

pub struct Export {
    pub dir: PathBuf,
    pub list: Vec<String>,
    pub pc: Option<String>,
    files: Vec<(String, String)>,
    stock: bool,
}

impl Export {
    /// Explicit folders remain available for other designs. The stock alias and
    /// canonical export folder must contain a complete stock assembly.
    pub fn open(name: &str, pc: Option<&str>) -> Result<Self> {
        if name == STOCK {
            Self::midsize(&stock_dir()?, pc)
        } else if Path::new(name).ends_with("kit_midsize_new") || pc == Some(STOCK_PC) {
            Self::midsize(name, pc)
        } else {
            Self::read(name, pc, false)
        }
    }

    /// Keep the identity check when a probe overrides just the path.
    pub fn midsize(dir: &str, pc: Option<&str>) -> Result<Self> {
        Self::read(dir, Some(pc.unwrap_or(STOCK_PC)), true)
            .with_context(|| format!("expected {STOCK} at {dir}, generate it with vehicle_gen_rig -- kit_midsize --out {dir}"))
    }

    fn read(dir: &str, pc: Option<&str>, stock: bool) -> Result<Self> {
        let dir = PathBuf::from(dir);
        let read = |name: &str| {
            let path = dir.join(name);
            std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))
        };
        let list: Vec<String> = serde_json::from_str(&read("files.json")?)?;
        let configs: Vec<_> = list
            .iter()
            .map(String::as_str)
            .filter(|n| n.ends_with(".pc"))
            .collect();
        if stock {
            ensure!(
                configs.as_slice() == [pc.unwrap()],
                "requested {pc:?}, expected one matching kit_midsize configuration, found {configs:?}"
            );
        }
        let selected = match pc {
            Some(path) => Some(path),
            None => match configs.as_slice() {
                [] => None,
                [only] => Some(*only),
                _ => anyhow::bail!("ambiguous configurations in {}: {configs:?}", dir.display()),
            },
        };
        let pc = selected.map(read).transpose()?;
        let mut files = Vec::new();
        for name in list.iter().filter(|n| n.ends_with(".jbeam")) {
            files.push((name.clone(), read(name)?));
        }
        let export = Self {
            dir,
            list,
            pc,
            files,
            stock,
        };
        if stock {
            validate_stock(&export.refs(), export.pc.as_deref().unwrap())?;
        }
        Ok(export)
    }

    /// Imported pressure-wheel controls keep their own wheels. Stock matches the lab.
    pub fn showcase_vehicle(
        &self,
        settings: ExplicitBeamsSettings,
    ) -> Result<(ExplicitBeams, Vec<String>)> {
        if self.stock {
            self.vehicle(settings)
        } else {
            rubble::showcase_scene::jbeam_vehicle(&self.refs(), self.pc.as_deref(), settings)
        }
    }

    pub fn refs(&self) -> Vec<(&str, &str)> {
        self.files
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect()
    }

    pub fn desc(&self) -> Result<engine_softbody::SoftVehicleDesc> {
        engine_softbody::jbeam::load_jbeam(&self.refs(), self.pc.as_deref())
            .map_err(anyhow::Error::msg)
    }

    pub fn vehicle(&self, settings: ExplicitBeamsSettings) -> Result<(ExplicitBeams, Vec<String>)> {
        let (sim, notes) =
            rubble::showcase_scene::jbeam_from_desc(&self.desc()?, settings, JbeamWheels::Raycast)?;
        if self.stock {
            ensure!(
                sim.drive.is_some() && !sim.triangles.is_empty(),
                "kit_midsize needs a drive and contact faces"
            );
        }
        Ok((sim, notes))
    }
}

// The JBeam reader can pick a different main part or skip missing files.
// Require both the requested design and the assembly it actually selected.
fn validate_stock(files: &[(&str, &str)], pc: &str) -> Result<()> {
    let cfg: serde_json::Value = serde_json::from_str(pc)?;
    ensure!(
        cfg["mainPartName"] == STOCK
            && cfg["model"] == STOCK
            && cfg["parts"]["kit_midsize_body"] == "kit_midsize_body",
        "wrong kit_midsize configuration"
    );
    let parts =
        engine_softbody::jbeam::assembled_parts(files, Some(pc)).map_err(anyhow::Error::msg)?;
    ensure!(
        parts.iter().any(|(name, ty)| name == STOCK && ty == "main"),
        "wrong assembled kit_midsize main part"
    );
    for (slot, part) in cfg["parts"].as_object().unwrap() {
        ensure!(
            parts.iter().any(|(name, ty)| part == name && ty == slot),
            "missing kit_midsize part {part} in {slot}"
        );
    }
    Ok(())
}

pub fn stock(settings: ExplicitBeamsSettings) -> Result<ExplicitBeams> {
    Ok(Export::open(STOCK, None)?.vehicle(settings)?.0)
}

pub fn lab_settings() -> ExplicitBeamsSettings {
    ExplicitBeamsSettings {
        fast_inv_sqrt: true,
        drag: true,
        turbulence: true,
        ..Default::default()
    }
}

pub fn legacy_sedan(settings: ExplicitBeamsSettings) -> Result<ExplicitBeams> {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/explicit-beams-acceptance/vehicles/rubble_sedan_ror.truck"
    ))?;
    ExplicitBeams::from_truck(&text, glam::Vec3::ZERO, glam::Vec3::ZERO, settings)
        .map_err(anyhow::Error::msg)
}

/// A dangling flag must never launch the default car by accident.
pub fn car_arg() -> String {
    let mut args = std::env::args();
    if args.any(|a| a == "--car") {
        return args
            .next()
            .filter(|a| !a.is_empty() && !a.starts_with("--"))
            .expect("--car requires a design or path");
    }
    STOCK.to_string()
}

/// Identical vehicle selection for the crash-town frame probe, dump and benchmark.
/// Keep the old procedural, .truck and imported controls only by explicit selection.
pub fn crash_town_vehicle() -> Result<ExplicitBeams> {
    use engine_softbody::procedural::{car_truck, CarParams};
    use glam::Vec3;
    let name = std::env::var("EV_CAR").ok();
    let etk = std::env::var("EV_ETK").ok();
    let page = std::env::var("EV_PAGE").as_deref() == Ok("1");
    let raycast = std::env::var("EV_RAYCAST").as_deref() == Ok("1");
    ensure!(
        [name.is_some(), etk.is_some(), page, raycast]
            .into_iter()
            .filter(|v| *v)
            .count()
            <= 1,
        "choose one EV_CAR, EV_ETK, EV_PAGE=1 or EV_RAYCAST=1"
    );
    if let Some(spec) = etk {
        let (dir, pc) = spec.split_once(':').unwrap_or_else(|| {
            let default = if spec == STOCK || Path::new(&spec).ends_with("kit_midsize_new") {
                STOCK_PC
            } else {
                "etkk/kc6.pc"
            };
            (&spec, default)
        });
        let export = Export::open(dir, Some(pc))?;
        // fleet.sh also uses this explicit folder syntax for the stock car.
        let (sim, _) = export.showcase_vehicle(lab_settings())?;
        eprintln!(
            "EV_ETK: {} nodes, {} beams, {} triangles",
            sim.nodes.len(),
            sim.beams.len(),
            sim.triangles.len()
        );
        return Ok(sim);
    }
    if page || raycast {
        let text = car_truck(&CarParams {
            minimass: 10.0,
            ..CarParams::sedan()
        });
        if page {
            return ExplicitBeams::from_truck(&text, Vec3::ZERO, Vec3::ZERO, lab_settings())
                .map_err(anyhow::Error::msg);
        }
        return Ok(ExplicitBeams::from_truck_raycast(
            &text,
            None,
            Vec3::ZERO,
            0.0,
            Vec3::ZERO,
            ExplicitBeamsSettings::default(),
        )
        .map_err(anyhow::Error::msg)?
        .0);
    }
    match name.as_deref().unwrap_or(STOCK) {
        STOCK => stock(lab_settings()),
        "sedan" => legacy_sedan(ExplicitBeamsSettings::default()),
        other => anyhow::bail!("unknown EV_CAR {other} (kit_midsize or sedan)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_substituted_parts() {
        let pc = serde_json::json!({"mainPartName": STOCK,"model":STOCK,"parts":{"kit_midsize_body":"kit_midsize_body"}});
        for key in ["model", "mainPartName"] {
            let mut wrong = pc.clone();
            wrong[key] = "sedan".into();
            assert!(validate_stock(&[], &wrong.to_string())
                .unwrap_err()
                .to_string()
                .contains("configuration"));
        }
        let mut wrong = pc.clone();
        wrong["parts"]["kit_midsize_body"] = "sedan_body".into();
        assert!(validate_stock(&[], &wrong.to_string())
            .unwrap_err()
            .to_string()
            .contains("configuration"));
        let main = [("main.jbeam", r#"{"kit_midsize":{"slotType":"main"}}"#)];
        assert!(validate_stock(&main, &pc.to_string())
            .unwrap_err()
            .to_string()
            .contains("missing kit_midsize part"));
    }

    #[test]
    #[ignore = "requires engine/out/gen/kit_midsize_new"]
    fn stock_matches_explicit_folder() -> Result<()> {
        let alias = stock(lab_settings())?;
        let explicit = Export::midsize(&stock_dir()?, Some(STOCK_PC))?
            .vehicle(lab_settings())?
            .0;
        assert_eq!(alias.nodes.len(), explicit.nodes.len());
        assert_eq!(alias.beams.len(), explicit.beams.len());
        for (a, b) in alias.nodes.iter().zip(&explicit.nodes) {
            assert_eq!((a.pos, a.mass), (b.pos, b.mass));
        }
        for (a, b) in alias.beams.iter().zip(&explicit.beams) {
            assert_eq!((a.a, a.b), (b.a, b.b));
        }
        assert!(Export::open(STOCK, Some("etkk/kc6.pc")).is_err());
        Ok(())
    }
}
