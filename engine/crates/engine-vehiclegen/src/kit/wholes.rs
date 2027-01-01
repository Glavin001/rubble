//! Whole assemblies written with the kit ([`super::asm`]): each a function from its
//! parameters (JSON) to an [`Assembly`], with no design underneath.

use super::asm::{Assembly, Axle, Piece, Place, Role};
use super::{prim, JoinKind, Material};
use crate::structure::Grade;
use glam::DVec3;

pub struct Whole {
    pub name: &'static str,
    pub title: &'static str,
    /// parameters (a JSON object's text) to the assembly
    pub build: fn(&str) -> Result<Assembly, String>,
    /// what its parts hold and what comes off it in a crash. A shipped design must say ([`judged`])
    pub breakaway: Option<&'static super::loose::Breakaway>,
}

/// A ladder frame on two axles with a deck and a block on it: the least thing that is a
/// vehicle, and nothing like a car body. It is here to hold the core to its claim that an
/// assembly needs no design under it (the back end's test reduces it and parks it).
fn frame_cart(_params: &str) -> Result<Assembly, String> {
    let (half, y, z0, z1) = (0.42, 0.45, -1.5, 1.5);
    let steel = Material::Steel(Grade::Hsla);
    let mut a = Assembly::new("kit_frame");
    // a rail that kicks up over the rear axle, deeper in the middle than at its ends
    let path: Vec<DVec3> = (0..=24).map(|i| {
        let z = z0 + (z1 - z0) * f64::from(i) / 24.0;
        DVec3::new(half, y + 0.10 * (-((z + 1.0) / 0.35).powi(2)).exp(), z)
    }).collect();
    let st = prim::stations(&path, DVec3::X, |_, s| prim::rect(0.07, 0.10 + 0.06 * (std::f64::consts::PI * s).sin()));
    a.add(Piece::sheet("rail_l", Role::Body, steel, 2.5e-3, prim::sweep(&st, true)?));
    for (k, z) in [-1.45, -0.5, 0.5, 1.45].into_iter().enumerate() {
        let path: Vec<DVec3> = (0..=8).map(|i| DVec3::new((half - 0.035) * (f64::from(i) / 4.0 - 1.0), y, z)).collect();
        let st = prim::stations(&path, DVec3::Z, |_, _| prim::rect(0.06, 0.08));
        let name = format!("cross_{k}");
        a.add(Piece::sheet(&name, Role::Body, steel, 2.0e-3, prim::sweep(&st, true)?));
        a.weld("rail_l", &name);
    }
    // the deck: a panel over a grid, with a hole in it, lying on the rails between the axles
    let rows: Vec<Vec<Option<DVec3>>> = (0..=20)
        .map(|i| {
            (0..=16)
                .map(|j| {
                    let (x, z) = (half * (f64::from(j) / 8.0 - 1.0), -0.3 + 0.07 * f64::from(i));
                    (!(x.abs() < 0.12 && (z - 0.4).abs() < 0.15)).then_some(DVec3::new(x, y + 0.058, z))
                })
                .collect()
        })
        .collect();
    a.add(Piece::sheet("deck", Role::Body, Material::Steel(Grade::Mild), 1.2e-3, prim::grid(&rows)?).outer());
    a.weld("deck", "rail_l");
    a.add(Piece::block("load", 180.0, prim::cuboid(DVec3::new(-0.25, y + 0.07, 0.6), DVec3::new(0.25, y + 0.45, 1.1))));
    a.fasten("load", "deck", JoinKind::Bolt, Place::Points(vec![DVec3::new(0.25, y + 0.058, 0.6), DVec3::new(0.25, y + 0.058, 1.1)]));
    a.fasten("load", "deck", JoinKind::Bolt, Place::Points(vec![DVec3::new(-0.25, y + 0.058, 0.6), DVec3::new(-0.25, y + 0.058, 1.1)]));
    a.mirror_left();
    a.axles = vec![Axle::car(1.0, 1.3, 0.30), Axle::car(-1.0, 1.3, 0.30)];
    Ok(a)
}

pub static WHOLES: &[Whole] = &[
    Whole { name: "kit_frame", title: "Ladder frame cart (kit core's test)", build: frame_cart, breakaway: None },
    // any measured object from its fit file (local data; `{"fit": PATH}`)
    Whole { name: "kit_fit", title: "Built from a fit file", build: super::fitted::from_fit, breakaway: None },
    // the mid-size sedan: its fit, lumps and parameters committed in one file, built from source
    Whole { name: "kit_midsize", title: "Mid-size sedan (vehicle kit)", build: super::midsize::build, breakaway: Some(&super::midsize::BREAKAWAY) },
    // a rally car written as code alone: its shape, structure, cage and drawing
    Whole { name: super::rally::NAME, title: "Rally hatch (vehicle kit)", build: super::rally::build, breakaway: Some(&super::rally::loose::BREAKAWAY) },
    // and the cars made of it by a change of shape (`rally::kin`): not shipped to the pages
    Whole { name: "kit_rally_coupe", title: "Rally coupe (vehicle kit)", build: super::rally::coupe, breakaway: Some(&super::rally::loose::BREAKAWAY) },
    Whole { name: "kit_rally_estate", title: "Rally estate (vehicle kit)", build: super::rally::estate, breakaway: Some(&super::rally::loose::BREAKAWAY) },
    Whole { name: "kit_rally_raid", title: "Rally raid (vehicle kit)", build: super::rally::raid, breakaway: Some(&super::rally::loose::BREAKAWAY) },
];

/// Put a frozen design's drawn grids back: each side file maps the JSON pointer of the object
/// that held a `draw_grid` to the grid.
pub(super) fn with_draw_grids(p: &mut serde_json::Value, files: &[&str]) -> Result<(), String> {
    for (k, text) in files.iter().enumerate() {
        let grids: serde_json::Map<String, serde_json::Value> = serde_json::from_str(text).map_err(|e| format!("drawn grids {}: {e}", k + 1))?;
        for (ptr, g) in grids {
            let o = p.pointer_mut(&ptr).and_then(|o| o.as_object_mut()).ok_or_else(|| format!("drawn grids {}: no object at {ptr}", k + 1))?;
            o.insert("draw_grid".into(), g);
        }
    }
    Ok(())
}

/// The kit designs shipped as vehicles (built by the rigger and listed on the pages beside the
/// generated designs), in the order they are listed.
pub const SHIPPED: &[&str] = &["kit_midsize", "kit_rally"];

/// Whether the rules on what a car's parts hold and where they can bend (B16, N9, P3, P11) are judged on the design
/// `name`: on each that is shipped, whatever it says of itself, and on any other that says what its parts hold.
pub fn judged(name: &str) -> bool {
    SHIPPED.contains(&name) || whole(name).is_some_and(|w| w.breakaway.is_some())
}

pub fn whole(name: &str) -> Option<&'static Whole> {
    WHOLES.iter().find(|w| w.name == name)
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_whole_resolves() {
        for w in super::WHOLES.iter().filter(|w| w.name != "kit_fit") {
            let a = (w.build)("{}").unwrap_or_else(|e| panic!("{}: {e}", w.name));
            let r = a.resolve().unwrap_or_else(|e| panic!("{}: {e}", w.name));
            assert!(!r.joins.is_empty() && a.axles.len() >= 2, "{}", w.name);
        }
    }
}
