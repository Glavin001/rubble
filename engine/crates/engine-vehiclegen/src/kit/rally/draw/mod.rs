//! How the rally car is drawn. Each piece of the assembly as it is, the painted ones with their
//! livery, and what no solver needs to know of: lamps, wheels, engine, seats, crew. A mesh is called
//! after what it is fixed to (`hood_outer_c_...`), or as such things are called in every car of the
//! Kit (`wheel_FL`, `mirror_L`), and goes with it in a crash.

mod art;
mod bay;
mod cabin;
mod coach;
pub mod forms;
mod livery;
mod paint;
mod wheels;

pub use livery::{AMBER, IVORY, PINE};
pub use wheels::BRONZE;

use super::kin;
use super::shape::Body;
use super::skin::Skin;
use crate::export::RenderPart;
use crate::kit::asm::{Piece, Role};
use crate::kit::prim;
use crate::kit::shape::Tri;
use crate::kit::Material;
use crate::mesh::Mat;
use art::{Art, Rgb};

/// A car as it is drawn: its meshes, and how each of them is to be looked at.
pub struct Drawing {
    pub parts: Vec<RenderPart>,
    pub looks: Vec<(String, &'static str)>,
    /// What a glb has as its materials: under the colours, paint and cloth are white.
    pub materials: Vec<serde_json::Value>,
}

const SHELL: Rgb = [0.40, 0.40, 0.38];
const CAGE: Rgb = [0.60, 0.59, 0.55];
const FRAME: Rgb = [0.055, 0.058, 0.062];

/// The drawing of the rally car or of one of its sisters, by its name.
pub fn drawing(name: &str) -> Result<Drawing, String> {
    let kin = kin::of(name).ok_or_else(|| format!("{name} is no rally car"))?;
    // Drawn and painted as the hatch, and then put in shape.
    let mut art = Art::new(kin);
    super::build("{}")?.pieces.iter().for_each(|p| piece(&mut art, p));
    let s = Skin(Body::new());
    coach::add(&mut art, &s);
    wheels::add(&mut art);
    bay::add(&mut art);
    cabin::add(&mut art, &s);
    art.parts.retain(|_, p| !p.1.is_empty());
    art.shape();
    let looks = art.parts.iter().map(|(n, p)| (n.clone(), p.0)).collect();
    let mut materials = crate::export::material_json([1.0; 3], 0.0, 0.30);
    materials[Mat::InteriorFabric as usize]["pbrMetallicRoughness"]["baseColorFactor"] = serde_json::json!([1.0, 1.0, 1.0, 1.0]);
    Ok(Drawing { parts: art.render(), looks, materials })
}

fn piece(art: &mut Art, p: &Piece) {
    // What only has a mass stands for things drawn on their own, as do the wing's flat sheets.
    let own = ["trunk_wing_c", "splitter", "radiator", "intercooler", "headlamp"];
    let post = p.name.contains("_post");
    if p.role == Role::Block || own.iter().any(|n| p.name.starts_with(n)) && !post && p.name != "radiator_support" {
        return;
    }
    let mesh = p.drawn.as_ref().unwrap_or(&p.mesh);
    if p.outer {
        coach::paint(art, &p.name, mesh);
        return;
    }
    let round = |n: usize| tube(p, n);
    let (look, mat, rgb, mesh): (_, _, Rgb, Tri) = match p.name.as_str() {
        _ if p.material == Material::Glass => ("glass", Mat::Glass, [1.0; 3], mesh.clone()),
        n if n.starts_with("cage") => ("trim", Mat::Paint, CAGE, round(18)),
        n if n.starts_with("door_front_frame") => ("trim", Mat::Paint, livery::IVORY, mesh.clone()),
        n if n.starts_with("tail_lamp") => ("trim", Mat::TrimBlack, [1.0; 3], mesh.clone()),
        n if n.starts_with("strut_brace") => ("trim", Mat::Paint, livery::AMBER, round(18)),
        n if n.contains("beam_l") || n.contains("beam_r") => ("trim", Mat::Paint, FRAME, round(14)),
        n if n.starts_with("driveshaft") => ("trim", Mat::MetalBare, [0.8; 3], round(24)),
        n if n.starts_with("lump_subframe") || n.starts_with("bumper_beam") || n.starts_with("crash_can") || n.contains("_post") => ("trim", Mat::Paint, FRAME, mesh.clone()),
        n if n.starts_with("skid") => ("trim", Mat::LampEmissive, [0.45; 3], mesh.clone()),
        n if n.starts_with("arch") => ("trim", Mat::TrimBlack, [1.0; 3], mesh.clone()),
        n if n.contains("inner") || n.contains("bumper") => ("trim", Mat::Paint, SHELL, mesh.clone()),
        _ => ("trim", Mat::Paint, SHELL, mesh.clone()),
    };
    art.faces(&p.name, look, art::faces(&mesh, mat, rgb));
}

/// A tube's piece with its section as round as `n` sides make it.
fn tube(p: &Piece, n: usize) -> Tri {
    let Some(s) = &p.swept else { return p.mesh.clone() };
    let r = s.stations[0].ring.iter().map(|q| q[0].hypot(q[1])).fold(0.0, f64::max);
    let ring: Vec<[f64; 2]> = (0..n).map(|k| std::f64::consts::TAU * k as f64 / n as f64).map(|a| [r * a.cos(), r * a.sin()]).collect();
    let st: Vec<prim::Station> = s.stations.iter().map(|s| prim::Station { ring: ring.clone(), ..s.clone() }).collect();
    prim::sweep(&st, true).unwrap_or_else(|_| p.mesh.clone())
}
