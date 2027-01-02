//! How the rally car is drawn. Each piece of the assembly as it is, the painted ones with their
//! livery, and what no solver needs to know of: lamps, wheels, engine, seats, crew. A mesh is called
//! after what it is fixed to (`hood_outer_c_...`), or as such things are called in every car of the
//! Kit (`wheel_FL`, `mirror_L`), and goes with it in a crash.

mod bay;
mod cabin;
mod coach;
mod livery;
mod wheels;

use super::shape::Body;
use super::skin::Skin;
use crate::kit::asm::{Assembly, Piece, Role};
use crate::kit::shape::Tri;
use crate::kit::Material;
use crate::mesh::Mat;
use crate::kit::written::art::{self, tube, Art, Drawing, Rgb};

const SHELL: Rgb = [0.40, 0.40, 0.38];
const CAGE: Rgb = [0.60, 0.59, 0.55];
const FRAME: Rgb = [0.055, 0.058, 0.062];

pub fn drawing(a: &Assembly) -> Drawing {
    let mut art = Art::default();
    a.pieces.iter().for_each(|p| piece(&mut art, p));
    let s = Skin(Body::new());
    coach::add(&mut art, &s);
    wheels::add(&mut art);
    bay::add(&mut art);
    cabin::add(&mut art, &s);
    art.parts.retain(|_, p| !p.1.is_empty());
    let looks = art.parts.iter().map(|(n, p)| (n.clone(), p.0)).collect();
    let mut materials = crate::export::material_json([1.0; 3], 0.0, 0.30);
    materials[Mat::InteriorFabric as usize]["pbrMetallicRoughness"]["baseColorFactor"] = serde_json::json!([1.0, 1.0, 1.0, 1.0]);
    Drawing { parts: art.render(), looks, materials }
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
