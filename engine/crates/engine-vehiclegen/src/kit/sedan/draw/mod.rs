//! How the sedan is drawn: each piece of the assembly as it is, and what no solver needs to know of: lamps,
//! wheels, engine, seats, dash. A mesh is called after what it is fixed to, or as such things are called in
//! every car of the Kit (`wheel_FL`, `mirror_L`), and goes with it in a crash.

mod bay;
mod cabin;
mod coach;
mod wheels;

use super::shape::Body;
use super::skin::Skin;
use crate::kit::asm::{Assembly, Piece, Role};
use crate::kit::written::art::{self, tube, Art, Drawing, Rgb};
use crate::kit::written::patch::hem;
use crate::kit::Material;
use crate::mesh::Mat;

/// What it is painted: a deep red.
pub const RED: Rgb = [0.400, 0.014, 0.018];
/// The same where a part is not polished: under the lids, behind the panels.
const SHELL: Rgb = [0.230, 0.012, 0.014];
const FRAME: Rgb = [0.045, 0.047, 0.050];
pub const INK: Rgb = [0.012, 0.013, 0.014];
/// A material's own colour.
pub const BLACK: Rgb = [1.0; 3];
pub const BRIGHT: Rgb = [0.60; 3];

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
    let mut materials = crate::export::material_json([1.0; 3], 0.0, 0.25);
    materials[Mat::InteriorFabric as usize]["pbrMetallicRoughness"]["baseColorFactor"] = serde_json::json!([1.0, 1.0, 1.0, 1.0]);
    Drawing { parts: art.render(), looks, materials }
}

fn piece(art: &mut Art, p: &Piece) {
    // What only has a mass stands for things drawn on their own.
    let n = p.name.as_str();
    if p.role == Role::Block || n == "lump_battery" || n == "radiator" {
        return;
    }
    let mesh = p.drawn.as_ref().unwrap_or(&p.mesh).clone();
    if p.outer {
        // The sill's cover is plain plastic, as is the foot of the bumpers.
        let mut f = art::faces(&mesh, Mat::Paint, RED);
        for field in coach::dark(n) {
            f = field.paint(f);
        }
        art.faces(n, "paint", f);
        return;
    }
    // A wheel's house is seen from below, where the solvers need no second side.
    let mesh = if ["arch", "apron", "strut_tower", "rear_strut"].iter().any(|s| n.starts_with(s)) { hem(&mesh, 0.002) } else { mesh };
    let starts = |of: &[&str]| of.iter().any(|s| n.starts_with(s));
    let (look, mat, rgb, mesh) = match () {
        () if p.material == Material::Glass => ("glass", Mat::Glass, BLACK, mesh),
        // (the frames round the windows are black, and so is what shows through the lamps and the arches)
        () if starts(&["door_front_frame", "door_rear_frame", "headlamp", "tail_lamp", "arch", "undertray"]) => ("trim", Mat::TrimBlack, BLACK, mesh),
        () if starts(&["parcel_shelf", "tunnel_c"]) => ("trim", Mat::InteriorFabric, [0.030, 0.030, 0.033], mesh),
        // What the cabin is lined with.
        () if starts(&["b_pillar", "c_post", "roof_rail", "header", "roof_bow", "shelf", "seat_brace", "hinge_pillar"]) => ("trim", Mat::InteriorFabric, [0.130, 0.122, 0.110], mesh),
        () if starts(&["dash_beam"]) => ("trim", Mat::Paint, FRAME, tube(p, 14)),
        () if starts(&["lump_subframe", "bumper_beam", "crash_can", "subframe_leg", "radiator_support"]) => ("trim", Mat::Paint, FRAME, mesh),
        () => ("trim", Mat::Paint, SHELL, mesh),
    };
    art.faces(n, look, art::faces(&mesh, mat, rgb));
}
