//! A body on a ladder frame (rulebook 12.ao): the two placement faults found on the 2007
//! Silverado, each on points of our own (no real model's data).
//!
//! - The frame's count holds every seed: its mounts come first, and when they spend the count
//!   the rails' stations are left out (no chord along the rail: Y1, Y5). The count grows by
//!   what was left out, on a frame only.
//! - A surface node's mirror image stands on its part's own surface: where the part has none
//!   on that side (a door welded into one side of the cab only) it moves to the nearest of it,
//!   or is not placed.
//!
//! `cargo test --release -p engine-softbody-authoring --test fe_import_frame`

use engine_softbody_authoring::authoring::fe_import::classify::Kind;
use engine_softbody_authoring::authoring::fe_import::draft::Draft;
use engine_softbody_authoring::authoring::fe_import::nodes::Cands;
use engine_softbody_authoring::authoring::fe_import::seed_takes::{frame_short, seed_takes};
use engine_softbody_authoring::authoring::fe_import::skin_nodes::{image, IMAGE_OFF};
use engine_softbody_authoring::authoring::fe_import::summary::Grid;
use glam::DVec3;

/// Two rails 4 m long at x = +-0.5, y = 0.4, a point every 5 cm.
fn rails() -> Cands {
    let pts: Vec<DVec3> = (0..=80).flat_map(|k| [0.5, -0.5].map(|x| DVec3::new(x, 0.4, -0.05 * k as f64))).collect();
    let w = vec![1.0; pts.len()];
    Cands { grid: Grid::new(pts, 0.05), w }
}

#[test]
fn a_frames_count_grows_by_the_seeds_its_mounts_left_out() {
    let c = rails();
    // four mount sites first, then the rail's stations every 0.5 m between them
    let mounts = [-0.25, -1.25, -2.25, -3.25].map(|z| DVec3::new(0.5, 0.4, z));
    let stations = [-0.75, -1.75, -2.75, -3.75, -0.0, -4.0].map(|z| DVec3::new(0.5, 0.4, z));
    let seeds: Vec<DVec3> = mounts.iter().chain(&stations).copied().collect();
    // every seed stands with room for all: 10 seeds, each with its image
    assert_eq!(seed_takes(&c, &seeds, 1000, true).iter().sum::<usize>(), 20);
    // a structure of 8 units holds the mounts only: the stations are left out
    let taken = seed_takes(&c, &seeds, 8, true);
    assert_eq!(taken[..4], [2, 2, 2, 2]);
    assert!(taken[4..].iter().all(|&u| u == 0), "the stations are cut by the count: {taken:?}");
    // the frame's count grows by exactly what was left out
    assert_eq!(frame_short(Kind::Frame, &c, &seeds, 8, true), Some(12));
    assert_eq!(frame_short(Kind::Frame, &c, &seeds, 20, true), None, "nothing left out, nothing added");
    // a unibody's count is its band's (N2): never grown
    assert_eq!(frame_short(Kind::Body, &c, &seeds, 8, true), None);
    // a seed within a beam's least length of one placed is the same node, not a shortage
    let twice: Vec<DVec3> = mounts.iter().chain(&mounts).copied().collect();
    assert_eq!(frame_short(Kind::Frame, &c, &twice, 8, true), None);
}

#[test]
fn a_surface_nodes_image_stands_on_its_parts_own_surface() {
    // the part's left side: a panel at x = 0.9 from z = -1 to -3; its right side stops at
    // z = -1.9 (the rest is another part's, a door)
    let left: Vec<DVec3> = (0..=40).map(|k| DVec3::new(0.9, 1.0, -1.0 - 0.05 * k as f64)).collect();
    let right: Vec<DVec3> = (0..=18).map(|k| DVec3::new(-0.9, 1.0, -1.0 - 0.05 * k as f64)).collect();
    let all: Vec<DVec3> = left.iter().chain(&right).copied().collect();
    let (fe, own) = (Grid::new(all.clone(), 0.05), Grid::new(all, 0.05));
    let mut d = Draft::default();
    // on the surface both sides have: the image is the mirror
    let q = DVec3::new(-0.9, 1.0, -1.5);
    assert_eq!(image(&d, 0, Some(&fe), &own, q), Some(q));
    // within N6's 5 cm of it: still the mirror
    let q = DVec3::new(-0.9, 1.0, -1.9 - 0.8 * IMAGE_OFF);
    assert_eq!(image(&d, 0, Some(&fe), &own, q), Some(q));
    // 0.12 m past the right side's end: onto the nearest of the part's own surface
    let q = DVec3::new(-0.9, 1.0, -2.02);
    assert_eq!(image(&d, 0, Some(&fe), &own, q), Some(DVec3::new(-0.9, 1.0, -1.9)));
    // unless a node of the part stands there already (nearer than a beam's least length)
    d.node(0, "b0r".into(), DVec3::new(-0.9, 1.0, -1.88), true);
    assert_eq!(image(&d, 0, Some(&fe), &own, q), None);
    // no surface of the part within reach: the image stands for nothing
    assert_eq!(image(&d, 0, Some(&fe), &own, DVec3::new(-0.9, 1.0, -2.6)), None);
    // a part with no FE points of its own to judge by keeps its mirror
    assert_eq!(image(&d, 0, None, &own, DVec3::new(-0.9, 1.0, -2.6)), Some(DVec3::new(-0.9, 1.0, -2.6)));
}
