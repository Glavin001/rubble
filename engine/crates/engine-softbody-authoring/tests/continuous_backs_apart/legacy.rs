//! The older generated vehicle used body-node (not tyre and contact
//! surface) clearance. Retain its regression cases without sharing its
//! launch assumptions with the stock Vehicle Kit scene.
use super::*;

#[path = "historical_launch.rs"]
mod launch;

fn generated(kmh: f32, offset: f32) -> ExplicitBeamsWorld {
    let (a, b) = launch::generated(kmh, offset);
    world(a, b, true)
}

#[test]
fn generated_head_on() {
    reverse_check(100., 0., generated(100., 0.));
}

#[test]
fn generated_offset() {
    reverse_check(60., 0.9, generated(60., 0.9));
}

/// Pressed together at walking power. This car's paint is up to 55 mm outside its nodes, so the
/// node gap `withdrawal::run` asks for cannot tell touching paint from bumpers sunk into each other.
#[test]
fn pressed_paint_holds_and_releases() {
    withdrawal::paint_holds(generated(0., 0.));
}

/// The same with strict contact.
#[test]
fn strict_pressed_paint_holds_and_releases() {
    let mut w = generated(0., 0.);
    w.continuous.as_mut().unwrap().require_deformable = true;
    withdrawal::paint_holds(w);
}

/// Strict contact, the second car 2 mm further over. A bumper bar left through its own cover,
/// ended up behind the other car's panel, and the two cars drove off as one.
#[test]
fn strict_offset() {
    let mut w = generated(60., 0.902);
    w.continuous.as_mut().unwrap().require_deformable = true;
    reverse_check(60., 0.902, w);
}
