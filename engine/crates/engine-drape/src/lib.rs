//! A car's outer panels, for drawing it: sheets of real metal laid on a car of a few hundred nodes.
//!
//! A node-beam car has a node every 30 cm or so. A drawing that goes smoothly from one to the next
//! shrinks where they come together, which no sheet of steel does, and a crushed hood then looks like
//! a pillow. So each panel is a sheet of its own here, of the gauge and the metal of the real one, on
//! a [`Cage`] of cells about as large as the nodes are apart, which goes with the car:
//!
//! - **It keeps its length.** What a cell loses has to go into folds.
//! - **It bends as its metal does**: past what springs back it stays bent, so steel creases, and the
//!   plastic of a bumper cover bows and comes back.
//! - **Its folds are as long as those of its metal**, for it lies on its cell as if on springs
//!   that are as stiff as make them so, and they run across the way that it is pressed.
//! - **It tears** across the sides of cells that are drawn further than its metal goes, and what is on
//!   either side of a tear keeps the length that it had, so the tear gapes.
//! - **It lies against a wheel** that is driven into it, crushed or beside it, and never in it ([`Guard::Wheel`]).
//!
//! It goes one way: nothing here acts on the car, so the physics is the same to the bit with or
//! without it. It has no speed of its own either. It is where the least of its energy is, near where it
//! was a moment before, found by going over its points in turn (Chen and others 2024, "Vertex block
//! descent"). So it needs to be run only for frames that are drawn, and only where the car changes.
//!
//! No number is fitted to a picture. Where one is a choice of the method, it says so. It is the model of
//! `engine_crash_lab::paint::crumple`, which does this to finished recordings of the crash solver, on
//! a panel's own mesh, a frame at a time, and with tears.

mod build;
mod cage;
mod lay;
mod strain;
mod tear;
mod wheel;

use glam::{Mat3, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
pub use wheel::{Clear, Wheel};

/// What a panel is made of.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Metal {
    /// Young's modulus (Pa) and Poisson's ratio.
    pub e: f32,
    pub nu: f32,
    /// The stress that it yields at (Pa).
    pub yields: f32,
    pub thick: f32,
    /// How far it is drawn, kept from narrowing, before it necks (true strain); nothing if it never tears.
    pub necks: Option<f32>,
}

/// The cells that a panel goes with, by their corners.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cage {
    pub x: Vec<Vec3>,
    /// All facing the same way.
    pub t: Vec<[u32; 3]>,
}

/// A panel as it is built.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Panel {
    pub x: Vec<Vec3>,
    /// All facing the same way.
    pub t: Vec<[u32; 3]>,
    pub metal: Metal,
    pub cage: Cage,
    /// How far each point can go before it meets something of the car, the way it faces and the other (m).
    pub room: Vec<[f32; 2]>,
}

/// Something in the way, which panels do not go into.
#[derive(Clone, Copy, Debug)]
pub enum Guard {
    /// Everything on the side that `up` points away from, up to `at` along it.
    Ground {
        up: Vec3,
        at: f32,
    },
    Block {
        middle: Vec3,
        half: Vec3,
    },
    /// It may move from step to step. A sheet stays on the side of it that it came to it from.
    Wheel(Wheel),
}

/// Two triangles that meet at a side. Their turn is `by` times their points, which is a way as long
/// as the angle (Bergou and others 2006).
#[derive(Clone, Copy, Debug)]
struct Bend {
    /// The far corner of each, then the side.
    v: [u32; 4],
    t: [u32; 2],
    by: [f32; 4],
    stiff: f32,
    /// How far it can turn and still come back (rad).
    springs: f32,
    rest: f32,
    built: f32,
}

#[derive(Clone, Copy, Debug)]
struct Edge {
    v: [u32; 2],
    /// A triangle that has it.
    t: u32,
    /// How long it is to be, now that the car is as it is.
    long: f32,
    stiff: f32,
}

/// What is at each point: those of the point i are `is[from[i]..from[i + 1]]`.
#[derive(Clone, Debug, Default)]
struct Round {
    from: Vec<u32>,
    is: Vec<u32>,
}

/// How the car would have the panel lie: its points, and how each has turned since it was built.
#[derive(Clone, Debug, Default)]
struct Lie {
    x: Vec<Vec3>,
    turn: Vec<Mat3>,
}

/// Where a point is on the cage.
#[derive(Clone, Copy, Debug)]
struct Home {
    cell: u32,
    /// How near it is to each corner of that, and how much it goes with each; they add up to 1.
    place: [f32; 3],
    by: [f32; 3],
    /// How far it is off each corner, as that turns.
    off: [Vec3; 3],
}

/// A panel in use.
#[derive(Clone, Debug)]
pub struct Sheet {
    /// Where its points are.
    pub x: Vec<Vec3>,
    /// Its triangles, by the points that they have now.
    pub t: Vec<[u32; 3]>,
    /// The points that were not there when it was built, each by the one that it was torn off.
    pub torn: Vec<u32>,
    metal: Metal,
    /// How many points it was built with.
    built: usize,
    first: Vec<Vec3>,
    /// The way that each faces when built.
    up: Vec<Vec3>,
    edges: Vec<Edge>,
    bends: Vec<Bend>,
    /// The edges, the bends and the triangles at each point.
    round: [Round; 3],
    /// What holds each point to its cell (N/m).
    bed: Vec<f32>,
    room: Vec<[f32; 2]>,
    home: Vec<Home>,
    cage: Cage,
    /// The cell of each triangle, and how near to each corner of that its middle is.
    of: Vec<(u32, [f32; 3])>,
    /// The sides of the cage that have parted.
    parted: BTreeSet<[u32; 2]>,
    /// How far those can be drawn that a tear has come to (true strain).
    next: BTreeMap<[u32; 2], f32>,
    /// Where the cage's corners are, how each has turned since it was built, and how the panel lies on it.
    at: Vec<Vec3>,
    turned: Vec<Mat3>,
    lie: Lie,
    /// Where the wheels were when it was last laid, where each point that is by one of them was to lie as that sees it,
    /// and how far each may be from there (m).
    wheels: Vec<Wheel>,
    by: Vec<Vec3>,
    far: Vec<f32>,
    /// How long the sides of each cell were, and how each stood to its neighbours, when the sheet was last laid there.
    laid: (Vec<[f32; 3]>, Vec<f32>),
    /// The cells that share a side.
    beside: Vec<[u32; 2]>,
    /// The cells round each that tell how it is drawn, how much each counts, and what they tell.
    known: Vec<Vec<(u32, f32)>>,
    drawn: Vec<strain::Drawn>,
    /// Which points have been given the way that their folds are to run.
    set: Vec<bool>,
    /// How long half a wave of it is when it first buckles (m).
    half: f32,
}
