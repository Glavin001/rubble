//! What the World hands back from a read or a ray cast, and what a ray cast takes: plain
//! data, the same in every binding.

use crate::{BodyId, ShapeId, Transform};

/// A body's state read straight from the GPU ([`World::read_body_state`]).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BodyStateRead {
    pub transform: Transform,
    pub linear_velocity: [f32; 3],
    pub angular_velocity: [f32; 3],
    pub awake: bool,
}

/// A shape's triangle mesh in its body's frame ([`World::shape_mesh`]).
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ShapeMesh {
    pub vertices: Vec<[f32; 3]>,
    /// Counter-clockwise seen from outside.
    pub triangles: Vec<[u32; 3]>,
}

/// A ray hit ([`World::cast_ray_blocking`]).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RayResult {
    /// Null for a vehicle's or soft body's own colliders.
    pub shape: ShapeId,
    pub body: BodyId,
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub distance: f32,
}

/// A ray for [`World::cast_ray_blocking`]: it runs the full length of
/// `translation`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RayInput {
    pub origin: [f32; 3],
    /// Direction and length: the ray ends at `origin + translation`.
    pub translation: [f32; 3],
    /// A body the ray passes through (its own caster).
    #[serde(default)]
    pub ignore_body: Option<BodyId>,
}
