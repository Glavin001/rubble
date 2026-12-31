//! The convex types that cross to other languages as plain data (serde): a shape's
//! collision filter and a hull as the points it wraps. Part of `convex`.

use super::{ConvexHull, HullError};
use glam::Vec3;

/// A convex hull as it crosses to another language: the points it wraps. The hull is cooked
/// from them on the way in ([`ConvexHull::from_points`]: at most 64 vertices, and a point
/// inside the others is dropped), and its vertices are the points on the way out.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HullPoints {
    /// Local-frame points (m), at least four and not all in one plane.
    pub points: Vec<[f32; 3]>,
}

impl TryFrom<HullPoints> for ConvexHull {
    type Error = HullError;
    fn try_from(p: HullPoints) -> Result<Self, HullError> {
        let points: Vec<Vec3> = p.points.iter().map(|p| Vec3::from_array(*p)).collect();
        Self::from_points(&points)
    }
}

impl From<ConvexHull> for HullPoints {
    fn from(h: ConvexHull) -> Self {
        Self { points: h.vertices.iter().map(|v| v.to_array()).collect() }
    }
}

/// Per-collider collision filter, packed into `Collider::generation` (categories
/// and mask, 16 bits each; 0 = every category, collides with everything) and the
/// upper 16 bits of `Collider::material` (signed group: a shared positive group
/// always collides, a shared negative group never does, overriding categories).
/// Hosts enable the GPU test when any collider carries a filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct CollisionFilter {
    /// What this shape is (Box3D `categoryBits`).
    pub category_bits: u16,
    /// What it collides with (Box3D `maskBits`).
    pub mask_bits: u16,
    /// Box3D `groupIndex`: a shared positive group always collides, a shared negative
    /// group never does, overriding the bits.
    pub group_index: i16,
}

impl Default for CollisionFilter {
    fn default() -> Self {
        Self { category_bits: 0xFFFF, mask_bits: 0xFFFF, group_index: 0 }
    }
}

impl CollisionFilter {
    pub fn apply(self, c: &mut crate::Collider) {
        c.generation = if self.category_bits == 0xFFFF && self.mask_bits == 0xFFFF {
            0
        } else {
            self.category_bits as u32 | (self.mask_bits as u32) << 16
        };
        c.material = (c.material & 0xFFFF) | ((self.group_index as u16 as u32) << 16);
    }

    pub fn of(c: &crate::Collider) -> Self {
        let f = if c.generation == 0 { u32::MAX } else { c.generation };
        Self { category_bits: f as u16, mask_bits: (f >> 16) as u16, group_index: (c.material >> 16) as u16 as i16 }
    }

    /// Host mirror of the GPU test: true when the pair may collide.
    pub fn allows(a: &crate::Collider, b: &crate::Collider) -> bool {
        let (fa, fb) = (Self::of(a), Self::of(b));
        if fa.group_index != 0 && fa.group_index == fb.group_index {
            return fa.group_index > 0;
        }
        (fa.category_bits & fb.mask_bits) != 0 && (fb.category_bits & fa.mask_bits) != 0
    }

    /// True when [`Self::allows`] is false with every collider: no category, or no mask.
    pub fn collides_with_nothing(c: &crate::Collider) -> bool {
        let f = Self::of(c);
        f.group_index <= 0 && (f.category_bits == 0 || f.mask_bits == 0)
    }

    /// True when the collider carries any non-default filter.
    pub fn is_set(c: &crate::Collider) -> bool {
        c.generation != 0 || c.material >> 16 != 0
    }
}
