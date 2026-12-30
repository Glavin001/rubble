//! The hard points every part reads: where the axles, the sills, the pillars, the firewall
//! and the roof are. Body frame: x across (left +), y up from the ground, z forward.

use super::Sheet;
use crate::RigSpec;

/// A vehicle's layout (m).
#[derive(Clone, Debug)]
pub struct Layout {
    pub axle_f: f64,
    pub axle_r: f64,
    pub track: f64,
    pub tyre_r: f64,
    /// the wheel centres' height
    pub wheel_y: f64,
    /// the nose and the tail
    pub z_front: f64,
    pub z_rear: f64,
    /// the body's half width at the sills' outer faces
    pub half_width: f64,
    /// the sills' inner faces
    pub x_sill_in: f64,
    /// the floor pan's height and the sills' tops
    pub y_floor: f64,
    pub y_sill_top: f64,
    /// the belt line (the hinge pillar's top, the doors' waist)
    pub y_belt: f64,
    pub y_roof: f64,
    /// the firewall, the front door's front shut line, the B-pillar's middle, the rear
    /// door's rear shut line (the cabin's end)
    pub z_firewall: f64,
    pub z_hinge: f64,
    pub z_b: f64,
    pub z_cabin_rear: f64,
    /// the front and rear rails' centre lines across the car
    pub x_rail_f: f64,
    pub x_rail_r: f64,
}

impl Layout {
    pub fn wheelbase(&self) -> f64 {
        self.axle_f - self.axle_r
    }
    /// z of a station: 0 at the front axle, 1 at the rear (cars of different lengths compare
    /// by station).
    pub fn station(&self, s: f64) -> f64 {
        self.axle_f - s * self.wheelbase()
    }
    /// The layout of a design's own body, read from its rig spec and its members' sheets by
    /// name (`sill_l`, `firewall`, `hinge_pillar_l`, `b_pillar_l`, `roof_panel`,
    /// `front_rail_l`, `rear_rail_l`): until a design states its layout itself, its drawn
    /// body is the statement.
    pub fn from_design(spec: &RigSpec, base: &[Sheet]) -> Result<Layout, String> {
        let bx = |n: &str| base.iter().find(|s| s.name == n).map(Sheet::bbox).ok_or_else(|| format!("layout: the design has no `{n}`"));
        let (sill, fw, hinge, bp, roof) = (bx("sill_l")?, bx("firewall")?, bx("hinge_pillar_l")?, bx("b_pillar_l")?, bx("roof_panel")?);
        let (rf, rr) = (bx("front_rail_l")?, bx("rear_rail_l")?);
        Ok(Layout {
            axle_f: spec.axle_f,
            axle_r: spec.axle_r,
            track: spec.track,
            tyre_r: 0.5 * spec.tyre_d,
            wheel_y: spec.wheel_y,
            z_front: spec.z_front,
            z_rear: spec.z_rear,
            half_width: sill.1.x,
            x_sill_in: sill.0.x,
            y_floor: fw.0.y,
            y_sill_top: sill.1.y,
            y_belt: hinge.1.y,
            y_roof: roof.1.y,
            z_firewall: 0.5 * (fw.0.z + fw.1.z),
            z_hinge: hinge.1.z,
            z_b: 0.5 * (bp.0.z + bp.1.z),
            z_cabin_rear: sill.0.z,
            x_rail_f: 0.5 * (rf.0.x + rf.1.x),
            x_rail_r: 0.5 * (rr.0.x + rr.1.x),
        })
    }
}
