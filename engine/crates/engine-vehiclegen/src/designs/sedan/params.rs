//! The sedan's parameter ranges and their check.
use super::SedanParams;

/// Each numeric parameter's range (the one list `validate` and the web configurator's
/// sliders read). Lowering (`ride`) uses up the gap between the tyre and the wheel-well
/// liner (it grows with the tyre: 33.5 mm at every tyre size; keep 13.5).
pub const RANGES: &[(&str, f64, f64)] = &[
    ("wheelbase", 2.2, 3.4),
    ("front_overhang", 0.70, 1.30),
    ("rear_overhang", 0.75, 1.40),
    ("width", 1.55, 2.10),
    ("track", 1.35, 1.85),
    ("height", 1.20, 1.80),
    ("ride", -0.020, 0.20),
    ("tyre_d", 0.55, 0.85),
    ("tyre_w", 0.15, 0.35),
    ("rim_in", 13.0, 22.0),
    ("rim_w_in", 5.0, 11.0),
    ("metallic", 0.0, 1.0),
    ("roughness", 0.0, 1.0),
    ("hood_crown", 0.0, 0.09),
];

/// The rim styles the sedan family reads (anything else is the alloy).
pub const RIM_STYLES: &[&str] = &["alloy", "steel", "magnum"];

impl SedanParams {
    /// Ranges the design holds together in (each wheel arch keeps its
    /// undistorted zone, the cabin keeps its door lines in order).
    pub fn validate(&self) -> Result<(), String> {
        let chk = |name: &str, v: f64, lo: f64, hi: f64| {
            if v.is_finite() && v >= lo && v <= hi {
                Ok(())
            } else {
                Err(format!("{name} = {v} is outside {lo}..{hi}"))
            }
        };
        let v = |k: &str| match k {
            "wheelbase" => self.wheelbase,
            "front_overhang" => self.front_overhang,
            "rear_overhang" => self.rear_overhang,
            "width" => self.width,
            "track" => self.track,
            "height" => self.height,
            "ride" => self.ride,
            "tyre_d" => self.tyre_d,
            "tyre_w" => self.tyre_w,
            "rim_in" => self.rim_in,
            "rim_w_in" => self.rim_w_in,
            "metallic" => self.metallic,
            "hood_crown" => self.hood_crown,
            _ => self.roughness,
        };
        for &(k, lo, hi) in RANGES {
            chk(k, v(k), lo, hi)?;
        }
        if self.rim_in * 0.0254 > self.tyre_d - 0.12 {
            return Err(format!("rim {} in leaves no tyre sidewall on a {} m tyre", self.rim_in, self.tyre_d));
        }
        if self.track / 2.0 + self.tyre_w / 2.0 > self.width / 2.0 + 0.03 {
            return Err("the wheels stick out of the body: widen the body or narrow the track".into());
        }
        if self.track / 2.0 - self.tyre_w / 2.0 < 0.56 * self.width / 1.86 + 0.04 {
            return Err("the wheels hit the wheel wells: widen the track or narrow the tyres".into());
        }
        Ok(())
    }
}
