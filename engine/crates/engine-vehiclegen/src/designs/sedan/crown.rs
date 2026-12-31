//! The hood's crown (`SedanParams::hood_crown`; lessons §30.6).
//!
//! The design's own hood is nearly flat: 12 mm of crown on 1.4 m, under 1 % of its length.
//! The converted production cars' hoods carry 46 to 62 mm (4 to 6 %), and in a frontal crash
//! they bow upward and fold where a flat hood shortens in its own plane (the back-end
//! sedan's 56 km/h wall: its surface 18 % shorter and level; theirs 9 to 15 % shorter, their
//! middles 74 to 187 mm off their chords). 0 leaves the shipped hood exactly as it was.
use crate::curves::Pchip;

/// The cowl and the nose's tip along the car (reference metres): the crown's span.
const SPAN: (f64, f64) = (0.88, 2.45);

/// How far key `k`'s height is raised at reference `z`: keys 7 to 9 (the hood's own lines
/// inside its shut line, key 6) by a parabola from the cowl to the nose, `crown` at its
/// middle on the centre line, fading with the square of the way out to the shut line.
/// `px` is the key's own across table, `shut` key 6's.
pub(super) fn rise(k: usize, crown: f64, px: Pchip, shut: Pchip) -> impl Fn(f64) -> f64 + Clone {
    move |z: f64| {
        if crown <= 0.0 || !(7..=9).contains(&k) {
            return 0.0;
        }
        let s = ((z - SPAN.0) / (SPAN.1 - SPAN.0)).clamp(0.0, 1.0);
        crown * 4.0 * s * (1.0 - s) * (1.0 - (px.eval(z) / shut.eval(z)).powi(2)).max(0.0)
    }
}
