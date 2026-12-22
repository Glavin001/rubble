use glam::DVec3;

pub(super) struct Sheet {
    pub(super) strip_m: f64,
    pub(super) yield_n_per_m: f64,
}

/// P3 is a hardware ceiling. A fender tab in series with the bolt can
/// yield first. Use the tensile section supported by the panel side of the
/// patch (one Y13 strip per distinct pickup, at most two). Do not count
/// carrier directions as extra metal or apply compression buckling here.
/// Retain P3's proof-to-break ratio. The inferred ligament width is an
/// estimate until tab geometry and pull-out data are available.
pub(super) fn bolt_limit(sheet: &Sheet, ends: &[DVec3]) -> f64 {
    let width = super::super::bumper::release::patch_width(sheet.strip_m, ends);
    (width * sheet.yield_n_per_m / 0.8).min(12000.)
}

#[test]
fn tab_strength_counts_sheet_span_and_never_exceeds_hardware() {
    let a = DVec3::ZERO;
    let b = DVec3::X;
    let mut sheet = Sheet {
        strip_m: 0.015,
        yield_n_per_m: 240e3,
    };
    assert_eq!(bolt_limit(&sheet, &[a, a, a]), 4500.);
    assert_eq!(bolt_limit(&sheet, &[a, b, a, b]), 9000.);
    sheet.yield_n_per_m *= 2.;
    assert_eq!(bolt_limit(&sheet, &[a, b]), 12000.);
}
