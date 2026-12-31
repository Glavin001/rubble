//! Compression sensitivity for an unsupported plastic return. Contact
//! between the facing panels and their independent stops remains active.
//! A buckle in a clip is distinct from tensile pull-through or a crack
//! across the sheet. These are section estimates, not measured clip data.
use super::super::super::coarse::CoarseBeam;

pub(super) fn enabled() -> Result<bool, String> {
    match std::env::var("FE_COVER_TAB_FOLD").as_deref() {
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        Ok("1")
            if ["FE_FITTED_COVER", "FE_COVER_RELEASE"]
                .iter()
                .all(|v| std::env::var(v).as_deref() == Ok("1"))
                && std::env::var("FE_COVER_TAB").as_deref() == Ok("grip") =>
        {
            Ok(true)
        }
        _ => {
            Err("FE_COVER_TAB_FOLD expects 0 or 1 with fitted cover, release and grip tabs".into())
        }
    }
}

// A simply supported rectangular strip with one central plastic hinge
// folds under a transverse load 4 Mp/L, where Mp = sigma*w*t^2/4.
// Relative to tensile proof sigma*w*t this gives t/L. Use this as the
// folded return's force scale, not an axial Euler load. L is the tab's
// unsupported reach, never the length of the link to the carrier proxy.
// Scaling the already shared proof preserves load sharing across the fan.
fn folding_proof(proof: f64, thickness: f64, reach: f64) -> Result<f64, String> {
    if ![proof, thickness, reach]
        .iter()
        .all(|x| x.is_finite() && *x > 0.)
        || thickness >= reach
    {
        return Err("invalid folding tab section".into());
    }
    Ok(proof * (thickness / reach))
}

pub(super) fn apply(b: &mut CoarseBeam, thickness: f64, reach: f64) -> Result<(), String> {
    let proof = b.yield_n.ok_or("unrated tab")?;
    if b.tension_yield_n.is_some()
        || !b.break_at_expansion
        || !b.break_n.is_some_and(|f| f.is_finite() && f >= proof)
    {
        return Err("expected an unmodified two-way tab with tensile release".into());
    }
    b.yield_n = Some(folding_proof(proof, thickness, reach)?);
    b.tension_yield_n = Some(proof);
    Ok(())
}

#[test]
fn folded_section_respects_site_share_and_rejects_bad_dimensions() {
    let t = 0.00241;
    let l = 0.039;
    let full = 25e6 * 0.032 * t;
    let f = folding_proof(full, t, l).unwrap();
    assert!((f - 119.14).abs() < 0.1);
    assert!((f - 3. * folding_proof(full / 3., t, l).unwrap()).abs() < 1e-10);
    for bad in [0., t, f64::INFINITY, f64::NAN] {
        assert!(folding_proof(full, t, bad).is_err());
    }
}
