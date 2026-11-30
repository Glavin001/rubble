//! The body's skin fitted to its coverage rule (rulebook §12.ai).
//!
//! A converted body carries members inside its shell (floor supports, the tunnel, the rear
//! rails: 32-59 nodes 10-20 cm inside the outer surface on the five acceptance models,
//! §12.af) that the census's shells, whose members are their panels' crests, do not have. The
//! count band N2 was read off those shells, so on a converted body the inside members spend
//! the skin's nodes and the collision skin stands off the paint (C1, C9 fail).
//!
//! The fit: the body takes the fewest skin nodes past its count, in steps of [`STEP`] up to
//! [`MOST`], with which C1 and both C9 rows pass. Those nodes are surface nodes only
//! ([`super::budget::Budget::skin_most`]); N1 and N2 are judged on the count without them
//! ([`count_rules`]). Nothing is fitted when the rules pass as built, and when no count
//! passes all three the car is as built and the rules fail as before: the fit never trades
//! one failing rule for another.
//!
//! OFF by default (`FE_SKIN_FIT=1` turns it on; `FE_BODY_SKIN_EXTRA=n` sets the count by
//! hand): measured 2026-11-30, it takes the Yaris to no failed rule (8 nodes) and the Taurus
//! to B3 alone (44), and the 56 km/h wall then creates 260-350 J in one step on the Yaris in
//! four runs of four (15 J in one of four before) and 141 J on the Taurus (22 before). Created
//! energy is never traded (deciding-tradeoffs rule 1); the cause is the solver's self-contact
//! position step on stiffly held skin nodes (§12.ae), which this work may not change. With it
//! off, a car whose C1 or C9 fails says so in its report's substitutions.

use super::summary::Summary;
use super::reduce::{reduce_once, Options, Reduced};
use super::report::Rule;

/// The fit's step (a symmetric body's nodes come in pairs: two a side).
pub const STEP: usize = 4;
/// The most the fit adds: the inside members' count on the acceptance models (32-59, §12.af).
pub const MOST: usize = 60;

/// C1 and C9's rows that fail.
fn skin_fails(r: &Reduced) -> usize {
    r.report.rules.iter().filter(|x| (x.id == "C1" || x.id == "C9") && x.pass == Some(false)).count()
}

/// The reduction with the body's skin fitted (the module's doc).
pub fn fit(s: &Summary, o: &Options) -> Result<Reduced, String> {
    let mut first = reduce_once(s, o)?;
    if o.body_skin_extra != 0 || skin_fails(&first) == 0 {
        return Ok(first);
    }
    if !o.skin_fit {
        // the diagnosis beside the failing rule: what would meet it, and why it is not on
        first.report.substitutions.push("skin: C1 or C9 fails: the body's skin is short of nodes (inside members spend its share, rulebook 12.af). FE_SKIN_FIT=1 fits the fewest extra surface nodes that pass C1 and C9 (12.ai); off by default: the wall crash creates more energy a step with them".into());
        return Ok(first);
    }
    let mut extra = STEP;
    while extra <= MOST {
        let r = reduce_once(s, &Options { body_skin_extra: extra, ..o.clone() })?;
        if skin_fails(&r) == 0 {
            return Ok(r);
        }
        extra += STEP;
    }
    Ok(first)
}

/// N1 and the body's N2 judged without the fitted skin nodes: the bands count a shell, and the
/// fitted nodes stand for the inside members a converted body carries besides (§12.ai).
pub fn count_rules(rules: &mut [Rule], body: &str, extra: usize) {
    if extra == 0 {
        return;
    }
    for r in rules.iter_mut().filter(|r| r.id == "N1" || (r.id == "N2" && r.quantity.starts_with(body))) {
        let (Ok(c), Some((Ok(lo), Ok(hi)))) = (r.value.parse::<f64>(), r.band.split_once('-').map(|(a, b)| (a.parse::<f64>(), b.parse::<f64>()))) else { continue };
        let own = c - extra as f64;
        r.pass = Some(own >= lo && own <= hi);
        r.value = format!("{own} (and {extra} skin nodes fitted to C1, rulebook 12.ai: {c})");
    }
}
