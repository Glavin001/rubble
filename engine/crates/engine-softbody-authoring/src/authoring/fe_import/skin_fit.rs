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
//! one failing rule for another. (12.aq: every part, not the body alone; when no count
//! passes, the nearest miss that fails nothing new is kept and said so.)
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

/// The fit's step for the body (a symmetric body's nodes come in pairs: two a side).
pub const STEP: usize = 4;
/// The most the fit adds to the body: the inside members' count on the acceptance models
/// (32-59, §12.af).
pub const MOST: usize = 60;
/// The fit's step for any other part (a pair, or two of a door's own), and the most it adds.
pub const PART_STEP: usize = 2;
pub const PART_MOST: usize = 8;
/// A part's last [`PATIENCE`] steps must lower its too-far surface by this share, or the part
/// takes no more.
pub const GAIN: f64 = 0.05;
pub const PATIENCE: usize = 3;
/// The rounds of the fit at most.
pub const ROUNDS: usize = 30;
/// A part grows in a round when it holds at least this share of the most any part holds of
/// the surface C1 finds too far from the skin (`PartSkin::far_m2`).
pub const GROW_SHARE: f64 = 0.25;

/// C1 and C9's rows that fail.
fn skin_fails(r: &Reduced) -> usize {
    r.report.rules.iter().filter(|x| (x.id == "C1" || x.id == "C9") && x.pass == Some(false)).count()
}

/// The parts to grow after reduction `r`, by their counts' own names (`PartBudget::src`): those
/// that hold the surface C1 judges too far ([`GROW_SHARE`]) and may still take nodes (the
/// body up to [`MOST`]; another part up to [`PART_MOST`] and never past the count its mass
/// allows at N5's least node mass: stiffness at 2 kHz is bought with node mass).
fn grow(r: &Reduced, body: &str, extra: &std::collections::BTreeMap<String, usize>, full: &std::collections::BTreeSet<String>) -> Vec<String> {
    let (skin, Some(budget)) = (&r.report.skin, r.report.budget.as_ref()) else { return Vec::new() };
    let mut far: std::collections::BTreeMap<String, f64> = Default::default();
    for p in &skin.parts {
        let Some(b) = budget.parts.iter().flatten().find(|b| b.group == p.part) else { continue };
        let have = extra.get(&b.src).copied().unwrap_or(0);
        if !full.contains(&b.src) && step(b, body, have).is_some() {
            *far.entry(b.src.clone()).or_default() += p.far_m2;
        }
    }
    let most = far.values().copied().fold(0.0, f64::max);
    far.into_iter().filter(|x| x.1 > 0.002 && x.1 >= GROW_SHARE * most).map(|x| x.0).collect()
}

/// The step a part may still take with `have` nodes fitted (None: no more): the body's, and a
/// part's with no count band (a frame, a pickup's bed: sheet metal as the body is), [`STEP`]
/// up to [`MOST`]; a closure's or a bumper's [`PART_STEP`] up to [`PART_MOST`]; never past
/// the count the part's mass allows at N5's least node mass (the body's own most apart), and
/// a last [`PART_STEP`] where a whole step no longer fits.
fn step(b: &super::budget::PartBudget, body: &str, have: usize) -> Option<usize> {
    let (st, most) = if b.src == body || b.band[1].is_infinite() { (STEP, MOST) } else { (PART_STEP, PART_MOST) };
    [st, PART_STEP].into_iter().find(|&s| have + s <= most && (b.src == body || (b.count + s) as f64 <= b.by_mass[1].max(b.band[0])))
}

/// The failed rules of `r` (id and quantity).
fn failed(r: &Reduced) -> std::collections::BTreeSet<String> {
    r.report.failed.iter().map(|f| f.split(':').next().unwrap_or("").to_string()).collect()
}

/// C1's value (m): the FE outer surface to the skin, p99.
fn c1(r: &Reduced) -> f64 {
    r.report.rules.iter().find(|x| x.id == "C1").and_then(|x| x.value.split_whitespace().next()?.parse().ok()).unwrap_or(f64::MAX)
}

/// The reduction with `extra` skin nodes a part.
fn with(s: &Summary, o: &Options, body: &str, extra: &std::collections::BTreeMap<String, usize>) -> Result<Reduced, String> {
    let parts: Vec<(String, usize)> = extra.iter().filter(|x| x.0 != body).map(|x| (x.0.clone(), *x.1)).collect();
    reduce_once(s, &Options { body_skin_extra: extra.get(body).copied().unwrap_or(0), part_skin_extra: parts, ..o.clone() })
}

/// The reduction with the skin fitted (the module's doc): round by round the parts that hold
/// the surface C1 finds too far from the skin take a step more surface nodes ([`grow`]), until
/// C1 and C9 pass. When no round passes, the car is as built: the fit never trades one failing
/// rule for another.
pub fn fit(s: &Summary, o: &Options) -> Result<Reduced, String> {
    if !o.hints.front_panels.is_empty() && o.skin_fit && o.body_skin_extra == 0 && o.part_skin_extra.is_empty() {
        // The skin solver measures the whole vehicle. Adding a lamp or fender
        // can otherwise remove nodes from unrelated panels (including the
        // opposite doors) when their combined coverage first reaches C1.
        // Keep the original carrier's fitted counts, then check the assembled
        // vehicle against every rule again with the panels attached.
        let mut frame = o.clone();
        frame.hints.front_panels.clear();
        let baseline = fit(s, &frame)?;
        let body = baseline.report.groups.iter().find(|g| g.kind == super::classify::Kind::Body)
            .ok_or("front panels need a body")?;
        let extra = baseline.report.budget.iter().flat_map(|b| b.parts.iter().flatten())
            .filter(|p| p.skin_extra > 0).map(|p| (p.src.clone(),p.skin_extra)).collect();
        return with(s, o, &body.name, &extra);
    }
    let mut first = reduce_once(s, o)?;
    if o.body_skin_extra != 0 || !o.part_skin_extra.is_empty() || skin_fails(&first) == 0 {
        return Ok(first);
    }
    if !o.skin_fit {
        // the diagnosis beside the failing rule: what would meet it, and why it is not on
        first.report.substitutions.push("skin: C1 or C9 fails: the skin is short of nodes (on a body, inside members spend its share, rulebook 12.af). FE_SKIN_FIT=1 fits the fewest extra surface nodes that pass C1 and C9 (12.ai, 12.aq)".into());
        return Ok(first);
    }
    let body = first.report.groups.iter().find(|g| g.kind == super::classify::Kind::Body).map_or(String::new(), |g| g.name.clone());
    let mut extra: std::collections::BTreeMap<String, usize> = Default::default();
    let mut last = None;
    let base = failed(&first);
    let mut best = None;
    // parts that could not take a step more (the reduction failed: a cover's nodes ran out of
    // mass to take): they stay as they were
    let mut full: std::collections::BTreeSet<String> = Default::default();
    // parts of a round that failed together, tried again one at a time
    let mut alone: Vec<String> = Vec::new();
    // each part's too-far surface before its last step: a part whose step did not lower it
    // by [`GAIN`] over [`PATIENCE`] steps takes no more (more nodes do not reach what is left; they shorten its edges)
    let mut was: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
    let debug = std::env::var("FE_SKIN_DEBUG").is_ok() || std::env::var("FE_FIT_DEBUG").is_ok();
    for _ in 0..ROUNDS {
        let now = last.as_ref().unwrap_or(&first);
        if debug {
            let c1 = now.report.rules.iter().find(|x| x.id == "C1").map_or(String::new(), |x| x.value.clone());
            eprintln!("skin fit: C1 {c1}; too far (m2): {:?}", now.report.skin.parts.iter().filter(|p| p.far_m2 > 0.002).map(|p| (p.part.clone(), (p.far_m2 * 1e3).round() / 1e3)).collect::<Vec<_>>());
        }
        let far_of = |name: &String| -> f64 {
            let b = now.report.budget.as_ref();
            now.report.skin.parts.iter().filter(|p| b.is_some_and(|b| b.parts.iter().flatten().any(|x| x.group == p.part && x.src == *name))).map(|p| p.far_m2).sum()
        };
        for (name, h) in &was {
            // (over its last [`PATIENCE`] steps: one step may go to a place that closes nothing yet)
            // the body and a part with no count band are exempt: their too-far surface does not
            // fall step by step (the Taurus's body: 0.165 m2, 0.265 at 12 more nodes, none at 44;
            // the Silverado's bed: 0.15 from 8 to 20, 0.055 at 28), and they have their own most
            let shell = *name == body || now.report.budget.as_ref().is_some_and(|b| b.parts.iter().flatten().any(|p| p.src == *name && p.band[1].is_infinite()));
            if h.len() < PATIENCE || shell || full.contains(name) {
                continue;
            }
            let before = h[h.len() - PATIENCE];
            if far_of(name) > (1.0 - GAIN) * before {
                if debug {
                    eprintln!("skin fit: {name} takes no more ({before:.3} -> {:.3} m2)", far_of(name));
                }
                full.insert(name.clone());
            }
        }
        let g = match alone.pop() {
            Some(p) => vec![p],
            None => grow(now, &body, &extra, &full),
        };
        for n in &g {
            was.entry(n.clone()).or_default().push(far_of(n));
        }
        if g.is_empty() {
            break;
        }
        let before = extra.clone();
        for name in &g {
            let b = now.report.budget.as_ref().and_then(|b| b.parts.iter().flatten().find(|p| p.src == *name));
            let have = extra.get(name).copied().unwrap_or(0);
            *extra.entry(name.clone()).or_default() += b.and_then(|b| step(b, &body, have)).unwrap_or(PART_STEP);
        }
        if debug {
            eprintln!("skin fit: {extra:?}");
        }
        let r = match with(s, o, &body, &extra) {
            Ok(r) => r,
            Err(e) => {
                if debug {
                    eprintln!("skin fit: {g:?} not grown: {e}");
                }
                extra = before;
                for n in &g {
                    was.entry(n.clone()).or_default().pop();
                }
                if g.len() == 1 {
                    full.extend(g);
                } else {
                    alone = g;
                }
                continue;
            }
        };
        if skin_fails(&r) == 0 {
            return Ok(r);
        }
        // a round that fails a rule the car did not fail as built is undone: the body's step
        // when the body grew (its skin's edges fall under C9's band: the Silverado's cab at 8
        // more nodes), else every part's of the round; what is undone takes no more
        if !failed(&r).is_subset(&base) {
            let undo: Vec<String> = if g.contains(&body) { vec![body.clone()] } else { g.clone() };
            if debug {
                eprintln!("skin fit: {undo:?} undone: failing now and not as built: {:?}", failed(&r).difference(&base).collect::<Vec<_>>());
            }
            for n in &undo {
                extra.insert(n.clone(), before.get(n).copied().unwrap_or(0));
                was.entry(n.clone()).or_default().pop();
            }
            full.extend(undo);
            continue;
        }
        // the nearest miss: no rule failing that did not fail as built, and C1 lower
        if c1(&r) < best.as_ref().map_or(c1(&first), |b: &(std::collections::BTreeMap<String, usize>, f64)| b.1) {
            best = Some((extra.clone(), c1(&r)));
        }
        last = Some(r);
    }
    // no round passes: the nearest miss when there is one (C1 nearer its band, nothing else
    // failing that did not fail as built), else the car as built
    let Some((e, _)) = best else { return Ok(first) };
    let mut r = with(s, o, &body, &e)?;
    r.report.substitutions.push(format!("skin: C1 or C9 still fails with the skin fitted ({e:?} surface nodes past the parts' counts): the nearest miss is kept (C1 {:.3} m against {:.3} as built)", c1(&r), c1(&first)));
    Ok(r)
}

/// N1 and each fitted part's N2 or N3 judged without the fitted skin nodes (`fitted`: part and
/// count): the bands count a shell and its panels, and the fitted nodes stand for what a
/// converted part carries besides (§12.ai).
pub fn count_rules(rules: &mut [Rule], fitted: &[(String, usize)]) {
    count_without(rules, fitted, "skin nodes fitted to C1, rulebook 12.ai");
}

/// N1 and each named part's N2 or N3 judged without `apart` of its nodes, which `why` says what they are. A count
/// that another call has taken nodes from already is taken from again.
pub fn count_without(rules: &mut [Rule], apart: &[(String, usize)], why: &str) {
    let all: usize = apart.iter().map(|x| x.1).sum();
    for r in rules.iter_mut() {
        let extra = if r.id == "N1" {
            all
        } else if r.id == "N2" || r.id == "N3" {
            apart.iter().find(|f| r.quantity == format!("{} nodes", f.0)).map_or(0, |f| f.1)
        } else {
            0
        };
        if extra == 0 {
            continue;
        }
        let (first, rest) = r.value.split_once(" (").map_or((r.value.clone(), None), |(a, b)| (a.to_string(), b.strip_suffix(')').map(str::to_string)));
        let (Ok(c), Some((Ok(lo), Ok(hi)))) = (first.parse::<f64>(), r.band.split_once('-').map(|(a, b)| (a.parse::<f64>(), b.parse::<f64>()))) else { continue };
        let own = c - extra as f64;
        r.pass = Some(own >= lo && own <= hi);
        r.value = match rest {
            Some(rest) => format!("{own} (and {extra} {why}, {rest})"),
            None => format!("{own} (and {extra} {why}: {c})"),
        };
    }
}
