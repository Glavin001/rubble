//! The rulebook's gate on a reduced car: every band rule in `reduce_report.json` is met, or
//! the conversion fails naming each rule, its value and its band. Rules without a pass band
//! ("reported") are not judged. A model's hints file may waive a named rule with a stated
//! physical reason (`{"waive": [{"rule": "N9", "quantity": "body", "reason": "..."}]}`);
//! nothing else may. The waivers used are recorded in the report.

use super::report::Rule;
use serde::{Deserialize, Serialize};

/// One waiver: the rule's id, optionally a piece of its quantity (which part), and why.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Waiver {
    pub rule: String,
    #[serde(default)]
    pub quantity: String,
    /// The nodes or parts it waives (rulebook §12.t): when given, it covers the rule only
    /// while every node or part the failing row names is one of these (the row's count equal
    /// to its list), so a waiver of one node's B3 never waives a B3 elsewhere on the model.
    #[serde(default)]
    pub at: Vec<String>,
    pub reason: String,
}

/// The names a failing row lists: `N (a, b, c)` gives N and [a, b, c]; None when it lists none.
pub fn named(value: &str) -> Option<(usize, Vec<String>)> {
    let open = value.rfind('(')?;
    let close = value[open..].find(')')? + open;
    let n: usize = value[..open].trim().rsplit(|c: char| !c.is_ascii_digit()).next()?.parse().ok()?;
    let names: Vec<String> = value[open + 1..close].split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
    Some((n, names))
}

impl Waiver {
    pub fn covers(&self, r: &Rule) -> bool {
        if r.id != self.rule || !r.quantity.contains(&self.quantity) {
            return false;
        }
        if self.at.is_empty() {
            return true;
        }
        match named(&r.value) {
            Some((n, names)) => n == names.len() && !names.is_empty() && names.iter().all(|x| self.at.contains(x)),
            None => false,
        }
    }
}

/// The failed band rules no waiver covers, and the waivers that covered one.
pub fn judge(rules: &[Rule], waivers: &[Waiver]) -> Result<(Vec<Rule>, Vec<(Rule, String)>), String> {
    for w in waivers {
        if w.reason.trim().len() < 20 {
            return Err(format!("hints: the waiver of {} `{}` states no reason (a physical reason, in words)", w.rule, w.quantity));
        }
    }
    let (mut failed, mut waived) = (Vec::new(), Vec::new());
    for r in rules.iter().filter(|r| r.pass == Some(false)) {
        match waivers.iter().find(|w| w.covers(r)) {
            Some(w) => waived.push((r.clone(), w.reason.clone())),
            None => failed.push(r.clone()),
        }
    }
    Ok((failed, waived))
}

/// Err naming every failed band rule no waiver covers.
pub fn gate(rules: &[Rule], waivers: &[Waiver]) -> Result<(), String> {
    let (failed, _) = judge(rules, waivers)?;
    if failed.is_empty() {
        return Ok(());
    }
    let lines: Vec<String> = failed.iter().map(|r| format!("{} {}: {} (band {})", r.id, r.quantity, r.value, r.band)).collect();
    Err(format!("{} rulebook band rules not met:\n  {}", failed.len(), lines.join("\n  ")))
}
