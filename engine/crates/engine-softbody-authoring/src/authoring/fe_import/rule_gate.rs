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
    pub reason: String,
}

impl Waiver {
    pub fn covers(&self, r: &Rule) -> bool {
        r.id == self.rule && r.quantity.contains(&self.quantity)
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
