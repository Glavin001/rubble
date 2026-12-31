//! Which beams a torn collision triangle counts for the next contact pass, as the kernels see
//! it (`explicit_beams_triangles.slang`'s `triangleDead`: a beam's break mark set and not
//! pending). The kernel marks a beam that breaks under its own load pending (`s1.w = 1`) until
//! the next beam update, and marks the members of a break group set off this pass at their
//! update when they come after the group's master in beam order (`groupDrops`), else at the
//! next. Continuous contact's CPU surface (`explicit_contact::dat`) reads the same.

use super::ExplicitBeams;

/// The beam pass's record of how its beams broke ([`ExplicitBeams::torn`]).
#[derive(Clone, Debug, Default)]
pub struct Torn {
    /// Per beam: torn for the next contact pass (empty before the first beam pass).
    pub now: Vec<bool>,
    base: Vec<bool>,
    cascaded: Vec<u32>,
    /// The beam the pass is at (a break group's master when it sets the group off).
    pub(crate) at: u32,
}

impl Torn {
    pub(crate) fn begin(&mut self, beams: &[super::Beam]) {
        self.base.clear();
        self.base.extend(beams.iter().map(|b| b.broken));
        self.cascaded.clear();
        self.cascaded.resize(beams.len(), u32::MAX);
        self.at = u32::MAX;
    }

    /// Beam `k` broken by a break group set off at the pass's current beam.
    pub(crate) fn cascaded(&mut self, k: usize) {
        if let Some(c) = self.cascaded.get_mut(k) {
            *c = self.at;
        }
    }

    pub(crate) fn end(&mut self) {
        self.now = (0..self.base.len()).map(|k| self.base[k] || (self.cascaded[k] != u32::MAX && k as u32 > self.cascaded[k])).collect();
    }
}

impl ExplicitBeams {
    /// Release a group from a material-point joint evaluated between steps.
    /// Its original normal arms now carry topology only. Never let a test
    /// replace or bypass a live axial spring, even in a mixed group.
    pub fn release_tab_group(&mut self, group: i32) -> Result<(), String> {
        let mut active = false;
        if group <= 0 {
            return Err("Expected a positive tab group".into());
        }
        // A positive secondary membership can also initiate a cascade.
        // A tab must have exclusive control of its positive members.
        // Negative memberships and arbitrary passive followers are valid.
        if self.beam_ext.iter().any(|ext| ext.extra_groups.contains(&group)) {
            return Err("Tab shares an active secondary group".into());
        }
        for b in self.beams.iter().filter(|b| b.group == group) {
            if b.kind != super::ExplicitKind::JbeamPlain || b.k != 0. || b.c != 0. {
                return Err("Only material-point arms can release this group".into());
            }
            active |= !b.broken;
        }
        if active {
            self.cascade(group);
            Ok(())
        } else {
            Err("Missing or previously released tab".into())
        }
    }

    /// Set off break group `g` (> 0): every member is broken (spec §8, §17).
    pub(crate) fn cascade(&mut self, g: i32) {
        self.groups_now.push(g as u32);
        for (k, other) in self.beams.iter_mut().enumerate() {
            if other.group.abs() == g {
                if !other.broken {
                    self.torn.cascaded(k);
                }
                other.broken = true;
            }
        }
        if !self.ext_of.is_empty() {
            self.cascade_ext(g);
        }
    }

    /// Triangles whose listed beams are broken die (spec §18); at the start of the
    /// beam pass.
    pub(crate) fn triangle_breaks(&mut self) {
        use crate::explicit_jbeam_ext::NO_BEAM;
        let mut prior = None;
        for t in 0..self.tri_breaks.len() {
            if self.tri_dead[t] {
                continue;
            }
            if self.tri_breaks[t]
                .iter()
                .any(|&j| j != NO_BEAM && self.beams[j as usize].broken) {
                if self.torn_skin.is_some() && prior.is_none() {
                    prior = Some(self.before_tear());
                }
                self.tri_dead[t] = true;
            }
        }
        if let Some(state) = prior {
            self.after_tear(state);
        }
    }

    /// Whether collision triangle `t` is torn for the contact pass, as the kernels see it.
    pub fn tri_torn(&self, t: usize) -> bool {
        self.tri_dead.get(t).copied().unwrap_or(false)
            || self.tri_breaks.get(t).is_some_and(|l| l.iter().any(|&j| j != crate::explicit_jbeam_ext::NO_BEAM && self.torn.now.get(j as usize).copied().unwrap_or(false)))
    }

    /// The sides of torn collision triangle `t` whose own beam still holds, as node pairs: strips
    /// of its sheet. A tear parts the metal where a beam broke; the rest is still there.
    pub fn torn_strips(&self, t: usize) -> impl Iterator<Item = [u32; 2]> + '_ {
        use crate::explicit_jbeam_ext::NO_BEAM;
        let broken = |j: u32| self.torn.now.get(j as usize).copied().unwrap_or(self.beams[j as usize].broken);
        let (n, l) = (self.triangles[t].nodes, self.tri_breaks.get(t).copied().unwrap_or([NO_BEAM; 4]));
        (0..3).filter(move |&k| l[k] != NO_BEAM && !broken(l[k])).map(move |k| [n[k], n[(k + 1) % 3]])
    }
}
