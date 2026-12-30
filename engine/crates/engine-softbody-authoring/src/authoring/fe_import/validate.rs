//! A coarse car's checks on load ([`CoarseCar::validate`]): each a clear error naming
//! what is wrong. Unknown keys are serde's (`deny_unknown_fields`).

use super::coarse::*;
use std::collections::{HashMap, HashSet};

/// Shortest beam (m): shorter is a zero-length beam.
pub const MIN_BEAM: f64 = 1e-3;
/// A wheel's centre is its hub nodes' midpoint within this (m).
pub const CENTER_TOL: f64 = 0.01;
/// Wheels within this of the frontmost axle along +Z are the front axle (m; the solver's
/// rule for the wheels it steers when the files name none, `pack.rs`).
pub const FRONT_AXLE_TOL: f64 = 0.3;

/// A name the files can carry: ASCII letters, digits and `_`, a letter first, and not the
/// exporter's own prefix (`gen2`), which the emitter renames.
pub fn ok_name(s: &str) -> bool {
    s.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !s.contains("gen2")
}

fn finite(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn positive(what: &str, x: f64) -> Result<(), String> {
    if x.is_finite() && x > 0.0 {
        Ok(())
    } else {
        Err(format!("{what}: {x} is not a positive number"))
    }
}

impl CoarseCar {
    /// Every rule of the format (see the module docs); the first broken one as an error.
    pub fn validate(&self) -> Result<(), String> {
        if self.format != FORMAT {
            return Err(format!(
                "format {} (this emitter reads format {FORMAT})",
                self.format
            ));
        }
        if !ok_name(&self.name) || self.name.chars().any(|c| c.is_ascii_uppercase()) {
            return Err(format!(
                "name `{}`: lowercase letters, digits and `_`, a letter first, without `gen2`",
                self.name
            ));
        }
        let parts = self.check_parts()?;
        let nodes = self.check_nodes(&parts)?;
        self.check_beams(&parts, &nodes)?;
        self.check_tris(&parts, &nodes)?;
        self.check_wheels(&nodes)?;
        for (what, n) in [
            ("refs.ref", &self.refs.origin),
            ("refs.back", &self.refs.back),
            ("refs.left", &self.refs.left),
            ("refs.up", &self.refs.up),
        ] {
            if !nodes.contains_key(n.as_str()) {
                return Err(format!("{what}: no node `{n}`"));
            }
        }
        let mut gauges = HashSet::new();
        for g in &self.gauges {
            if !gauges.insert(g.name.as_str()) {
                return Err(format!("gauge `{}` twice", g.name));
            }
            for n in [&g.a, &g.b] {
                if !nodes.contains_key(n.as_str()) {
                    return Err(format!("gauge `{}`: no node `{n}`", g.name));
                }
            }
            if g.a == g.b {
                return Err(format!("gauge `{}`: both ends are `{}`", g.name, g.a));
            }
        }
        positive("expect.total_mass", self.expect.total_mass)?;
        if let Some(a) = self.tri_aero {
            if !finite(&a) || a[0] < 0.0 {
                return Err(format!(
                    "tri_aero {a:?}: dragCoef must be a number of at least 0"
                ));
            }
        }
        if let Some(v) = &self.visual {
            for m in &v.meshes {
                if !parts.contains_key(m.part.as_str()) {
                    return Err(format!("visual mesh `{}`: no part `{}`", m.mesh, m.part));
                }
            }
        }
        Ok(())
    }

    fn check_parts(&self) -> Result<HashMap<&str, &CoarsePart>, String> {
        let mut parts = HashMap::new();
        if self.parts.is_empty() {
            return Err("no parts".into());
        }
        for p in &self.parts {
            if !ok_name(&p.name) {
                return Err(format!(
                    "part `{}`: letters, digits and `_`, a letter first, without `gen2`",
                    p.name
                ));
            }
            if parts.insert(p.name.as_str(), p).is_some() {
                return Err(format!("part `{}` twice", p.name));
            }
            if let Some(g) = &p.self_group {
                if !ok_name(g) {
                    return Err(format!(
                        "part `{}`: self_group `{g}`: letters, digits and `_`",
                        p.name
                    ));
                }
            }
        }
        Ok(parts)
    }

    fn check_nodes(
        &self,
        parts: &HashMap<&str, &CoarsePart>,
    ) -> Result<HashMap<&str, usize>, String> {
        let mut nodes = HashMap::new();
        if self.nodes.is_empty() {
            return Err("no nodes".into());
        }
        for (i, n) in self.nodes.iter().enumerate() {
            if !ok_name(&n.name) {
                return Err(format!(
                    "node {i} `{}`: letters, digits and `_`, a letter first, without `gen2`",
                    n.name
                ));
            }
            if nodes.insert(n.name.as_str(), i).is_some() {
                return Err(format!("node `{}` twice", n.name));
            }
            if !parts.contains_key(n.part.as_str()) {
                return Err(format!("node `{}`: no part `{}`", n.name, n.part));
            }
            if !finite(&n.pos) {
                return Err(format!(
                    "node `{}`: position {:?} is not finite",
                    n.name, n.pos
                ));
            }
            positive(&format!("node `{}` mass", n.name), n.mass)?;
        }
        Ok(nodes)
    }

    fn check_beams(
        &self,
        parts: &HashMap<&str, &CoarsePart>,
        nodes: &HashMap<&str, usize>,
    ) -> Result<(), String> {
        check_sheet_sites(&self.beams)?;
        let mut pairs: HashMap<(usize, usize), usize> = HashMap::new();
        for (j, b) in self.beams.iter().enumerate() {
            let what = format!("beam {j} ({}-{})", b.a, b.b);
            let (Some(&a), Some(&c)) = (nodes.get(b.a.as_str()), nodes.get(b.b.as_str())) else {
                let missing = if nodes.contains_key(b.a.as_str()) {
                    &b.b
                } else {
                    &b.a
                };
                return Err(format!("{what}: no node `{missing}`"));
            };
            if !parts.contains_key(b.part.as_str()) {
                return Err(format!("{what}: no part `{}`", b.part));
            }
            let (pa, pc) = (self.nodes[a].pos, self.nodes[c].pos);
            let len = ((pa[0] - pc[0]).powi(2) + (pa[1] - pc[1]).powi(2) + (pa[2] - pc[2]).powi(2))
                .sqrt();
            if a == c || len < MIN_BEAM {
                return Err(format!("{what}: zero length ({len:.4} m)"));
            }
            if let Some(k) = pairs.insert((a.min(c), a.max(c)), j) {
                return Err(format!("{what}: the same pair as beam {k}"));
            }
            if let Some(t) = b.tension_yield_n {
                positive(&format!("{what} tension_yield_n"), t)?;
                if b.kind != BeamKind::Normal || b.yield_n.is_none() {
                    return Err(format!("{what}: tension yield needs a rated normal beam"));
                }
            }
            for (key, v) in [("yield_n", b.yield_n), ("break_n", b.break_n), ("k", b.k)] {
                if let Some(x) = v {
                    positive(&format!("{what} {key}"), x)?;
                }
            }
            for (key, v) in [
                ("deform_limit", b.deform_limit),
                ("deform_limit_expansion", b.deform_limit_expansion),
            ] {
                if let Some(x) = v {
                    if !(x.is_finite() && x > 0.0) {
                        return Err(format!(
                            "{what} {key}: {x} is not a positive share of its length"
                        ));
                    }
                }
            }
            if b.break_at_expansion
                && (b.kind != BeamKind::Normal || b.yield_n.is_none() || b.deform_limit_expansion.is_none())
            {
                return Err(format!("{what}: plastic rupture requires a yielding normal beam with an expansion limit"));
            }
            if let Some(x) = b.deform_limit {
                if x >= 1.0 {
                    return Err(format!(
                        "{what} deform_limit: {x} (a share of its length under 1)"
                    ));
                }
            }
            if let BeamKind::Bounded { travel, limit_k } = &b.kind {
                if !(travel.is_finite() && *travel > 0.0 && *travel < 1.0) {
                    return Err(format!("{what}: bounded travel {travel} (a share of its length, over 0 and under 1)"));
                }
                if let Some(k) = limit_k {
                    positive(&format!("{what} limit_k"), *k)?;
                }
            }
            for g in [
                &b.break_group,
                &b.deform_group.as_ref().map(|d| d.name.clone()),
            ]
            .into_iter()
            .flatten()
            {
                if !ok_name(g) {
                    return Err(format!("{what}: group `{g}`: letters, digits and `_`"));
                }
            }
            if let Some(d) = &b.deform_group {
                if !(d.trigger_ratio.is_finite() && d.trigger_ratio >= 0.0) {
                    return Err(format!(
                        "{what}: deform group trigger ratio {}",
                        d.trigger_ratio
                    ));
                }
            }
        }
        Ok(())
    }

    fn check_tris(
        &self,
        parts: &HashMap<&str, &CoarsePart>,
        nodes: &HashMap<&str, usize>,
    ) -> Result<(), String> {
        let mut seen = HashSet::new();
        for (t, tri) in self.triangles.iter().enumerate() {
            let what = format!("triangle {t} ({})", tri.nodes.join(","));
            let mut ids = [0usize; 3];
            for (k, n) in tri.nodes.iter().enumerate() {
                ids[k] = *nodes
                    .get(n.as_str())
                    .ok_or(format!("{what}: no node `{n}`"))?;
            }
            if !parts.contains_key(tri.part.as_str()) {
                return Err(format!("{what}: no part `{}`", tri.part));
            }
            let p = ids.map(|i| glam::DVec3::from_array(self.nodes[i].pos));
            if (p[1] - p[0]).cross(p[2] - p[0]).length() < 1e-8 {
                return Err(format!("{what}: no area (repeated or collinear nodes)"));
            }
            let mut key = ids;
            key.sort_unstable();
            if !seen.insert(key) {
                return Err(format!(
                    "{what}: the same three nodes as an earlier triangle"
                ));
            }
            if let Some(g) = &tri.break_group {
                if !ok_name(g) {
                    return Err(format!("{what}: group `{g}`: letters, digits and `_`"));
                }
            }
        }
        Ok(())
    }

    fn check_wheels(&self, nodes: &HashMap<&str, usize>) -> Result<(), String> {
        let mut names = HashSet::new();
        let mut hubs = HashSet::new();
        let front = self
            .wheels
            .iter()
            .map(|w| w.center[2])
            .fold(f64::MIN, f64::max);
        for w in &self.wheels {
            let what = format!("wheel `{}`", w.name);
            if !ok_name(&w.name) || !names.insert(w.name.as_str()) {
                return Err(format!("{what}: names are unique letters, digits and `_`"));
            }
            for (key, x) in [("radius", w.radius), ("width", w.width), ("mass", w.mass)] {
                positive(&format!("{what} {key}"), x)?;
            }
            let mut mid = [0.0; 3];
            for n in &w.hub {
                let i = *nodes
                    .get(n.as_str())
                    .ok_or(format!("{what}: no hub node `{n}`"))?;
                if !hubs.insert(i) {
                    return Err(format!(
                        "{what}: hub node `{n}` is another wheel's or named twice"
                    ));
                }
                for k in 0..3 {
                    mid[k] += 0.5 * self.nodes[i].pos[k];
                }
            }
            if let Some(a) = &w.arm {
                nodes
                    .get(a.as_str())
                    .ok_or(format!("{what}: no arm node `{a}`"))?;
            }
            let off = (0..3)
                .map(|k| (mid[k] - w.center[k]).powi(2))
                .sum::<f64>()
                .sqrt();
            if !finite(&w.center) || off > CENTER_TOL {
                return Err(format!("{what}: centre {:?} is {off:.3} m from its hub nodes' midpoint (at most {CENTER_TOL})", w.center));
            }
            let is_front = w.center[2] > front - FRONT_AXLE_TOL;
            if w.steered != is_front {
                return Err(format!(
                    "{what}: steered {} but it is {} the front axle: the files steer the front axle only (no steering hydro is written)",
                    w.steered,
                    if is_front { "on" } else { "off" }
                ));
            }
        }
        Ok(())
    }
}

fn check_sheet_sites(beams: &[CoarseBeam]) -> Result<(), String> {
    let mut edges = HashMap::new();
    for b in beams {
        if b.sheet_sites.is_some() && (!b.break_at_expansion || b.break_group.is_some()) {
            return Err(format!("{}–{}: sheet sites require tensile failure and no mount group", b.a, b.b));
        }
        if let Some(SheetSites::Edge(g)) = &b.sheet_sites {
            if !ok_name(g) || edges.insert(g, &b.part).is_some() {
                return Err(format!("invalid or duplicate sheet site {g}"));
            }
        }
    }
    for b in beams {
        if let Some(SheetSites::Follows(sites)) = &b.sheet_sites {
            if sites.is_empty() || sites.iter().enumerate().any(|(i,g)| {
                edges.get(g).copied() != Some(&b.part) || sites[..i].contains(g)
            }) {
                return Err(format!("{}–{}: expected nonempty distinct sheet sites on {}", b.a, b.b, b.part));
            }
        }
        if b.break_group.as_ref().is_some_and(|g| edges.contains_key(g)) {
            return Err(format!("{}–{}: mount collides with a sheet site", b.a, b.b));
        }
    }
    Ok(())
}
