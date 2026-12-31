//! Material grouping for the legacy compact and unrounded beam exports.
use super::{BeamType, SkBeam, Skeleton, MIN_YIELD_LENGTH, SHORT_BREAK};
use std::fmt::Write;

impl Skeleton {
    pub(super) fn write_beams(&self, s: &mut String, value: fn(f32) -> f32) {
        let _ = writeln!(s, "\nbeams");
        // Beams of one material together, so the defaults change rarely.
        struct Line {
            k: f32,
            c: f32,
            d: f32,
            st: f32,
            p: f32,
            group: u32,
            support: Option<f32>,
            rope: bool,
            pre: f32,
            a: u32,
            b: u32,
        }
        let mut lines: Vec<Line> = self
            .beams
            .iter()
            .map(|b| {
                // (Its rest length: the spawn length unless the pose is not
                // its rest, `rest_scale`.)
                let l = self.pos(b.a).distance(self.pos(b.b)) * b.rest_scale;
                let k = value(b.mat.k_at(l));
                // Too short to yield safely: elastic up to its break, which is
                // then near the yield force (a ductile grade's break is far past
                // its yield: elastic all that way, a short beam would store the
                // crash and spring it back).
                let (d, st) = if l < MIN_YIELD_LENGTH {
                    let st = b.mat.strength.min(SHORT_BREAK * b.mat.deform);
                    (st, st)
                } else if let Some(r) = self.rupture(b) {
                    (b.mat.deform, r.strength)
                } else {
                    (b.mat.deform, b.mat.strength)
                };
                Line {
                    k,
                    c: value(b.mat.damp),
                    d: value(d),
                    st: value(st),
                    p: b.mat.plastic,
                    group: b.group,
                    support: match b.ty {
                        BeamType::Support(f) => Some(f),
                        _ => None,
                    },
                    rope: b.ty == BeamType::Rope,
                    pre: b.rest_scale,
                    a: b.a,
                    b: b.b,
                }
            })
            .collect();
        lines.sort_by(|x, y| {
            x.group
                .cmp(&y.group)
                .then(x.k.total_cmp(&y.k))
                .then(x.c.total_cmp(&y.c))
                .then(x.d.total_cmp(&y.d))
                .then(x.st.total_cmp(&y.st))
                .then(x.p.total_cmp(&y.p))
                .then(x.a.cmp(&y.a))
                .then(x.b.cmp(&y.b))
        });
        let mut cur: Option<(f32, f32, f32, f32, f32)> = None;
        let mut group = 0u32;
        for l in &lines {
            if l.group != group {
                if l.group == 0 {
                    let _ = writeln!(s, "detacher_group end");
                } else {
                    let _ = writeln!(s, "detacher_group {}", l.group);
                }
                group = l.group;
            }
            let props = (l.k, l.c, l.d, l.st, l.p);
            if cur != Some(props) {
                let _ = writeln!(
                    s,
                    "set_beam_defaults {}, {}, {}, {}, 0.05, tracks/beam, {}",
                    l.k, l.c, l.d, l.st, l.p
                );
                cur = Some(props);
            }
            // (A rest length off the spawn pose: Rubble's fifth field.)
            let pre = if l.pre != 1.0 {
                format!(", {:.7}", l.pre)
            } else {
                String::new()
            };
            match l.support {
                Some(f) => {
                    let _ = writeln!(s, "{}, {}, is, {f}{pre}", l.a, l.b);
                }
                None if l.rope => {
                    let _ = writeln!(
                        s,
                        "{}, {}, ir{}",
                        l.a,
                        l.b,
                        if pre.is_empty() {
                            String::new()
                        } else {
                            format!(", 0{pre}")
                        }
                    );
                }
                None => {
                    let _ = writeln!(
                        s,
                        "{}, {}, i{}",
                        l.a,
                        l.b,
                        if pre.is_empty() {
                            String::new()
                        } else {
                            format!(", 0{pre}")
                        }
                    );
                }
            }
        }
        if group != 0 {
            let _ = writeln!(s, "detacher_group end");
        }
        // (Rubble's extension: JBeam's plastic limits on those beams.)
        let limited: Vec<&SkBeam> = self
            .beams
            .iter()
            .filter(|b| {
                (b.plastic_limits.is_some() || self.rupture(b).is_some())
                    && b.ty == BeamType::Normal
                    && self.pos(b.a).distance(self.pos(b.b)) * b.rest_scale >= MIN_YIELD_LENGTH
            })
            .collect();
        if !limited.is_empty() {
            let _ = writeln!(
                s,
                "\nrubble_jbeam_plastic\n; a, b, deformLimitStress (N), deformLimit, deformLimitExpansion"
            );
            for b in limited {
                let r = self.rupture(b);
                let (cap, d) = b.plastic_limits.unwrap_or((-1.0, -1.0));
                let stress = match (b.plastic_limits, r) {
                    (Some(_), _) => value(cap * value(b.mat.deform)),
                    (None, Some(r)) => value(r.cap),
                    (None, None) => -1.0,
                };
                let de = r.map_or(-1.0, |r| r.expansion);
                let _ = writeln!(s, "{}, {}, {stress}, {d}, {de}", b.a, b.b);
            }
        }
        // (Rubble's extension: a tension-side yield on those beams.)
        let tension: Vec<&SkBeam> = self
            .beams
            .iter()
            .filter(|b| {
                b.tension_yield > b.mat.deform
                    && b.ty == BeamType::Normal
                    && self.pos(b.a).distance(self.pos(b.b)) * b.rest_scale >= MIN_YIELD_LENGTH
            })
            .collect();
        if !tension.is_empty() {
            let _ = writeln!(s, "\nrubble_tension_yield\n; a, b, Tt (N)");
            for b in tension {
                let _ = writeln!(s, "{}, {}, {}", b.a, b.b, value(b.tension_yield));
            }
        }
    }
}
