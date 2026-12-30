//! Rulebook N9 along each member: how far a closed member of the structure runs without a node.
//! Between two nodes a member is one straight beam. It can shorten there but never bend, so a
//! bumper bar with nodes only at its rails stays a straight rod against the corner of a block.
//! N9's other row, the median spacing of the whole body, does not see it.

use super::bumper::is_beam;
use super::classify::{Class, Classification, Host, Kind};
use super::draft::Draft;
use super::members::S_N9;
use super::report::Rule;
use super::summary::Summary;
use glam::DVec3;

/// A node stands on a member when it is within this of its steel there (m).
pub const ON_MEMBER: f64 = 0.08;
/// How coarsely a member's steel is known along it (m).
pub const SLACK: f64 = 0.025;
/// How far any other member may go (m): half of a tube right across the car, from a weld to its middle.
pub const S_ANY: f64 = 0.70;
/// A part is a member when it is this many times longer than wide, whatever it is called.
const SLENDER: f64 = 2.5;

/// The longest run of a member with no node on it.
#[derive(Clone, Debug)]
pub struct Gap {
    pub part: String,
    /// The run's length, and where it starts and ends (m).
    pub length: f64,
    pub at: [DVec3; 2],
}

/// The longest run between neighbours in `on` and the member's two ends.
fn longest(ends: [f64; 2], on: &[f64]) -> [f64; 2] {
    let mut at: Vec<f64> = on
        .iter()
        .copied()
        .filter(|s| (ends[0]..=ends[1]).contains(s))
        .chain(ends)
        .collect();
    at.sort_by(f64::total_cmp);
    at.windows(2)
        .map(|w| [w[0], w[1]])
        .max_by(|a, b| (a[1] - a[0]).total_cmp(&(b[1] - b[0])))
        .unwrap_or([0.0; 2])
}

/// The direction in which points spread most, about their mean.
fn along(p: &[DVec3]) -> (DVec3, DVec3) {
    let mid = p.iter().sum::<DVec3>() / p.len() as f64;
    let mut way = DVec3::new(1.0, 0.6, 0.8);
    for _ in 0..60 {
        way = p
            .iter()
            .map(|q| (*q - mid) * (*q - mid).dot(way))
            .sum::<DVec3>()
            .normalize_or_zero();
    }
    (mid, way)
}

/// The longest run with none of `nodes` on it of the part whose steel is at `steel`; nothing for a
/// part that is no member.
fn gap(steel: &[DVec3], nodes: &[DVec3]) -> Option<(f64, [DVec3; 2])> {
    let (mid, way) = along(steel);
    let at: Vec<f64> = steel.iter().map(|p| (*p - mid).dot(way)).collect();
    let (lo, hi) = at
        .iter()
        .fold((f64::MAX, f64::MIN), |(l, h), s| (l.min(*s), h.max(*s)));
    let wide = steel
        .iter()
        .zip(&at)
        .map(|(p, s)| (*p - mid - way * *s).length())
        .fold(0.0, f64::max);
    if hi - lo <= S_N9 + SLACK || hi - lo < SLENDER * 2.0 * wide {
        return None;
    }
    let on: Vec<f64> = nodes
        .iter()
        .filter(|n| steel.iter().any(|p| p.distance(**n) <= ON_MEMBER))
        .map(|n| (*n - mid).dot(way))
        .collect();
    let run = longest([lo, hi], &on);
    Some((run[1] - run[0], run.map(|s| mid + way * s)))
}

/// Every member's longest run with no node on the finished car, longest first: every slender part of
/// the body and the bumper bars.
pub fn gaps(s: &Summary, cls: &Classification, d: &Draft) -> Vec<Gap> {
    let mut out: Vec<Gap> = Vec::new();
    for (i, p) in s.model.parts.iter().enumerate() {
        let Host::Group(g) = cls.host[i] else {
            continue;
        };
        let gr = &cls.groups[g];
        let steel = p.thickness_m.is_some() && p.mat().yield_pa.is_some();
        // (a shaft or a bracket that something carries is no member of its own)
        if !steel || cls.decisions.get(i).is_some_and(|x| x.class == Class::Trim) || !(matches!(gr.kind, Kind::Body | Kind::Frame) || is_beam(&gr.name)) {
            continue;
        }
        let sheet: Vec<DVec3> = s
            .part_nodes(i)
            .map(|k| s.nodes[k])
            .map(|n| DVec3::new(n[0].into(), n[1].into(), n[2].into()))
            .collect();
        let nodes: Vec<_> = d.of(g).into_iter().map(|i| d.p(i)).collect();
        if let Some((length, at)) = gap(&sheet, &nodes) {
            out.push(Gap {
                part: p.name.clone(),
                length,
                at,
            });
        }
    }
    out.sort_by(|a, b| b.length.total_cmp(&a.length));
    out
}

/// A bumper bar with a run over [`S_N9`] fails the build, and so does any other member of a design
/// that says how it comes apart (`judged`), as every shipped one does; another's are named.
pub fn rules(gaps: &[Gap], judged: bool) -> Vec<Rule> {
    let row = |quantity: &str, bar: bool| {
        let most = if bar { S_N9 } else { S_ANY };
        let mine: Vec<&Gap> = gaps
            .iter()
            .filter(|g| g.part.starts_with("bumper_beam") == bar)
            .collect();
        let over: Vec<String> = mine
            .iter()
            .filter(|g| g.length > most + SLACK)
            .map(|g| {
                let [a, b] = g.at;
                format!(
                    "{} {:.2} m from {:.2} {:.2} {:.2} to {:.2} {:.2} {:.2}",
                    g.part, g.length, a.x, a.y, a.z, b.x, b.y, b.z
                )
            })
            .collect();
        let value = if over.is_empty() {
            format!(
                "0 (longest {:.2} m)",
                mine.first().map_or(0.0, |g| g.length)
            )
        } else {
            format!("{} ({})", over.len(), over.join(", "))
        };
        Rule {
            id: "N9".into(),
            quantity: quantity.into(),
            value,
            band: if bar || judged { "0" } else { "reported" }.into(),
            pass: (bar || judged).then_some(over.is_empty()),
        }
    };
    vec![
        row(
            "bumper bars with no node for over 0.5 m: they could not bend there",
            true,
        ),
        row("other members with no node for over 0.7 m", false),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_member_with_nodes_only_at_its_ends_is_one_long_run() {
        assert_eq!(longest([-0.6, 0.6], &[-0.31, 0.31]), [-0.31, 0.31]);
        let half = longest([-0.6, 0.6], &[-0.31, 0.0, 0.31]);
        assert_eq!(half[1] - half[0], 0.31);
        assert_eq!(longest([0.0, 1.0], &[0.2]), [0.2, 1.0]);
        assert_eq!(longest([0.0, 1.0], &[5.0]), [0.0, 1.0]);
    }

    #[test]
    fn a_bar_that_cannot_bend_fails_the_build() {
        let of = |part: &str, to: f64| Gap {
            part: part.into(),
            length: to,
            at: [DVec3::ZERO, DVec3::X * to],
        };
        let judged =
            |g: &[Gap], all: bool| rules(g, all).iter().map(|r| r.pass).collect::<Vec<_>>();
        let bar = [of("bumper_beam_front", 0.62)];
        assert_eq!(judged(&bar, false), [Some(false), None]);
        let tube = [of("cage_across", 1.3), of("bumper_beam_front", 0.31)];
        assert_eq!(judged(&tube, false), [Some(true), None]);
        assert_eq!(judged(&tube, true), [Some(true), Some(false)]);
    }

    #[test]
    fn a_node_beside_a_member_is_not_on_it() {
        // A square tube 1.2 m long that leans, with nodes at its ends.
        let way = DVec3::new(0.8, 0.6, 0.0);
        let steel: Vec<DVec3> = (0..=60)
            .flat_map(|k| [-0.02, 0.02].map(|z| way * (0.02 * f64::from(k)) + DVec3::Z * z))
            .collect();
        let mut nodes = vec![DVec3::ZERO, way * 1.2, way * 0.6 + DVec3::Z * 0.15];
        assert!((gap(&steel, &nodes).unwrap().0 - 1.2).abs() < 1e-6);
        nodes[2] = way * 0.6;
        assert!((gap(&steel, &nodes).unwrap().0 - 0.6).abs() < 1e-6);
        // A sheet as wide as it is long is no member.
        let sheet: Vec<DVec3> = (0..100)
            .map(|k| DVec3::new(f64::from(k % 10), f64::from(k / 10), 0.0) * 0.1)
            .collect();
        assert!(gap(&sheet, &nodes).is_none());
    }
}
