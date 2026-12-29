//! Rulebook N9 along each member: how far a closed member of the structure runs without a node.
//! Between two nodes a member is one straight beam. It can shorten there but never bend, so a
//! bumper bar with nodes only at its rails stays a straight rod against the corner of a block.
//! N9's other row, the median spacing of the whole body, does not see it.

use super::bumper::is_beam;
use super::classify::{Classification, Kind};
use super::cut::CutIndex;
use super::draft::Draft;
use super::members::{find, Member, S_N9};
use super::report::Rule;

/// A node stands on a member when it is within this of the section there (m).
pub const ON_MEMBER: f64 = 0.08;
/// A member's ends are known to one cut (m, half of `members::CUT_STEP`).
pub const SLACK: f64 = 0.025;

/// The longest run of a member with no node on it.
#[derive(Clone, Debug)]
pub struct Gap {
    pub part: String,
    pub axis: usize,
    /// From and to, along the axis (m).
    pub at: [f64; 2],
}

impl Gap {
    pub fn length(&self) -> f64 {
        self.at[1] - self.at[0]
    }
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

fn gap(m: &Member, nodes: &[glam::DVec3]) -> [f64; 2] {
    let boxes: Vec<_> = m.boxes().collect();
    let on: Vec<f64> = nodes
        .iter()
        .filter_map(|p| {
            let s = p[m.axis];
            let (_, lo, hi) = boxes
                .iter()
                .min_by(|a, b| (a.0 - s).abs().total_cmp(&(b.0 - s).abs()))?;
            let mut off = (*lo - *p).max(*p - *hi).max(glam::DVec3::ZERO);
            off[m.axis] = 0.0;
            (off.length() <= ON_MEMBER).then_some(s)
        })
        .collect();
    let (a, b) = (boxes[0].0, boxes[boxes.len() - 1].0);
    // Members across the car are found on the left half: what starts at the centre goes on to the other side.
    if m.axis == 0 && a < ON_MEMBER {
        longest(
            [-b, b],
            &on.iter().flat_map(|s| [*s, -*s]).collect::<Vec<_>>(),
        )
    } else {
        longest([a, b], &on)
    }
}

/// The closed members of the structure and the bumper bars, each with its group.
pub fn members(cls: &Classification, index: &CutIndex) -> Vec<(usize, Member)> {
    let mut out = Vec::new();
    for (g, gr) in cls.groups.iter().enumerate() {
        if gr.mirror.is_none() && (matches!(gr.kind, Kind::Body | Kind::Frame) || is_beam(&gr.name))
        {
            out.extend(
                find(cls, index, g)
                    .into_iter()
                    .filter(|m| !m.open)
                    .map(|m| (g, m)),
            );
        }
    }
    out
}

/// Every member's longest run with no node on the finished car, longest first.
pub fn gaps(cls: &Classification, members: &[(usize, Member)], d: &Draft) -> Vec<Gap> {
    let mut out: Vec<Gap> = members
        .iter()
        .map(|(g, m)| {
            let nodes: Vec<_> = d.of(*g).into_iter().map(|i| d.p(i)).collect();
            Gap {
                part: cls
                    .decisions
                    .get(m.part)
                    .map_or_else(String::new, |x| x.name.clone()),
                axis: m.axis,
                at: gap(m, &nodes),
            }
        })
        .collect();
    out.sort_by(|a, b| b.length().total_cmp(&a.length()));
    out
}

/// A bumper bar with a run over [`S_N9`] fails the build; the others are named and not judged: the
/// finder can take two members that pass close by for one (a sill and the side above it), and the rally car's
/// cage and floor have some (`docs/vehicle-kit.md`).
pub fn rules(gaps: &[Gap]) -> Vec<Rule> {
    let row = |quantity: &str, bar: bool| {
        let mine: Vec<&Gap> = gaps
            .iter()
            .filter(|g| g.part.starts_with("bumper_beam") == bar)
            .collect();
        let over: Vec<String> = mine
            .iter()
            .filter(|g| g.length() > S_N9 + SLACK)
            .map(|g| {
                format!(
                    "{} {:.2} m along {} from {:.2}",
                    g.part,
                    g.length(),
                    ["x", "y", "z"][g.axis],
                    g.at[0]
                )
            })
            .collect();
        let value = if over.is_empty() {
            format!(
                "0 (longest {:.2} m)",
                mine.first().map_or(0.0, |g| g.length())
            )
        } else {
            format!("{} ({})", over.len(), over.join(", "))
        };
        Rule {
            id: "N9".into(),
            quantity: quantity.into(),
            value,
            band: if bar { "0" } else { "reported" }.into(),
            pass: bar.then_some(over.is_empty()),
        }
    };
    vec![
        row(
            "bumper bars with no node for over 0.5 m: they could not bend there",
            true,
        ),
        row("other members with no node for over 0.5 m", false),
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
            axis: 0,
            at: [0.0, to],
        };
        let judged = |g: &[Gap]| rules(g).iter().map(|r| r.pass).collect::<Vec<_>>();
        assert_eq!(
            judged(&[of("bumper_beam_front", 0.62)]),
            [Some(false), None]
        );
        assert_eq!(
            judged(&[of("cage_across", 1.3), of("bumper_beam_front", 0.31)]),
            [Some(true), None]
        );
    }
}
