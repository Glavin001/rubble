//! The box car's body: six stations of four nodes, the greenhouse, the front rails and the
//! centre floor line, with their beams.

use super::*;

/// The body: stations, greenhouse, rails and floor (nodes and beams).
pub(super) fn body(k: &mut B) {
    for (i, &z) in ST.iter().enumerate() {
        let zone = match i {
            0 | 1 => Some(Zone::FrontUpper),
            5 => Some(Zone::Rear),
            _ => None,
        };
        for s in ['l', 'r'] {
            for (h, y) in [("lo", LO), ("hi", HI)] {
                k.node(
                    &b(i, s, h),
                    "body",
                    [side(s) * HALF_W, y, z],
                    25.0,
                    true,
                    zone,
                );
            }
        }
    }
    for (r, z) in [("a", -0.95), ("b", -1.65), ("c", -2.30)] {
        for s in ['l', 'r'] {
            k.node(
                &format!("roof_{r}_{s}"),
                "body",
                [side(s) * 0.75, 1.40, z],
                12.0,
                true,
                None,
            );
        }
    }
    for (i, z) in [(0usize, 0.80), (1, 0.0), (2, -0.55)] {
        for s in ['l', 'r'] {
            k.node(
                &format!("rail_{s}{i}"),
                "rails",
                [side(s) * 0.45, 0.45, z],
                15.0,
                true,
                None,
            );
        }
    }
    for i in 2..5 {
        k.node(
            &format!("floor{i}"),
            "body",
            [0.0, 0.35, ST[i]],
            30.0,
            true,
            None,
        );
    }
    // (the crush zone ahead of the firewall yields at half the cabin's force)
    let y = |i: usize, j: usize| if i.max(j) <= 1 { 40e3 } else { 80e3 };
    use BeamRole::*;
    for i in 0..6 {
        let c = [
            b(i, 'l', "lo"),
            b(i, 'l', "hi"),
            b(i, 'r', "hi"),
            b(i, 'r', "lo"),
        ];
        for e in 0..4 {
            k.member(&c[e], &c[(e + 1) % 4], "body", Structure, y(i, i));
        }
        k.member(&c[0], &c[2], "body", Brace, 0.5 * y(i, i));
        k.member(&c[1], &c[3], "body", Brace, 0.5 * y(i, i));
    }
    for i in 0..5 {
        for (s, h) in [('l', "lo"), ('l', "hi"), ('r', "hi"), ('r', "lo")] {
            k.member(&b(i, s, h), &b(i + 1, s, h), "body", Structure, y(i, i + 1));
        }
        // the bay's faces: each side (not the door apertures), the bottom and the belt level
        let faces: [((char, &str), (char, &str)); 4] = [
            (('l', "lo"), ('l', "hi")),
            (('r', "lo"), ('r', "hi")),
            (('l', "lo"), ('r', "lo")),
            (('l', "hi"), ('r', "hi")),
        ];
        for (f, (p, q)) in faces.iter().enumerate() {
            if i == 2 && f < 2 {
                continue;
            }
            k.member(
                &b(i, p.0, p.1),
                &b(i + 1, q.0, q.1),
                "body",
                Brace,
                0.5 * y(i, i + 1),
            );
            k.member(
                &b(i, q.0, q.1),
                &b(i + 1, p.0, p.1),
                "body",
                Brace,
                0.5 * y(i, i + 1),
            );
        }
    }
    // greenhouse: pillars, window diagonals, roof, screens
    for s in ['l', 'r'] {
        let r = |x: &str| format!("roof_{x}_{s}");
        for (a, c) in [
            (b(2, s, "hi"), r("a")),
            (b(3, s, "hi"), r("b")),
            (b(4, s, "hi"), r("c")),
            (b(2, s, "hi"), r("b")),
            (b(3, s, "hi"), r("a")),
            (b(3, s, "hi"), r("c")),
            (b(4, s, "hi"), r("b")),
            (r("a"), r("b")),
            (r("b"), r("c")),
        ] {
            k.member(&a, &c, "body", Structure, 80e3);
        }
    }
    for x in ["a", "b", "c"] {
        k.member(
            &format!("roof_{x}_l"),
            &format!("roof_{x}_r"),
            "body",
            Structure,
            80e3,
        );
    }
    for (a, c) in [
        ("roof_a_l", "roof_b_r"),
        ("roof_a_r", "roof_b_l"),
        ("roof_b_l", "roof_c_r"),
        ("roof_b_r", "roof_c_l"),
    ] {
        k.member(a, c, "body", Brace, 40e3);
    }
    for (a, c) in [
        (b(2, 'l', "hi"), "roof_a_r"),
        (b(2, 'r', "hi"), "roof_a_l"),
        (b(4, 'l', "hi"), "roof_c_r"),
        (b(4, 'r', "hi"), "roof_c_l"),
    ] {
        k.member(&a, c, "body", Brace, 40e3);
    }
    // rails: chords, the bumper cross member and the axle cross member, ties to the stations
    for s in ['l', 'r'] {
        let rl = |i: usize| format!("rail_{s}{i}");
        k.member(&rl(0), &rl(1), "rails", Structure, 60e3);
        k.member(&rl(1), &rl(2), "rails", Structure, 60e3);
        for (i, st) in [(0, 0), (1, 1), (2, 2)] {
            k.member(&rl(i), &b(st, s, "lo"), "rails", Brace, 40e3);
            k.member(&rl(i), &b(st, s, "hi"), "rails", Brace, 40e3);
        }
        for (i, st) in [(0, 1), (1, 0), (1, 2), (2, 1)] {
            k.member(&rl(i), &b(st, s, "lo"), "rails", Brace, 40e3);
        }
        k.member(&rl(2), "floor2", "rails", Brace, 40e3);
    }
    k.member("rail_l0", "rail_r0", "rails", Structure, 60e3);
    k.member("rail_l1", "rail_r1", "rails", Structure, 60e3);
    // floor: the centre line, tied to the sills, the belt and the next stations' sills
    k.member("floor2", "floor3", "body", Structure, 80e3);
    k.member("floor3", "floor4", "body", Structure, 80e3);
    for i in 2..5 {
        let f = format!("floor{i}");
        for s in ['l', 'r'] {
            k.member(&f, &b(i, s, "lo"), "body", Structure, 80e3);
            k.member(&f, &b(i, s, "hi"), "body", Brace, 40e3);
            for j in [i - 1, i + 1] {
                if (2..=4).contains(&j) {
                    k.member(&f, &b(j, s, "lo"), "body", Brace, 40e3);
                }
            }
        }
    }
}
