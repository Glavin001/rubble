//! The surface pass's mass split and the contact position step's energy budget
//! (`explicit_shift`, jbeam-semantics-spec.md §37, docs/fe-import-rules.md 12.ap). Both
//! faults were measured on one node in a 56 km/h wall crash; the cases here are our own.
//!
//! - *The split.* A node pressed against a wall and held by its own hit takes a second
//!   hit that barely weighs on it (a beam to a neighbour that is across the wall's face).
//!   Split equally, that hit takes half the node and answers for a few percent of it: the
//!   node leaves at 5 m/s. Split by the hits' weights it stays.
//! - *The budget.* Once across the face the node is in a hit per beam that ends at it. The
//!   default position step moves it once per hit and stores that many times what the
//!   contact's force took out; the budget rule stores no more than was taken out.
//! - *The guard.* A node that starts a step outside a wall does not end it inside
//!   (`explicit_guard`): the closing part of its motion is taken out, nothing else.

use engine_softbody::explicit_beams::{
    ExplicitBeams, ExplicitBeamsSettings, StaticBox, NODE_IMMOVABLE, NODE_NO_GROUND, STEP,
};
use engine_softbody::explicit_shift::{
    budgeted_depth, kappa, node_stiffness, shift_depth, split_parts, split_units,
};
use engine_softbody::explicit_guard::guard;
use glam::Vec3;

const QUIET: ExplicitBeamsSettings = ExplicitBeamsSettings {
    fast_inv_sqrt: false,
    drag: false,
    turbulence: false,
    triangle_throttle: false,
    centred_damping: false,
    centred_objective: false,
};
const WALL_Z: f32 = 1.0;

/// A light node (1) held 3 mm off the wall by its own hit against 10 kN (a beam from an
/// immovable node pressed 1 cm short behind it), and a neighbour (2) 0.1 mm across the
/// wall's face: the beam between them meets the wall where it crosses the face, a hit
/// that weighs 0.03 on the pressed node.
fn pressed(weighted: bool) -> ExplicitBeams {
    let text = "pressed\nglobals\n3, 0, tracks/semi\nnodes\n0, 0.0, 0.0, 0.5\n1, 0.0, 0.0, 0.997\n2, 0.3, 0.0, 1.0001\n\
beams\n0, 1\n1, 2\nend\n";
    let mut s = ExplicitBeams::from_truck(text, Vec3::new(0.0, 2.0, 0.0), Vec3::ZERO, QUIET).unwrap();
    s.ground = -1.0e4;
    s.two_body_contact = true;
    s.fixed_contact = true;
    s.dissipative_contact = true;
    s.surface_contact = true;
    s.collision_range = 0.025;
    s.weighted_split = weighted;
    s.nodes[0].flags |= NODE_IMMOVABLE | NODE_NO_GROUND;
    for (n, m) in s.nodes.iter_mut().zip([1.0, 0.5, 1.0]) {
        n.mass = m;
    }
    (s.beams[0].k, s.beams[0].c, s.beams[0].rest) = (1.0e6, 0.0, 0.497 + 0.01);
    (s.beams[1].k, s.beams[1].c) = (1.0e4, 0.0);
    s.boxes.push(StaticBox::centered(Vec3::new(0.0, 2.0, WALL_Z + 1.0), Vec3::new(3.0, 3.0, 1.0)));
    s
}

/// Over 3 ms: the pressed node's greatest speed toward the wall (m/s), where it is against
/// the wall's face at the end (m; negative: short of it), and the hits in a step.
fn press(weighted: bool) -> (f32, f32, u32) {
    let mut s = pressed(weighted);
    let (mut speed, mut hits) = (0.0f32, 0u32);
    for _ in 0..6 {
        s.step();
        speed = speed.max(s.nodes[1].vel.z);
        hits = hits.max(s.surface_last);
    }
    (speed, s.positions()[1].z - WALL_Z, hits)
}

#[test]
fn a_hit_that_barely_weighs_on_a_node_does_not_take_half_of_it() {
    let (v_equal, _, hits) = press(false);
    let (v_weighted, z_weighted, _) = press(true);
    println!("equal split:    {v_equal:.2} m/s toward the wall ({hits} hits)");
    println!("weighted split: {v_weighted:.2} m/s toward the wall, {:+.2} mm from its face after 3 ms", z_weighted * 1e3);
    assert!(hits >= 2, "the pressed node's own hit and the beam's: {hits}");
    // The fault: half the node's 10 kN goes unopposed (5 m/s a step on 0.5 kg).
    assert!(v_equal > 2.0, "the equal split lets the node go here ({v_equal} m/s): the case this test stands on");
    // By the hits' weights the node's own hit answers for it: it stays off the wall.
    assert!(v_weighted < 0.5, "the node left at {v_weighted} m/s");
    assert!(z_weighted < -0.002, "the node is {z_weighted} m from the wall's face");
}

#[test]
fn a_nodes_parts_are_its_hits_or_its_weights_share_of_them() {
    // equal: the hits; weighted: the node's weights over this hit's (units of 2^-16)
    assert_eq!(split_parts(false, 3, 0.25), 3.0);
    let sum = split_units(1.0) + split_units(0.025);
    assert_eq!(split_units(1.0), 65536);
    assert!((1.0 / split_parts(true, sum, 1.0) - 1.0 / 1.025).abs() < 1e-4);
    assert!((1.0 / split_parts(true, sum, 0.025) - 0.025 / 1.025).abs() < 1e-4);
    // a node's shares over its hits sum to one; a weight too small to count is one unit
    assert!((1.0 / split_parts(true, sum, 1.0) + 1.0 / split_parts(true, sum, 0.025) - 1.0).abs() < 1e-6);
    assert_eq!(split_units(1.0e-9), 1);
    // one hit: the whole node, either way
    assert_eq!(split_parts(true, split_units(0.4), 0.4), 1.0);
}

/// The measured node as the surface pass sees it: mass `m`, its beams' stiffness `stiff`,
/// pressed into the wall by `force`, arriving at `speed`, in `hits` hits of weight one on
/// it (each a sub-body m/hits). Returns what the hits' normal forces took out (J), and
/// the most its beams can then store when the position steps move it (the node's whole
/// force over its whole move, and its beams' second order): by the default rule (each hit
/// moves the node its own δ) and by the budget rule.
fn many_hits(m: f32, stiff: f32, force: f32, speed: f32, hits: u32) -> (f64, f64, f64) {
    let (p, k) = (0.025f32, hits as f32);
    // a hit's sub-body, its force and its budget (contact_response's)
    let (ms, fns) = (m / k, -force / k);
    let budget = 0.5 * ms * speed * speed + 0.5 * STEP * (fns * -speed);
    let stored = |moved: f32| f64::from(force) * f64::from(moved) + f64::from(stiff) * f64::from(moved).powi(2);
    // default: the impulse δ·ms shared by the sub-body's inverse mass k/m: the node moves δ a hit
    let d = shift_depth(p, budget, fns);
    let moved_default = k * (d * ms * (k / m));
    // budget rule: shared by the node's own inverse mass, κ from its stiffness and its parts
    let share = ms * (1.0 / m);
    let d = budgeted_depth(p, budget, fns, kappa(&[stiff], &[(0, share, k)]));
    let moved_budget = k * (d * share);
    (f64::from(k * budget), stored(moved_default), stored(moved_budget))
}

#[test]
fn a_node_of_many_hits_stores_no_more_than_its_contacts_took_out() {
    // The crash's node: 0.573 kg, Σk 5.1e6 N/m, 7.9 kN into the wall at 5.8 m/s, 17 hits.
    let (taken, default, rule) = many_hits(0.573, 5.1e6, 7914.0, 5.83, 17);
    println!("17 hits: the contact took out {taken:.1} J; the position steps store up to {default:.0} J (default), {rule:.1} J (budget rule)");
    assert!(default > 17.0 * taken, "the default stores a hit's budget once per hit and per hit again: {default} J of {taken} J");
    assert!(rule <= taken * 1.0001, "the budget rule stored {rule} J of {taken} J");
    assert!(rule > 0.5 * taken, "and it still steps: {rule} J of {taken} J");
    // One hit: the default's first-order cap holds its budget but for the second order.
    let (taken, default, rule) = many_hits(0.573, 5.1e6, 7914.0, 5.83, 1);
    assert!(default > taken && rule <= taken * 1.0001, "one hit: {default} J and {rule} J of {taken} J");
    // Across masses, loads, speeds and hit counts the rule never stores more than was taken.
    for &m in &[0.2f32, 0.573, 2.5, 14.0] {
        for &force in &[0.0f32, 300.0, 7914.0, 60000.0] {
            for &speed in &[0.01f32, 0.5, 5.83, 15.6] {
                for &hits in &[1u32, 2, 6, 17, 40] {
                    let (taken, _, rule) = many_hits(m, 8.5e6 * m, force, speed, hits);
                    assert!(rule <= taken * 1.0001 + 1e-9, "m {m} force {force} speed {speed} hits {hits}: {rule} J of {taken} J");
                }
            }
        }
    }
}

#[test]
fn the_budgeted_depth_is_the_largest_step_within_the_budget() {
    for &(p, budget, fn_, kap) in &[
        (0.025f32, 1.25f32, -466.0f32, 2.0e5f32),
        (0.025, 0.0, -466.0, 2.0e5),
        (0.025, 0.0, 30.0, 2.0e5),
        (0.025, 40.0, 500.0, 2.0e5),
        (0.001, 1.25, -466.0, 2.0e5),
        (0.025, 1.0e-6, -1.0e4, 5.0e6),
    ] {
        let d = budgeted_depth(p, budget, fn_, kap);
        let stored = f64::from(kap) * f64::from(d).powi(2) - f64::from(fn_) * f64::from(d);
        assert!(d >= 0.0 && d <= 0.2 * p, "{d} outside [0, 0.2·p]");
        assert!(stored <= f64::from(budget) * 1.0001 + 1e-9, "p {p} budget {budget} fn {fn_}: stores {stored}");
        // the largest: either the whole 0.2·p, or the budget is used up
        assert!(d == 0.2 * p || stored >= f64::from(budget) * 0.999 - 1e-9, "p {p} budget {budget} fn {fn_}: {d} stores {stored}");
        // never more than the first-order rule gives
        assert!(d <= shift_depth(p, budget, fn_), "more than the first-order cap");
    }
    // nothing taken out, an inward force: no move; without a stiffness: the first-order rule
    assert_eq!(budgeted_depth(0.025, 0.0, -466.0, 2.0e5), 0.0);
    assert_eq!(budgeted_depth(0.025, 1.25, -466.0, 0.0), shift_depth(0.025, 1.25, -466.0));
}

#[test]
fn a_nodes_stiffness_is_its_beams_and_kappa_counts_its_parts() {
    let s = pressed(true);
    let k = node_stiffness(&s);
    assert_eq!(k, vec![1.0e6, 1.0e6 + 1.0e4, 1.0e4]);
    // one node moved its whole δ as one of 3 parts: K·3; two nodes sharing a hit: each its share²
    assert_eq!(kappa(&k, &[(0, 1.0, 3.0)]), k[0] * 3.0);
    assert_eq!(kappa(&k, &[(0, 0.5, 1.0), (1, -0.25, 2.0), (1, 0.0, 2.0)]), k[0] * 0.25 + (k[1] * 2.0) * 0.0625);
}

/// The wall of these tests as the guard sees it.
fn wall() -> [StaticBox; 1] {
    [StaticBox::centered(Vec3::new(0.0, 2.0, WALL_Z + 1.0), Vec3::new(3.0, 3.0, 1.0))]
}

#[test]
fn the_guard_takes_out_the_closing_part_of_a_step_that_would_end_inside() {
    let (w, h) = (wall(), STEP);
    let x = Vec3::new(0.0, 2.0, WALL_Z - 0.002);
    // 8 m/s at the wall from 2 mm: it would end 2 mm inside; the closing speed goes, the rest stays
    let (v, d) = guard(&w, &[], &[], x, Vec3::new(1.0, -2.0, 8.0), Vec3::ZERO, h);
    assert_eq!((v, d), (Vec3::new(1.0, -2.0, 0.0), Vec3::ZERO));
    // 3 m/s: it ends 0.5 mm short of the face: untouched
    let slow = Vec3::new(1.0, -2.0, 3.0);
    assert_eq!(guard(&w, &[], &[], x, slow, Vec3::ZERO, h), (slow, Vec3::ZERO));
    // a position step (another contact's) that would put it inside: its closing part goes
    let (v, d) = guard(&w, &[], &[], x, Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.001, 0.0, 0.004), h);
    assert_eq!((v, d), (Vec3::ZERO, Vec3::new(0.001, 0.0, 0.0)));
    // moving away, or along the face: untouched
    let away = Vec3::new(3.0, 0.0, -8.0);
    assert_eq!(guard(&w, &[], &[], x, away, Vec3::ZERO, h), (away, Vec3::ZERO));
    // already inside at the step's start: the node pass's own contact, not the guard's
    let fast = Vec3::new(0.0, 0.0, 8.0);
    assert_eq!(guard(&w, &[], &[], Vec3::new(0.0, 2.0, WALL_Z + 0.003), fast, Vec3::ZERO, h), (fast, Vec3::ZERO));
    // a move after the node pass (the centred damping's correction) is guarded the same way
    let mut s = pressed(false);
    s.static_guard = false;
    let dv = Vec3::new(0.5, 0.0, 8.0);
    assert_eq!(s.guard_step(1, dv, h), dv, "off: untouched");
    s.static_guard = true;
    assert_eq!(s.guard_step(1, dv, h), Vec3::new(0.5, 0.0, 0.0));
    assert_eq!(s.guard_step(1, -dv, h), -dv);
    // it never adds speed
    for &vz in &[0.5f32, 4.0, 8.0, 40.0, 120.0] {
        let u = Vec3::new(0.7, -0.3, vz);
        let (v, _) = guard(&w, &[], &[], x, u, Vec3::ZERO, h);
        assert!(v.length() <= u.length() && v.x == u.x && v.y == u.y, "{u} became {v}");
    }
}

/// The pressed node of [`pressed`] (the equal split) pressed with `push` kN: over 100 ms,
/// how far inside the wall it gets at most (m), and its speed at the end.
fn held(guarded: bool, push: f32) -> (f32, f32) {
    let mut s = pressed(false);
    s.static_guard = guarded;
    s.beams[0].rest = 0.497 + push * 1.0e-3;
    let mut deep = 0.0f32;
    for _ in 0..200 {
        s.step();
        deep = deep.max(s.positions()[1].z - WALL_Z);
    }
    (deep, s.nodes[1].vel.length())
}

#[test]
fn a_node_outside_a_wall_does_not_end_a_step_inside_it() {
    for push in [10.0f32, 20.0, 40.0, 80.0] {
        let (deep, _) = held(false, push);
        let (deep_guarded, speed) = held(true, push);
        println!("pressed {push:.0} kN: {:.2} mm inside without the guard, {:.2} mm with it (speed after {speed:.2} m/s)", deep * 1e3, deep_guarded * 1e3);
        // The fault: what the hits' shares leave over carries the node through the face.
        assert!(push < 40.0 || deep > 0.005, "{push} kN: without the guard the node gets {deep} m inside: the case this test stands on");
        assert!(deep_guarded <= 0.0, "{push} kN: with the guard the node was {deep_guarded} m inside the wall");
        assert!(speed < 0.5, "{push} kN: the guarded node is left at {speed} m/s");
    }
}

/// A 0.5 ms mixed surface contact like the S01 battery corner. Start just
/// across the plane to isolate the work budget when a contact already
/// exists. Two triangles and six independent beam segments meet the wall
/// with almost all their weight on a single light node.
fn corner_step(weighted: bool, budgeted: bool, moving_base: bool) -> (f64, f64, f64, f32) {
    use engine_softbody::explicit_beams::{Beam, ExplicitKind, ExplicitType, Node, Triangle};

    let mut s = ExplicitBeams::empty(QUIET);
    s.boxes.extend(wall());
    s.ground = -100.;
    s.two_body_contact = true;
    s.fixed_contact = true;
    s.dissipative_contact = true;
    s.surface_contact = true;
    s.collision_range = 0.025;
    s.static_guard = false;
    s.weighted_split = weighted;
    s.budgeted_shift = budgeted;
    let tip = Vec3::new(0., 2., WALL_Z + 0.002);
    let node = |pos| Node {
        pos,
        vel: Vec3::ZERO,
        force: Vec3::ZERO,
        mass: 1.33,
        flags: 0,
        friction: 1.,
    };
    s.nodes.push(node(tip));
    for i in 1..=9 {
        let (sn, cs) = (std::f32::consts::TAU * i as f32 / 9.).sin_cos();
        let p = tip + Vec3::new(0.1 * cs, 0.1 * sn, -0.2);
        s.nodes.push(node(p));
        s.beams.push(Beam::new(
            0,
            i,
            ExplicitKind::JbeamPlain,
            ExplicitType::Deformable,
            1e6,
            0.,
            p.distance(tip),
            f32::INFINITY,
            f32::INFINITY,
            0.,
        ));
    }
    s.nodes[0].vel.z = 0.2;
    if moving_base {
        for n in &mut s.nodes[1..] {
            n.vel.z = 0.2;
        }
    }
    for nodes in [[0, 1, 2], [0, 2, 3]] {
        s.triangles.push(Triangle {
            nodes,
            wait: 0,
            idle: 0,
        });
    }
    s.finish();
    // The beams start relaxed. No gravity impulse or displacement along
    // gravity in this step. Measure the actual spring storage, including
    // the quadratic term invisible to the initial force times motion.
    let kinetic = |s: &ExplicitBeams| {
        s.nodes
            .iter()
            .map(|n| 0.5 * f64::from(n.mass) * n.vel.as_dvec3().length_squared())
            .sum::<f64>()
    };
    let start = kinetic(&s);
    let rest: Vec<_> = s.nodes.iter().map(|n| n.pos).collect();
    s.surface_pass();
    assert_eq!(s.surface_last, 8);
    s.step_nodes();
    // Isolate the shift from the original relaxed state. Integrating
    // velocity can also compress the springs if
    // the far ends keep moving while the corner stops.
    let springs = |p: &dyn Fn(usize) -> Vec3| {
        s.beams
            .iter()
            .map(|b| {
                let len = p(b.a as usize).distance(p(b.b as usize));
                0.5 * f64::from(b.k) * f64::from(len - b.rest).powi(2)
            })
            .sum::<f64>()
    };
    let shift_j = springs(&|i| rest[i] + s.shift_applied[i]);
    let total_j = springs(&|i| s.nodes[i].pos);
    (start - kinetic(&s), shift_j, total_j, s.shift_applied[0].z)
}

#[test]
fn mixed_wall_hits_share_a_single_shift_budget_at_2khz() {
    assert_eq!(STEP, 0.0005);
    let (removed, shift, _, dz) = corner_step(false, false, false);
    // Negative control. Each of eight hits independently moves the
    // corner about 5 mm, storing kilojoules from millijoules of closing.
    assert!(removed > 0. && dz < -0.039 && shift > 1000.);
    for weighted in [false, true] {
        let (removed, shift, total, dz) = corner_step(weighted, true, false);
        assert!(dz < 0. && shift > 0. && shift <= removed);
        assert!(total <= removed, "stored {total} J after removing {removed} J");
    }
}

#[test]
fn moving_beam_ends_still_limit_the_wall_shift_to_its_budget() {
    // The shift rule bounds its own contribution. It does not bound
    // the additional transient storage from explicit velocity integration
    // when the rest of the assembly keeps moving after the tip stops.
    for weighted in [false, true] {
        let (removed, shift, total, dz) = corner_step(weighted, true, true);
        println!("weighted={weighted} dz={dz} m, removed={removed} J, shift={shift} J, final springs={total} J");
        assert!(dz < 0. && shift > 0. && shift <= removed);
        assert!(total.is_finite());
    }
}

/// Reduced from the lab's half wall at 108 km/h: a pressed node 0.8 mm before the front
/// face and 2.6 mm inside the wall's side edge, 13 m/s forward. The front is the face it
/// crosses; at the step's end the side is nearer.
#[test]
fn the_guard_stops_a_node_at_the_face_it_crosses_not_the_nearest_one() {
    use engine_softbody::explicit_beams::StaticShape;
    use glam::Quat;
    let half = Vec3::new(2.4, 1.25, 0.5);
    let at = Vec3::new(2.5884e-3 - half.x, 0.48953 - half.y, -0.8416e-3 - half.z);
    let (u, d) = (Vec3::new(4.1088, 3.1786, 13.2568), Vec3::new(-0.7131e-3, 0.117e-3, -0.7079e-3));
    let solid = StaticBox::centered(Vec3::ZERO, half);
    let (v, _) = guard(&[solid], &[], &[], at, u, d, STEP);
    assert_eq!(v, Vec3::new(u.x, u.y, 0.0), "only the motion into the front is taken out");
    // The same wall turned: its own axes, the same answer.
    let turn = Quat::from_rotation_y(0.7);
    let shape = StaticShape::oriented_box(Vec3::ZERO, half, turn);
    let (v, moved) = guard(&[], &[shape], &[shape.bounds()], turn * at, turn * u, turn * d, STEP);
    assert!((v - turn * Vec3::new(u.x, u.y, 0.0)).length() < 1e-4, "{v}");
    let end = turn.inverse() * (turn * at + STEP * v + moved);
    assert!(end.z < -half.z + 1e-6, "{end}");
    // Coming from the side it is the side that stops it.
    let beside = Vec3::new(-half.x - 0.001, 0.0, 0.003 - half.z);
    let (v, _) = guard(&[solid], &[], &[], beside, Vec3::new(10.0, 0.0, 2.0), Vec3::ZERO, STEP);
    assert_eq!(v, Vec3::new(0.0, 0.0, 2.0));
    // A post's top, near its rim: over it at the start, so its cap.
    let post = StaticShape::cylinder(Vec3::ZERO, 0.127, 1.5);
    let (v, _) = guard(&[], &[post], &[post.bounds()], Vec3::new(0.125, 1.5005, 0.0), Vec3::new(0.0, -10.0, 0.0), Vec3::ZERO, STEP);
    assert_eq!(v, Vec3::ZERO);
}

/// The whole path counts, not only its end: a node on the face near the edge may not cut the
/// corner to a place beside the wall (the Kit's node 452, step 236 of a 40 % overlap crash at
/// 108 km/h), nor may one jump a thin wall. A path that misses the wall is left alone.
#[test]
fn the_guard_stops_a_node_that_would_pass_through() {
    use engine_softbody::explicit_beams::StaticShape;
    use glam::Quat;
    let half = Vec3::new(2.4, 1.25, 0.5);
    let wall = StaticBox::centered(Vec3::ZERO, half);
    let (at, u) = (Vec3::new(1.08e-3 - half.x, 0.0, -half.z), Vec3::new(-3.034, 0.0, 8.379));
    assert_eq!(guard(&[wall], &[], &[], at, u, Vec3::ZERO, STEP).0, Vec3::new(u.x, 0.0, 0.0));
    let turn = Quat::from_rotation_y(0.7);
    let shape = StaticShape::oriented_box(Vec3::ZERO, half, turn);
    let off = at - 1e-6 * Vec3::Z;
    let (v, _) = guard(&[], &[shape], &[shape.bounds()], turn * off, turn * u, Vec3::ZERO, STEP);
    assert!((v - turn * Vec3::new(u.x, 0.0, 0.0)).length() < 1e-4, "{v}");
    // A 5 mm sheet, 15 mm a step.
    let sheet = StaticBox::centered(Vec3::ZERO, Vec3::new(1.0, 1.0, 0.0025));
    let (v, _) = guard(&[sheet], &[], &[], Vec3::new(0.0, 0.0, -0.005), Vec3::new(1.0, 0.0, 30.0), Vec3::ZERO, STEP);
    assert_eq!(v, Vec3::X);
    // Round the edge without touching it, along the face, and away.
    for (at, u) in [
        (Vec3::new(0.2e-3 - half.x, 0.0, -0.002 - half.z), Vec3::new(-3.0, 0.0, 8.0)),
        (at, Vec3::new(-3.0, 1.0, 0.0)),
        (at, Vec3::new(3.0, 0.0, -8.0)),
    ] {
        assert_eq!(guard(&[wall], &[], &[], at, u, Vec3::ZERO, STEP).0, u);
    }
}
