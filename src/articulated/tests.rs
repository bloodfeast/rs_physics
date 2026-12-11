//! What the articulated solver has to do, stated as the things a skeleton cannot be
//! allowed to do: come apart, fold the wrong way, or gain energy.

use super::*;

const G: (f64, f64, f64) = (0.0, -9.80665, 0.0);
const DT: f64 = 1.0 / 60.0;

/// A ball joint holds its two anchors together. This is the whole claim of the module:
/// the arm does not come off.
#[test]
fn a_ball_joint_keeps_its_two_anchors_in_one_place() {
    let mut s = Skeleton::new();
    let root = s.add_body(Body::pinned((0.0, 2.0, 0.0)));
    let limb = s.add_body(Body::capsule(5.0, 0.05, 0.4, (0.0, 1.6, 0.0)));
    assert!(s.add_joint(Joint::free_ball(
        root,
        limb,
        (0.0, 0.0, 0.0),
        (0.0, 0.2, 0.0)
    )));

    for _ in 0..600 {
        s.step(DT, G, 8);
    }

    let a = s.position(root);
    let b = add(
        s.position(limb),
        s.orientation(limb).rotate_point((0.0, 0.2, 0.0)),
    );
    let gap = length(sub(b, a));
    assert!(
        gap < 0.01,
        "ten seconds of hanging opened the joint by {gap:.4} m",
    );
}

/// A pinned body is pinned. Without this the whole thing is a cloud of parts: a skeleton
/// is anchored to something the solver does not own, and if the anchor drifts the corpse
/// walks away from its own body.
#[test]
fn a_pinned_body_does_not_move() {
    let mut s = Skeleton::new();
    let root = s.add_body(Body::pinned((1.0, 2.0, 3.0)));
    let limb = s.add_body(Body::capsule(50.0, 0.1, 0.8, (1.0, 1.2, 3.0)));
    assert!(
        s.add_joint(Joint::free_ball(
            root,
            limb,
            (0.0, 0.0, 0.0),
            (0.0, 0.4, 0.0)
        )),
        "the fixture could not build its own rig"
    );

    for _ in 0..300 {
        s.step(DT, G, 8);
    }

    assert_eq!(
        s.position(root),
        (1.0, 2.0, 3.0),
        "a fifty-kilo limb hanging off it dragged the anchor",
    );
}

/// **A knee does not bend backwards.** The range of motion is the reason this module
/// exists rather than a rope with cones bolted on: the limit is a constraint the solver
/// enforces, not a clamp applied to its answer afterwards.
#[test]
fn a_hinge_stays_inside_its_range() {
    let (min, max) = (-0.2_f64, 2.0_f64);
    let mut s = Skeleton::new();
    let thigh = s.add_body(Body::pinned((0.0, 2.0, 0.0)));
    let shin = s.add_body(Body::capsule(4.0, 0.06, 0.4, (0.0, 1.6, 0.0)));
    assert!(s.add_joint(Joint::Hinge {
        a: thigh,
        b: shin,
        anchor_a: (0.0, 0.0, 0.0),
        anchor_b: (0.0, 0.2, 0.0),
        axis_a: (1.0, 0.0, 0.0),
        axis_b: (1.0, 0.0, 0.0),
        min,
        max,
    }));

    // Shoved hard, the way a shell shoves a corpse, and from both directions.
    for step in 0..900 {
        if step % 150 == 0 {
            let sign = if (step / 150) % 2 == 0 { 1.0 } else { -1.0 };
            s.set_angular_velocity(shin, (14.0 * sign, 0.0, 0.0));
        }
        s.step(DT, G, 8);
    }

    let axis = normalized(s.orientation(thigh).rotate_point((1.0, 0.0, 0.0))).expect("an axis");
    let angle = hinge_angle(
        s.orientation(thigh),
        s.orientation(shin),
        axis,
        (1.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    );
    let slack = 0.25;
    assert!(
        angle >= min - slack && angle <= max + slack,
        "the hinge reached {angle:.3} rad, outside [{min}, {max}] by more than the \
         solver's own slack",
    );
}

/// **A hinge handed to the solver already inside out turns itself back.**
///
/// The alignment correction turns the axes onto one another about `a x b`, and that cross
/// product is zero at a half turn as well as at none -- so a hinge whose child has been
/// turned end for end has nothing to turn about and would stay that way for ever. Which
/// perpendicular axis undoes the half turn is arbitrary, because every one of them leaves
/// the same hinge; that *some* axis is chosen is what this checks.
///
/// It is the exact case rather than a nearly-exact one on purpose: a hinge a degree off
/// the half turn recovers through the ordinary correction, and the branch this is about is
/// the one that only runs when the cross product vanishes outright.
#[test]
fn a_hinge_inverted_exactly_turns_itself_back() {
    let mut s = Skeleton::new();
    let thigh = s.add_body(Body::pinned((0.0, 2.0, 0.0)));
    let shin = s.add_body(Body::capsule(4.0, 0.06, 0.4, (0.0, 1.6, 0.0)));
    assert!(s.add_joint(Joint::Hinge {
        a: thigh,
        b: shin,
        anchor_a: (0.0, 0.0, 0.0),
        anchor_b: (0.0, 0.2, 0.0),
        axis_a: (1.0, 0.0, 0.0),
        axis_b: (1.0, 0.0, 0.0),
        min: -0.2,
        max: 2.0,
    }));

    // Half a turn about the shin's own length, which is perpendicular to the hinge axis:
    // the axes are then exactly opposed and their cross product is exactly zero.
    let mut body = s.body(shin);
    body.orientation = Quaternion::from_axis_angle((0.0, 1.0, 0.0), std::f64::consts::PI);
    s.set_body(shin, body);
    let cosine = |s: &Skeleton| {
        let a = s.orientation(thigh).rotate_point((1.0, 0.0, 0.0));
        let b = s.orientation(shin).rotate_point((1.0, 0.0, 0.0));
        dot(a, b) / (length(a) * length(b))
    };
    assert!(
        cosine(&s) < -0.999,
        "the fixture did not start inverted: cosine {:.4}",
        cosine(&s),
    );

    // **And the repair is one step's worth of repair, not one per pass.** Undoing a half
    // turn is a half turn, and a position solver reads a turn back as spin -- so a hinge
    // handed to the solver inverted does snap back hard, the way a body spawned a metre
    // from its anchor is snapped back hard, and that is what a rigid constraint is. What it
    // must not do is snap back *eight* times, once per pass, which is the shape of defect
    // the module header records four separate encounters with. The whole error delivered
    // once is `PI / DT`, 188 rad/s here; measured, the peak is 120, and a correction charged
    // per pass would be several times over the bound below.
    let mut peak = 0.0_f64;
    for _ in 0..600 {
        s.step(DT, G, 8);
        peak = peak.max(length(s.angular_velocity(shin)));
    }

    assert!(
        cosine(&s) > 0.9,
        "ten seconds later the hinge is still inside out, at a cosine of {:.4}",
        cosine(&s),
    );
    assert!(
        peak < std::f64::consts::PI / DT,
        "recovering from the half turn spun the shin at {peak:.1} rad/s, past the {:.0} \
         rad/s that delivering the whole error once would give -- so the alignment \
         correction is being charged more than once for the same error",
        std::f64::consts::PI / DT,
    );
    assert!(
        length(s.angular_velocity(shin)) < 1.0,
        "ten seconds after recovering, the shin is still turning at {:.3} rad/s",
        length(s.angular_velocity(shin)),
    );
}

/// A chain settles instead of running away. XPBD reads its velocities back out of the
/// positions it corrected, so a constraint that fights itself shows up as a body that
/// gains speed every step -- and a position-based solver that feeds itself does not drift,
/// it diverges, reaching absurd magnitudes within seconds.
#[test]
fn a_chain_settles_rather_than_gaining_energy() {
    let mut s = chain(4);

    for _ in 0..1800 {
        s.step(DT, G, 8);
    }

    for i in 0..s.len() {
        let v = length(s.velocity(i));
        let w = length(s.angular_velocity(i));
        assert!(
            v.is_finite() && w.is_finite(),
            "body {i} went non-finite: v {v}, w {w}",
        );
        assert!(
            v < 12.0 && w < 40.0,
            "body {i} is still moving after thirty seconds of hanging: v {v:.2} m/s, \
             w {w:.2} rad/s -- the solver is feeding it",
        );
    }
}

/// **The colouring is what makes a step parallel**, so it has to actually separate the
/// joints: no two in a colour may name the same body, or two threads write one body and
/// the answer depends on which got there first.
///
/// Since the solve applies each correction from the thread that computed it, this is not
/// a property of the answer any more -- it is the precondition of the `unsafe` in
/// [`super::scatter`], and it is asserted here directly rather than inferred from a
/// simulation looking right.
///
/// On a **branching** graph, not a chain: a chain colours in two whatever the algorithm
/// does, so it cannot tell a working greedy colouring from a broken one. This is a trunk
/// with limbs hanging off it at every joint, which is the shape a skeleton actually is
/// and where a body reaches degree four.
#[test]
fn no_two_joints_in_a_colour_share_a_body() {
    let mut s = chain(12);
    // A limb off every link, so bodies reach degree four and the greedy colouring has to
    // work for its answer.
    for link in 1..12 {
        let mut previous = link;
        for segment in 0..2 {
            let limb = s.add_body(Body::capsule(
                2.0,
                0.04,
                0.3,
                (0.4 + 0.3 * segment as f64, 3.0 - 0.4 * link as f64, 0.0),
            ));
            assert!(
                s.add_joint(Joint::free_ball(
                    previous,
                    limb,
                    (0.0, -0.2, 0.0),
                    (0.0, 0.15, 0.0)
                )),
                "the fixture could not build its own rig"
            );
            previous = limb;
        }
    }

    let joints: Vec<Joint> = s.joints().to_vec();
    let colours: Vec<Vec<usize>> = s.colours().to_vec();

    let total: usize = colours.iter().map(|c| c.len()).sum();
    assert_eq!(total, joints.len(), "a joint was dropped or counted twice");

    for (n, colour) in colours.iter().enumerate() {
        let mut seen = Vec::new();
        for &k in colour {
            let (a, b) = joints[k].bodies();
            for body in [a, b] {
                assert!(
                    !seen.contains(&body),
                    "colour {n} has two joints on body {body}; solving it in parallel \
                     would be a data race",
                );
                seen.push(body);
            }
        }
    }
}

/// A chain of twelve colours in two. If greedy colouring ever starts producing a colour
/// per joint the solve is serial again and the parallelism is gone without a test failing
/// anywhere else.
#[test]
fn a_chain_colours_in_two() {
    let s = chain(12);
    assert_eq!(
        s.colours().len(),
        2,
        "a simple chain should alternate between two colours; {:?}",
        s.colours().iter().map(|c| c.len()).collect::<Vec<_>>(),
    );
}

/// A joint naming a body that is not there is refused rather than panicking. A solver
/// that runs every frame on data a caller assembled is the wrong place to unwind.
#[test]
fn a_joint_to_nowhere_is_refused() {
    let mut s = Skeleton::new();
    let only = s.add_body(Body::pinned((0.0, 0.0, 0.0)));
    assert!(!s.add_joint(Joint::free_ball(only, 7, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))));
    assert!(
        !s.add_joint(Joint::free_ball(
            only,
            only,
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0)
        )),
        "a body jointed to itself has no solution and a solver should not be asked for one",
    );
    assert!(s.joints().is_empty());
}

/// The size of a `Body`, stated so a layout change is a decision rather than a drift.
#[test]
fn a_body_is_the_size_it_looks() {
    let size = std::mem::size_of::<Body>();
    assert_eq!(
        size, 160,
        "a Body is {size} bytes; the layout moved and the arithmetic in the module header \
         moved with it",
    );
}

// -- contacts ---------------------------------------------------------------------

/// **A body lands on the ground instead of passing through it**, and the height it
/// lands at is not a tolerance to pick: a capsule touching a plane has its axis exactly
/// its own radius above it.
#[test]
fn a_body_comes_to_rest_on_the_ground_rather_than_through_it() {
    let mut s = Skeleton::new();
    floor(&mut s, 0.0);
    let r = 0.1;
    let body = s.add_body(lying(Body::capsule(4.0, r, 0.5, (0.0, 2.0, 0.0)), 0.0));

    for _ in 0..360 {
        s.step(DT, G, 8);
    }

    let y = s.position(body).1;
    assert!(
        (y - r).abs() < 0.01,
        "a capsule of radius {r} resting on a plane at zero should sit at {r}; it is at \
         {y:.4}",
    );
}

/// **And a body lands on another body**, which is the claim the pair contacts make and
/// the ground plane cannot stand in for. Two capsules resting against each other have
/// their axes the sum of their radii apart.
#[test]
fn a_body_comes_to_rest_on_another_body() {
    let mut s = Skeleton::new();
    floor(&mut s, 0.0);
    let (lower_r, upper_r) = (0.12, 0.08);
    s.add_body(lying(
        Body::pinned((0.0, lower_r, 0.0)).shaped(lower_r, 0.6),
        0.0,
    ));
    let upper = s.add_body(lying(
        Body::capsule(4.0, upper_r, 0.5, (0.0, 1.5, 0.0)),
        0.0,
    ));

    for _ in 0..600 {
        s.step(DT, G, 8);
    }

    let y = s.position(upper).1;
    let expected = lower_r + lower_r + upper_r;
    assert!(
        (y - expected).abs() < 0.02,
        "a capsule of radius {upper_r} resting on one of radius {lower_r} whose axis is \
         at {lower_r} should sit at {expected}; it is at {y:.4}",
    );
}

/// **An overlapping spawn is separated without being launched.** A position-based solver
/// reads velocity back out of how far things moved, so an overlap removed in a single
/// step is indistinguishable from speed: this is the difference between a heap dropped in
/// as a heap and a heap that detonates on its first frame.
#[test]
fn an_overlapping_spawn_is_separated_without_being_launched() {
    let mut s = Skeleton::new();
    floor(&mut s, 0.0);
    let r = 0.1;
    // Buried most of its own depth in the ground, which is what a careless spawn does.
    let body = s.add_body(lying(Body::capsule(4.0, r, 0.5, (0.0, -0.08, 0.0)), 0.0));

    let mut fastest: f64 = 0.0;
    for _ in 0..120 {
        s.step(DT, G, 8);
        fastest = fastest.max(length(s.velocity(body)));
    }

    assert!(
        fastest < 3.0,
        "a body spawned 0.18 m inside the ground left at {fastest:.2} m/s; recovering an \
         overlap is a correction and must not read back as speed",
    );
    let y = s.position(body).1;
    assert!(
        (y - r).abs() < 0.01,
        "and it should still end up resting at {r}; it is at {y:.4}",
    );
}

/// **Friction holds a body on a slope, and the angle it holds to is the one Coulomb
/// predicts.** A body stays put while `tan(angle) < mu` and slides once it does not, so
/// a single coefficient decides both cases and the test brackets the angle rather than
/// asserting a distance somebody measured once.
///
/// It also pins the thing that was wrong twice. Spending the whole friction limit on
/// every solver pass made this hold past forty degrees; dividing the limit between the
/// passes made it slide at five. Carrying the impulse across the step gets the angle
/// right and makes the answer the same at four iterations and at thirty-two, which is
/// what lets `friction` be a material property instead of a number for one setting.
#[test]
fn a_body_holds_on_a_slope_until_the_angle_beats_the_friction() {
    let mu = 0.5_f64;
    let predicted = mu.atan().to_degrees();
    for iterations in [4usize, 8, 32] {
        let held = slid_down(25.0_f64.to_radians(), mu, iterations);
        let slipped = slid_down(30.0_f64.to_radians(), mu, iterations);
        assert!(
            held < 0.05,
            "at {iterations} iterations, twenty-five degrees is inside the {predicted:.1} \
             degrees a friction of {mu} allows, and the body should hold; it travelled \
             {held:.3} m",
        );
        assert!(
            slipped > 1.0,
            "at {iterations} iterations, thirty degrees is outside {predicted:.1} degrees \
             and the body should run; it travelled {slipped:.3} m against {held:.3} m on \
             the shallower slope",
        );
    }
}

/// Two bones either side of a joint overlap by construction -- they share an anchor --
/// so a contact between them would be the joint and the contact pulling against each
/// other for as long as the body exists.
#[test]
fn bones_that_share_a_joint_do_not_collide() {
    let mut s = Skeleton::new();
    let upper = s.add_body(Body::pinned((0.0, 2.0, 0.0)).shaped(0.08, 0.4));
    let lower = s.add_body(Body::capsule(4.0, 0.08, 0.4, (0.0, 1.6, 0.0)));
    assert!(s.add_joint(Joint::free_ball(
        upper,
        lower,
        (0.0, -0.2, 0.0),
        (0.0, 0.2, 0.0)
    )));

    s.step(DT, G, 8);

    assert_eq!(
        s.contact_count(),
        0,
        "the two halves of a limb overlap at the elbow and must not be pushed apart",
    );
}

/// Two capsules lying along each other touch along a **line**, and the narrow phase has
/// to say so: one point from the middle of that line leaves the pair free to rock about
/// it, and a pile of parallel limbs never comes to rest.
#[test]
fn parallel_capsules_meet_along_a_line_and_crossed_ones_at_a_point() {
    let mut s = Skeleton::new();
    s.add_body(lying(Body::pinned((0.0, 0.0, 0.0)).shaped(0.1, 0.5), 0.0));
    s.add_body(lying(Body::capsule(4.0, 0.1, 0.5, (0.0, 0.19, 0.0)), 0.0));
    s.step(DT, G, 1);
    assert_eq!(
        s.contact_count(),
        2,
        "one capsule lying along another touches it at both ends of the overlap",
    );

    // The same capsule turned across the lower one rather than along it: one point as rigid
    // shapes, and the two ends of the patch the overlap has with `set_contact_patch` on.
    for (patch, expected, why) in [
        (false, 1, "two rigid capsules crossing touch at one point"),
        (
            true,
            2,
            "an overlapping crossed pair is held by the two ends of its patch",
        ),
    ] {
        let mut s = Skeleton::new();
        s.set_contact_patch(patch);
        s.add_body(lying(Body::pinned((0.0, 0.0, 0.0)).shaped(0.1, 0.5), 0.0));
        let mut across = Body::capsule(4.0, 0.1, 0.5, (0.0, 0.19, 0.0));
        across.orientation =
            Quaternion::from_axis_angle((1.0, 0.0, 0.0), std::f64::consts::FRAC_PI_2);
        s.add_body(across);
        s.step(DT, G, 1);
        assert_eq!(s.contact_count(), expected, "{why}");
    }
}

/// **A pair that was carrying load keeps its contact through the step it is solved exactly
/// together.**
///
/// The positional solve removes the whole overlap, so a resting pair ends a step touching
/// to within microns; the narrow phase's own test is `distance >= r_a + r_b`, so the next
/// step finds it clear and gives it nothing at all. That is the step the joints get to pull
/// the pair together unopposed, and the module header has the period-two cycle it closes.
///
/// The gap here is the one measured on the bone that carried that cycle: thirty-two
/// microns, a hundredth of what one step of gravity can close.
#[test]
fn a_loaded_pair_keeps_its_contact_when_it_is_solved_exactly_together() {
    let position = [(0.0, 0.0, 0.0), (0.0, 0.2 + 3.19e-5, 0.0)];
    let orientation = [
        // Along x, and across it: a crossed pair, which is the shape a rig's self-contacts
        // have.
        Quaternion::from_axis_angle((0.0, 0.0, 1.0), -std::f64::consts::FRAC_PI_2),
        Quaternion::from_axis_angle((1.0, 0.0, 0.0), std::f64::consts::FRAC_PI_2),
    ];
    let radius = [0.1, 0.1];
    let half_length = [0.5, 0.5];

    let gone = capsule_contact(
        0,
        1,
        &position,
        &orientation,
        &radius,
        &half_length,
        false,
        true,
    );
    assert_eq!(
        gone.iter().flatten().count(),
        0,
        "a pair clear by thirty-two microns is clear, and a narrow phase that has not been \
         told otherwise says so",
    );

    let kept = capsule_contact(
        0,
        1,
        &position,
        &orientation,
        &radius,
        &half_length,
        true,
        true,
    );
    let kept: Vec<Contact> = kept.iter().flatten().copied().collect();
    assert_eq!(
        kept.len(),
        1,
        "a pair that carried load last step keeps one contact, at the point it was touching",
    );
    let contact = kept[0];
    let surface_a = add(position[0], rotate(orientation[0], contact.local_a));
    let surface_b = add(position[1], rotate(orientation[1], contact.local_b));
    let depth = dot(sub(surface_a, surface_b), contact.normal);
    assert!(
        (depth + 3.19e-5).abs() < 1e-9,
        "the kept contact reports a depth of {depth:e}, where the pair is clear by 3.19e-5 \
         -- a revived contact has to carry the gap it actually has, or it is a push rather \
         than a constraint waiting to be needed",
    );
    assert!(
        depth < 0.0,
        "a contact at a negative depth does nothing: `solve_contact_normal` returns on it \
         and every other half returns on the normal impulse it did not spend. That is what \
         makes keeping one free while the gap is open",
    );
}

/// **And a patch with one end loaded and the other clear is not given a second constraint.**
///
/// Two near-parallel capsules resting at a slight relative tilt touch at one end of their
/// overlap and are clear at the other, and the loaded end already holds them apart -- the
/// couple about it *is* the tilt. Reviving the clear end adds a constraint to a pair that
/// had one, which is not what a lost contact needs: measured, a settled stack of three
/// shears 0.354 m sideways under it and leans 1.6 degrees, so a body dropped on the stack
/// misses and lands beside it. A revived contact is for the pair that has lost *every*
/// constraint.
#[test]
fn a_patch_with_one_end_loaded_is_not_given_a_second() {
    // A tilt of a milliradian puts one end of the upper capsule half a millimetre into the
    // lower one and the other half a millimetre clear of it.
    let position = [(0.0, 0.0, 0.0), (0.0, 0.1999, 0.0)];
    let orientation = [
        Quaternion::from_axis_angle((0.0, 0.0, 1.0), -std::f64::consts::FRAC_PI_2),
        Quaternion::from_axis_angle((0.0, 0.0, 1.0), -std::f64::consts::FRAC_PI_2 + 1e-3),
    ];
    let radius = [0.1, 0.1];
    let half_length = [0.5, 0.5];

    let plain = capsule_contact(
        0,
        1,
        &position,
        &orientation,
        &radius,
        &half_length,
        false,
        true,
    );
    assert_eq!(
        plain.iter().flatten().count(),
        1,
        "one end of the overlap is loaded and the other is clear",
    );
    let revived = capsule_contact(
        0,
        1,
        &position,
        &orientation,
        &radius,
        &half_length,
        true,
        true,
    );
    assert_eq!(
        revived.iter().flatten().count(),
        1,
        "the pair still has a constraint, so nothing is revived",
    );
}

/// **A crossed pair overlapping by `d` is held by the two ends of the patch the overlap
/// has**: two contacts `sqrt(2 d r)` either side of the closest point, `r` the reduced
/// radius, both at the closest point's depth, along the thinner body -- and one contact
/// with the patch switched off.
#[test]
fn a_crossed_pair_is_held_by_the_two_ends_of_its_patch() {
    let (ra, rb, d) = (0.06, 0.1, 2.5e-3);
    // A thin capsule along x and a thick one along z, resting across it overlapping by d.
    let position = [(0.0, 0.0, 0.0), (0.03, ra + rb - d, -0.05)];
    let orientation = [
        Quaternion::from_axis_angle((0.0, 0.0, 1.0), -std::f64::consts::FRAC_PI_2),
        Quaternion::from_axis_angle((1.0, 0.0, 0.0), std::f64::consts::FRAC_PI_2),
    ];
    let radius = [ra, rb];
    let half_length = [0.25, 0.25];
    let world = |c: &Contact| {
        let surface_a = add(position[0], rotate(orientation[0], c.local_a));
        let surface_b = add(position[1], rotate(orientation[1], c.local_b));
        (surface_a, dot(sub(surface_a, surface_b), c.normal))
    };

    let point: Vec<Contact> = capsule_contact(
        0,
        1,
        &position,
        &orientation,
        &radius,
        &half_length,
        false,
        false,
    )
    .iter()
    .flatten()
    .copied()
    .collect();
    assert_eq!(
        point.len(),
        1,
        "with the patch off a crossed pair touches at one point"
    );
    let (centre, centre_depth) = world(&point[0]);
    assert!(
        (centre_depth - d).abs() < 1e-12,
        "the point is at depth {centre_depth:e}, not {d:e}"
    );
    assert_eq!(point[0].span, (0.0, 0.0, 0.0));

    let ends: Vec<Contact> = capsule_contact(
        0,
        1,
        &position,
        &orientation,
        &radius,
        &half_length,
        false,
        true,
    )
    .iter()
    .flatten()
    .copied()
    .collect();
    assert_eq!(
        ends.len(),
        2,
        "with the patch on a crossed pair is held at two points"
    );
    let rho = (2.0 * d * ra * rb / (ra + rb)).sqrt();
    let (one, depth_one) = world(&ends[0]);
    let (two, depth_two) = world(&ends[1]);
    for depth in [depth_one, depth_two] {
        assert!(
            (depth - d).abs() < 1e-12,
            "an end is at depth {depth:e}, not the closest point's {d:e}"
        );
    }
    let apart = sub(two, one);
    assert!(
        (length(apart) - 2.0 * rho).abs() < 1e-12,
        "the ends are {} apart, where the patch is {} across",
        length(apart),
        2.0 * rho,
    );
    let middle = scale(add(one, two), 0.5);
    assert!(
        length(sub(middle, centre)) < 1e-12,
        "the patch is centred on the closest point"
    );
    assert!(
        dot(apart, point[0].normal).abs() < 1e-12,
        "the patch lies in the tangent plane"
    );
    assert!(
        (dot(apart, (1.0, 0.0, 0.0)).abs() - 2.0 * rho).abs() < 1e-12,
        "the ends lie along the thinner body, the patch's long axis; they are {apart:?} apart",
    );
    for end in &ends {
        assert!(!end.revived);
        assert!(length(sub(end.span, apart)) < 1e-12 || length(add(end.span, apart)) < 1e-12);
    }

    // The same pair a hundredth of a millimetre clear but remembered: no overlap, no patch.
    let mut clear = position;
    clear[1].1 = ra + rb + 1e-5;
    let kept = capsule_contact(
        0,
        1,
        &clear,
        &orientation,
        &radius,
        &half_length,
        true,
        true,
    );
    assert_eq!(
        kept.iter().flatten().count(),
        1,
        "a revived pair has no overlap to make a patch of"
    );
}

/// **And the parallel case is the line patch it always was, switch or no switch.**
#[test]
fn the_patch_switch_leaves_a_parallel_pair_alone() {
    let position = [(0.0, 0.0, 0.0), (0.1, 0.199, 0.0)];
    let orientation = [
        Quaternion::from_axis_angle((0.0, 0.0, 1.0), -std::f64::consts::FRAC_PI_2),
        Quaternion::from_axis_angle((0.0, 0.0, 1.0), -std::f64::consts::FRAC_PI_2 + 1e-3),
    ];
    let radius = [0.1, 0.1];
    let half_length = [0.5, 0.5];
    let off = capsule_contact(
        0,
        1,
        &position,
        &orientation,
        &radius,
        &half_length,
        false,
        false,
    );
    let on = capsule_contact(
        0,
        1,
        &position,
        &orientation,
        &radius,
        &half_length,
        false,
        true,
    );
    assert_eq!(
        off.iter().flatten().count(),
        2,
        "a parallel pair has its two line ends"
    );
    for (x, y) in off.iter().zip(on.iter()) {
        let (x, y) = (x.expect("both ends"), y.expect("both ends"));
        assert_eq!(
            (x.local_a, x.local_b, x.normal, x.span, x.revived),
            (y.local_a, y.local_b, y.normal, y.span, y.revived),
        );
    }
}

/// The same invariant the joint colouring has, for the set that is rebuilt every step:
/// no two contacts in a colour may name the same body, or solving the colour in parallel
/// is two threads writing one body.
#[test]
fn no_two_contacts_in_a_colour_share_a_body() {
    let mut s = pile(40);
    for _ in 0..90 {
        s.step(DT, G, 4);
    }
    assert!(s.contact_count() > 0, "the pile never touched itself");

    let mut placed = 0;
    for (n, colour) in s.contact_colours.iter().enumerate() {
        let mut seen = Vec::new();
        for &k in colour {
            let contact = s.contacts[k];
            for body in [contact.a, contact.b] {
                assert!(
                    !seen.contains(&body),
                    "colour {n} has two contacts on body {body}; solving it in parallel \
                     would be a data race",
                );
                seen.push(body);
            }
            placed += 1;
        }
    }
    assert_eq!(
        placed + s.contact_overflow.len(),
        s.contact_count(),
        "a contact was dropped between generation and colouring",
    );
}

/// **A pile settles, and stays a pile.** Forty bodies dropped on each other end up
/// stacked, still, and above the ground rather than inside it -- and *together*, which
/// is the part that took a second law.
///
/// Coulomb friction alone does not hold a heap of capsules: the contact point of a
/// rolling body is instantaneously still, so there is no sliding for friction to resist
/// and the pile converts its sliding into rolling. Measured without rolling resistance,
/// bodies were still leaving at half a metre a second after thirty seconds and the heap
/// had spread to twenty metres. With it the spread stops at about a metre and a quarter
/// and stays there, which is what a heap of forty bodies of this size covers.
#[test]
fn a_pile_settles_into_a_heap_rather_than_rolling_away() {
    let mut s = pile(40);
    for _ in 0..900 {
        s.step(DT, G, 8);
    }

    let mut moving = 0;
    let mut footprint: f64 = 0.0;
    let mut energy = 0.0;
    for i in 0..s.len() {
        let p = s.position(i);
        assert!(
            p.0.is_finite() && p.1.is_finite() && p.2.is_finite(),
            "body {i} went non-finite: {p:?}",
        );
        assert!(
            p.1 > -0.02,
            "body {i} is at y {:.3}, which is inside the ground",
            p.1,
        );
        let speed = length(s.velocity(i));
        energy += 0.5 * 4.0 * speed * speed;
        if speed > 0.25 {
            moving += 1;
        }
        footprint = footprint.max(length((p.0, 0.0, p.2)));
    }

    assert_eq!(
        moving, 0,
        "bodies are still moving after fifteen seconds; a pile that does not settle is a \
         solver feeding itself",
    );
    assert!(
        energy < 1.0,
        "the pile still holds {energy:.2} J after fifteen seconds",
    );
    assert!(
        footprint < 3.0,
        "the heap has spread to {footprint:.2} m; capsules are rolling out of it",
    );
}

/// The contrast that names the cause: turn rolling resistance off and the same pile is
/// still coming apart. Kept because the failure is silent -- a pile with no rolling
/// resistance settles onto the ground perfectly happily and *then* drifts, so nothing
/// about a single body catches it.
#[test]
fn without_rolling_resistance_the_same_pile_comes_apart() {
    let mut s = pile(40);
    s.set_rolling_resistance(0.0);
    for _ in 0..900 {
        s.step(DT, G, 8);
    }

    let mut footprint: f64 = 0.0;
    for i in 0..s.len() {
        let p = s.position(i);
        footprint = footprint.max(length((p.0, 0.0, p.2)));
    }
    assert!(
        footprint > 4.0,
        "with nothing resisting the roll the heap should be spreading; it is {footprint:.2} m \
         across, so either the test no longer isolates rolling or something else is now \
         holding the pile together",
    );
}

/// **The broad phase must not lose a pair.** A grid that drops one does not fail loudly
/// -- bodies pass through each other now and again, and a pile leaks -- so it is checked
/// against the quadratic answer it exists to avoid, on a set arranged to be awkward for
/// it: a dense heap, nothing axis-aligned, and one body several times the size of the
/// rest.
///
/// **That last body is the point of the fixture and it is asserted for.** A body five
/// times the reach of the heap is oversized by [`super::broadphase::OVERSIZE`], so it is
/// held out of the grid and tested against it directly, and this is the law that says the
/// two routes to a pair produce one answer between them. If a change to the fixture or to
/// the criterion ever left nothing out of the grid, the test would still pass and would
/// have stopped checking the thing it is named for.
#[test]
fn the_grid_finds_every_pair_the_quadratic_search_would() {
    let mut s = pile(60);
    // Part way through the collapse, where the heap is dense and nothing is aligned.
    for _ in 0..240 {
        s.step(DT, G, 8);
    }
    s.add_body(lying(Body::capsule(40.0, 0.4, 2.0, (0.0, 0.4, 0.0)), 0.3));
    s.step(DT, G, 8);
    s.rebuild_jointed();

    let mut got = Vec::new();
    let mut reached = Vec::new();
    let mut grid = super::broadphase::Grid::default();
    grid.rebuild(&s.position, &s.radius, &s.half_length);
    assert_eq!(
        grid.oversized(),
        &[60u32],
        "the fixture's whole point is the body that does not fit the grid the other sixty \
         want; the broad phase is holding {:?} out of the grid instead",
        grid.oversized(),
    );
    // Everything sweeping, nothing already swept and everything moving, which is the case
    // the grid has to be exhaustive in. The sleeping sweep is a restriction of this one;
    // that it loses nothing is what
    // `a_body_dropped_on_a_sleeping_stack_lands_on_top_of_it` checks.
    let mut everything = super::sleep::BitSet::default();
    everything.resize(s.len(), true);
    let mut nothing = super::sleep::BitSet::default();
    nothing.resize(s.len(), false);
    grid.pairs(
        &s.position,
        &s.inv_mass,
        s.jointed(),
        &everything,
        &nothing,
        &everything,
        &mut got,
        &mut reached,
    );
    got.sort_unstable();

    let mut expected = Vec::new();
    for a in 0..s.len() {
        for b in (a + 1)..s.len() {
            if s.radius[a] <= 0.0 || s.radius[b] <= 0.0 {
                continue;
            }
            if s.inv_mass[a] <= 0.0 && s.inv_mass[b] <= 0.0 {
                continue;
            }
            if s.is_jointed(a, b) {
                continue;
            }
            // The same near-enough test the grid applies once a pair is in hand.
            let apart = sub(s.position[a], s.position[b]);
            let allowed = s.radius[a] + s.half_length[a] + s.radius[b] + s.half_length[b];
            if dot(apart, apart) > allowed * allowed {
                continue;
            }
            expected.push((a, b));
        }
    }
    expected.sort_unstable();

    assert!(
        expected.len() > 50,
        "the fixture produced only {} pairs to compare",
        expected.len(),
    );
    assert_eq!(
        got,
        expected,
        "the grid produced {} pairs where testing every one gives {}",
        got.len(),
        expected.len(),
    );
}

/// **What the grid holds out of itself is a shape of the set, not a size.** The rule is
/// [`super::broadphase::OVERSIZE`] and it is derived from the neighbourhood -- a body more
/// than half again the reach of the grid that would be left behind is cheaper asked
/// directly -- so the cases that must come out right are opposite ones: a genuine outlier
/// has to leave, and a set that is merely *graded* has to be left alone, because peeling
/// that one would take half the bodies out of the grid and test them against each other.
#[test]
fn an_outlier_leaves_the_grid_and_a_graded_set_keeps_it() {
    // `reach` is radius plus half-length, so a body of radius `r` and no length has
    // reach `r`, which is all these cases are about.
    fn held_out(reaches: &[f64]) -> Vec<u32> {
        let position: Vec<(f64, f64, f64)> = (0..reaches.len())
            .map(|i| (i as f64 * 0.01, 0.0, 0.0))
            .collect();
        let half_length = vec![0.0; reaches.len()];
        let mut grid = super::broadphase::Grid::default();
        grid.rebuild(&position, reaches, &half_length);
        grid.oversized().to_vec()
    }

    let flat: Vec<f64> = vec![1.0; 40];
    assert!(
        held_out(&flat).is_empty(),
        "a set of one size has no outlier in it and the grid is already the right grid",
    );

    let mut one_giant = flat.clone();
    one_giant.push(5.0);
    assert_eq!(
        held_out(&one_giant),
        &[40u32],
        "a body five times the rest of the set was costing the other forty the cube of \
         how much it inflated their cell",
    );

    // The break-even either side of itself, which is the whole of the criterion: below
    // it the direct test is the dearer of the two and the body belongs in the grid.
    let mut just_under = flat.clone();
    just_under.push(super::broadphase::OVERSIZE - 0.1);
    assert!(
        held_out(&just_under).is_empty(),
        "a body under the break-even is cheaper left in the grid than asked directly",
    );
    let mut just_over = flat.clone();
    just_over.push(super::broadphase::OVERSIZE + 0.1);
    assert_eq!(
        held_out(&just_over),
        &[40u32],
        "a body over the break-even is cheaper asked directly",
    );

    // Two tiers, each of which is an outlier in the grid the next one down would make.
    // The answer has to be a fixed point and not just the top of the set.
    let mut ladder = flat.clone();
    ladder.push(4.0);
    ladder.push(16.0);
    assert_eq!(
        held_out(&ladder),
        &[40u32, 41u32],
        "the four is an outlier in the grid the forty ones make, whatever the sixteen \
         above it is doing",
    );

    // Half the set twice the size of the other half. There is no outlier here, there are
    // two populations, and taking one of them out would be quadratic in half the bodies.
    let mut graded: Vec<f64> = vec![1.0; 200];
    graded.extend(std::iter::repeat_n(2.0, 200));
    assert!(
        held_out(&graded).is_empty(),
        "two hundred bodies are a population and not an outlier; see \
         `super::broadphase::oversize_cap`",
    );
    // And the bound that says so is the point at which testing them against each other
    // stops being cheaper than the pass the rebuild already makes over all of them.
    let cap = super::broadphase::oversize_cap(400);
    assert!(
        cap * cap.saturating_sub(1) / 2 <= 400 && (cap + 1) * cap / 2 > 400,
        "the cap is the largest k whose quadratic fits in one pass over the set; it is \
         {cap}",
    );
}

/// The geometry on its own, at the two cases the segment solve is easy to get wrong:
/// segments that cross without meeting, and segments that are parallel, where the system
/// is singular and any point along the overlap is equally close.
#[test]
fn the_closest_points_are_closest() {
    use super::contacts::closest_points_on_segments;

    // A horizontal segment along x, and one along z passing a metre above it.
    let (a, b) = closest_points_on_segments(
        (-1.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, -1.0),
        (0.0, 1.0, 1.0),
    );
    assert!(length(sub(a, (0.0, 0.0, 0.0))) < 1e-9, "got {a:?}");
    assert!(length(sub(b, (0.0, 1.0, 0.0))) < 1e-9, "got {b:?}");

    // Parallel, offset, and overlapping: the answer is a metre apart wherever it is taken.
    let (a, b) = closest_points_on_segments(
        (-1.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (-0.5, 1.0, 0.0),
        (1.5, 1.0, 0.0),
    );
    assert!((length(sub(b, a)) - 1.0).abs() < 1e-9, "{a:?} to {b:?}");

    // Past each other entirely: the answer is the near endpoints.
    let (a, b) = closest_points_on_segments(
        (-2.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (2.0, 0.0, 0.0),
    );
    assert!((length(sub(b, a)) - 2.0).abs() < 1e-9, "{a:?} to {b:?}");
}

/// **The same simulation twice gives the same bits.**
///
/// A colour is now solved *and applied* from whichever thread the pool handed each
/// constraint to, so the order corrections reach the body arrays in is not the program's
/// to choose any more. Floating-point addition is not associative, so if two constraints
/// in one colour could touch one body the answer would depend on that order -- and it
/// would depend on it *slightly*, which is the failure that never shows up as a crash. A
/// heap would settle differently on a busy machine than on an idle one and every other
/// test here would still pass.
///
/// So this compares raw bit patterns rather than anything with a tolerance: one run is
/// either the same double as the other or it is not. It also asserts that the run really
/// went through the thread pool, because a workload that stayed under
/// [`PARALLEL_FLOOR`] would pass this without testing anything.
#[test]
fn the_same_crowd_twice_lands_on_the_same_bits() {
    let run = || {
        let mut s = crowd(24);
        let mut widest = 0;
        for _ in 0..40 {
            s.step(DT, G, 4);
            widest = widest.max(
                s.contact_colours
                    .iter()
                    .map(|colour| colour.len())
                    .max()
                    .unwrap_or(0),
            );
        }
        let mut bits = Vec::with_capacity(s.len() * 13);
        for i in 0..s.len() {
            let p = s.position(i);
            let q = s.orientation(i);
            let v = s.velocity(i);
            let w = s.angular_velocity(i);
            for value in [
                p.0, p.1, p.2, q.w, q.x, q.y, q.z, v.0, v.1, v.2, w.0, w.1, w.2,
            ] {
                bits.push(value.to_bits());
            }
        }
        (bits, widest, s.awake_count())
    };

    let (first, widest, first_awake) = run();
    let (second, _, second_awake) = run();

    assert_eq!(
        first_awake, second_awake,
        "the two runs put a different number of bodies to sleep, so the settling test is \
         reading something other than the simulation's own state",
    );

    assert!(
        widest >= PARALLEL_FLOOR,
        "the biggest contact colour reached {widest}, under the {PARALLEL_FLOOR} at which \
         a colour goes to the thread pool -- this ran entirely on one thread and proves \
         nothing about the parallel apply",
    );
    let differing = first
        .iter()
        .zip(second.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(
        differing,
        0,
        "{differing} of {} doubles came out different on the second run of an identical \
         simulation; the solve is depending on the order the thread pool chose",
        first.len(),
    );
}

/// A slab of capsules packed closer together than their own length, on the ground, at
/// assorted angles.
///
/// Dense on purpose: the contact colouring has to produce sets of hundreds before any of
/// them crosses [`PARALLEL_FLOOR`], and a loose pile never does.
fn crowd(side: usize) -> Skeleton {
    let mut s = Skeleton::new();
    floor(&mut s, 0.0);
    for i in 0..side {
        for j in 0..side {
            let n = (i * side + j) as f64;
            let position = (
                0.18 * i as f64,
                0.12 + 0.03 * (n * 0.7).sin(),
                0.18 * j as f64,
            );
            let mut body = Body::capsule(4.0, 0.08, 0.4, position);
            body.orientation = Quaternion::from_axis_angle(
                normalized((1.0, 0.3 * (n * 0.9).sin(), 0.7 * (n * 1.3).cos())).expect("an axis"),
                0.4 * n,
            );
            s.add_body(body);
        }
    }
    s
}

// -- self collision ----------------------------------------------------------------

/// A root with two one-capsule arms at a right angle off it, whose anchors put the two
/// arms' axes 0.113 m apart while their radii sum to 0.12: the joints hold them inside
/// one another and no solve can take them out.
fn folded(into: &mut Skeleton, x: f64) {
    let root = into.add_body(Body::capsule(8.0, 0.1, 0.16, (x, 0.5, 0.0)));
    for (dx, dz) in [(1.0, 0.0), (0.0, 1.0)] {
        let mut arm = Body::capsule(4.0, 0.06, 0.25, (x + dx * 0.205, 0.5, dz * 0.205));
        arm.orientation =
            Quaternion::from_axis_angle((0.0, 1.0, 0.0), -dz * std::f64::consts::FRAC_PI_2)
                .multiply(&Quaternion::from_axis_angle(
                    (0.0, 0.0, 1.0),
                    -std::f64::consts::FRAC_PI_2,
                ));
        let arm = into.add_body(arm);
        assert!(
            into.add_joint(Joint::free_ball(
                root,
                arm,
                (dx * 0.08, 0.0, dz * 0.08),
                (0.0, 0.125, 0.0)
            )),
            "the fixture could not build its own rig"
        );
    }
}

/// **Turning self-collision off takes away a skeleton's contacts with itself, and takes
/// away nothing else.**
///
/// The failure this catches is the one the implementation invites: labelling by
/// joint-connected component and then testing the labels too loosely, so that two rigs
/// standing in each other stop colliding as well and a crowd falls through itself. The
/// third case is the guard -- the two rigs are built overlapping on purpose.
#[test]
fn self_collision_off_only_takes_away_a_skeleton_s_contacts_with_itself() {
    let mut touching = Skeleton::new();
    folded(&mut touching, 0.0);
    touching.step(DT, G, 8);
    assert!(
        touching.contact_count() > 0,
        "the fixture is meant to hold its two arms inside one another and found no contact",
    );

    let mut apart = Skeleton::new();
    folded(&mut apart, 0.0);
    apart.set_self_collision(false);
    apart.step(DT, G, 8);
    assert_eq!(
        apart.contact_count(),
        0,
        "a skeleton that may not touch itself still reported contacts with itself",
    );

    // Two of them, overlapping each other rather than themselves. The bodies of one are
    // inside the bodies of the other, and those contacts must survive.
    let mut crowd = Skeleton::new();
    folded(&mut crowd, 0.0);
    folded(&mut crowd, 0.05);
    crowd.set_self_collision(false);
    crowd.step(DT, G, 8);
    assert!(
        crowd.contact_count() > 0,
        "two separate skeletons standing inside one another stopped colliding; the \
         component labels are matching across skeletons",
    );
}

/// A body with no joints belongs to no skeleton, so it collides with everything however
/// the switch is set. Without this the labelling could give every loose body the same
/// label and a pile would pass through itself.
#[test]
fn loose_bodies_collide_whatever_self_collision_says() {
    for collide in [true, false] {
        let mut s = stack(3);
        s.set_self_collision(collide);
        // Long enough for the stack to have closed the gap it is built with and be
        // resting on itself.
        for _ in 0..30 {
            s.step(DT, G, 8);
        }
        assert!(
            s.contact_count() > 0,
            "a stack of three unjointed capsules found no contacts with self collision \
             {collide}",
        );
    }
}

// -- sleeping ---------------------------------------------------------------------

/// **A pile that has arrived stops costing anything.** The whole claim of [`super::sleep`]:
/// a heap spends nearly all of its life settled, and a settled heap that is still being
/// solved is the largest single piece of wasted work in the step.
#[test]
fn a_settled_stack_leaves_the_simulation() {
    let mut s = stack(5);
    let mut slept = None;
    for step in 1..=900 {
        s.step(DT, G, 8);
        if s.awake_count() == 0 {
            slept = Some(step);
            break;
        }
    }
    let slept = slept.unwrap_or_else(|| {
        panic!(
            "a stack of five dropped on the ground was still being solved after fifteen \
             seconds; {} of 5 bodies awake",
            s.awake_count()
        )
    });
    assert!(
        slept > 30,
        "it went to sleep after {slept} steps, which is less than the time it takes to \
         fall and stop moving -- something is calling a body still while it is still \
         arriving",
    );
}

/// **The test the whole mechanism has to pass: a sleeping pile wakes when something
/// lands on it, and the bodies underneath wake too.**
///
/// Waking only what was touched is the failure that looks right and is not: the body that
/// was hit starts moving and drives straight through the ones below it, because they are
/// no longer being solved. The island is the unit for exactly this reason.
#[test]
fn a_sleeping_stack_wakes_all_the_way_down_when_something_lands_on_it() {
    let mut s = stack(5);
    for _ in 0..900 {
        s.step(DT, G, 8);
        if s.awake_count() == 0 {
            break;
        }
    }
    assert_eq!(
        s.awake_count(),
        0,
        "the stack never settled, so this test cannot say anything about waking it",
    );
    let bottom = s.position(0);

    let falling = s.add_body(lying(Body::capsule(4.0, 0.1, 0.5, (0.0, 3.0, 0.0)), 0.0));
    // Still well clear of the stack: nothing should have been disturbed yet.
    for _ in 0..20 {
        s.step(DT, G, 8);
    }
    assert!(
        s.position(falling).1 > 2.0,
        "the fixture's body has already reached the stack, so the next assertion is vacuous",
    );
    assert_eq!(
        s.awake_count(),
        1,
        "only the falling body should be awake while it is still in the air",
    );

    // Whether each body was ever woken, rather than whether it is awake at some chosen
    // later moment. The moment is the wrong thing to ask about: a stack that is solved
    // well enough wakes, rearranges and goes back to sleep inside two seconds, and an
    // assertion about a fixed step count then fails for the solver getting better. What
    // is being claimed is that the disturbance reached the bottom, and that is a claim
    // about the whole interval.
    let mut woke = [false; 5];
    for _ in 0..120 {
        s.step(DT, G, 8);
        for (i, ever) in woke.iter_mut().enumerate() {
            *ever |= s.is_awake(i);
        }
    }
    for (i, ever) in woke.iter().enumerate() {
        assert!(
            ever,
            "body {i} of the stack was never woken after something landed on top of it; \
             the bottom of a stack is as disturbed as the top",
        );
    }
    let moved = length(sub(s.position(0), bottom));
    assert!(
        moved > 0.0,
        "the bottom body did not move at all under the impact, so nothing was actually \
         transmitted through the stack",
    );
}

/// **A settled field is one island, and driving something through one end of it does not
/// wake the other end.** The claim the island thaw could not make, and the reason
/// [`Skeleton::wake`] takes one body out of an island rather than emptying it.
///
/// The field is laid out so that it is a single island carrying no contacts: capsules lie
/// along x, so two in the same column would have to overlap to be within a broad-phase
/// reach of each other, and the half-column stagger puts every one of them within reach of
/// four in the rows either side while leaving their surfaces clear. The union-find
/// therefore joins the whole field -- asserted below rather than assumed, because a field
/// that came apart into islands would pass this test for the wrong reason.
///
/// The spacing is wide enough that a body shoved by the ram does not reach the next one
/// along and start a chain, which would be the disturbance genuinely travelling and
/// nothing for the awake set to be blamed for. What is *not* excluded is the capsule the
/// ram launches: a four-kilo body struck by a four-hundred-kilo one leaves at a few metres
/// a second and lands well down the field, and where it lands wakes something. That is
/// why what is asserted is a count rather than a distance -- a debris field has no front.
#[test]
fn a_touch_at_one_end_of_a_settled_field_does_not_wake_the_other_end() {
    const COLUMNS: usize = 10;
    const ROWS: usize = 15;
    const ALONG: f64 = 1.1;
    const ACROSS: f64 = 0.4;

    let mut s = Skeleton::new();
    floor(&mut s, 0.0);
    for row in 0..ROWS {
        for column in 0..COLUMNS {
            let stagger = if row % 2 == 0 { 0.0 } else { 0.5 * ALONG };
            s.add_body(lying(
                Body::capsule(
                    4.0,
                    0.1,
                    0.5,
                    (
                        column as f64 * ALONG + stagger,
                        0.1,
                        row as f64 * ACROSS - 0.5 * (ROWS as f64 - 1.0) * ACROSS,
                    ),
                ),
                0.0,
            ));
        }
    }
    let field = s.len();
    let ram = s.add_body(Body::capsule(400.0, 0.4, 0.6, (-2.0, 0.7, 0.0)));

    // The ram is held still until the field has gone to sleep, so that what wakes any of
    // it afterwards is the ram and nothing else.
    for _ in 0..120 {
        s.set_velocity(ram, (0.0, 0.0, 0.0));
        s.step(DT, G, 8);
        if s.awake_count() == 1 {
            break;
        }
    }
    assert_eq!(
        s.awake_count(),
        1,
        "the field never settled, so this test cannot say anything about waking it",
    );
    let island = s.island_of[0];
    assert!(
        (0..field).all(|i| s.island_of[i] == island),
        "the field settled into more than one island, so a local wake would be local \
         whatever the rule was and this test proves nothing",
    );

    for _ in 0..180 {
        let fall = s.velocity(ram).1.min(0.0);
        s.set_velocity(ram, (2.0, fall, 0.0));
        s.step(DT, G, 8);
    }

    let front = s.position(ram).0;
    assert!(
        front > 2.0,
        "the ram only reached x {front:.2}, which is not far enough into the field for \
         the far end of it to be far away",
    );
    // A third, which is a line rather than a tolerance: waking the island wakes every one
    // of them, so the two answers this can give are "all of it" and "what the ram has
    // been near", and a third is clear of both. It comes out at a fifth.
    let awake = s.awake_count() - 1;
    assert!(
        awake * 3 < field,
        "{awake} of {field} bodies are awake with the ram at x {front:.2} in a field {:.1} \
         m long: the disturbance is being read as reaching the whole island",
        (COLUMNS - 1) as f64 * ALONG,
    );
    assert!(
        awake > 0,
        "nothing at all woke up, so the ram is not touching the field and the assertion \
         above is vacuous",
    );
    // And it reaches: the disturbance is local, not absent.
    assert!(
        (0..field).any(|i| s.is_awake(i) && s.position(i).0 > front),
        "nothing in front of the ram is awake, so the field is not being ploughed at all",
    );
}

/// **A limb hanging at rest from a pinned anchor goes to sleep.**
///
/// A pinned body is never awake, so it is never *ready* either -- and the edge scan in
/// [`Skeleton::settle`] used to read "not ready" as "still moving" and disqualify whatever
/// was jointed to it. Every skeleton hung off an anchor was then held awake for ever by the
/// stillest thing in the simulation. This limb is built exactly at its own equilibrium, so
/// the assertion below that nothing is moving is not a tolerance: every velocity is bitwise
/// zero and it stayed awake for twelve thousand steps anyway.
///
/// It sleeps on the first step it is allowed to: the settling window for a body of this
/// reach is twelve steps, which is the time it would take to fall its own radius.
#[test]
fn a_limb_hanging_from_an_anchor_goes_to_sleep() {
    let mut s = Skeleton::new();
    let root = s.add_body(Body::pinned((0.0, 2.0, 0.0)));
    let mut previous = root;
    let mut anchor_a = (0.0, 0.0, 0.0);
    for i in 0..3 {
        // Each capsule hangs with its top anchor exactly on the one above it, so the whole
        // limb starts in the pose the joints already agree on.
        let body = s.add_body(Body::capsule(
            4.0,
            0.06,
            0.25,
            (0.0, 2.0 - 0.125 - 0.25 * i as f64, 0.0),
        ));
        assert!(
            s.add_joint(Joint::free_ball(
                previous,
                body,
                anchor_a,
                (0.0, 0.125, 0.0)
            )),
            "the fixture could not build its own rig",
        );
        anchor_a = (0.0, -0.125, 0.0);
        previous = body;
    }

    let mut slept = None;
    for step in 1..=600 {
        s.step(DT, G, 8);
        if s.awake_count() == 0 {
            slept = Some(step);
            break;
        }
    }
    let awake = s.awake_count();
    let fastest = (0..s.len())
        .map(|i| length(s.velocity(i)) + length(s.angular_velocity(i)))
        .fold(0.0f64, f64::max);
    assert!(
        slept.is_some(),
        "{awake} of {} bodies were still being solved after ten seconds, with the fastest \
         of them moving at {fastest:.3e}: a limb at rest on a pinned anchor is as settled \
         as anything in this module gets",
        s.len(),
    );
}

/// A sleeping body is not merely slow, it is **exactly** where it was left. Anything less
/// and a settled heap creeps for free, which is the artefact sleeping exists to remove.
#[test]
fn a_sleeping_body_does_not_move_at_all() {
    let mut s = stack(1);
    for _ in 0..900 {
        s.step(DT, G, 8);
        if s.awake_count() == 0 {
            break;
        }
    }
    assert_eq!(s.awake_count(), 0, "the body never settled");
    let (where_it_is, how_it_lies) = (s.position(0), s.orientation(0));
    for _ in 0..600 {
        s.step(DT, G, 8);
    }
    assert_eq!(
        s.position(0),
        where_it_is,
        "ten seconds asleep moved it; a sleeping body must be bit-identical, not close",
    );
    assert_eq!(s.orientation(0), how_it_lies, "and it must not have turned");
    assert_eq!(s.velocity(0), (0.0, 0.0, 0.0), "nor read back as moving");
}

/// **A body dropped on a sleeping pile lands on it rather than through it.**
///
/// The broad phase only sweeps outward from the awake set, so a sleeping body is a
/// collider that never looks around itself. If that restriction lost a pair, this is
/// where it would show: the newcomer would find nothing under it.
#[test]
fn a_body_dropped_on_a_sleeping_stack_lands_on_top_of_it() {
    let mut s = stack(3);
    for _ in 0..900 {
        s.step(DT, G, 8);
        if s.awake_count() == 0 {
            break;
        }
    }
    assert_eq!(s.awake_count(), 0, "the stack never settled");
    let top = s.position(2).1;

    let falling = s.add_body(lying(Body::capsule(4.0, 0.1, 0.5, (0.0, 3.0, 0.0)), 0.0));
    for _ in 0..300 {
        s.step(DT, G, 8);
    }
    let landed = s.position(falling).1;
    assert!(
        landed > top,
        "the body finished at {landed:.3} and the stack's top body is at {top:.3}: it \
         went through a pile that was asleep",
    );
}

/// **The same, both ways round, for a body too big to be in the grid.**
///
/// A body held out of the grid is nobody's neighbour: the neighbourhood scan reads the
/// cells, and the oversized body is in none of them, so every pair it is half of has to
/// come from its own sweep. That makes the sleeping rounds asymmetric, and both directions
/// are here because they fail differently.
///
/// * An **awake** oversized body dropped on a sleeping pile has to find the pile and wake
///   it, the way any other newcomer does.
/// * A **sleeping** oversized body has to be woken by an awake body beside it, and that is
///   the harder one: the awake body cannot see it, so nothing at all would happen unless
///   the sleeping outlier looks for itself. It reports nothing in the round it is woken in
///   -- the report comes from the round after, when it is on the frontier -- and if that
///   were wrong in the other direction the pair would be in the list twice.
#[test]
fn an_oversized_body_and_a_sleeping_stack_find_each_other() {
    let settled = |s: &mut Skeleton| {
        for _ in 0..900 {
            s.step(DT, G, 8);
            if s.awake_count() == 0 {
                return true;
            }
        }
        false
    };

    // Reach 2.0 against the stack's 0.35, so it is nearly six times the set it is landing
    // on and the grid holds it out. See `an_outlier_leaves_the_grid_and_a_graded_set_keeps_it`.
    let big = |y: f64| lying(Body::capsule(8.0, 0.5, 3.0, (0.0, y, 0.0)), 0.0);

    let mut s = stack(3);
    assert!(settled(&mut s), "the stack never settled");
    let top = s.position(2).1;
    let falling = s.add_body(big(4.0));
    for _ in 0..300 {
        s.step(DT, G, 8);
    }
    let landed = s.position(falling).1;
    assert!(
        landed > top + 0.3,
        "the oversized body finished at {landed:.3} where the stack's top body is at \
         {top:.3}: resting on the plane rather than on a pile that was asleep, so the \
         pairs its own sweep is the only source of were lost",
    );

    // And the other way about: the sleeping body is the oversized one.
    let mut s = Skeleton::new();
    floor(&mut s, 0.0);
    let lying_still = s.add_body(big(0.5));
    assert!(settled(&mut s), "the oversized body never settled");
    let rested_at = s.position(lying_still).1;
    let dropped = s.add_body(lying(Body::capsule(4.0, 0.1, 0.5, (0.0, 4.0, 0.0)), 0.0));
    for _ in 0..300 {
        s.step(DT, G, 8);
    }
    let landed = s.position(dropped).1;
    assert!(
        landed > rested_at + 0.4,
        "the newcomer finished at {landed:.3} where the sleeping body it was dropped on \
         sits at {rested_at:.3}: it went through a body the grid does not hold, which \
         nothing but that body's own sweep can wake",
    );
    assert!(
        s.awake_count() > 0 || s.position(lying_still).1 != rested_at,
        "the sleeping oversized body was never woken by what landed on it",
    );
}

/// Turning sleeping off has to give back the solver that was there before it, or the
/// feature is not a feature but a change of physics.
#[test]
fn sleeping_does_not_move_where_a_pile_ends_up() {
    let settle = |sleeping: bool| {
        let mut s = pile(40);
        s.set_sleeping(sleeping);
        for _ in 0..900 {
            s.step(DT, G, 8);
        }
        let mut height = 0.0;
        let mut footprint: f64 = 0.0;
        for i in 0..s.len() {
            height += s.position(i).1;
            footprint = footprint.max(length((s.position(i).0, 0.0, s.position(i).2)));
        }
        (height / s.len() as f64, footprint)
    };
    let (asleep_height, asleep_spread) = settle(true);
    let (awake_height, awake_spread) = settle(false);
    // Aggregates rather than positions: a pile of forty is chaotic, and two runs that
    // differ by one body's sleep step diverge in detail while staying the same heap.
    assert!(
        (asleep_height - awake_height).abs() < 0.05,
        "the pile settles at {asleep_height:.3} m with sleeping and {awake_height:.3} m \
         without it",
    );
    assert!(
        (asleep_spread - awake_spread).abs() < 0.5,
        "the pile spreads to {asleep_spread:.3} m with sleeping and {awake_spread:.3} m \
         without it",
    );
}

/// Colouring a joint as it arrives has to land on the assignment a from-scratch greedy
/// pass would have produced, or the parallelism quietly gets worse as a rig is built.
///
/// The invariant is not subtle -- greedy takes the joints in the order they were added
/// either way -- but it is the thing that would break silently if the colour bits ever
/// stopped being per-body, so it is worth stating.
#[test]
fn colouring_joints_as_they_arrive_matches_colouring_them_all_at_once() {
    let mut s = Skeleton::new();
    for i in 0..40 {
        rig(&mut s, i as f64 * 0.4);
    }

    let mut taken: Vec<Vec<usize>> = vec![Vec::new(); s.len()];
    let mut expected: Vec<Vec<usize>> = Vec::new();
    for (index, joint) in s.joints().iter().enumerate() {
        let (a, b) = joint.bodies();
        let mut colour = 0;
        while taken[a].contains(&colour) || taken[b].contains(&colour) {
            colour += 1;
        }
        taken[a].push(colour);
        taken[b].push(colour);
        if colour >= expected.len() {
            expected.resize_with(colour + 1, Vec::new);
        }
        expected[colour].push(index);
    }

    assert_eq!(
        s.colours().len(),
        expected.len(),
        "incremental colouring used {} colours where a full pass uses {}; the colour \
         count is what decides how parallel the solve can be",
        s.colours().len(),
        expected.len(),
    );
    assert_eq!(s.colours(), expected.as_slice());
}

/// A stack of `count` capsules lying flat on the ground, each resting on the one below.
/// The smallest arrangement where "the bodies underneath" means anything.
fn stack(count: usize) -> Skeleton {
    let mut s = Skeleton::new();
    floor(&mut s, 0.0);
    for i in 0..count {
        s.add_body(lying(
            Body::capsule(4.0, 0.1, 0.5, (0.0, 0.11 + 0.21 * i as f64, 0.0)),
            0.0,
        ));
    }
    s
}

/// A pinned root with two chains of three hung off it, which is enough joint degree for
/// greedy colouring to have to make a choice.
fn rig(into: &mut Skeleton, x: f64) {
    let root = into.add_body(Body::pinned((x, 2.0, 0.0)));
    for side in [-1.0f64, 1.0] {
        let mut previous = root;
        for i in 0..3 {
            let body = into.add_body(Body::capsule(
                3.0,
                0.05,
                0.3,
                (x + side * 0.1, 1.7 - 0.35 * i as f64, 0.0),
            ));
            assert!(
                into.add_joint(Joint::free_ball(
                    previous,
                    body,
                    (0.0, -0.15, 0.0),
                    (0.0, 0.15, 0.0)
                )),
                "the fixture could not build its own rig"
            );
            previous = body;
        }
    }
}

/// A pinned root with `links` capsules hanging off it in a line.
fn chain(links: usize) -> Skeleton {
    let mut s = Skeleton::new();
    let root = s.add_body(Body::pinned((0.0, 3.0, 0.0)));
    let mut previous = root;
    for i in 0..links {
        let y = 3.0 - 0.4 * (i as f64 + 1.0);
        let link = s.add_body(Body::capsule(3.0, 0.05, 0.35, (0.0, y, 0.0)));
        assert!(
            s.add_joint(Joint::free_ball(
                previous,
                link,
                if i == 0 {
                    (0.0, 0.0, 0.0)
                } else {
                    (0.0, -0.2, 0.0)
                },
                (0.0, 0.2, 0.0),
            )),
            "the fixture could not build its own rig"
        );
        previous = link;
    }
    s
}

/// The ground plane, tilted by `tilt` radians about z so a body laid on it is on a
/// slope of that angle.
fn floor(s: &mut Skeleton, tilt: f64) {
    s.set_ground((-tilt.sin(), tilt.cos(), 0.0), 0.0);
}

/// The same body, turned to lie along x and then tilted by `tilt` about z. A body's
/// length is down its own +Y, so this is the quarter turn that puts it on its side.
fn lying(mut body: Body, tilt: f64) -> Body {
    body.orientation =
        Quaternion::from_axis_angle((0.0, 0.0, 1.0), tilt - std::f64::consts::FRAC_PI_2);
    body
}

/// How far a capsule laid on a slope of `angle` travels down it in two seconds, after
/// half a second to settle onto the surface.
fn slid_down(angle: f64, friction: f64, iterations: usize) -> f64 {
    const R: f64 = 0.1;
    let mut s = Skeleton::new();
    s.set_friction(friction);
    floor(&mut s, angle);

    // Placed on the surface rather than dropped, so what is measured is the slope and
    // the friction rather than the energy of an impact.
    let up = (-angle.sin(), angle.cos(), 0.0);
    let start = scale(up, R + 0.002);
    let body = s.add_body(lying(Body::capsule(4.0, R, 0.5, start), angle));

    for _ in 0..30 {
        s.step(DT, G, iterations);
    }
    let settled = s.position(body);
    for _ in 0..120 {
        s.step(DT, G, iterations);
    }
    length(sub(s.position(body), settled))
}

/// A floor and `count` capsules dropped onto it in a loose heap, at assorted angles so
/// the pile has to resolve crossings and line contacts both.
fn pile(count: usize) -> Skeleton {
    let mut s = Skeleton::new();
    floor(&mut s, 0.0);
    for i in 0..count {
        let n = i as f64;
        // Spread across a small patch and stacked up, so they fall onto each other.
        let position = (
            0.30 * (n * 1.7).sin(),
            0.2 + 0.11 * n,
            0.30 * (n * 2.3).cos(),
        );
        let mut body = Body::capsule(4.0, 0.08, 0.4, position);
        body.orientation = Quaternion::from_axis_angle(
            normalized((1.0, 0.3 * (n * 0.9).sin(), 0.7 * (n * 1.3).cos())).expect("an axis"),
            0.4 * n,
        );
        s.add_body(body);
    }
    s
}

/// **The third correction kind changes the speed and not the place.**
///
/// This is the invariant [`scatter::Bodies::apply_velocity`] exists for and the one its
/// `unsafe` rests on being about: it writes `prev_position` and `prev_orientation` and
/// nothing else, so the body is exactly where the positional solve left it and the
/// velocity the step reads out of it is not. If it ever moved `position`, the velocity
/// pass would be a positional correction in disguise -- and
/// `a_body_dropped_on_a_sleeping_stack_lands_on_top_of_it` is the law that would catch it
/// a long way downstream, which is why it is asserted directly here.
///
/// It asserts the arithmetic too, not merely that something moved: the impulse is chosen
/// so the answer is a round number, and the read-back is done exactly as
/// [`Skeleton::read_velocities`] does it.
#[test]
fn a_velocity_correction_changes_the_speed_and_not_the_place() {
    const DT: f64 = 1.0 / 60.0;
    let mass = 4.0;
    let pose = Pose {
        position: (1.0, 2.0, 3.0),
        orientation: Quaternion::from_axis_angle((0.0, 0.0, 1.0), 0.7),
        inv_mass: 1.0 / mass,
        inv_inertia: (1.0 / 0.5, 1.0 / 0.5, 1.0 / 0.5),
        world_inv_inertia: SymMat3::of(
            Quaternion::from_axis_angle((0.0, 0.0, 1.0), 0.7),
            (1.0 / 0.5, 1.0 / 0.5, 1.0 / 0.5),
        ),
    };

    let mut position = vec![pose.position];
    let mut orientation = vec![pose.orientation];
    // Where it came from: a body travelling at 1 m/s along x and not turning.
    let mut prev_position = vec![sub(pose.position, (DT, 0.0, 0.0))];
    let mut prev_orientation = vec![pose.orientation];

    // An impulse of `mass * 0.5` along -x, at the centre, is a velocity change of half a
    // metre a second backwards and no turn at all: see [`Charge::Still`], where the
    // impulse is at the positional scale and the two `dt`s have cancelled.
    let mut correction = Correction::none();
    correction.body = 0;
    accumulate(
        &mut correction,
        &pose,
        (0.0, 0.0, 0.0),
        (-0.5 * mass * DT, 0.0, 0.0),
        Charge::Still,
    );

    {
        let bodies = Bodies::of(
            &mut position,
            &mut orientation,
            &mut prev_position,
            &mut prev_orientation,
        );
        // SAFETY: one body, one correction, one thread. The disjointness the parallel case
        // needs is trivially satisfied, which is the point of testing the invariant here
        // rather than through a colour.
        unsafe { bodies.apply_velocity([correction, Correction::none()]) };
    }

    assert_eq!(
        position[0], pose.position,
        "a velocity correction moved the body; it may only move where the body came from",
    );
    assert_eq!(
        orientation[0], pose.orientation,
        "a velocity correction turned the body; it may only turn where the body came from",
    );

    let read = scale(sub(position[0], prev_position[0]), 1.0 / DT);
    assert!(
        (read.0 - 0.5).abs() < 1e-12 && read.1.abs() < 1e-12 && read.2.abs() < 1e-12,
        "a body at 1 m/s given half a metre a second backwards reads back at {read:?}, \
         where it should read exactly (0.5, 0, 0)",
    );

    // And a couple at an arm turns it without moving it, by the same rule.
    let mut correction = Correction::none();
    correction.body = 0;
    accumulate(
        &mut correction,
        &pose,
        (0.0, 0.25, 0.0),
        (0.0, 0.0, 0.2 * DT),
        Charge::Still,
    );
    let before = (position[0], orientation[0]);
    {
        let bodies = Bodies::of(
            &mut position,
            &mut orientation,
            &mut prev_position,
            &mut prev_orientation,
        );
        // SAFETY: as above.
        unsafe { bodies.apply_velocity([correction, Correction::none()]) };
    }
    assert_eq!(
        (position[0], orientation[0]),
        before,
        "an angular velocity correction moved or turned the body",
    );
    let spun = turned_since(orientation[0], prev_orientation[0]);
    assert!(
        length(spun) > 1e-9,
        "an angular velocity correction left the body reading as not turning at all",
    );
}

/// **A disturbance at one end of a sleeping chain travels along the joints.**
///
/// The one edge neither waking rule can cross. [`Skeleton::find_pairs`] wakes what a moving
/// body comes within reach of and [`Skeleton::wake_touched`] wakes what a contact names, and
/// **a jointed pair is in neither list**: the broad phase rejects one on purpose, because two
/// bones either side of an elbow overlap permanently and testing them is wasted work. So a
/// joint has no proximity channel and no touch channel, and if [`Skeleton::wake`] does not
/// walk it there is nothing left.
///
/// What that cost, measured on the commit this was written against: the five bones between
/// read `awake` as false at every one of six hundred stirred steps, and the bone next to the
/// stirred one was **dragged 1.56 m while asleep** -- because a live joint applies its
/// correction to both ends, and the sleeping end has no ground contact under it, since the
/// plane is only sampled for bodies that are awake. That is the mechanism behind the bones
/// that used to come to rest below the ground, and it is why the jointed component is the
/// unit of sleeping as well as of waking. See [`Skeleton::settle`].
///
/// # Both halves are asserted, because either alone passes for the wrong reason
///
/// That the chain wakes, and that **the pinned root does not**: a body of infinite mass
/// carries nothing across, so a walk that ran through one would weld every rig hanging off a
/// shared anchor into a single set that can only wake together. That is the same rule that
/// already keeps a pinned body out of an island.
#[test]
fn a_joint_carries_a_disturbance_into_a_sleeping_body() {
    const LINKS: usize = 6;

    let mut s = Skeleton::new();
    s.set_ground((0.0, 1.0, 0.0), 0.0);
    let root = s.add_body(Body::pinned((0.0, 3.0, 0.0)));
    let mut previous = root;
    let mut chain = vec![root];
    for i in 0..LINKS {
        let link = s.add_body(Body::capsule(
            4.0,
            0.06,
            0.12,
            (0.0, 3.0 - 0.25 - 0.25 * i as f64, 0.0),
        ));
        assert!(s.add_joint(Joint::free_ball(
            previous,
            link,
            (0.0, -0.125, 0.0),
            (0.0, 0.125, 0.0),
        )));
        previous = link;
        chain.push(link);
    }

    // Hanging straight down at its own equilibrium, so it settles rather than swings.
    for step in 1..=900 {
        s.step(DT, G, 8);
        if s.awake_count() == 0 {
            break;
        }
        assert!(
            step < 900,
            "the chain never went to sleep, so there is nothing here to be woken",
        );
    }

    let far = *chain.last().expect("a chain of six");
    let before: Vec<(f64, f64, f64)> = chain.iter().map(|&i| s.position(i)).collect();
    for _ in 0..120 {
        s.set_angular_velocity(far, (0.0, 0.0, 6.0));
        s.step(DT, G, 8);
    }

    for (n, &i) in chain.iter().enumerate().skip(1) {
        assert!(
            s.is_awake(i),
            "link {n} of {LINKS} is still asleep after the far end of its own chain was \
             stirred for two seconds; nothing can reach it, because the broad phase does \
             not pair a jointed couple",
        );
    }
    assert!(
        !s.is_awake(root),
        "the pinned root woke up, which means the walk runs through a body of infinite \
         mass -- every rig on a shared anchor would then be one thing that wakes at once",
    );
    // And it is woken rather than dragged: a body that is being moved while asleep is the
    // defect this is really about, and it shows up as a link that has travelled a long way.
    for (n, &i) in chain.iter().enumerate() {
        let moved = length(sub(s.position(i), before[n]));
        assert!(
            moved < 0.5,
            "link {n} moved {moved:.4} m, which is most of the chain's own length: it is \
             being dragged by the joint rather than simulated",
        );
    }
}

// -- what a body is carrying ------------------------------------------------------

/// **The load accessor is calibrated, and this is the calibration.** A capsule lying on
/// the plane and carrying nothing but itself reads its own weight -- not something
/// proportional to it, the number itself.
///
/// That is the derivation in [`Skeleton::normal_load`] run backwards. The body sags
/// `g dt^2` into the plane in a step, the plane drives exactly that back out, so the
/// impulse is `m g dt^2` in the solver's `correction = impulse * inv_mass` convention;
/// dividing by the step twice -- once to reach momentum, once to reach a mean force --
/// leaves `m g`. If the accessor ever reports a raw impulse, or divides once, or sums
/// `normal` instead of `driven`, this number moves and nothing else here would notice.
///
/// **And a body that has gone to sleep reads zero**, which is not a defect but is worth
/// stating where a caller will find it: a step that does not solve a body drives nothing
/// into it, so what this reports is load *arriving*, and a caller whose rule has to see a
/// static load has to keep the bodies awake to see it.
#[test]
fn a_body_resting_on_the_ground_reads_its_own_weight() {
    const MASS: f64 = 4.0;
    let weight = MASS * length(G);

    // Eight draws a relative 1e-12 apart, because one draw of anything that has been
    // through the solve says nothing about the next.
    for draw in 0..16 {
        let mut s = Skeleton::new();
        floor(&mut s, 0.0);
        s.set_sleeping(false);
        let body = s.add_body(lying(
            Body::capsule(
                MASS,
                0.1,
                0.5,
                (0.0, 0.11 * (1.0 + draw as f64 * 1e-12), 0.0),
            ),
            0.0,
        ));
        assert_eq!(
            s.normal_load(body),
            0.0,
            "a body that has never been stepped is carrying something",
        );
        for _ in 0..300 {
            s.step(DT, G, 8);
        }
        let load = s.normal_load(body);
        assert!(
            (load - weight).abs() < 0.01 * weight,
            "draw {draw}: a capsule lying on the plane reads {load:.4} N where its own \
             weight is {weight:.4} N",
        );
    }

    // The same body left to fall asleep. Nothing is being solved, so nothing is being
    // driven into it, and the load it reports is zero rather than stale.
    let mut s = stack(1);
    for _ in 0..900 {
        s.step(DT, G, 8);
    }
    assert_eq!(s.awake_count(), 0, "the fixture did not settle");
    assert_eq!(
        s.normal_load(0),
        0.0,
        "a sleeping body is reporting a load out of a step that never ran",
    );
}

/// **A body with weight on it reads the weight**, and the figure is the one the statics
/// gives rather than merely a larger number.
///
/// A column of three identical capsules: the bottom one is pressed by the plane carrying
/// all three and by the contact above carrying two, so it sums `(m + 2 * 2m) g = 5 m g`.
/// The middle one sums `(2m + m) g = 3 m g` and the top one its own `m g`. That the three
/// come out 5 : 3 : 1 is what says the accessor is adding up normal forces and not
/// something that merely grows with a pile.
///
/// The bottom is also five times what the same capsule reads lying by itself, which is
/// the "rises sharply" half of the claim, stated as a ratio the statics fixes rather than
/// as a number that happens to be big.
///
/// **Over a window rather than at a step**, because what the statics fixes is the mean.
/// A column left awake jostles -- the module header has the whole account of why -- and
/// the instantaneous normal force on the bottom body swings with it: sampled at single
/// steps 900, 1200 and 1500 the same fixture reads 183, 195 and 105 N. Averaged over six
/// hundred steps it reads 4.995, 2.995 and 0.998 of a body's weight on all eight draws,
/// which is the statics to a part in a thousand.
#[test]
fn a_body_under_a_pile_reads_what_the_pile_weighs() {
    const MASS: f64 = 4.0;
    const WINDOW: usize = 600;
    let weight = MASS * length(G);

    for draw in 0..16 {
        let nudge = 1.0 + draw as f64 * 1e-12;
        let mut s = Skeleton::new();
        floor(&mut s, 0.0);
        s.set_sleeping(false);
        for k in 0..3 {
            s.add_body(lying(
                Body::capsule(MASS, 0.1, 0.5, (0.0, (0.11 + 0.21 * k as f64) * nudge, 0.0)),
                0.0,
            ));
        }
        for _ in 0..600 {
            s.step(DT, G, 8);
        }
        let mut total = [0.0f64; 3];
        for _ in 0..WINDOW {
            s.step(DT, G, 8);
            for (i, sum) in total.iter_mut().enumerate() {
                *sum += s.normal_load(i);
            }
        }
        for (i, share) in [5.0, 3.0, 1.0].into_iter().enumerate() {
            let want = share * weight;
            let load = total[i] / WINDOW as f64;
            assert!(
                (load - want).abs() < 0.01 * want,
                "draw {draw}: body {i} of a column of three carries a mean {load:.2} N \
                 where the statics puts {share} of a body's weight, {want:.2} N, on it",
            );
        }
    }
}

/// **The number rises the way an impact does.** A body four times as heavy dropped on to
/// a resting capsule from a metre: the peak load is a hundred times what the capsule was
/// reading before it arrived, and comfortably past the arriving body's own weight, which
/// is the lower bound the mechanics gives -- a body still moving when it lands is being
/// stopped as well as held, and being stopped is the larger half.
#[test]
fn a_body_landed_on_reads_far_more_than_it_was() {
    const MASS: f64 = 4.0;
    const HEAVY: f64 = 16.0;
    let mut s = Skeleton::new();
    floor(&mut s, 0.0);
    s.set_sleeping(false);
    let low = s.add_body(lying(Body::capsule(MASS, 0.1, 0.5, (0.0, 0.11, 0.0)), 0.0));
    for _ in 0..300 {
        s.step(DT, G, 8);
    }
    let resting = s.normal_load(low);

    s.add_body(lying(Body::capsule(HEAVY, 0.1, 0.5, (0.0, 1.2, 0.0)), 0.0));
    let mut peak: f64 = 0.0;
    for _ in 0..120 {
        s.step(DT, G, 8);
        peak = peak.max(s.normal_load(low));
    }
    assert!(
        peak > 10.0 * resting && peak > HEAVY * length(G),
        "a body four times its mass landed on it from a metre and the load went from \
         {resting:.1} N to a peak of {peak:.1} N, which is neither ten times what it was \
         nor past the {:.1} N the arriving body weighs",
        HEAVY * length(G),
    );
}

/// **A badly placed body is not a crushed one**, and this is the test that says the
/// accessor sums the right one of [`Spent`]'s two totals.
///
/// Two capsules spawned deeply inside one another are separated by an enormous normal
/// impulse -- a third of a metre of overlap removed in a single step -- and *nothing is
/// pressing on either of them*. `Spent::normal` counts the whole of that push and would
/// report a spawn as the hardest crush in the scene; `Spent::driven` counts only the
/// overlap the step itself drove, which for an inherited one is zero. See
/// [`solve_contact_normal`], where the split is taken.
#[test]
fn an_overlapping_spawn_is_not_a_crushed_body() {
    let mut s = Skeleton::new();
    s.set_sleeping(false);
    let a = s.add_body(Body::capsule(4.0, 0.2, 0.4, (0.0, 0.0, 0.0)));
    let b = s.add_body(Body::capsule(4.0, 0.2, 0.4, (0.05, 0.0, 0.0)));
    let overlap = 0.4 - 0.05;

    // No gravity and no plane, so the only thing either body can be carrying is the other.
    let opened = {
        let before = length(sub(s.position(b), s.position(a)));
        s.step(DT, (0.0, 0.0, 0.0), 8);
        length(sub(s.position(b), s.position(a))) - before
    };
    assert!(
        opened > 0.5 * overlap,
        "the fixture did not actually separate: one step opened {opened:.4} m of an \
         overlap of {overlap:.4} m, so there was no large normal impulse to be confused \
         by",
    );
    for i in [a, b] {
        assert_eq!(
            s.normal_load(i),
            0.0,
            "recovering from a spawn overlap read as a load on body {i}",
        );
    }

    for _ in 0..30 {
        s.step(DT, (0.0, 0.0, 0.0), 8);
        for i in [a, b] {
            assert_eq!(s.normal_load(i), 0.0, "body {i} is still reading a load");
        }
    }
}

// -- retirement -------------------------------------------------------------------

/// **Retiring a bone in the middle of a limb lets the far part come away**, and leaves the
/// near part hanging.
///
/// This is the whole claim of taking the joints with the body: a smashed bone that still
/// anchors its neighbours is wrong, so the two joints that named it go and the far half is
/// free -- while every joint that did not name it is untouched, so the near half is still
/// a limb and still on the root.
///
/// "Unaffected" is stated as *still jointed and still hanging* rather than as bit-equality
/// with an uncut limb, which would be the wrong claim: the near part was carrying the far
/// part's weight, so taking the far part away changes what it is holding, and it should
/// move. What may not change is that it is attached.
#[test]
fn retiring_a_bone_in_a_limb_lets_the_far_part_come_away() {
    const LINKS: usize = 5;
    const CUT: usize = 3;
    // Half the segment at each end, which is where [`limb`] puts the anchors.
    const ANCHOR: f64 = 0.175;

    let mut s = limb(LINKS);
    for _ in 0..120 {
        s.step(DT, G, 8);
    }
    let fell_from = s.position(CUT + 1).1;

    assert_eq!(s.joints().len(), LINKS);
    assert!(s.retire(CUT), "the bone refused to be retired");
    assert_eq!(
        s.joints().len(),
        LINKS - 2,
        "retiring a bone in the middle of a limb left one of its two joints behind",
    );
    assert!(!s.retire(CUT), "a body was retired twice");

    for _ in 0..120 {
        s.step(DT, G, 8);
    }

    // The near part is still a limb: every surviving joint's two anchors are still one
    // point, including the one between the root and the first bone.
    for joint in s.joints() {
        let (a, b) = joint.bodies();
        let Joint::Ball {
            anchor_a, anchor_b, ..
        } = *joint
        else {
            unreachable!("the fixture is ball joints");
        };
        let at_a = add(s.position(a), s.orientation(a).rotate_point(anchor_a));
        let at_b = add(s.position(b), s.orientation(b).rotate_point(anchor_b));
        let gap = length(sub(at_a, at_b));
        assert!(
            gap < 0.01,
            "the joint between bodies {a} and {b} opened by {gap:.4} m; retiring a bone \
             elsewhere disturbed a joint that never named it",
        );
    }
    // And it is still hanging off the root rather than falling with the far part: the
    // furthest near bone cannot be below the root by more than the chain that holds it.
    let reach = 2.0 * ANCHOR * CUT as f64;
    let hangs = s.position(0).1 - s.position(CUT - 1).1;
    assert!(
        hangs < reach + 0.01,
        "the near part hangs {hangs:.3} m below the root where its chain is {reach:.3} m \
         long; it came off",
    );

    // The far part: nothing holds it up any more, so it falls freely. Two seconds is
    // `0.5 g t^2 = 0.33 m` from rest, and it started with whatever the limb had given it,
    // so the bound is one-sided.
    let fell = fell_from - s.position(CUT + 1).1;
    assert!(
        fell > 0.3,
        "the far part of the limb fell {fell:.3} m in two seconds, where a body released \
         from rest falls 0.33 m; the retired bone is still holding it up",
    );
    // It fell as a piece, not as loose parts: the joint between the two far bones is one
    // of the ones checked above, and this is the distance that would have grown if it had
    // been dropped instead.
    let apart = length(sub(s.position(CUT + 1), s.position(LINKS)));
    assert!(
        apart < 2.0 * ANCHOR * (LINKS - CUT) as f64 + 0.01,
        "the far part came apart as well as coming away: its ends are {apart:.3} m apart",
    );
}

/// **A retired body takes no contacts**: something dropped where it was passes through.
///
/// Not "is solved and produces no correction" -- it is never offered to the narrow phase
/// at all, because [`Skeleton::retire`] takes its radius away and the broad phase's grid
/// holds only bodies with one. The visible consequence is the one a caller cares about:
/// the place it occupied is empty.
#[test]
fn a_retired_body_takes_no_contacts() {
    let mut s = stack(1);
    for _ in 0..300 {
        s.step(DT, G, 8);
    }
    let resting = s.position(0).1;
    assert!(s.retire(0));

    // Dropped straight on to where it was lying.
    let over = s.add_body(lying(
        Body::capsule(4.0, 0.1, 0.5, (0.0, resting + 0.8, 0.0)),
        0.0,
    ));
    for _ in 0..600 {
        s.step(DT, G, 8);
        assert!(
            !s.contacts.iter().any(|c| c.a == 0 || c.b == 0),
            "the narrow phase produced a contact on a retired body",
        );
        assert!(
            !s.ground_contacts.iter().any(|g| g.body == 0),
            "the plane produced a contact on a retired body",
        );
    }

    let landed = s.position(over).1;
    assert!(
        (landed - resting).abs() < 1e-3,
        "the dropped body came to rest at {landed:.4} m where the plane is at \
         {resting:.4} m; it landed on the body that was retired",
    );
}

/// **Taking a body out from under a sleeping stack drops what it was holding up.**
///
/// The one disturbance the broad phase cannot see coming. Everything else that wakes a
/// sleeping body is something arriving -- a body that has moved comes within reach, or a
/// contact is made -- and both of those are written where they happen. A retirement is the
/// opposite: nothing arrives, a collider that was there stops being there, and the bodies
/// resting on it are still and surrounded by bodies that are still. Left to the rules in
/// [`Skeleton::find_pairs`] and [`Skeleton::wake_touched`] they would stay asleep in the
/// air, since a settled stack carries no contacts to lose and there is nothing moving
/// nearby to reach them.
///
/// So [`Skeleton::retire`] wakes the island rather than the body, and this is the guard on
/// that. It is stated over a stack that is **provably asleep first**: the assert on
/// `awake_count` is not a sanity check, it is the whole premise, because a stack that is
/// still awake would pass the fall test under any waking rule at all.
#[test]
fn taking_a_body_out_from_under_a_sleeping_stack_drops_it() {
    let mut s = stack(3);
    // Somewhere else entirely, something that never stops: it keeps the step running and
    // the broad phase rebuilding, so the pair list never holds a stale record of the
    // stack's neighbourhood. Without it the stack's last pairs survive from the step it
    // fell asleep on and retirement finds its neighbours by accident.
    let elsewhere = s.add_body(Body::capsule(4.0, 0.1, 0.5, (50.0, 0.11, 0.0)));
    let mut slept = usize::MAX;
    for step in 0..3000 {
        s.set_velocity(elsewhere, (2.0, s.velocity(elsewhere).1, 0.0));
        s.step(DT, G, 8);
        if s.awake_count() == 1 {
            slept = step;
            break;
        }
    }
    assert!(
        slept != usize::MAX,
        "the stack never went to sleep, so the test cannot say anything about waking it",
    );

    // Steps after it slept, so the pair list is one the broad phase built with the stack
    // already out of it. Without these the stack's own pairs survive from the step it fell
    // asleep on -- the broad phase runs at the top of a step and the settling test at the
    // bottom -- and retirement would find its neighbours by an accident of timing.
    for _ in 0..30 {
        s.set_velocity(elsewhere, (2.0, s.velocity(elsewhere).1, 0.0));
        s.step(DT, G, 8);
    }
    assert_eq!(s.awake_count(), 1, "the stack woke up on its own");

    let above = s.position(2).1;
    assert!(s.retire(0), "the bottom of the stack refused to be retired");
    // Two seconds, which is six times the 0.33 m of free fall the drop needs.
    for _ in 0..120 {
        s.set_velocity(elsewhere, (2.0, s.velocity(elsewhere).1, 0.0));
        s.step(DT, G, 8);
    }

    // It had one body's diameter under it and now has none.
    let fell = above - s.position(2).1;
    assert!(
        fell > 0.15,
        "the stack fell asleep at step {slept}, the body under it was retired, and \
         two seconds later the top had fallen {fell:.4} m of the 0.21 m that was \
         taken out from under it; it is asleep in mid air",
    );
}

/// **A retired body never wakes and never appears in a colour.**
///
/// Never wakes is what makes it free: every sweep in the step walks the awake set, so a
/// body that cannot be in it costs nothing per step rather than costing a test. Never
/// coloured is the other half -- a colour is a set of constraints solved in parallel, and
/// a retired body has no constraints of any kind to be in one.
///
/// Stated over a scene that is actively trying to wake it: the retired body is in the
/// middle of a stack, and bodies keep landing on what is left.
#[test]
fn a_retired_body_never_wakes_and_never_appears_in_a_colour() {
    let mut s = stack(3);
    for _ in 0..300 {
        s.step(DT, G, 8);
    }
    assert!(s.retire(1), "the middle of the stack refused to be retired");
    assert!(s.is_retired(1) && !s.is_retired(0) && !s.is_retired(2));

    // **And the caller cannot undo it.** Retirement is permanent by definition, so every
    // door back in is shut: writing the body, pushing it, waking it by hand, or anchoring
    // a new joint to it. Without this a retired body could be given a shape and a mass
    // again and would rejoin the solve with no joints and no history.
    let was = s.body(1);
    s.set_body(1, Body::capsule(4.0, 0.1, 0.5, (0.0, 5.0, 0.0)));
    s.set_velocity(1, (9.0, 9.0, 9.0));
    s.set_angular_velocity(1, (9.0, 9.0, 9.0));
    s.wake(1);
    s.wake_all();
    assert_eq!(
        s.body(1),
        was,
        "a retired body was written back into the solve"
    );
    assert!(!s.is_awake(1), "a retired body was woken by hand");
    assert!(
        !s.add_joint(Joint::free_ball(0, 1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))),
        "a joint was anchored to a retired body",
    );

    for step in 0..900 {
        if step % 150 == 0 {
            s.add_body(lying(Body::capsule(4.0, 0.1, 0.5, (0.0, 1.4, 0.0)), 0.0));
        }
        s.step(DT, G, 8);

        assert!(!s.is_awake(1), "a retired body woke up at step {step}");
        assert!(!s.ready.get(1), "a retired body was found ready to sleep");
        for (colour, set) in s.colours().iter().enumerate() {
            for &k in set {
                let (a, b) = s.joints()[k].bodies();
                assert!(
                    a != 1 && b != 1,
                    "joint colour {colour} names a retired body",
                );
            }
        }
        for (colour, set) in s.contact_colours.iter().enumerate() {
            for &k in set {
                let c = s.contacts[k];
                assert!(
                    c.a != 1 && c.b != 1,
                    "contact colour {colour} names a retired body",
                );
            }
        }
        for &k in s.ground_colours.iter() {
            assert!(
                s.ground_contacts[k].body != 1,
                "the ground colour names a retired body",
            );
        }
    }
}

/// **Whatever was resting on it wakes.** A body that has stopped has stopped *because* of
/// what is under it; take that away without telling it and it stays frozen in mid-air for
/// as long as nothing else touches it.
///
/// The fixture is a stack that has gone all the way to sleep, so there is no other
/// disturbance to confuse it with: the whole skeleton is out of the step, the bottom body
/// is retired, and the two above it have to be back in.
#[test]
fn retiring_a_body_wakes_what_was_resting_on_it() {
    let mut s = stack(3);
    let mut slept = None;
    for step in 1..=3000 {
        s.step(DT, G, 8);
        if s.awake_count() == 0 {
            slept = Some(step);
            break;
        }
    }
    assert!(
        slept.is_some(),
        "the stack never settled, so there is nothing to wake"
    );
    let was = [s.position(1).1, s.position(2).1];

    assert!(s.retire(0), "the bottom of the stack refused to be retired");
    assert!(
        s.is_awake(1) && s.is_awake(2),
        "the bodies resting on the retired one are still asleep: {} of {} awake",
        s.awake_count(),
        s.len(),
    );

    for _ in 0..300 {
        s.step(DT, G, 8);
    }
    for (n, before) in was.iter().enumerate() {
        let i = n + 1;
        assert!(
            s.position(i).1 < before - 0.15,
            "body {i} was resting on the retired one at {before:.3} m and is still at \
             {:.3} m; it never found out the support had gone",
            s.position(i).1,
        );
    }
}

/// A limb of `links` capsules hung off a pinned root by ball joints, in space rather than
/// over a plane, so that what a retirement does is the only thing happening to it.
fn limb(links: usize) -> Skeleton {
    let mut s = Skeleton::new();
    // No self-collision: the question is what the joints do, and a limb that folds onto
    // itself would answer it with contacts.
    s.set_self_collision(false);
    s.set_sleeping(false);
    let mut previous = s.add_body(Body::pinned((0.0, 4.0, 0.0)));
    for i in 0..links {
        let body = s.add_body(Body::capsule(
            3.0,
            0.05,
            0.3,
            (0.0, 3.7 - 0.35 * i as f64, 0.0),
        ));
        assert!(
            s.add_joint(Joint::free_ball(
                previous,
                body,
                (0.0, -0.175, 0.0),
                (0.0, 0.175, 0.0)
            )),
            "the fixture could not build its own rig"
        );
        previous = body;
    }
    s
}

/// **Retiring a body leaves the colouring in the state it would have been built in**, and
/// a joint added afterwards is still coloured in constant time against a truth.
///
/// This is the invariant the incremental path rests on: `add_joint` decides a colour from
/// two bitmasks alone, which is only right if those bitmasks describe the assignment
/// `colours` actually holds. A removal that cleared the sets without clearing the bits,
/// or replayed them in a different order, would leave the two disagreeing -- and the
/// damage would be a quietly worse colour count rather than a wrong answer, which is the
/// kind of thing no simulation test catches.
///
/// Stated against the same from-scratch greedy pass
/// `colouring_joints_as_they_arrive_matches_colouring_them_all_at_once` uses, run over
/// the joints that survived, and with more joints added after the retirement so that the
/// incremental path has to work from what the replay left behind.
#[test]
fn colouring_after_a_retirement_matches_colouring_what_is_left() {
    let mut s = Skeleton::new();
    for i in 0..12 {
        rig(&mut s, i as f64 * 0.4);
    }
    // A rig is a pinned root with two chains of three, so this is a root and the middle
    // of one of its limbs -- the two shapes whose removal frees a different number of
    // colours.
    assert!(s.retire(0));
    assert!(s.retire(9));

    // And then more joints, which have to be coloured against what the replay left.
    for i in 0..6 {
        let a = 14 + i * 3;
        let b = 15 + i * 3;
        assert!(s.add_joint(Joint::free_ball(a, b, (0.0, -0.15, 0.0), (0.0, 0.15, 0.0))));
    }

    let mut taken: Vec<Vec<usize>> = vec![Vec::new(); s.len()];
    let mut expected: Vec<Vec<usize>> = Vec::new();
    for (index, joint) in s.joints().iter().enumerate() {
        let (a, b) = joint.bodies();
        assert!(
            !s.is_retired(a) && !s.is_retired(b),
            "joint {index} still names a retired body",
        );
        let mut colour = 0;
        while taken[a].contains(&colour) || taken[b].contains(&colour) {
            colour += 1;
        }
        taken[a].push(colour);
        taken[b].push(colour);
        if colour >= expected.len() {
            expected.resize_with(colour + 1, Vec::new);
        }
        expected[colour].push(index);
    }

    assert_eq!(
        s.colours(),
        expected.as_slice(),
        "after a retirement the colouring is not the one a full greedy pass over the \
         surviving joints would have produced",
    );
}

/// **A hinge reads the same angle whichever way the world is facing.**
///
/// The angle is a property of the two bodies' relative orientation about their shared
/// axis. Turn the whole joint rigidly and nothing physical has changed, so the number must
/// not change either -- and if it does, `min` and `max` are being enforced on something
/// that is not the hinge's angle.
///
/// Stated on an axis that is **not** a coordinate axis, which is the part that matters.
/// [`perpendicular`] returns `(1, 0, 0)` for anything with `|x| < 0.9`, so a hinge built
/// on `(1, 0, 0)` -- which is every hinge in every other fixture here -- gets a reference
/// orthogonal to its axis for free and cannot see the defect this guards. Measured against
/// the version that took its reference from the world axis: 0.9000 rad read back as
/// 0.9000, 0.7130 and 0.4640 in three frames of the same joint.
#[test]
fn a_hinge_reads_the_same_angle_whichever_way_the_world_faces() {
    let axis_a = normalized((1.0, 1.0, 0.0)).expect("a direction");
    let swing = 0.9f64;
    for (name, frame) in [
        ("upright", Quaternion::from_axis_angle((0.0, 1.0, 0.0), 0.0)),
        ("rolled", Quaternion::from_axis_angle((0.0, 1.0, 0.0), 1.1)),
        ("pitched", Quaternion::from_axis_angle((1.0, 0.0, 0.0), 1.4)),
        ("yawed", Quaternion::from_axis_angle((0.0, 0.0, 1.0), 2.3)),
        (
            "tumbled",
            Quaternion::from_axis_angle((0.3, -0.7, 0.5), 2.9),
        ),
    ] {
        let a = frame.normalized();
        let axis = normalized(rotate(a, axis_a)).expect("a world axis");
        // `b` is `a` turned by exactly `swing` about that axis, so there is a truth to
        // compare against rather than only a consistency between frames.
        let b = Quaternion::from_axis_angle(axis, swing)
            .multiply(&a)
            .normalized();
        let got = hinge_angle(a, b, axis, axis_a, axis_a);
        assert!(
            (got - swing).abs() < 1e-9,
            "the same joint at the same swing read {got:.6} rad in the {name} frame \
             where it is turned {swing:.6}; the angle the range is enforced on depends \
             on which way the world faces",
        );
    }
}

/// **A hinge axis is a direction, so twice as long is the same hinge.**
///
/// The alignment correction reads `asin` of the cross product's length, which carries the
/// product of the two magnitudes. Given axes of length two it reads four times the sine,
/// saturates, and asks for a quarter turn however small the error is -- which drives the
/// joint into the inverted state `a_hinge_does_not_turn_itself_inside_out` forbids, and it
/// stays there. [`Skeleton::add_joint`] normalises on the way in so the contract is true
/// rather than merely documented.
#[test]
fn a_hinge_axis_is_a_direction_however_long_it_is_written() {
    let mut settled = Vec::new();
    for scale in [1.0f64, 2.0, 5.0] {
        let mut s = Skeleton::new();
        let root = s.add_body(Body::pinned((0.0, 1.0, 0.0)));
        let arm = s.add_body(Body::capsule(4.0, 0.06, 0.25, (0.0, 0.7, 0.0)));
        assert!(s.add_joint(Joint::Hinge {
            a: root,
            b: arm,
            anchor_a: (0.0, 0.0, 0.0),
            anchor_b: (0.0, 0.25, 0.0),
            axis_a: (scale, 0.0, 0.0),
            axis_b: (scale, 0.0, 0.0),
            min: -0.1,
            max: 2.2,
        }));
        // Knocked off the axis once, so the alignment correction has something to do.
        s.set_angular_velocity(arm, (0.0, 3.0, 0.0));
        let mut worst: f64 = 1.0;
        for _ in 0..600 {
            s.step(DT, G, 8);
            let axis_a = rotate(s.orientation(root), (1.0, 0.0, 0.0));
            let axis_b = rotate(s.orientation(arm), (1.0, 0.0, 0.0));
            worst = worst.min(dot(axis_a, axis_b));
        }
        assert!(
            worst > 0.0,
            "written {scale}x as long, the hinge reached a cosine of {worst:.4} between \
             its axes, so it turned itself past the quarter turn and inside out",
        );
        settled.push(s.position(arm));
    }
    for (n, place) in settled.iter().enumerate().skip(1) {
        let apart = length(sub(*place, settled[0]));
        assert!(
            apart < 1e-9,
            "the same hinge written with a longer axis came to rest {apart:.6} m away \
             from where the unit one did, so the length of the axis is changing the \
             simulation ({n})",
        );
    }
}

/// **An axis of no length is not a hinge, and is refused rather than quietly demoted.**
///
/// Every branch of the hinge solve is guarded by a `normalized` that hands back `None` for
/// a zero axis, so letting one through leaves a joint that holds its anchors together and
/// enforces no axis and no range -- a ball joint wearing a hinge's declaration, with
/// nothing anywhere to say so.
#[test]
fn a_hinge_with_no_axis_is_refused() {
    let mut s = Skeleton::new();
    let root = s.add_body(Body::pinned((0.0, 1.0, 0.0)));
    let arm = s.add_body(Body::capsule(4.0, 0.06, 0.25, (0.0, 0.7, 0.0)));
    assert!(
        !s.add_joint(Joint::Hinge {
            a: root,
            b: arm,
            anchor_a: (0.0, 0.0, 0.0),
            anchor_b: (0.0, 0.25, 0.0),
            axis_a: (0.0, 0.0, 0.0),
            axis_b: (1.0, 0.0, 0.0),
            min: -0.1,
            max: 2.2,
        }),
        "a hinge with no axis was accepted; it would hold the anchors and enforce no range",
    );
    assert!(s.joints().is_empty(), "the refused joint was stored anyway");
}

/// **The lane budget is a performance dial and may not touch the answer.**
///
/// [`Skeleton::set_lanes`] exists because a solver inside a game does not own the machine,
/// so a caller has to be able to keep physics out of some of its threads. What it must
/// never buy is a different simulation: the same scene solved in one lane and in as many
/// as the pool has must land on the same bits, for the same reason
/// `the_answer_does_not_depend_on_how_many_threads_ran_it` requires it of the thread count.
///
/// Stated on a scene big enough to actually go parallel -- `crowd(24)` clears
/// [`crew::PASS_FLOOR`] by a wide margin, where the smaller fixtures here do not and would
/// pass by running the identical single-threaded code twice.
#[test]
fn the_lane_budget_does_not_change_the_answer() {
    let reference = crowd_after(24, 60, Some(1));
    for lanes in [2usize, 3, 8, 64] {
        let got = crowd_after(24, 60, Some(lanes));
        assert_eq!(
            got, reference,
            "the same crowd solved in {lanes} lanes landed on different bits from the \
             same crowd solved in one, so how the work was divided reached the result",
        );
    }
    let default = crowd_after(24, 60, None);
    assert_eq!(
        default, reference,
        "the default lane budget landed somewhere the explicit ones did not",
    );
}

/// `count` rigs dropped together, stepped, and read back as bits. `lanes` is the budget,
/// or `None` for whatever the crate picks.
fn crowd_after(count: usize, steps: usize, lanes: Option<usize>) -> Vec<(u64, u64, u64)> {
    let mut s = crowd(count);
    if let Some(lanes) = lanes {
        s.set_lanes(lanes);
    }
    for _ in 0..steps {
        s.step(DT, G, 8);
    }
    (0..s.len())
        .map(|i| {
            let p = s.position(i);
            (p.0.to_bits(), p.1.to_bits(), p.2.to_bits())
        })
        .collect()
}

/// **A step that is handed nonsense does nothing, and NaN is nonsense.**
///
/// The guard is written `!(dt > 0.0)` rather than `dt <= 0.0` because every comparison
/// with a NaN is false, so the second spelling lets one straight through -- and a single
/// NaN step puts NaN in every position and orientation in the skeleton, with nothing that
/// clears it and no accessor that admits to it. A caller dividing by a frame rate can
/// produce one on the frame a timer wraps.
#[test]
fn a_step_of_no_time_or_of_nonsense_does_nothing() {
    for dt in [0.0f64, -1.0 / 60.0, f64::NAN, f64::INFINITY] {
        let mut s = stack(2);
        let before: Vec<_> = (0..s.len()).map(|i| s.position(i)).collect();
        s.step(dt, G, 8);
        for (i, &was) in before.iter().enumerate() {
            let now = s.position(i);
            assert!(
                now.0.is_finite() && now.1.is_finite() && now.2.is_finite(),
                "a step of dt = {dt} left body {i} at {now:?}; the skeleton is poisoned \
                 and there is no way back from it",
            );
            assert_eq!(now, was, "a step of dt = {dt} moved body {i}",);
        }
    }
}

// -- the cone on a ball joint ------------------------------------------------------

/// A pinned anchor with one capsule hung off it, thrown sideways at `speed`. Returns the
/// furthest the limb ever gets from the cone's axis and where it finishes, in radians.
///
/// `cone` of `None` is [`Joint::free_ball`], which is the control for all of this.
fn swung(cone: Option<f64>, speed: f64) -> (f64, f64) {
    let mut s = Skeleton::new();
    let anchor = s.add_body(Body::pinned((0.0, 2.0, 0.0)));
    let limb = s.add_body(Body::capsule(4.0, 0.06, 0.4, (0.0, 1.6, 0.0)));
    // The cone points straight down from the anchor and the limb's axis is its own
    // length, so a limb hanging at rest sits at an angle of zero.
    let joint = match cone {
        Some(cone) => Joint::socket(
            anchor,
            limb,
            (0.0, 0.0, 0.0),
            (0.0, 0.4, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, -1.0, 0.0),
            cone,
        ),
        None => Joint::free_ball(anchor, limb, (0.0, 0.0, 0.0), (0.0, 0.4, 0.0)),
    };
    assert!(
        s.add_joint(joint),
        "the fixture could not build its own joint"
    );
    s.set_velocity(limb, (speed, 0.0, 0.0));

    let angle = |s: &Skeleton| {
        let down = rotate(s.orientation(anchor), (0.0, -1.0, 0.0));
        let along = rotate(s.orientation(limb), (0.0, -1.0, 0.0));
        dot(down, along).clamp(-1.0, 1.0).acos()
    };
    let mut worst: f64 = 0.0;
    for _ in 0..600 {
        s.step(DT, G, 8);
        worst = worst.max(angle(&s));
    }
    (worst, angle(&s))
}

/// **A ball joint with a cone keeps its limb inside the cone.**
///
/// This is the constraint a shoulder has and this module did not. Without it the only
/// thing stopping a limb rotating into the body it hangs off is a self-collision contact,
/// which is both dearer and worse: two fifths of a heap's contacts are a rig against
/// itself, and they are the single-point contacts a pile rocks on. See [`Joint::Ball`].
///
/// Stated across a range of cones rather than at one, because a limit that happens to hold
/// at one angle and not at others is not a limit. What it asserts is where the limb comes
/// to **rest**, plus a bounded overshoot on the way: a positional solver stops a limb over
/// a fixed number of passes, so a hard enough throw always crosses the line before it is
/// turned back, exactly as [`Joint::Hinge`]'s range does. The control below is what says
/// the cone is doing this and not the swing running out on its own.
#[test]
fn a_ball_joint_keeps_its_limb_inside_its_cone() {
    // Each cone with a throw that clears it: the swing is a pendulum, so reaching further
    // costs more than linearly and one speed cannot test both ends of this range.
    for (cone, speed) in [
        (0.3f64, 2.5f64),
        (0.6, 3.0),
        (1.0, 3.5),
        (1.4, 4.0),
        (2.0, 6.0),
    ] {
        // Thrown hard enough that an unlimited joint would go well past the cone.
        let (free_worst, _) = swung(None, speed);
        assert!(
            free_worst > cone + 0.3,
            "the throw only reached {free_worst:.3} rad without a cone, which is not far \
             enough past {cone:.2} to be testing anything",
        );
        let (worst, rest) = swung(Some(cone), speed);
        assert!(
            rest <= cone + 0.01,
            "a limb on a cone of {cone:.2} rad came to rest {rest:.3} rad from the axis, \
             outside its own cone",
        );
        assert!(
            worst <= cone + 0.25,
            "a limb on a cone of {cone:.2} rad overshot to {worst:.3} rad; a positional \
             solver is allowed to cross the line before it turns the limb back, but not \
             by a quarter of a radian",
        );
    }
}

/// **And inside the cone it is a ball joint**, which is the other half of being a limit.
///
/// A limit that also pulled the limb toward the middle of its range would be a spring, and
/// a corpse whose limbs creep back to a rest pose is a worse artefact than one whose arm
/// passes through its chest. So a limb given room swings into it and stops where the swing
/// stops, not where the cone is -- bit for bit the same as a joint with no cone at all.
#[test]
fn inside_its_cone_a_ball_joint_is_free() {
    // Gently enough that the limb stays well inside the cone below.
    let (free_worst, free_rest) = swung(None, 1.5);
    assert!(
        free_worst < 2.0,
        "the throw reached {free_worst:.3} rad, which is not inside the 2.5 rad cone this \
         is about, so the comparison would not mean what it says",
    );
    let (worst, rest) = swung(Some(2.5), 1.5);
    assert!(
        (worst - free_worst).abs() < 1e-12 && (rest - free_rest).abs() < 1e-12,
        "the same throw reached {worst:.9} rad and finished at {rest:.9} on a cone of \
         2.5, against {free_worst:.9} and {free_rest:.9} with no cone; a cone the limb \
         never touches is changing the simulation",
    );
}

/// **A cone with no axis to point along is refused**, for the reason a hinge with no axis
/// is: every branch that would enforce it is guarded by a `normalized` that hands back
/// nothing, so it would be a ball joint wearing a limit's declaration with nothing
/// anywhere to say so. A ball joint with no cone never reads its axes and is unaffected.
#[test]
fn a_cone_with_no_axis_is_refused() {
    let mut s = Skeleton::new();
    let anchor = s.add_body(Body::pinned((0.0, 2.0, 0.0)));
    let limb = s.add_body(Body::capsule(4.0, 0.06, 0.4, (0.0, 1.6, 0.0)));
    assert!(
        !s.add_joint(Joint::socket(
            anchor,
            limb,
            (0.0, 0.0, 0.0),
            (0.0, 0.4, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, -1.0, 0.0),
            1.0,
        )),
        "a cone with no axis was accepted; it would enforce nothing and say nothing",
    );
    assert!(
        s.add_joint(Joint::free_ball(
            anchor,
            limb,
            (0.0, 0.0, 0.0),
            (0.0, 0.4, 0.0)
        )),
        "a ball joint with no cone was refused over axes it never reads",
    );
}

/// **A prism's inertia is the prism's**, and it approaches the cylinder's as the flats
/// multiply without ever reaching it.
///
/// A regular `n`-gon of circumradius `R` has a second moment about its own centre of
/// `R^2 (1 + 2 cos^2(pi/n)) / 6` per unit mass, which rises to `R^2 / 2` as `n` grows and
/// is below it for every finite `n` -- a polygon is a circle with the corners kept and
/// everything between them cut away, so it has less of its mass out at the rim. Stated as
/// that limit rather than as a table of numbers, because a table would restate the
/// arithmetic rather than check it.
#[test]
fn a_prism_carries_its_mass_where_a_polygon_does() {
    const MASS: f64 = 4.0;
    const R: f64 = 0.3;
    let spin_of = |facets: u32| {
        let body = Body::prism(MASS, R, 0.8, facets, (0.0, 0.0, 0.0));
        1.0 / body.inv_inertia.1
    };
    let cylinder = 0.5 * MASS * R * R;

    let mut last = 0.0f64;
    for facets in [3u32, 4, 6, 8, 16, 64] {
        let spin = spin_of(facets);
        assert!(
            spin < cylinder,
            "a {facets}-sided prism carries {spin:.6} about its axis, which is not less \
             than the cylinder's {cylinder:.6}",
        );
        assert!(
            spin > last,
            "a {facets}-sided prism carries {spin:.6}, no more than the {last:.6} of the \
             one before it; more flats is more mass out at the rim",
        );
        last = spin;
    }
    assert!(
        (spin_of(1024) - cylinder).abs() < 1e-5 * cylinder,
        "a thousand-sided prism carries {:.6} where a cylinder carries {cylinder:.6}",
        spin_of(1024),
    );
    // And the transverse axes are the rod term plus half the spin, as a cylinder's are.
    let body = Body::prism(MASS, R, 0.8, 8, (0.0, 0.0, 0.0));
    let want = MASS * (0.16 / 3.0) + 0.5 / body.inv_inertia.1;
    assert!(
        ((1.0 / body.inv_inertia.0) - want).abs() < 1e-12,
        "the transverse inertia is {:.9} where the rod term plus half the spin is \
         {want:.9}",
        1.0 / body.inv_inertia.0,
    );
}

/// **Fewer than three flats is a capsule**, because two flats enclose nothing -- and the
/// body that comes back is the capsule in every respect, inertia included, rather than a
/// prism with a strange shape.
#[test]
fn a_prism_of_too_few_flats_is_a_capsule() {
    for facets in [0u32, 1, 2] {
        let prism = Body::prism(4.0, 0.3, 0.8, facets, (0.0, 0.0, 0.0));
        let capsule = Body::capsule(4.0, 0.3, 0.8, (0.0, 0.0, 0.0));
        assert_eq!(
            prism.facets, 0,
            "a prism of {facets} flats kept them; it cannot enclose anything",
        );
        assert_eq!(
            prism.inv_inertia, capsule.inv_inertia,
            "a prism of {facets} flats has an inertia the capsule does not",
        );
    }
}

/// **A resting pair of prisms keeps the direction it is being pushed apart along.**
///
/// A separating-axis test near a face-to-edge transition has two nearly equal answers, and
/// which one it gives comes down to the last bit of two nearly equal numbers -- so without
/// something to hold it, the contact normal of a settled pair jumps between neighbouring
/// face normals as the bodies shift by a micron. A constraint whose *direction* changes
/// every few steps is intermittent, and this module's header records four separate
/// occasions on which an intermittent constraint is what a rig walks on.
///
/// Measured against a capsule rig, which cannot have this problem: its normal is the
/// direction between two closest points on two segments and moves smoothly. Without the
/// held axis the prism rig moved its normals more than six degrees on four per cent of
/// pair-steps, the worst by thirty-seven; the bound below is well inside that and well
/// outside what the capsule does, so it fails on the defect and passes on the fix.
#[test]
fn a_resting_prism_pair_keeps_its_contact_direction() {
    let mut s = Skeleton::new();
    floor(&mut s, 0.0);
    shaped_rig(&mut s, 0.0, 1.1, 0.0, 8);
    for _ in 0..600 {
        s.step(DT, G, 8);
    }

    let mut before: std::collections::BTreeMap<(usize, usize), (f64, f64, f64)> =
        Default::default();
    let (mut flips, mut samples) = (0usize, 0usize);
    let mut worst: f64 = 1.0;
    for _ in 0..600 {
        s.step(DT, G, 8);
        let mut now: std::collections::BTreeMap<(usize, usize), (f64, f64, f64)> =
            Default::default();
        for contact in s.contacts.iter() {
            now.insert((contact.a, contact.b), contact.normal);
        }
        for (pair, normal) in now.iter() {
            if let Some(was) = before.get(pair) {
                let agrees = dot(*was, *normal);
                samples += 1;
                worst = worst.min(agrees);
                if agrees < 0.995 {
                    flips += 1;
                }
            }
        }
        before = now;
    }

    assert!(
        samples > 200,
        "only {samples} pair-steps had a contact to compare, which is not enough to say \
         anything about how steady it was",
    );
    let share = flips as f64 / samples as f64;
    assert!(
        share < 0.01,
        "{flips} of {samples} pair-steps ({:.1} per cent) moved the contact normal more \
         than six degrees; without the held axis this is four per cent",
        100.0 * share,
    );
    assert!(
        worst > 0.9,
        "the worst the normal moved in one step was to an agreement of {worst:.4}, which \
         is more than a quarter turn of the way round a face",
    );
}

/// A seventeen-bone rig whose bones are prisms when `facets >= 3` and capsules otherwise.
fn shaped_rig(into: &mut Skeleton, x: f64, y: f64, z: f64, facets: u32) {
    let make = |mass: f64, radius: f64, length: f64, at: (f64, f64, f64)| {
        if facets >= 3 {
            Body::prism(mass, radius, length, facets, at)
        } else {
            Body::capsule(mass, radius, length, at)
        }
    };
    let base = into.len();
    let pelvis = into.add_body(make(8.0, 0.1, 0.16, (x, y, z)));
    let mut up = pelvis;
    for i in 0..4 {
        let link = into.add_body(make(6.0, 0.08, 0.2, (x, y + 0.2 + 0.2 * i as f64, z)));
        assert!(into.add_joint(Joint::free_ball(
            up,
            link,
            (0.0, 0.1, 0.0),
            (0.0, -0.1, 0.0)
        )));
        up = link;
    }
    for limb in 0..4 {
        let (root, side) = if limb < 2 {
            (base + 3, 1.0)
        } else {
            (pelvis, -1.0)
        };
        let side_z = if limb % 2 == 0 { 0.15 } else { -0.15 };
        let mut previous = root;
        for segment in 0..3 {
            let body = into.add_body(make(
                4.0,
                0.06,
                0.25,
                (x, y + side * 0.25 * segment as f64, z + side_z),
            ));
            let joint = if segment == 0 {
                Joint::free_ball(previous, body, (0.0, 0.0, side_z), (0.0, 0.125, 0.0))
            } else {
                Joint::Hinge {
                    a: previous,
                    b: body,
                    anchor_a: (0.0, -0.125, 0.0),
                    anchor_b: (0.0, 0.125, 0.0),
                    axis_a: (1.0, 0.0, 0.0),
                    axis_b: (1.0, 0.0, 0.0),
                    min: -0.1,
                    max: 2.2,
                }
            };
            assert!(into.add_joint(joint));
            previous = body;
        }
    }
    for i in base..into.len() {
        let n = i as f64;
        into.set_angular_velocity(
            i,
            (
                3.0 * (n * 0.7).sin(),
                3.0 * (n * 1.1).cos(),
                3.0 * (n * 0.3).sin(),
            ),
        );
    }
}

// -- what a joint takes out of the motion through it -------------------------------

/// **Damping only ever reduces the relative spin across a joint**, at every ratio and
/// whatever the two bodies are.
///
/// Tested on [`damp_joint`] directly rather than through a simulation, and the reason is a
/// lesson rather than a convenience: a swinging chain is chaotic, so two runs differing
/// only by a damping ratio sit at different points in their swing by the time anyone looks.
/// Two earlier versions of this test compared a whole rig -- first by kinetic energy, which
/// compares *phase* and reported a damped chain holding more because it was lower in its
/// arc, and then by total mechanical energy, which came down to a two-hundredths-of-a-per-
/// cent difference that is the solver's own drift between two trajectories rather than
/// anything the damper did. The claim is about the term, so the term is what is asked.
///
/// The claim itself: written as an equal and opposite impulse `-(f / total) * relative`,
/// the pair loses `mu |relative|^2 f (f/2 - 1)` with `mu = 1/total`, which is negative for
/// every `f` below two whatever the two inertia tensors are. That is why it is an impulse
/// and not [`share_turn`], which splits an *angle* by inverse inertia -- the same thing
/// only where the axis is a principal one, and neither momentum-conserving nor dissipative
/// off it.
#[test]
fn a_damped_joint_only_ever_takes_energy_out() {
    let pose = |orientation: Quaternion, inv_inertia: (f64, f64, f64)| Pose {
        position: (0.0, 0.0, 0.0),
        orientation,
        inv_mass: 0.25,
        inv_inertia,
        world_inv_inertia: SymMat3::of(orientation, inv_inertia),
    };
    // Deliberately off every principal axis, and deliberately not the same tensor twice:
    // the equal-and-opposite form is what makes this hold there, and an earlier shape of
    // the term did not.
    let turned = Quaternion::from_axis_angle((0.3, 0.7, -0.5), 0.9).normalized();
    let first = pose(turned, (4.0, 9.0, 2.5));
    let second = pose(
        Quaternion::from_axis_angle((-0.2, 0.4, 0.8), 2.1).normalized(),
        (7.0, 1.5, 5.0),
    );
    let joint = Joint::free_ball(0, 1, (0.0, -0.2, 0.0), (0.0, 0.2, 0.0));

    for zeta in [0.01f64, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0] {
        for spins in [
            ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
            ((0.4, -1.2, 0.7), (-0.9, 0.3, 2.0)),
            ((3.0, 3.0, 3.0), (3.0, 3.0, 3.0)),
            ((-2.5, 0.1, 0.0), (0.0, -0.1, 2.5)),
        ] {
            let (wa, wb) = spins;
            let out = damp_joint(joint, &first, &second, wa, wb, zeta, length(G), DT);
            // `turn_by` writes the delta as `1 + dw/2`, so the change in spin is twice the
            // vector part.
            let change = |c: &Correction| scale((c.rotation.x, c.rotation.y, c.rotation.z), 2.0);
            let after_a = add(wa, change(&out[0]));
            let after_b = add(wb, change(&out[1]));
            let before = length(sub(wb, wa));
            let after = length(sub(after_b, after_a));
            assert!(
                after <= before + 1e-12,
                "at a ratio of {zeta} the relative spin went from {before:.9} to \
                 {after:.9} rad/s; a joint that adds motion is not a damper",
            );
            // And it is doing something, or the bound above is vacuous.
            if before > 1e-9 && zeta >= 0.1 {
                assert!(
                    after < before,
                    "at a ratio of {zeta} the relative spin did not move from \
                     {before:.9} rad/s; the term is inert and the bound means nothing",
                );
            }
        }
    }
}

/// **And it does not slow a rig that is only tumbling.**
///
/// A damper inside a joint sees the *relative* spin across it, and a body turning rigidly
/// has none however fast it turns. Getting that wrong would make this air resistance rather
/// than a joint, and a corpse thrown across a room would arrive slower for having knees.
#[test]
fn damping_does_not_slow_a_rig_that_is_only_tumbling() {
    let spun = |damping: f64| {
        let mut s = Skeleton::new();
        s.set_joint_damping(damping);
        let first = s.add_body(Body::capsule(4.0, 0.06, 0.25, (0.0, 0.0, 0.0)));
        let mut previous = first;
        for k in 1..5 {
            let body = s.add_body(Body::capsule(4.0, 0.06, 0.25, (0.0, -0.5 * k as f64, 0.0)));
            assert!(s.add_joint(Joint::free_ball(
                previous,
                body,
                (0.0, -0.25, 0.0),
                (0.0, 0.25, 0.0)
            )));
            previous = body;
        }
        // Every body given the SAME angular velocity about the same axis through the
        // group's centre: a rigid tumble, with no relative spin anywhere in it.
        for i in 0..s.len() {
            s.set_angular_velocity(i, (0.0, 0.0, 1.5));
        }
        // No gravity, so nothing but the joints can act.
        for _ in 0..240 {
            s.step(DT, (0.0, 0.0, 0.0), 8);
        }
        (0..s.len())
            .map(|i| length(s.angular_velocity(i)))
            .sum::<f64>()
            / s.len() as f64
    };
    let free = spun(0.0);
    let damped = spun(1.0);
    assert!(
        (damped - free).abs() < 1e-6 * free.max(1.0),
        "a rig tumbling rigidly held a mean spin of {damped:.6} rad/s with damping and \
         {free:.6} without; a joint damper may only see the motion *through* the joint",
    );
}

/// **A body that is given a mass falls**, which sounds too obvious to guard and was not
/// true: [`Skeleton::set_body`] woke the body before writing its new mass, and
/// [`Skeleton::wake_one`] refuses a massless body and stops the joint walk there -- so a
/// body that had been pinned was never woken with the mass it had just been given, and
/// nothing else could reach it.
///
/// It fails by **freezing rather than by straddling**, which is why
/// `check_no_joint_straddles_the_awake_set` never caught it: both ends end up asleep, which
/// is a state that assertion is happy with. The second rig here is the one that matters --
/// a whole limb hanging in the air, indefinitely, with no invariant violated.
#[test]
fn a_body_given_a_mass_falls() {
    // On its own.
    let mut s = Skeleton::new();
    let body = s.add_body(Body::pinned((0.0, 10.0, 0.0)));
    for _ in 0..30 {
        s.step(DT, G, 8);
    }
    s.set_body(body, Body::capsule(1.0, 0.1, 0.4, (0.0, 10.0, 0.0)));
    assert!(
        s.is_awake(body),
        "a body given a mass was not woken with it"
    );
    for _ in 0..120 {
        s.step(DT, G, 8);
    }
    let fell = 10.0 - s.position(body).1;
    assert!(
        fell > 1.0,
        "two seconds after being given a mass the body had fallen {fell:.4} m",
    );

    // And carrying a rig, which is the case the assertion could not see.
    let mut s = Skeleton::new();
    let root = s.add_body(Body::pinned((0.0, 2.0, 0.0)));
    let limb = s.add_body(Body::capsule(3.0, 0.05, 0.3, (0.0, 1.8, 0.0)));
    assert!(
        s.add_joint(Joint::free_ball(
            root,
            limb,
            (0.0, -0.1, 0.0),
            (0.0, 0.15, 0.0)
        )),
        "the fixture could not build its own rig",
    );
    for _ in 0..600 {
        s.step(DT, G, 8);
        if s.awake_count() == 0 {
            break;
        }
    }
    s.set_body(root, Body::capsule(8.0, 0.1, 0.16, (0.0, 2.0, 0.0)));
    assert!(
        s.is_awake(root),
        "the root was not woken with the mass it was given"
    );
    assert!(s.is_awake(limb), "the joint walk did not reach the limb");
    for _ in 0..120 {
        s.step(DT, G, 8);
    }
    let dropped = 2.0 - s.position(root).1;
    assert!(
        dropped > 1.0,
        "the rig hung in the air: its root fell {dropped:.4} m in two seconds",
    );
    s.check_no_joint_straddles_the_awake_set();
}

/// **A sphere has no preferred axis**, and a capsule of no length is a sphere.
///
/// The cylinder approximation the capsule constructor uses is fine for a limb and wrong for
/// a ball: at zero length it hands back `0.5 m r^2` about `+Y` and `0.25 m r^2` across,
/// which is a body twice as hard to spin one way as the other. Nothing downstream can see
/// that -- every number stays finite and plausible -- and what a caller gets is a sphere
/// that precesses instead of settling, which is how it was found.
#[test]
fn a_capsule_of_no_length_is_a_sphere() {
    let ball = Body::capsule(4.0, 0.2, 0.0, (0.0, 0.0, 0.0));
    let (x, y, z) = ball.inv_inertia;
    assert!(
        (x - y).abs() < 1e-12 && (y - z).abs() < 1e-12,
        "a sphere came out with a preferred axis: {:?}",
        ball.inv_inertia,
    );
    // `2/5 m r^2`, which is the sphere every textbook has.
    let want = 1.0 / (0.4 * 4.0 * 0.2 * 0.2);
    assert!(
        (x - want).abs() < 1e-9,
        "a sphere of 4 kg and 0.2 m reads {x:.6} where 2/5 m r^2 is {want:.6}",
    );

    // And a capsule with length is untouched -- it is still the cylinder it mostly is.
    let rod = Body::capsule(4.0, 0.2, 1.0, (0.0, 0.0, 0.0));
    let (rx, ry, _) = rod.inv_inertia;
    assert!(
        (rx - ry).abs() > 1e-6,
        "a capsule with length should be easier to spin about its own axis than across it",
    );
}

/// A square grid of heights over `y = f(x)`, invariant in z, spanning x in `[-10, 10]` at
/// one metre a cell.
fn terrace(f: impl Fn(f64) -> f64) -> (Vec<f64>, usize, usize, f64, (f64, f64)) {
    let (columns, rows, cell) = (21usize, 21usize, 1.0);
    let origin = (-10.0, -10.0);
    let mut heights = vec![0.0; columns * rows];
    for iz in 0..rows {
        for ix in 0..columns {
            heights[iz * columns + ix] = f(origin.0 + ix as f64 * cell);
        }
    }
    (heights, columns, rows, cell, origin)
}

/// The claim that makes every other one testable: a field that describes a plane **is** that
/// plane, to the last bit. Everything downstream of the ground -- the patch solve, friction,
/// the anchors, sleeping -- was written against one plane and had to keep working unchanged
/// when the plane started varying per body, and the way to know it did is that the flat case
/// did not move at all.
#[test]
fn a_flat_field_is_exactly_the_plane_it_describes() {
    for tilt in [0.0f64, 0.15] {
        let (heights, columns, rows, cell, origin) = terrace(|x| x * tilt.tan());
        let field = Field::new(&heights, columns, rows, cell, origin).expect("a valid grid");

        // **The plane the field reports, not the plane the fixture meant.** They are the
        // same plane and they are not the same bits: one is reached through `sin` and
        // `cos`, the other through `tan` and a normalise, and on a slope the last digit
        // differs. Comparing against the field's own answer is what makes the claim here
        // exact -- that the machinery downstream of the ground does not care whether its
        // plane arrived per body or per skeleton. Whether the field describes the slope it
        // was built from is a separate claim and is asserted separately below.
        let (normal, distance) = field.plane_at(0.0, 0.0);
        let mut on_plane = stack(3);
        on_plane.set_ground(normal, distance);
        let mut on_field = stack(3);
        on_field.clear_ground();

        for _ in 0..300 {
            on_plane.step(DT, G, 8);
            on_field.step_over(DT, G, 8, Some(field));
        }
        for i in 0..3 {
            let (field_at, plane_at) = (on_field.position(i), on_plane.position(i));
            let gap = length(sub(field_at, plane_at));
            if tilt == 0.0 {
                // **Level ground is bit-identical and has to be**, because there is nothing
                // for the field to round: every vertex is zero, so the normal is exactly
                // `(0, 1, 0)` and `dot(normal, (x, 0, z))` is exactly zero at every body.
                // A caller whose ground is flat gets the plane's own answer to the bit.
                assert_eq!(
                    field_at, plane_at,
                    "body {i} on a field describing level ground did not land on the same \
                     bits as the plane itself",
                );
            } else {
                // **On a slope it cannot be, and the reason is the design rather than a
                // defect.** The plane is re-derived under each body, so its distance is
                // `dot(normal, (x, x tan t, z))` evaluated at that body's own x -- which is
                // zero in exact arithmetic and a few units in the last place away from it
                // in a double. Every body on a slope therefore stands on a plane offset
                // from its neighbour's by about 1e-17 m.
                //
                // The bound is a nanometre because that is far below anything the solver
                // resolves -- the same fixture's own settling tolerance is a millimetre --
                // and seven orders above the 3e-16 m this actually measures. It is there to
                // catch the field describing a *different* plane, not to pin the rounding.
                // It holds on every platform only because a patch at the friction limit is
                // called slipping to within the rounding (`SATURATED`): compared exactly,
                // this fixture's bottom capsule sat on the cone at `1.5e-16` relative, one
                // route read it stuck and the other slipping, and on Linux the two ended
                // 0.52 mm apart.
                assert!(
                    gap < 1e-9,
                    "body {i} on a field describing the plane at {tilt:.2} rad came to rest \
                     {gap:.3e} m from where the plane itself put it, at {field_at:?} against \
                     {plane_at:?}",
                );
            }
        }

        // And that the field is the slope it was built from. Not bit-exact, for the reason
        // above: this is two routes to one plane, agreeing to within the last few digits of
        // a double rather than to the bit.
        let wanted = (-tilt.sin(), tilt.cos(), 0.0);
        let gap = length(sub(normal, wanted));
        assert!(
            gap < 1e-12,
            "a field over y = x tan({tilt:.2}) reported the normal {normal:?}, which is \
             {gap:.3e} from the {wanted:?} that slope has",
        );
        assert!(
            distance.abs() < 1e-12,
            "the plane through the origin came back at a distance of {distance:.3e}",
        );
    }
}

/// What a plane cannot do at all: two bodies far enough apart to be standing on different
/// ground each get the ground under themselves.
#[test]
fn a_field_gives_each_body_the_ground_beneath_it() {
    // Flat at zero left of x = -1, flat at two right of x = 1, a ramp between.
    let (heights, columns, rows, cell, origin) = terrace(|x| (x + 1.0).clamp(0.0, 2.0));
    let field = Field::new(&heights, columns, rows, cell, origin).expect("a valid grid");

    let mut s = Skeleton::new();
    let low = s.add_body(lying(Body::capsule(4.0, 0.1, 0.5, (-5.0, 1.0, 0.0)), 0.0));
    let high = s.add_body(lying(Body::capsule(4.0, 0.1, 0.5, (5.0, 3.0, 0.0)), 0.0));
    for _ in 0..600 {
        s.step_over(DT, G, 8, Some(field));
    }

    let (rest_low, rest_high) = (s.position(low).1, s.position(high).1);
    assert!(
        (rest_low - 0.1).abs() < 0.02,
        "the body on the lower terrace came to rest at {rest_low:.4}, not on ground at zero",
    );
    assert!(
        (rest_high - 2.1).abs() < 0.02,
        "the body on the upper terrace came to rest at {rest_high:.4}, not on ground at two",
    );
}

/// The whole reason the field is borrowed rather than owned: the caller's own array is what
/// is read, so ground that changes is read changed, with nothing to keep in sync.
///
/// It also pins the half of the contract the caller owns -- a deformed field does **not**
/// wake what was standing on it, because sleeping is a property of the bodies and the step
/// has nothing to compare a borrowed field against.
#[test]
fn a_field_that_changes_underneath_a_body_is_read_changed() {
    let (mut heights, columns, rows, cell, origin) = terrace(|_| 0.0);

    let mut s = Skeleton::new();
    let body = s.add_body(lying(Body::capsule(4.0, 0.1, 0.5, (0.0, 0.5, 0.0)), 0.0));
    for _ in 0..1200 {
        let field = Field::new(&heights, columns, rows, cell, origin).expect("a valid grid");
        s.step_over(DT, G, 8, Some(field));
        if s.awake_count() == 0 {
            break;
        }
    }
    let settled = s.position(body).1;
    assert!(
        (settled - 0.1).abs() < 0.02,
        "the body never settled: {settled:.4}"
    );
    assert_eq!(
        s.awake_count(),
        0,
        "the fixture needs a sleeping body to be about anything"
    );

    // The ground drops a metre out from under it, and nobody tells the skeleton.
    for h in heights.iter_mut() {
        *h = -1.0;
    }
    for _ in 0..120 {
        let field = Field::new(&heights, columns, rows, cell, origin).expect("a valid grid");
        s.step_over(DT, G, 8, Some(field));
    }
    assert_eq!(
        s.position(body).1,
        settled,
        "a sleeping body followed ground that moved; the documented contract is that the \
         caller wakes what it deforms under",
    );

    // Told, it falls the metre.
    s.wake_all();
    for _ in 0..1200 {
        let field = Field::new(&heights, columns, rows, cell, origin).expect("a valid grid");
        s.step_over(DT, G, 8, Some(field));
        if s.awake_count() == 0 {
            break;
        }
    }
    let after = s.position(body).1;
    assert!(
        (after + 0.9).abs() < 0.02,
        "woken over ground a metre lower, the body came to rest at {after:.4} rather than \
         at -0.9",
    );
}

/// A grid that cannot describe a surface is refused rather than believed, because a single
/// bad cell reaches the solve as a NaN normal and from there it cannot be traced back.
#[test]
fn a_field_refuses_a_grid_it_cannot_describe() {
    let good = vec![0.0; 9];
    assert!(
        Field::new(&good, 3, 3, 1.0, (0.0, 0.0)).is_some(),
        "a valid grid was refused"
    );
    assert!(
        Field::new(&good, 1, 9, 1.0, (0.0, 0.0)).is_none(),
        "a grid one vertex wide"
    );
    assert!(
        Field::new(&good, 3, 3, 0.0, (0.0, 0.0)).is_none(),
        "a spacing of no metres"
    );
    assert!(
        Field::new(&good, 3, 3, f64::NAN, (0.0, 0.0)).is_none(),
        "a spacing of nonsense"
    );
    assert!(
        Field::new(&good, 4, 3, 1.0, (0.0, 0.0)).is_none(),
        "a length that is not the shape"
    );
    assert!(
        Field::new(&good, 3, 3, 1.0, (f64::INFINITY, 0.0)).is_none(),
        "an origin at infinity"
    );
    let mut bad = good.clone();
    bad[4] = f64::NAN;
    assert!(
        Field::new(&bad, 3, 3, 1.0, (0.0, 0.0)).is_none(),
        "a grid with a NaN in it"
    );
}

/// Off the edge the border extends rather than ending, so a body that leaves the field
/// keeps ground under it at the height of the edge it left -- rather than falling for ever,
/// which no caller can tell apart from a bug.
#[test]
fn a_field_extends_its_border_outwards() {
    let (heights, columns, rows, cell, origin) = terrace(|x| (x + 1.0).clamp(0.0, 2.0));
    let field = Field::new(&heights, columns, rows, cell, origin).expect("a valid grid");
    // The grid's own corners, and then a long way past each of them.
    assert!(
        (field.height_at(-10.0, 0.0) - 0.0).abs() < 1e-12,
        "the low corner moved"
    );
    assert!(
        (field.height_at(10.0, 0.0) - 2.0).abs() < 1e-12,
        "the high corner moved"
    );
    assert!(
        (field.height_at(-1e6, 0.0) - 0.0).abs() < 1e-12,
        "off the low edge the ground should stay at the height of the edge",
    );
    assert!(
        (field.height_at(1e6, 1e6) - 2.0).abs() < 1e-12,
        "off the high edge the ground should stay at the height of the edge",
    );
}

/// The first claim [`Skeleton::sleep`] makes: a body handed to it stops being simulated,
/// whatever it was doing. Falling is the hardest case, because gravity is applied to every
/// awake body before any constraint gets a say.
#[test]
fn a_forced_sleep_stops_a_body_in_mid_air() {
    let mut s = Skeleton::new();
    let body = s.add_body(Body::capsule(4.0, 0.1, 0.5, (0.0, 5.0, 0.0)));
    for _ in 0..10 {
        s.step(DT, G, 8);
    }
    let falling = s.velocity(body).1;
    assert!(
        falling < -1.0,
        "the fixture is not falling: {falling:.4} m/s"
    );

    assert_eq!(
        s.sleep(&[body]),
        1,
        "one body was asked for and should have gone down"
    );
    let caught = s.position(body);
    assert_eq!(s.awake_count(), 0, "the body is still being solved");
    assert_eq!(
        s.velocity(body),
        (0.0, 0.0, 0.0),
        "a sleeping body must read back stopped or it wakes with a shove",
    );

    for _ in 0..600 {
        s.step(DT, G, 8);
    }
    let after = s.position(body);
    assert_eq!(
        after, caught,
        "ten seconds of gravity moved a body that was put to sleep: {caught:?} to {after:?}",
    );
}

/// The claim that is not negotiable: a live joint may never straddle the awake set, so
/// sleeping one bone sleeps everything reachable through joints from it -- whether or not
/// the caller listed it.
#[test]
fn a_forced_sleep_takes_the_whole_joint_component() {
    let mut s = chain(3);
    // Stepped so that the jointed runs this walks are built, then woken so the test does
    // not depend on whether a chain hanging in equilibrium has settled by now.
    for _ in 0..5 {
        s.step(DT, G, 8);
    }
    s.wake_all();
    assert_eq!(
        s.awake_count(),
        3,
        "the fixture should have three live links"
    );

    // The middle link only. The root is pinned and was never awake; the other two are
    // reachable only through joints.
    let taken = s.sleep(&[2]);
    assert_eq!(
        taken, 3,
        "sleeping one link of a chain took {taken} bodies, not the chain"
    );
    assert_eq!(
        s.awake_count(),
        0,
        "a joint is left straddling the awake set"
    );
    s.check_no_joint_straddles_the_awake_set();
}

/// Why the call takes a list: the group is the unit that wakes. A heap frozen together has
/// to come back together, or retiring a body out of the middle leaves the rest standing on
/// nothing.
#[test]
fn a_forced_group_wakes_as_one_when_a_member_retires() {
    let mut s = stack(3);
    for _ in 0..30 {
        s.step(DT, G, 8);
    }
    assert_eq!(s.sleep(&[0, 1, 2]), 3, "the whole stack was asked for");
    assert_eq!(s.awake_count(), 0, "the stack is still being solved");

    assert!(
        s.retire(0),
        "the fixture could not retire its own bottom body"
    );
    assert_eq!(
        s.awake_count(),
        2,
        "taking the bottom out of a frozen stack left the rest asleep in mid-air",
    );
}

/// A sleep is not a pin, and the difference is the whole reason a camera-culling caller
/// has to keep calling it. Everything that wakes a body that fell asleep on its own wakes
/// one that was put down by hand.
#[test]
fn a_forced_sleep_still_wakes_when_something_arrives() {
    let mut s = stack(1);
    for _ in 0..30 {
        s.step(DT, G, 8);
    }
    // Woken first: a body that settled on its own is already asleep, and this test is about
    // what wakes one that was put down by hand.
    s.wake_all();
    assert_eq!(
        s.sleep(&[0]),
        1,
        "the fixture could not put its own body down"
    );

    // Something dropped onto it from a height it cannot be asleep through.
    let falling = s.add_body(lying(Body::capsule(4.0, 0.1, 0.5, (0.0, 1.2, 0.0)), 0.0));
    for _ in 0..90 {
        s.step(DT, G, 8);
        if s.is_awake(0) {
            break;
        }
    }
    assert!(
        s.is_awake(0),
        "a body put to sleep by hand was buried by {falling} and never noticed",
    );
}

/// A body that is already asleep keeps the island it is already in, rather than being moved
/// into the new one -- because something else is relying on that island to wake it, and an
/// island that has been quietly shrunk fails only later and somewhere else.
#[test]
fn a_forced_sleep_leaves_an_island_it_finds_alone() {
    let mut s = stack(3);
    for _ in 0..1200 {
        s.step(DT, G, 8);
        if s.awake_count() == 0 {
            break;
        }
    }
    assert_eq!(s.awake_count(), 0, "the fixture never settled on its own");

    // Every body is already down, so there is nothing for this to do.
    assert_eq!(
        s.sleep(&[0, 1, 2]),
        0,
        "bodies that were already asleep were taken out of their island and re-frozen",
    );
    // And the island they settled into is still whole, which is what the count above is
    // really asserting: retiring the bottom still wakes the two it was holding up.
    assert!(
        s.retire(0),
        "the fixture could not retire its own bottom body"
    );
    assert_eq!(
        s.awake_count(),
        2,
        "the natural island did not survive a forced sleep passing over it",
    );
}

// -- a read-only probe: what a rig that will not rest is touching --------------------
//
// Nothing below changes the solver or is compiled outside the tests. It reads the lists a
// step leaves behind -- the contacts, what each one spent, and the settling counters -- and
// sorts them by what the constraint is between, which the public interface cannot say.

/// The kinds a constraint is sorted into by the probe.
const PROBE_KINDS: [&str; 4] = [
    "ground",
    "own rig, shared neighbour",
    "own rig, further apart",
    "between rigs",
];

/// The bones of [`probe_rig`], and the bone each is jointed to towards the pelvis.
const PROBE_BONES: [&str; 17] = [
    "pelvis", "spine1", "spine2", "spine3", "spine4", "armA1", "armA2", "armA3", "armB1", "armB2",
    "armB3", "legA1", "legA2", "legA3", "legB1", "legB2", "legB3",
];
const PROBE_PARENT: [usize; 17] = [0, 0, 1, 2, 3, 3, 5, 6, 3, 8, 9, 0, 11, 12, 0, 14, 15];

/// How many joints lie between two bones of one rig.
fn probe_joints_between(a: usize, b: usize) -> usize {
    let chain = |mut bone: usize| {
        let mut up = vec![bone];
        while bone != 0 {
            bone = PROBE_PARENT[bone];
            up.push(bone);
        }
        up
    };
    let (up_a, up_b) = (chain(a), chain(b));
    for (i, bone) in up_a.iter().enumerate() {
        if let Some(j) = up_b.iter().position(|other| other == bone) {
            return i + j;
        }
    }
    usize::MAX
}

/// The seventeen-bone rig of `tests/articulated_laws.rs`, turned about its pelvis and set
/// down over `at` with its lowest surface `clearance` above the plane.
fn probe_rig(
    into: &mut Skeleton,
    untangled: bool,
    at: (f64, f64),
    turn: Quaternion,
    clearance: f64,
) {
    let base = into.len();
    let pelvis = into.add_body(Body::capsule(8.0, 0.1, 0.16, (0.0, 0.0, 0.0)));
    let mut up = pelvis;
    for i in 0..4 {
        let link = into.add_body(Body::capsule(
            6.0,
            0.08,
            0.2,
            (0.0, 0.2 + 0.2 * i as f64, 0.0),
        ));
        assert!(
            into.add_joint(Joint::free_ball(
                up,
                link,
                (0.0, 0.1, 0.0),
                (0.0, -0.1, 0.0)
            )),
            "the fixture could not build its own rig"
        );
        up = link;
    }
    for limb in 0..4 {
        let (root, side) = if limb < 2 {
            (base + 3, 1.0)
        } else {
            (pelvis, -1.0)
        };
        let side_z = if limb % 2 == 0 { 0.15 } else { -0.15 };
        let mut previous = root;
        for segment in 0..3 {
            // As the laws spawn it, an upper arm starts where the thigh below it is and
            // 0.475 m from its shoulder. Untangled, every joint starts closed and nothing
            // overlaps: arms raised from the shoulders, legs hanging from the hips.
            let along = 0.25 * segment as f64;
            let mut limb_body = Body::capsule(4.0, 0.06, 0.25, (0.0, side * along, side_z));
            if untangled && limb < 2 {
                limb_body.position.1 = 0.725 + along;
                limb_body.orientation =
                    Quaternion::from_axis_angle((1.0, 0.0, 0.0), std::f64::consts::PI);
            } else if untangled {
                limb_body.position.1 = -0.125 - along;
            }
            let body = into.add_body(limb_body);
            let joint = if segment == 0 {
                Joint::free_ball(previous, body, (0.0, 0.0, side_z), (0.0, 0.125, 0.0))
            } else {
                Joint::Hinge {
                    a: previous,
                    b: body,
                    anchor_a: (0.0, -0.125, 0.0),
                    anchor_b: (0.0, 0.125, 0.0),
                    axis_a: (1.0, 0.0, 0.0),
                    axis_b: (1.0, 0.0, 0.0),
                    min: -0.1,
                    max: 2.2,
                }
            };
            assert!(
                into.add_joint(joint),
                "the fixture could not build its own rig"
            );
            previous = body;
        }
    }
    let mut lowest = f64::INFINITY;
    for i in base..into.len() {
        let mut body = into.body(i);
        let p = turn.rotate_point(body.position);
        body.position = (p.0 + at.0, p.1, p.2 + at.1);
        body.orientation = turn.multiply(&body.orientation);
        let half = body.orientation.rotate_point((0.0, body.half_length, 0.0));
        lowest = lowest.min(body.position.1 - half.1.abs() - body.radius);
        into.set_body(i, body);
    }
    for i in base..into.len() {
        let mut body = into.body(i);
        body.position.1 += clearance - lowest;
        into.set_body(i, body);
    }
}

/// The landing-pose ensemble's `k`th turn, as in `tests/articulated_laws.rs`.
fn probe_turn(k: usize) -> Quaternion {
    let n = k as f64;
    let height = 2.0 * (n * 0.618_033_988_75 + 0.1).fract() - 1.0;
    let around = std::f64::consts::TAU * (n * 0.754_877_666_25 + 0.3).fract();
    let angle = std::f64::consts::TAU * (n * 0.569_840_290_99 + 0.7).fract();
    let flat = (1.0 - height * height).max(0.0).sqrt();
    Quaternion::from_axis_angle((flat * around.cos(), height, flat * around.sin()), angle)
}

/// One constraint as the probe read it after a step.
#[derive(Clone, Copy)]
struct ProbeReading {
    loaded: bool,
    depth: f64,
    force: f64,
    driven: f64,
    binding: bool,
    slip: f64,
    revived: bool,
    point: bool,
}

/// What the probe adds up for one kind of constraint.
#[derive(Clone, Copy, Default)]
struct ProbeKind {
    seen: u64,
    loaded: u64,
    depth: f64,
    deepest: f64,
    force: f64,
    driven: f64,
    binding: u64,
    slip: f64,
    worst_slip: f64,
    revived: u64,
    point: u64,
}

/// What the probe adds up over the tail of every world of one scene.
#[derive(Default)]
struct ProbeTally {
    worlds: u64,
    worlds_awake: u64,
    steps: u64,
    kinds: [ProbeKind; 4],
    resets_by_bone: [u64; 17],
    resets_by_touch: [u64; 16],
    rig_steps_awake: u64,
    rig_steps_blocked: u64,
    bodies_awake: u64,
    bodies_unready: u64,
    rigs_restless: u64,
    rigs: u64,
}

impl ProbeTally {
    fn kind(&mut self, kind: usize, read: ProbeReading) {
        let k = &mut self.kinds[kind];
        k.seen += 1;
        k.revived += u64::from(read.revived);
        k.point += u64::from(read.point);
        k.depth += read.depth.max(0.0);
        k.deepest = k.deepest.max(read.depth);
        if read.loaded {
            k.loaded += 1;
            k.force += read.force;
            k.driven += read.driven;
            k.binding += u64::from(read.binding);
            k.slip += read.slip;
            k.worst_slip = k.worst_slip.max(read.slip);
        }
    }

    fn print(&self, name: &str) {
        println!(
            "{name}: {} of {} worlds awake at the end; per awake world-step of the tail:",
            self.worlds_awake, self.worlds
        );
        let steps = self.steps.max(1) as f64;
        println!("  kind                        a step  loaded  revived  1-point  depth mm (mean/max)  force N  driven/normal  cone binds  slip mm/step (mean/max)");
        for (k, name) in self.kinds.iter().zip(PROBE_KINDS) {
            let (seen, loaded) = (k.seen.max(1) as f64, k.loaded.max(1) as f64);
            println!(
                "  {name:<26} {:>7.2} {:>6.0}% {:>7.0}% {:>7.0}% {:>10.3} / {:<7.3} {:>8.1} {:>13.3} {:>10.0}% {:>10.4} / {:.4}",
                k.seen as f64 / steps,
                100.0 * k.loaded as f64 / seen,
                100.0 * k.revived as f64 / seen,
                100.0 * k.point as f64 / seen,
                1e3 * k.depth / seen,
                1e3 * k.deepest,
                k.force / loaded,
                k.driven / k.force.max(1e-30),
                100.0 * k.binding as f64 / loaded,
                1e3 * k.slip / loaded,
                1e3 * k.worst_slip,
            );
        }
        println!(
            "  rigs: {} of {} had a window reset in the tail; of {} awake rig-steps {:.1}% had every bone ready and were held awake by a neighbour; {:.2} bones unready of {:.2} awake a step",
            self.rigs_restless,
            self.rigs,
            self.rig_steps_awake,
            100.0 * self.rig_steps_blocked as f64 / self.rig_steps_awake.max(1) as f64,
            self.bodies_unready as f64 / steps,
            self.bodies_awake as f64 / steps,
        );
        let total: u64 = self.resets_by_touch.iter().sum();
        print!("  window resets by what the bone was loaded by ({total}):");
        let mut order: Vec<usize> = (0..16).collect();
        order.sort_by_key(|&m| std::cmp::Reverse(self.resets_by_touch[m]));
        for m in order.into_iter().filter(|&m| self.resets_by_touch[m] > 0) {
            let mut what = String::new();
            for (bit, kind) in PROBE_KINDS.iter().enumerate() {
                if m & (1 << bit) != 0 {
                    if !what.is_empty() {
                        what.push_str(" + ");
                    }
                    what.push_str(kind);
                }
            }
            if what.is_empty() {
                what.push_str("nothing");
            }
            print!(
                " [{what}] {:.0}%;",
                100.0 * self.resets_by_touch[m] as f64 / total.max(1) as f64
            );
        }
        println!();
        print!("  window resets by bone:");
        let mut order: Vec<usize> = (0..17).collect();
        order.sort_by_key(|&b| std::cmp::Reverse(self.resets_by_bone[b]));
        for b in order.into_iter().take(8) {
            print!(
                " {} {:.0}%;",
                PROBE_BONES[b],
                100.0 * self.resets_by_bone[b] as f64 / total.max(1) as f64
            );
        }
        println!();
    }
}

/// How a probe world is laid out: `rigs` rigs on a grid of `pitch`, `turned` to the
/// landing poses from `first_pose` on or upright, at `draw`.
#[derive(Clone, Copy)]
struct ProbeScene {
    rigs: usize,
    pitch: f64,
    turned: bool,
    draw: usize,
    first_pose: usize,
    self_collision: bool,
    untangled: bool,
}

/// One world, stepped two thousand times, its last three hundred steps read into `tally`
/// while anything in it is awake.
fn probe_world(scene: ProbeScene, tally: &mut ProbeTally) {
    const STEPS: usize = 2000;
    const TAIL: usize = 300;
    let rigs = scene.rigs;
    let mut s = Skeleton::new();
    s.set_ground((0.0, 1.0, 0.0), 0.0);
    s.set_self_collision(scene.self_collision);
    let side = (rigs as f64).sqrt().ceil() as usize;
    for k in 0..rigs {
        let turn = if scene.turned {
            probe_turn(scene.first_pose + k)
        } else {
            Quaternion::identity()
        };
        let at = (
            (k % side) as f64 * scene.pitch,
            (k / side) as f64 * scene.pitch,
        );
        probe_rig(
            &mut s,
            scene.untangled,
            at,
            turn,
            0.55 * (1.0 + scene.draw as f64 * 1e-12),
        );
    }
    let window = |s: &Skeleton, i: usize| {
        sleep::settling_steps((s.radius[i] + s.half_length[i]).max(1e-3), 9.80665, DT)
    };
    let mut restless = vec![false; rigs];
    let mut touch = vec![0u8; s.len()];
    tally.worlds += 1;
    tally.rigs += rigs as u64;
    for step in 1..=STEPS {
        s.step(DT, G, 8);
        if step <= STEPS - TAIL || !s.awake.any() {
            continue;
        }
        if step == STEPS {
            tally.worlds_awake += 1;
        }
        tally.steps += 1;
        touch.iter_mut().for_each(|t| *t = 0);
        let point_velocity =
            |i: usize, r: (f64, f64, f64)| add(s.velocity[i], cross(s.angular_velocity[i], r));
        for (k, contact) in s.contacts.iter().enumerate() {
            let spent = s.contact_impulse[k];
            let (ra, rb) = (
                rotate(s.orientation[contact.a], contact.local_a),
                rotate(s.orientation[contact.b], contact.local_b),
            );
            let depth = dot(
                sub(
                    add(s.position[contact.a], ra),
                    add(s.position[contact.b], rb),
                ),
                contact.normal,
            );
            let relative = sub(point_velocity(contact.a, ra), point_velocity(contact.b, rb));
            let slip = length(sub(
                relative,
                scale(contact.normal, dot(relative, contact.normal)),
            )) * DT;
            let kind = if contact.a / 17 != contact.b / 17 {
                3
            } else if probe_joints_between(contact.a % 17, contact.b % 17) <= 2 {
                1
            } else {
                2
            };
            let loaded = spent.normal > 0.0;
            tally.kind(
                kind,
                ProbeReading {
                    loaded,
                    depth,
                    force: spent.normal / (DT * DT),
                    driven: spent.driven / (DT * DT),
                    binding: loaded
                        && length(spent.tangential) >= 0.999 * s.friction * spent.normal,
                    slip,
                    revived: contact.revived,
                    point: contact.span == (0.0, 0.0, 0.0),
                },
            );
            if loaded {
                touch[contact.a] |= 1 << kind;
                touch[contact.b] |= 1 << kind;
            }
        }
        for (k, contact) in s.ground_contacts.iter().enumerate() {
            let patch = s.ground_impulse[k];
            let i = contact.body;
            let depth = contact
                .local
                .iter()
                .map(|&local| {
                    contact.distance
                        - dot(
                            contact.normal,
                            add(s.position[i], rotate(s.orientation[i], local)),
                        )
                })
                .fold(f64::NEG_INFINITY, f64::max);
            let at = point_velocity(i, rotate(s.orientation[i], patch.local_load));
            let loaded = patch.spent.normal > 0.0;
            tally.kind(
                0,
                ProbeReading {
                    loaded,
                    depth,
                    force: patch.spent.normal / (DT * DT),
                    driven: patch.spent.driven / (DT * DT),
                    binding: loaded
                        && length(patch.spent.tangential)
                            >= 0.999 * s.friction * patch.spent.normal,
                    slip: length(sub(at, scale(contact.normal, dot(at, contact.normal)))) * DT,
                    revived: false,
                    point: false,
                },
            );
            if loaded {
                touch[i] |= 1;
            }
        }
        for (rig, restless) in restless.iter_mut().enumerate() {
            let bones = rig * 17..rig * 17 + 17;
            if !s.awake.get(bones.start) {
                continue;
            }
            tally.rig_steps_awake += 1;
            let unready = bones
                .clone()
                .filter(|&i| s.still_steps[i] < window(&s, i))
                .count();
            tally.bodies_awake += 17;
            tally.bodies_unready += unready as u64;
            if unready == 0 {
                tally.rig_steps_blocked += 1;
            }
            for i in bones {
                // A count of zero after a step is a window that was reset on it: the body
                // moved further than the settling test allows.
                if s.still_steps[i] == 0 {
                    *restless = true;
                    tally.resets_by_bone[i % 17] += 1;
                    tally.resets_by_touch[touch[i] as usize] += 1;
                }
            }
        }
    }
    tally.rigs_restless += restless.iter().filter(|&&r| r).count() as u64;
}

/// **Not a law: a reading.** What the constraints of a rig that has not come to rest are
/// between, how deep each kind is left after the solve, what it carries, whether its
/// friction is at the cone, and which bones' settling windows keep being reset and by
/// what. Printed for a lone rig at every landing pose and for heaps of two, four and
/// eight, with and without self-collision, as the laws spawn a rig and untangled.
#[test]
#[ignore = "a diagnostic that prints tables and asserts nothing; minutes unless optimised"]
fn probe_what_a_restless_rig_is_touching() {
    for untangled in [false, true] {
        let spawn = if untangled {
            "untangled"
        } else {
            "as the laws spawn it"
        };
        for self_collision in [true, false] {
            let mut tally = ProbeTally::default();
            for draw in 0..2 {
                for first_pose in 0..20 {
                    probe_world(
                        ProbeScene {
                            rigs: 1,
                            pitch: 0.7,
                            turned: true,
                            draw,
                            first_pose,
                            self_collision,
                            untangled,
                        },
                        &mut tally,
                    );
                }
            }
            tally.print(&format!(
                "lone rig {spawn}, 20 landing poses x 2 draws, self-collision {self_collision}"
            ));
        }
        for rigs in [2, 4, 8] {
            for self_collision in [true, false] {
                let mut tally = ProbeTally::default();
                for draw in 0..8 {
                    probe_world(
                        ProbeScene {
                            rigs,
                            pitch: 0.7,
                            turned: true,
                            draw,
                            first_pose: 0,
                            self_collision,
                            untangled,
                        },
                        &mut tally,
                    );
                }
                tally.print(&format!("heap of {rigs} {spawn} at the landing poses, 8 draws, self-collision {self_collision}"));
            }
        }
    }
}
