//! `untwist`: a step's own twist about the normal is charged as motion, the stored twist
//! as free, and both draw on one budget.

use super::*;

const UP: (f64, f64, f64) = (0.0, 1.0, 0.0);

fn about_up(angle: f64) -> Quaternion {
    Quaternion::from_axis_angle(UP, angle)
}

/// A unit-inertia body that has turned `own` about the normal this step, and whose stored
/// memory says it is `owed` away from where it was.
fn body_and_memory(own: f64, owed: f64) -> (Gathered, RollMemory) {
    let inv_inertia = (1.0, 1.0, 1.0);
    let orientation = about_up(own);
    let body = Gathered {
        now: Pose {
            position: (0.0, 0.0, 0.0),
            orientation,
            inv_mass: 1.0,
            inv_inertia,
            world_inv_inertia: SymMat3::of(orientation, inv_inertia),
        },
        prev_position: (0.0, 0.0, 0.0),
        prev_orientation: Quaternion::identity(),
        radius: 0.1,
    };
    // `owed` is how far the step began from where the memory says the body was.
    let memory = RollMemory {
        orientation: about_up(-owed),
        hold: f64::INFINITY,
    };
    (body, memory)
}

fn run(own: f64, owed: f64, normal_impulse: f64) -> (Correction, f64) {
    let (body, memory) = body_and_memory(own, owed);
    let mut taken = 0.0;
    // A span of 2 m is a half length of 1, so with friction 1 the budget is N / 2 (see
    // `twist_friction_limit`). Angles are small because `turned_since` is 2 sin(a / 2).
    let out = untwist(
        Correction::none(),
        &body,
        UP,
        (2.0, 0.0, 0.0),
        1.0,
        normal_impulse,
        &mut taken,
        memory,
    );
    (out, taken)
}

fn angle_of(q: Quaternion) -> f64 {
    2.0 * q.y.atan2(q.w)
}

#[test]
fn its_own_twist_is_charged_as_motion_and_the_stored_twist_as_free() {
    let (out, taken) = run(0.02, 0.04, 100.0);
    assert!(
        (angle_of(out.rotation) + 0.02).abs() < 1e-5,
        "moving: {}",
        angle_of(out.rotation)
    );
    assert!(
        (angle_of(out.free_rotation) + 0.04).abs() < 1e-5,
        "free: {}",
        angle_of(out.free_rotation)
    );
    assert!((taken + 0.06).abs() < 1e-5, "taken {taken}");
}

#[test]
fn the_two_draw_on_one_budget_and_the_step_s_own_twist_is_answered_first() {
    // Budget N / 2 = 0.03: the own 0.02 fits, the stored 0.04 gets what is left, 0.01.
    let (out, taken) = run(0.02, 0.04, 0.06);
    assert!((angle_of(out.rotation) + 0.02).abs() < 1e-5);
    assert!(
        (angle_of(out.free_rotation) + 0.01).abs() < 1e-5,
        "free: {}",
        angle_of(out.free_rotation)
    );
    assert!((taken + 0.03).abs() < 1e-5, "taken {taken}");

    // A budget smaller than the own twist is spent on the own twist alone.
    let (out, taken) = run(0.02, 0.04, 0.02);
    assert!((angle_of(out.rotation) + 0.01).abs() < 1e-5);
    assert!(
        angle_of(out.free_rotation).abs() < 1e-5,
        "stored twist got budget it should not have"
    );
    assert!((taken + 0.01).abs() < 1e-5);
}
