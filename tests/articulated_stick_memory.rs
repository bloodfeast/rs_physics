//! Stick memory (`Skeleton::set_stick_memory(true)`) keeps the solver deterministic: the
//! same run twice is bit-identical, and the answer does not depend on how many threads
//! computed it. The memory is a map keyed by body pair that is read back at the start of
//! the next step, so an order that depended on the schedule would show up here.

use rs_physics::articulated::{Body, Skeleton};
use rs_physics::models::Quaternion;

const DT: f64 = 1.0 / 60.0;
const G: (f64, f64, f64) = (0.0, -9.80665, 0.0);
const SIDE: usize = 18;
const DEEP: usize = 4;
const STEPS: usize = 300;

/// The same broad, disorderly heap the other determinism laws use, so that thousands of
/// contacts are live and the solve really does divide its work across lanes.
fn heap() -> Skeleton {
    let mut s = Skeleton::new();
    s.set_ground((0.0, 1.0, 0.0), 0.0);
    for high in 0..DEEP {
        for row in 0..SIDE {
            for column in 0..SIDE {
                let n = (high * SIDE * SIDE + row * SIDE + column) as f64;
                let mut body = Body::capsule(
                    4.0,
                    0.08,
                    0.4,
                    (
                        column as f64 * 0.55 + 0.02 * (n * 1.7).sin(),
                        0.3 + 0.55 * high as f64,
                        row as f64 * 0.55 + 0.02 * (n * 2.3).cos(),
                    ),
                );
                let axis = (1.0, 0.3 * (n * 0.9).sin(), 0.7 * (n * 1.3).cos());
                let norm = (axis.0 * axis.0 + axis.1 * axis.1 + axis.2 * axis.2).sqrt();
                body.orientation = Quaternion::from_axis_angle(
                    (axis.0 / norm, axis.1 / norm, axis.2 / norm),
                    0.4 * n,
                );
                s.add_body(body);
            }
        }
    }
    s
}

fn state(memory: bool) -> Vec<[u64; 6]> {
    let mut s = heap();
    s.set_stick_memory(memory);
    let mut ever_parallel = false;
    for _ in 0..STEPS {
        s.step(DT, G, 8);
        ever_parallel |= s.solved_in_parallel();
    }
    assert!(
        ever_parallel || rayon::current_num_threads() == 1,
        "no step divided its work across lanes, so the comparison ran on one thread",
    );
    (0..s.len())
        .map(|i| {
            let p = s.position(i);
            let v = s.velocity(i);
            [p.0, p.1, p.2, v.0, v.1, v.2].map(f64::to_bits)
        })
        .collect()
}

#[test]
fn stick_memory_is_bit_identical_twice_and_across_thread_counts() {
    let first = state(true);
    let second = state(true);
    assert_eq!(
        first, second,
        "the same run with stick memory on gave two answers"
    );

    for threads in [1usize, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a thread pool");
        let answer = pool.install(|| state(true));
        assert_eq!(
            first, answer,
            "stick memory gave a different answer on {threads} threads"
        );
    }

    // The fixture has to exercise the memory, or the above compares nothing.
    assert_ne!(first, state(false), "the heap never engaged stick memory");
}
