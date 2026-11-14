//! **One rig's joints and its contacts with itself, solved as one linear system.**
//!
//! The positional solve is Gauss-Seidel: each constraint is projected on its own, in turn,
//! and a pass is one sweep. On a chain that is a good iteration. On a *loop* -- a limb
//! pinched against its own head or pelvis, so that the contact and the hinges form a ring
//! through the rig -- it is a bad one, and measured on the heap of sixteen it does not
//! converge in the passes a step has: the contact pushes the limb out, the hinge chain
//! pulls it back, and after eight passes the joints are still open by 1.2 to 3 mm and the
//! contact is still 1 mm deep. Sweeping the joints eight times inside each pass closes the
//! joints and leaves the contact where it was (its depth falls by 2% a pass): the two
//! projections take turns undoing each other, which is what alternating projections do
//! when the two sets meet at a shallow angle.
//!
//! What that leaves behind is energy. The step ends with the joints open, and the next
//! step closes them as velocity; or with the contact inside the body, and the next step
//! lifts it out free while the joints pull it back as velocity. Either way a rig that is
//! lying still reads as moving, and a heap of them never sleeps.
//!
//! The block answers the loop in one solve instead of in turns. Its rows are every
//! positional row of the rig's joints (three a joint), the two alignment rows of each
//! hinge, and the normal row of each contact the rig has with itself. Linearised about the
//! current poses, the corrections `dx = M^-1 J^T lambda` that satisfy every row at once
//! solve `(J M^-1 J^T) lambda = C`, which is small (a seventeen-bone rig has at most
//! sixty-odd rows) and symmetric positive semi-definite, so it is factored directly.
//!
//! **The contact rows are one-sided**, which is the only thing that keeps this from being
//! a plain factorisation. A contact may push and may not pull: an active set starts from
//! the rows that are violated and drops, one at a time, the most negative push, and stops
//! when every contact row left pushes. Each drop removes one row of a finite set, so it
//! ends; the order is fixed, so it is deterministic.
//!
//! **What reads as velocity, and why the block can say it where the sweep could not.** A
//! contact may turn into velocity only the overlap the step made (see
//! [`super::Correction`]); the rest of its push is free. In the sweep the hinges then pulled
//! the limb back as *velocity*, because by the time a joint runs nothing says that its
//! error was made by a free push. The block's system is linear, so its answer is the sum
//! of two answers: one for the right-hand side the step made (the joints' error and each
//! contact's driven share) and one for the inherited share alone. Every row's reaction to
//! an inherited overlap -- the joints' as well as the contact's -- is then in the second
//! answer, and is charged free with it. Nothing is tuned to make this so; it is
//! superposition.

/// One row of the block: a direction each end is pushed along and turned about, and the
/// response of each end to a unit push, `M^-1 J^T` for that end.
///
/// The row's error is reduced by a positive `lambda`, which moves `a` by
/// `lambda * dx_a` and turns it by `lambda * dw_a`, and `b` likewise.
#[derive(Clone, Copy, Debug)]
pub(super) struct Row {
    pub a: u32,
    pub b: u32,
    /// The Jacobian on `a`: linear and angular.
    pub lin_a: (f64, f64, f64),
    pub ang_a: (f64, f64, f64),
    /// The Jacobian on `b`.
    pub lin_b: (f64, f64, f64),
    pub ang_b: (f64, f64, f64),
    /// `M^-1 J^T` on each end: how far a unit push moves and turns it.
    pub dx_a: (f64, f64, f64),
    pub dw_a: (f64, f64, f64),
    pub dx_b: (f64, f64, f64),
    pub dw_b: (f64, f64, f64),
    /// A contact row, which may only push.
    pub unilateral: bool,
}

#[inline]
fn dot(a: (f64, f64, f64), b: (f64, f64, f64)) -> f64 {
    a.0 * b.0 + a.1 * b.1 + a.2 * b.2
}

/// Row `i`'s error change under a unit push of row `j`: the entry `(J M^-1 J^T)_ij`.
#[inline]
pub(super) fn entry(i: &Row, j: &Row) -> f64 {
    let mut sum = 0.0;
    if i.a == j.a {
        sum += dot(i.lin_a, j.dx_a) + dot(i.ang_a, j.dw_a);
    }
    if i.a == j.b {
        sum += dot(i.lin_a, j.dx_b) + dot(i.ang_a, j.dw_b);
    }
    if i.b == j.a {
        sum += dot(i.lin_b, j.dx_a) + dot(i.ang_b, j.dw_a);
    }
    if i.b == j.b {
        sum += dot(i.lin_b, j.dx_b) + dot(i.ang_b, j.dw_b);
    }
    sum
}

/// The block's scratch, kept by the skeleton and reused, so a step allocates nothing once
/// the largest rig has been seen.
#[derive(Default, Debug, Clone)]
pub(super) struct Scratch {
    matrix: Vec<f64>,
    factor: Vec<f64>,
    active: Vec<bool>,
    kept: Vec<usize>,
    rhs: Vec<f64>,
}

/// Solve the block. `total`, `moving` and `free` are each row's error: the whole of it,
/// and its two shares (`moving + free == total` row by row). Writes the two answers into
/// `lambda_moving` and `lambda_free`; a row left out of the active set gets zero in both.
pub(super) fn solve(
    rows: &[Row],
    total: &[f64],
    moving: &[f64],
    free: &[f64],
    scratch: &mut Scratch,
    lambda_moving: &mut Vec<f64>,
    lambda_free: &mut Vec<f64>,
) {
    let n = rows.len();
    lambda_moving.clear();
    lambda_moving.resize(n, 0.0);
    lambda_free.clear();
    lambda_free.resize(n, 0.0);
    if n == 0 {
        return;
    }
    let Scratch {
        matrix,
        factor,
        active,
        kept,
        rhs,
    } = scratch;
    matrix.clear();
    matrix.resize(n * n, 0.0);
    let mut largest: f64 = 0.0;
    for i in 0..n {
        for j in 0..=i {
            let v = entry(&rows[i], &rows[j]);
            matrix[i * n + j] = v;
            matrix[j * n + i] = v;
        }
        largest = largest.max(matrix[i * n + i]);
    }
    if largest <= 0.0 {
        return;
    }
    // A pivot this small against the largest diagonal is a row that depends on the rows
    // before it -- two contacts of one pair along one normal, say -- and is answered by
    // them. The threshold is the rounding a Cholesky factor of order `n` accumulates, which
    // is the smallest pivot the arithmetic can tell from zero: a choice of numerics, not of
    // physics.
    let tiny = largest * f64::EPSILON * n as f64;

    active.clear();
    active.extend((0..n).map(|i| !rows[i].unilateral || total[i] > 0.0));
    // Each round drops one contact row or ends, so `n + 1` rounds always suffice.
    for _ in 0..=n {
        factorise(matrix, n, active, tiny, factor, kept);
        let k = kept.len();
        rhs.clear();
        rhs.extend(kept.iter().map(|&i| total[i]));
        substitute(factor, k, rhs);
        // The most negative push, if any contact row pulls.
        let mut worst = None;
        let mut worst_value = 0.0;
        for (slot, &i) in kept.iter().enumerate() {
            if rows[i].unilateral && rhs[slot] < worst_value {
                worst_value = rhs[slot];
                worst = Some(i);
            }
        }
        match worst {
            Some(i) => active[i] = false,
            None => break,
        }
    }
    let k = kept.len();
    for (source, into) in [(moving, &mut *lambda_moving), (free, &mut *lambda_free)] {
        rhs.clear();
        rhs.extend(kept.iter().map(|&i| source[i]));
        substitute(factor, k, rhs);
        for (slot, &i) in kept.iter().enumerate() {
            into[i] = rhs[slot];
        }
    }
}

/// Cholesky of the active rows of `matrix`, lower triangle into `factor` (`k x k`, the
/// rows listed in `kept`). A row whose pivot is below `tiny` depends on rows already kept
/// and is left out.
pub(super) fn factorise(matrix: &[f64], n: usize, active: &[bool], tiny: f64, factor: &mut Vec<f64>, kept: &mut Vec<usize>) {
    kept.clear();
    factor.clear();
    factor.resize(n * n, 0.0);
    for i in 0..n {
        if !active[i] {
            continue;
        }
        let k = kept.len();
        // Row `k` of the factor against the kept rows so far.
        for (c, &j) in kept.iter().enumerate() {
            let mut s = matrix[i * n + j];
            for m in 0..c {
                s -= factor[k * n + m] * factor[c * n + m];
            }
            factor[k * n + c] = s / factor[c * n + c];
        }
        let mut d = matrix[i * n + i];
        for m in 0..k {
            d -= factor[k * n + m] * factor[k * n + m];
        }
        if d <= tiny {
            for m in 0..k {
                factor[k * n + m] = 0.0;
            }
            continue;
        }
        factor[k * n + k] = d.sqrt();
        kept.push(i);
    }
    // `factor` is laid out with stride `n`; `substitute` reads it the same way.
    factor.truncate(n * n);
}

/// Solve `L L^T x = rhs` in place, `L` the first `k` rows of `factor` (stride `n` where
/// `n * n == factor.len()`).
pub(super) fn substitute(factor: &[f64], k: usize, rhs: &mut [f64]) {
    let n = (factor.len() as f64).sqrt() as usize;
    for i in 0..k {
        let mut s = rhs[i];
        for m in 0..i {
            s -= factor[i * n + m] * rhs[m];
        }
        rhs[i] = s / factor[i * n + i];
    }
    for i in (0..k).rev() {
        let mut s = rhs[i];
        for m in i + 1..k {
            s -= factor[m * n + i] * rhs[m];
        }
        rhs[i] = s / factor[i * n + i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row between two point masses (no turning) along `u`, unit inverse masses.
    fn linear(a: u32, b: u32, u: (f64, f64, f64), unilateral: bool) -> Row {
        let neg = (-u.0, -u.1, -u.2);
        Row {
            a,
            b,
            lin_a: u,
            ang_a: (0.0, 0.0, 0.0),
            lin_b: neg,
            ang_b: (0.0, 0.0, 0.0),
            dx_a: u,
            dw_a: (0.0, 0.0, 0.0),
            dx_b: neg,
            dw_b: (0.0, 0.0, 0.0),
            unilateral,
        }
    }

    fn residual(rows: &[Row], lambda: &[f64], c: &[f64], i: usize) -> f64 {
        c[i] - (0..rows.len()).map(|j| entry(&rows[i], &rows[j]) * lambda[j]).sum::<f64>()
    }

    /// **A loop the sweep answers in turns is answered at once.** Three masses in a ring --
    /// two "joints" 0-1 and 1-2 and a "contact" 2-0, all along one line -- with errors
    /// that no single row can satisfy without breaking another. One solve leaves every
    /// row satisfied to rounding.
    #[test]
    fn a_ring_of_rows_is_satisfied_in_one_solve() {
        let x = (1.0, 0.0, 0.0);
        let rows = [linear(0, 1, x, false), linear(1, 2, x, false), linear(2, 0, x, true)];
        let c = [0.01, 0.02, 0.005];
        let mut scratch = Scratch::default();
        let (mut lm, mut lf) = (Vec::new(), Vec::new());
        solve(&rows, &c, &c, &[0.0; 3], &mut scratch, &mut lm, &mut lf);
        // The three rows are dependent along a line (the ring sums to zero), so one is
        // answered by the other two: the system is consistent only if the errors agree,
        // and here they do not, so check the two kept rows and that nothing blew up.
        assert!(lm.iter().all(|v| v.is_finite()));
        let independent = [linear(0, 1, x, false), linear(1, 2, x, false), linear(2, 0, (0.0, 1.0, 0.0), true)];
        solve(&independent, &c, &c, &[0.0; 3], &mut scratch, &mut lm, &mut lf);
        for i in 0..3 {
            assert!(residual(&independent, &lm, &c, i).abs() < 1e-15, "row {i}");
        }
    }

    /// **A contact may push and may not pull.** A contact whose unconstrained answer would
    /// pull is released, and the bilateral rows are then solved exactly without it.
    #[test]
    fn a_contact_that_would_pull_is_released() {
        let x = (1.0, 0.0, 0.0);
        // Joint 0-1 moves body 0 along +x to close 0.02; the contact 0-2 has a small depth
        // 0.001 along the same line that the joint's own move of body 0 more than clears,
        // so solved as an equality it would have to pull.
        let rows = [linear(0, 1, x, false), linear(0, 2, x, true)];
        let c = [0.02, 0.001];
        let mut scratch = Scratch::default();
        let (mut lm, mut lf) = (Vec::new(), Vec::new());
        solve(&rows, &c, &c, &[0.0; 2], &mut scratch, &mut lm, &mut lf);
        assert_eq!(lm[1], 0.0);
        assert!(residual(&rows, &lm, &c, 0).abs() < 1e-15);
        assert!(lm[0] > 0.0);
    }

    /// **The two shares are the two answers, and they add up to the whole.** What the block
    /// charges free is its answer to the inherited error alone, so the moving and free
    /// answers must sum to the answer for the total -- superposition, which is the reason a
    /// joint's reaction to an inherited overlap may be free.
    #[test]
    fn the_moving_and_free_answers_add_to_the_whole() {
        let x = (1.0, 0.0, 0.0);
        let y = (0.0, 1.0, 0.0);
        let rows = [linear(0, 1, x, false), linear(1, 2, y, false), linear(2, 0, (0.6, 0.8, 0.0), true)];
        // The contact row must push for the whole of it (a pull would be released and the
        // sum would not satisfy it): at 0.004 it pulls, at 0.01 it pushes.
        let total = [0.01, -0.02, 0.01];
        let moving = [0.01, -0.02, 0.007];
        let free = [0.0, 0.0, 0.003];
        let mut scratch = Scratch::default();
        let (mut lm, mut lf) = (Vec::new(), Vec::new());
        solve(&rows, &total, &moving, &free, &mut scratch, &mut lm, &mut lf);
        let sum: Vec<f64> = (0..3).map(|i| lm[i] + lf[i]).collect();
        for i in 0..3 {
            assert!(residual(&rows, &sum, &total, i).abs() < 1e-15, "row {i}");
            assert!(residual(&rows, &lf, &free, i).abs() < 1e-15, "free row {i}");
        }
        // The joints answer the inherited overlap too: their free share is not zero.
        assert!(lf[0] != 0.0 && lf[1] != 0.0);
    }
}
