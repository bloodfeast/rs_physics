//! PROBE (RAGDOLL heap-solve cost probe, branch ragdoll-heap-probe; never on the default
//! path): the glue between the skeleton and [`super::heap_solve`], its env knobs, its
//! per-step statistics and the read-only `zz_*` hooks the heap-of-16 test reads.
//!
//! Knobs (all default off):
//! - `SCRATCH_HEAP`: run the coupled heap solve once a pass, after the sweep.
//! - `SCRATCH_HEAP_ORDER=natural|md`: the ordering the solve uses (default `md`).
//! - `SCRATCH_HEAP_BOTH`: also analyse the other ordering each step, for its sizes only.
//! - `SCRATCH_DENSE_EVERY=N`: every Nth step, on the first pass, factor the same matrix
//!   through the dense block and compare.
//! - `SCRATCH_HEAP_TRACE_BODY=B`, `_FROM`, `_TO`: per pass, body B's joint gaps and
//!   contact depths after the sweep and after the heap solve, for steps FROM..=TO.

use std::sync::OnceLock;
use std::time::Instant;

use super::block::{self, Row};
use super::heap_solve::{Heap, Ordering, Symbolic};
use super::{add, cross, dot, normalized, rotate, scale, sub, Correction, Joint, Skeleton};
use crate::models::Quaternion;

/// One body's share of the answer, gathered over the rows that name it, applied once.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct BodyDeltaP {
    moving_x: (f64, f64, f64),
    moving_w: (f64, f64, f64),
    free_x: (f64, f64, f64),
    free_w: (f64, f64, f64),
    touched: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Knobs {
    pub heap: bool,
    pub ordering: Ordering,
    pub both: bool,
    pub dense_every: usize,
    pub trace_body: usize,
    pub trace_from: usize,
    pub trace_to: usize,
}

pub(super) fn knobs() -> &'static Knobs {
    static K: OnceLock<Knobs> = OnceLock::new();
    K.get_or_init(|| {
        let var = |n: &str| std::env::var(n).ok();
        let num = |n: &str, d: usize| var(n).and_then(|v| v.parse().ok()).unwrap_or(d);
        Knobs {
            heap: var("SCRATCH_HEAP").is_some(),
            ordering: if var("SCRATCH_HEAP_ORDER").as_deref() == Some("natural") { Ordering::Natural } else { Ordering::MinDegree },
            both: var("SCRATCH_HEAP_BOTH").is_some(),
            dense_every: num("SCRATCH_DENSE_EVERY", 0),
            trace_body: num("SCRATCH_HEAP_TRACE_BODY", usize::MAX),
            trace_from: num("SCRATCH_HEAP_TRACE_FROM", 3580),
            trace_to: num("SCRATCH_HEAP_TRACE_TO", 3590),
        }
    })
}

/// One step of the heap solve, for the probe's table. Times in seconds.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ZzHeapStats {
    pub step: usize,
    pub rows: usize,
    pub rows_joint: usize,
    pub rows_hinge: usize,
    pub rows_self: usize,
    pub rows_rigrig: usize,
    pub rows_free: usize,
    pub groups: usize,
    pub nnz_a: usize,
    pub nnz_l: usize,
    pub flops: f64,
    pub other_nnz_a: usize,
    pub other_nnz_l: usize,
    pub other_flops: f64,
    pub t_analyse: f64,
    pub t_assemble: f64,
    pub t_factor: f64,
    pub t_solve: f64,
    pub t_apply: f64,
    pub factorisations: usize,
    pub multi_round_solves: usize,
    pub max_rounds: usize,
    pub dense_n: usize,
    pub dense_s: f64,
    pub dense_rel: f64,
    pub dense_residual: f64,
    pub sparse_residual: f64,
    pub dense_cut_diff: usize,
}

#[derive(Clone, Debug, Default)]
pub(super) struct HeapProbe {
    heap: Heap,
    rows: Vec<Row>,
    total: Vec<f64>,
    moving: Vec<f64>,
    free: Vec<f64>,
    lm: Vec<f64>,
    lf: Vec<f64>,
    contact: Vec<u32>,
    rank: Vec<u64>,
    moves: Vec<bool>,
    delta: Vec<BodyDeltaP>,
    touched: Vec<u32>,
    /// Rig label (lowest body of the jointed component), rig size, body depth from the root.
    rig: Vec<u32>,
    rig_size: Vec<u32>,
    depth: Vec<u32>,
    built_for: (usize, usize),
    step: usize,
    stats: ZzHeapStats,
}

impl Skeleton {
    pub(super) fn heap_probe_begin_step(&mut self) {
        let p = &mut self.heap_probe;
        p.step += 1;
        p.stats = ZzHeapStats { step: p.step, ..ZzHeapStats::default() };
    }

    fn heap_probe_labels(&mut self) {
        let n = self.position.len();
        let p = &mut self.heap_probe;
        if p.built_for == (n, self.joints.len()) {
            return;
        }
        p.built_for = (n, self.joints.len());
        p.rig.clear();
        p.rig.extend(0..n as u32);
        loop {
            let mut changed = false;
            for joint in self.joints.iter() {
                let (a, b) = joint.bodies();
                let low = p.rig[a].min(p.rig[b]);
                for e in [a, b] {
                    if p.rig[e] != low {
                        p.rig[e] = low;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        p.rig_size.clear();
        p.rig_size.resize(n, 0);
        for i in 0..n {
            p.rig_size[p.rig[i] as usize] += 1;
        }
        p.depth.clear();
        p.depth.extend((0..n).map(|i| if p.rig[i] as usize == i { 0 } else { u32::MAX }));
        loop {
            let mut changed = false;
            for joint in self.joints.iter() {
                let (a, b) = joint.bodies();
                for (x, y) in [(a, b), (b, a)] {
                    if p.depth[x] != u32::MAX && p.depth[x] + 1 < p.depth[y] {
                        p.depth[y] = p.depth[x] + 1;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// **The coupled heap solve**, once a pass after the sweep. Rows, charge split and
    /// application as the per-rig block of RAGDOLL-3F, over every awake body at once.
    pub(super) fn solve_heap(&mut self, pass: usize) {
        let k = *knobs();
        self.heap_probe_labels();
        let t0 = Instant::now();
        let Skeleton {
            position,
            orientation,
            prev_position,
            prev_orientation,
            inv_mass,
            inv_inertia,
            radius,
            joints,
            contacts,
            contact_impulse,
            awake,
            heap_probe,
            ..
        } = self;
        let n_bodies = position.len();
        let HeapProbe { heap, rows, total, moving, free, lm, lf, contact, rank, moves, delta, touched, rig, rig_size, depth, stats, step, .. } =
            heap_probe;
        moves.clear();
        moves.extend((0..n_bodies).map(|i| awake.get(i) && inv_mass[i] > 0.0));
        rows.clear();
        total.clear();
        moving.clear();
        free.clear();
        contact.clear();
        rank.clear();
        let bodies = super::scatter::Bodies::of(position, orientation, prev_position, prev_orientation);
        // SAFETY: one thread, nothing else holds these arrays while this runs.
        let pose = |i: usize| unsafe { bodies.pose(i, inv_mass, inv_inertia) };
        let (mut n_joint, mut n_hinge, mut n_self, mut n_rigrig, mut n_free) = (0, 0, 0, 0, 0);
        {
            let mut push = |a: usize, b: usize, lin_a, ang_a, lin_b, ang_b, unilateral, c: f64, m: f64, which: u32, r: u64| {
                let (pa, pb) = (pose(a), pose(b));
                let (ka, kb) = (if moves[a] { 1.0 } else { 0.0 }, if moves[b] { 1.0 } else { 0.0 });
                rows.push(Row {
                    a: a as u32,
                    b: b as u32,
                    lin_a,
                    ang_a,
                    lin_b,
                    ang_b,
                    dx_a: scale(lin_a, pa.inv_mass * ka),
                    dw_a: scale(pa.world_inv_inertia.apply(ang_a), ka),
                    dx_b: scale(lin_b, pb.inv_mass * kb),
                    dw_b: scale(pb.world_inv_inertia.apply(ang_b), kb),
                    unilateral,
                });
                total.push(c);
                moving.push(m);
                free.push(c - m);
                contact.push(which);
                rank.push(r);
            };
            let zero = (0.0, 0.0, 0.0);
            for (j, joint) in joints.iter().enumerate() {
                let (a, b) = joint.bodies();
                if !awake.get(a) && !awake.get(b) {
                    continue;
                }
                let (pa, pb) = (pose(a), pose(b));
                let (anchor_a, anchor_b) = match *joint {
                    Joint::Ball { anchor_a, anchor_b, .. } | Joint::Hinge { anchor_a, anchor_b, .. } => (anchor_a, anchor_b),
                };
                // Natural order: by rig, leaves (deepest) first, then joint index.
                let d = depth[a].max(depth[b]).min(1 << 20) as u64;
                let r = ((rig[a] as u64) << 40) | (((1u64 << 20) - d) << 20) | j as u64;
                let ra = rotate(pa.orientation, anchor_a);
                let rb = rotate(pb.orientation, anchor_b);
                let error = sub(add(pb.position, rb), add(pa.position, ra));
                for u in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)] {
                    let back = scale(u, -1.0);
                    let c = dot(error, u);
                    push(a, b, u, cross(ra, u), back, cross(rb, back), false, c, c, u32::MAX, r);
                    n_joint += 1;
                }
                if let Joint::Hinge { axis_a, axis_b, .. } = *joint {
                    let wa = rotate(pa.orientation, axis_a);
                    let wb = rotate(pb.orientation, axis_b);
                    // Always two rows, so the pattern is fixed for the step; a hinge folded
                    // past a right angle gets two empty rows, cut as dependent.
                    let other = if wa.0.abs() < 0.9 { (1.0, 0.0, 0.0) } else { (0.0, 1.0, 0.0) };
                    let t1 = normalized(cross(wa, other)).unwrap_or((0.0, 0.0, 1.0));
                    let t2 = cross(wa, t1);
                    let ok = dot(wa, wb) > 0.0;
                    let misaligned = cross(wa, wb);
                    for t in [t1, t2] {
                        let (t, c) = if ok { (t, dot(misaligned, t)) } else { (zero, 0.0) };
                        push(a, b, zero, t, zero, scale(t, -1.0), false, c, c, u32::MAX, r);
                        n_hinge += 1;
                    }
                }
            }
            for (kc, c) in contacts.iter().enumerate() {
                let (a, b, normal) = (c.a, c.b, c.normal);
                if !awake.get(a) && !awake.get(b) {
                    continue;
                }
                // SAFETY: as above.
                let (ga, gb) = unsafe { (bodies.gather(a, inv_mass, inv_inertia, radius), bodies.gather(b, inv_mass, inv_inertia, radius)) };
                let ra = rotate(ga.now.orientation, c.local_a);
                let rb = rotate(gb.now.orientation, c.local_b);
                let depth_now = dot(sub(add(ga.now.position, ra), add(gb.now.position, rb)), normal);
                let was_a = add(ga.prev_position, rotate(ga.prev_orientation, c.local_a));
                let was_b = add(gb.prev_position, rotate(gb.prev_orientation, c.local_b));
                let slid = sub(sub(add(ga.now.position, ra), was_a), sub(add(gb.now.position, rb), was_b));
                let driven = if depth_now <= 0.0 || (c.revived && contact_impulse[kc].normal > 0.0) {
                    0.0
                } else {
                    dot(slid, normal).clamp(0.0, depth_now)
                };
                let away = scale(normal, -1.0);
                push(a, b, away, cross(ra, away), normal, cross(rb, normal), true, depth_now, driven, kc as u32, (1u64 << 62) | kc as u64);
                if rig_size[rig[a] as usize] == 1 || rig_size[rig[b] as usize] == 1 {
                    n_free += 1;
                } else if rig[a] == rig[b] {
                    n_self += 1;
                } else {
                    n_rigrig += 1;
                }
            }
        }
        let t_rows = t0.elapsed().as_secs_f64();
        if pass == 0 {
            let t = Instant::now();
            let rank_ref = &*rank;
            let sym = heap.analyse(rows, n_bodies, moves, k.ordering, k.both, |r| rank_ref[r]);
            stats.t_analyse += t.elapsed().as_secs_f64();
            stats.rows = rows.len();
            stats.rows_joint = n_joint;
            stats.rows_hinge = n_hinge;
            stats.rows_self = n_self;
            stats.rows_rigrig = n_rigrig;
            stats.rows_free = n_free;
            stats.groups = sym.groups;
            stats.nnz_a = sym.chosen.nnz_a;
            stats.nnz_l = sym.chosen.nnz_l;
            stats.flops = sym.chosen.flops;
            let o = sym.other.unwrap_or(Symbolic::default());
            stats.other_nnz_a = o.nnz_a;
            stats.other_nnz_l = o.nnz_l;
            stats.other_flops = o.flops;
        }
        let s = heap.solve(rows, total, moving, free, lm, lf, true);
        stats.t_assemble += t_rows + s.assemble_s;
        stats.t_factor += s.factor_s;
        stats.t_solve += s.solve_s;
        stats.factorisations += s.rounds as usize;
        if s.rounds > 1 {
            stats.multi_round_solves += 1;
        }
        stats.max_rounds = stats.max_rounds.max(s.rounds as usize);

        let t = Instant::now();
        if delta.len() != n_bodies {
            delta.clear();
            delta.resize(n_bodies, BodyDeltaP::default());
        }
        for (i, row) in rows.iter().enumerate() {
            let (m, f) = (lm[i], lf[i]);
            if m == 0.0 && f == 0.0 {
                continue;
            }
            for (body, dx, dw) in [(row.a as usize, row.dx_a, row.dw_a), (row.b as usize, row.dx_b, row.dw_b)] {
                if !moves[body] {
                    continue;
                }
                let d = &mut delta[body];
                if !d.touched {
                    d.touched = true;
                    touched.push(body as u32);
                }
                d.moving_x = add(d.moving_x, scale(dx, m));
                d.moving_w = add(d.moving_w, scale(dw, m));
                d.free_x = add(d.free_x, scale(dx, f));
                d.free_w = add(d.free_w, scale(dw, f));
            }
            let kc = contact[i];
            if kc != u32::MAX && m + f > 0.0 {
                let spent = &mut contact_impulse[kc as usize];
                spent.normal += m + f;
                spent.driven += m.max(0.0);
            }
        }
        for &body in touched.iter() {
            let d = std::mem::take(&mut delta[body as usize]);
            let turn = |w: (f64, f64, f64)| super::renormalized(Quaternion { w: 1.0, x: 0.5 * w.0, y: 0.5 * w.1, z: 0.5 * w.2 });
            let correction = Correction {
                body: body as usize,
                translation: d.moving_x,
                rotation: turn(d.moving_w),
                free_translation: d.free_x,
                free_rotation: turn(d.free_w),
            };
            // SAFETY: one thread.
            unsafe { bodies.apply([correction, Correction::none()]) };
        }
        touched.clear();
        stats.t_apply += t.elapsed().as_secs_f64();

        // The dense control: the same rows, the same final active set, through block.rs.
        if pass == 0 && k.dense_every > 0 && *step % k.dense_every == 0 && !rows.is_empty() {
            let n = rows.len();
            let mut mask = Vec::new();
            heap.final_mask(&mut mask);
            // The active set before pivot cuts: a contact row the active set kept.
            let active: Vec<bool> = heap.sparse.active.clone();
            let mut sparse_total = Vec::new();
            heap.answer_total(total, &mut sparse_total);
            let mut matrix = vec![0.0; n * n];
            let mut largest: f64 = 0.0;
            for i in 0..n {
                for j in 0..=i {
                    let v = block::entry(&rows[i], &rows[j]);
                    matrix[i * n + j] = v;
                    matrix[j * n + i] = v;
                }
                if active[i] {
                    largest = largest.max(matrix[i * n + i]);
                }
            }
            let tiny = largest * f64::EPSILON * n as f64;
            let (mut factor, mut kept) = (Vec::new(), Vec::new());
            let t = Instant::now();
            block::factorise(&matrix, n, &active, tiny, &mut factor, &mut kept);
            let mut rhs: Vec<f64> = kept.iter().map(|&i| total[i]).collect();
            block::substitute(&factor, kept.len(), &mut rhs);
            stats.dense_s = t.elapsed().as_secs_f64();
            stats.dense_n = n;
            let mut dense = vec![0.0; n];
            for (slot, &i) in kept.iter().enumerate() {
                dense[i] = rhs[slot];
            }
            let mut dense_kept = vec![false; n];
            for &i in kept.iter() {
                dense_kept[i] = true;
            }
            stats.dense_cut_diff = (0..n).filter(|&i| dense_kept[i] != mask[i]).count();
            let scale_l = dense.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
            stats.dense_rel = (0..n).map(|i| (dense[i] - sparse_total[i]).abs()).fold(0.0, f64::max) / scale_l;
            // Residuals on the kept rows, in units of the largest error.
            let scale_c = (0..n).filter(|&i| mask[i]).map(|i| total[i].abs()).fold(0.0f64, f64::max).max(1e-300);
            let res = |l: &[f64], keep: &[bool]| {
                (0..n)
                    .filter(|&i| keep[i])
                    .map(|i| (total[i] - (0..n).map(|j| matrix[i * n + j] * l[j]).sum::<f64>()).abs())
                    .fold(0.0, f64::max)
                    / scale_c
            };
            stats.dense_residual = res(&dense, &dense_kept);
            stats.sparse_residual = res(&sparse_total, &mask);
        }
    }

    /// Body B's joint gaps and contact depths now, for the trace window.
    pub(super) fn heap_probe_trace(&self, pass: usize, stage: &str) {
        let k = knobs();
        let step = self.heap_probe.step;
        if k.trace_body == usize::MAX || step < k.trace_from || step > k.trace_to {
            return;
        }
        let b = k.trace_body;
        let mut line = format!("HTR step {step} pass {pass} {stage:<5} body {b} joints_mm [");
        for (j, joint) in self.joints.iter().enumerate() {
            let (x, y) = joint.bodies();
            if x != b && y != b {
                continue;
            }
            line += &format!(" j{j}({x}-{y}):{:.4}", 1e3 * self.joint_gap(j));
        }
        line += " ] contacts_mm [";
        for c in self.contacts.iter() {
            if c.a != b && c.b != b {
                continue;
            }
            let o = if c.a == b { c.b } else { c.a };
            line += &format!(" {o}{}:{:.4}", if c.revived { "r" } else { "" }, 1e3 * self.contact_depth(c));
        }
        line += " ]";
        println!("{line}");
    }

    fn joint_gap(&self, j: usize) -> f64 {
        let joint = self.joints[j];
        let (a, b) = joint.bodies();
        let (anchor_a, anchor_b) = match joint {
            Joint::Ball { anchor_a, anchor_b, .. } | Joint::Hinge { anchor_a, anchor_b, .. } => (anchor_a, anchor_b),
        };
        let pa = add(self.position[a], rotate(self.orientation[a], anchor_a));
        let pb = add(self.position[b], rotate(self.orientation[b], anchor_b));
        super::length(sub(pb, pa))
    }

    fn contact_depth(&self, c: &super::Contact) -> f64 {
        let pa = add(self.position[c.a], rotate(self.orientation[c.a], c.local_a));
        let pb = add(self.position[c.b], rotate(self.orientation[c.b], c.local_b));
        dot(sub(pa, pb), c.normal)
    }

    /// PROBE: (still_steps, disturbing, ready, moved/limit, window). From RAGDOLL-3E scratch.
    #[doc(hidden)]
    pub fn zz_sleep_state(&self, i: usize, dt: f64, gravity: f64) -> (u32, bool, bool, f64, u32) {
        let reach = (self.radius[i] + self.half_length[i]).max(1e-3);
        let limit = super::STILL_FRACTION * reach;
        let gap = sub(self.position[i], self.still_from[i]);
        let moved = super::length(gap)
            + super::swept(super::turned_since(self.orientation[i], self.still_turn[i]), self.orientation[i], self.radius[i], self.half_length[i]);
        (
            self.still_steps.get(i).copied().unwrap_or(0),
            self.disturbing.get(i),
            self.ready.get(i),
            moved / limit,
            super::settling_steps(reach, gravity, dt),
        )
    }

    /// PROBE: ready bodies held awake by an awake neighbour at the last settle.
    #[doc(hidden)]
    pub fn zz_held(&self) -> Vec<u32> {
        self.held.clone()
    }

    /// PROBE: (a, b, normal impulse) of every pair contact this step.
    #[doc(hidden)]
    pub fn zz_contacts(&self) -> Vec<(usize, usize, f64)> {
        self.contacts.iter().enumerate().map(|(k, c)| (c.a, c.b, self.contact_impulse[k].normal)).collect()
    }

    /// PROBE: every joint's anchor gap now (m).
    #[doc(hidden)]
    pub fn zz_joint_gaps(&self) -> Vec<f64> {
        (0..self.joints.len()).map(|j| self.joint_gap(j)).collect()
    }

    /// PROBE: (a, b, depth now, m; positive is overlap) of every pair contact this step.
    #[doc(hidden)]
    pub fn zz_contact_depths(&self) -> Vec<(usize, usize, f64)> {
        self.contacts.iter().map(|c| (c.a, c.b, self.contact_depth(c))).collect()
    }

    /// PROBE: the last step's heap-solve statistics.
    #[doc(hidden)]
    pub fn zz_heap_stats(&self) -> ZzHeapStats {
        self.heap_probe.stats
    }
}
