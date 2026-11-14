//! PROBE (ragdoll-heap-probe): the heap law's heap of 16, traced per body, from RAGDOLL-3E
//! scratch, plus per-step timing of `s.step` alone, a counting allocator, joint gaps,
//! rig-rig depths and the coupled heap solve's statistics (`SCRATCH_HEAP`).
//! Env: H16_DRAWS (comma list, default 0), H16_STICK (default 1), H16_STEPS (3600),
//! H16_EVERY (report period, 300), H16_LANES (0 = default), H16_TAIL (window for reset counts, 600).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering as AtOrd};
use std::time::Instant;

use rs_physics::articulated::{Body, Joint, Skeleton, ZzHeapStats};
use rs_physics::models::Quaternion;

struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, AtOrd::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, AtOrd::Relaxed);
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, AtOrd::Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}
#[global_allocator]
static GLOBAL: Counting = Counting;

/// (median, p90, max) of a list.
fn stat(v: &[f64]) -> (f64, f64, f64) {
    if v.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let at = |q: f64| s[((s.len() as f64 - 1.0) * q).round() as usize];
    (at(0.5), at(0.9), s[s.len() - 1])
}
const DT: f64 = 1.0 / 60.0;
const G: (f64, f64, f64) = (0.0, -9.80665, 0.0);
const BONES: [&str; 17] = [
    "pelvis", "spine1", "spine2", "spine3", "head", "armL1", "armL2", "armL3", "armR1", "armR2", "armR3", "legL1",
    "legL2", "legL3", "legR1", "legR2", "legR3",
];

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn landing_turn(k: usize) -> Quaternion {
    let n = k as f64;
    let height = 2.0 * (n * 0.618_033_988_75 + 0.1).fract() - 1.0;
    let around = std::f64::consts::TAU * (n * 0.754_877_666_25 + 0.3).fract();
    let angle = std::f64::consts::TAU * (n * 0.569_840_290_99 + 0.7).fract();
    let flat = (1.0 - height * height).max(0.0).sqrt();
    Quaternion::from_axis_angle((flat * around.cos(), height, flat * around.sin()), angle)
}

fn dropped_rig(into: &mut Skeleton, at: (f64, f64), turn: Quaternion, clearance: f64) {
    let start = into.len();
    untangled_rig(into);
    let bodies = start..into.len();
    let mut lowest = f64::INFINITY;
    for i in bodies.clone() {
        let mut body = into.body(i);
        let p = turn.rotate_point(body.position);
        body.position = (p.0 + at.0, p.1, p.2 + at.1);
        body.orientation = turn.multiply(&body.orientation);
        let half = body.orientation.rotate_point((0.0, body.half_length, 0.0));
        for end in [1.0, -1.0] {
            lowest = lowest.min(body.position.1 + end * half.1 - body.radius);
        }
        into.set_body(i, body);
    }
    for i in bodies {
        let mut body = into.body(i);
        body.position.1 += clearance - lowest;
        into.set_body(i, body);
    }
}

fn untangled_rig(into: &mut Skeleton) -> usize {
    let base = into.len();
    let limb = |y: f64, z: f64, raised: bool| {
        let mut body = Body::capsule(4.0, 0.06, 0.25, (0.0, y, z));
        if raised {
            body.orientation = Quaternion::from_axis_angle((1.0, 0.0, 0.0), std::f64::consts::PI);
        }
        body
    };
    let pelvis = into.add_body(Body::capsule(8.0, 0.1, 0.16, (0.0, 0.0, 0.0)));
    let mut up = pelvis;
    for i in 0..4 {
        let link = into.add_body(Body::capsule(6.0, 0.08, 0.2, (0.0, 0.2 + 0.2 * i as f64, 0.0)));
        assert!(into.add_joint(Joint::free_ball(up, link, (0.0, 0.1, 0.0), (0.0, -0.1, 0.0))));
        up = link;
    }
    for which in 0..4 {
        let (root, arm) = if which < 2 { (base + 3, true) } else { (pelvis, false) };
        let side_z = if which % 2 == 0 { 0.15 } else { -0.15 };
        let mut previous = root;
        for segment in 0..3 {
            let along = 0.25 * segment as f64;
            let body = into.add_body(if arm { limb(0.725 + along, side_z, true) } else { limb(-0.125 - along, side_z, false) });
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
    into.len() - base
}

fn ke(s: &Skeleton, i: usize) -> f64 {
    let body = s.body(i);
    if body.inv_mass <= 0.0 {
        return 0.0;
    }
    let v = body.velocity;
    let mut total = 0.5 * (v.0 * v.0 + v.1 * v.1 + v.2 * v.2) / body.inv_mass;
    let w = body.angular_velocity;
    for (c, inv) in [(w.0, body.inv_inertia.0), (w.1, body.inv_inertia.1), (w.2, body.inv_inertia.2)] {
        if inv > 0.0 {
            total += 0.5 * c * c / inv;
        }
    }
    total
}

fn name(i: usize) -> String {
    format!("{}:{}({})", i / 17, BONES[i % 17], i)
}

fn len(v: (f64, f64, f64)) -> f64 {
    (v.0 * v.0 + v.1 * v.1 + v.2 * v.2).sqrt()
}

#[test]
fn h16_trace() {
    let draws: Vec<usize> = std::env::var("H16_DRAWS")
        .unwrap_or_else(|_| "0".into())
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    let stick = env("H16_STICK", 1) == 1;
    let steps = env("H16_STEPS", 3600);
    let every = env("H16_EVERY", 300);
    let lanes = env("H16_LANES", 0);
    let tail = env("H16_TAIL", 600);
    const RIGS: usize = 16;
    for draw in draws {
        let mut s = Skeleton::new();
        s.set_ground((0.0, 1.0, 0.0), 0.0);
        s.set_stick_memory(stick);
        if lanes > 0 {
            s.set_lanes(lanes);
        }
        if let Some(r) = std::env::var("H16_JDAMP").ok().and_then(|v| v.parse::<f64>().ok()) {
            s.set_joint_damping(r);
        }
        let side = (RIGS as f64).sqrt().ceil() as usize;
        for k in 0..RIGS {
            let at = ((k % side) as f64 * 0.7, (k / side) as f64 * 0.7);
            dropped_rig(&mut s, at, landing_turn(k), 0.55 * (1.0 + draw as f64 * 1e-12));
        }
        let n = s.len();
        // per body: steps it was "disturbing" (moved past its limit: window reset) in the tail,
        // steps awake in the tail, and max KE in the tail.
        let mut resets = vec![0usize; n];
        let mut awake_steps = vec![0usize; n];
        let mut max_ke = vec![0.0f64; n];
        let mut prev_still = vec![0u32; n];
        let mut rested = None;
        let mut path = vec![0.0f64; n];
        let mut last: Vec<(f64, f64, f64)> = (0..n).map(|i| s.position(i)).collect();
        let mut first = last.clone();
        let mut tail_ke: Vec<f64> = Vec::new();
        // Per step from step 61: (step, ms of s.step alone, allocations in it, heap stats,
        // max joint gap, median joint gap, max rig-rig depth).
        let mut rec: Vec<(usize, f64, usize, ZzHeapStats, f64, f64, f64)> = Vec::new();
        for step in 1..=steps {
            let a0 = ALLOCS.load(AtOrd::Relaxed);
            let t0 = Instant::now();
            s.step(DT, G, 8);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let allocs = ALLOCS.load(AtOrd::Relaxed) - a0;
            if step > 60 {
                let mut gaps = s.zz_joint_gaps();
                gaps.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let gmax = gaps.last().copied().unwrap_or(0.0);
                let gmed = gaps.get(gaps.len() / 2).copied().unwrap_or(0.0);
                let dmax = s.zz_contact_depths().iter().filter(|c| c.0 / 17 != c.1 / 17).map(|c| c.2).fold(0.0f64, f64::max);
                let h = s.zz_heap_stats();
                if h.dense_n > 0 && h.step == step {
                    println!(
                        "DENSE draw {draw} step {step} n {} dense factor+solve {:.3} s rel lambda diff {:.3e} residual dense {:.3e} sparse {:.3e} cut mismatches {}",
                        h.dense_n, h.dense_s, h.dense_rel, h.dense_residual, h.sparse_residual, h.dense_cut_diff
                    );
                }
                rec.push((step, ms, allocs, h, gmax, gmed, dmax));
            }
            let in_tail = step + tail > steps;
            if step + tail == steps + 1 {
                first = (0..n).map(|i| s.position(i)).collect();
                last = first.clone();
            }
            if in_tail {
                tail_ke.push((0..n).map(|i| ke(&s, i)).sum());
                for i in 0..n {
                    let p = s.position(i);
                    path[i] += len((p.0 - last[i].0, p.1 - last[i].1, p.2 - last[i].2));
                    last[i] = p;
                    if s.is_awake(i) {
                        awake_steps[i] += 1;
                        let (still, _, _, _, _) = s.zz_sleep_state(i, DT, 9.80665);
                        if still == 0 && prev_still[i] != 0 || still == 0 {
                            resets[i] += 1;
                        }
                        prev_still[i] = still;
                        max_ke[i] = max_ke[i].max(ke(&s, i));
                    }
                }
            }
            if step % every == 0 || s.awake_count() == 0 {
                let awake: Vec<usize> = (0..n).filter(|&i| s.is_awake(i)).collect();
                let mut moving = 0;
                let mut ready = 0;
                let mut rigs_awake = [0usize; RIGS];
                for &i in &awake {
                    let (_, dist, rdy, _, _) = s.zz_sleep_state(i, DT, 9.80665);
                    moving += dist as usize;
                    ready += rdy as usize;
                    rigs_awake[i / 17] += 1;
                }
                let total_ke: f64 = (0..n).map(|i| ke(&s, i)).sum();
                println!(
                    "H16 draw {draw} stick={stick} step {step} awake {} moving {moving} ready {ready} held {} KE {total_ke:.3e} per-rig awake {:?}",
                    awake.len(),
                    s.zz_held().len(),
                    rigs_awake
                );
            }
            if s.awake_count() == 0 {
                rested = Some(step);
                break;
            }
        }
        tail_ke.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = tail_ke.get(tail_ke.len() / 2).copied().unwrap_or(0.0);
        let tot_path: f64 = path.iter().sum();
        let tot_net: f64 = (0..n).map(|i| { let p = s.position(i); len((p.0 - first[i].0, p.1 - first[i].1, p.2 - first[i].2)) }).sum();
        println!("H16 draw {draw} stick={stick} RESULT rested {rested:?} tail median KE {med:.3e} J, path {tot_path:.3e} m vs net {tot_net:.3e} m over the tail");
        let last_step = rec.last().map(|r| r.0).unwrap_or(0);
        for (label, lo, hi) in [("61-600", 61, 600), ("61-end", 61, usize::MAX)] {
            let w: Vec<_> = rec.iter().filter(|r| r.0 >= lo && r.0 <= hi).collect();
            let col = |f: &dyn Fn(&(usize, f64, usize, ZzHeapStats, f64, f64, f64)) -> f64| stat(&w.iter().map(|r| f(r)).collect::<Vec<_>>());
            let (m, p90, mx) = col(&|r| r.1);
            println!("TIME draw {draw} steps {label} (to {last_step}) step ms median {m:.3} p90 {p90:.3} max {mx:.3}");
            let ms = |x: f64| x * 1e3;
            let split = [
                ("analyse", col(&|r| ms(r.3.t_analyse))),
                ("assemble", col(&|r| ms(r.3.t_assemble))),
                ("factor", col(&|r| ms(r.3.t_factor))),
                ("solves", col(&|r| ms(r.3.t_solve))),
                ("apply", col(&|r| ms(r.3.t_apply))),
                ("heap_total", col(&|r| ms(r.3.t_analyse + r.3.t_assemble + r.3.t_factor + r.3.t_solve + r.3.t_apply))),
                ("rest", col(&|r| r.1 - ms(r.3.t_analyse + r.3.t_assemble + r.3.t_factor + r.3.t_solve + r.3.t_apply))),
            ];
            let mut line = format!("SPLIT draw {draw} steps {label} ms median/p90/max:");
            for (name, (a, b, c)) in split {
                line += &format!(" {name} {a:.3}/{b:.3}/{c:.3}");
            }
            println!("{line}");
            let (am, ap, ax) = col(&|r| r.2 as f64);
            let atot: usize = w.iter().map(|r| r.2).sum();
            println!("ALLOC draw {draw} steps {label} allocations per step median {am} p90 {ap} max {ax} total {atot}");
        }
        let w: Vec<_> = rec.iter().collect();
        let col = |f: &dyn Fn(&(usize, f64, usize, ZzHeapStats, f64, f64, f64)) -> f64| stat(&w.iter().map(|r| f(r)).collect::<Vec<_>>());
        let fields: [(&str, &dyn Fn(&(usize, f64, usize, ZzHeapStats, f64, f64, f64)) -> f64); 17] = [
            ("rows", &|r| r.3.rows as f64),
            ("joint_pos", &|r| r.3.rows_joint as f64),
            ("hinge_align", &|r| r.3.rows_hinge as f64),
            ("contact_self", &|r| r.3.rows_self as f64),
            ("contact_rigrig", &|r| r.3.rows_rigrig as f64),
            ("contact_free", &|r| r.3.rows_free as f64),
            ("groups", &|r| r.3.groups as f64),
            ("nnzA", &|r| r.3.nnz_a as f64),
            ("nnzL", &|r| r.3.nnz_l as f64),
            ("fill", &|r| r.3.nnz_l as f64 / (r.3.nnz_a as f64).max(1.0)),
            ("flops", &|r| r.3.flops),
            ("other_nnzL", &|r| r.3.other_nnz_l as f64),
            ("other_fill", &|r| r.3.other_nnz_l as f64 / (r.3.other_nnz_a as f64).max(1.0)),
            ("other_flops", &|r| r.3.other_flops),
            ("factorisations", &|r| r.3.factorisations as f64),
            ("multi_round_solves", &|r| r.3.multi_round_solves as f64),
            ("max_rounds", &|r| r.3.max_rounds as f64),
        ];
        let mut line = format!("HEAP draw {draw} steps 61-end median/max:");
        for (name, f) in fields {
            let (a, _, c) = col(f);
            line += &format!(" {name} {a:.4e}/{c:.4e}");
        }
        println!("{line}");
        let multi: usize = w.iter().map(|r| r.3.multi_round_solves).sum();
        let solves = w.iter().filter(|r| r.3.rows > 0).count() * 8;
        let maxr = w.iter().map(|r| r.3.max_rounds).max().unwrap_or(0);
        println!("ACTIVESET draw {draw} solves needing more than one round {multi} of {solves}, max rounds {maxr}");
        let t: Vec<_> = rec.iter().filter(|r| r.0 + tail > last_step).collect();
        let tcol = |f: &dyn Fn(&(usize, f64, usize, ZzHeapStats, f64, f64, f64)) -> f64| stat(&t.iter().map(|r| f(r)).collect::<Vec<_>>());
        let (gm, _, gx) = tcol(&|r| r.4 * 1e3);
        let (gmm, _, _) = tcol(&|r| r.5 * 1e3);
        let (dm, _, dx) = tcol(&|r| r.6 * 1e3);
        println!("GAP draw {draw} tail end-of-step joint gap mm: per-step max median {gm:.4} max {gx:.4}; per-step median median {gmm:.5}; rig-rig depth mm per-step max median {dm:.4} max {dx:.4}");
        if rested.is_some() {
            continue;
        }
        // The awake bodies at the end: who moves (resets) and who is held.
        let contacts = s.zz_contacts();
        let (mut lone_nr, mut touch_nr) = (0, 0);
        for i in 0..n {
            let (still, _, _, _, window) = s.zz_sleep_state(i, DT, 9.80665);
            if s.is_awake(i) && still < window {
                if contacts.iter().any(|c| c.0 == i || c.1 == i) { touch_nr += 1 } else { lone_nr += 1 }
            }
        }
        let lone_spin: Vec<String> = (0..n).filter(|&i| s.is_awake(i) && resets[i] > 20 && !contacts.iter().any(|c| c.0 == i || c.1 == i)).map(name).collect();
        println!("H16 draw {draw} CLASS not-ready at end: {touch_nr} touching, {lone_nr} touching nothing; touching nothing with > 20 resets: {lone_spin:?}");
        let mut rows: Vec<usize> = (0..n).filter(|&i| s.is_awake(i)).collect();
        rows.sort_by(|&a, &b| resets[b].cmp(&resets[a]).then(max_ke[b].partial_cmp(&max_ke[a]).unwrap()));
        for i in rows {
            let (still, dist, rdy, moved, window) = s.zz_sleep_state(i, DT, 9.80665);
            let touch: Vec<String> = contacts
                .iter()
                .filter(|c| c.0 == i || c.1 == i)
                .map(|c| {
                    let o = if c.0 == i { c.1 } else { c.0 };
                    format!("{}{}:{:.2e}", if o / 17 == i / 17 { "self " } else { "" }, name(o), c.2)
                })
                .collect();
            let p = s.position(i);
            let net = len((p.0 - first[i].0, p.1 - first[i].1, p.2 - first[i].2));
            let ax = s.orientation(i).rotate_point((0.0, 1.0, 0.0));
            let w = s.angular_velocity(i);
            let axial = (w.0 * ax.0 + w.1 * ax.1 + w.2 * ax.2).abs() / len(w).max(1e-300);
            println!(
                "H16 awake {:<16} axial {axial:.2} path {:.2e} net {net:.2e} resets {:>4}/{tail} awake {:>4} still {still}/{window} dist {dist} ready {rdy} moved/limit {moved:.3} maxKE {:.2e} |v| {:.2e} |w| {:.2e} y {:.3} touches [{}]",
                name(i),
                path[i],
                resets[i],
                awake_steps[i],
                max_ke[i],
                len(s.velocity(i)),
                len(s.angular_velocity(i)),
                p.1,
                touch.join(", ")
            );
        }
    }
}
