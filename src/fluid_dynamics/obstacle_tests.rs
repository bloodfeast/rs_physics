//! Obstacle masks and the allocation-free f32 field export of `FluidGrid`.

use crate::fluid_dynamics::FluidGrid;
use crate::utils::PhysicsError;

const W: usize = 40;
const H: usize = 20;

fn block_mask(x0: usize, x1: usize, y0: usize, y1: usize) -> Vec<bool> {
    let mut m = vec![false; W * H];
    for y in y0..y1 {
        for x in x0..x1 {
            m[y * W + x] = true;
        }
    }
    m
}

/// A steady jet from the left, along the middle rows, towards a block in the middle.
fn drive(g: &mut FluidGrid, steps: usize) {
    for _ in 0..steps {
        for y in 8..12 {
            g.add_velocity(4, y, 2.0, 0.0).unwrap();
        }
        g.step();
    }
}

#[test]
fn solid_cells_hold_zero_velocity_after_every_step() {
    let mut g = FluidGrid::new(W, H, 0.0, 0.0001, 0.016).unwrap();
    g.set_obstacles(&block_mask(18, 22, 7, 13)).unwrap();
    drive(&mut g, 30);
    for y in 7..13 {
        for x in 18..22 {
            assert!(g.is_obstacle(x, y));
            assert_eq!(g.get_velocity(x, y).unwrap(), (0.0, 0.0), "({x}, {y})");
        }
    }
}

#[test]
fn flow_goes_around_an_obstacle() {
    let mut free = FluidGrid::new(W, H, 0.0, 0.0001, 0.016).unwrap();
    let mut walled = FluidGrid::new(W, H, 0.0, 0.0001, 0.016).unwrap();
    walled.set_obstacles(&block_mask(18, 22, 7, 13)).unwrap();
    drive(&mut free, 30);
    drive(&mut walled, 30);
    // Just upstream of the block the flow slows; beside it (rows above and below)
    // it turns: |vy| grows at the block's leading corners.
    let (u_free, _) = free.get_velocity(17, 10).unwrap();
    let (u_wall, _) = walled.get_velocity(17, 10).unwrap();
    assert!(u_wall.abs() < 0.5 * u_free.abs(), "upstream slows: {u_wall} vs {u_free}");
    let (_, v_free) = free.get_velocity(17, 6).unwrap();
    let (_, v_wall) = walled.get_velocity(17, 6).unwrap();
    assert!(v_wall.abs() > v_free.abs() + 1e-4, "flow turns at the corner: {v_wall} vs {v_free}");
}

#[test]
fn no_mask_and_an_empty_mask_are_bit_identical() {
    let mut a = FluidGrid::new(W, H, 0.0001, 0.0001, 0.016).unwrap();
    let mut b = FluidGrid::new(W, H, 0.0001, 0.0001, 0.016).unwrap();
    b.set_obstacles(&vec![false; W * H]).unwrap();
    a.set_obstacles(&block_mask(1, 3, 1, 3)).unwrap();
    a.clear_obstacles();
    for g in [&mut a, &mut b] {
        g.add_density(10, 10, 1.0).unwrap();
        drive(g, 10);
    }
    let mut va = vec![0.0f32; 2 * W * H];
    let mut vb = vec![0.0f32; 2 * W * H];
    a.write_velocity_f32(&mut va).unwrap();
    b.write_velocity_f32(&mut vb).unwrap();
    assert_eq!(va, vb);
}

#[test]
fn mask_length_is_checked() {
    let mut g = FluidGrid::new(W, H, 0.0, 0.0, 0.016).unwrap();
    assert!(matches!(g.set_obstacles(&[true; 7]), Err(PhysicsError::InvalidDimension)));
    assert!(!g.is_obstacle(W + 5, 0));
}

#[test]
fn reset_keeps_the_mask() {
    let mut g = FluidGrid::new(W, H, 0.0, 0.0, 0.016).unwrap();
    g.set_obstacles(&block_mask(5, 6, 5, 6)).unwrap();
    g.reset();
    assert!(g.is_obstacle(5, 5));
}

#[test]
fn f32_export_matches_the_getters() {
    let mut g = FluidGrid::new(W, H, 0.0001, 0.0001, 0.016).unwrap();
    g.add_density(12, 7, 2.0).unwrap();
    drive(&mut g, 5);
    let mut v = vec![0.0f32; 2 * W * H];
    let mut d = vec![0.0f32; W * H];
    g.write_velocity_f32(&mut v).unwrap();
    g.write_density_f32(&mut d).unwrap();
    for y in 0..H {
        for x in 0..W {
            let i = y * W + x;
            let (vx, vy) = g.get_velocity(x, y).unwrap();
            assert_eq!((v[2 * i], v[2 * i + 1]), (vx as f32, vy as f32));
            assert_eq!(d[i], g.get_density(x, y).unwrap() as f32);
        }
    }
    assert!(g.write_velocity_f32(&mut d).is_err());
    assert!(g.write_density_f32(&mut v).is_err());
}
