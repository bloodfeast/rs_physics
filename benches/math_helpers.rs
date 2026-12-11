use criterion::{criterion_group, criterion_main, Criterion};
use rs_physics::utils::{fast_atan, fast_atan2, fastest_atan, minimax_atan, AtanLookupTable};

pub fn bench_atan(c: &mut Criterion) {
    let mut group = c.benchmark_group("atan_methods");
    group.measurement_time(std::time::Duration::from_secs(10));
    const ITERATIONS: usize = 1_000;
    let lookup_table = AtanLookupTable::new();

    // Test values
    let test_values: Vec<f32> = (-100..=100).map(|i| i as f32 / 10.0).collect();

    group.bench_function("truth", |b| {
        b.iter(|| {
            let mut _sum = 0.0_f32;
            for _ in 0..ITERATIONS {
                for &x in &test_values {
                    _sum += x.atan();
                }
            }
        })
    });

    group.bench_function("fast_atan", |b| {
        b.iter(|| {
            let mut _sum = 0.0_f32;
            for _ in 0..ITERATIONS {
                for &x in &test_values {
                    _sum += fast_atan(x);
                }
            }
        })
    });

    group.bench_function("fastest_atan", |b| {
        b.iter(|| {
            let mut _sum = 0.0_f32;
            for _ in 0..ITERATIONS {
                for &x in &test_values {
                    _sum += fastest_atan(x);
                }
            }
        })
    });

    group.bench_function("minimax_atan", |b| {
        b.iter(|| {
            let mut _sum = 0.0_f32;
            for _ in 0..ITERATIONS {
                for &x in &test_values {
                    _sum += minimax_atan(x);
                }
            }
        })
    });

    group.bench_function("lookup_atan", |b| {
        b.iter(|| {
            let mut _sum = 0.0_f32;
            for _ in 0..ITERATIONS {
                for &x in &test_values {
                    _sum += lookup_table.atan(x);
                }
            }
        })
    });
}

pub fn bench_atan2(c: &mut Criterion) {
    let mut group = c.benchmark_group("atan_methods");
    group.measurement_time(std::time::Duration::from_secs(10));
    const ITERATIONS: usize = 1_000;

    // Test values
    let test_values: Vec<f32> = (-1000..=1000).map(|i| i as f32 / 10.0).collect();
    let test_values_x: Vec<f32> = (-1000..=1000).map(|i| i as f32 / 10.0).rev().collect();

    group.bench_function("truth", |b| {
        b.iter(|| {
            let mut _sum = 0.0_f32;
            for &xv in &test_values_x[..ITERATIONS] {
                for &y in &test_values {
                    _sum += y.atan2(xv);
                }
            }
        })
    });

    group.bench_function("fast_atan2", |b| {
        b.iter(|| {
            let mut _sum = 0.0_f32;
            for &xv in &test_values_x[..ITERATIONS] {
                for &y in &test_values {
                    _sum += fast_atan2(y, xv);
                }
            }
        })
    });
}
criterion_group!(benches, bench_atan, bench_atan2);
criterion_main!(benches);
