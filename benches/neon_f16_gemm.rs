#![feature(f16)]
#![feature(stdarch_neon_f16)]

use criterion::{criterion_group, criterion_main, Criterion};
use rand::Rng;

use bombsquig::tensor::kernels::{cpu::neon_f16::NeonF16, Kernel};

pub fn neon_f16_gemm_benchmark(c: &mut Criterion) {
    let mut group = c.benchmark_group("Neon F16");
    group.sample_size(10);
    group.bench_function("neon_f16_gemm (2048x2048)", |b| {
        let m = 2048;
        let k = 2048;
        let n = 2048;
        b.iter_batched(
            || { (random_vec(m * k), random_vec(k * n)) },
            |(x, y)| {
                let mut c = vec![0f16; m * n];
                NeonF16::gemm(&x, &y, &mut c, m, k, n);
            },
            criterion::BatchSize::SmallInput
        );
    });

    group.finish();
}

fn random_vec(len: usize) -> Vec<f16> {
    let mut rng = rand::rng();
    (0..len).map(|_| rng.random::<f32>() as f16).collect()
}

criterion_group!(benches, neon_f16_gemm_benchmark);
criterion_main!(benches);