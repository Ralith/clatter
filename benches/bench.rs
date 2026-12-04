use std::array;
use std::hint::black_box;

use bencher::{benchmark_group, benchmark_main, Bencher};
use clatter::{Simplex1d, Simplex2d, Simplex3d, Simplex4d};
use fearless_simd::{dispatch, Level, Simd, SimdBase};

/// Number of samples processed per iteration. Must be a multiple of the widest supported SIMD
/// width (16 lanes for AVX-512) so that the `chunks_exact` loops below do real work everywhere.
const LEN: usize = 1024;
/// Extra samples beyond `LEN` so each iteration can start at a different offset. Varying the
/// input data between iterations keeps the optimizer from hoisting the sampling out of the loop.
const SLACK: usize = 64;

// Note that `dispatch!` intentionally appears *inside* `bench.iter`'s closure. `Bencher::iter` is
// not inlined, so sampling code passed to it directly would be compiled without the target features
// selected by the dispatcher, scalarizing the vector types and producing meaningless timings.

fn simplex_1d(bench: &mut Bencher) {
    let x: [f32; LEN + SLACK] = array::from_fn(|i| 0.5 + i as f32 * 0.2);
    let mut out = [0.0; LEN];
    let level = Level::new();
    let mut offset = 0;
    bench.iter(|| {
        let start = offset;
        offset = (offset + 1) & (SLACK - 1);
        dispatch!(level, simd => {
            sample_1d(simd, black_box(&x[start..start + LEN]), &mut out);
            black_box(&out);
        });
    });
}

fn simplex_2d(bench: &mut Bencher) {
    let x: [f32; LEN + SLACK] = array::from_fn(|i| 0.5 + i as f32 * 0.2);
    let y = x;
    let mut out = [0.0; LEN];
    let level = Level::new();
    let mut offset = 0;
    bench.iter(|| {
        let start = offset;
        offset = (offset + 1) & (SLACK - 1);
        dispatch!(level, simd => {
            sample_2d(
                simd,
                [
                    black_box(&x[start..start + LEN]),
                    black_box(&y[start..start + LEN]),
                ],
                &mut out,
            );
            black_box(&out);
        });
    });
}

fn simplex_3d(bench: &mut Bencher) {
    let x: [f32; LEN + SLACK] = array::from_fn(|i| 0.5 + i as f32 * 0.2);
    let y = x;
    let z = x;
    let mut out = [0.0; LEN];
    let level = Level::new();
    let mut offset = 0;
    bench.iter(|| {
        let start = offset;
        offset = (offset + 1) & (SLACK - 1);
        dispatch!(level, simd => {
            sample_3d(
                simd,
                [
                    black_box(&x[start..start + LEN]),
                    black_box(&y[start..start + LEN]),
                    black_box(&z[start..start + LEN]),
                ],
                &mut out,
            );
            black_box(&out);
        });
    });
}

fn simplex_4d(bench: &mut Bencher) {
    let x: [f32; LEN + SLACK] = array::from_fn(|i| 0.5 + i as f32 * 0.2);
    let y = x;
    let z = x;
    let w = x;
    let mut out = [0.0; LEN];
    let level = Level::new();
    let mut offset = 0;
    bench.iter(|| {
        let start = offset;
        offset = (offset + 1) & (SLACK - 1);
        dispatch!(level, simd => {
            sample_4d(
                simd,
                [
                    black_box(&x[start..start + LEN]),
                    black_box(&y[start..start + LEN]),
                    black_box(&z[start..start + LEN]),
                    black_box(&w[start..start + LEN]),
                ],
                &mut out,
            );
            black_box(&out);
        });
    });
}

fn simplex_1d_deriv(bench: &mut Bencher) {
    let x: [f32; LEN + SLACK] = array::from_fn(|i| 0.5 + i as f32 * 0.2);
    let mut out = [0.0; LEN];
    let mut d0 = [0.0; LEN];
    let level = Level::new();
    let mut offset = 0;
    bench.iter(|| {
        let start = offset;
        offset = (offset + 1) & (SLACK - 1);
        dispatch!(level, simd => {
            sample_1d_deriv(
                simd,
                black_box(&x[start..start + LEN]),
                &mut out,
                [&mut d0],
            );
            black_box(&out);
            black_box(&d0);
        });
    });
}

fn simplex_2d_deriv(bench: &mut Bencher) {
    let x: [f32; LEN + SLACK] = array::from_fn(|i| 0.5 + i as f32 * 0.2);
    let y = x;
    let mut out = [0.0; LEN];
    let mut d0 = [0.0; LEN];
    let mut d1 = [0.0; LEN];
    let level = Level::new();
    let mut offset = 0;
    bench.iter(|| {
        let start = offset;
        offset = (offset + 1) & (SLACK - 1);
        dispatch!(level, simd => {
            sample_2d_deriv(
                simd,
                [
                    black_box(&x[start..start + LEN]),
                    black_box(&y[start..start + LEN]),
                ],
                &mut out,
                [&mut d0, &mut d1],
            );
            black_box(&out);
            black_box(&d0);
            black_box(&d1);
        });
    });
}

fn simplex_3d_deriv(bench: &mut Bencher) {
    let x: [f32; LEN + SLACK] = array::from_fn(|i| 0.5 + i as f32 * 0.2);
    let y = x;
    let z = x;
    let mut out = [0.0; LEN];
    let mut d0 = [0.0; LEN];
    let mut d1 = [0.0; LEN];
    let mut d2 = [0.0; LEN];
    let level = Level::new();
    let mut offset = 0;
    bench.iter(|| {
        let start = offset;
        offset = (offset + 1) & (SLACK - 1);
        dispatch!(level, simd => {
            sample_3d_deriv(
                simd,
                [
                    black_box(&x[start..start + LEN]),
                    black_box(&y[start..start + LEN]),
                    black_box(&z[start..start + LEN]),
                ],
                &mut out,
                [&mut d0, &mut d1, &mut d2],
            );
            black_box(&out);
            black_box(&d0);
            black_box(&d1);
            black_box(&d2);
        });
    });
}

fn simplex_4d_deriv(bench: &mut Bencher) {
    let x: [f32; LEN + SLACK] = array::from_fn(|i| 0.5 + i as f32 * 0.2);
    let y = x;
    let z = x;
    let w = x;
    let mut out = [0.0; LEN];
    let mut d0 = [0.0; LEN];
    let mut d1 = [0.0; LEN];
    let mut d2 = [0.0; LEN];
    let mut d3 = [0.0; LEN];
    let level = Level::new();
    let mut offset = 0;
    bench.iter(|| {
        let start = offset;
        offset = (offset + 1) & (SLACK - 1);
        dispatch!(level, simd => {
            sample_4d_deriv(
                simd,
                [
                    black_box(&x[start..start + LEN]),
                    black_box(&y[start..start + LEN]),
                    black_box(&z[start..start + LEN]),
                    black_box(&w[start..start + LEN]),
                ],
                &mut out,
                [&mut d0, &mut d1, &mut d2, &mut d3],
            );
            black_box(&out);
            black_box(&d0);
            black_box(&d1);
            black_box(&d2);
            black_box(&d3);
        });
    });
}

fn simplex_1d_tiled(bench: &mut Bencher) {
    let x: [f32; LEN + SLACK] = array::from_fn(|i| 0.5 + i as f32 * 0.2);
    let mut out = [0.0; LEN];
    let level = Level::new();
    let mut offset = 0;
    bench.iter(|| {
        let start = offset;
        offset = (offset + 1) & (SLACK - 1);
        dispatch!(level, simd => {
            sample_1d_tiled(simd, black_box(&x[start..start + LEN]), &mut out, [7]);
            black_box(&out);
        });
    });
}

fn simplex_2d_tiled(bench: &mut Bencher) {
    let x: [f32; LEN + SLACK] = array::from_fn(|i| 0.5 + i as f32 * 0.2);
    let y = x;
    let mut out = [0.0; LEN];
    let level = Level::new();
    let mut offset = 0;
    bench.iter(|| {
        let start = offset;
        offset = (offset + 1) & (SLACK - 1);
        dispatch!(level, simd => {
            sample_2d_tiled(
                simd,
                [
                    black_box(&x[start..start + LEN]),
                    black_box(&y[start..start + LEN]),
                ],
                &mut out,
                [7, 4],
            );
            black_box(&out);
        });
    });
}

fn simplex_3d_tiled(bench: &mut Bencher) {
    let x: [f32; LEN + SLACK] = array::from_fn(|i| 0.5 + i as f32 * 0.2);
    let y = x;
    let z = x;
    let mut out = [0.0; LEN];
    let level = Level::new();
    let mut offset = 0;
    bench.iter(|| {
        let start = offset;
        offset = (offset + 1) & (SLACK - 1);
        dispatch!(level, simd => {
            sample_3d_tiled(
                simd,
                [
                    black_box(&x[start..start + LEN]),
                    black_box(&y[start..start + LEN]),
                    black_box(&z[start..start + LEN]),
                ],
                &mut out,
                [7, 5, 3],
            );
            black_box(&out);
        });
    });
}

fn simplex_1d_tiled_pow2(bench: &mut Bencher) {
    let x: [f32; LEN + SLACK] = array::from_fn(|i| 0.5 + i as f32 * 0.2);
    let mut out = [0.0; LEN];
    let level = Level::new();
    let mut offset = 0;
    bench.iter(|| {
        let start = offset;
        offset = (offset + 1) & (SLACK - 1);
        dispatch!(level, simd => {
            sample_1d_tiled(simd, black_box(&x[start..start + LEN]), &mut out, [8]);
            black_box(&out);
        });
    });
}

fn simplex_2d_tiled_pow2(bench: &mut Bencher) {
    let x: [f32; LEN + SLACK] = array::from_fn(|i| 0.5 + i as f32 * 0.2);
    let y = x;
    let mut out = [0.0; LEN];
    let level = Level::new();
    let mut offset = 0;
    bench.iter(|| {
        let start = offset;
        offset = (offset + 1) & (SLACK - 1);
        dispatch!(level, simd => {
            sample_2d_tiled(
                simd,
                [
                    black_box(&x[start..start + LEN]),
                    black_box(&y[start..start + LEN]),
                ],
                &mut out,
                [8, 4],
            );
            black_box(&out);
        });
    });
}

fn simplex_3d_tiled_pow2(bench: &mut Bencher) {
    let x: [f32; LEN + SLACK] = array::from_fn(|i| 0.5 + i as f32 * 0.2);
    let y = x;
    let z = x;
    let mut out = [0.0; LEN];
    let level = Level::new();
    let mut offset = 0;
    bench.iter(|| {
        let start = offset;
        offset = (offset + 1) & (SLACK - 1);
        dispatch!(level, simd => {
            sample_3d_tiled(
                simd,
                [
                    black_box(&x[start..start + LEN]),
                    black_box(&y[start..start + LEN]),
                    black_box(&z[start..start + LEN]),
                ],
                &mut out,
                [8, 8, 8],
            );
            black_box(&out);
        });
    });
}

benchmark_group!(
    benches,
    simplex_1d,
    simplex_1d_tiled,
    simplex_1d_tiled_pow2,
    simplex_1d_deriv,
    simplex_2d,
    simplex_2d_tiled,
    simplex_2d_tiled_pow2,
    simplex_2d_deriv,
    simplex_3d,
    simplex_3d_tiled,
    simplex_3d_tiled_pow2,
    simplex_3d_deriv,
    simplex_4d,
    simplex_4d_deriv
);
benchmark_main!(benches);

#[inline(always)]
fn sample_1d<S: Simd>(simd: S, x: &[f32], out: &mut [f32]) {
    const G: Simplex1d = Simplex1d::new();
    for (chunk, out) in x
        .chunks_exact(S::f32s::LEN)
        .zip(out.chunks_exact_mut(S::f32s::LEN))
    {
        out.copy_from_slice(
            G.sample::<S>([S::f32s::from_slice(simd, chunk)])
                .value
                .as_slice(),
        )
    }
}

#[inline(always)]
fn sample_2d<S: Simd>(simd: S, x: [&[f32]; 2], out: &mut [f32]) {
    const G: Simplex2d = Simplex2d::new();
    for ((x, y), out) in x[0]
        .chunks_exact(S::f32s::LEN)
        .zip(x[1].chunks_exact(S::f32s::LEN))
        .zip(out.chunks_exact_mut(S::f32s::LEN))
    {
        out.copy_from_slice(
            G.sample::<S>([S::f32s::from_slice(simd, x), S::f32s::from_slice(simd, y)])
                .value
                .as_slice(),
        )
    }
}

#[inline(always)]
fn sample_3d<S: Simd>(simd: S, x: [&[f32]; 3], out: &mut [f32]) {
    const G: Simplex3d = Simplex3d::new();
    for (((x, y), z), out) in x[0]
        .chunks_exact(S::f32s::LEN)
        .zip(x[1].chunks_exact(S::f32s::LEN))
        .zip(x[2].chunks_exact(S::f32s::LEN))
        .zip(out.chunks_exact_mut(S::f32s::LEN))
    {
        out.copy_from_slice(
            G.sample::<S>([
                S::f32s::from_slice(simd, x),
                S::f32s::from_slice(simd, y),
                S::f32s::from_slice(simd, z),
            ])
            .value
            .as_slice(),
        )
    }
}

#[inline(always)]
fn sample_4d<S: Simd>(simd: S, x: [&[f32]; 4], out: &mut [f32]) {
    const G: Simplex4d = Simplex4d::new();
    for ((((x, y), z), w), out) in x[0]
        .chunks_exact(S::f32s::LEN)
        .zip(x[1].chunks_exact(S::f32s::LEN))
        .zip(x[2].chunks_exact(S::f32s::LEN))
        .zip(x[3].chunks_exact(S::f32s::LEN))
        .zip(out.chunks_exact_mut(S::f32s::LEN))
    {
        out.copy_from_slice(
            G.sample::<S>([
                S::f32s::from_slice(simd, x),
                S::f32s::from_slice(simd, y),
                S::f32s::from_slice(simd, z),
                S::f32s::from_slice(simd, w),
            ])
            .value
            .as_slice(),
        )
    }
}

#[inline(always)]
fn sample_1d_deriv<S: Simd>(simd: S, x: &[f32], out: &mut [f32], [d0]: [&mut [f32]; 1]) {
    const G: Simplex1d = Simplex1d::new();
    for ((x, out), d0) in x
        .chunks_exact(S::f32s::LEN)
        .zip(out.chunks_exact_mut(S::f32s::LEN))
        .zip(d0.chunks_exact_mut(S::f32s::LEN))
    {
        let sample = G.sample::<S>([S::f32s::from_slice(simd, x)]);
        out.copy_from_slice(sample.value.as_slice());
        d0.copy_from_slice(sample.derivative[0].as_slice());
    }
}

#[inline(always)]
fn sample_2d_deriv<S: Simd>(simd: S, x: [&[f32]; 2], out: &mut [f32], [d0, d1]: [&mut [f32]; 2]) {
    const G: Simplex2d = Simplex2d::new();
    for ((((x, y), out), d0), d1) in x[0]
        .chunks_exact(S::f32s::LEN)
        .zip(x[1].chunks_exact(S::f32s::LEN))
        .zip(out.chunks_exact_mut(S::f32s::LEN))
        .zip(d0.chunks_exact_mut(S::f32s::LEN))
        .zip(d1.chunks_exact_mut(S::f32s::LEN))
    {
        let sample = G.sample::<S>([S::f32s::from_slice(simd, x), S::f32s::from_slice(simd, y)]);
        out.copy_from_slice(sample.value.as_slice());
        d0.copy_from_slice(sample.derivative[0].as_slice());
        d1.copy_from_slice(sample.derivative[1].as_slice());
    }
}

#[inline(always)]
fn sample_3d_deriv<S: Simd>(
    simd: S,
    x: [&[f32]; 3],
    out: &mut [f32],
    [d0, d1, d2]: [&mut [f32]; 3],
) {
    const G: Simplex3d = Simplex3d::new();
    for ((((((x, y), z), out), d0), d1), d2) in x[0]
        .chunks_exact(S::f32s::LEN)
        .zip(x[1].chunks_exact(S::f32s::LEN))
        .zip(x[2].chunks_exact(S::f32s::LEN))
        .zip(out.chunks_exact_mut(S::f32s::LEN))
        .zip(d0.chunks_exact_mut(S::f32s::LEN))
        .zip(d1.chunks_exact_mut(S::f32s::LEN))
        .zip(d2.chunks_exact_mut(S::f32s::LEN))
    {
        let sample = G.sample::<S>([
            S::f32s::from_slice(simd, x),
            S::f32s::from_slice(simd, y),
            S::f32s::from_slice(simd, z),
        ]);
        out.copy_from_slice(sample.value.as_slice());
        d0.copy_from_slice(sample.derivative[0].as_slice());
        d1.copy_from_slice(sample.derivative[1].as_slice());
        d2.copy_from_slice(sample.derivative[2].as_slice());
    }
}

#[inline(always)]
fn sample_4d_deriv<S: Simd>(
    simd: S,
    x: [&[f32]; 4],
    out: &mut [f32],
    [d0, d1, d2, d3]: [&mut [f32]; 4],
) {
    const G: Simplex4d = Simplex4d::new();
    for ((((((((x, y), z), w), out), d0), d1), d2), d3) in x[0]
        .chunks_exact(S::f32s::LEN)
        .zip(x[1].chunks_exact(S::f32s::LEN))
        .zip(x[2].chunks_exact(S::f32s::LEN))
        .zip(x[3].chunks_exact(S::f32s::LEN))
        .zip(out.chunks_exact_mut(S::f32s::LEN))
        .zip(d0.chunks_exact_mut(S::f32s::LEN))
        .zip(d1.chunks_exact_mut(S::f32s::LEN))
        .zip(d2.chunks_exact_mut(S::f32s::LEN))
        .zip(d3.chunks_exact_mut(S::f32s::LEN))
    {
        let sample = G.sample::<S>([
            S::f32s::from_slice(simd, x),
            S::f32s::from_slice(simd, y),
            S::f32s::from_slice(simd, z),
            S::f32s::from_slice(simd, w),
        ]);
        out.copy_from_slice(sample.value.as_slice());
        d0.copy_from_slice(sample.derivative[0].as_slice());
        d1.copy_from_slice(sample.derivative[1].as_slice());
        d2.copy_from_slice(sample.derivative[2].as_slice());
        d3.copy_from_slice(sample.derivative[3].as_slice());
    }
}

#[inline(always)]
fn sample_1d_tiled<S: Simd>(simd: S, x: &[f32], out: &mut [f32], period: [u32; 1]) {
    const G: Simplex1d = Simplex1d::new();
    for (chunk, out) in x
        .chunks_exact(S::f32s::LEN)
        .zip(out.chunks_exact_mut(S::f32s::LEN))
    {
        out.copy_from_slice(
            G.sample_tiled::<S>([S::f32s::from_slice(simd, chunk)], period)
                .value
                .as_slice(),
        )
    }
}

#[inline(always)]
fn sample_2d_tiled<S: Simd>(simd: S, x: [&[f32]; 2], out: &mut [f32], period: [u32; 2]) {
    const G: Simplex2d = Simplex2d::new();
    for ((x, y), out) in x[0]
        .chunks_exact(S::f32s::LEN)
        .zip(x[1].chunks_exact(S::f32s::LEN))
        .zip(out.chunks_exact_mut(S::f32s::LEN))
    {
        out.copy_from_slice(
            G.sample_tiled::<S>(
                [S::f32s::from_slice(simd, x), S::f32s::from_slice(simd, y)],
                period,
            )
            .value
            .as_slice(),
        )
    }
}

#[inline(always)]
fn sample_3d_tiled<S: Simd>(simd: S, x: [&[f32]; 3], out: &mut [f32], period: [u32; 3]) {
    const G: Simplex3d = Simplex3d::new();
    for (((x, y), z), out) in x[0]
        .chunks_exact(S::f32s::LEN)
        .zip(x[1].chunks_exact(S::f32s::LEN))
        .zip(x[2].chunks_exact(S::f32s::LEN))
        .zip(out.chunks_exact_mut(S::f32s::LEN))
    {
        out.copy_from_slice(
            G.sample_tiled::<S>(
                [
                    S::f32s::from_slice(simd, x),
                    S::f32s::from_slice(simd, y),
                    S::f32s::from_slice(simd, z),
                ],
                period,
            )
            .value
            .as_slice(),
        )
    }
}
