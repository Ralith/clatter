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

benchmark_group!(benches, simplex_1d, simplex_2d, simplex_3d, simplex_4d);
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
