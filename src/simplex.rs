use fearless_simd::{Bytes, ExtractToken, Select, Simd, SimdBase, SimdFloat, SimdInt};
#[cfg(feature = "rand")]
use rand::{
    distr::{Distribution, StandardUniform},
    Rng, RngExt,
};

use crate::{grid, hash, Grid, Sample};

/// Exact scaling factor normalizing `Simplex2d` output into `[-1, 1]`.
///
/// With unit-circle gradients and kernel `(0.75 - r^2)^4` on unit-edge equilateral triangles, the
/// maximum occurs at an edge midpoint where two vertices sit at `r = 0.5` (`t = 0.5`), giving
/// `2 * 0.5^4 * 0.5 = 1/16`.
const SCALE_2D: f32 = 16.0;

/// Scaling factor normalizing `Simplex3d` output into `[-1, 1]`, found by numerical optimization.
const SCALE_3D: f32 = 76.88075002223152;

#[derive(Debug, Clone)]
pub struct Simplex1d {
    seed: i32,
}

impl Simplex1d {
    #[inline]
    pub const fn new() -> Self {
        Self { seed: 0 }
    }

    #[cfg(feature = "rand")]
    #[inline]
    pub fn random<R: Rng + ?Sized>(rng: &mut R) -> Self {
        Self { seed: rng.random() }
    }

    #[inline(always)]
    pub fn sample<S: Simd>(&self, point: [S::f32s; 1]) -> Sample<S, 1> {
        self.sample_tiled::<S>(point, [0])
    }

    /// Sample 1D simplex noise that tiles seamlessly with the given integer `period`.
    ///
    /// A `period` of `0` disables tiling (identical to [`Self::sample`]).
    #[inline(always)]
    pub fn sample_tiled<S: Simd>(&self, point: [S::f32s; 1], [period]: [u32; 1]) -> Sample<S, 1> {
        let ([i0], [[d1]], [[x0], [x1]]) = grid::Simplex.get::<S>(point);
        let i0 = grid::wrap_period::<S>(i0, period);
        let i1 = grid::wrap_step_pos::<S>(i0, d1, period);

        // Select gradients
        let gi0 = hash::esgtsa::<S>((i0 ^ self.seed).bitcast());
        let gi1 = hash::esgtsa::<S>((i1 ^ self.seed).bitcast());

        // Compute the contribution from the first gradient
        // n0 = grad0 * (1 - x0^2)^4 * x0
        let x20 = x0 * x0;
        let t0 = S::f32s::splat(x0.token(), 1.0) - x20;
        let t20 = t0 * t0;
        let t40 = t20 * t20;
        let gx0 = gradient_1d::<S>(gi0);
        let p0 = t40 * gx0;

        // Compute the contribution from the second gradient
        // n1 = grad1 * (x0 - 1) * (1 - (x0 - 1)^2)^4
        let x21 = x1 * x1;
        let t1 = S::f32s::splat(x0.token(), 1.0) - x21;
        let t21 = t1 * t1;
        let t41 = t21 * t21;
        let gx1 = gradient_1d::<S>(gi1);
        let p1 = t41 * gx1;

        // n0 + n1 =
        //    grad0 * x0 * (1 - x0^2)^4
        //  + grad1 * (x0 - 1) * (1 - (x0 - 1)^2)^4
        //
        // Assuming worst-case values for grad0 and grad1, we therefore need only determine the maximum of
        //
        // |x0 * (1 - x0^2)^4| + |(x0 - 1) * (1 - (x0 - 1)^2)^4|
        //
        // for 0 ≤ x0 < 1. This can be done by root-finding on the derivative, obtaining 81 / 256 when
        // x0 = 0.5, which we finally multiply by the maximum gradient to get the maximum value,
        // allowing us to scale into [-1, 1]
        const SCALE: f32 = 256.0 / (81.0 * 8.0);
        let q0 = t20 * t0 * gx0;
        let q1 = t21 * t1 * gx1;
        Sample {
            value: p0.mul_add(x0, p1 * x1) * SCALE,
            derivative: [q0.mul_add(x20, q1 * x21).mul_add(-8.0, p0 + p1) * SCALE],
        }
    }
}

impl Default for Simplex1d {
    #[inline]
    fn default() -> Self {
        Simplex1d::new()
    }
}

#[cfg(feature = "rand")]
impl Distribution<Simplex1d> for StandardUniform {
    #[inline]
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Simplex1d {
        Simplex1d::random(rng)
    }
}

/// Generates a nonzero random integer gradient in ±8 inclusive
#[inline(always)]
fn gradient_1d<S: Simd>(hash: S::u32s) -> S::f32s {
    let h = hash >> 28;
    let v = ((h & 7) + 1).to_float::<S::f32s>();

    let h_and_8 = (h & 8).simd_eq(S::u32s::splat(hash.token(), 0));
    h_and_8.select(v, -v)
}

/// 2D simplex noise on an isotropic, axis-aligned equilateral triangle lattice.
///
/// Output values are normalized to `[-1, 1]`, and [`Self::sample`] / [`Self::sample_tiled`] also
/// return exact analytical partial derivatives.
///
/// # Native Tiling
///
/// Triangles have unit horizontal edge length and row height `√3 / 2`, repeating vertically with
/// identical horizontal alignment every two rows (height `√3`). Accordingly, [`Self::sample_tiled`]
/// accepts a `[px, py]` period where:
///
/// - `px` is the horizontal period in unit steps (physical width `px as f32`).
/// - `py` is the vertical period in **row-pairs** (physical height `py as f32 * √3`), so every
///   `u32` value is valid with no parity restriction.
/// - Setting either axis to `0` disables tiling along that axis.
///
/// Use [`Self::tile_size`] to obtain the physical `[width, height]` of a tile, and
/// [`Self::nearest_square_period`] to pick a `[px, py]` whose tile is as close to square as
/// possible. These helpers are specific to `Simplex2d` because 1D and 3D have unit period spacing
/// on all axes.
#[derive(Debug, Clone)]
pub struct Simplex2d {
    seed: i32,
}

impl Simplex2d {
    const SQRT_3: f32 = 1.7320508075688772;

    #[inline]
    pub const fn new() -> Self {
        Self { seed: 0 }
    }

    #[cfg(feature = "rand")]
    #[inline]
    pub fn random<R: Rng + ?Sized>(rng: &mut R) -> Self {
        Self { seed: rng.random() }
    }

    /// Compute the physical domain size of one tile for the given `period`.
    ///
    /// This helper is specific to 2D because an isotropic equilateral triangle lattice has row
    /// height `√3 / 2` and repeats vertically every two rows (`√3`), so `period[1]` counts
    /// row-pairs rather than unit steps. In 1D and 3D all axes have unit period spacing
    /// (`period[i] as f32`).
    #[inline]
    pub const fn tile_size(period: [u32; 2]) -> [f32; 2] {
        [period[0] as f32, period[1] as f32 * Self::SQRT_3]
    }

    /// Find a `[px, py]` period whose physical [`Self::tile_size`] is as close as possible to a
    /// square of side length `approx_size`.
    ///
    /// This helper is specific to 2D because the vertical repeat interval is `√3` rather than `1`.
    /// In 1D and 3D `[n]` and `[n, n, n]` are already exact segments/cubes.
    #[inline]
    pub const fn nearest_square_period(approx_size: f32) -> [u32; 2] {
        if approx_size <= 1.0 {
            return [1, 1];
        }
        let px = (approx_size + 0.5) as u32;
        let py = (approx_size / Self::SQRT_3 + 0.5) as u32;
        [if px == 0 { 1 } else { px }, if py == 0 { 1 } else { py }]
    }

    #[inline(always)]
    pub fn sample<S: Simd>(&self, point: [S::f32s; 2]) -> Sample<S, 2> {
        self.sample_tiled::<S>(point, [0, 0])
    }

    /// Sample 2D simplex noise that tiles seamlessly with the given `period`.
    ///
    /// `period[0]` is the horizontal period in unit steps, and `period[1]` is the vertical period
    /// in row-pairs (physical height `period[1] * √3`, see [`Self::tile_size`]). Setting either
    /// element to `0` disables tiling along that axis.
    #[inline(always)]
    pub fn sample_tiled<S: Simd>(&self, point: [S::f32s; 2], [px, py]: [u32; 2]) -> Sample<S, 2> {
        let ([i0, j0], [[di1, dj1], [di2, dj2]], [[x0, y0], [x1, y1], [x2, y2]]) =
            grid::Simplex.get::<S>(point);

        let py2 = py * 2;
        let i0 = grid::wrap_period::<S>(i0, px);
        let j0 = grid::wrap_period::<S>(j0, py2);
        let i1 = grid::wrap_step_signed::<S>(i0, di1, px);
        let j1 = grid::wrap_step_pos::<S>(j0, dj1, py2);
        let i2 = grid::wrap_step_pos::<S>(i0, di2, px);
        let j2 = grid::wrap_step_pos::<S>(j0, dj2, py2);

        let seed = S::i32s::splat(i0.token(), self.seed);
        let gi0 = hash::pcg_3d::<S>([i0, j0, seed].map(|x| x.bitcast()))[0];
        let gi1 = hash::pcg_3d::<S>([i1, j1, seed].map(|x| x.bitcast()))[0];
        let gi2 = hash::pcg_3d::<S>([i2, j2, seed].map(|x| x.bitcast()))[0];

        // Weights associated with the gradients at each corner
        // These FMA operations are equivalent to: let t = max(0, 0.75 - x*x - y*y)
        let t0 = y0.mul_add(-y0, x0.mul_add(-x0, 0.75f32)).max(0.0f32);
        let t1 = y1.mul_add(-y1, x1.mul_add(-x1, 0.75)).max(0.0);
        let t2 = y2.mul_add(-y2, x2.mul_add(-x2, 0.75)).max(0.0);

        let t20 = t0 * t0;
        let t40 = t20 * t20;
        let t21 = t1 * t1;
        let t41 = t21 * t21;
        let t22 = t2 * t2;
        let t42 = t22 * t22;

        let [gx0, gy0] = gradient_2d::<S>(gi0);
        let g0 = gx0 * x0 + gy0 * y0;
        let n0 = t40 * g0;
        let [gx1, gy1] = gradient_2d::<S>(gi1);
        let g1 = gx1 * x1 + gy1 * y1;
        let n1 = t41 * g1;
        let [gx2, gy2] = gradient_2d::<S>(gi2);
        let g2 = gx2 * x2 + gy2 * y2;
        let n2 = t42 * g2;

        Sample {
            value: (n0 + n1 + n2) * SCALE_2D,
            derivative: {
                let q0 = t20 * t0 * g0;
                let q1 = t21 * t1 * g1;
                let q2 = t22 * t2 * g2;
                let dnoise_dx = q2.mul_add(x2, q1.mul_add(x1, q0 * x0));
                let dnoise_dy = q2.mul_add(y2, q1.mul_add(y1, q0 * y0));
                let dnoise_dx =
                    dnoise_dx.mul_add(-8.0, t40.mul_add(gx0, t41.mul_add(gx1, t42 * gx2)));
                let dnoise_dy =
                    dnoise_dy.mul_add(-8.0, t40.mul_add(gy0, t41.mul_add(gy1, t42 * gy2)));
                [dnoise_dx * SCALE_2D, dnoise_dy * SCALE_2D]
            },
        }
    }
}

impl Default for Simplex2d {
    #[inline]
    fn default() -> Self {
        Simplex2d::new()
    }
}

#[cfg(feature = "rand")]
impl Distribution<Simplex2d> for StandardUniform {
    #[inline]
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Simplex2d {
        Simplex2d::random(rng)
    }
}

/// Map a uniform 32-bit hash to a uniform unit-length 2D gradient vector using an octant-reduced
/// polynomial approximation of `(cos θ, sin θ)` on `[-π/4, π/4]` (~67 million orientations).
#[inline(always)]
fn gradient_2d<S: Simd>(hash: S::u32s) -> [S::f32s; 2] {
    let simd = hash.token();
    let u = ((hash & 0x007f_ffff) | 0x3f80_0000).bitcast::<S::f32s>();
    let theta = u.mul_add(
        S::f32s::splat(simd, core::f32::consts::FRAC_PI_2),
        S::f32s::splat(simd, -3.0 * core::f32::consts::FRAC_PI_4),
    );
    let t2 = theta * theta;
    let s = theta
        * t2.mul_add(
            t2.mul_add(
                S::f32s::splat(simd, 1.0 / 120.0),
                S::f32s::splat(simd, -1.0 / 6.0),
            ),
            S::f32s::splat(simd, 1.0),
        );
    let c = t2.mul_add(
        t2.mul_add(S::f32s::splat(simd, 1.0 / 24.0), S::f32s::splat(simd, -0.5)),
        S::f32s::splat(simd, 1.0),
    );
    let swap = (hash & 0x2000_0000).simd_eq(0);
    let sx = hash & 0x8000_0000;
    let sy = (hash & 0x4000_0000) << 1;
    let gx = (swap.select(c, s).bitcast::<S::u32s>() ^ sx).bitcast::<S::f32s>();
    let gy = (swap.select(s, c).bitcast::<S::u32s>() ^ sy).bitcast::<S::f32s>();
    [gx, gy]
}

#[derive(Debug, Clone)]
pub struct Simplex3d {
    seed: i32,
}

impl Simplex3d {
    #[inline]
    pub const fn new() -> Self {
        Self { seed: 0 }
    }

    #[cfg(feature = "rand")]
    #[inline]
    pub fn random<R: Rng + ?Sized>(rng: &mut R) -> Self {
        Self { seed: rng.random() }
    }

    #[inline(always)]
    pub fn sample<S: Simd>(&self, point: [S::f32s; 3]) -> Sample<S, 3> {
        self.sample_tiled::<S>(point, [0, 0, 0])
    }

    /// Sample 3D simplex noise that tiles seamlessly with the given integer `period`.
    ///
    /// Each axis tiles with physical length `period[i] as f32`. Setting any element to `0`
    /// disables tiling along that axis.
    #[inline(always)]
    pub fn sample_tiled<S: Simd>(
        &self,
        point: [S::f32s; 3],
        [px, py, pz]: [u32; 3],
    ) -> Sample<S, 3> {
        let (p0, [d1, d2, d3], [[x0, y0, z0], [x1, y1, z1], [x2, y2, z2], [x3, y3, z3]]) =
            grid::Simplex.get::<S>(point);

        let period2 = [px * 2, py * 2, pz * 2];
        let p0 = wrap_period_3d::<S>(p0, period2);
        let p1 = wrap_step_signed_3d::<S>(p0, d1, period2);
        let p2 = wrap_step_pos_3d::<S>(p0, d2, period2);
        let p3 = wrap_step_pos_3d::<S>(p0, d3, period2);

        // Compute base weight factors associated with each vertex, `0.5 - v . v` where v is the
        // difference between the sample point and the vertex.
        // These FMA operations are equivalent to: let t = max(0, 0.5 - x*x - y*y - z*z)
        let t0 = z0
            .mul_add(-z0, y0.mul_add(-y0, x0.mul_add(-x0, 0.5)))
            .max(0.0);
        let t1 = z1
            .mul_add(-z1, y1.mul_add(-y1, x1.mul_add(-x1, 0.5)))
            .max(0.0);
        let t2 = z2
            .mul_add(-z2, y2.mul_add(-y2, x2.mul_add(-x2, 0.5)))
            .max(0.0);
        let t3 = z3
            .mul_add(-z3, y3.mul_add(-y3, x3.mul_add(-x3, 0.5)))
            .max(0.0);

        // Square weights
        let t20 = t0 * t0;
        let t21 = t1 * t1;
        let t22 = t2 * t2;
        let t23 = t3 * t3;

        // ...twice!
        let t40 = t20 * t20;
        let t41 = t21 * t21;
        let t42 = t22 * t22;
        let t43 = t23 * t23;

        // Compute contribution from each vertex
        let g0 = Gradient3d::<S>::new(self.seed, p0);
        let g0d = g0.dot([x0, y0, z0]);

        let g1 = Gradient3d::<S>::new(self.seed, p1);
        let g1d = g1.dot([x1, y1, z1]);

        let g2 = Gradient3d::<S>::new(self.seed, p2);
        let g2d = g2.dot([x2, y2, z2]);

        let g3 = Gradient3d::<S>::new(self.seed, p3);
        let g3d = g3.dot([x3, y3, z3]);

        Sample {
            value: t43.mul_add(g3d, t42.mul_add(g2d, t41.mul_add(g1d, t40 * g0d))) * SCALE_3D,
            derivative: {
                let q0 = t20 * t0 * g0d;
                let q1 = t21 * t1 * g1d;
                let q2 = t22 * t2 * g2d;
                let q3 = t23 * t3 * g3d;
                let dnoise_dx = q3.mul_add(x3, q2.mul_add(x2, q1.mul_add(x1, q0 * x0)));
                let dnoise_dy = q3.mul_add(y3, q2.mul_add(y2, q1.mul_add(y1, q0 * y0)));
                let dnoise_dz = q3.mul_add(z3, q2.mul_add(z2, q1.mul_add(z1, q0 * z0)));
                let [gx0, gy0, gz0] = g0.vector();
                let [gx1, gy1, gz1] = g1.vector();
                let [gx2, gy2, gz2] = g2.vector();
                let [gx3, gy3, gz3] = g3.vector();
                let dnoise_dx = dnoise_dx.mul_add(
                    -8.0,
                    t40.mul_add(gx0, t41.mul_add(gx1, t42.mul_add(gx2, t43 * gx3))),
                );
                let dnoise_dy = dnoise_dy.mul_add(
                    -8.0,
                    t40.mul_add(gy0, t41.mul_add(gy1, t42.mul_add(gy2, t43 * gy3))),
                );
                let dnoise_dz = dnoise_dz.mul_add(
                    -8.0,
                    t40.mul_add(gz0, t41.mul_add(gz1, t42.mul_add(gz2, t43 * gz3))),
                );
                // Scale into range
                [dnoise_dx * SCALE_3D, dnoise_dy * SCALE_3D, dnoise_dz * SCALE_3D]
            },
        }
    }
}

impl Default for Simplex3d {
    #[inline]
    fn default() -> Self {
        Simplex3d::new()
    }
}

#[cfg(feature = "rand")]
impl Distribution<Simplex3d> for StandardUniform {
    #[inline]
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Simplex3d {
        Simplex3d::random(rng)
    }
}

/// Wrap a 3D integer lattice coordinate vector component-wise into `[0, period)`.
#[inline(always)]
fn wrap_period_3d<S: Simd>([i, j, k]: [S::i32s; 3], [px, py, pz]: [u32; 3]) -> [S::i32s; 3] {
    [
        grid::wrap_period::<S>(i, px),
        grid::wrap_period::<S>(j, py),
        grid::wrap_period::<S>(k, pz),
    ]
}

#[inline(always)]
fn wrap_step_pos_3d<S: Simd>(
    [i, j, k]: [S::i32s; 3],
    [di, dj, dk]: [S::i32s; 3],
    [px, py, pz]: [u32; 3],
) -> [S::i32s; 3] {
    [
        grid::wrap_step_pos::<S>(i, di, px),
        grid::wrap_step_pos::<S>(j, dj, py),
        grid::wrap_step_pos::<S>(k, dk, pz),
    ]
}

#[inline(always)]
fn wrap_step_signed_3d<S: Simd>(
    [i, j, k]: [S::i32s; 3],
    [di, dj, dk]: [S::i32s; 3],
    [px, py, pz]: [u32; 3],
) -> [S::i32s; 3] {
    [
        grid::wrap_step_signed::<S>(i, di, px),
        grid::wrap_step_signed::<S>(j, dj, py),
        grid::wrap_step_signed::<S>(k, dk, pz),
    ]
}

/// Generates a random gradient vector from the origin towards the midpoint of an edge of a
/// double-unit cube
struct Gradient3d<S: Simd> {
    // Masks guiding dimension selection
    l8: S::mask32s,
    l4: S::mask32s,
    h12_or_14: S::mask32s,

    // Signs for the selected dimensions
    h1: S::u32s,
    h2: S::u32s,
}

impl<S: Simd> Gradient3d<S> {
    /// Compute hash values used by `grad3d` and `grad3d_dot`
    #[inline(always)]
    fn new(seed: i32, [i, j, k]: [S::i32s; 3]) -> Self {
        let hash =
            hash::pcg_4d::<S>([i, j, k, S::i32s::splat(i.token(), seed)].map(|x| x.bitcast()))[0];
        let hasha13 = hash & 13;
        Self {
            l8: hasha13.simd_lt(8),
            l4: hasha13.simd_lt(2),
            h12_or_14: hasha13.simd_eq(12),

            h1: hash << 31,
            h2: (hash & 2) << 30,
        }
    }

    /// Computes the dot product of a vector with the gradient vector
    #[inline(always)]
    fn dot(&self, [x, y, z]: [S::f32s; 3]) -> S::f32s {
        let u = self.l8.select(x, y);
        let v = self.l4.select(y, self.h12_or_14.select(x, z));
        // Maybe flip sign bits, then sum
        (u.bitcast::<S::u32s>() ^ self.h1).bitcast::<S::f32s>()
            + (v.bitcast::<S::u32s>() ^ self.h2).bitcast::<S::f32s>()
    }

    /// The gradient vector generated by `dot`
    ///
    /// This is a separate function because it's slower than `grad3d_dot` and only needed when computing
    /// derivatives.
    #[inline(always)]
    fn vector(&self) -> [S::f32s; 3] {
        let first = (self.h1 | S::f32s::splat(self.h1.token(), 1.0).bitcast::<S::u32s>())
            .bitcast::<S::f32s>();
        let gx = self.l8.select(first, S::f32s::splat(self.h1.token(), 0.0));
        let gy = (!self.l8).select(first, S::f32s::splat(self.h1.token(), 0.0));

        let second = (self.h2 | S::f32s::splat(self.h1.token(), 1.0).bitcast::<S::u32s>())
            .bitcast::<S::f32s>();
        let gy = self.l4.select(second, gy);
        let gx = (!self.l4 & self.h12_or_14).select(second, gx);
        let gz = (!(self.h12_or_14 | self.l4)).select(second, S::f32s::splat(self.h1.token(), 0.0));

        [gx, gy, gz]
    }
}

#[derive(Debug, Clone)]
pub struct Simplex4d {
    seed: i32,
}

impl Simplex4d {
    #[inline]
    pub const fn new() -> Self {
        Self { seed: 0 }
    }

    #[cfg(feature = "rand")]
    #[inline]
    pub fn random<R: Rng + ?Sized>(rng: &mut R) -> Self {
        Self { seed: rng.random() }
    }

    #[inline(always)]
    pub fn sample<S: Simd>(&self, point: [S::f32s; 4]) -> Sample<S, 4> {
        let (
            p0,
            [d1, d2, d3, d4],
            [[x0, y0, z0, w0], [x1, y1, z1, w1], [x2, y2, z2, w2], [x3, y3, z3, w3], [x4, y4, z4, w4]],
        ) = grid::Simplex.get::<S>(point);
        let p1 = [p0[0] + d1[0], p0[1] + d1[1], p0[2] + d1[2], p0[3] + d1[3]];
        let p2 = [p0[0] + d2[0], p0[1] + d2[1], p0[2] + d2[2], p0[3] + d2[3]];
        let p3 = [p0[0] + d3[0], p0[1] + d3[1], p0[2] + d3[2], p0[3] + d3[3]];
        let p4 = [p0[0] + d4[0], p0[1] + d4[1], p0[2] + d4[2], p0[3] + d4[3]];

        //
        // Hash the integer coordinates
        //

        let gi0 = Gradient4d::<S>::new(self.seed, p0);
        let gi1 = Gradient4d::<S>::new(self.seed, p1);
        let gi2 = Gradient4d::<S>::new(self.seed, p2);
        let gi3 = Gradient4d::<S>::new(self.seed, p3);
        let gi4 = Gradient4d::<S>::new(self.seed, p4);

        //
        // Compute base weight factors associated with each vertex
        //

        // These FMA operations are equivalent to: let t = max(0, 0.5 - x*x - y*y - z*z - w*w)
        let t0 = w0
            .mul_add(-w0, z0.mul_add(-z0, y0.mul_add(-y0, x0.mul_add(-x0, 0.5))))
            .max(0.0);
        let t1 = w1
            .mul_add(-w1, z1.mul_add(-z1, y1.mul_add(-y1, x1.mul_add(-x1, 0.5))))
            .max(0.0);
        let t2 = w2
            .mul_add(-w2, z2.mul_add(-z2, y2.mul_add(-y2, x2.mul_add(-x2, 0.5))))
            .max(0.0);
        let t3 = w3
            .mul_add(-w3, z3.mul_add(-z3, y3.mul_add(-y3, x3.mul_add(-x3, 0.5))))
            .max(0.0);
        let t4 = w4
            .mul_add(-w4, z4.mul_add(-z4, y4.mul_add(-y4, x4.mul_add(-x4, 0.5))))
            .max(0.0);

        // Cube each weight
        let t02 = t0 * t0;
        let t04 = t02 * t02;
        let t12 = t1 * t1;
        let t14 = t12 * t12;
        let t22 = t2 * t2;
        let t24 = t22 * t22;
        let t32 = t3 * t3;
        let t34 = t32 * t32;
        let t42 = t4 * t4;
        let t44 = t42 * t42;

        // Compute contributions from each gradient
        let g0d = gi0.dot([x0, y0, z0, w0]);
        let g1d = gi1.dot([x1, y1, z1, w1]);
        let g2d = gi2.dot([x2, y2, z2, w2]);
        let g3d = gi3.dot([x3, y3, z3, w3]);
        let g4d = gi4.dot([x4, y4, z4, w4]);

        let n0 = t04 * g0d;
        let n1 = t14 * g1d;
        let n2 = t24 * g2d;
        let n3 = t34 * g3d;
        let n4 = t44 * g4d;

        // Scaling factor found by numerical optimization
        const SCALE: f32 = 62.77772078955791;
        Sample {
            value: (n0 + n1 + n2 + n3 + n4) * SCALE,
            derivative: {
                let q0 = t02 * t0 * g0d;
                let q1 = t12 * t1 * g1d;
                let q2 = t22 * t2 * g2d;
                let q3 = t32 * t3 * g3d;
                let q4 = t42 * t4 * g4d;

                let dvdx = q4.mul_add(x4, q3.mul_add(x3, q2.mul_add(x2, q1.mul_add(x1, q0 * x0))));
                let dvdy = q4.mul_add(y4, q3.mul_add(y3, q2.mul_add(y2, q1.mul_add(y1, q0 * y0))));
                let dvdz = q4.mul_add(z4, q3.mul_add(z3, q2.mul_add(z2, q1.mul_add(z1, q0 * z0))));
                let dvdw = q4.mul_add(w4, q3.mul_add(w3, q2.mul_add(w2, q1.mul_add(w1, q0 * w0))));

                let g0 = gi0.vector();
                let g1 = gi1.vector();
                let g2 = gi2.vector();
                let g3 = gi3.vector();
                let g4 = gi4.vector();
                let dvdx = dvdx.mul_add(
                    -8.0,
                    t04.mul_add(
                        g0[0],
                        t14.mul_add(g1[0], t24.mul_add(g2[0], t34.mul_add(g3[0], t44 * g4[0]))),
                    ),
                );
                let dvdy = dvdy.mul_add(
                    -8.0,
                    t04.mul_add(
                        g0[1],
                        t14.mul_add(g1[1], t24.mul_add(g2[1], t34.mul_add(g3[1], t44 * g4[1]))),
                    ),
                );
                let dvdz = dvdz.mul_add(
                    -8.0,
                    t04.mul_add(
                        g0[2],
                        t14.mul_add(g1[2], t24.mul_add(g2[2], t34.mul_add(g3[2], t44 * g4[2]))),
                    ),
                );
                let dvdw = dvdw.mul_add(
                    -8.0,
                    t04.mul_add(
                        g0[3],
                        t14.mul_add(g1[3], t24.mul_add(g2[3], t34.mul_add(g3[3], t44 * g4[3]))),
                    ),
                );

                [dvdx * SCALE, dvdy * SCALE, dvdz * SCALE, dvdw * SCALE]
            },
        }
    }
}

impl Default for Simplex4d {
    #[inline]
    fn default() -> Self {
        Simplex4d::new()
    }
}

#[cfg(feature = "rand")]
impl Distribution<Simplex4d> for StandardUniform {
    #[inline]
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Simplex4d {
        Simplex4d::random(rng)
    }
}

/// Uniformly maps i32s to vectors from the origin towards the midpoint of an edge of a hypercube
struct Gradient4d<S: Simd> {
    // Masks guiding dimension selection
    l24: S::mask32s,
    l16: S::mask32s,
    l8: S::mask32s,

    // Signs for the selected dimensions
    sign1: S::mask32s,
    sign2: S::mask32s,
    sign3: S::mask32s,
}

impl<S: Simd> Gradient4d<S> {
    #[inline(always)]
    fn new(seed: i32, [i, j, k, l]: [S::i32s; 4]) -> Self {
        let hash = hash::pcg_4d::<S>(
            [i ^ seed, j ^ seed, k ^ seed, l ^ seed].map(|x| x.bitcast::<S::u32s>()),
        )[0];

        let h = hash & 31;
        Self {
            l24: S::u32s::splat(i.token(), 24).simd_gt(h),
            l16: S::u32s::splat(i.token(), 16).simd_gt(h),
            l8: S::u32s::splat(i.token(), 8).simd_gt(h),

            sign1: S::u32s::splat(i.token(), 0).simd_eq(h & 1),
            sign2: S::u32s::splat(i.token(), 0).simd_eq(h & 2),
            sign3: S::u32s::splat(i.token(), 0).simd_eq(h & 4),
        }
    }

    /// Directly compute the dot product of the gradient vector with a vector
    #[inline(always)]
    fn dot(&self, [x, y, z, t]: [S::f32s; 4]) -> S::f32s {
        let u = self.l24.select(x, y);
        let v = self.l16.select(y, z);
        let w = self.l8.select(z, t);
        self.sign1.select(u, -u) + self.sign2.select(v, -v) + self.sign3.select(w, -w)
    }

    /// Compute the actual gradient vector
    ///
    /// Slower than `dot` and only needed to compute derivatives
    #[inline(always)]
    fn vector(&self) -> [S::f32s; 4] {
        let zero = S::f32s::splat(self.l8.token(), 0.0);
        let one = S::f32s::splat(self.l8.token(), 1.0);
        let neg_one = S::f32s::splat(self.l8.token(), -1.0);

        let gx = self.l24.select(self.sign1.select(one, neg_one), zero);
        let gy = (self.l16 | !self.l24).select(
            self.l24.select(self.sign2, self.sign1).select(one, neg_one),
            zero,
        );
        let gz = (self.l8 | !self.l16).select(
            self.l16.select(self.sign3, self.sign2).select(one, neg_one),
            zero,
        );
        let gt = (!self.l8).select(self.sign3.select(one, neg_one), zero);
        [gx, gy, gz, gt]
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use std::{dbg, println};

    use fearless_simd::{f32x4, i32x4, Fallback};

    use super::*;

    type S = Fallback;
    const SIMD: S = Fallback::new();

    fn check_bounds(min: f32, max: f32) {
        dbg!(min, max);
        assert!(min < -0.75 && min >= -1.0, "min out of range {}", min);
        assert!(max > 0.75 && max <= 1.0, "max out of range: {}", max);
    }

    #[test]
    fn simplex_1d_range() {
        const G: Simplex1d = Simplex1d::new();

        let mut min = f32::INFINITY;
        let mut max = -f32::INFINITY;
        for x in 0..1000 {
            let n = G.sample::<S>([f32x4::splat(SIMD, x as f32 / 10.0)]).value[0];
            min = min.min(n);
            max = max.max(n);
        }
        check_bounds(min, max);
    }

    #[test]
    fn simplex_1d_deriv_sanity() {
        const G: Simplex1d = Simplex1d::new();
        let mut avg_err = 0.0;
        const SEEDS: i32 = 10;
        const POINTS: i32 = 1000;
        for x in 0..POINTS {
            // Offset a bit so we don't check derivative at lattice points, where it's always zero
            let center = x as f32 / 10.0 + 0.1234;
            const H: f32 = 0.01;
            let n0 = G.sample::<S>([f32x4::splat(SIMD, center - H)]).value[0];
            let Sample {
                value: n1,
                derivative: d1,
            } = G.sample::<S>([f32x4::splat(SIMD, center)]);
            let n2 = G.sample::<S>([f32x4::splat(SIMD, center + H)]).value[0];
            let (n1, d1) = (n1[0], d1[0][0]);
            avg_err += ((n2 - (n1 + d1 * H)).abs() + (n0 - (n1 - d1 * H)).abs())
                / (SEEDS * POINTS * 2) as f32;
        }
        assert!(avg_err < 1e-3);
    }

    #[test]
    fn simplex_1d_tiled() {
        const G: Simplex1d = Simplex1d::new();
        // Period 0 matches untiled sample
        for i in -50..50 {
            let x = i as f32 * 0.17;
            let a = G.sample::<S>([f32x4::splat(SIMD, x)]);
            let b = G.sample_tiled::<S>([f32x4::splat(SIMD, x)], [0]);
            assert_eq!(a.value[0], b.value[0]);
            assert_eq!(a.derivative[0][0], b.derivative[0][0]);
        }

        // Exact periodicity across positive and negative shifts
        for period in [1u32, 2, 3, 7, 16] {
            let p = period as f32;
            for i in -20..40 {
                let x = i as f32 * 0.13 + 0.03;
                let base = G.sample_tiled::<S>([f32x4::splat(SIMD, x)], [period]);
                for shift in [-2.0, -1.0, 1.0, 3.0] {
                    let shifted =
                        G.sample_tiled::<S>([f32x4::splat(SIMD, x + shift * p)], [period]);
                    assert!(
                        (base.value[0] - shifted.value[0]).abs() < 1e-5,
                        "value mismatch at x={x}, period={period}, shift={shift}: {} vs {}",
                        base.value[0],
                        shifted.value[0]
                    );
                    assert!(
                        (base.derivative[0][0] - shifted.derivative[0][0]).abs() < 1e-4,
                        "deriv mismatch at x={x}, period={period}, shift={shift}: {} vs {}",
                        base.derivative[0][0],
                        shifted.derivative[0][0]
                    );
                }
            }
        }
    }

    #[test]
    fn simplex_2d_range() {
        const G: Simplex2d = Simplex2d::new();
        let mut min = f32::INFINITY;
        let mut max = -f32::INFINITY;
        for y in 0..10 {
            for x in 0..100 {
                let n = G
                    .sample::<S>([
                        f32x4::splat(SIMD, x as f32 / 10.0),
                        f32x4::splat(SIMD, y as f32 / 10.0),
                    ])
                    .value[0];
                println!("{},{} = {}", x, y, n);
                min = min.min(n);
                max = max.max(n);
            }
        }
        check_bounds(min, max);
    }

    #[test]
    fn simplex_2d_deriv_sanity() {
        const G: Simplex2d = Simplex2d::new();
        let mut avg_err = 0.0;
        const POINTS: i32 = 10;
        for y in 0..POINTS {
            for x in 0..POINTS {
                // Offset a bit so we don't check derivative at lattice points, where it's always zero
                let center_x = x as f32 / 10.0 + 0.1234;
                let center_y = y as f32 / 10.0 + 0.1234;
                const H: f32 = 0.01;
                let Sample {
                    value,
                    derivative: d,
                } = G.sample::<S>([f32x4::splat(SIMD, center_x), f32x4::splat(SIMD, center_y)]);
                let (value, d) = (value[0], [d[0][0], d[1][0]]);
                let left = G
                    .sample::<S>([
                        f32x4::splat(SIMD, center_x - H),
                        f32x4::splat(SIMD, center_y),
                    ])
                    .value[0];
                let right = G
                    .sample::<S>([
                        f32x4::splat(SIMD, center_x + H),
                        f32x4::splat(SIMD, center_y),
                    ])
                    .value[0];
                let down = G
                    .sample::<S>([
                        f32x4::splat(SIMD, center_x),
                        f32x4::splat(SIMD, center_y - H),
                    ])
                    .value[0];
                let up = G
                    .sample::<S>([
                        f32x4::splat(SIMD, center_x),
                        f32x4::splat(SIMD, center_y + H),
                    ])
                    .value[0];
                avg_err += ((left - (value - d[0] * H)).abs()
                    + (right - (value + d[0] * H)).abs()
                    + (down - (value - d[1] * H)).abs()
                    + (up - (value + d[1] * H)).abs())
                    / (POINTS * POINTS * 4) as f32;
            }
        }
        assert!(avg_err < 1e-3);
    }

    #[test]
    fn simplex_2d_tiled() {
        const G: Simplex2d = Simplex2d::new();

        // Period [0, 0] matches untiled sample
        for y in -10..10 {
            for x in -10..10 {
                let px = x as f32 * 0.23 + 0.05;
                let py = y as f32 * 0.23 + 0.05;
                let a = G.sample::<S>([f32x4::splat(SIMD, px), f32x4::splat(SIMD, py)]);
                let b =
                    G.sample_tiled::<S>([f32x4::splat(SIMD, px), f32x4::splat(SIMD, py)], [0, 0]);
                assert_eq!(a.value[0], b.value[0]);
                assert_eq!(a.derivative[0][0], b.derivative[0][0]);
                assert_eq!(a.derivative[1][0], b.derivative[1][0]);
            }
        }

        // Exact periodicity in X, Y, and both X+Y across positive and negative shifts
        for period in [[1, 1], [2, 1], [3, 2], [7, 4], [8, 5]] {
            let [tx, ty] = Simplex2d::tile_size(period);
            for iy in -6..12 {
                for ix in -6..12 {
                    let x = ix as f32 * 0.27 + 0.07;
                    let y = iy as f32 * 0.27 + 0.11;
                    let base =
                        G.sample_tiled::<S>([f32x4::splat(SIMD, x), f32x4::splat(SIMD, y)], period);
                    for (sx, sy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0), (2.0, -1.0)] {
                        let shifted = G.sample_tiled::<S>(
                            [f32x4::splat(SIMD, x + sx * tx), f32x4::splat(SIMD, y + sy * ty)],
                            period,
                        );
                        assert!(
                            (base.value[0] - shifted.value[0]).abs() < 1e-4,
                            "value mismatch at ({x}, {y}) period={period:?} shift=({sx}, {sy}): {} vs {}",
                            base.value[0],
                            shifted.value[0]
                        );
                        assert!(
                            (base.derivative[0][0] - shifted.derivative[0][0]).abs() < 1e-3,
                            "dx mismatch at ({x}, {y}) period={period:?} shift=({sx}, {sy}): {} vs {}",
                            base.derivative[0][0],
                            shifted.derivative[0][0]
                        );
                        assert!(
                            (base.derivative[1][0] - shifted.derivative[1][0]).abs() < 1e-3,
                            "dy mismatch at ({x}, {y}) period={period:?} shift=({sx}, {sy}): {} vs {}",
                            base.derivative[1][0],
                            shifted.derivative[1][0]
                        );
                    }
                }
            }
        }

        // Per-axis optional tiling: X-only and Y-only
        let [tx, ty] = Simplex2d::tile_size([3, 2]);
        for i in -10..10 {
            let x = i as f32 * 0.31 + 0.09;
            let y = i as f32 * 0.19 - 0.13;
            let a = G.sample_tiled::<S>([f32x4::splat(SIMD, x), f32x4::splat(SIMD, y)], [3, 0]);
            let b = G.sample_tiled::<S>(
                [f32x4::splat(SIMD, x + tx), f32x4::splat(SIMD, y)],
                [3, 0],
            );
            assert!((a.value[0] - b.value[0]).abs() < 1e-4);

            let c = G.sample_tiled::<S>([f32x4::splat(SIMD, x), f32x4::splat(SIMD, y)], [0, 2]);
            let d = G.sample_tiled::<S>(
                [f32x4::splat(SIMD, x), f32x4::splat(SIMD, y + ty)],
                [0, 2],
            );
            assert!((c.value[0] - d.value[0]).abs() < 1e-4);
        }
    }

    #[test]
    fn simplex_2d_scale() {
        let h = 3.0_f64.sqrt() / 2.0;
        let eval = |u: f64, v: f64| -> f64 {
            let x = u + 0.5 * v;
            let y = h * v;
            [(x, y), (x - 1.0, y), (x - 0.5, y - h)]
                .into_iter()
                .map(|(dx, dy)| {
                    let r2 = dx * dx + dy * dy;
                    let t = (0.75 - r2).max(0.0);
                    t.powi(4) * r2.sqrt()
                })
                .sum()
        };

        // Unit-circle gradients are rotationally invariant, so all three edges are symmetric;
        // refine from an edge midpoint and the centroid.
        let mut best = 0.0_f64;
        for (mut bu, mut bv) in [(0.5, 0.0), (1.0 / 3.0, 1.0 / 3.0)] {
            let mut local_best = eval(bu, bv);
            let mut step = 0.1;
            for _ in 0..30 {
                let (cu, cv) = (bu, bv);
                for du in -2..=2 {
                    for dv in -2..=2 {
                        let (u, v) = (cu + du as f64 * step, cv + dv as f64 * step);
                        if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
                            let val = eval(u, v);
                            if val > local_best {
                                (local_best, bu, bv) = (val, u, v);
                            }
                        }
                    }
                }
                step *= 0.5;
            }
            best = best.max(local_best);
        }
        approx::assert_abs_diff_eq!(SCALE_2D, (1.0 / best) as f32, epsilon = 1e-6);
    }

    #[test]
    fn simplex_3d_scale() {
        const GRADS: [(f64, f64, f64); 12] = [
            (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0), (1.0, -1.0, 0.0), (-1.0, -1.0, 0.0),
            (1.0, 0.0, 1.0), (-1.0, 0.0, 1.0), (1.0, 0.0, -1.0), (-1.0, 0.0, -1.0),
            (0.0, 1.0, 1.0), (0.0, -1.0, 1.0), (0.0, 1.0, -1.0), (0.0, -1.0, -1.0),
        ];
        const VERTS: [(f64, f64, f64); 4] = [
            (0.0, 0.0, 0.0),
            (-0.5, 0.5, 0.5),
            (0.0, 0.0, 1.0),
            (0.5, 0.5, 0.5),
        ];
        let eval = |w1: f64, w2: f64, w3: f64| -> f64 {
            let x = w1 * VERTS[1].0 + w2 * VERTS[2].0 + w3 * VERTS[3].0;
            let y = w1 * VERTS[1].1 + w2 * VERTS[2].1 + w3 * VERTS[3].1;
            let z = w1 * VERTS[1].2 + w2 * VERTS[2].2 + w3 * VERTS[3].2;
            VERTS
                .into_iter()
                .map(|(vx, vy, vz)| {
                    let (dx, dy, dz) = (x - vx, y - vy, z - vz);
                    let t = (0.5 - dx * dx - dy * dy - dz * dz).max(0.0);
                    let mg = GRADS
                        .into_iter()
                        .map(|(gx, gy, gz)| gx * dx + gy * dy + gz * dz)
                        .fold(f64::NEG_INFINITY, f64::max);
                    t.powi(4) * mg
                })
                .sum()
        };

        const N: usize = 24;
        let (mut best, mut b1, mut b2, mut b3) = (0.0, 0.0, 0.0, 0.0);
        for a in 0..=N {
            for b in 0..=(N - a) {
                for c in 0..=(N - a - b) {
                    let (w1, w2, w3) = (a as f64 / N as f64, b as f64 / N as f64, c as f64 / N as f64);
                    let val = eval(w1, w2, w3);
                    if val > best {
                        (best, b1, b2, b3) = (val, w1, w2, w3);
                    }
                }
            }
        }
        let mut step = 1.0 / N as f64;
        for _ in 0..20 {
            let (c1, c2, c3) = (b1, b2, b3);
            for d1 in -2..=2 {
                for d2 in -2..=2 {
                    for d3 in -2..=2 {
                        let (w1, w2, w3) = (
                            c1 + d1 as f64 * step,
                            c2 + d2 as f64 * step,
                            c3 + d3 as f64 * step,
                        );
                        if w1 >= 0.0 && w2 >= 0.0 && w3 >= 0.0 && w1 + w2 + w3 <= 1.0 {
                            let val = eval(w1, w2, w3);
                            if val > best {
                                (best, b1, b2, b3) = (val, w1, w2, w3);
                            }
                        }
                    }
                }
            }
            step *= 0.4;
        }
        approx::assert_abs_diff_eq!(SCALE_3D, (1.0 / best) as f32, epsilon = 1e-4);
    }

    #[test]
    fn simplex_2d_helpers() {
        assert_eq!(Simplex2d::nearest_square_period(0.0), [1, 1]);
        assert_eq!(Simplex2d::nearest_square_period(-5.0), [1, 1]);
        assert_eq!(Simplex2d::nearest_square_period(7.0), [7, 4]);
        let [w, h] = Simplex2d::tile_size([7, 4]);
        assert!((w - 7.0).abs() < 1e-6);
        assert!((h - 4.0 * 3.0f32.sqrt()).abs() < 1e-5);
    }

    #[test]
    fn gradient_3d_consistency() {
        for k in 0..10 {
            for j in 0..10 {
                for i in 0..10 {
                    let vertex = [
                        i32x4::splat(SIMD, i),
                        i32x4::splat(SIMD, j),
                        i32x4::splat(SIMD, k),
                    ];
                    let g = Gradient3d::<S>::new(0, vertex);
                    let grad = g.vector();
                    assert_eq!(
                        g.dot([
                            f32x4::splat(SIMD, 1.0),
                            f32x4::splat(SIMD, 10.0),
                            f32x4::splat(SIMD, 100.0)
                        ])[0],
                        grad[0][0] + 10.0 * grad[1][0] + 100.0 * grad[2][0]
                    );
                }
            }
        }
    }

    #[test]
    fn simplex_3d_range() {
        const G: Simplex3d = Simplex3d::new();
        let mut min = f32::INFINITY;
        let mut max = -f32::INFINITY;
        for z in 0..10 {
            for y in 0..10 {
                for x in 0..1000 {
                    let n = G
                        .sample::<S>([
                            f32x4::splat(SIMD, x as f32 / 10.0),
                            f32x4::splat(SIMD, y as f32 / 10.0),
                            f32x4::splat(SIMD, z as f32 / 10.0),
                        ])
                        .value[0];
                    min = min.min(n);
                    max = max.max(n);
                }
            }
        }
        check_bounds(min, max);
    }

    #[test]
    fn simplex_3d_deriv_sanity() {
        const G: Simplex3d = Simplex3d::new();
        let mut avg_err = 0.0;
        const POINTS: i32 = 20;
        for z in 0..POINTS {
            for y in 0..POINTS {
                for x in 0..POINTS {
                    // Offset a bit so we don't check derivative at lattice points, where it's always zero
                    let center_x = x as f32 / 3.0 + 0.1234;
                    let center_y = y as f32 / 3.0 + 0.1234;
                    let center_z = z as f32 / 3.0 + 0.1234;
                    const H: f32 = 0.01;
                    let Sample {
                        value,
                        derivative: d,
                    } = G.sample::<S>([
                        f32x4::splat(SIMD, center_x),
                        f32x4::splat(SIMD, center_y),
                        f32x4::splat(SIMD, center_z),
                    ]);
                    let (value, d) = (value[0], [d[0][0], d[1][0], d[2][0]]);
                    let right = G
                        .sample::<S>([
                            f32x4::splat(SIMD, center_x + H),
                            f32x4::splat(SIMD, center_y),
                            f32x4::splat(SIMD, center_z),
                        ])
                        .value[0];
                    let up = G
                        .sample::<S>([
                            f32x4::splat(SIMD, center_x),
                            f32x4::splat(SIMD, center_y + H),
                            f32x4::splat(SIMD, center_z),
                        ])
                        .value[0];
                    let forward = G
                        .sample::<S>([
                            f32x4::splat(SIMD, center_x),
                            f32x4::splat(SIMD, center_y),
                            f32x4::splat(SIMD, center_z + H),
                        ])
                        .value[0];
                    dbg!(value, d, right, up, forward);
                    avg_err += ((right - (value + d[0] * H)).abs()
                        + (up - (value + d[1] * H)).abs()
                        + (forward - (value + d[2] * H)).abs())
                        / (POINTS * POINTS * POINTS * 3) as f32;
                }
            }
        }
        assert!(avg_err < 1e-3);
    }

    #[test]
    fn simplex_3d_tiled() {
        const G: Simplex3d = Simplex3d::new();

        // Period [0, 0, 0] matches untiled sample
        for z in -3..3 {
            for y in -3..3 {
                for x in -3..3 {
                    let pt = [
                        f32x4::splat(SIMD, x as f32 * 0.37 + 0.05),
                        f32x4::splat(SIMD, y as f32 * 0.37 + 0.11),
                        f32x4::splat(SIMD, z as f32 * 0.37 + 0.17),
                    ];
                    let a = G.sample::<S>(pt);
                    let b = G.sample_tiled::<S>(pt, [0, 0, 0]);
                    assert_eq!(a.value[0], b.value[0]);
                    for d in 0..3 {
                        assert_eq!(a.derivative[d][0], b.derivative[d][0]);
                    }
                }
            }
        }

        // Exact periodicity across X, Y, Z and diagonal shifts (positive & negative)
        for period in [[1, 1, 1], [2, 3, 5], [4, 4, 4]] {
            let [tx, ty, tz] = period.map(|p| p as f32);
            for iz in -2..4 {
                for iy in -2..4 {
                    for ix in -2..4 {
                        let x = ix as f32 * 0.31 + 0.07;
                        let y = iy as f32 * 0.31 + 0.13;
                        let z = iz as f32 * 0.31 + 0.19;
                        let base = G.sample_tiled::<S>(
                            [
                                f32x4::splat(SIMD, x),
                                f32x4::splat(SIMD, y),
                                f32x4::splat(SIMD, z),
                            ],
                            period,
                        );
                        for (sx, sy, sz) in [
                            (-1.0, 0.0, 0.0),
                            (1.0, 0.0, 0.0),
                            (0.0, -1.0, 0.0),
                            (0.0, 0.0, 1.0),
                            (1.0, -1.0, 2.0),
                        ] {
                            let shifted = G.sample_tiled::<S>(
                                [
                                    f32x4::splat(SIMD, x + sx * tx),
                                    f32x4::splat(SIMD, y + sy * ty),
                                    f32x4::splat(SIMD, z + sz * tz),
                                ],
                                period,
                            );
                            assert!(
                                (base.value[0] - shifted.value[0]).abs() < 1e-4,
                                "value mismatch at ({x}, {y}, {z}) period={period:?} shift=({sx}, {sy}, {sz}): {} vs {}",
                                base.value[0],
                                shifted.value[0]
                            );
                            for d in 0..3 {
                                assert!(
                                    (base.derivative[d][0] - shifted.derivative[d][0]).abs() < 1e-3,
                                    "d[{d}] mismatch at ({x}, {y}, {z}) period={period:?} shift=({sx}, {sy}, {sz}): {} vs {}",
                                    base.derivative[d][0],
                                    shifted.derivative[d][0]
                                );
                            }
                        }
                    }
                }
            }
        }

        // Mixed periodic/non-periodic: tile X and Y while leaving Z non-periodic
        for i in -6..6 {
            let x = i as f32 * 0.29 + 0.05;
            let y = i as f32 * 0.23 - 0.11;
            let z = i as f32 * 0.41 + 0.03;
            let a = G.sample_tiled::<S>(
                [
                    f32x4::splat(SIMD, x),
                    f32x4::splat(SIMD, y),
                    f32x4::splat(SIMD, z),
                ],
                [3, 4, 0],
            );
            let b = G.sample_tiled::<S>(
                [
                    f32x4::splat(SIMD, x + 3.0),
                    f32x4::splat(SIMD, y - 4.0),
                    f32x4::splat(SIMD, z),
                ],
                [3, 4, 0],
            );
            assert!((a.value[0] - b.value[0]).abs() < 1e-4);
        }
    }

    #[test]
    fn gradient_4d_consistency() {
        for l in 0..10 {
            for k in 0..10 {
                for j in 0..10 {
                    for i in 0..10 {
                        let vertex = [
                            i32x4::splat(SIMD, i),
                            i32x4::splat(SIMD, j),
                            i32x4::splat(SIMD, k),
                            i32x4::splat(SIMD, l),
                        ];
                        let g = Gradient4d::<S>::new(0, vertex);
                        let grad = g.vector();
                        assert_eq!(
                            g.dot([
                                f32x4::splat(SIMD, 1.0),
                                f32x4::splat(SIMD, 10.0),
                                f32x4::splat(SIMD, 100.0),
                                f32x4::splat(SIMD, 1000.0)
                            ])[0],
                            grad[0][0]
                                + 10.0 * grad[1][0]
                                + 100.0 * grad[2][0]
                                + 1000.0 * grad[3][0]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn simplex_4d_range() {
        const G: Simplex4d = Simplex4d::new();
        let mut min = f32::INFINITY;
        let mut max = -f32::INFINITY;
        for w in 0..10 {
            for z in 0..10 {
                for y in 0..10 {
                    for x in 0..100 {
                        let n = G
                            .sample::<S>([
                                f32x4::splat(SIMD, x as f32 / 10.0),
                                f32x4::splat(SIMD, y as f32 / 10.0),
                                f32x4::splat(SIMD, z as f32 / 10.0),
                                f32x4::splat(SIMD, w as f32 / 10.0),
                            ])
                            .value[0];
                        min = min.min(n);
                        max = max.max(n);
                    }
                }
            }
        }
        check_bounds(min, max);
    }

    #[test]
    fn simplex_4d_deriv_sanity() {
        const G: Simplex4d = Simplex4d::new();
        const POINTS: i32 = 10;
        for w in 0..POINTS {
            for z in 0..POINTS {
                for y in 0..POINTS {
                    for x in 0..POINTS {
                        // Offset a bit so we don't check derivative at lattice points, where it's always zero
                        let center_x = x as f32 / 3.0 + 0.1234;
                        let center_y = y as f32 / 3.0 + 0.1234;
                        let center_z = z as f32 / 3.0 + 0.1234;
                        let center_w = w as f32 / 3.0 + 0.1234;
                        println!("({}, {}, {}, {})", center_x, center_y, center_z, center_w);
                        const H: f32 = 0.005;
                        let Sample {
                            value,
                            derivative: d,
                        } = G.sample::<S>([
                            f32x4::splat(SIMD, center_x),
                            f32x4::splat(SIMD, center_y),
                            f32x4::splat(SIMD, center_z),
                            f32x4::splat(SIMD, center_w),
                        ]);
                        let (value, d) = (value[0], [d[0][0], d[1][0], d[2][0], d[3][0]]);
                        let right = G
                            .sample::<S>([
                                f32x4::splat(SIMD, center_x + H),
                                f32x4::splat(SIMD, center_y),
                                f32x4::splat(SIMD, center_z),
                                f32x4::splat(SIMD, center_w),
                            ])
                            .value[0];
                        let up = G
                            .sample::<S>([
                                f32x4::splat(SIMD, center_x),
                                f32x4::splat(SIMD, center_y + H),
                                f32x4::splat(SIMD, center_z),
                                f32x4::splat(SIMD, center_w),
                            ])
                            .value[0];
                        let forward = G
                            .sample::<S>([
                                f32x4::splat(SIMD, center_x),
                                f32x4::splat(SIMD, center_y),
                                f32x4::splat(SIMD, center_z + H),
                                f32x4::splat(SIMD, center_w),
                            ])
                            .value[0];
                        let fourthward = G
                            .sample::<S>([
                                f32x4::splat(SIMD, center_x),
                                f32x4::splat(SIMD, center_y),
                                f32x4::splat(SIMD, center_z),
                                f32x4::splat(SIMD, center_w + H),
                            ])
                            .value[0];
                        let approx = [right, up, forward, fourthward].map(|x| (x - value) / H);
                        println!("analytic = {:+.5?}\nnumeric  = {:+.5?}\n", d, approx);
                        for (a, b) in d.into_iter().zip(approx) {
                            assert!((b - a).abs() < 0.1);
                        }
                    }
                }
            }
        }
    }
}
