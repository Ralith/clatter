use fearless_simd::{ExtractToken, Select, Simd, SimdBase, SimdFloat, SimdInt, SimdMask};

/// A distribution of points across a space
pub trait Grid<const DIMENSION: usize> {
    const VERTICES: usize;

    /// Array containing a `T` per dimension per vertex
    type VertexArray<T>: AsRef<[[T; DIMENSION]]>;

    /// Compute integer coordinates of and vectors to `point` from each vertex in the cell enclosing
    /// `point`
    fn get<S: Simd>(
        &self,
        point: [S::f32s; DIMENSION],
    ) -> (Self::VertexArray<S::i32s>, Self::VertexArray<S::f32s>);
}

/// A regular grid of simplices, the simplest possible polytope in a given dimension
pub struct Simplex;

impl Grid<1> for Simplex {
    const VERTICES: usize = 2;

    type VertexArray<T> = [[T; 1]; 2];

    #[inline(always)]
    fn get<S: Simd>(&self, [x]: [S::f32s; 1]) -> ([[S::i32s; 1]; 2], [[S::f32s; 1]; 2]) {
        let i = x.floor();
        let i0 = i.to_int();
        let i1 = i0 + 1;
        let x0 = x - i;
        let x1 = x0 - 1.0;
        ([[i0], [i1]], [[x0], [x1]])
    }
}

impl Grid<2> for Simplex {
    const VERTICES: usize = 3;

    type VertexArray<T> = [[T; 2]; 3];

    #[inline(always)]
    fn get<S: Simd>(&self, [x, y]: [S::f32s; 2]) -> ([[S::i32s; 2]; 3], [[S::f32s; 2]; 3]) {
        const INV_SQRT_3: f32 = 0.5773502691896257; // 1 / sqrt(3)
        const TWO_INV_SQRT_3: f32 = 1.1547005383792515; // 2 / sqrt(3)
        const HALF_SQRT_3: f32 = 0.8660254037844386; // sqrt(3) / 2

        let simd = x.token();
        // Skew into unit-square coordinates (u, v) of an isotropic axis-aligned equilateral
        // triangle lattice with unit horizontal spacing and row height sqrt(3) / 2.
        let v = y * TWO_INV_SQRT_3;
        let u = y.mul_add(S::f32s::splat(simd, INV_SQRT_3), x);

        let i0_f = u.floor();
        let j0_f = v.floor();
        let i0 = i0_f.to_int::<S::i32s>();
        let j0 = j0_f.to_int::<S::i32s>();

        let fu = u - i0_f;
        let fv = v - j0_f;

        // Lower triangle (fu > fv) uses vertex (i0 + 1, j0); upper uses (i0, j0 + 1).
        let lower = fu.simd_gt(fv);
        let one = S::i32s::splat(simd, 1);
        let zero = S::i32s::splat(simd, 0);
        let i1 = i0 + lower.select(one, zero);
        let j1 = j0 + lower.select(zero, one);
        let i2 = i0 + one;
        let j2 = j0 + one;

        // Unskewed Euclidean displacement vectors from each vertex to `point`.
        let dx0 = fv.mul_add(S::f32s::splat(simd, -0.5), fu);
        let dy0 = fv * HALF_SQRT_3;
        let dx1 = dx0 + lower.select(S::f32s::splat(simd, -1.0), S::f32s::splat(simd, 0.5));
        let dy1 = lower.select(dy0, dy0 - HALF_SQRT_3);
        let dx2 = dx0 - 0.5;
        let dy2 = dy0 - HALF_SQRT_3;

        // Convert skewed indices (i, j) to rectangular indices (rx, ry) = (i - (j >> 1), j).
        // Shifting x by px shifts rx by px (ry unchanged); shifting y by py * sqrt(3) shifts ry
        // by 2 * py while leaving rx unchanged, decoupling X and Y wrapping.
        let rx0 = i0 - (j0 >> 1);
        let rx1 = i1 - (j1 >> 1);
        let rx2 = i2 - (j2 >> 1);

        (
            [[rx0, j0], [rx1, j1], [rx2, j2]],
            [[dx0, dy0], [dx1, dy1], [dx2, dy2]],
        )
    }
}

impl Grid<3> for Simplex {
    const VERTICES: usize = 4;

    type VertexArray<T> = [[T; 3]; 4];

    #[inline(always)]
    fn get<S: Simd>(&self, [x, y, z]: [S::f32s; 3]) -> ([[S::i32s; 3]; 4], [[S::f32s; 3]; 4]) {
        let simd = x.token();
        // Transform into skewed coordinates (u, v, w) of the axis-aligned BCC tetrahedral lattice
        // (psrdnoise3's M transform): u = y + z, v = x + z, w = x + y.
        let u = y + z;
        let v = x + z;
        let w = x + y;

        let iu_f = u.floor();
        let iv_f = v.floor();
        let iw_f = w.floor();
        let iu = iu_f.to_int::<S::i32s>();
        let iv = iv_f.to_int::<S::i32s>();
        let iw = iw_f.to_int::<S::i32s>();

        let fu = u - iu_f;
        let fv = v - iv_f;
        let fw = w - iw_f;

        let u_ge_v = fu.simd_ge(fv);
        let v_ge_w = fv.simd_ge(fw);
        let u_ge_w = fu.simd_ge(fw);

        // Masks selecting which axes step by 1 at vertex 1 (largest) and vertex 2 (two largest).
        let step1_u = u_ge_v & u_ge_w;
        let step1_v = !u_ge_v & v_ge_w;
        let step1_w = !u_ge_w & !v_ge_w;

        let step2_u = u_ge_v | u_ge_w;
        let step2_v = !u_ge_v | v_ge_w;
        let step2_w = !(u_ge_w & v_ge_w);

        // Doubled Euclidean integer lattice coordinates 2 * (x, y, z) = (-u+v+w, u-v+w, u+v-w).
        // Shifting an axis by integer period `p` shifts its doubled coordinate by `2 * p` while
        // leaving the other two axes unchanged and preserving BCC parity.
        let x2_0 = (iv + iw) - iu;
        let y2_0 = (iu + iw) - iv;
        let z2_0 = (iu + iv) - iw;

        let one = S::i32s::splat(simd, 1);
        let neg_one = S::i32s::splat(simd, -1);
        let zero = S::i32s::splat(simd, 0);
        let two = S::i32s::splat(simd, 2);

        let x2_1 = x2_0 + step1_u.select(neg_one, one);
        let y2_1 = y2_0 + step1_v.select(neg_one, one);
        let z2_1 = z2_0 + step1_w.select(neg_one, one);

        let x2_2 = x2_0 + step2_u.select(zero, two);
        let y2_2 = y2_0 + step2_v.select(zero, two);
        let z2_2 = z2_0 + step2_w.select(zero, two);

        let x2_3 = x2_0 + one;
        let y2_3 = y2_0 + one;
        let z2_3 = z2_0 + one;

        // Unskewed Euclidean displacement vectors from each vertex to `point`.
        let s = (fu + fv + fw) * 0.5;
        let dx0 = s - fu;
        let dy0 = s - fv;
        let dz0 = s - fw;

        let half = S::f32s::splat(simd, 0.5);
        let neg_half = S::f32s::splat(simd, -0.5);
        let dx1 = dx0 + step1_u.select(half, neg_half);
        let dy1 = dy0 + step1_v.select(half, neg_half);
        let dz1 = dz0 + step1_w.select(half, neg_half);

        let dx2 = step2_u.select(dx0, dx0 - 1.0);
        let dy2 = step2_v.select(dy0, dy0 - 1.0);
        let dz2 = step2_w.select(dz0, dz0 - 1.0);

        let dx3 = dx0 - 0.5;
        let dy3 = dy0 - 0.5;
        let dz3 = dz0 - 0.5;

        (
            [
                [x2_0, y2_0, z2_0],
                [x2_1, y2_1, z2_1],
                [x2_2, y2_2, z2_2],
                [x2_3, y2_3, z2_3],
            ],
            [
                [dx0, dy0, dz0],
                [dx1, dy1, dz1],
                [dx2, dy2, dz2],
                [dx3, dy3, dz3],
            ],
        )
    }
}

impl Grid<4> for Simplex {
    const VERTICES: usize = 5;

    type VertexArray<T> = [[T; 4]; 5];

    #[inline(always)]
    fn get<S: Simd>(&self, [x, y, z, w]: [S::f32s; 4]) -> ([[S::i32s; 4]; 5], [[S::f32s; 4]; 5]) {
        let skew = skew_factor(4);
        let unskew = -unskew_factor(4);

        let s = (x + y + z + w) * skew;

        let ips = (x + s).floor();
        let jps = (y + s).floor();
        let kps = (z + s).floor();
        let lps = (w + s).floor();

        let i = ips.to_int::<S::i32s>();
        let j = jps.to_int::<S::i32s>();
        let k = kps.to_int::<S::i32s>();
        let l = lps.to_int::<S::i32s>();

        let t = (i + j + k + l).to_float::<S::f32s>() * unskew;
        let x0 = x - (ips - t);
        let y0 = y - (jps - t);
        let z0 = z - (kps - t);
        let w0 = w - (lps - t);

        let mut rank_x = S::i32s::splat(x.token(), 0);
        let mut rank_y = S::i32s::splat(x.token(), 0);
        let mut rank_z = S::i32s::splat(x.token(), 0);
        let mut rank_w = S::i32s::splat(x.token(), 0);

        let _1 = S::i32s::splat(x.token(), 1);
        let _0 = S::i32s::splat(x.token(), 0);
        let cond = x0.simd_gt(y0);
        rank_x += cond.select(_1, _0);
        rank_y += cond.select(_0, _1);
        let cond = x0.simd_gt(z0);
        rank_x += cond.select(_1, _0);
        rank_z += cond.select(_0, _1);
        let cond = x0.simd_gt(w0);
        rank_x += cond.select(_1, _0);
        rank_w += cond.select(_0, _1);
        let cond = y0.simd_gt(z0);
        rank_y += cond.select(_1, _0);
        rank_z += cond.select(_0, _1);
        let cond = y0.simd_gt(w0);
        rank_y += cond.select(_1, _0);
        rank_w += cond.select(_0, _1);
        let cond = z0.simd_gt(w0);
        rank_z += cond.select(_1, _0);
        rank_w += cond.select(_0, _1);

        let w = x.token();
        let _2 = S::i32s::splat(w, 2);
        let i1 = (rank_x.simd_gt(_2)).to_vector();
        let j1 = (rank_y.simd_gt(_2)).to_vector();
        let k1 = (rank_z.simd_gt(_2)).to_vector();
        let l1 = (rank_w.simd_gt(_2)).to_vector();

        let i2 = (rank_x.simd_gt(_1)).to_vector();
        let j2 = (rank_y.simd_gt(_1)).to_vector();
        let k2 = (rank_z.simd_gt(_1)).to_vector();
        let l2 = (rank_w.simd_gt(_1)).to_vector();

        let i3 = (rank_x.simd_gt(_0)).to_vector();
        let j3 = (rank_y.simd_gt(_0)).to_vector();
        let k3 = (rank_z.simd_gt(_0)).to_vector();
        let l3 = (rank_w.simd_gt(_0)).to_vector();

        let x1 = x0 + i1.to_float::<S::f32s>() + unskew;
        let y1 = y0 + j1.to_float::<S::f32s>() + unskew;
        let z1 = z0 + k1.to_float::<S::f32s>() + unskew;
        let w1 = w0 + l1.to_float::<S::f32s>() + unskew;
        let x2 = x0 + i2.to_float::<S::f32s>() + (2.0 * unskew);
        let y2 = y0 + j2.to_float::<S::f32s>() + (2.0 * unskew);
        let z2 = z0 + k2.to_float::<S::f32s>() + (2.0 * unskew);
        let w2 = w0 + l2.to_float::<S::f32s>() + (2.0 * unskew);
        let x3 = x0 + i3.to_float::<S::f32s>() + (3.0 * unskew);
        let y3 = y0 + j3.to_float::<S::f32s>() + (3.0 * unskew);
        let z3 = z0 + k3.to_float::<S::f32s>() + (3.0 * unskew);
        let w3 = w0 + l3.to_float::<S::f32s>() + (3.0 * unskew);
        let x4 = x0 + (4.0 * unskew - 1.0);
        let y4 = y0 + (4.0 * unskew - 1.0);
        let z4 = z0 + (4.0 * unskew - 1.0);
        let w4 = w0 + (4.0 * unskew - 1.0);

        (
            [
                [i, j, k, l],
                [i - i1, j - j1, k - k1, l - l1],
                [i - i2, j - j2, k - k2, l - l2],
                [i - i3, j - j3, k - k3, l - l3],
                [i, j, k, l].map(|x| x + _1),
            ],
            [
                [x0, y0, z0, w0],
                [x1, y1, z1, w1],
                [x2, y2, z2, w2],
                [x3, y3, z3, w3],
                [x4, y4, z4, w4],
            ],
        )
    }
}

/// Wrap integer lattice coordinates into `[0, period)` using Euclidean modulo.
///
/// A `period` of `0` disables wrapping and returns `v` unchanged.
#[inline(always)]
pub fn wrap_period<S: Simd>(v: S::i32s, period: u32) -> S::i32s {
    if period == 0 {
        return v;
    }
    let simd = v.token();
    if period.is_power_of_two() {
        return v & S::i32s::splat(simd, (period - 1) as i32);
    }
    let p_i = S::i32s::splat(simd, period as i32);
    let inv_p = S::f32s::splat(simd, 1.0 / period as f32);
    let q = (v.to_float::<S::f32s>() * inv_p)
        .floor()
        .to_int::<S::i32s>();
    let r = v - q * p_i;
    // Correct any 1-ULP rounding error from `v * inv_p` near multiples of `period`.
    let r = r.simd_ge(p_i).select(r - p_i, r);
    r.simd_lt(S::i32s::splat(simd, 0)).select(r + p_i, r)
}

/// Wrap `base + delta` into `[0, period)` where `base` is already in `[0, period)` and
/// `0 <= delta <= period` (e.g. a simplex vertex offset from vertex 0).
#[inline(always)]
pub fn wrap_step_pos<S: Simd>(base: S::i32s, delta: S::i32s, period: u32) -> S::i32s {
    let v = base + delta;
    if period == 0 {
        return v;
    }
    let simd = v.token();
    if period.is_power_of_two() {
        return v & S::i32s::splat(simd, (period - 1) as i32);
    }
    let p_i = S::i32s::splat(simd, period as i32);
    v.simd_ge(p_i).select(v - p_i, v)
}

/// Wrap `base + delta` into `[0, period)` where `base` is already in `[0, period)` and
/// `-period <= delta <= period` (e.g. a signed simplex vertex offset from vertex 0).
#[inline(always)]
pub fn wrap_step_signed<S: Simd>(base: S::i32s, delta: S::i32s, period: u32) -> S::i32s {
    let v = base + delta;
    if period == 0 {
        return v;
    }
    let simd = v.token();
    if period.is_power_of_two() {
        return v & S::i32s::splat(simd, (period - 1) as i32);
    }
    let p_i = S::i32s::splat(simd, period as i32);
    let v = v.simd_ge(p_i).select(v - p_i, v);
    v.simd_lt(S::i32s::splat(simd, 0)).select(v + p_i, v)
}

#[inline(always)]
pub fn skew_factor(dimension: usize) -> f32 {
    (((dimension + 1) as f32).sqrt() - 1.0) / dimension as f32
}

#[inline(always)]
pub fn unskew_factor(dimension: usize) -> f32 {
    ((1.0 / ((dimension + 1) as f32).sqrt()) - 1.0) / dimension as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    use approx::*;

    #[test]
    fn skew_factors() {
        assert_abs_diff_eq!(skew_factor(2), (3.0f32.sqrt() - 1.0) / 2.0);
        assert_abs_diff_eq!(skew_factor(3), 1.0 / 3.0);
        assert_abs_diff_eq!(skew_factor(4), (5.0f32.sqrt() - 1.0) / 4.0);

        assert_abs_diff_eq!(unskew_factor(2), -(3.0 - 3.0f32.sqrt()) / 6.0);
        assert_abs_diff_eq!(unskew_factor(3), -1.0 / 6.0);
        assert_abs_diff_eq!(unskew_factor(4), -(5.0 - 5.0f32.sqrt()) / 20.0);
    }

    #[test]
    fn wrap_period_exact() {
        use fearless_simd::{i32x4, Fallback};

        let simd = Fallback::new();
        for period in [0u32, 1, 2, 3, 4, 7, 16, 49, 100] {
            for v in -250..=250 {
                let got = wrap_period::<Fallback>(i32x4::splat(simd, v), period)[0];
                let expected = if period == 0 {
                    v
                } else {
                    v.rem_euclid(period as i32)
                };
                assert_eq!(got, expected, "v={v}, period={period}");
            }
        }
    }
}
