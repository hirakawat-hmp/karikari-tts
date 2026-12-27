//! Shared CPU kernels for training and teacher inference: one matrix product and a vectorizable `exp`.
//!
//! The loops are plain Rust over fixed-size arrays, which the compiler turns into SIMD. On x86-64 they are
//! compiled again for AVX2 and AVX-512 and picked at run time, because the default target only has SSE2.

/// Inner dimension handled at a time, so that a panel stays in the L1/L2 cache.
const KC: usize = 256;

/// How a matrix is laid out in its slice.
#[derive(Clone, Copy)]
pub enum Layout {
    /// `m[row * columns + column]`
    Rows,
    /// `m[column * rows + row]`
    Columns,
}

/// Compiles `$inner::<FMA, LANES>` for the widest registers there are, and makes `$name` pick at run time.
macro_rules! widest {
    ($(#[$doc:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) => $inner:ident) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name($($arg: $ty),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw,avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                fn avx512($($arg: $ty),*) {
                    $inner::<true, 16>($($arg),*)
                }
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                fn avx2($($arg: $ty),*) {
                    $inner::<true, 8>($($arg),*)
                }
                if is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512vl")
                    && is_x86_feature_detected!("avx512dq")
                    && is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("fma")
                {
                    // SAFETY: the features were just detected.
                    return unsafe { avx512($($arg),*) };
                }
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    // SAFETY: the features were just detected.
                    return unsafe { avx2($($arg),*) };
                }
            }
            $inner::<{ cfg!(target_arch = "aarch64") }, 4>($($arg),*)
        }
    };
}

/// `a * b + c`, fused only where the CPU has the instruction.
#[inline(always)]
pub fn mul_add<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

/// `acc[r][j]` is the product of row `r` of a packed left strip and column `j` of a packed panel.
#[inline(always)]
fn kernel<const FMA: bool, const MR: usize, const NR: usize>(
    left: &[f32],
    panel: &[f32],
    acc: &mut [[f32; NR]; MR],
) {
    // Local copies keep the sums in registers, and so does writing the rows out: the compiler leaves a
    // loop over them as a loop, with the sums in memory, which is three times slower.
    let mut sums = [[0.0f32; NR]; MR];
    for (left, right) in left.as_chunks::<MR>().0.iter().zip(panel.as_chunks::<NR>().0) {
        macro_rules! rows {
            ($($r:literal)*) => {$(
                if $r < MR {
                    let x = left[$r];
                    for (sum, &y) in sums[$r].iter_mut().zip(right) {
                        *sum = mul_add::<FMA>(x, y, *sum);
                    }
                }
            )*};
        }
        rows!(0 1 2 3 4 5 6 7 8 9 10 11);
    }
    *acc = sums;
}

/// [`gemm_add`] in tiles of `MR` rows and `NR` columns, as many sums as the registers hold.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn gemm_tiled<const FMA: bool, const MR: usize, const NR: usize>(
    a: &[f32],
    a_layout: Layout,
    b: &[f32],
    b_layout: Layout,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    const { assert!(MR <= 12) };
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    assert_eq!(out.len(), m * n);
    let mut packed_a = vec![0.0f32; m.next_multiple_of(MR) * KC.min(k)];
    let mut panel = vec![0.0f32; NR * KC.min(k)];
    for p0 in (0..k).step_by(KC) {
        let depth = KC.min(k - p0);
        for (r0, strip) in (0..m).step_by(MR).zip(packed_a.chunks_exact_mut(MR * depth)) {
            let rows = MR.min(m - r0);
            for (p, line) in (p0..p0 + depth).zip(strip.as_chunks_mut::<MR>().0) {
                match a_layout {
                    Layout::Rows => {
                        for (r, v) in line[..rows].iter_mut().enumerate() {
                            *v = a[(r0 + r) * k + p];
                        }
                    }
                    Layout::Columns => {
                        let at = p * m + r0;
                        line[..rows].copy_from_slice(&a[at..at + rows]);
                    }
                }
                line[rows..].fill(0.0);
            }
        }
        for c0 in (0..n).step_by(NR) {
            let columns = NR.min(n - c0);
            for (p, line) in (p0..p0 + depth).zip(panel.as_chunks_mut::<NR>().0) {
                match b_layout {
                    Layout::Rows => {
                        let at = p * n + c0;
                        line[..columns].copy_from_slice(&b[at..at + columns]);
                    }
                    Layout::Columns => {
                        for (c, v) in line[..columns].iter_mut().enumerate() {
                            *v = b[(c0 + c) * k + p];
                        }
                    }
                }
                line[columns..].fill(0.0);
            }
            let panel = &panel[..NR * depth];
            for (r0, strip) in (0..m).step_by(MR).zip(packed_a.chunks_exact(MR * depth)) {
                let mut acc = [[0.0f32; NR]; MR];
                kernel::<FMA, MR, NR>(strip, panel, &mut acc);
                for (r, sums) in (r0..m).zip(&acc) {
                    let at = r * n + c0;
                    for (o, s) in out[at..at + columns].iter_mut().zip(sums) {
                        *o += s;
                    }
                }
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn gemm_inner<const FMA: bool, const LANES: usize>(
    a: &[f32],
    a_layout: Layout,
    b: &[f32],
    b_layout: Layout,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    let gemm = match LANES {
        16 => gemm_tiled::<FMA, 12, 32>,
        8 => gemm_tiled::<FMA, 6, 16>,
        // Registers of 4 lanes: 32 on AArch64, 16 elsewhere.
        _ if cfg!(target_arch = "aarch64") => gemm_tiled::<FMA, 8, 12>,
        _ => gemm_tiled::<FMA, 4, 8>,
    };
    gemm(a, a_layout, b, b_layout, m, k, n, out);
}

widest! {
    /// `out[m, n] += a[m, k] * b[k, n]`, with `out` by rows.
    pub fn gemm_add(
        a: &[f32], a_layout: Layout, b: &[f32], b_layout: Layout,
        m: usize, k: usize, n: usize, out: &mut [f32],
    ) => gemm_inner
}

/// `exp(x)` to about 2e-7 relative error, without a call or a branch, so that loops over it vectorize.
#[inline(always)]
pub fn exp<const FMA: bool>(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    // The nearest integer to x / ln 2, from the low bits after adding 1.5 * 2^23.
    let shifted = mul_add::<FMA>(x, core::f32::consts::LOG2_E, 12_582_912.0);
    let n = shifted - 12_582_912.0;
    let r = mul_add::<FMA>(n, -0.693_145_75, x);
    let r = mul_add::<FMA>(n, -1.428_606_8e-6, r);
    let p = mul_add::<FMA>(r, 1.388_889e-3, 8.333_333e-3);
    let p = mul_add::<FMA>(p, r, 4.166_666_8e-2);
    let p = mul_add::<FMA>(p, r, 1.666_666_7e-1);
    let p = mul_add::<FMA>(p, r, 0.5);
    let p = mul_add::<FMA>(p, r, 1.0);
    let p = mul_add::<FMA>(p, r, 1.0);
    p * f32::from_bits((shifted.to_bits() << 23).wrapping_add(127 << 23))
}

#[inline(always)]
pub fn sigmoid<const FMA: bool>(x: f32) -> f32 {
    1.0 / (1.0 + exp::<FMA>(-x))
}

#[inline(always)]
fn silu_inner<const FMA: bool, const LANES: usize>(x: &[f32], out: &mut [f32]) {
    for (o, &v) in out.iter_mut().zip(x) {
        *o = v * sigmoid::<FMA>(v);
    }
}

widest! {
    /// `out = x * sigmoid(x)`
    pub fn silu(x: &[f32], out: &mut [f32]) => silu_inner
}

#[inline(always)]
fn silu_backward_inner<const FMA: bool, const LANES: usize>(
    x: &[f32],
    grad_out: &[f32],
    grad_x: &mut [f32],
) {
    for ((g, &v), &go) in grad_x.iter_mut().zip(x).zip(grad_out) {
        let s = sigmoid::<FMA>(v);
        *g = go * s * (1.0 + v * (1.0 - s));
    }
}

widest! {
    /// The gradient of [`silu`] with respect to `x`.
    pub fn silu_backward(x: &[f32], grad_out: &[f32], grad_x: &mut [f32]) => silu_backward_inner
}

#[inline(always)]
pub fn gate_inner<const FMA: bool, const LANES: usize>(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    for (((o, &x), &w), &b) in out.iter_mut().zip(x).zip(w).zip(b) {
        *o = sigmoid::<FMA>(w * x + b);
    }
}

/// `out[c] = exp(rate[c] * r[c])`
#[inline(always)]
pub fn decay_inner<const FMA: bool, const LANES: usize>(rate: &[f32], r: &[f32], out: &mut [f32]) {
    for ((o, &rate), &r) in out.iter_mut().zip(rate).zip(r) {
        *o = exp::<FMA>(rate * r);
    }
}

#[inline(always)]
fn add_inner<const FMA: bool, const LANES: usize>(to: &mut [f32], x: &[f32]) {
    for (t, x) in to.iter_mut().zip(x) {
        *t += x;
    }
}

widest! {
    /// `to += x`
    pub fn add(to: &mut [f32], x: &[f32]) => add_inner
}

#[inline(always)]
fn halves_inner<const FMA: bool, const LANES: usize>(x: &[u16], out: &mut [f32]) {
    for (o, &h) in out.iter_mut().zip(x) {
        // Exponent and fraction in their places, which is 2^-112 times the value, subnormal or not.
        let size = f32::from_bits((h as u32 & 0x7FFF) << 13) * f32::from_bits((127 + 112) << 23);
        *o = f32::from_bits(size.to_bits() | (h as u32 & 0x8000) << 16);
    }
}

widest! {
    /// Finite half-precision numbers as `f32`.
    pub fn halves(x: &[u16], out: &mut [f32]) => halves_inner
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(count: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..count)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }

    fn transposed(x: &[f32], rows: usize, columns: usize) -> Vec<f32> {
        (0..columns).flat_map(|c| (0..rows).map(move |r| x[r * columns + c])).collect()
    }

    #[test]
    fn gemm_matches_the_plain_product_in_every_layout_and_at_the_edges() {
        for (m, k, n) in [(1, 1, 1), (7, 5, 33), (6, 300, 32), (13, 257, 65), (4, 3, 31), (0, 4, 4)]
        {
            let (a, b) = (numbers(m * k, 1), numbers(k * n, 2));
            let (at, bt) = (transposed(&a, m, k), transposed(&b, k, n));
            let mut plain = vec![0.5f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    plain[i * n + j] += (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum::<f32>();
                }
            }
            for (a, la) in [(&a, Layout::Rows), (&at, Layout::Columns)] {
                for (b, lb) in [(&b, Layout::Rows), (&bt, Layout::Columns)] {
                    let mut out = vec![0.5f32; m * n];
                    gemm_add(a, la, b, lb, m, k, n, &mut out);
                    for (x, y) in out.iter().zip(&plain) {
                        assert!((x - y).abs() < 1e-4, "{m}x{k}x{n}: {x} != {y}");
                    }
                }
            }
        }
    }

    #[test]
    fn halves_match_the_scalar_conversion() {
        let finite: Vec<u16> = (0..=u16::MAX).filter(|h| h & 0x7C00 != 0x7C00).collect();
        let mut out = vec![0.0f32; finite.len()];
        halves(&finite, &mut out);
        for (h, v) in finite.iter().zip(&out) {
            assert_eq!(v.to_bits(), crate::safetensors::f16_to_f32(*h).to_bits(), "{h:#06x}");
        }
    }

    #[test]
    fn exp_is_close_to_the_library() {
        for i in -8700..8800 {
            let x = i as f32 * 0.01;
            let (own, library) = (exp::<false>(x), x.exp());
            assert!((own - library).abs() <= library * 1e-6, "exp({x}) = {own}, not {library}");
        }
    }
}
