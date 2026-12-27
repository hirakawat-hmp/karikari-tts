//! Forward-only `f32` layers, for running the teacher over a whole corpus.
//!
//! The weights are packed into panels once, when the model loads. The loops are plain Rust over fixed-size arrays,
//! which the compiler turns into SIMD, and every one of them is inlined into the caller, which is compiled for each
//! [`Isa`]. A value of a product is one sum, added up in order, so that every CPU with fused multiply-add gives the
//! same bits whatever the width of its vectors.
//!
//! `W` is the columns of a panel and `R` the rows of a tile, so that a tile's sums stay in the registers.

use crate::simd::{exp, mul_add};

/// Rows that go through a layer at once, so that what lies between two layers stays in the cache.
pub const CHUNK: usize = 96;
/// Terms added to a tile's sums before the next tile's turn, so that a panel's share stays in the L1 cache.
const DEPTH: usize = 192;
/// Lanes of the sums over a row, the same for every [`Isa`].
const LANES: usize = 16;

/// The instructions that the forward pass is compiled for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    Avx512,
    Avx2,
    /// What the target always has.
    Base,
}

impl Isa {
    /// Those that this CPU has, the fastest first.
    pub fn available() -> Vec<Self> {
        let mut all = Vec::new();
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512dq")
                && is_x86_feature_detected!("avx512bw")
            {
                all.push(Self::Avx512);
            }
            all.push(Self::Avx2);
        }
        all.push(Self::Base);
        all
    }

    /// Columns of a panel.
    pub const fn width(self) -> usize {
        match self {
            Self::Avx512 => 32,
            Self::Avx2 | Self::Base => 16,
        }
    }
}

/// The left side of a product: the value of row `r` and column `c` is at `r * row + c * column`.
#[derive(Clone, Copy)]
struct Left<'a> {
    x: &'a [f32],
    rows: usize,
    row: usize,
    column: usize,
}

/// `out[N, W] += x[N, depth] * panel[depth, W]`
///
/// # Safety
/// `x` has `N` rows and as many columns as `panel` has lines. With `FMA`, x86-64 has AVX-512 for a `W` of 32 and AVX2
/// and FMA for 16.
#[inline(always)]
unsafe fn tile<const FMA: bool, const N: usize, const W: usize>(
    x: *const f32,
    (row, column): (usize, usize),
    panel: &[[f32; W]],
    out: &mut [[f32; W]; N],
) {
    /// The sums as vectors: with this many, the compiler does not keep arrays in registers by itself.
    #[cfg(target_arch = "x86_64")]
    macro_rules! vectors {
        ($features:literal, $lanes:literal, $zero:ident, $load:ident, $store:ident, $splat:ident, $madd:ident) => {{
            #[target_feature(enable = $features)]
            #[inline]
            unsafe fn run<const N: usize>(
                x: *const f32,
                (row, column): (usize, usize),
                mut panel: *const f32,
                depth: usize,
                out: *mut f32,
            ) {
                // SAFETY: the caller's; `out` has N times, and `panel` `depth` times, two vectors.
                unsafe {
                    let mut sums = [[$zero(); 2]; N];
                    for (r, sums) in sums.iter_mut().enumerate() {
                        let out = out.add(2 * $lanes * r);
                        *sums = [$load(out), $load(out.add($lanes))];
                    }
                    for c in 0..depth {
                        let line = [$load(panel), $load(panel.add($lanes))];
                        panel = panel.add(2 * $lanes);
                        for (r, sums) in sums.iter_mut().enumerate() {
                            let v = $splat(*x.add(r * row + c * column));
                            sums[0] = $madd(v, line[0], sums[0]);
                            sums[1] = $madd(v, line[1], sums[1]);
                        }
                    }
                    for (r, sums) in sums.iter().enumerate() {
                        let out = out.add(2 * $lanes * r);
                        $store(out, sums[0]);
                        $store(out.add($lanes), sums[1]);
                    }
                }
            }
            // SAFETY: the caller's.
            return unsafe {
                run::<N>(
                    x,
                    (row, column),
                    panel.as_ptr().cast(),
                    panel.len(),
                    out.as_mut_ptr().cast(),
                )
            };
        }};
    }
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::*;
        if FMA && W == 32 {
            vectors!(
                "avx512f",
                16,
                _mm512_setzero_ps,
                _mm512_loadu_ps,
                _mm512_storeu_ps,
                _mm512_set1_ps,
                _mm512_fmadd_ps
            );
        }
        if FMA && W == 16 {
            vectors!(
                "avx2,fma",
                8,
                _mm256_setzero_ps,
                _mm256_loadu_ps,
                _mm256_storeu_ps,
                _mm256_set1_ps,
                _mm256_fmadd_ps
            );
        }
    }
    let mut sums = *out;
    for (c, line) in panel.iter().enumerate() {
        for (r, sums) in sums.iter_mut().enumerate() {
            // SAFETY: the caller's.
            let v = unsafe { *x.add(r * row + c * column) };
            for (sum, w) in sums.iter_mut().zip(line) {
                *sum = mul_add::<FMA>(v, *w, *sum);
            }
        }
    }
    *out = sums;
}

/// `y[r * stride + c] += left[r, depth] * panel[depth, c]` for the `columns` first columns of the panel.
#[inline(always)]
fn add_product<const FMA: bool, const W: usize, const R: usize>(
    left: Left,
    panel: &[[f32; W]],
    y: &mut [f32],
    stride: usize,
    columns: usize,
) {
    let Left { x, rows, row, column } = left;
    if rows == 0 || panel.is_empty() {
        return;
    }
    assert!((rows - 1) * row + (panel.len() - 1) * column < x.len());
    let mut r = 0;
    while r < rows {
        macro_rules! tiles {
            ($n:expr) => {{
                let mut sums = [[0.0f32; W]; $n];
                for (sums, y) in sums.iter_mut().zip(y[r * stride..].chunks(stride)) {
                    sums[..columns].copy_from_slice(&y[..columns]);
                }
                // SAFETY: rows r..r + $n are among the rows whose last value is checked above to be in `x`.
                unsafe {
                    tile::<FMA, $n, W>(x.as_ptr().add(r * row), (row, column), panel, &mut sums)
                };
                for (sums, y) in sums.iter().zip(y[r * stride..].chunks_mut(stride)) {
                    y[..columns].copy_from_slice(&sums[..columns]);
                }
                r += $n;
            }};
        }
        match rows - r {
            n if n >= R => tiles!(R),
            6.. => tiles!(6),
            2.. => tiles!(2),
            _ => tiles!(1),
        }
    }
}

/// A matrix product with a bias, `y = x * weight^T + bias`.
pub struct Linear {
    pub inputs: usize,
    pub outputs: usize,
    width: usize,
    /// `[panel][inputs][width]`, with zeros past the last output.
    panels: Vec<f32>,
    bias: Vec<f32>,
}

impl Linear {
    /// `weight(output, input)` gives the weights.
    pub fn new(
        isa: Isa,
        inputs: usize,
        bias: Vec<f32>,
        weight: impl Fn(usize, usize) -> f32,
    ) -> Self {
        let (width, outputs) = (isa.width(), bias.len());
        let mut panels = vec![0.0; outputs.next_multiple_of(width) * inputs];
        for (p, panel) in panels.chunks_exact_mut(width * inputs).enumerate() {
            for (i, line) in panel.chunks_exact_mut(width).enumerate() {
                for (o, w) in (p * width..outputs).zip(line) {
                    *w = weight(o, i);
                }
            }
        }
        Self { inputs, outputs, width, panels, bias }
    }

    /// `y[rows, outputs]` from rows of `x` that start `stride` apart.
    #[inline(always)]
    pub fn apply<const FMA: bool, const W: usize, const R: usize>(
        &self,
        x: &[f32],
        stride: usize,
        y: &mut [f32],
    ) {
        assert_eq!(self.width, W);
        let rows = y.len() / self.outputs;
        y.chunks_exact_mut(self.outputs).for_each(|y| y.copy_from_slice(&self.bias));
        if rows == 0 {
            return;
        }
        assert!((rows - 1) * stride + self.inputs <= x.len());
        for from in (0..self.inputs).step_by(DEPTH) {
            let left = Left { x: &x[from..], rows, row: stride, column: 1 };
            let to = self.inputs.min(from + DEPTH);
            for (p, panel) in self.panels.chunks_exact(W * self.inputs).enumerate() {
                let panel = &panel.as_chunks::<W>().0[from..to];
                let first = p * W;
                let columns = W.min(self.outputs - first);
                add_product::<FMA, W, R>(left, panel, &mut y[first..], self.outputs, columns);
            }
        }
    }
}

pub struct Norm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Norm {
    /// Each row of `x`, as many values wide as the weight, normalized into `y`.
    #[inline(always)]
    pub fn apply<const FMA: bool>(&self, x: &[f32], y: &mut [f32]) {
        let width = self.weight.len();
        assert_eq!(x.len(), y.len());
        let scale = 1.0 / width as f32;
        for (x, y) in x.chunks_exact(width).zip(y.chunks_exact_mut(width)) {
            let mean = sum(x, |v| v) * scale;
            let variance = sum(x, |v| (v - mean) * (v - mean)) * scale;
            let inverse = 1.0 / (variance + 1e-5).sqrt();
            for (((y, x), w), b) in y.iter_mut().zip(x).zip(&self.weight).zip(&self.bias) {
                *y = mul_add::<FMA>((x - mean) * inverse, *w, *b);
            }
        }
    }
}

/// The sum of `of(v)` over `x`.
#[inline(always)]
fn sum(x: &[f32], of: impl Fn(f32) -> f32) -> f32 {
    let (lines, rest) = x.as_chunks::<LANES>();
    let mut sums = [0.0f32; LANES];
    for line in lines {
        for (s, v) in sums.iter_mut().zip(line) {
            *s += of(*v);
        }
    }
    for (s, v) in sums.iter_mut().zip(rest) {
        *s += of(*v);
    }
    sums.iter().sum()
}

/// The exact GELU, `max(x, 0) - |x| / 2 * erfc(|x| / sqrt(2))`, with erfc by Abramowitz and Stegun 7.1.26, which is
/// within 1.5e-7.
#[inline(always)]
pub fn gelu<const FMA: bool>(x: &mut [f32]) {
    const P: f32 = 0.327_591_1 * core::f32::consts::FRAC_1_SQRT_2;
    for v in x {
        let a = v.abs();
        let t = 1.0 / mul_add::<FMA>(P, a, 1.0);
        let p = mul_add::<FMA>(1.061_405_4, t, -1.453_152_1);
        let p = mul_add::<FMA>(p, t, 1.421_413_8);
        let p = mul_add::<FMA>(p, t, -0.284_496_72);
        let p = mul_add::<FMA>(p, t, 0.254_829_6);
        let erfc = p * t * exp::<FMA>(-0.5 * a * a);
        *v = mul_add::<FMA>(-0.5 * a, erfc, v.max(0.0));
    }
}

/// A convolution along the rows of each channel by itself, padded with zeros to keep the length.
pub struct Depthwise {
    /// `[taps][channels]`
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Depthwise {
    /// The rows of the result from `first` on, as many as `y` holds.
    #[inline(always)]
    pub fn apply<const FMA: bool>(&self, x: &[f32], first: usize, y: &mut [f32]) {
        let width = self.bias.len();
        let (rows, reach) = (x.len() / width, self.weight.len() / width / 2);
        for (t, y) in (first..).zip(y.chunks_exact_mut(width)) {
            y.copy_from_slice(&self.bias);
            for (k, w) in self.weight.chunks_exact(width).enumerate() {
                if t + k < reach || t + k - reach >= rows {
                    continue;
                }
                let x = &x[(t + k - reach) * width..][..width];
                for ((y, x), w) in y.iter_mut().zip(x).zip(w) {
                    *y = mul_add::<FMA>(*x, *w, *y);
                }
            }
        }
    }
}

/// The cosines and sines of the rotary positions, each `[rows][width of a head / 2]`.
pub struct Turns {
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Turns {
    pub fn new(rows: usize, width: usize) -> Self {
        let inverse: Vec<f32> =
            (0..width / 2).map(|k| 1.0 / 10000f32.powf((2 * k) as f32 / width as f32)).collect();
        let table = |of: fn(f32) -> f32| {
            (0..rows).flat_map(|t| inverse.iter().map(move |f| of(t as f32 * f))).collect()
        };
        Self { cos: table(f32::cos), sin: table(f32::sin) }
    }

    /// Turns the heads in `x`, whose rows are `stride` apart and start with `heads` heads. A head has the first value
    /// of every pair in its first half, and the second in the other.
    #[inline(always)]
    pub fn apply<const FMA: bool>(&self, x: &mut [f32], stride: usize, heads: usize, half: usize) {
        let tables = self.cos.chunks_exact(half).zip(self.sin.chunks_exact(half));
        for (row, (cos, sin)) in x.chunks_exact_mut(stride).zip(tables) {
            for head in row.chunks_exact_mut(2 * half).take(heads) {
                let (a, b) = head.split_at_mut(half);
                for (((a, b), cos), sin) in a.iter_mut().zip(b).zip(cos).zip(sin) {
                    let (x, y) = (*a, *b);
                    *a = mul_add::<FMA>(x, *cos, -(y * sin));
                    *b = mul_add::<FMA>(x, *sin, y * cos);
                }
            }
        }
    }
}

/// `softmax(q * k^T / sqrt(width)) * v` of each head, from rows of the queries, keys and values one after the other,
/// `[rows][3][heads][width]`, to `out`, `[rows][heads][width]`.
///
/// `W` queries go together, one in each lane, so that the softmax needs nothing across lanes.
#[inline(always)]
pub fn attention<const FMA: bool, const W: usize, const R: usize>(
    qkv: &[f32],
    out: &mut [f32],
    heads: usize,
    width: usize,
) {
    let channels = heads * width;
    let rows = out.len() / channels;
    assert!(qkv.len() == 3 * out.len());
    let scale = 1.0 / (width as f32).sqrt();
    let (mut keys, mut values) = (vec![0.0f32; rows * width], vec![0.0f32; rows * width]);
    let mut queries = vec![[0.0f32; W]; width];
    let mut scores = vec![[0.0f32; W]; rows];
    let mut mixed = vec![[0.0f32; W]; width];
    for h in 0..heads {
        let of = |part: usize, row: usize| &qkv[(3 * row + part) * channels + h * width..][..width];
        for (t, (k, v)) in
            keys.chunks_exact_mut(width).zip(values.chunks_exact_mut(width)).enumerate()
        {
            k.copy_from_slice(of(1, t));
            v.copy_from_slice(of(2, t));
        }
        for first in (0..rows).step_by(W) {
            let count = W.min(rows - first);
            for lane in 0..count {
                for (line, q) in queries.iter_mut().zip(of(0, first + lane)) {
                    line[lane] = q * scale;
                }
            }
            scores.as_flattened_mut().fill(0.0);
            let left = Left { x: &keys, rows, row: width, column: 1 };
            add_product::<FMA, W, R>(left, &queries, scores.as_flattened_mut(), W, W);

            let mut top = [f32::NEG_INFINITY; W];
            for line in &scores {
                for (top, s) in top.iter_mut().zip(line) {
                    *top = top.max(*s);
                }
            }
            let mut total = [0.0f32; W];
            for line in &mut scores {
                for ((s, top), total) in line.iter_mut().zip(&top).zip(&mut total) {
                    *s = exp::<FMA>(*s - top);
                    *total += *s;
                }
            }
            mixed.as_flattened_mut().fill(0.0);
            for (scores, values) in scores.chunks(DEPTH).zip(values.chunks(DEPTH * width)) {
                let left = Left { x: values, rows: width, row: 1, column: width };
                add_product::<FMA, W, R>(left, scores, mixed.as_flattened_mut(), W, W);
            }
            for line in &mut mixed {
                for (m, total) in line.iter_mut().zip(&total) {
                    *m /= total;
                }
            }
            for lane in 0..count {
                let to = &mut out[(first + lane) * channels + h * width..][..width];
                for (to, line) in to.iter_mut().zip(&mixed) {
                    *to = line[lane];
                }
            }
        }
    }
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

    fn close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() < 2e-5, "{what}, {i}: {g} != {w}");
        }
    }

    /// Calls a kernel for each [`Isa`] of this CPU and compares the results with `want`. Where multiply-adds are fused,
    /// they must have the same bits.
    macro_rules! check {
        ($want:expr, $what:expr, |$isa:ident| $f:ident($($arg:expr),*)) => {{
            let mut fused: Option<Vec<f32>> = None;
            for $isa in Isa::available() {
                let got = match $isa {
                    Isa::Avx512 => $f::<true, 32, 12>($($arg),*),
                    Isa::Avx2 => $f::<true, 16, 6>($($arg),*),
                    Isa::Base => $f::<false, 16, 6>($($arg),*),
                };
                close(&got, $want, &format!("{:?}, {}", $isa, $what));
                if $isa != Isa::Base {
                    assert!(*fused.get_or_insert(got.clone()) == got, "{:?} gives other bits", $isa);
                }
            }
        }};
    }

    fn linear<const FMA: bool, const W: usize, const R: usize>(
        isa: Isa,
        (x, stride): (&[f32], usize),
        (w, bias): (&[f32], &[f32]),
        (rows, inputs): (usize, usize),
    ) -> Vec<f32> {
        let mut y = vec![9.0; rows * bias.len()];
        Linear::new(isa, inputs, bias.to_vec(), |o, i| w[o * inputs + i])
            .apply::<FMA, W, R>(x, stride, &mut y);
        y
    }

    #[test]
    fn linear_matches_the_plain_product_at_every_edge() {
        for (rows, inputs, outputs) in
            [(1, 1, 1), (13, 5, 33), (24, 192, 32), (31, 577, 65), (0, 3, 3)]
        {
            let stride = inputs + 2;
            let x = numbers(rows * stride, 1);
            let (w, bias) = (numbers(inputs * outputs, 2), numbers(outputs, 3));
            let mut want = Vec::new();
            for r in 0..rows {
                for o in 0..outputs {
                    let products = (0..inputs).map(|i| x[r * stride + i] * w[o * inputs + i]);
                    want.push(bias[o] + products.sum::<f32>());
                }
            }
            check!(&want, format!("{rows}x{inputs}x{outputs}"), |isa| linear(
                isa,
                (&x, stride),
                (&w, &bias),
                (rows, inputs)
            ));
        }
    }

    fn attended<const FMA: bool, const W: usize, const R: usize>(
        qkv: &[f32],
        heads: usize,
        width: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0; qkv.len() / 3];
        attention::<FMA, W, R>(qkv, &mut out, heads, width);
        out
    }

    #[test]
    fn attention_is_the_softmax_of_the_products() {
        for (rows, heads, width) in [(1, 1, 2), (37, 2, 8), (200, 4, 48)] {
            let channels = heads * width;
            let qkv = numbers(rows * 3 * channels, 5);
            let at = |part: usize, t: usize, h: usize, i: usize| {
                qkv[(3 * t + part) * channels + h * width + i]
            };
            let mut want = Vec::new();
            for t in 0..rows {
                for h in 0..heads {
                    let score =
                        |j: usize| (0..width).map(|i| at(0, t, h, i) * at(1, j, h, i)).sum::<f32>();
                    let e: Vec<f32> =
                        (0..rows).map(|j| (score(j) / (width as f32).sqrt()).exp()).collect();
                    let total: f32 = e.iter().sum();
                    want.extend(
                        (0..width)
                            .map(|i| (0..rows).map(|j| e[j] / total * at(2, j, h, i)).sum::<f32>()),
                    );
                }
            }
            check!(&want, format!("{rows} rows, {heads} heads"), |isa| attended(
                &qkv, heads, width
            ));
        }
    }

    #[test]
    fn turns_rotate_the_pairs_of_a_head() {
        let (rows, half) = (5, 3);
        let x = numbers(rows * 2 * half, 9);
        let mut got = x.clone();
        Turns::new(rows, 2 * half).apply::<false>(&mut got, 2 * half, 1, half);
        let mut want = x.clone();
        for (t, row) in want.chunks_mut(2 * half).enumerate() {
            for k in 0..half {
                let (sin, cos) =
                    (t as f32 / 10000f32.powf(2.0 * k as f32 / (2 * half) as f32)).sin_cos();
                let (a, b) = (row[k], row[half + k]);
                (row[k], row[half + k]) = (a * cos - b * sin, a * sin + b * cos);
            }
        }
        close(&got, &want, "turned");
    }

    #[test]
    fn gelu_and_norm_are_the_exact_ones() {
        // From PyTorch: F.gelu.
        let mut x = [-10.0f32, -3.0, -0.5, 0.0, 0.5, 1.0, 3.0, 10.0];
        gelu::<true>(&mut x);
        let want =
            [0.0, -0.004_049_694, -0.154_268_77, 0.0, 0.345_731_23, 0.841_344_7, 2.995_950_2, 10.0];
        close(&x, &want, "gelu");

        let (x, width) = (numbers(3 * 37, 7), 37);
        let norm = Norm { weight: vec![2.0; width], bias: vec![1.0; width] };
        let mut y = vec![0.0; x.len()];
        norm.apply::<true>(&x, &mut y);
        for (x, y) in x.chunks(width).zip(y.chunks(width)) {
            let mean = x.iter().sum::<f32>() / width as f32;
            let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / width as f32;
            let want: Vec<f32> =
                x.iter().map(|v| (v - mean) / (variance + 1e-5).sqrt() * 2.0 + 1.0).collect();
            close(y, &want, "norm");
        }
    }
}
