//! Products on the matrix unit (AMX) that Intel server CPUs have had since 2023.
//!
//! One instruction adds the product of two tiles, 16 rows of 32 numbers and 32 rows of 16, to a third. The
//! numbers going in are `bf16`, an `f32` without the lower half of its bits, and those coming out `f32`. So
//! what goes in is rounded, by at most 0.4%. The 1.58-bit weights are not: their scale is left out of the
//! products, and -1, 0 and 1 are exact.
//!
//! The standard library has no stable functions for these instructions, so they are written in assembly.

use std::arch::asm;
use std::arch::x86_64::__cpuid_count;
use std::sync::OnceLock;

use super::take_transposed;
use crate::simd::{add, mul_add, sigmoid};

/// Rows of a tile, and `f32`s or pairs of `bf16`s in each.
const SIDE: usize = 16;
/// Products are made of two by two tiles at least, so every side of a matrix is a multiple of this.
const BLOCK: usize = 2 * SIDE;
/// Frames that go through the layers together.
const CHUNK: usize = 4 * BLOCK;

/// A cache line.
#[derive(Debug, Clone, Copy)]
#[repr(C, align(64))]
struct Line<T>([T; SIDE]);

/// The right side of a product, `[inner, columns]`: for every 16 columns, for every 32 of the inner
/// dimension, a tile with a row for every two of them. Each `u32` is those two numbers of a column.
#[derive(Debug, Clone)]
struct Right(Vec<Line<u32>>);

/// Asks for the use of tiles once, as Linux wants a process to do.
fn available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        const AMX_BF16: u32 = 1 << 22;
        const AMX_TILE: u32 = 1 << 24;
        // AVX-512 is what the rest is compiled for. No CPU has had tiles without it, but a virtual machine
        // may say anything.
        if !is_x86_feature_detected!("avx512f")
            || __cpuid_count(7, 0).edx & (AMX_BF16 | AMX_TILE) != AMX_BF16 | AMX_TILE
        {
            return false;
        }
        const ARCH_PRCTL: u64 = 158;
        const ARCH_REQ_XCOMP_PERM: u64 = 0x1023;
        const XFEATURE_XTILEDATA: u64 = 18;
        let failed: u64;
        // SAFETY: a system call that changes no memory of ours. It clobbers rcx and r11.
        unsafe {
            asm!(
                "syscall",
                inout("rax") ARCH_PRCTL => failed,
                in("rdi") ARCH_REQ_XCOMP_PERM,
                in("rsi") XFEATURE_XTILEDATA,
                out("rcx") _,
                out("r11") _,
                options(nostack),
            );
        }
        failed == 0
    })
}

/// Sets this thread's eight tiles to their full size, until it is dropped.
struct Tiles;

impl Tiles {
    fn new() -> Self {
        assert!(available());
        let mut config = [0u8; 64];
        config[0] = 1; // palette
        for tile in 0..8 {
            config[16 + 2 * tile] = 64; // bytes in a row, as a u16
            config[48 + tile] = SIDE as u8; // rows
        }
        // SAFETY: the CPU and the system let us, and the 64 bytes are a valid configuration.
        unsafe { asm!("ldtilecfg [{}]", in(reg) &config, options(nostack, readonly)) };
        Self
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        // SAFETY: `new` has checked that there are tiles.
        unsafe { asm!("tilerelease", options(nostack, nomem)) };
    }
}

/// `out[rows, columns] = left[rows, inner] * right[inner, columns]`, or `+=` with `ADD`. Every side is a
/// multiple of [`BLOCK`].
fn product<const ADD: bool>(
    _: &Tiles,
    left: &[u16],
    right: &Right,
    inner: usize,
    columns: usize,
    out: &mut [f32],
) {
    let rows = left.len() / inner;
    assert!([rows, inner, columns].iter().all(|n| n.is_multiple_of(BLOCK) && *n > 0));
    assert_eq!(left.len(), rows * inner);
    assert_eq!(right.0.len(), inner / 2 * (columns / SIDE));
    assert_eq!(out.len(), rows * columns);
    for column in (0..columns).step_by(BLOCK) {
        let right = &right.0[column / SIDE * (inner / 2)..][..inner];
        for row in (0..rows).step_by(BLOCK) {
            macro_rules! block {
                ($($start:literal),*) => {
                    // SAFETY: `_` shows that the tiles are set up. The left tiles are rows `row..row + 32`
                    // of all `inner` numbers, the right ones the `inner / 2` lines of each half of `right`,
                    // and the sums rows `row..row + 32` of `out`, columns `column..column + 32`. All are
                    // inside of their slices, whose sizes have been checked.
                    unsafe {
                        asm!(
                            $($start,)*
                            "2:",
                            "tileloadd tmm4, [{left0} + {left_row}]",
                            "tileloadd tmm6, [{right0} + {line}]",
                            "tdpbf16ps tmm0, tmm4, tmm6",
                            "tileloadd tmm7, [{right1} + {line}]",
                            "tdpbf16ps tmm1, tmm4, tmm7",
                            "tileloadd tmm5, [{left1} + {left_row}]",
                            "tdpbf16ps tmm2, tmm5, tmm6",
                            "tdpbf16ps tmm3, tmm5, tmm7",
                            "add {left0}, 64",
                            "add {left1}, 64",
                            "add {right0}, 1024",
                            "add {right1}, 1024",
                            "dec {count}",
                            "jnz 2b",
                            "tilestored [{out0} + {out_row}], tmm0",
                            "tilestored [{out0} + {out_row} + 64], tmm1",
                            "tilestored [{out1} + {out_row}], tmm2",
                            "tilestored [{out1} + {out_row} + 64], tmm3",
                            left0 = inout(reg) left.as_ptr().add(row * inner) => _,
                            left1 = inout(reg) left.as_ptr().add((row + SIDE) * inner) => _,
                            right0 = inout(reg) right.as_ptr() => _,
                            right1 = inout(reg) right.as_ptr().add(inner / 2) => _,
                            out0 = in(reg) out.as_mut_ptr().add(row * columns + column),
                            out1 = in(reg) out.as_mut_ptr().add((row + SIDE) * columns + column),
                            left_row = in(reg) inner * 2,
                            out_row = in(reg) columns * 4,
                            line = in(reg) 64usize,
                            count = inout(reg) inner / BLOCK => _,
                            out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _,
                            out("tmm4") _, out("tmm5") _, out("tmm6") _, out("tmm7") _,
                            options(nostack),
                        )
                    }
                };
            }
            if ADD {
                block!(
                    "tileloadd tmm0, [{out0} + {out_row}]",
                    "tileloadd tmm1, [{out0} + {out_row} + 64]",
                    "tileloadd tmm2, [{out1} + {out_row}]",
                    "tileloadd tmm3, [{out1} + {out_row} + 64]"
                );
            } else {
                block!("tilezero tmm0", "tilezero tmm1", "tilezero tmm2", "tilezero tmm3");
            }
        }
    }
}

/// The nearest `bf16` in the upper half of the bits.
#[inline(always)]
fn round(v: f32) -> u32 {
    v.to_bits().wrapping_add(0x8000)
}

#[inline(always)]
fn halve(x: &[f32], out: &mut [u16]) {
    for (o, &v) in out.iter_mut().zip(x) {
        *o = (round(v) >> 16) as u16;
    }
}

impl Right {
    fn new(inner: usize, columns: usize) -> Self {
        Self(vec![Line([0; SIDE]); inner / 2 * columns / SIDE])
    }

    /// Takes the first `x.len() / columns` of the inner dimension from `x[inner, columns]`. The rest have to
    /// be left out of the product.
    #[inline(always)]
    fn set(&mut self, x: &[f32], columns: usize, inner: usize) {
        for (pair, rows) in x.chunks_exact(2 * columns).enumerate() {
            let (first, second) = rows.split_at(columns);
            let parts = first.as_chunks::<SIDE>().0.iter().zip(second.as_chunks::<SIDE>().0);
            for (line, (a, b)) in self.0[pair..].iter_mut().step_by(inner / 2).zip(parts) {
                for ((o, &a), &b) in line.0.iter_mut().zip(a).zip(b) {
                    *o = round(a) >> 16 | round(b) & 0xFFFF_0000;
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Layers {
    channels: usize,
    hidden: usize,
    /// The weights that take channels to hidden values, and back: `expand`, transposed, and as it is.
    expand: Right,
    expand_t: Right,
    project: Right,
    project_t: Right,
    expand_scale: f32,
    project_scale: f32,
    /// Both `[channels, hidden]`.
    grad_expand_t: Vec<f32>,
    grad_project: Vec<f32>,
    // Of a chunk of frames, rounded up to whole blocks with zeros.
    narrow: Vec<f32>,
    narrow_half: Vec<u16>,
    grad_narrow_half: Vec<u16>,
    narrow_t: Vec<u16>,
    wide: Vec<Line<f32>>,
    grad_wide: Vec<Line<f32>>,
    wide_half: Vec<u16>,
    wide_right: Right,
}

impl Layers {
    /// `None` if the CPU has no tiles or the matrices do not divide into them.
    pub fn new(channels: usize, hidden: usize) -> Option<Self> {
        let fits = |n: usize| n > 0 && n.is_multiple_of(BLOCK);
        (fits(channels) && fits(hidden) && available()).then(|| Self {
            channels,
            hidden,
            expand: Right::new(channels, hidden),
            expand_t: Right::new(hidden, channels),
            project: Right::new(hidden, channels),
            project_t: Right::new(channels, hidden),
            expand_scale: 1.0,
            project_scale: 1.0,
            grad_expand_t: vec![0.0; channels * hidden],
            grad_project: vec![0.0; channels * hidden],
            narrow: vec![0.0; CHUNK * channels],
            narrow_half: vec![0; CHUNK * channels],
            grad_narrow_half: vec![0; CHUNK * channels],
            narrow_t: vec![0; CHUNK * channels],
            wide: vec![Line([0.0; SIDE]); CHUNK * hidden / SIDE],
            grad_wide: vec![Line([0.0; SIDE]); CHUNK * hidden / SIDE],
            wide_half: vec![0; CHUNK * hidden],
            wide_right: Right::new(CHUNK, hidden),
        })
    }

    pub fn set_weights(&mut self, expand: (&[f32], f32), project: (&[f32], f32)) {
        let (c, h) = (self.channels, self.hidden);
        assert!(expand.0.len() == c * h && project.0.len() == c * h);
        // `x / scale`, as it is and transposed.
        let unscaled = |(x, scale): (&[f32], f32), columns: usize| -> [Vec<f32>; 2] {
            let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            let by_rows: Vec<f32> = x.iter().map(|v| v * inverse).collect();
            let turned = (0..columns).flat_map(|i| by_rows[i..].iter().step_by(columns).copied());
            let turned = turned.collect();
            [by_rows, turned]
        };
        let [expand_t, turned] = unscaled(expand, c);
        self.expand.set(&turned, h, c);
        self.expand_t.set(&expand_t, c, h);
        let [project_t, turned] = unscaled(project, h);
        self.project.set(&turned, c, h);
        self.project_t.set(&project_t, h, c);
        (self.expand_scale, self.project_scale) = (expand.1, project.1);
    }

    pub fn forward(&mut self, x: &[f32], out: &mut [f32]) {
        forward(self, x, out);
    }

    pub fn backward(&mut self, x: &[f32], grad_out: &[f32], grad_x: &mut [f32]) {
        backward(self, x, grad_out, grad_x);
    }

    pub fn add_grads(&mut self, expand: &mut [f32], project: &mut [f32]) {
        take_transposed(&mut self.grad_expand_t, self.hidden, expand);
        add(project, &self.grad_project);
        self.grad_project.fill(0.0);
    }
}

/// The numbers of whole lines.
#[inline(always)]
fn numbers(lines: &mut [Line<f32>]) -> &mut [f32] {
    const { assert!(size_of::<Line<f32>>() == size_of::<[f32; SIDE]>()) };
    // SAFETY: a line is its array and has no padding, as its size shows.
    unsafe { std::slice::from_raw_parts_mut(lines.as_mut_ptr().cast(), lines.len() * SIDE) }
}

/// Copies `x` to the start of `out` and leaves zeros behind it.
#[inline(always)]
fn halve_padded(x: &[f32], out: &mut [u16]) {
    let (start, rest) = out.split_at_mut(x.len());
    halve(x, start);
    rest.fill(0);
}

widest! {
    fn forward(l: &mut Layers, x: &[f32], out: &mut [f32]) => forward_inner
}

#[inline(always)]
fn forward_inner<const FMA: bool, const LANES: usize>(l: &mut Layers, x: &[f32], out: &mut [f32]) {
    let (c, h) = (l.channels, l.hidden);
    let tiles = Tiles::new();
    for (x, out) in x.chunks(CHUNK * c).zip(out.chunks_mut(CHUNK * c)) {
        let frames = (x.len() / c).next_multiple_of(BLOCK);
        let narrow = &mut l.narrow_half[..frames * c];
        halve_padded(x, narrow);
        let wide = &mut numbers(&mut l.wide)[..frames * h];
        product::<false>(&tiles, narrow, &l.expand, c, h, wide);
        let wide_half = &mut l.wide_half[..frames * h];
        for (o, &v) in wide_half.iter_mut().zip(wide.iter()) {
            let v = v * l.expand_scale;
            *o = (round(v * sigmoid::<FMA>(v)) >> 16) as u16;
        }
        product::<false>(&tiles, wide_half, &l.project, h, c, &mut l.narrow[..frames * c]);
        for (o, v) in out.iter_mut().zip(&l.narrow) {
            *o = v * l.project_scale;
        }
    }
}

widest! {
    fn backward(l: &mut Layers, x: &[f32], grad_out: &[f32], grad_x: &mut [f32]) => backward_inner
}

#[inline(always)]
fn backward_inner<const FMA: bool, const LANES: usize>(
    l: &mut Layers,
    x: &[f32],
    grad_out: &[f32],
    grad_x: &mut [f32],
) {
    let (c, h) = (l.channels, l.hidden);
    let tiles = Tiles::new();
    let chunks = x.chunks(CHUNK * c).zip(grad_out.chunks(CHUNK * c));
    for ((x, grad_out), grad_x) in chunks.zip(grad_x.chunks_mut(CHUNK * c)) {
        let frames = (x.len() / c).next_multiple_of(BLOCK);
        let narrow = &mut l.narrow_half[..frames * c];
        let grad_narrow = &mut l.grad_narrow_half[..frames * c];
        halve_padded(x, narrow);
        halve_padded(grad_out, grad_narrow);
        let wide = &mut numbers(&mut l.wide)[..frames * h];
        let grad_wide = &mut numbers(&mut l.grad_wide)[..frames * h];
        product::<false>(&tiles, narrow, &l.expand, c, h, wide);
        product::<false>(&tiles, grad_narrow, &l.project_t, c, h, grad_wide);
        for (v, g) in wide.iter_mut().zip(grad_wide.iter_mut()) {
            let x = *v * l.expand_scale;
            let s = sigmoid::<FMA>(x);
            *g *= l.project_scale * s * mul_add::<FMA>(x, 1.0 - s, 1.0);
            *v = x * s;
        }
        let wide_half = &mut l.wide_half[..frames * h];
        halve(grad_wide, wide_half);
        product::<false>(&tiles, wide_half, &l.expand_t, h, c, &mut l.narrow[..frames * c]);
        for (g, v) in grad_x.iter_mut().zip(&l.narrow) {
            *g = v * l.expand_scale;
        }

        // The gradients of the weights, with the frames as the inner dimension.
        let narrow_t = &mut l.narrow_t[..c * frames];
        l.wide_right.0.resize(frames / 2 * h / SIDE, Line([0; SIDE]));
        transpose(narrow, c, narrow_t);
        l.wide_right.set(grad_wide, h, frames);
        product::<true>(&tiles, narrow_t, &l.wide_right, frames, h, &mut l.grad_expand_t);
        transpose(grad_narrow, c, narrow_t);
        l.wide_right.set(wide, h, frames);
        product::<true>(&tiles, narrow_t, &l.wide_right, frames, h, &mut l.grad_project);
    }
}

/// `out[b, a] = x[a, b]`, for rows of `x` that are `columns` long.
#[inline(always)]
fn transpose(x: &[u16], columns: usize, out: &mut [u16]) {
    let rows = x.len() / columns;
    for (a, row) in x.chunks_exact(columns).enumerate() {
        for (b, &v) in row.iter().enumerate() {
            out[b * rows + a] = v;
        }
    }
}
