//! Products with weights of -1, 0 or +1 times a scale.
//!
//! The sums of four inputs with every choice of signs are made once, and each output adds up one of the 81
//! for every four inputs, instead of four products.

use super::take_transposed;
use crate::simd::{add, mul_add, sigmoid};

/// Inputs that one table covers, and the choices of signs for them.
const GROUP: usize = 4;
const CHOICES: usize = 3usize.pow(GROUP as u32);
/// The choice of four zeros.
const ZEROS: u8 = (CHOICES / 2) as u8;
/// Tables in use at a time. They have to fit in the L1 cache.
const TABLES: usize = 4;
/// Successive frames that go through the layers together.
const FRAMES: usize = 16;
/// Panels whose part of the weight gradients is summed at a time.
const CHUNK: usize = 4;
/// The rows of hidden values are a multiple of this, which the rows of a tile of [`outer_tiled`] divide.
const ROWS: usize = 12;

/// One channel of [`FRAMES`] successive frames.
#[derive(Debug, Clone, Copy)]
#[repr(C, align(64))]
struct Panel([f32; FRAMES]);

const ZERO: Panel = Panel([0.0; FRAMES]);

/// The values of all the panels, one after another. The compiler turns a loop over them into plain SIMD, and
/// one over panels and then their values into gathers.
#[inline(always)]
fn values(panels: &mut [Panel]) -> &mut [f32] {
    const { assert!(size_of::<Panel>() == size_of::<[f32; FRAMES]>()) };
    // SAFETY: a panel is its array and has no padding, as its size shows.
    unsafe { std::slice::from_raw_parts_mut(panels.as_mut_ptr().cast(), panels.len() * FRAMES) }
}

/// A quantized matrix `[outputs, inputs]`, laid out for [`Matrix::apply`].
#[derive(Debug, Clone)]
struct Matrix {
    outputs: usize,
    inputs: usize,
    values: Values,
}

#[derive(Debug, Clone)]
enum Values {
    /// Signs times `scale`. For each `TABLES * GROUP` inputs, for each output, `signs` has the choice in
    /// every table, below [`CHOICES`].
    Ternary { scale: f32, signs: Vec<[u8; TABLES]> },
    /// By rows.
    Dense(Vec<f32>),
}

impl Matrix {
    fn new(outputs: usize, inputs: usize, ternary: bool) -> Self {
        let values = if ternary {
            let blocks = inputs.div_ceil(TABLES * GROUP);
            Values::Ternary { scale: 0.0, signs: vec![[ZEROS; TABLES]; outputs * blocks] }
        } else {
            Values::Dense(vec![0.0; outputs * inputs])
        };
        Self { outputs, inputs, values }
    }

    /// Takes the weights from `w`, which has the inputs of an output `across` apart and the outputs of an
    /// input `down` apart. The ternary ones are all `scale`, `-scale` or 0.
    #[inline(always)]
    fn set(&mut self, w: &[f32], new_scale: f32, across: usize, down: usize) {
        assert_eq!(w.len(), self.outputs * self.inputs);
        match &mut self.values {
            Values::Ternary { scale, signs } => {
                *scale = new_scale;
                for (block, signs) in signs.chunks_exact_mut(self.outputs).enumerate() {
                    for table in 0..TABLES {
                        let first = (block * TABLES + table) * GROUP;
                        signs.iter_mut().for_each(|s| s[table] = ZEROS);
                        let mut place = 1u8;
                        for input in first..(first + GROUP).min(self.inputs) {
                            for (output, s) in signs.iter_mut().enumerate() {
                                let w = w[output * down + input * across];
                                s[table] += u8::from(w > 0.0) * place;
                                s[table] -= u8::from(w < 0.0) * place;
                            }
                            place *= 3;
                        }
                    }
                }
            }
            Values::Dense(w_by_rows) => {
                for (output, row) in w_by_rows.chunks_exact_mut(self.inputs).enumerate() {
                    for (input, v) in row.iter_mut().enumerate() {
                        *v = w[output * down + input * across];
                    }
                }
            }
        }
    }

    /// `out[output] = sum over inputs of self[output, input] * x[input]`
    #[inline(always)]
    fn apply<const FMA: bool>(&self, x: &[Panel], out: &mut [Panel]) {
        let (x, out) = (&x[..self.inputs], &mut out[..self.outputs]);
        match &self.values {
            Values::Ternary { scale, signs } => {
                out.fill(ZERO);
                let mut tables = [[ZERO; CHOICES]; TABLES];
                let blocks = x.chunks(TABLES * GROUP).zip(signs.chunks_exact(self.outputs));
                for (x, signs) in blocks {
                    for (t, table) in tables.iter_mut().enumerate() {
                        fill_table(x.get(t * GROUP..).unwrap_or(&[]), table);
                    }
                    for (sum, choices) in out.iter_mut().zip(signs) {
                        let mut s = sum.0;
                        for (table, &choice) in tables.iter().zip(choices) {
                            // SAFETY: `set` keeps every choice below CHOICES: the places it adds or takes
                            // away are 1, 3, 9 and 27, which is 40 = ZEROS in all, half of CHOICES.
                            let part = unsafe { table.get_unchecked(choice as usize) };
                            for (s, p) in s.iter_mut().zip(&part.0) {
                                *s += p;
                            }
                        }
                        sum.0 = s;
                    }
                }
                values(out).iter_mut().for_each(|v| *v *= scale);
            }
            Values::Dense(w) => {
                for (out, w) in out.chunks_mut(8).zip(w.chunks(8 * self.inputs)) {
                    let mut sums = [[0.0f32; FRAMES]; 8];
                    for (input, x) in x.iter().enumerate() {
                        for (sum, row) in sums.iter_mut().zip(w.chunks_exact(self.inputs)) {
                            for (s, &x) in sum.iter_mut().zip(&x.0) {
                                *s = mul_add::<FMA>(row[input], x, *s);
                            }
                        }
                    }
                    out.iter_mut().zip(&sums).for_each(|(o, s)| o.0 = *s);
                }
            }
        }
    }
}

/// Makes the sums of up to four inputs with every choice of signs. Input `i` counts `3^i` times
/// 0 (minus), 1 (zero) or 2 (plus) in the index.
#[inline(always)]
fn fill_table(x: &[Panel], table: &mut [Panel; CHOICES]) {
    // The sums of the inputs so far are the ones in the middle.
    let mut size = 1;
    table[CHOICES / 2] = ZERO;
    for i in 0..GROUP {
        let x = x.get(i).unwrap_or(&ZERO).0;
        let start = (CHOICES - size) / 2;
        for at in start..start + size {
            let sum = table[at].0;
            for t in 0..FRAMES {
                table[at - size].0[t] = sum[t] - x[t];
            }
            for t in 0..FRAMES {
                table[at + size].0[t] = sum[t] + x[t];
            }
        }
        size *= 3;
    }
}

#[derive(Debug, Clone)]
pub struct Layers {
    channels: usize,
    hidden: usize,
    expand: Matrix,
    expand_t: Matrix,
    project: Matrix,
    project_t: Matrix,
    /// Both `[hidden, channels]`.
    grad_expand: Vec<f32>,
    grad_project_t: Vec<f32>,
    /// Of one panel, `[channels]`.
    narrow_in: Vec<Panel>,
    narrow_out: Vec<Panel>,
    /// Of a chunk, `[panel, hidden]`.
    active: Vec<Panel>,
    grad_hidden: Vec<Panel>,
    /// The channels of a chunk, packed for [`outer_tiled`].
    packed: Vec<f32>,
}

impl Layers {
    pub fn new(channels: usize, hidden: usize, ternary: bool) -> Self {
        let rows = hidden.next_multiple_of(ROWS);
        Self {
            channels,
            hidden,
            expand: Matrix::new(hidden, channels, ternary),
            expand_t: Matrix::new(channels, hidden, ternary),
            project: Matrix::new(channels, hidden, ternary),
            project_t: Matrix::new(hidden, channels, ternary),
            grad_expand: vec![0.0; hidden * channels],
            grad_project_t: vec![0.0; hidden * channels],
            narrow_in: vec![ZERO; channels],
            narrow_out: vec![ZERO; channels],
            active: vec![ZERO; rows * CHUNK],
            grad_hidden: vec![ZERO; rows * CHUNK],
            packed: Vec::new(),
        }
    }

    pub fn set_weights(&mut self, expand: (&[f32], f32), project: (&[f32], f32)) {
        set_weights(self, expand, project);
    }

    pub fn forward(&mut self, x: &[f32], out: &mut [f32]) {
        forward(self, x, out);
    }

    pub fn backward(&mut self, x: &[f32], grad_out: &[f32], grad_x: &mut [f32]) {
        backward(self, x, grad_out, grad_x);
    }

    pub fn add_grads(&mut self, expand: &mut [f32], project: &mut [f32]) {
        add(expand, &self.grad_expand);
        self.grad_expand.fill(0.0);
        take_transposed(&mut self.grad_project_t, self.channels, project);
    }
}

widest! {
    fn set_weights(f: &mut Layers, expand: (&[f32], f32), project: (&[f32], f32)) => set_weights_inner
}

#[inline(always)]
fn set_weights_inner<const FMA: bool, const LANES: usize>(
    f: &mut Layers,
    expand: (&[f32], f32),
    project: (&[f32], f32),
) {
    f.expand.set(expand.0, expand.1, 1, f.channels);
    f.expand_t.set(expand.0, expand.1, f.channels, 1);
    f.project.set(project.0, project.1, 1, f.hidden);
    f.project_t.set(project.0, project.1, f.hidden, 1);
}

widest! {
    fn forward(f: &mut Layers, x: &[f32], out: &mut [f32]) => forward_inner
}

#[inline(always)]
fn forward_inner<const FMA: bool, const LANES: usize>(f: &mut Layers, x: &[f32], out: &mut [f32]) {
    let size = FRAMES * f.channels;
    for (x, out) in x.chunks(size).zip(out.chunks_mut(size)) {
        to_panel(x, &mut f.narrow_in);
        f.expand.apply::<FMA>(&f.narrow_in, &mut f.active);
        values(&mut f.active[..f.hidden]).iter_mut().for_each(|v| *v *= sigmoid::<FMA>(*v));
        f.project.apply::<FMA>(&f.active, &mut f.narrow_out);
        from_panel(&f.narrow_out, out);
    }
}

widest! {
    fn backward(f: &mut Layers, x: &[f32], grad_out: &[f32], grad_x: &mut [f32]) => backward_inner
}

#[inline(always)]
fn backward_inner<const FMA: bool, const LANES: usize>(
    f: &mut Layers,
    x: &[f32],
    grad_out: &[f32],
    grad_x: &mut [f32],
) {
    let size = FRAMES * f.channels;
    let rows = f.hidden.next_multiple_of(ROWS);
    let chunks = x.chunks(CHUNK * size).zip(grad_out.chunks(CHUNK * size));
    for ((x, grad_out), grad_x) in chunks.zip(grad_x.chunks_mut(CHUNK * size)) {
        let hidden = f.active.chunks_exact_mut(rows).zip(f.grad_hidden.chunks_exact_mut(rows));
        let frames = x.chunks(size).zip(grad_out.chunks(size)).zip(grad_x.chunks_mut(size));
        for ((active, grad_hidden), ((x, grad_out), grad_x)) in hidden.zip(frames) {
            to_panel(grad_out, &mut f.narrow_in);
            f.project_t.apply::<FMA>(&f.narrow_in, grad_hidden);
            to_panel(x, &mut f.narrow_in);
            f.expand.apply::<FMA>(&f.narrow_in, active);
            let grads = values(&mut grad_hidden[..f.hidden]);
            for (v, g) in values(&mut active[..f.hidden]).iter_mut().zip(grads) {
                let s = sigmoid::<FMA>(*v);
                *g *= s * mul_add::<FMA>(*v, 1.0 - s, 1.0);
                *v *= s;
            }
            f.expand_t.apply::<FMA>(grad_hidden, &mut f.narrow_out);
            from_panel(&f.narrow_out, grad_x);
        }
        let outer = match LANES {
            16 => outer_tiled::<FMA, 12, 32>,
            8 => outer_tiled::<FMA, 6, 16>,
            // Registers of 4 lanes: 32 on AArch64, 16 elsewhere.
            _ if cfg!(target_arch = "aarch64") => outer_tiled::<FMA, 12, 8>,
            _ => outer_tiled::<FMA, 4, 8>,
        };
        outer(&f.grad_hidden, x, f.channels, &mut f.packed, &mut f.grad_expand);
        outer(&f.active, grad_out, f.channels, &mut f.packed, &mut f.grad_project_t);
    }
}

/// `x` is `[frames, channels]`, with at most [`FRAMES`] frames. The rest are zero.
#[inline(always)]
fn to_panel(x: &[f32], panel: &mut [Panel]) {
    if x.len() < FRAMES * panel.len() {
        panel.fill(ZERO);
    }
    for (t, row) in x.chunks_exact(panel.len()).enumerate() {
        for (p, &v) in panel.iter_mut().zip(row) {
            p.0[t] = v;
        }
    }
}

#[inline(always)]
fn from_panel(panel: &[Panel], out: &mut [f32]) {
    for (t, row) in out.chunks_exact_mut(panel.len()).enumerate() {
        for (v, p) in row.iter_mut().zip(panel) {
            *v = p.0[t];
        }
    }
}

/// `grad[h, c] += sum over the frames of hidden[h] * narrow[c]`, for the panels `[panel, h]` of a chunk and
/// `narrow` as `[frames, channels]`, in tiles of `MR` rows and `NR` columns.
#[inline(always)]
fn outer_tiled<const FMA: bool, const MR: usize, const NR: usize>(
    hidden: &[Panel],
    narrow: &[f32],
    channels: usize,
    packed: &mut Vec<f32>,
    grad: &mut [f32],
) {
    const { assert!(ROWS.is_multiple_of(MR)) };
    let rows = hidden.len() / CHUNK;
    let frames = narrow.len() / channels;
    packed.resize(CHUNK * FRAMES * NR, 0.0);
    for c0 in (0..channels).step_by(NR) {
        let columns = NR.min(channels - c0);
        for (line, row) in
            packed.as_chunks_mut::<NR>().0.iter_mut().zip(narrow.chunks_exact(channels))
        {
            line[..columns].copy_from_slice(&row[c0..c0 + columns]);
            line[columns..].fill(0.0);
        }
        let right = &packed.as_chunks::<NR>().0[..frames];
        for (r0, grad) in (0..rows).step_by(MR).zip(grad.chunks_mut(MR * channels)) {
            let mut sums = [[0.0f32; NR]; MR];
            outer_kernel::<FMA, MR, NR>(&hidden[r0..], rows, right, &mut sums);
            for (row, sums) in grad.chunks_exact_mut(channels).zip(&sums) {
                for (g, s) in row[c0..c0 + columns].iter_mut().zip(sums) {
                    *g += s;
                }
            }
        }
    }
}

/// `out[r][j]` is the sum over the frames of `hidden[r]`, whose panels are `rows` apart, times column `j`.
#[inline(always)]
fn outer_kernel<const FMA: bool, const MR: usize, const NR: usize>(
    hidden: &[Panel],
    rows: usize,
    right: &[[f32; NR]],
    out: &mut [[f32; NR]; MR],
) {
    // A local copy, and the rows written out, for the reason given in `simd::kernel`.
    let mut sums = [[0.0f32; NR]; MR];
    for (right, hidden) in right.chunks(FRAMES).zip(hidden.chunks(rows)) {
        let left: &[Panel; MR] = hidden[..MR].try_into().unwrap();
        for (t, right) in right.iter().enumerate() {
            macro_rules! rows {
                ($($r:literal)*) => {$(
                    if $r < MR {
                        let x = left[$r].0[t];
                        for (sum, &y) in sums[$r].iter_mut().zip(right) {
                            *sum = mul_add::<FMA>(x, y, *sum);
                        }
                    }
                )*};
            }
            rows!(0 1 2 3 4 5 6 7 8 9 10 11);
        }
    }
    *out = sums;
}
