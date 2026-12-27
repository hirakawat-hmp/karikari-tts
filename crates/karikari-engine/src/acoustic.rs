//! Zero-dependency `#![no_std]` runtime for the winning ADR-0006 acoustic model:
//! **Candidate B (Causal) `HybridConvRgLruBit158`**.
//!
//! Uses [`TernaryMatrix`] with 8-bit integer inputs for the 1.58-bit pointwise FFN layers, `F16` weights for small layers (`DepthwiseConv1d`, per-loop
//! `RgLru`, `RmsNorm`, per-loop `FiLM`, embeddings), and either `F16` or per-row `I8`
//! for the 135-dim acoustic output head.

use alloc::vec;
use alloc::vec::Vec;

use karikari_core::QuantKind;
use karikari_core::quant::{f16_to_f32, ternary5_byte_len};

use crate::bitlinear::TernaryMatrix;
use crate::duration::ExpandedFrames;
use crate::math::{exp_lane, expf, lnf, sigmoid_lane, sqrt_lane, sqrtf};

/// Fixed binary header size for `SectionKind::AcousticModel`.
pub const ACOUSTIC_SECTION_HEADER_SIZE: usize = 24;

/// Architecture ID for `HybridConvRgLruBit158` (ADR-0006).
pub const ARCH_HYBRID_CONV_RGLRU_BIT158: u16 = 1;

const RGLRU_C_CONST: f32 = 8.0;
const RGLRU_SQRT_EPS: f32 = 1e-6;
const RMS_EPS: f32 = 1e-5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcousticError {
    TooShort,
    UnsupportedArch(u16),
    InvalidConfig,
    UnsupportedHeadQuant(u8),
    TruncatedPayload,
    InvalidInputLength,
    VoiceOutOfRange { voice_id: usize, num_voices: usize },
}

/// Validated metadata header for a packed `HybridConvRgLruBit158` acoustic section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcousticConfig {
    pub vocab_size: usize,
    pub stress_size: usize,
    pub num_voices: usize,
    pub channels: usize,
    pub hidden_dim: usize,
    pub kernel_size: usize,
    pub num_loops: usize,
    /// Sets of `DWConv + RmsNorm + FFN` weights. Loop `i` uses set `i % num_blocks`.
    pub num_blocks: usize,
    /// Rounds after which the spacing of the convolutions (1, 2, 4, ...) starts over.
    pub dilation_cycle: usize,
    /// Whether every second loop's `RgLru` runs from the last frame to the first.
    pub bidirectional: bool,
    pub acoustic_dim: usize,
    pub head_quant: QuantKind,
}

#[derive(Debug, Clone)]
pub(crate) struct RgLruWeights {
    pub w_r: Vec<f32>,
    pub b_r: Vec<f32>,
    pub w_i: Vec<f32>,
    pub b_i: Vec<f32>,
    /// Precomputed `-8.0 * softplus(a_param[c])` for fast inference.
    pub neg_c_softplus_a: Vec<f32>,
}

#[derive(Debug, Clone)]
pub(crate) struct FilmWeights {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

/// One set of `DWConv + RmsNorm + Ternary5 FFN` weights.
#[derive(Debug, Clone)]
pub(crate) struct BlockWeights {
    pub dw_weight: Vec<f32>,
    pub dw_bias: Vec<f32>,
    pub norm_gamma: Vec<f32>,
    pub expand: TernaryMatrix,
    pub project: TernaryMatrix,
}

/// How many frames apart the convolution of a step looks: 1, 2, 4, ... for successive rounds through the
/// blocks, starting over after `cycle` rounds.
#[inline]
pub fn step_dilation(step: usize, num_blocks: usize, cycle: usize) -> usize {
    1 << ((step / num_blocks) % cycle)
}

/// The largest spacing that a file may ask for is `2^(MAX_DILATION_CYCLE - 1)` frames.
const MAX_DILATION_CYCLE: usize = 8;

/// The loops of a model, which [`Trunk::run`] applies to `[T, C]` hidden states.
#[derive(Debug, Clone)]
pub(crate) struct Trunk {
    pub channels: usize,
    pub hidden_dim: usize,
    pub kernel_size: usize,
    pub dilation_cycle: usize,
    pub bidirectional: bool,
    pub blocks: Vec<BlockWeights>,
    pub rglrus: Vec<RgLruWeights>,
    pub films: Vec<FilmWeights>,
    pub out_norm_gamma: Vec<f32>,
}

#[derive(Debug, Clone)]
enum OutputHead {
    F16 { weight: Vec<f32>, bias: Vec<f32> },
    I8 { weight_i8: Vec<i8>, scales: Vec<f32>, bias: Vec<f32> },
}

/// Pure-Rust `no_std` runtime for `HybridConvRgLruBit158`.
#[derive(Debug, Clone)]
pub struct AcousticModel {
    pub config: AcousticConfig,
    /// Layers over the tokens, before they are spread over the frames.
    encoder: Option<Trunk>,
    trunk: Trunk,
    tok_emb: Vec<f32>,
    stress_emb: Vec<f32>,
    voice_emb: Vec<f32>,
    frame_pos_weight: Vec<f32>,
    frame_pos_bias: Vec<f32>,
    head: OutputHead,
}

#[inline]
pub(crate) fn softplusf(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        expf(x)
    } else {
        lnf(1.0 + expf(x))
    }
}

#[inline]
pub(crate) fn read_u16_le(bytes: &[u8], cursor: &mut usize) -> Option<u16> {
    let s = bytes.get(*cursor..*cursor + 2)?;
    *cursor += 2;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
pub(crate) fn read_f32_le(bytes: &[u8], cursor: &mut usize) -> Option<f32> {
    let s = bytes.get(*cursor..*cursor + 4)?;
    *cursor += 4;
    Some(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[optimize(size)]
pub(crate) fn read_bytes<'a>(bytes: &'a [u8], cursor: &mut usize, len: usize) -> Option<&'a [u8]> {
    let end = cursor.checked_add(len)?;
    let slice = bytes.get(*cursor..end)?;
    *cursor = end;
    Some(slice)
}

#[optimize(size)]
pub(crate) fn read_f16_vec(bytes: &[u8], cursor: &mut usize, count: usize) -> Option<Vec<f32>> {
    let byte_len = count.checked_mul(2)?;
    let slice = read_bytes(bytes, cursor, byte_len)?;
    let mut out = Vec::with_capacity(count);
    for chunk in slice.as_chunks::<2>().0 {
        out.push(f16_to_f32(u16::from_le_bytes(*chunk)));
    }
    Some(out)
}

#[optimize(size)]
pub(crate) fn read_rglru(bytes: &[u8], cursor: &mut usize, c: usize) -> Option<RgLruWeights> {
    let w_r = read_f16_vec(bytes, cursor, c)?;
    let b_r = read_f16_vec(bytes, cursor, c)?;
    let w_i = read_f16_vec(bytes, cursor, c)?;
    let b_i = read_f16_vec(bytes, cursor, c)?;
    let a_param = read_f16_vec(bytes, cursor, c)?;
    let neg_c_softplus_a = a_param.into_iter().map(|a| -RGLRU_C_CONST * softplusf(a)).collect();
    Some(RgLruWeights { w_r, b_r, w_i, b_i, neg_c_softplus_a })
}

#[optimize(speed)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn depthwise_conv1d_forward(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    seq_len: usize,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    out: &mut [f32],
) {
    let pad = (kernel_size / 2) as isize;
    for t in 0..seq_len {
        let y_t = &mut out[t * channels..(t + 1) * channels];
        y_t.copy_from_slice(bias);
        for k in 0..kernel_size {
            let src_t = t as isize + (k as isize - pad) * dilation as isize;
            if src_t >= 0 && (src_t as usize) < seq_len {
                let st = src_t as usize;
                let x_st = &x[st * channels..(st + 1) * channels];
                let w_k = &weight[k * channels..(k + 1) * channels];
                for ch in 0..channels {
                    y_t[ch] += x_st[ch] * w_k[ch];
                }
            }
        }
    }
}

#[optimize(speed)]
pub(crate) fn rglru_forward(
    x: &[f32],
    w: &RgLruWeights,
    seq_len: usize,
    channels: usize,
    reversed: bool,
    state: &mut [f32],
    out: &mut [f32],
) {
    for i in 0..seq_len {
        let t = if reversed { seq_len - 1 - i } else { i };
        let x_t = &x[t * channels..(t + 1) * channels];
        let y_t = &mut out[t * channels..(t + 1) * channels];
        rglru_frame(x_t, &w.w_r, &w.b_r, &w.w_i, &w.b_i, &w.neg_c_softplus_a, state, y_t);
    }
}

/// One frame of [`rglru_forward`]. The slices are separate arguments so that the compiler knows
/// that they do not overlap, and can use SIMD over the channels.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
#[optimize(speed)]
fn rglru_frame(
    x: &[f32],
    w_r: &[f32],
    b_r: &[f32],
    w_i: &[f32],
    b_i: &[f32],
    neg_a: &[f32],
    state: &mut [f32],
    out: &mut [f32],
) {
    let n = x.len();
    let (w_r, b_r, w_i, b_i) = (&w_r[..n], &b_r[..n], &w_i[..n], &b_i[..n]);
    let (neg_a, state, out) = (&neg_a[..n], &mut state[..n], &mut out[..n]);
    for c in 0..n {
        let r = sigmoid_lane(w_r[c] * x[c] + b_r[c]);
        let input = sigmoid_lane(w_i[c] * x[c] + b_i[c]) * x[c];
        let a = exp_lane(neg_a[c] * r);
        let s = sqrt_lane((1.0 - a * a) + RGLRU_SQRT_EPS);
        state[c] = a * state[c] + s * input;
        out[c] = state[c];
    }
}

/// `x * sigmoid(x)` for each value.
#[inline(never)]
#[optimize(speed)]
fn silu(x: &mut [f32]) {
    for v in x {
        *v *= sigmoid_lane(*v);
    }
}

#[optimize(speed)]
pub(crate) fn rmsnorm_frame(x: &[f32], gamma: &[f32], out: &mut [f32]) {
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv_rms = 1.0 / sqrtf(sum_sq / (x.len() as f32) + RMS_EPS);
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * gamma[i];
    }
}

impl Trunk {
    /// Reads the weights in the order that `karikari-train` writes them. The embeddings and other
    /// input weights sit between the FFN matrices and the rest, so `inputs` reads those.
    #[optimize(size)]
    #[allow(clippy::too_many_arguments)]
    pub fn read<T>(
        bytes: &[u8],
        cursor: &mut usize,
        channels: usize,
        hidden_dim: usize,
        kernel_size: usize,
        num_loops: usize,
        num_blocks: usize,
        dilation_cycle: usize,
        bidirectional: bool,
        inputs: impl FnOnce(&mut usize) -> Option<T>,
    ) -> Option<(Self, T)> {
        let (c, h) = (channels, hidden_dim);
        let expand_bytes = h.checked_mul(ternary5_byte_len(c))?;
        let project_bytes = c.checked_mul(ternary5_byte_len(h))?;
        let mut blocks = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            let mut matrix = |len, rows, cols| {
                let packed = read_bytes(bytes, cursor, len)?;
                Some(TernaryMatrix::unpack(packed, read_f32_le(bytes, cursor)?, rows, cols))
            };
            blocks.push(BlockWeights {
                expand: matrix(expand_bytes, h, c)?,
                project: matrix(project_bytes, c, h)?,
                dw_weight: Vec::new(),
                dw_bias: Vec::new(),
                norm_gamma: Vec::new(),
            });
        }
        let inputs = inputs(cursor)?;
        for block in &mut blocks {
            block.dw_weight = read_f16_vec(bytes, cursor, kernel_size * c)?;
            block.dw_bias = read_f16_vec(bytes, cursor, c)?;
        }
        let mut rglrus = Vec::with_capacity(num_loops);
        for _ in 0..num_loops {
            rglrus.push(read_rglru(bytes, cursor, c)?);
        }
        for block in &mut blocks {
            block.norm_gamma = read_f16_vec(bytes, cursor, c)?;
        }
        let mut films = Vec::with_capacity(num_loops);
        for _ in 0..num_loops {
            let gamma = read_f16_vec(bytes, cursor, c)?;
            films.push(FilmWeights { gamma, beta: read_f16_vec(bytes, cursor, c)? });
        }
        let out_norm_gamma = read_f16_vec(bytes, cursor, c)?;
        let trunk = Self {
            channels,
            hidden_dim,
            kernel_size,
            dilation_cycle,
            bidirectional,
            blocks,
            rglrus,
            films,
            out_norm_gamma,
        };
        Some((trunk, inputs))
    }

    /// Runs every loop over `cur`, and returns it normalized for the output head.
    #[optimize(speed)]
    pub fn run(&self, mut cur: Vec<f32>, seq_len: usize) -> Vec<f32> {
        let (c, h) = (self.channels, self.hidden_dim);
        let mut mixed = vec![0.0f32; seq_len * c];
        let mut recurrent = vec![0.0f32; seq_len * c];
        let mut state = vec![0.0f32; c];
        let mut normed = vec![0.0f32; c];
        let mut hidden = vec![0.0f32; h];
        let mut proj = vec![0.0f32; c];
        let mut rounded = Vec::new();

        for (step, (rglru, film)) in self.rglrus.iter().zip(&self.films).enumerate() {
            let block = &self.blocks[step % self.blocks.len()];
            let (weight, bias) = (&block.dw_weight, &block.dw_bias);
            let dilation = step_dilation(step, self.blocks.len(), self.dilation_cycle);
            depthwise_conv1d_forward(
                &cur,
                weight,
                bias,
                seq_len,
                c,
                self.kernel_size,
                dilation,
                &mut mixed,
            );
            state.fill(0.0);
            let reversed = self.bidirectional && step % 2 == 1;
            rglru_forward(&mixed, rglru, seq_len, c, reversed, &mut state, &mut recurrent);

            for t in 0..seq_len {
                let row = t * c..(t + 1) * c;
                for (m, r) in mixed[row.clone()].iter_mut().zip(&recurrent[row.clone()]) {
                    *m += r;
                }
                rmsnorm_frame(&mixed[row.clone()], &block.norm_gamma, &mut normed);
                block.expand.matvec(&normed, &mut rounded, &mut hidden);
                silu(&mut hidden);
                block.project.matvec(&hidden, &mut rounded, &mut proj);
                let dst = &mut cur[row];
                for ch in 0..c {
                    dst[ch] += (1.0 + film.gamma[ch]) * proj[ch] + film.beta[ch];
                }
            }
        }

        for t in 0..seq_len {
            let row = t * c..(t + 1) * c;
            rmsnorm_frame(&cur[row.clone()], &self.out_norm_gamma, &mut mixed[row]);
        }
        mixed
    }
}

impl AcousticModel {
    /// Parses and loads a packed `SectionKind::AcousticModel` payload.
    #[optimize(size)]
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AcousticError> {
        if bytes.len() < ACOUSTIC_SECTION_HEADER_SIZE {
            return Err(AcousticError::TooShort);
        }
        let mut cursor = 0usize;
        let arch_id = read_u16_le(bytes, &mut cursor).ok_or(AcousticError::TooShort)?;
        if arch_id != ARCH_HYBRID_CONV_RGLRU_BIT158 {
            return Err(AcousticError::UnsupportedArch(arch_id));
        }
        let vocab_size = read_u16_le(bytes, &mut cursor).ok_or(AcousticError::TooShort)? as usize;
        let stress_size = read_u16_le(bytes, &mut cursor).ok_or(AcousticError::TooShort)? as usize;
        let num_voices = read_u16_le(bytes, &mut cursor).ok_or(AcousticError::TooShort)? as usize;
        let channels = read_u16_le(bytes, &mut cursor).ok_or(AcousticError::TooShort)? as usize;
        let hidden_dim = read_u16_le(bytes, &mut cursor).ok_or(AcousticError::TooShort)? as usize;
        let kernel_size = read_u16_le(bytes, &mut cursor).ok_or(AcousticError::TooShort)? as usize;
        let num_loops = read_u16_le(bytes, &mut cursor).ok_or(AcousticError::TooShort)? as usize;
        let acoustic_dim = read_u16_le(bytes, &mut cursor).ok_or(AcousticError::TooShort)? as usize;
        let raw_head_quant = bytes[cursor];
        // Zero in files from before there could be more than one.
        let num_blocks = (bytes[cursor + 1] as usize).max(1);
        let bidirectional = match bytes[cursor + 2] {
            0 => false,
            1 => true,
            _ => return Err(AcousticError::InvalidConfig),
        };
        // Zero in files from before the convolutions could be spaced.
        let dilation_cycle = (bytes[cursor + 3] as usize).max(1);
        let has_encoder = match bytes[cursor + 4] {
            0 => false,
            1 => true,
            _ => return Err(AcousticError::InvalidConfig),
        };
        // The last byte is reserved.
        cursor += 6;

        if vocab_size == 0
            || stress_size == 0
            || num_voices == 0
            || channels == 0
            || hidden_dim == 0
            || kernel_size == 0
            || kernel_size % 2 == 0
            || num_loops == 0
            || num_blocks > num_loops
            || dilation_cycle > MAX_DILATION_CYCLE
            || acoustic_dim == 0
        {
            return Err(AcousticError::InvalidConfig);
        }

        let head_quant = match QuantKind::from_u8(raw_head_quant) {
            Some(QuantKind::F16) => QuantKind::F16,
            Some(QuantKind::I8) => QuantKind::I8,
            _ => return Err(AcousticError::UnsupportedHeadQuant(raw_head_quant)),
        };

        let (trunk, (tok_emb, stress_emb, voice_emb, frame_pos_weight, frame_pos_bias)) =
            Trunk::read(
                bytes,
                &mut cursor,
                channels,
                hidden_dim,
                kernel_size,
                num_loops,
                num_blocks,
                dilation_cycle,
                bidirectional,
                |cursor| {
                    Some((
                        read_f16_vec(bytes, cursor, vocab_size * channels)?,
                        read_f16_vec(bytes, cursor, stress_size * channels)?,
                        read_f16_vec(bytes, cursor, num_voices * channels)?,
                        read_f16_vec(bytes, cursor, channels * 3)?,
                        read_f16_vec(bytes, cursor, channels)?,
                    ))
                },
            )
            .ok_or(AcousticError::TruncatedPayload)?;

        let head = match head_quant {
            QuantKind::F16 => {
                let weight = read_f16_vec(bytes, &mut cursor, acoustic_dim * channels)
                    .ok_or(AcousticError::TruncatedPayload)?;
                let bias = read_f16_vec(bytes, &mut cursor, acoustic_dim)
                    .ok_or(AcousticError::TruncatedPayload)?;
                OutputHead::F16 { weight, bias }
            }
            QuantKind::I8 => {
                let raw_q = read_bytes(bytes, &mut cursor, acoustic_dim * channels)
                    .ok_or(AcousticError::TruncatedPayload)?;
                let weight_i8: Vec<i8> = raw_q.iter().map(|&b| b as i8).collect();
                let scales = read_f16_vec(bytes, &mut cursor, acoustic_dim)
                    .ok_or(AcousticError::TruncatedPayload)?;
                let bias = read_f16_vec(bytes, &mut cursor, acoustic_dim)
                    .ok_or(AcousticError::TruncatedPayload)?;
                OutputHead::I8 { weight_i8, scales, bias }
            }
            _ => unreachable!(),
        };

        let encoder = if has_encoder {
            let hidden_dim =
                read_u16_le(bytes, &mut cursor).ok_or(AcousticError::TruncatedPayload)? as usize;
            let &[num_loops, num_blocks] =
                read_bytes(bytes, &mut cursor, 2).ok_or(AcousticError::TruncatedPayload)?
            else {
                return Err(AcousticError::TruncatedPayload);
            };
            if hidden_dim == 0 || num_blocks == 0 || num_blocks > num_loops {
                return Err(AcousticError::InvalidConfig);
            }
            let (encoder, ()) = Trunk::read(
                bytes,
                &mut cursor,
                channels,
                hidden_dim,
                kernel_size,
                num_loops as usize,
                num_blocks as usize,
                dilation_cycle,
                true,
                |_| Some(()),
            )
            .ok_or(AcousticError::TruncatedPayload)?;
            Some(encoder)
        } else {
            None
        };

        Ok(Self {
            config: AcousticConfig {
                vocab_size,
                stress_size,
                num_voices,
                channels,
                hidden_dim,
                kernel_size,
                num_loops,
                num_blocks,
                dilation_cycle,
                bidirectional,
                acoustic_dim,
                head_quant,
            },
            encoder,
            trunk,
            tok_emb,
            stress_emb,
            voice_emb,
            frame_pos_weight,
            frame_pos_bias,
            head,
        })
    }

    /// Turns the tokens of an utterance, spread over `frames`, into `[num_frames, acoustic_dim]`.
    #[optimize(speed)]
    pub fn infer(
        &self,
        token_ids: &[u16],
        stress: &[i8],
        frames: &ExpandedFrames,
        voice_id: usize,
    ) -> Result<Vec<f32>, AcousticError> {
        let num_frames = frames.owners.len();
        let owned = |&owner: &u32| (owner as usize) < token_ids.len();
        if stress.len() != token_ids.len()
            || frames.pos_feats.len() != num_frames * 3
            || !frames.owners.iter().all(owned)
        {
            return Err(AcousticError::InvalidInputLength);
        }
        if voice_id >= self.config.num_voices {
            return Err(AcousticError::VoiceOutOfRange {
                voice_id,
                num_voices: self.config.num_voices,
            });
        }
        if num_frames == 0 {
            return Ok(Vec::new());
        }

        let c = self.config.channels;
        let out_dim = self.config.acoustic_dim;
        let voice_vec = &self.voice_emb[voice_id * c..(voice_id + 1) * c];

        // One row for each token, which its frames start from.
        let mut tokens = Vec::with_capacity(token_ids.len() * c);
        for (&tid, &sid) in token_ids.iter().zip(stress) {
            let tid = (tid as usize).min(self.config.vocab_size - 1);
            let sid = (sid.max(0) as usize).min(self.config.stress_size - 1);
            let te = &self.tok_emb[tid * c..(tid + 1) * c];
            let se = &self.stress_emb[sid * c..(sid + 1) * c];
            tokens.extend((0..c).map(|ch| te[ch] + se[ch] + voice_vec[ch]));
        }
        if let Some(encoder) = &self.encoder {
            tokens = encoder.run(tokens, token_ids.len());
            for row in tokens.chunks_exact_mut(c) {
                row.iter_mut().zip(voice_vec).for_each(|(t, v)| *t += v);
            }
        }

        let mut cur = vec![0.0f32; num_frames * c];
        for (t, &owner) in frames.owners.iter().enumerate() {
            let token = &tokens[owner as usize * c..(owner as usize + 1) * c];
            let pos = &frames.pos_feats[t * 3..t * 3 + 3];
            let dst = &mut cur[t * c..(t + 1) * c];
            for ch in 0..c {
                let w = &self.frame_pos_weight[ch * 3..ch * 3 + 3];
                let pos_proj = w[0] * pos[0] + w[1] * pos[1] + w[2] * pos[2];
                dst[ch] = token[ch] + pos_proj + self.frame_pos_bias[ch];
            }
        }

        let normed_out = self.trunk.run(cur, num_frames);

        let mut out = vec![0.0f32; num_frames * out_dim];
        match &self.head {
            OutputHead::F16 { weight, bias } => {
                for t in 0..num_frames {
                    let x_t = &normed_out[t * c..(t + 1) * c];
                    let y_t = &mut out[t * out_dim..(t + 1) * out_dim];
                    for o in 0..out_dim {
                        let w_row = &weight[o * c..(o + 1) * c];
                        let mut acc = bias[o];
                        for ch in 0..c {
                            acc += w_row[ch] * x_t[ch];
                        }
                        y_t[o] = acc;
                    }
                }
            }
            OutputHead::I8 { weight_i8, scales, bias } => {
                for t in 0..num_frames {
                    let x_t = &normed_out[t * c..(t + 1) * c];
                    let y_t = &mut out[t * out_dim..(t + 1) * out_dim];
                    for o in 0..out_dim {
                        let w_row = &weight_i8[o * c..(o + 1) * c];
                        let mut acc = 0.0f32;
                        for ch in 0..c {
                            acc += (w_row[ch] as f32) * x_t[ch];
                        }
                        y_t[o] = acc * scales[o] + bias[o];
                    }
                }
            }
        }

        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use karikari_core::quant::{f32_to_f16, pack_ternary5};

    fn make_synthetic_acoustic_bytes(head_quant: QuantKind) -> Vec<u8> {
        let vocab = 8usize;
        let stress = 4usize;
        let voices = 2usize;
        let c = 8usize;
        let h = 16usize;
        let k = 3usize;
        let loops = 2usize;
        let adim = 5usize;

        let mut buf = Vec::new();
        buf.extend_from_slice(&ARCH_HYBRID_CONV_RGLRU_BIT158.to_le_bytes());
        buf.extend_from_slice(&(vocab as u16).to_le_bytes());
        buf.extend_from_slice(&(stress as u16).to_le_bytes());
        buf.extend_from_slice(&(voices as u16).to_le_bytes());
        buf.extend_from_slice(&(c as u16).to_le_bytes());
        buf.extend_from_slice(&(h as u16).to_le_bytes());
        buf.extend_from_slice(&(k as u16).to_le_bytes());
        buf.extend_from_slice(&(loops as u16).to_le_bytes());
        buf.extend_from_slice(&(adim as u16).to_le_bytes());
        buf.push(head_quant as u8);
        buf.extend_from_slice(&[0u8; 5]);

        // pw_expand: h rows of c trits
        for r in 0..h {
            let row: Vec<i8> = (0..c).map(|j| (((r + j) % 3) as i8) - 1).collect();
            buf.extend_from_slice(&pack_ternary5(&row));
        }
        buf.extend_from_slice(&0.5f32.to_le_bytes());

        // pw_project: c rows of h trits
        for r in 0..c {
            let row: Vec<i8> = (0..h).map(|j| (((r * 2 + j) % 3) as i8) - 1).collect();
            buf.extend_from_slice(&pack_ternary5(&row));
        }
        buf.extend_from_slice(&0.25f32.to_le_bytes());

        let push_f16 = |dst: &mut Vec<u8>, n: usize, val: f32| {
            let b = f32_to_f16(val).to_le_bytes();
            for _ in 0..n {
                dst.extend_from_slice(&b);
            }
        };

        push_f16(&mut buf, vocab * c, 0.1);
        push_f16(&mut buf, stress * c, 0.05);
        push_f16(&mut buf, voices * c, 0.02);
        push_f16(&mut buf, c * 3, 0.1);
        push_f16(&mut buf, c, 0.0);
        push_f16(&mut buf, k * c, 0.2);
        push_f16(&mut buf, c, 0.0);
        for _ in 0..loops {
            push_f16(&mut buf, 5 * c, 0.1);
        }
        push_f16(&mut buf, c, 1.0);
        for _ in 0..loops {
            push_f16(&mut buf, c, 1.0);
            push_f16(&mut buf, c, 0.0);
        }
        push_f16(&mut buf, c, 1.0);

        match head_quant {
            QuantKind::F16 => {
                push_f16(&mut buf, adim * c, 0.25);
                push_f16(&mut buf, adim, -0.5);
            }
            QuantKind::I8 => {
                buf.extend(core::iter::repeat_n(64u8, adim * c));
                push_f16(&mut buf, adim, 0.25 / 64.0);
                push_f16(&mut buf, adim, -0.5);
            }
            _ => unreachable!(),
        }
        buf
    }

    #[test]
    fn acoustic_f16_and_i8_load_and_match() {
        let b_f16 = make_synthetic_acoustic_bytes(QuantKind::F16);
        let b_i8 = make_synthetic_acoustic_bytes(QuantKind::I8);
        let m_f16 = AcousticModel::from_bytes(&b_f16).expect("f16 load");
        let m_i8 = AcousticModel::from_bytes(&b_i8).expect("i8 load");

        let toks = [1u16, 2, 3, 4];
        let stress = [0i8, 1, 2, 3];
        let pos = [0.25f32, 0.75, 0.3, 0.75, 0.25, 0.3, 0.5, 0.5, 0.2, 0.5, 0.5, 0.2];
        let frames = ExpandedFrames { owners: vec![0, 1, 2, 3], pos_feats: pos.to_vec() };
        let y_f16 = m_f16.infer(&toks, &stress, &frames, 0).unwrap();
        let y_i8 = m_i8.infer(&toks, &stress, &frames, 0).unwrap();
        assert_eq!(y_f16.len(), 4 * 5);
        for (&a, &b) in y_f16.iter().zip(&y_i8) {
            assert!(a.is_finite() && b.is_finite());
            assert!((a - b).abs() < 1e-3, "a={a} b={b}");
        }
    }

    #[test]
    fn acoustic_rejects_malformed_and_oob_voice() {
        let mut bytes = make_synthetic_acoustic_bytes(QuantKind::F16);
        let model = AcousticModel::from_bytes(&bytes).unwrap();
        let frames = ExpandedFrames { owners: vec![0], pos_feats: vec![0.5, 0.5, 0.2] };
        assert!(matches!(
            model.infer(&[1], &[0], &frames, 2),
            Err(AcousticError::VoiceOutOfRange { .. })
        ));
        // A frame that belongs to a token that is not there.
        let stray = ExpandedFrames { owners: vec![1], ..frames };
        assert_eq!(model.infer(&[1], &[0], &stray, 0), Err(AcousticError::InvalidInputLength));
        bytes.pop();
        assert_eq!(AcousticModel::from_bytes(&bytes).unwrap_err(), AcousticError::TruncatedPayload);
    }
}
