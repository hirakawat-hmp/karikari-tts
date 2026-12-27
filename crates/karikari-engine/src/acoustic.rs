//! Zero-dependency `#![no_std]` runtime for the winning ADR-0006 acoustic model:
//! **Candidate B (Causal) `HybridConvRgLruBit158`**.
//!
//! Uses Track 4's Method-of-Four-Russians `ternary5_matvec` kernel for the 1.58-bit
//! pointwise FFN layers, `F16` weights for small layers (`DepthwiseConv1d`, per-loop
//! `RgLru`, `RmsNorm`, per-loop `FiLM`, embeddings), and either `F16` or per-row `I8`
//! for the 135-dim acoustic output head.

use alloc::vec;
use alloc::vec::Vec;

use karikari_core::QuantKind;
use karikari_core::quant::{f16_to_f32, ternary5_byte_len};

use crate::bitlinear::ternary5_matvec;
use crate::math::{expf, lnf, sqrtf};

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

#[derive(Debug, Clone)]
enum OutputHead {
    F16 { weight: Vec<f32>, bias: Vec<f32> },
    I8 { weight_i8: Vec<i8>, scales: Vec<f32>, bias: Vec<f32> },
}

/// Pure-Rust `no_std` runtime for `HybridConvRgLruBit158`.
#[derive(Debug, Clone)]
pub struct AcousticModel {
    pub config: AcousticConfig,
    pw_expand_packed: Vec<u8>,
    pw_expand_scale: f32,
    pw_project_packed: Vec<u8>,
    pw_project_scale: f32,
    tok_emb: Vec<f32>,
    stress_emb: Vec<f32>,
    voice_emb: Vec<f32>,
    frame_pos_weight: Vec<f32>,
    frame_pos_bias: Vec<f32>,
    dw_weight: Vec<f32>,
    dw_bias: Vec<f32>,
    rglrus: Vec<RgLruWeights>,
    norm_gamma: Vec<f32>,
    films: Vec<FilmWeights>,
    out_norm_gamma: Vec<f32>,
    head: OutputHead,
}

#[inline]
pub(crate) fn sigmoidf(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + expf(-x))
    } else {
        let e = expf(x);
        e / (1.0 + e)
    }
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
pub(crate) fn depthwise_conv1d_forward(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    seq_len: usize,
    channels: usize,
    kernel_size: usize,
    out: &mut [f32],
) {
    let pad = (kernel_size / 2) as isize;
    for t in 0..seq_len {
        let y_t = &mut out[t * channels..(t + 1) * channels];
        y_t.copy_from_slice(bias);
        for k in 0..kernel_size {
            let src_t = t as isize + k as isize - pad;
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
    state: &mut [f32],
    out: &mut [f32],
) {
    for t in 0..seq_len {
        let x_t = &x[t * channels..(t + 1) * channels];
        let y_t = &mut out[t * channels..(t + 1) * channels];
        for c in 0..channels {
            let xc = x_t[c];
            let r = sigmoidf(w.w_r[c] * xc + w.b_r[c]);
            let ig = sigmoidf(w.w_i[c] * xc + w.b_i[c]);
            let a = expf(w.neg_c_softplus_a[c] * r);
            let s = sqrtf((1.0 - a * a) + RGLRU_SQRT_EPS);
            let h = a * state[c] + s * (ig * xc);
            state[c] = h;
            y_t[c] = h;
        }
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

/// Runs the shared looped `DWConv + RgLru + RmsNorm + Ternary5 FFN + FiLM` trunk over `cur`.
#[allow(clippy::too_many_arguments)]
#[optimize(speed)]
pub(crate) fn run_hybrid_trunk(
    cur: &mut [f32],
    seq_len: usize,
    c: usize,
    h: usize,
    kernel_size: usize,
    num_loops: usize,
    dw_weight: &[f32],
    dw_bias: &[f32],
    rglrus: &[RgLruWeights],
    norm_gamma: &[f32],
    pw_expand_packed: &[u8],
    pw_expand_scale: f32,
    pw_project_packed: &[u8],
    pw_project_scale: f32,
    films: &[FilmWeights],
    out_norm_gamma: &[f32],
    out_normed: &mut [f32],
) {
    let total_c = seq_len * c;
    let mut dw_out = vec![0.0f32; total_c];
    let mut rg_out = vec![0.0f32; total_c];
    let mut rg_state = vec![0.0f32; c];
    let mut normed = vec![0.0f32; c];
    let mut hidden = vec![0.0f32; h];
    let mut proj = vec![0.0f32; c];

    for step in 0..num_loops {
        depthwise_conv1d_forward(cur, dw_weight, dw_bias, seq_len, c, kernel_size, &mut dw_out);
        rg_state.fill(0.0);
        rglru_forward(&dw_out, &rglrus[step], seq_len, c, &mut rg_state, &mut rg_out);
        let film = &films[step];

        for t in 0..seq_len {
            let base = t * c;
            for ch in 0..c {
                dw_out[base + ch] += rg_out[base + ch];
            }
            rmsnorm_frame(&dw_out[base..base + c], norm_gamma, &mut normed);
            ternary5_matvec(pw_expand_packed, pw_expand_scale, h, c, &normed, &mut hidden);
            for v in &mut hidden {
                *v *= sigmoidf(*v);
            }
            ternary5_matvec(pw_project_packed, pw_project_scale, c, h, &hidden, &mut proj);
            let dst = &mut cur[base..base + c];
            for ch in 0..c {
                dst[ch] += (1.0 + film.gamma[ch]) * proj[ch] + film.beta[ch];
            }
        }
    }

    for t in 0..seq_len {
        let base = t * c;
        rmsnorm_frame(&cur[base..base + c], out_norm_gamma, &mut out_normed[base..base + c]);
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
        cursor += 1;
        // Skip 5 reserved bytes.
        cursor += 5;

        if vocab_size == 0
            || stress_size == 0
            || num_voices == 0
            || channels == 0
            || hidden_dim == 0
            || kernel_size == 0
            || kernel_size % 2 == 0
            || num_loops == 0
            || acoustic_dim == 0
        {
            return Err(AcousticError::InvalidConfig);
        }

        let head_quant = match QuantKind::from_u8(raw_head_quant) {
            Some(QuantKind::F16) => QuantKind::F16,
            Some(QuantKind::I8) => QuantKind::I8,
            _ => return Err(AcousticError::UnsupportedHeadQuant(raw_head_quant)),
        };

        let exp_bytes = hidden_dim
            .checked_mul(ternary5_byte_len(channels))
            .ok_or(AcousticError::InvalidConfig)?;
        let pw_expand_packed = read_bytes(bytes, &mut cursor, exp_bytes)
            .ok_or(AcousticError::TruncatedPayload)?
            .to_vec();
        let pw_expand_scale =
            read_f32_le(bytes, &mut cursor).ok_or(AcousticError::TruncatedPayload)?;

        let proj_bytes = channels
            .checked_mul(ternary5_byte_len(hidden_dim))
            .ok_or(AcousticError::InvalidConfig)?;
        let pw_project_packed = read_bytes(bytes, &mut cursor, proj_bytes)
            .ok_or(AcousticError::TruncatedPayload)?
            .to_vec();
        let pw_project_scale =
            read_f32_le(bytes, &mut cursor).ok_or(AcousticError::TruncatedPayload)?;

        let tok_emb = read_f16_vec(bytes, &mut cursor, vocab_size * channels)
            .ok_or(AcousticError::TruncatedPayload)?;
        let stress_emb = read_f16_vec(bytes, &mut cursor, stress_size * channels)
            .ok_or(AcousticError::TruncatedPayload)?;
        let voice_emb = read_f16_vec(bytes, &mut cursor, num_voices * channels)
            .ok_or(AcousticError::TruncatedPayload)?;
        let frame_pos_weight = read_f16_vec(bytes, &mut cursor, channels * 3)
            .ok_or(AcousticError::TruncatedPayload)?;
        let frame_pos_bias =
            read_f16_vec(bytes, &mut cursor, channels).ok_or(AcousticError::TruncatedPayload)?;
        let dw_weight = read_f16_vec(bytes, &mut cursor, kernel_size * channels)
            .ok_or(AcousticError::TruncatedPayload)?;
        let dw_bias =
            read_f16_vec(bytes, &mut cursor, channels).ok_or(AcousticError::TruncatedPayload)?;

        let mut rglrus = Vec::with_capacity(num_loops);
        for _ in 0..num_loops {
            rglrus.push(
                read_rglru(bytes, &mut cursor, channels).ok_or(AcousticError::TruncatedPayload)?,
            );
        }

        let norm_gamma =
            read_f16_vec(bytes, &mut cursor, channels).ok_or(AcousticError::TruncatedPayload)?;

        let mut films = Vec::with_capacity(num_loops);
        for _ in 0..num_loops {
            let gamma = read_f16_vec(bytes, &mut cursor, channels)
                .ok_or(AcousticError::TruncatedPayload)?;
            let beta = read_f16_vec(bytes, &mut cursor, channels)
                .ok_or(AcousticError::TruncatedPayload)?;
            films.push(FilmWeights { gamma, beta });
        }

        let out_norm_gamma =
            read_f16_vec(bytes, &mut cursor, channels).ok_or(AcousticError::TruncatedPayload)?;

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

        Ok(Self {
            config: AcousticConfig {
                vocab_size,
                stress_size,
                num_voices,
                channels,
                hidden_dim,
                kernel_size,
                num_loops,
                acoustic_dim,
                head_quant,
            },
            pw_expand_packed,
            pw_expand_scale,
            pw_project_packed,
            pw_project_scale,
            tok_emb,
            stress_emb,
            voice_emb,
            frame_pos_weight,
            frame_pos_bias,
            dw_weight,
            dw_bias,
            rglrus,
            norm_gamma,
            films,
            out_norm_gamma,
            head,
        })
    }

    /// Runs full-utterance inference from frame-expanded inputs to `[num_frames, acoustic_dim]`.
    #[optimize(speed)]
    pub fn infer_frames(
        &self,
        frame_token_ids: &[u16],
        frame_stress: &[i8],
        frame_pos_feats: &[f32],
        voice_id: usize,
    ) -> Result<Vec<f32>, AcousticError> {
        let num_frames = frame_token_ids.len();
        if frame_stress.len() != num_frames || frame_pos_feats.len() != num_frames * 3 {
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
        let h = self.config.hidden_dim;
        let out_dim = self.config.acoustic_dim;
        let voice_vec = &self.voice_emb[voice_id * c..(voice_id + 1) * c];

        let mut cur = vec![0.0f32; num_frames * c];
        for t in 0..num_frames {
            let tid = (frame_token_ids[t] as usize).min(self.config.vocab_size - 1);
            let sid = (frame_stress[t].max(0) as usize).min(self.config.stress_size - 1);
            let te = &self.tok_emb[tid * c..(tid + 1) * c];
            let se = &self.stress_emb[sid * c..(sid + 1) * c];
            let p0 = frame_pos_feats[t * 3];
            let p1 = frame_pos_feats[t * 3 + 1];
            let p2 = frame_pos_feats[t * 3 + 2];
            let dst = &mut cur[t * c..(t + 1) * c];
            for ch in 0..c {
                let w_off = ch * 3;
                let pos_proj = self.frame_pos_weight[w_off] * p0
                    + self.frame_pos_weight[w_off + 1] * p1
                    + self.frame_pos_weight[w_off + 2] * p2
                    + self.frame_pos_bias[ch];
                dst[ch] = te[ch] + se[ch] + voice_vec[ch] + pos_proj;
            }
        }

        let mut normed_out = vec![0.0f32; num_frames * c];
        run_hybrid_trunk(
            &mut cur,
            num_frames,
            c,
            h,
            self.config.kernel_size,
            self.config.num_loops,
            &self.dw_weight,
            &self.dw_bias,
            &self.rglrus,
            &self.norm_gamma,
            &self.pw_expand_packed,
            self.pw_expand_scale,
            &self.pw_project_packed,
            self.pw_project_scale,
            &self.films,
            &self.out_norm_gamma,
            &mut normed_out,
        );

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
        let y_f16 = m_f16.infer_frames(&toks, &stress, &pos, 0).unwrap();
        let y_i8 = m_i8.infer_frames(&toks, &stress, &pos, 0).unwrap();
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
        assert!(matches!(
            model.infer_frames(&[1], &[0], &[0.5, 0.5, 0.2], 2),
            Err(AcousticError::VoiceOutOfRange { .. })
        ));
        bytes.pop();
        assert_eq!(AcousticModel::from_bytes(&bytes).unwrap_err(), AcousticError::TruncatedPayload);
    }
}
