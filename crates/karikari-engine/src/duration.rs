//! Zero-dependency `#![no_std]` runtime for the compact `DurationRgLruBit158` predictor
//! and `chibi-tts`-compatible frame expansion.

use alloc::vec;
use alloc::vec::Vec;

use karikari_core::g2p::{is_chibi_edge, is_chibi_phone};
use karikari_core::quant::ternary5_byte_len;

use crate::acoustic::{
    FilmWeights, RgLruWeights, read_bytes, read_f16_vec, read_f32_le, read_rglru, read_u16_le,
    run_hybrid_trunk,
};
use crate::math::{expf, lnf, roundf};

/// Fixed binary header size for `SectionKind::DurationModel`.
pub const DURATION_SECTION_HEADER_SIZE: usize = 24;

/// Architecture ID for `DurationRgLruBit158`.
pub const ARCH_DURATION_RGLRU_BIT158: u16 = 1;

const MAX_LOG_DUR: f32 = 5.993_961_3; // ln(401.0)
const MAX_TOTAL_FRAMES: usize = 16_384;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DurationError {
    TooShort,
    UnsupportedArch(u16),
    InvalidConfig,
    TruncatedPayload,
    InvalidInputLength,
    VoiceOutOfRange { voice_id: usize, num_voices: usize },
    InvalidSpeed,
    EmptyExpansion,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DurationConfig {
    pub vocab_size: usize,
    pub stress_size: usize,
    pub num_voices: usize,
    pub channels: usize,
    pub hidden_dim: usize,
    pub kernel_size: usize,
    pub num_loops: usize,
    pub out_dim: usize,
}

/// Frame-level inputs produced by expanding token-level durations.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpandedFrames {
    pub num_frames: usize,
    pub token_ids: Vec<u16>,
    pub stress: Vec<i8>,
    /// Flattened `[num_frames, 3]`: `[rel, 1 - rel, log1p(dur) / 4]`.
    pub pos_feats: Vec<f32>,
}

/// Pure-Rust `no_std` runtime for `DurationRgLruBit158` (~6 KB packed).
#[derive(Debug, Clone)]
pub struct DurationModel {
    pub config: DurationConfig,
    pw_expand_packed: Vec<u8>,
    pw_expand_scale: f32,
    pw_project_packed: Vec<u8>,
    pw_project_scale: f32,
    tok_emb: Vec<f32>,
    stress_emb: Vec<f32>,
    voice_emb: Vec<f32>,
    dw_weight: Vec<f32>,
    dw_bias: Vec<f32>,
    rglrus: Vec<RgLruWeights>,
    norm_gamma: Vec<f32>,
    films: Vec<FilmWeights>,
    out_norm_gamma: Vec<f32>,
    head_weight: Vec<f32>,
    head_bias: Vec<f32>,
}

impl DurationModel {
    #[optimize(size)]
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DurationError> {
        if bytes.len() < DURATION_SECTION_HEADER_SIZE {
            return Err(DurationError::TooShort);
        }
        let mut cursor = 0usize;
        let arch_id = read_u16_le(bytes, &mut cursor).ok_or(DurationError::TooShort)?;
        if arch_id != ARCH_DURATION_RGLRU_BIT158 {
            return Err(DurationError::UnsupportedArch(arch_id));
        }
        let vocab_size = read_u16_le(bytes, &mut cursor).ok_or(DurationError::TooShort)? as usize;
        let stress_size = read_u16_le(bytes, &mut cursor).ok_or(DurationError::TooShort)? as usize;
        let num_voices = read_u16_le(bytes, &mut cursor).ok_or(DurationError::TooShort)? as usize;
        let channels = read_u16_le(bytes, &mut cursor).ok_or(DurationError::TooShort)? as usize;
        let hidden_dim = read_u16_le(bytes, &mut cursor).ok_or(DurationError::TooShort)? as usize;
        let kernel_size = read_u16_le(bytes, &mut cursor).ok_or(DurationError::TooShort)? as usize;
        let num_loops = read_u16_le(bytes, &mut cursor).ok_or(DurationError::TooShort)? as usize;
        let out_dim = read_u16_le(bytes, &mut cursor).ok_or(DurationError::TooShort)? as usize;
        // Skip 6 reserved bytes.
        cursor += 6;

        if vocab_size == 0
            || stress_size == 0
            || num_voices == 0
            || channels == 0
            || hidden_dim == 0
            || kernel_size == 0
            || kernel_size % 2 == 0
            || num_loops == 0
            || out_dim != 2
        {
            return Err(DurationError::InvalidConfig);
        }

        let exp_bytes = hidden_dim
            .checked_mul(ternary5_byte_len(channels))
            .ok_or(DurationError::InvalidConfig)?;
        let pw_expand_packed = read_bytes(bytes, &mut cursor, exp_bytes)
            .ok_or(DurationError::TruncatedPayload)?
            .to_vec();
        let pw_expand_scale =
            read_f32_le(bytes, &mut cursor).ok_or(DurationError::TruncatedPayload)?;

        let proj_bytes = channels
            .checked_mul(ternary5_byte_len(hidden_dim))
            .ok_or(DurationError::InvalidConfig)?;
        let pw_project_packed = read_bytes(bytes, &mut cursor, proj_bytes)
            .ok_or(DurationError::TruncatedPayload)?
            .to_vec();
        let pw_project_scale =
            read_f32_le(bytes, &mut cursor).ok_or(DurationError::TruncatedPayload)?;

        let tok_emb =
            read_f16_vec(bytes, &mut cursor, vocab_size * channels).ok_or(AcousticTrunc)?;
        let stress_emb = read_f16_vec(bytes, &mut cursor, stress_size * channels)
            .ok_or(DurationError::TruncatedPayload)?;
        let voice_emb = read_f16_vec(bytes, &mut cursor, num_voices * channels)
            .ok_or(DurationError::TruncatedPayload)?;
        let dw_weight = read_f16_vec(bytes, &mut cursor, kernel_size * channels)
            .ok_or(DurationError::TruncatedPayload)?;
        let dw_bias =
            read_f16_vec(bytes, &mut cursor, channels).ok_or(DurationError::TruncatedPayload)?;

        let mut rglrus = Vec::with_capacity(num_loops);
        for _ in 0..num_loops {
            rglrus.push(
                read_rglru(bytes, &mut cursor, channels).ok_or(DurationError::TruncatedPayload)?,
            );
        }
        let norm_gamma =
            read_f16_vec(bytes, &mut cursor, channels).ok_or(DurationError::TruncatedPayload)?;

        let mut films = Vec::with_capacity(num_loops);
        for _ in 0..num_loops {
            let gamma = read_f16_vec(bytes, &mut cursor, channels)
                .ok_or(DurationError::TruncatedPayload)?;
            let beta = read_f16_vec(bytes, &mut cursor, channels)
                .ok_or(DurationError::TruncatedPayload)?;
            films.push(FilmWeights { gamma, beta });
        }

        let out_norm_gamma =
            read_f16_vec(bytes, &mut cursor, channels).ok_or(DurationError::TruncatedPayload)?;
        let head_weight = read_f16_vec(bytes, &mut cursor, out_dim * channels)
            .ok_or(DurationError::TruncatedPayload)?;
        let head_bias =
            read_f16_vec(bytes, &mut cursor, out_dim).ok_or(DurationError::TruncatedPayload)?;

        Ok(Self {
            config: DurationConfig {
                vocab_size,
                stress_size,
                num_voices,
                channels,
                hidden_dim,
                kernel_size,
                num_loops,
                out_dim,
            },
            pw_expand_packed,
            pw_expand_scale,
            pw_project_packed,
            pw_project_scale,
            tok_emb,
            stress_emb,
            voice_emb,
            dw_weight,
            dw_bias,
            rglrus,
            norm_gamma,
            films,
            out_norm_gamma,
            head_weight,
            head_bias,
        })
    }

    /// Predicts raw `[seq_len, 2]` logits (`[log1p_dur, present_logit]`).
    #[optimize(speed)]
    pub fn infer_logits(
        &self,
        token_ids: &[u16],
        stress: &[i8],
        voice_id: usize,
    ) -> Result<Vec<f32>, DurationError> {
        let n = token_ids.len();
        if stress.len() != n {
            return Err(DurationError::InvalidInputLength);
        }
        if voice_id >= self.config.num_voices {
            return Err(DurationError::VoiceOutOfRange {
                voice_id,
                num_voices: self.config.num_voices,
            });
        }
        if n == 0 {
            return Ok(Vec::new());
        }

        let c = self.config.channels;
        let h = self.config.hidden_dim;
        let voice_vec = &self.voice_emb[voice_id * c..(voice_id + 1) * c];

        let mut cur = vec![0.0f32; n * c];
        for i in 0..n {
            let tid = (token_ids[i] as usize).min(self.config.vocab_size - 1);
            let sid = (stress[i].max(0) as usize).min(self.config.stress_size - 1);
            let te = &self.tok_emb[tid * c..(tid + 1) * c];
            let se = &self.stress_emb[sid * c..(sid + 1) * c];
            let dst = &mut cur[i * c..(i + 1) * c];
            for ch in 0..c {
                dst[ch] = te[ch] + se[ch] + voice_vec[ch];
            }
        }

        let mut normed_out = vec![0.0f32; n * c];
        run_hybrid_trunk(
            &mut cur,
            n,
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

        let mut out = vec![0.0f32; n * 2];
        for i in 0..n {
            let x_i = &normed_out[i * c..(i + 1) * c];
            for o in 0..2 {
                let w_row = &self.head_weight[o * c..(o + 1) * c];
                let mut acc = self.head_bias[o];
                for ch in 0..c {
                    acc += w_row[ch] * x_i[ch];
                }
                out[i * 2 + o] = acc;
            }
        }
        Ok(out)
    }

    /// Predicts integer frame durations (`u16`) per token respecting `speed` (`> 0.0`).
    #[optimize(speed)]
    pub fn predict_durations(
        &self,
        token_ids: &[u16],
        stress: &[i8],
        voice_id: usize,
        speed: f32,
    ) -> Result<Vec<u16>, DurationError> {
        if !(speed.is_finite() && speed > 0.05 && speed <= 4.0) {
            return Err(DurationError::InvalidSpeed);
        }
        let logits = self.infer_logits(token_ids, stress, voice_id)?;
        let n = token_ids.len();
        let mut durations = Vec::with_capacity(n);
        for i in 0..n {
            let d0 = logits[i * 2].clamp(0.0, MAX_LOG_DUR);
            let d1 = logits[i * 2 + 1];
            let raw_frames = (expf(d0) - 1.0).max(0.0) / speed;
            let frames = roundf(raw_frames).clamp(1.0, 400.0) as u16;
            let tid = token_ids[i];
            let present = is_chibi_phone(tid) || is_chibi_edge(tid) || d1 > 0.0;
            durations.push(if present { frames } else { 0 });
        }
        Ok(durations)
    }
}

struct AcousticTrunc;
impl From<AcousticTrunc> for DurationError {
    fn from(_: AcousticTrunc) -> Self {
        Self::TruncatedPayload
    }
}

/// Expands token-level `(token_ids, stress, durations)` into frame-aligned acoustic inputs.
#[optimize(speed)]
pub fn expand_frames(
    token_ids: &[u16],
    stress: &[i8],
    durations: &[u16],
) -> Result<ExpandedFrames, DurationError> {
    if token_ids.len() != stress.len() || token_ids.len() != durations.len() {
        return Err(DurationError::InvalidInputLength);
    }
    let total_frames: usize = durations.iter().map(|&d| d as usize).sum();
    if total_frames == 0 || total_frames > MAX_TOTAL_FRAMES {
        return Err(DurationError::EmptyExpansion);
    }

    let mut out_toks = Vec::with_capacity(total_frames);
    let mut out_stress = Vec::with_capacity(total_frames);
    let mut pos_feats = Vec::with_capacity(total_frames * 3);

    for i in 0..token_ids.len() {
        let dur = durations[i] as usize;
        if dur == 0 {
            continue;
        }
        let dur_f = dur as f32;
        let log_dur = lnf(1.0 + dur_f) * 0.25;
        for offset in 0..dur {
            let rel = (offset as f32 + 0.5) / dur_f;
            out_toks.push(token_ids[i]);
            out_stress.push(stress[i]);
            pos_feats.push(rel);
            pos_feats.push(1.0 - rel);
            pos_feats.push(log_dur);
        }
    }

    Ok(ExpandedFrames {
        num_frames: total_frames,
        token_ids: out_toks,
        stress: out_stress,
        pos_feats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use karikari_core::g2p::{CHIBI_BOS, CHIBI_EOS, CHIBI_PAUSE};
    use karikari_core::quant::{f32_to_f16, pack_ternary5};

    fn make_synthetic_duration_bytes() -> Vec<u8> {
        let vocab = 53usize;
        let stress = 4usize;
        let voices = 2usize;
        let c = 8usize;
        let h = 16usize;
        let k = 3usize;
        let loops = 2usize;

        let mut buf = Vec::new();
        buf.extend_from_slice(&ARCH_DURATION_RGLRU_BIT158.to_le_bytes());
        buf.extend_from_slice(&(vocab as u16).to_le_bytes());
        buf.extend_from_slice(&(stress as u16).to_le_bytes());
        buf.extend_from_slice(&(voices as u16).to_le_bytes());
        buf.extend_from_slice(&(c as u16).to_le_bytes());
        buf.extend_from_slice(&(h as u16).to_le_bytes());
        buf.extend_from_slice(&(k as u16).to_le_bytes());
        buf.extend_from_slice(&(loops as u16).to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&[0u8; 6]);

        for _ in 0..h {
            buf.extend_from_slice(&pack_ternary5(&vec![0i8; c]));
        }
        buf.extend_from_slice(&0.5f32.to_le_bytes());
        for _ in 0..c {
            buf.extend_from_slice(&pack_ternary5(&vec![0i8; h]));
        }
        buf.extend_from_slice(&0.5f32.to_le_bytes());

        let push_f16 = |dst: &mut Vec<u8>, n: usize, val: f32| {
            let b = f32_to_f16(val).to_le_bytes();
            for _ in 0..n {
                dst.extend_from_slice(&b);
            }
        };
        push_f16(&mut buf, vocab * c, 0.1);
        push_f16(&mut buf, stress * c, 0.0);
        push_f16(&mut buf, voices * c, 0.0);
        push_f16(&mut buf, k * c, 0.1);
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
        push_f16(&mut buf, 2 * c, 0.0);
        // log1p(8) ≈ 2.197 -> ~8 frames, present_logit = -1.0 -> pauses omitted
        buf.extend_from_slice(&f32_to_f16(2.197).to_le_bytes());
        buf.extend_from_slice(&f32_to_f16(-1.0).to_le_bytes());
        buf
    }

    #[test]
    fn duration_predicts_and_expands_respecting_speed() {
        let model = DurationModel::from_bytes(&make_synthetic_duration_bytes()).unwrap();
        let toks = [CHIBI_BOS, 8, CHIBI_PAUSE, 9, CHIBI_EOS];
        let stress = [0i8, 1, 0, 2, 0];
        let d1 = model.predict_durations(&toks, &stress, 0, 1.0).unwrap();
        let d2 = model.predict_durations(&toks, &stress, 0, 2.0).unwrap();
        assert_eq!(d1[2], 0); // pause suppressed because present_logit < 0
        assert!(d1[1] >= 7 && d1[1] <= 9);
        assert!(d2[1] < d1[1]);

        let exp = expand_frames(&toks, &stress, &d1).unwrap();
        assert_eq!(exp.num_frames, d1.iter().map(|&x| x as usize).sum::<usize>());
        assert_eq!(exp.pos_feats.len(), exp.num_frames * 3);
    }
}
