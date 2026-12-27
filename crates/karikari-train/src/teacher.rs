//! Zero-dependency pure-Rust `simulacra-inc/chibi-tts` teacher inference & `KKTC` cache dumper.
//!
//! Loads `model.safetensors` directly via `crate::safetensors::SafeTensors` and runs the exact
//! `chibi-tts` 4.5M-parameter Transformer forward pass (encoder -> duration predictor -> frame
//! expansion -> prosody stack -> acoustic stack -> source-filter linear heads) to produce
//! 135-dim acoustic distillation targets (`TeacherCacheRecord`) without PyTorch.

use std::fmt;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

pub use karikari_core::g2p::{
    CHIBI_BOS, CHIBI_EOS, CHIBI_EXCLAMATION, CHIBI_PAD, CHIBI_PAUSE, CHIBI_PITCH_FALL,
    CHIBI_PITCH_HIGH, CHIBI_PITCH_LOW, CHIBI_PITCH_NONE, CHIBI_QUESTION, CHIBI_SP,
    CHIBI_STRESS_SIZE, CHIBI_SYMBOLS, CHIBI_UNK, CHIBI_VOCAB_SIZE, CHIBI_VOICES_DEFAULT,
    chibi_symbol_id, devoice_v2, is_chibi_edge, is_chibi_phone, is_chibi_voiced_vowel,
    katakana_phrases_to_chibi_input,
};
use karikari_core::{ACOUSTIC_DIM, HARMONIC_DIM, NOISE_DIM};

use crate::safetensors::{
    SafeTensors, SafeTensorsError, TeacherCacheError, TeacherCacheRecord, parse_corpus_line,
};
use crate::simd::{Layout, gemm_add, softmax};

// --- Pure-Rust ChibiTTS Forward Engine ---

#[derive(Debug, Clone)]
pub enum TeacherError {
    Io(String),
    SafeTensors(SafeTensorsError),
    MissingTensor(String),
    ShapeMismatch { name: String, expected: Vec<usize>, actual: Vec<usize> },
    InvalidInput(String),
    Cache(TeacherCacheError),
}

impl fmt::Display for TeacherError {
    #[optimize(size)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::SafeTensors(e) => write!(f, "safetensors error: {e}"),
            Self::MissingTensor(name) => write!(f, "missing tensor: {name}"),
            Self::ShapeMismatch { name, expected, actual } => {
                write!(f, "tensor '{name}' shape mismatch: expected {expected:?}, got {actual:?}")
            }
            Self::InvalidInput(msg) => write!(f, "invalid teacher input: {msg}"),
            Self::Cache(e) => write!(f, "teacher cache error: {e}"),
        }
    }
}

impl std::error::Error for TeacherError {}

impl From<SafeTensorsError> for TeacherError {
    fn from(value: SafeTensorsError) -> Self {
        Self::SafeTensors(value)
    }
}

impl From<TeacherCacheError> for TeacherError {
    fn from(value: TeacherCacheError) -> Self {
        Self::Cache(value)
    }
}

/// Configuration for the `chibi-tts` teacher model.
#[derive(Debug, Clone, Copy)]
pub struct TeacherConfig {
    pub vocab_size: usize,
    pub stress_size: usize,
    pub num_voices: usize,
    pub channels: usize,
    pub heads: usize,
    pub feedforward: usize,
    pub kernel: usize,
    pub encoder_layers: usize,
    pub prosody_layers: usize,
    pub acoustic_layers: usize,
    pub predictor_channels: usize,
    pub max_frames: usize,
}

impl TeacherConfig {
    /// Default configuration matching `simulacra-inc/chibi-tts` (`chibi-tts-small` v0.1.0).
    pub const fn chibi_small() -> Self {
        Self {
            vocab_size: CHIBI_VOCAB_SIZE,
            stress_size: CHIBI_STRESS_SIZE,
            num_voices: CHIBI_VOICES_DEFAULT,
            channels: 192,
            heads: 4,
            feedforward: 640,
            kernel: 7,
            encoder_layers: 4,
            prosody_layers: 2,
            acoustic_layers: 5,
            predictor_channels: 128,
            max_frames: 3000,
        }
    }
}

struct LayerNormWeights {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct LinearWeights {
    in_dim: usize,
    out_dim: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct Conv1dWeights {
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    /// Layout `[out_ch, in_ch, kernel]` as stored by PyTorch `nn.Conv1d`.
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct DepthwiseConvWeights {
    channels: usize,
    kernel: usize,
    /// Transposed to `[kernel, channels]` for contiguous channel-major loops.
    weight_kc: Vec<f32>,
    bias: Vec<f32>,
}

struct TeacherBlock {
    norm1: LayerNormWeights,
    qkv: LinearWeights,
    attn_out: LinearWeights,
    norm2: LayerNormWeights,
    depthwise: DepthwiseConvWeights,
    expand: LinearWeights,
    project: LinearWeights,
}

struct TeacherStack {
    blocks: Vec<TeacherBlock>,
    norm: LayerNormWeights,
}

struct DurationPredictor {
    conv1: Conv1dWeights,
    norm1: LayerNormWeights,
    conv2: Conv1dWeights,
    norm2: LayerNormWeights,
    out: LinearWeights,
}

/// Pure-Rust forward-only `simulacra-inc/chibi-tts` teacher model.
pub struct ChibiTtsTeacher {
    pub config: TeacherConfig,
    tokens: Vec<f32>,
    stress: Vec<f32>,
    voices: Vec<f32>,
    encoder: TeacherStack,
    duration: DurationPredictor,
    frame_voices: Vec<f32>,
    frame_position: LinearWeights,
    prosody_stack: TeacherStack,
    prosody_head: LinearWeights,
    prosody_projection: LinearWeights,
    acoustic_stack: TeacherStack,
    vocoder_harmonic: LinearWeights,
    vocoder_noise: LinearWeights,
}

#[inline]
fn load_tensor_checked(
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>, TeacherError> {
    let view = st.tensor(name).ok_or_else(|| TeacherError::MissingTensor(name.to_string()))?;
    if view.shape != expected_shape {
        return Err(TeacherError::ShapeMismatch {
            name: name.to_string(),
            expected: expected_shape.to_vec(),
            actual: view.shape.to_vec(),
        });
    }
    Ok(view.to_f32_vec()?)
}

fn load_ln(
    st: &SafeTensors<'_>,
    prefix: &str,
    dim: usize,
) -> Result<LayerNormWeights, TeacherError> {
    Ok(LayerNormWeights {
        weight: load_tensor_checked(st, &format!("{prefix}.weight"), &[dim])?,
        bias: load_tensor_checked(st, &format!("{prefix}.bias"), &[dim])?,
    })
}

fn load_linear(
    st: &SafeTensors<'_>,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
) -> Result<LinearWeights, TeacherError> {
    Ok(LinearWeights {
        in_dim,
        out_dim,
        weight: load_tensor_checked(st, &format!("{prefix}.weight"), &[out_dim, in_dim])?,
        bias: load_tensor_checked(st, &format!("{prefix}.bias"), &[out_dim])?,
    })
}

fn load_conv1d(
    st: &SafeTensors<'_>,
    prefix: &str,
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
) -> Result<Conv1dWeights, TeacherError> {
    Ok(Conv1dWeights {
        in_ch,
        out_ch,
        kernel,
        weight: load_tensor_checked(st, &format!("{prefix}.weight"), &[out_ch, in_ch, kernel])?,
        bias: load_tensor_checked(st, &format!("{prefix}.bias"), &[out_ch])?,
    })
}

fn load_dw_conv(
    st: &SafeTensors<'_>,
    prefix: &str,
    channels: usize,
    kernel: usize,
) -> Result<DepthwiseConvWeights, TeacherError> {
    let raw = load_tensor_checked(st, &format!("{prefix}.weight"), &[channels, 1, kernel])?;
    let bias = load_tensor_checked(st, &format!("{prefix}.bias"), &[channels])?;
    let mut weight_kc = vec![0.0f32; kernel * channels];
    for c in 0..channels {
        for k in 0..kernel {
            weight_kc[k * channels + c] = raw[c * kernel + k];
        }
    }
    Ok(DepthwiseConvWeights { channels, kernel, weight_kc, bias })
}

fn load_stack(
    st: &SafeTensors<'_>,
    prefix: &str,
    layers: usize,
    cfg: &TeacherConfig,
) -> Result<TeacherStack, TeacherError> {
    let mut blocks = Vec::with_capacity(layers);
    for idx in 0..layers {
        let bp = format!("{prefix}.blocks.{idx}");
        blocks.push(TeacherBlock {
            norm1: load_ln(st, &format!("{bp}.norm1"), cfg.channels)?,
            qkv: load_linear(st, &format!("{bp}.attention.qkv"), cfg.channels, 3 * cfg.channels)?,
            attn_out: load_linear(st, &format!("{bp}.attention.out"), cfg.channels, cfg.channels)?,
            norm2: load_ln(st, &format!("{bp}.norm2"), cfg.channels)?,
            depthwise: load_dw_conv(st, &format!("{bp}.depthwise"), cfg.channels, cfg.kernel)?,
            expand: load_linear(st, &format!("{bp}.expand"), cfg.channels, cfg.feedforward)?,
            project: load_linear(st, &format!("{bp}.project"), cfg.feedforward, cfg.channels)?,
        });
    }
    let norm = load_ln(st, &format!("{prefix}.norm"), cfg.channels)?;
    Ok(TeacherStack { blocks, norm })
}

impl ChibiTtsTeacher {
    /// Loads a `chibi-tts` teacher model from raw `.safetensors` bytes with the given config.
    #[optimize(size)]
    pub fn from_safetensors_bytes(
        bytes: &[u8],
        config: TeacherConfig,
    ) -> Result<Self, TeacherError> {
        let st = SafeTensors::parse(bytes)?;
        let c = config.channels;
        let p = config.predictor_channels;

        let tokens = load_tensor_checked(&st, "tokens.weight", &[config.vocab_size, c])?;
        let stress = load_tensor_checked(&st, "stress.weight", &[config.stress_size, c])?;
        let voices = load_tensor_checked(&st, "voices.weight", &[config.num_voices, c])?;
        let encoder = load_stack(&st, "encoder", config.encoder_layers, &config)?;
        let duration = DurationPredictor {
            conv1: load_conv1d(&st, "duration.conv1", c, p, 3)?,
            norm1: load_ln(&st, "duration.norm1", p)?,
            conv2: load_conv1d(&st, "duration.conv2", p, p, 3)?,
            norm2: load_ln(&st, "duration.norm2", p)?,
            out: load_linear(&st, "duration.out", p, 2)?,
        };
        let frame_voices =
            load_tensor_checked(&st, "frame_voices.weight", &[config.num_voices, c])?;
        let frame_position = load_linear(&st, "frame_position", 3, c)?;
        let prosody_stack = load_stack(&st, "prosody_stack", config.prosody_layers, &config)?;
        let prosody_head = load_linear(&st, "prosody_head", c, 3)?;
        let prosody_projection = load_linear(&st, "prosody_projection", 3, c)?;
        let acoustic_stack = load_stack(&st, "acoustic_stack", config.acoustic_layers, &config)?;
        let vocoder_harmonic = load_linear(&st, "vocoder.harmonic", c, HARMONIC_DIM)?;
        let vocoder_noise = load_linear(&st, "vocoder.noise", c, NOISE_DIM)?;

        Ok(Self {
            config,
            tokens,
            stress,
            voices,
            encoder,
            duration,
            frame_voices,
            frame_position,
            prosody_stack,
            prosody_head,
            prosody_projection,
            acoustic_stack,
            vocoder_harmonic,
            vocoder_noise,
        })
    }

    /// Loads `simulacra-inc/chibi-tts` (`chibi-tts-small`) from a `.safetensors` file path.
    #[optimize(size)]
    pub fn from_safetensors_file(path: &Path) -> Result<Self, TeacherError> {
        let bytes = std::fs::read(path).map_err(|e| TeacherError::Io(e.to_string()))?;
        Self::from_safetensors_bytes(&bytes, TeacherConfig::chibi_small())
    }

    /// Runs full `chibi-tts` forward inference and returns a `TeacherCacheRecord`
    /// containing predicted durations and exact 135-dim acoustic frames.
    #[optimize(speed)]
    pub fn synthesize_features(
        &self,
        token_ids: &[u16],
        stress: &[i8],
        voice_id: u16,
        speed: f32,
    ) -> Result<TeacherCacheRecord, TeacherError> {
        let n = token_ids.len();
        if n == 0 || stress.len() != n {
            return Err(TeacherError::InvalidInput(
                "token_ids and stress must be non-empty and equal length".to_string(),
            ));
        }
        if (voice_id as usize) >= self.config.num_voices {
            return Err(TeacherError::InvalidInput(format!(
                "voice_id {voice_id} out of range (num_voices={})",
                self.config.num_voices
            )));
        }
        if !speed.is_finite() || !(0.25..=4.0).contains(&speed) {
            return Err(TeacherError::InvalidInput(format!("invalid speed: {speed}")));
        }

        let c = self.config.channels;
        let voice_emb = &self.voices[voice_id as usize * c..(voice_id as usize + 1) * c];

        // 1. Token + stress + voice embeddings
        let mut x = vec![0.0f32; n * c];
        for i in 0..n {
            let tid = token_ids[i] as usize;
            let sid = stress[i] as usize;
            if tid >= self.config.vocab_size || sid >= self.config.stress_size {
                return Err(TeacherError::InvalidInput(format!(
                    "token_id {tid} or stress {sid} out of bounds at index {i}"
                )));
            }
            let te = &self.tokens[tid * c..(tid + 1) * c];
            let se = &self.stress[sid * c..(sid + 1) * c];
            let dst = &mut x[i * c..(i + 1) * c];
            for ch in 0..c {
                dst[ch] = te[ch] + se[ch] + voice_emb[ch];
            }
        }

        // 2. Encoder stack
        let hidden = self.run_stack(&self.encoder, &x, n);

        // 3. Duration prediction
        let dur_logits = self.run_duration_predictor(&hidden, n);
        let max_log_dur = 401.0f32.ln();
        let mut durations = Vec::with_capacity(n);
        let mut total_frames = 0usize;
        for i in 0..n {
            let d0 = dur_logits[i * 2].clamp(0.0, max_log_dur);
            let d1 = dur_logits[i * 2 + 1];
            let frames = (d0.exp_m1() / speed).round().max(1.0) as u16;
            let tid = token_ids[i];
            let present = is_chibi_phone(tid) || is_chibi_edge(tid) || d1 > 0.0;
            let dur = if present { frames } else { 0 };
            durations.push(dur);
            total_frames += dur as usize;
        }
        if total_frames == 0 || total_frames > self.config.max_frames {
            return Err(TeacherError::InvalidInput(format!(
                "predicted frame count {total_frames} outside 1..={}",
                self.config.max_frames
            )));
        }

        // 4. Frame expansion + frame_position + frame_voices
        let frame_voice_emb =
            &self.frame_voices[voice_id as usize * c..(voice_id as usize + 1) * c];
        let mut expanded = vec![0.0f32; total_frames * c];
        let mut frame_owner_tok = Vec::with_capacity(total_frames);
        let mut pos_feats = vec![0.0f32; total_frames * 3];

        let mut f_idx = 0usize;
        for i in 0..n {
            let dur = durations[i] as usize;
            if dur == 0 {
                continue;
            }
            let h_i = &hidden[i * c..(i + 1) * c];
            let dur_f = dur as f32;
            let log_dur = (1.0 + dur_f).ln() / 4.0;
            for offset in 0..dur {
                let rel = (offset as f32 + 0.5) / dur_f;
                pos_feats[f_idx * 3] = rel;
                pos_feats[f_idx * 3 + 1] = 1.0 - rel;
                pos_feats[f_idx * 3 + 2] = log_dur;
                let dst = &mut expanded[f_idx * c..(f_idx + 1) * c];
                for ch in 0..c {
                    dst[ch] = h_i[ch] + frame_voice_emb[ch];
                }
                frame_owner_tok.push(token_ids[i]);
                f_idx += 1;
            }
        }
        let mut pos_proj = vec![0.0f32; total_frames * c];
        linear_forward(&self.frame_position, &pos_feats, total_frames, &mut pos_proj);
        for i in 0..expanded.len() {
            expanded[i] += pos_proj[i];
        }

        // 5. Prosody stack -> prosody head -> vowel voicing override -> hard_prosody
        let prosody_hidden = self.run_stack(&self.prosody_stack, &expanded, total_frames);
        let mut prosody = vec![0.0f32; total_frames * 3];
        linear_forward(&self.prosody_head, &prosody_hidden, total_frames, &mut prosody);

        let mut hard_prosody = vec![0.0f32; total_frames * 3];
        for t in 0..total_frames {
            let log_f0 = prosody[t * 3];
            let mut voiced_logit = prosody[t * 3 + 1];
            if is_chibi_voiced_vowel(frame_owner_tok[t]) {
                voiced_logit = voiced_logit.max(2.0);
            }
            let energy = prosody[t * 3 + 2];
            hard_prosody[t * 3] = log_f0.clamp(-2.0, 1.8);
            hard_prosody[t * 3 + 1] = if voiced_logit > 0.0 { 1.0 } else { 0.0 };
            hard_prosody[t * 3 + 2] = energy.clamp(-4.5, 3.0);
        }

        // 6. Acoustic stack conditioned on prosody_projection(hard_prosody)
        let mut acoustic_in = vec![0.0f32; total_frames * c];
        linear_forward(&self.prosody_projection, &hard_prosody, total_frames, &mut acoustic_in);
        for i in 0..acoustic_in.len() {
            acoustic_in[i] += prosody_hidden[i];
        }
        let acoustic_hidden = self.run_stack(&self.acoustic_stack, &acoustic_in, total_frames);

        // 7. Vocoder linear heads -> 135-dim acoustic frames
        let mut harmonic = vec![0.0f32; total_frames * HARMONIC_DIM];
        let mut noise = vec![0.0f32; total_frames * NOISE_DIM];
        linear_forward(&self.vocoder_harmonic, &acoustic_hidden, total_frames, &mut harmonic);
        linear_forward(&self.vocoder_noise, &acoustic_hidden, total_frames, &mut noise);

        let mut frames_135 = vec![0.0f32; total_frames * ACOUSTIC_DIM];
        for t in 0..total_frames {
            let dst = &mut frames_135[t * ACOUSTIC_DIM..(t + 1) * ACOUSTIC_DIM];
            dst[..HARMONIC_DIM]
                .copy_from_slice(&harmonic[t * HARMONIC_DIM..(t + 1) * HARMONIC_DIM]);
            dst[HARMONIC_DIM..HARMONIC_DIM + NOISE_DIM]
                .copy_from_slice(&noise[t * NOISE_DIM..(t + 1) * NOISE_DIM]);
            dst[ACOUSTIC_DIM - 1] = prosody[t * 3];
        }

        Ok(TeacherCacheRecord {
            voice_id,
            token_ids: token_ids.to_vec(),
            stress: stress.to_vec(),
            durations,
            frames_135,
        })
    }

    #[optimize(speed)]
    fn run_duration_predictor(&self, hidden: &[f32], seq_len: usize) -> Vec<f32> {
        let p = self.config.predictor_channels;
        let mut h1 = vec![0.0f32; seq_len * p];
        conv1d_forward(&self.duration.conv1, hidden, seq_len, &mut h1);
        for v in &mut h1 {
            *v = gelu_exact(*v);
        }
        let mut n1 = vec![0.0f32; seq_len * p];
        layer_norm_forward(&self.duration.norm1, &h1, seq_len, p, &mut n1);

        let mut h2 = vec![0.0f32; seq_len * p];
        conv1d_forward(&self.duration.conv2, &n1, seq_len, &mut h2);
        for v in &mut h2 {
            *v = gelu_exact(*v);
        }
        let mut n2 = vec![0.0f32; seq_len * p];
        layer_norm_forward(&self.duration.norm2, &h2, seq_len, p, &mut n2);

        let mut out = vec![0.0f32; seq_len * 2];
        linear_forward(&self.duration.out, &n2, seq_len, &mut out);
        out
    }

    #[optimize(speed)]
    fn run_stack(&self, stack: &TeacherStack, input: &[f32], seq_len: usize) -> Vec<f32> {
        let c = self.config.channels;
        let heads = self.config.heads;
        let head_dim = c / heads;
        let half = head_dim / 2;

        // Build RoPE sin/cos tables `[seq_len, head_dim / 2]`
        let mut inv_freq = vec![0.0f32; half];
        for (k, slot) in inv_freq.iter_mut().enumerate() {
            *slot = 1.0 / 10000.0f32.powf((2 * k) as f32 / (head_dim as f32));
        }
        let mut rope_cos = vec![0.0f32; seq_len * half];
        let mut rope_sin = vec![0.0f32; seq_len * half];
        for t in 0..seq_len {
            let tf = t as f32;
            for k in 0..half {
                let angle = tf * inv_freq[k];
                rope_cos[t * half + k] = angle.cos();
                rope_sin[t * half + k] = angle.sin();
            }
        }

        let mut x = input.to_vec();
        let mut normed = vec![0.0f32; seq_len * c];
        let mut qkv = vec![0.0f32; seq_len * 3 * c];
        let mut attn_ctx = vec![0.0f32; seq_len * c];
        let mut attn_proj = vec![0.0f32; seq_len * c];
        let mut dw_out = vec![0.0f32; seq_len * c];
        let mut ff_mid = vec![0.0f32; seq_len * self.config.feedforward];
        let mut ff_out = vec![0.0f32; seq_len * c];
        let mut scores = vec![0.0f32; seq_len * seq_len];
        let [mut queries, mut keys, mut values, mut mixed] =
            [(); 4].map(|()| vec![0.0f32; seq_len * head_dim]);
        let scale = 1.0 / (head_dim as f32).sqrt();

        for blk in &stack.blocks {
            // Self-attention with RoPE
            layer_norm_forward(&blk.norm1, &x, seq_len, c, &mut normed);
            linear_forward(&blk.qkv, &normed, seq_len, &mut qkv);

            // Apply RoPE in-place to Q and K inside qkv `[seq_len, 3, heads, head_dim]`
            for t in 0..seq_len {
                let c_row = &rope_cos[t * half..(t + 1) * half];
                let s_row = &rope_sin[t * half..(t + 1) * half];
                let base_t = t * 3 * c;
                for qk in 0..2 {
                    let base_qk = base_t + qk * c;
                    for h in 0..heads {
                        let base_h = base_qk + h * head_dim;
                        for k in 0..half {
                            let a = qkv[base_h + 2 * k];
                            let b = qkv[base_h + 2 * k + 1];
                            let cs = c_row[k];
                            let sn = s_row[k];
                            qkv[base_h + 2 * k] = a * cs - b * sn;
                            qkv[base_h + 2 * k + 1] = a * sn + b * cs;
                        }
                    }
                }
            }

            for h in 0..heads {
                // One head's queries (scaled), keys and values, each `[seq_len, head_dim]`.
                for t in 0..seq_len {
                    let row = &qkv[t * 3 * c..(t + 1) * 3 * c];
                    let to = t * head_dim..(t + 1) * head_dim;
                    let from = |part: usize| &row[part * c + h * head_dim..][..head_dim];
                    for (q, v) in queries[to.clone()].iter_mut().zip(from(0)) {
                        *q = v * scale;
                    }
                    keys[to.clone()].copy_from_slice(from(1));
                    values[to].copy_from_slice(from(2));
                }
                let (n, d, by_rows) = (seq_len, head_dim, Layout::Rows);
                scores.fill(0.0);
                gemm_add(&queries, by_rows, &keys, Layout::Columns, n, d, n, &mut scores);
                scores.chunks_exact_mut(n).for_each(softmax);
                mixed.fill(0.0);
                gemm_add(&scores, by_rows, &values, by_rows, n, n, d, &mut mixed);
                for (to, from) in attn_ctx.chunks_exact_mut(c).zip(mixed.chunks_exact(d)) {
                    to[h * d..(h + 1) * d].copy_from_slice(from);
                }
            }

            linear_forward(&blk.attn_out, &attn_ctx, seq_len, &mut attn_proj);
            for i in 0..x.len() {
                x[i] += attn_proj[i];
            }

            // Depthwise Conv1d + GELU FFN
            layer_norm_forward(&blk.norm2, &x, seq_len, c, &mut normed);
            dw_conv_forward(&blk.depthwise, &normed, seq_len, &mut dw_out);
            linear_forward(&blk.expand, &dw_out, seq_len, &mut ff_mid);
            for v in &mut ff_mid {
                *v = gelu_exact(*v);
            }
            linear_forward(&blk.project, &ff_mid, seq_len, &mut ff_out);
            for i in 0..x.len() {
                x[i] += ff_out[i];
            }
        }

        let mut out = vec![0.0f32; seq_len * c];
        layer_norm_forward(&stack.norm, &x, seq_len, c, &mut out);
        out
    }
}

/// Exact GELU `0.5 * x * (1 + erf(x / sqrt(2)))` using Abramowitz & Stegun 7.1.26 (`|err| < 1.5e-7`).
#[inline]
fn gelu_exact(x: f32) -> f32 {
    const INV_SQRT_2: f32 = core::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + erff_approx(x * INV_SQRT_2))
}

#[inline]
fn erff_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_72 + t * (1.421_413_8 + t * (-1.453_152_1 + t * 1.061_405_4))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[optimize(speed)]
fn layer_norm_forward(
    ln: &LayerNormWeights,
    x: &[f32],
    seq_len: usize,
    dim: usize,
    out: &mut [f32],
) {
    let inv_d = 1.0 / (dim as f32);
    for t in 0..seq_len {
        let xr = &x[t * dim..(t + 1) * dim];
        let yr = &mut out[t * dim..(t + 1) * dim];
        let mean = xr.iter().copied().sum::<f32>() * inv_d;
        let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_d;
        let inv_std = 1.0 / (var + 1e-5).sqrt();
        for c in 0..dim {
            yr[c] = (xr[c] - mean) * inv_std * ln.weight[c] + ln.bias[c];
        }
    }
}

fn linear_forward(lin: &LinearWeights, x: &[f32], rows: usize, out: &mut [f32]) {
    let (k, n) = (lin.in_dim, lin.out_dim);
    out.chunks_exact_mut(n).for_each(|row| row.copy_from_slice(&lin.bias));
    gemm_add(x, Layout::Rows, &lin.weight, Layout::Columns, rows, k, n, out);
}

#[optimize(speed)]
fn dw_conv_forward(dw: &DepthwiseConvWeights, x: &[f32], seq_len: usize, out: &mut [f32]) {
    let c = dw.channels;
    let pad = (dw.kernel / 2) as isize;
    for t in 0..seq_len {
        let yt = &mut out[t * c..(t + 1) * c];
        yt.copy_from_slice(&dw.bias);
        for k in 0..dw.kernel {
            let src_t = t as isize + k as isize - pad;
            if src_t >= 0 && (src_t as usize) < seq_len {
                let xs = &x[src_t as usize * c..(src_t as usize + 1) * c];
                let wk = &dw.weight_kc[k * c..(k + 1) * c];
                for ch in 0..c {
                    yt[ch] += xs[ch] * wk[ch];
                }
            }
        }
    }
}

#[optimize(speed)]
fn conv1d_forward(conv: &Conv1dWeights, x: &[f32], seq_len: usize, out: &mut [f32]) {
    let in_c = conv.in_ch;
    let out_c = conv.out_ch;
    let k = conv.kernel;
    let pad = (k / 2) as isize;
    for t in 0..seq_len {
        let yt = &mut out[t * out_c..(t + 1) * out_c];
        for o in 0..out_c {
            let mut acc = conv.bias[o];
            let w_o = &conv.weight[o * in_c * k..(o + 1) * in_c * k];
            for tap in 0..k {
                let src_t = t as isize + tap as isize - pad;
                if src_t >= 0 && (src_t as usize) < seq_len {
                    let xs = &x[src_t as usize * in_c..(src_t as usize + 1) * in_c];
                    for ic in 0..in_c {
                        acc += xs[ic] * w_o[ic * k + tap];
                    }
                }
            }
            yt[o] = acc;
        }
    }
}

// --- Multi-record KKTC cache file helpers ---

/// Runs the teacher over `corpus` on `num_threads` threads and writes one `KKTC` record for each
/// utterance to `path`, in order. Returns the number of frames written.
#[optimize(size)]
pub fn dump_teacher_cache(
    teacher: &ChibiTtsTeacher,
    corpus: &[AnnotatedUtterance],
    num_threads: usize,
    path: &Path,
) -> Result<usize, TeacherError> {
    /// Utterances whose frames are held in memory before they are written.
    const CHUNK: usize = 512;
    let io = |e: std::io::Error| TeacherError::Io(e.to_string());
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(io)?;
    }
    let mut file = std::fs::File::create(path).map_err(io)?;
    let mut frames = 0usize;
    for chunk in corpus.chunks(CHUNK) {
        // Each thread takes the next utterance when it is free, since their lengths differ a lot.
        let next = AtomicUsize::new(0);
        let work = || {
            let mut done = Vec::new();
            while let Some((i, u)) =
                Some(next.fetch_add(1, Ordering::Relaxed)).and_then(|i| Some((i, chunk.get(i)?)))
            {
                let rec = teacher.synthesize_features(&u.token_ids, &u.stress, u.voice_id, 1.0)?;
                done.push((i, rec.num_frames(), rec.encode()?));
            }
            Ok::<_, TeacherError>(done)
        };
        let mut records = Vec::with_capacity(chunk.len());
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..num_threads.max(1)).map(|_| s.spawn(work)).collect();
            for handle in handles {
                records.extend(handle.join().expect("teacher worker thread panicked")?);
            }
            Ok::<_, TeacherError>(())
        })?;
        records.sort_unstable_by_key(|&(i, ..)| i);
        for (_, n, bytes) in &records {
            frames += n;
            file.write_all(bytes).map_err(io)?;
        }
    }
    Ok(frames)
}

/// Reads all concatenated `KKTC` records from `path` and gives each to `visit`, so that the whole
/// file is never in memory at once.
#[optimize(size)]
pub fn for_each_cached(
    path: &Path,
    mut visit: impl FnMut(TeacherCacheRecord),
) -> Result<(), TeacherError> {
    let file = std::fs::File::open(path).map_err(|e| TeacherError::Io(e.to_string()))?;
    let mut reader = std::io::BufReader::new(file);
    while let Some(rec) = TeacherCacheRecord::read_from(&mut reader)? {
        visit(rec);
    }
    Ok(())
}

/// Reads all concatenated `KKTC` records from `path`.
#[optimize(size)]
pub fn read_teacher_cache(path: &Path) -> Result<Vec<TeacherCacheRecord>, TeacherError> {
    let mut records = Vec::new();
    for_each_cached(path, |rec| records.push(rec))?;
    Ok(records)
}

/// Reads the utterances of `split` from a reading corpus (one JSON object per line), once for each
/// of the two default voices.
#[optimize(size)]
pub fn read_corpus(path: &Path, split: &str) -> Result<Vec<AnnotatedUtterance>, TeacherError> {
    let text = std::fs::read_to_string(path).map_err(|e| TeacherError::Io(e.to_string()))?;
    let mut corpus = Vec::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let line =
            parse_corpus_line(line).map_err(|e| TeacherError::InvalidInput(e.to_string()))?;
        if line.split != split {
            continue;
        }
        for voice_id in 0..2 {
            corpus.push(AnnotatedUtterance {
                id: corpus.len(),
                is_eval: split != "train",
                category: UtteranceCategory::Standard,
                voice_id,
                token_ids: line.token_ids.clone(),
                stress: line.stress.clone(),
            });
        }
    }
    Ok(corpus)
}

// --- Built-in Curated Japanese Accent-Annotated Corpus for Reproducible Ablations ---

/// Stratification bucket matching ADR-0001 evaluation criteria (short / standard / long / question).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UtteranceCategory {
    Short,
    Standard,
    Long,
    Question,
}

/// A single accent-annotated Japanese utterance ready for teacher feature extraction.
#[derive(Debug, Clone)]
pub struct AnnotatedUtterance {
    pub id: usize,
    pub is_eval: bool,
    pub category: UtteranceCategory,
    pub voice_id: u16,
    pub token_ids: Vec<u16>,
    pub stress: Vec<i8>,
}

/// Generates a deterministic, phonetically and prosodically diverse Japanese dataset
/// (160 utterances: 128 train + 32 held-out eval stratified across Short / Standard / Long / Question
/// and balanced across voices `yamato` (0) and `mio` (1)) with explicit Tokyo pitch-accent nuclei.
#[optimize(size)]
pub fn builtin_japanese_corpus() -> Vec<AnnotatedUtterance> {
    type PhraseSpec<'a> = (&'a str, u8, Option<&'a str>);
    type ShortEntry<'a> = (&'a [PhraseSpec<'a>], Option<&'a str>);
    // Curated phrase pools with authentic Tokyo pitch accent nuclei (0=heiban, 1=atamadaka, k=nakadaka/odaka).
    const SHORT_PHRASES: &[ShortEntry<'static>] = &[
        (&[("オハヨウ", 0, None), ("ゴザイマス", 4, None)], None),
        (&[("コンニチワ", 5, None)], None),
        (&[("コンバンワ", 5, None)], None),
        (&[("アリガトウ", 2, None), ("ゴザイマス", 4, None)], None),
        (&[("オヤスミ", 0, None), ("ナサイ", 2, None)], None),
        (&[("ヨロシク", 0, None), ("オネガイシマス", 5, None)], None),
        (&[("ダイジョウブ", 3, None), ("デス", 1, None)], None),
        (&[("ワカリマシタ", 4, None)], None),
        (&[("チョット", 1, None), ("マッテ", 1, None), ("クダサイ", 3, None)], None),
        (&[("スミマセン", 4, None)], None),
        (&[("ホントウニ", 0, None), ("スゴイ", 2, None), ("デスネ", 1, None)], None),
        (&[("キョウワ", 1, None), ("イイトコロ", 1, None), ("デス", 1, None)], None),
        (&[("サクラガ", 0, None), ("サキマシタ", 4, None)], None),
        (&[("コーヒーオ", 3, None), ("クダサイ", 3, None)], None),
        (&[("テンキガ", 1, None), ("イデスネ", 1, None)], None),
        (&[("マタ", 0, None), ("アシタ", 3, None)], None),
    ];

    const SUBJECTS: &[(&str, u8)] = &[
        ("キョウノ", 1),
        ("アシタノ", 3),
        ("トウキョウノ", 0),
        ("サクラノ", 0),
        ("アタラシイ", 4),
        ("チイサナ", 1),
        ("コノ", 0),
        ("ソノ", 0),
        ("ワタシノ", 0),
        ("ミナサンノ", 2),
        ("ニホンゴノ", 0),
        ("オンセイノ", 1),
    ];

    const NOUNS: &[(&str, u8)] = &[
        ("テンキワ", 1),
        ("プロジェクトワ", 2),
        ("エンジンワ", 1),
        ("モデルワ", 1),
        ("ニュースワ", 1),
        ("コーヒーワ", 3),
        ("デンシャワ", 0),
        ("パソコンワ", 0),
        ("ジショワ", 1),
        ("プログラムワ", 3),
        ("オンガクワ", 1),
        ("リョウリワ", 1),
    ];

    const ADVERBS: &[(&str, u8)] = &[
        ("トテモ", 0),
        ("スゴク", 2),
        ("カナリ", 1),
        ("タイヘン", 0),
        ("ヒジョウニ", 0),
        ("オドロクホド", 3),
        ("シズカニ", 1),
        ("ハッキリト", 3),
    ];

    const PREDICATES: &[(&str, u8)] = &[
        ("ハヤク", 1),
        ("カルク", 0),
        ("キレイニ", 1),
        ("シゼンニ", 0),
        ("オモシロク", 4),
        ("ヤサシク", 0),
        ("チイサク", 1),
        ("タノシク", 2),
    ];

    const ENDINGS: &[(&str, u8)] = &[
        ("ウゴキマス", 4),
        ("キコエマス", 4),
        ("カワリマシタ", 4),
        ("デキマシタ", 3),
        ("ツカエマス", 4),
        ("ハナセマス", 4),
        ("ノビテイマス", 4),
        ("ススンデイマス", 5),
    ];

    const CLAUSE_A: &[(&str, u8)] = &[
        ("アサハヤク", 3),
        ("エキノマエデ", 1),
        ("ブラウザノナカデ", 0),
        ("コンピュウタデ", 3),
        ("マイニチ", 1),
        ("シゴトノアトデ", 0),
        ("シズカナヘヤデ", 1),
        ("サンポシナガラ", 0),
    ];

    const QUESTION_ENDINGS: &[(&str, u8)] = &[
        ("キコエマスカ", 4),
        ("ダイジョウブデスカ", 3),
        ("ワカリマシタカ", 4),
        ("イキマセンカ", 4),
        ("デキマスカ", 3),
        ("ホントウデスカ", 0),
        ("ドコニイマスカ", 1),
        ("イツハジマリマスカ", 1),
    ];

    let mut utterances = Vec::with_capacity(160);
    let mut id = 0usize;

    // 1. Short utterances (32 total: 24 train + 8 eval)
    for idx in 0..32 {
        let (phrases, punct) = SHORT_PHRASES[idx % SHORT_PHRASES.len()];
        let voice_id = (idx % 2) as u16;
        let (token_ids, stress) = katakana_phrases_to_chibi_input(phrases, punct);
        utterances.push(AnnotatedUtterance {
            id,
            is_eval: idx >= 24,
            category: UtteranceCategory::Short,
            voice_id,
            token_ids,
            stress,
        });
        id += 1;
    }

    // 2. Standard declarative sentences (56 total: 48 train + 8 eval)
    for idx in 0..56 {
        let s = SUBJECTS[idx % SUBJECTS.len()];
        let n = NOUNS[(idx * 5 + 1) % NOUNS.len()];
        let a = ADVERBS[(idx * 3 + 2) % ADVERBS.len()];
        let p = PREDICATES[(idx * 7 + 3) % PREDICATES.len()];
        let e = ENDINGS[(idx * 5 + 4) % ENDINGS.len()];
        let phrases = [
            (s.0, s.1, None),
            (n.0, n.1, Some("_")),
            (a.0, a.1, None),
            (p.0, p.1, None),
            (e.0, e.1, None),
        ];
        let voice_id = (idx % 2) as u16;
        let (token_ids, stress) = katakana_phrases_to_chibi_input(&phrases, None);
        utterances.push(AnnotatedUtterance {
            id,
            is_eval: idx >= 48,
            category: UtteranceCategory::Standard,
            voice_id,
            token_ids,
            stress,
        });
        id += 1;
    }

    // 3. Long multi-clause sentences (40 total: 32 train + 8 eval)
    for idx in 0..40 {
        let c1 = CLAUSE_A[idx % CLAUSE_A.len()];
        let s1 = SUBJECTS[(idx * 3 + 1) % SUBJECTS.len()];
        let n1 = NOUNS[(idx * 7 + 2) % NOUNS.len()];
        let a1 = ADVERBS[(idx * 5 + 3) % ADVERBS.len()];
        let p1 = PREDICATES[(idx * 3 + 4) % PREDICATES.len()];
        let n2 = NOUNS[(idx * 11 + 5) % NOUNS.len()];
        let e1 = ENDINGS[(idx * 7 + 6) % ENDINGS.len()];
        let phrases = [
            (c1.0, c1.1, Some("_")),
            (s1.0, s1.1, None),
            (n1.0, n1.1, Some("_")),
            (a1.0, a1.1, None),
            (p1.0, p1.1, Some("_")),
            (n2.0, n2.1, None),
            (e1.0, e1.1, None),
        ];
        let voice_id = (idx % 2) as u16;
        let (token_ids, stress) = katakana_phrases_to_chibi_input(&phrases, None);
        utterances.push(AnnotatedUtterance {
            id,
            is_eval: idx >= 32,
            category: UtteranceCategory::Long,
            voice_id,
            token_ids,
            stress,
        });
        id += 1;
    }

    // 4. Questions with `?` rising intonation (32 total: 24 train + 8 eval)
    for idx in 0..32 {
        let s = SUBJECTS[(idx * 5 + 2) % SUBJECTS.len()];
        let n = NOUNS[(idx * 3 + 4) % NOUNS.len()];
        let a = ADVERBS[(idx * 7 + 1) % ADVERBS.len()];
        let q = QUESTION_ENDINGS[idx % QUESTION_ENDINGS.len()];
        let phrases = [(s.0, s.1, None), (n.0, n.1, Some("_")), (a.0, a.1, None), (q.0, q.1, None)];
        let voice_id = (idx % 2) as u16;
        let (token_ids, stress) = katakana_phrases_to_chibi_input(&phrases, Some("?"));
        utterances.push(AnnotatedUtterance {
            id,
            is_eval: idx >= 24,
            category: UtteranceCategory::Question,
            voice_id,
            token_ids,
            stress,
        });
        id += 1;
    }

    utterances
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::{f16_to_f32, f32_to_f16};

    #[test]
    fn devoice_v2_matches_chibi_tts_rules() {
        // です at sentence end -> d e s U
        let syms = ["<bos>", "d", "e", "s", "u", "<eos>"];
        let stress = [0, 3, 3, 1, 1, 0];
        let out = devoice_v2(&syms, &stress);
        assert_eq!(out, vec!["<bos>", "d", "e", "s", "U", "<eos>"]);

        // きた (k i t a) with low/high non-fall -> k I t a
        let syms2 = ["<bos>", "k", "i", "t", "a", "<eos>"];
        let stress2 = [0, 1, 1, 2, 2, 0];
        let out2 = devoice_v2(&syms2, &stress2);
        assert_eq!(out2, vec!["<bos>", "k", "I", "t", "a", "<eos>"]);

        // Pitch nucleus (FALL=3) blocks devoicing inside sentence
        let stress_fall = [0, 3, 3, 1, 1, 0];
        let out_fall = devoice_v2(&syms2, &stress_fall);
        assert_eq!(out_fall, vec!["<bos>", "k", "i", "t", "a", "<eos>"]);
    }

    #[test]
    fn katakana_phrases_to_chibi_input_produces_valid_ids_and_stress() {
        let (ids, stress) = katakana_phrases_to_chibi_input(
            &[("キョウワ", 1, Some("_")), ("イイテンキ", 1, None), ("デス", 1, None)],
            Some("?"),
        );
        assert_eq!(ids.len(), stress.len());
        assert_eq!(ids[0], CHIBI_BOS);
        assert_eq!(ids[ids.len() - 2], CHIBI_QUESTION);
        assert_eq!(ids[ids.len() - 1], CHIBI_EOS);
        assert!(ids.iter().all(|&id| (id as usize) < CHIBI_VOCAB_SIZE));
        assert!(stress.iter().all(|&s| (0..4).contains(&s)));
    }

    #[test]
    fn builtin_corpus_has_expected_split_and_valid_tokens() {
        let corpus = builtin_japanese_corpus();
        assert_eq!(corpus.len(), 160);
        let eval_count = corpus.iter().filter(|u| u.is_eval).count();
        assert_eq!(eval_count, 32);
        for u in &corpus {
            assert_eq!(u.token_ids.len(), u.stress.len());
            assert_eq!(u.token_ids[0], CHIBI_BOS);
            assert_eq!(*u.token_ids.last().unwrap(), CHIBI_EOS);
            assert!(u.voice_id < 2);
        }
    }

    fn build_tiny_teacher_safetensors(cfg: TeacherConfig) -> Vec<u8> {
        let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut seed = 0x1234_5678u64;
        let mut add = |name: String, shape: Vec<usize>, fill_val: Option<f32>| {
            let n: usize = shape.iter().product();
            let mut data = Vec::with_capacity(n);
            for _ in 0..n {
                if let Some(v) = fill_val {
                    data.push(v);
                } else {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = ((seed >> 33) as f32) / (u32::MAX as f32);
                    data.push((u * 2.0 - 1.0) * 0.05);
                }
            }
            entries.push((name, shape, data));
        };

        let c = cfg.channels;
        let p = cfg.predictor_channels;
        add("tokens.weight".into(), vec![cfg.vocab_size, c], None);
        add("stress.weight".into(), vec![cfg.stress_size, c], None);
        add("voices.weight".into(), vec![cfg.num_voices, c], None);
        add("frame_voices.weight".into(), vec![cfg.num_voices, c], None);
        add("frame_position.weight".into(), vec![c, 3], None);
        add("frame_position.bias".into(), vec![c], Some(0.0));
        add("prosody_head.weight".into(), vec![3, c], None);
        add("prosody_head.bias".into(), vec![3], Some(0.0));
        add("prosody_projection.weight".into(), vec![c, 3], None);
        add("prosody_projection.bias".into(), vec![c], Some(0.0));
        add("vocoder.harmonic.weight".into(), vec![HARMONIC_DIM, c], None);
        add("vocoder.harmonic.bias".into(), vec![HARMONIC_DIM], Some(-1.5));
        add("vocoder.noise.weight".into(), vec![NOISE_DIM, c], None);
        add("vocoder.noise.bias".into(), vec![NOISE_DIM], Some(-2.5));

        add("duration.conv1.weight".into(), vec![p, c, 3], None);
        add("duration.conv1.bias".into(), vec![p], Some(0.0));
        add("duration.norm1.weight".into(), vec![p], Some(1.0));
        add("duration.norm1.bias".into(), vec![p], Some(0.0));
        add("duration.conv2.weight".into(), vec![p, p, 3], None);
        add("duration.conv2.bias".into(), vec![p], Some(0.0));
        add("duration.norm2.weight".into(), vec![p], Some(1.0));
        add("duration.norm2.bias".into(), vec![p], Some(0.0));
        add("duration.out.weight".into(), vec![2, p], None);
        add("duration.out.bias".into(), vec![2], Some(1.2));

        for (prefix, layers) in [
            ("encoder", cfg.encoder_layers),
            ("prosody_stack", cfg.prosody_layers),
            ("acoustic_stack", cfg.acoustic_layers),
        ] {
            for b in 0..layers {
                let bp = format!("{prefix}.blocks.{b}");
                add(format!("{bp}.norm1.weight"), vec![c], Some(1.0));
                add(format!("{bp}.norm1.bias"), vec![c], Some(0.0));
                add(format!("{bp}.attention.qkv.weight"), vec![3 * c, c], None);
                add(format!("{bp}.attention.qkv.bias"), vec![3 * c], Some(0.0));
                add(format!("{bp}.attention.out.weight"), vec![c, c], None);
                add(format!("{bp}.attention.out.bias"), vec![c], Some(0.0));
                add(format!("{bp}.norm2.weight"), vec![c], Some(1.0));
                add(format!("{bp}.norm2.bias"), vec![c], Some(0.0));
                add(format!("{bp}.depthwise.weight"), vec![c, 1, cfg.kernel], None);
                add(format!("{bp}.depthwise.bias"), vec![c], Some(0.0));
                add(format!("{bp}.expand.weight"), vec![cfg.feedforward, c], None);
                add(format!("{bp}.expand.bias"), vec![cfg.feedforward], Some(0.0));
                add(format!("{bp}.project.weight"), vec![c, cfg.feedforward], None);
                add(format!("{bp}.project.bias"), vec![c], Some(0.0));
            }
            add(format!("{prefix}.norm.weight"), vec![c], Some(1.0));
            add(format!("{prefix}.norm.bias"), vec![c], Some(0.0));
        }

        let mut payload = Vec::new();
        let mut header_parts = Vec::new();
        for (name, shape, data) in entries {
            let start = payload.len();
            for v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            let shape_str = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
            header_parts.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        let header = format!("{{{}}}", header_parts.join(","));
        let hb = header.as_bytes();
        let mut out = Vec::with_capacity(8 + hb.len() + payload.len());
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(hb);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn synthetic_teacher_forward_and_kktc_cache_roundtrip() {
        let cfg = TeacherConfig {
            vocab_size: CHIBI_VOCAB_SIZE,
            stress_size: CHIBI_STRESS_SIZE,
            num_voices: 2,
            channels: 16,
            heads: 2,
            feedforward: 32,
            kernel: 3,
            encoder_layers: 1,
            prosody_layers: 1,
            acoustic_layers: 1,
            predictor_channels: 12,
            max_frames: 512,
        };
        let bytes = build_tiny_teacher_safetensors(cfg);
        let teacher = ChibiTtsTeacher::from_safetensors_bytes(&bytes, cfg)
            .expect("tiny synthetic teacher should load");
        let (ids, stress) = katakana_phrases_to_chibi_input(&[("サクラ", 0, None)], None);
        let rec = teacher
            .synthesize_features(&ids, &stress, 0, 1.0)
            .expect("teacher inference should succeed");
        assert_eq!(rec.token_ids, ids);
        assert_eq!(rec.durations.len(), ids.len());
        let expected_frames: usize = rec.durations.iter().map(|&d| d as usize).sum();
        assert_eq!(rec.num_frames(), expected_frames);
        assert!(rec.frames_135.iter().all(|v| v.is_finite()));

        // Multi-record KKTC roundtrip. The frames are kept in half precision.
        let mut rec = rec;
        for v in &mut rec.frames_135 {
            *v = f16_to_f32(f32_to_f16(*v));
        }
        let mut buf = Vec::new();
        rec.encode_into(&mut buf).unwrap();
        rec.encode_into(&mut buf).unwrap();
        let (r1, rest) = TeacherCacheRecord::decode_prefix(&buf).unwrap();
        let (r2, rest2) = TeacherCacheRecord::decode_prefix(rest).unwrap();
        assert!(rest2.is_empty());
        assert_eq!(r1, rec);
        assert_eq!(r2, rec);
    }
}
