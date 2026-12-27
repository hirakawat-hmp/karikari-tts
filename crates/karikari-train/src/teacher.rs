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

use crate::forward::{CHUNK, Depthwise, Isa, Linear, Norm, Turns, attention, gelu};
use crate::safetensors::{
    SafeTensors, SafeTensorsError, TeacherCacheError, TeacherCacheRecord, parse_corpus_line,
};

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

struct Block {
    norm1: Norm,
    /// The queries and keys are in the order that [`Turns`] takes.
    qkv: Linear,
    attn_out: Linear,
    norm2: Norm,
    depthwise: Depthwise,
    expand: Linear,
    project: Linear,
}

struct Stack {
    blocks: Vec<Block>,
    norm: Norm,
}

/// Taps of the duration predictor's convolutions, which are products over as many rows at once.
const TAPS: usize = 3;

struct DurationPredictor {
    conv1: Linear,
    norm1: Norm,
    conv2: Linear,
    norm2: Norm,
    out: Linear,
}

/// Pure-Rust forward-only `simulacra-inc/chibi-tts` teacher model.
pub struct ChibiTtsTeacher {
    pub config: TeacherConfig,
    isa: Isa,
    tokens: Vec<f32>,
    stress: Vec<f32>,
    voices: Vec<f32>,
    encoder: Stack,
    duration: DurationPredictor,
    frame_voices: Vec<f32>,
    frame_position: Linear,
    prosody_stack: Stack,
    prosody_head: Linear,
    prosody_projection: Linear,
    acoustic_stack: Stack,
    vocoder_harmonic: Linear,
    vocoder_noise: Linear,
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

/// Reads layers packed for one [`Isa`].
struct Loader<'a> {
    st: SafeTensors<'a>,
    isa: Isa,
}

impl Loader<'_> {
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, TeacherError> {
        load_tensor_checked(&self.st, name, shape)
    }

    fn norm(&self, prefix: &str, dim: usize) -> Result<Norm, TeacherError> {
        Ok(Norm {
            weight: self.tensor(&format!("{prefix}.weight"), &[dim])?,
            bias: self.tensor(&format!("{prefix}.bias"), &[dim])?,
        })
    }

    fn linear(&self, prefix: &str, inputs: usize, outputs: usize) -> Result<Linear, TeacherError> {
        self.reordered(prefix, inputs, outputs, |o| o)
    }

    /// A layer whose output `o` is output `from(o)` of the file.
    fn reordered(
        &self,
        prefix: &str,
        inputs: usize,
        outputs: usize,
        from: impl Fn(usize) -> usize,
    ) -> Result<Linear, TeacherError> {
        let weight = self.tensor(&format!("{prefix}.weight"), &[outputs, inputs])?;
        let bias = self.tensor(&format!("{prefix}.bias"), &[outputs])?;
        let bias = (0..outputs).map(|o| bias[from(o)]).collect();
        Ok(Linear::new(self.isa, inputs, bias, |o, i| weight[from(o) * inputs + i]))
    }

    /// A convolution over [`TAPS`] rows, as a product with those rows one after the other.
    fn conv(&self, prefix: &str, inputs: usize, outputs: usize) -> Result<Linear, TeacherError> {
        let weight = self.tensor(&format!("{prefix}.weight"), &[outputs, inputs, TAPS])?;
        let bias = self.tensor(&format!("{prefix}.bias"), &[outputs])?;
        Ok(Linear::new(self.isa, TAPS * inputs, bias, |o, i| {
            weight[(o * inputs + i % inputs) * TAPS + i / inputs]
        }))
    }

    fn depthwise(
        &self,
        prefix: &str,
        channels: usize,
        taps: usize,
    ) -> Result<Depthwise, TeacherError> {
        let weight = self.tensor(&format!("{prefix}.weight"), &[channels, 1, taps])?;
        let by_taps = (0..taps).flat_map(|k| weight.iter().skip(k).step_by(taps).copied());
        Ok(Depthwise {
            weight: by_taps.collect(),
            bias: self.tensor(&format!("{prefix}.bias"), &[channels])?,
        })
    }

    fn stack(
        &self,
        prefix: &str,
        layers: usize,
        cfg: &TeacherConfig,
    ) -> Result<Stack, TeacherError> {
        let (c, ff) = (cfg.channels, cfg.feedforward);
        let half = c / cfg.heads / 2;
        // The pairs of a head's queries and keys that turn together lie side by side in the file.
        let from = |o: usize| {
            let (head, i) = (o - o % (2 * half), o % (2 * half));
            if o < 2 * c { head + i % half * 2 + i / half } else { o }
        };
        let block = |idx: usize| {
            let bp = format!("{prefix}.blocks.{idx}");
            Ok(Block {
                norm1: self.norm(&format!("{bp}.norm1"), c)?,
                qkv: self.reordered(&format!("{bp}.attention.qkv"), c, 3 * c, from)?,
                attn_out: self.linear(&format!("{bp}.attention.out"), c, c)?,
                norm2: self.norm(&format!("{bp}.norm2"), c)?,
                depthwise: self.depthwise(&format!("{bp}.depthwise"), c, cfg.kernel)?,
                expand: self.linear(&format!("{bp}.expand"), c, ff)?,
                project: self.linear(&format!("{bp}.project"), ff, c)?,
            })
        };
        Ok(Stack {
            blocks: (0..layers).map(block).collect::<Result<_, TeacherError>>()?,
            norm: self.norm(&format!("{prefix}.norm"), c)?,
        })
    }
}

impl ChibiTtsTeacher {
    /// Loads a `chibi-tts` teacher model from raw `.safetensors` bytes with the given config.
    #[optimize(size)]
    pub fn from_safetensors_bytes(
        bytes: &[u8],
        config: TeacherConfig,
    ) -> Result<Self, TeacherError> {
        Self::for_isa(bytes, config, Isa::available()[0])
    }

    #[optimize(size)]
    fn for_isa(bytes: &[u8], config: TeacherConfig, isa: Isa) -> Result<Self, TeacherError> {
        let l = Loader { st: SafeTensors::parse(bytes)?, isa };
        let c = config.channels;
        let p = config.predictor_channels;

        let tokens = l.tensor("tokens.weight", &[config.vocab_size, c])?;
        let stress = l.tensor("stress.weight", &[config.stress_size, c])?;
        let voices = l.tensor("voices.weight", &[config.num_voices, c])?;
        let encoder = l.stack("encoder", config.encoder_layers, &config)?;
        let duration = DurationPredictor {
            conv1: l.conv("duration.conv1", c, p)?,
            norm1: l.norm("duration.norm1", p)?,
            conv2: l.conv("duration.conv2", p, p)?,
            norm2: l.norm("duration.norm2", p)?,
            out: l.linear("duration.out", p, 2)?,
        };
        let frame_voices = l.tensor("frame_voices.weight", &[config.num_voices, c])?;
        let frame_position = l.linear("frame_position", 3, c)?;
        let prosody_stack = l.stack("prosody_stack", config.prosody_layers, &config)?;
        let prosody_head = l.linear("prosody_head", c, 3)?;
        let prosody_projection = l.linear("prosody_projection", 3, c)?;
        let acoustic_stack = l.stack("acoustic_stack", config.acoustic_layers, &config)?;
        let vocoder_harmonic = l.linear("vocoder.harmonic", c, HARMONIC_DIM)?;
        let vocoder_noise = l.linear("vocoder.noise", c, NOISE_DIM)?;

        Ok(Self {
            config,
            isa,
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

        match self.isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => {
                #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw,avx2,fma")]
                fn run(
                    teacher: &ChibiTtsTeacher,
                    input: (&[u16], &[i8], u16, f32),
                ) -> Result<TeacherCacheRecord, TeacherError> {
                    teacher.forward::<true, 32, 12>(input)
                }
                // SAFETY: `Isa::available` detected the features.
                unsafe { run(self, (token_ids, stress, voice_id, speed)) }
            }
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                #[target_feature(enable = "avx2,fma")]
                fn run(
                    teacher: &ChibiTtsTeacher,
                    input: (&[u16], &[i8], u16, f32),
                ) -> Result<TeacherCacheRecord, TeacherError> {
                    teacher.forward::<true, 16, 6>(input)
                }
                // SAFETY: as above.
                unsafe { run(self, (token_ids, stress, voice_id, speed)) }
            }
            _ => self.forward::<{ cfg!(target_arch = "aarch64") }, 16, 6>((
                token_ids, stress, voice_id, speed,
            )),
        }
    }

    /// The stages of the model, all compiled for the instructions of the caller.
    #[inline(always)]
    fn forward<const FMA: bool, const W: usize, const R: usize>(
        &self,
        (token_ids, stress, voice_id, speed): (&[u16], &[i8], u16, f32),
    ) -> Result<TeacherCacheRecord, TeacherError> {
        let n = token_ids.len();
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
        let hidden = self.run_stack::<FMA, W, R>(&self.encoder, &x, n);

        // 3. Duration prediction
        let dur_logits = self.run_duration_predictor::<FMA, W, R>(&hidden, n);
        let max_log_dur = 401.0f32.ln();
        let mut durations = Vec::with_capacity(n);
        let mut total_frames = 0usize;
        for i in 0..n {
            let d0 = dur_logits[i * 2].clamp(0.0, max_log_dur);
            let d1 = dur_logits[i * 2 + 1];
            let frames = (d0.exp_m1() / speed).round_ties_even().max(1.0) as u16;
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
        self.frame_position.apply::<FMA, W, R>(&pos_feats, 3, &mut pos_proj);
        for i in 0..expanded.len() {
            expanded[i] += pos_proj[i];
        }

        // 5. Prosody stack -> prosody head -> vowel voicing override -> hard_prosody
        let prosody_hidden =
            self.run_stack::<FMA, W, R>(&self.prosody_stack, &expanded, total_frames);
        let mut prosody = vec![0.0f32; total_frames * 3];
        self.prosody_head.apply::<FMA, W, R>(&prosody_hidden, c, &mut prosody);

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
        self.prosody_projection.apply::<FMA, W, R>(&hard_prosody, 3, &mut acoustic_in);
        for i in 0..acoustic_in.len() {
            acoustic_in[i] += prosody_hidden[i];
        }
        let acoustic_hidden =
            self.run_stack::<FMA, W, R>(&self.acoustic_stack, &acoustic_in, total_frames);

        // 7. Vocoder linear heads -> 135-dim acoustic frames
        let mut harmonic = vec![0.0f32; total_frames * HARMONIC_DIM];
        let mut noise = vec![0.0f32; total_frames * NOISE_DIM];
        self.vocoder_harmonic.apply::<FMA, W, R>(&acoustic_hidden, c, &mut harmonic);
        self.vocoder_noise.apply::<FMA, W, R>(&acoustic_hidden, c, &mut noise);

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

    #[inline(always)]
    fn run_duration_predictor<const FMA: bool, const W: usize, const R: usize>(
        &self,
        hidden: &[f32],
        seq_len: usize,
    ) -> Vec<f32> {
        let (c, p, d) = (self.config.channels, self.config.predictor_channels, &self.duration);
        let mut x = hidden.to_vec();
        for (conv, norm, width) in [(&d.conv1, &d.norm1, c), (&d.conv2, &d.norm2, p)] {
            // A row of zeros on either side keeps the length.
            let mut padded = vec![0.0f32; (seq_len + TAPS - 1) * width];
            padded[TAPS / 2 * width..][..x.len()].copy_from_slice(&x);
            let mut y = vec![0.0f32; seq_len * p];
            conv.apply::<FMA, W, R>(&padded, width, &mut y);
            gelu::<FMA>(&mut y);
            x = vec![0.0f32; seq_len * p];
            norm.apply::<FMA>(&y, &mut x);
        }
        let mut out = vec![0.0f32; seq_len * 2];
        d.out.apply::<FMA, W, R>(&x, p, &mut out);
        out
    }

    #[inline(always)]
    fn run_stack<const FMA: bool, const W: usize, const R: usize>(
        &self,
        stack: &Stack,
        input: &[f32],
        seq_len: usize,
    ) -> Vec<f32> {
        let (c, heads) = (self.config.channels, self.config.heads);
        let head_dim = c / heads;
        let turns = Turns::new(seq_len, head_dim);
        let mut x = input.to_vec();
        let mut normed = vec![0.0f32; seq_len * c];
        let mut qkv = vec![0.0f32; seq_len * 3 * c];
        let mut mixed = vec![0.0f32; seq_len * c];
        let mut near = vec![0.0f32; CHUNK * c];
        let mut wide = vec![0.0f32; CHUNK * self.config.feedforward];

        for blk in &stack.blocks {
            blk.norm1.apply::<FMA>(&x, &mut normed);
            blk.qkv.apply::<FMA, W, R>(&normed, c, &mut qkv);
            turns.apply::<FMA>(&mut qkv, 3 * c, 2 * heads, head_dim / 2);
            attention::<FMA, W, R>(&qkv, &mut mixed, heads, head_dim);
            blk.attn_out.apply::<FMA, W, R>(&mixed, c, &mut normed);
            for (x, y) in x.iter_mut().zip(&normed) {
                *x += y;
            }

            blk.norm2.apply::<FMA>(&x, &mut normed);
            for (i, x) in x.chunks_mut(CHUNK * c).enumerate() {
                let near = &mut near[..x.len()];
                let wide = &mut wide[..x.len() / c * self.config.feedforward];
                blk.depthwise.apply::<FMA>(&normed, i * CHUNK, near);
                blk.expand.apply::<FMA, W, R>(near, c, wide);
                gelu::<FMA>(wide);
                blk.project.apply::<FMA, W, R>(wide, self.config.feedforward, near);
                for (x, y) in x.iter_mut().zip(near) {
                    *x += *y;
                }
            }
        }
        stack.norm.apply::<FMA>(&x, &mut normed);
        normed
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
        for isa in Isa::available() {
            let other = ChibiTtsTeacher::for_isa(&bytes, cfg, isa).unwrap();
            let other = other.synthesize_features(&ids, &stress, 0, 1.0).unwrap();
            assert_eq!(other.durations, rec.durations);
            // Fused multiply-add gives the same bits at every width; the base target may lack it.
            let close = if isa == Isa::Base { 1e-4 } else { 0.0 };
            for (a, b) in other.frames_135.iter().zip(&rec.frames_135) {
                assert!((a - b).abs() <= close, "{isa:?}: {a} != {b}");
            }
        }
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
