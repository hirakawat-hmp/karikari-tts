//! Pure-Rust 1.58-bit QAT duration predictor trainer (`DurationRgLruBit158`, ~6 KB packed).
//!
//! Predicts `[log1p(frames), present_logit]` per `ja-l1-1` token from `(token_id, stress, voice_id)`
//! using a 2-loop `DepthwiseConv1d + causal RgLru + 1.58-bit BitLinear FFN + FiLM` architecture.

use std::time::Instant;

use karikari_core::g2p::{
    CHIBI_STRESS_SIZE, CHIBI_VOCAB_SIZE, CHIBI_VOICES_DEFAULT, is_chibi_edge, is_chibi_phone,
};
use karikari_core::quant::f32_to_f16;
use karikari_engine::duration::ARCH_DURATION_RGLRU_BIT158;

use crate::ablation::reverse_seq;
use crate::conv::{DepthwiseConv1d, Film, Silu};
use crate::layers::{BitLinear, Embedding, Linear, RmsNorm};
use crate::optim::AdamW;
use crate::parallel::{accumulate_sample_gradients, balance, default_num_threads};
use crate::rglru::RgLru;
use crate::safetensors::TeacherCacheRecord;
use crate::schedule::{CosineLr, clip_grad_norm};

#[derive(Debug, Clone, Copy)]
pub struct DurationTrainConfig {
    pub channels: usize,
    pub hidden_dim: usize,
    pub kernel_size: usize,
    pub num_loops: usize,
    /// Whether every second loop's `RgLru` runs from the last token to the first, so that a phone
    /// can be lengthened before a pause or the end of the sentence.
    pub bidirectional: bool,
    pub seed: u64,
}

impl Default for DurationTrainConfig {
    fn default() -> Self {
        Self {
            channels: 64,
            hidden_dim: 192,
            kernel_size: 5,
            num_loops: 4,
            bidirectional: true,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DurationSample {
    pub voice_id: usize,
    pub token_ids: Vec<usize>,
    pub stress_ids: Vec<usize>,
    pub target_durations: Vec<u16>,
    /// True for tokens where pause presence is predicted (not phones and not `<bos>`/`<eos>`).
    pub is_optional_pause: Vec<bool>,
}

impl DurationSample {
    #[optimize(size)]
    pub fn from_teacher_record(rec: &TeacherCacheRecord) -> Self {
        let n = rec.token_ids.len();
        assert_eq!(rec.stress.len(), n);
        assert_eq!(rec.durations.len(), n);
        let token_ids: Vec<usize> = rec.token_ids.iter().map(|&id| id as usize).collect();
        let stress_ids: Vec<usize> = rec.stress.iter().map(|&s| s.max(0) as usize).collect();
        let is_optional_pause: Vec<bool> =
            rec.token_ids.iter().map(|&tid| !is_chibi_phone(tid) && !is_chibi_edge(tid)).collect();
        Self {
            voice_id: rec.voice_id as usize,
            token_ids,
            stress_ids,
            target_durations: rec.durations.clone(),
            is_optional_pause,
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn bce_with_logits(logit: f32, target: f32) -> (f32, f32) {
    let loss = if logit >= 0.0 {
        logit - logit * target + (1.0 + (-logit).exp()).ln()
    } else {
        -logit * target + (1.0 + logit.exp()).ln()
    };
    let grad = sigmoid(logit) - target;
    (loss, grad)
}

/// Combined Smooth-L1 (`log1p(dur)`) + BCE-with-logits (`pause_present`) duration loss.
#[optimize(speed)]
pub fn duration_joint_loss(
    pred_logits: &[f32],
    target_durations: &[u16],
    is_optional_pause: &[bool],
    grad_out: &mut [f32],
) -> f32 {
    let n = target_durations.len();
    assert_eq!(pred_logits.len(), n * 2);
    assert_eq!(is_optional_pause.len(), n);
    assert_eq!(grad_out.len(), n * 2);
    grad_out.fill(0.0);

    let mut active_dur = 0usize;
    let mut opt_count = 0usize;
    for i in 0..n {
        if target_durations[i] > 0 {
            active_dur += 1;
        }
        if is_optional_pause[i] {
            opt_count += 1;
        }
    }

    let dur_scale = if active_dur > 0 { 1.0 / (active_dur as f32) } else { 0.0 };
    let bce_scale = if opt_count > 0 { 0.5 / (opt_count as f32) } else { 0.0 };
    let beta = 0.5f32;
    let mut total = 0.0f32;

    for i in 0..n {
        let dur = target_durations[i];
        if dur > 0 {
            let target = (1.0 + dur as f32).ln();
            let diff = pred_logits[i * 2] - target;
            let abs_d = diff.abs();
            if abs_d < beta {
                total += dur_scale * (0.5 * diff * diff / beta);
                grad_out[i * 2] = dur_scale * (diff / beta);
            } else {
                total += dur_scale * (abs_d - 0.5 * beta);
                grad_out[i * 2] = dur_scale * diff.signum();
            }
        }
        if is_optional_pause[i] {
            let tgt = if dur > 0 { 1.0 } else { 0.0 };
            let (l, g) = bce_with_logits(pred_logits[i * 2 + 1], tgt);
            total += bce_scale * l;
            grad_out[i * 2 + 1] = bce_scale * g;
        }
    }

    total
}

/// Trainable pure-Rust `DurationRgLruBit158` student model.
#[derive(Debug, Clone)]
pub struct StudentDurationModel {
    pub config: DurationTrainConfig,
    pub tok_emb: Embedding,
    pub stress_emb: Embedding,
    pub voice_emb: Embedding,
    pub dw_conv: DepthwiseConv1d,
    pub rglrus: Vec<RgLru>,
    pub norm: RmsNorm,
    pub pw_expand: BitLinear,
    pub pw_project: BitLinear,
    pub films: Vec<Film>,
    pub out_norm: RmsNorm,
    pub head: Linear,
    // Forward caches for exact reverse-mode AD.
    cached_seq_len: usize,
    step_inputs: Vec<Vec<f32>>,
    dw_outs: Vec<Vec<f32>>,
    rglru_outs: Vec<Vec<f32>>,
    mix_outs: Vec<Vec<f32>>,
    norm_outs: Vec<Vec<f32>>,
    exp_outs: Vec<Vec<f32>>,
    act_outs: Vec<Vec<f32>>,
    proj_outs: Vec<Vec<f32>>,
    cached_trunk_out: Vec<f32>,
    cached_out_norm: Vec<f32>,
}

impl StudentDurationModel {
    #[optimize(size)]
    pub fn new(config: DurationTrainConfig) -> Self {
        let c = config.channels;
        let h = config.hidden_dim;
        let l = config.num_loops;
        let s = config.seed;
        Self {
            config,
            tok_emb: Embedding::new(CHIBI_VOCAB_SIZE, c, s.wrapping_add(1)),
            stress_emb: Embedding::new(CHIBI_STRESS_SIZE, c, s.wrapping_add(2)),
            voice_emb: Embedding::new(CHIBI_VOICES_DEFAULT, c, s.wrapping_add(3)),
            dw_conv: DepthwiseConv1d::new(c, config.kernel_size, s.wrapping_add(4)),
            rglrus: (0..l).map(|i| RgLru::new(c, s.wrapping_add(100 + i as u64))).collect(),
            norm: RmsNorm::new(c, 1e-5),
            pw_expand: BitLinear::new(c, h, s.wrapping_add(5)),
            pw_project: BitLinear::new(h, c, s.wrapping_add(6)),
            films: (0..l).map(|_| Film::new(c)).collect(),
            out_norm: RmsNorm::new(c, 1e-5),
            head: Linear::new(c, 2, s.wrapping_add(7)),
            cached_seq_len: 0,
            step_inputs: vec![Vec::new(); l],
            dw_outs: vec![Vec::new(); l],
            rglru_outs: vec![Vec::new(); l],
            mix_outs: vec![Vec::new(); l],
            norm_outs: vec![Vec::new(); l],
            exp_outs: vec![Vec::new(); l],
            act_outs: vec![Vec::new(); l],
            proj_outs: vec![Vec::new(); l],
            cached_trunk_out: Vec::new(),
            cached_out_norm: Vec::new(),
        }
    }

    pub fn zero_grad(&mut self) {
        self.tok_emb.zero_grad();
        self.stress_emb.zero_grad();
        self.voice_emb.zero_grad();
        self.dw_conv.zero_grad();
        for r in &mut self.rglrus {
            r.zero_grad();
        }
        self.norm.zero_grad();
        self.pw_expand.zero_grad();
        self.pw_project.zero_grad();
        for f in &mut self.films {
            f.zero_grad();
        }
        self.out_norm.zero_grad();
        self.head.zero_grad();
    }

    pub fn param_count(&self) -> usize {
        let rglru_p: usize = self.rglrus.iter().map(RgLru::param_count).sum();
        let film_p: usize = self.films.iter().map(|f| f.gamma.len() + f.beta.len()).sum();
        self.tok_emb.weight.len()
            + self.stress_emb.weight.len()
            + self.voice_emb.weight.len()
            + self.dw_conv.weight.len()
            + self.dw_conv.bias.len()
            + rglru_p
            + self.norm.gamma.len()
            + self.pw_expand.shadow_weight.len()
            + self.pw_project.shadow_weight.len()
            + film_p
            + self.out_norm.gamma.len()
            + self.head.weight.len()
            + self.head.bias.len()
    }

    #[optimize(size)]
    pub fn copy_params_to(&self, dst: &mut [f32]) {
        assert_eq!(dst.len(), self.param_count());
        let mut off = 0;
        let mut push = |src: &[f32]| {
            dst[off..off + src.len()].copy_from_slice(src);
            off += src.len();
        };
        push(&self.tok_emb.weight);
        push(&self.stress_emb.weight);
        push(&self.voice_emb.weight);
        push(&self.dw_conv.weight);
        push(&self.dw_conv.bias);
        for r in &self.rglrus {
            let mut tmp = vec![0.0f32; r.param_count()];
            r.copy_params_to(&mut tmp);
            push(&tmp);
        }
        push(&self.norm.gamma);
        push(&self.pw_expand.shadow_weight);
        push(&self.pw_project.shadow_weight);
        for f in &self.films {
            push(&f.gamma);
            push(&f.beta);
        }
        push(&self.out_norm.gamma);
        push(&self.head.weight);
        push(&self.head.bias);
        debug_assert_eq!(off, dst.len());
    }

    #[optimize(size)]
    pub fn copy_params_from(&mut self, src: &[f32]) {
        assert_eq!(src.len(), self.param_count());
        let mut off = 0;
        let mut pull = |dst: &mut [f32]| {
            dst.copy_from_slice(&src[off..off + dst.len()]);
            off += dst.len();
        };
        pull(&mut self.tok_emb.weight);
        pull(&mut self.stress_emb.weight);
        pull(&mut self.voice_emb.weight);
        pull(&mut self.dw_conv.weight);
        pull(&mut self.dw_conv.bias);
        for r in &mut self.rglrus {
            let mut tmp = vec![0.0f32; r.param_count()];
            pull(&mut tmp);
            r.copy_params_from(&tmp);
        }
        pull(&mut self.norm.gamma);
        pull(&mut self.pw_expand.shadow_weight);
        pull(&mut self.pw_project.shadow_weight);
        for f in &mut self.films {
            pull(&mut f.gamma);
            pull(&mut f.beta);
        }
        pull(&mut self.out_norm.gamma);
        pull(&mut self.head.weight);
        pull(&mut self.head.bias);
        debug_assert_eq!(off, src.len());
    }

    #[optimize(size)]
    pub fn accumulate_grads_into(&self, dst: &mut [f32]) {
        assert_eq!(dst.len(), self.param_count());
        let mut off = 0;
        let mut add = |src: &[f32]| {
            for (d, &s) in dst[off..off + src.len()].iter_mut().zip(src) {
                *d += s;
            }
            off += src.len();
        };
        add(&self.tok_emb.grad_weight);
        add(&self.stress_emb.grad_weight);
        add(&self.voice_emb.grad_weight);
        add(&self.dw_conv.grad_weight);
        add(&self.dw_conv.grad_bias);
        for r in &self.rglrus {
            let mut tmp = vec![0.0f32; r.param_count()];
            r.copy_grads_to(&mut tmp);
            add(&tmp);
        }
        add(&self.norm.grad_gamma);
        add(&self.pw_expand.grad_weight);
        add(&self.pw_project.grad_weight);
        for f in &self.films {
            add(&f.grad_gamma);
            add(&f.grad_beta);
        }
        add(&self.out_norm.grad_gamma);
        add(&self.head.grad_weight);
        add(&self.head.grad_bias);
        debug_assert_eq!(off, dst.len());
    }

    #[optimize(speed)]
    pub fn forward(&mut self, sample: &DurationSample, out_logits: &mut [f32]) {
        let n = sample.token_ids.len();
        let c = self.config.channels;
        let h = self.config.hidden_dim;
        let len_c = n * c;
        let len_h = n * h;
        assert_eq!(out_logits.len(), n * 2);

        self.cached_seq_len = n;
        let mut tok_out = vec![0.0f32; len_c];
        let mut stress_out = vec![0.0f32; len_c];
        self.tok_emb.forward(&sample.token_ids, &mut tok_out);
        self.stress_emb.forward(&sample.stress_ids, &mut stress_out);
        let voice_vec = &self.voice_emb.weight[sample.voice_id * c..(sample.voice_id + 1) * c];

        let mut cur = vec![0.0f32; len_c];
        for i in 0..n {
            let base = i * c;
            for ch in 0..c {
                cur[base + ch] = tok_out[base + ch] + stress_out[base + ch] + voice_vec[ch];
            }
        }

        let mut film_out = vec![0.0f32; len_c];
        let (mut rev_in, mut rev_out) = (Vec::new(), Vec::new());
        for step in 0..self.config.num_loops {
            self.step_inputs[step].clear();
            self.step_inputs[step].extend_from_slice(&cur);

            self.dw_outs[step].resize(len_c, 0.0);
            self.dw_conv.forward(&self.step_inputs[step], n, &mut self.dw_outs[step]);

            self.rglru_outs[step].resize(len_c, 0.0);
            if self.config.bidirectional && step % 2 == 1 {
                reverse_seq(&self.dw_outs[step], n, c, &mut rev_in);
                rev_out.resize(len_c, 0.0);
                self.rglrus[step].forward(&rev_in, n, &mut rev_out);
                reverse_seq(&rev_out, n, c, &mut self.rglru_outs[step]);
            } else {
                self.rglrus[step].forward(&self.dw_outs[step], n, &mut self.rglru_outs[step]);
            }

            self.mix_outs[step].resize(len_c, 0.0);
            for i in 0..len_c {
                self.mix_outs[step][i] = self.dw_outs[step][i] + self.rglru_outs[step][i];
            }

            self.norm_outs[step].resize(len_c, 0.0);
            self.norm.forward(&self.mix_outs[step], n, &mut self.norm_outs[step]);

            self.exp_outs[step].resize(len_h, 0.0);
            self.pw_expand.forward(&self.norm_outs[step], n, &mut self.exp_outs[step]);

            self.act_outs[step].resize(len_h, 0.0);
            Silu::forward(&self.exp_outs[step], &mut self.act_outs[step]);

            self.proj_outs[step].resize(len_c, 0.0);
            self.pw_project.forward(&self.act_outs[step], n, &mut self.proj_outs[step]);

            self.films[step].forward(&self.proj_outs[step], n, &mut film_out);
            for i in 0..len_c {
                cur[i] += film_out[i];
            }
        }

        self.cached_trunk_out = cur;
        self.cached_out_norm.resize(len_c, 0.0);
        self.out_norm.forward(&self.cached_trunk_out, n, &mut self.cached_out_norm);
        self.head.forward(&self.cached_out_norm, n, out_logits);
    }

    #[optimize(speed)]
    pub fn backward(&mut self, sample: &DurationSample, grad_out: &[f32]) {
        let n = self.cached_seq_len;
        let c = self.config.channels;
        let h = self.config.hidden_dim;
        let len_c = n * c;
        let len_h = n * h;
        assert_eq!(grad_out.len(), n * 2);

        let mut grad_out_norm = vec![0.0f32; len_c];
        self.head.backward(&self.cached_out_norm, grad_out, n, &mut grad_out_norm);

        let mut grad_cur = vec![0.0f32; len_c];
        self.out_norm.backward(&self.cached_trunk_out, &grad_out_norm, n, &mut grad_cur);

        let mut grad_proj = vec![0.0f32; len_c];
        let mut grad_act = vec![0.0f32; len_h];
        let mut grad_exp = vec![0.0f32; len_h];
        let mut grad_norm = vec![0.0f32; len_c];
        let mut grad_mix = vec![0.0f32; len_c];
        let mut grad_dw = vec![0.0f32; len_c];
        let mut grad_step_in = vec![0.0f32; len_c];
        let [mut rev_in, mut rev_grad, mut rev_grad_in] = [const { Vec::new() }; 3];

        for step in (0..self.config.num_loops).rev() {
            self.films[step].backward(&self.proj_outs[step], &grad_cur, n, &mut grad_proj);
            self.pw_project.backward(&self.act_outs[step], &grad_proj, n, &mut grad_act);
            Silu::backward(&self.exp_outs[step], &grad_act, &mut grad_exp);
            self.pw_expand.backward(&self.norm_outs[step], &grad_exp, n, &mut grad_norm);
            self.norm.backward(&self.mix_outs[step], &grad_norm, n, &mut grad_mix);

            if self.config.bidirectional && step % 2 == 1 {
                reverse_seq(&self.dw_outs[step], n, c, &mut rev_in);
                reverse_seq(&grad_mix, n, c, &mut rev_grad);
                rev_grad_in.resize(len_c, 0.0);
                self.rglrus[step].backward(&rev_in, &rev_grad, n, &mut rev_grad_in);
                reverse_seq(&rev_grad_in, n, c, &mut grad_dw);
            } else {
                self.rglrus[step].backward(&self.dw_outs[step], &grad_mix, n, &mut grad_dw);
            }
            for i in 0..len_c {
                grad_dw[i] += grad_mix[i];
            }
            self.dw_conv.backward(&self.step_inputs[step], &grad_dw, n, &mut grad_step_in);
            for i in 0..len_c {
                grad_cur[i] += grad_step_in[i];
            }
        }

        self.tok_emb.backward(&sample.token_ids, &grad_cur);
        self.stress_emb.backward(&sample.stress_ids, &grad_cur);
        let gv = &mut self.voice_emb.grad_weight[sample.voice_id * c..(sample.voice_id + 1) * c];
        for i in 0..n {
            let g_i = &grad_cur[i * c..(i + 1) * c];
            for ch in 0..c {
                gv[ch] += g_i[ch];
            }
        }
    }

    /// Serializes this model into the exact binary format expected by
    /// `karikari_engine::duration::DurationModel::from_bytes`.
    #[optimize(size)]
    pub fn export_duration_section(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&ARCH_DURATION_RGLRU_BIT158.to_le_bytes());
        out.extend_from_slice(&(CHIBI_VOCAB_SIZE as u16).to_le_bytes());
        out.extend_from_slice(&(CHIBI_STRESS_SIZE as u16).to_le_bytes());
        out.extend_from_slice(&(CHIBI_VOICES_DEFAULT as u16).to_le_bytes());
        out.extend_from_slice(&(self.config.channels as u16).to_le_bytes());
        out.extend_from_slice(&(self.config.hidden_dim as u16).to_le_bytes());
        out.extend_from_slice(&(self.config.kernel_size as u16).to_le_bytes());
        out.extend_from_slice(&(self.config.num_loops as u16).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&[self.config.bidirectional as u8, 0, 0, 0, 0, 0]);

        let (exp_packed, exp_scale) = self.pw_expand.export_ternary5();
        out.extend_from_slice(&exp_packed);
        out.extend_from_slice(&exp_scale.to_le_bytes());

        let (proj_packed, proj_scale) = self.pw_project.export_ternary5();
        out.extend_from_slice(&proj_packed);
        out.extend_from_slice(&proj_scale.to_le_bytes());

        let mut push_f16 = |slice: &[f32]| {
            for &v in slice {
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        };
        push_f16(&self.tok_emb.weight);
        push_f16(&self.stress_emb.weight);
        push_f16(&self.voice_emb.weight);
        push_f16(&self.dw_conv.weight);
        push_f16(&self.dw_conv.bias);
        for r in &self.rglrus {
            let mut tmp = vec![0.0f32; r.param_count()];
            r.copy_params_to(&mut tmp);
            push_f16(&tmp);
        }
        push_f16(&self.norm.gamma);
        for f in &self.films {
            push_f16(&f.gamma);
            push_f16(&f.beta);
        }
        push_f16(&self.out_norm.gamma);
        push_f16(&self.head.weight);
        push_f16(&self.head.bias);
        out
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DurationEvalMetrics {
    pub eval_loss: f32,
    pub frame_mae: f32,
    pub pause_accuracy: f32,
    pub train_secs: f64,
    pub packed_bytes: usize,
}

/// Evaluates a trained `StudentDurationModel` on held-out duration samples.
#[optimize(size)]
pub fn evaluate_duration_model(
    model: &mut StudentDurationModel,
    eval_samples: &[DurationSample],
) -> (f32, f32, f32) {
    let mut loss_sum = 0.0f64;
    let mut mae_sum = 0.0f64;
    let mut active_tokens = 0usize;
    let mut pause_correct = 0usize;
    let mut pause_total = 0usize;

    for sample in eval_samples {
        let n = sample.token_ids.len();
        let mut pred = vec![0.0f32; n * 2];
        let mut dummy_grad = vec![0.0f32; n * 2];
        model.forward(sample, &mut pred);
        loss_sum += duration_joint_loss(
            &pred,
            &sample.target_durations,
            &sample.is_optional_pause,
            &mut dummy_grad,
        ) as f64;

        for i in 0..n {
            let tgt = sample.target_durations[i];
            if tgt > 0 {
                let p_frames = pred[i * 2].clamp(0.0, 401.0f32.ln()).exp_m1().round().max(1.0);
                mae_sum += (p_frames - tgt as f32).abs() as f64;
                active_tokens += 1;
            }
            if sample.is_optional_pause[i] {
                let pred_present = pred[i * 2 + 1] > 0.0;
                let tgt_present = tgt > 0;
                if pred_present == tgt_present {
                    pause_correct += 1;
                }
                pause_total += 1;
            }
        }
    }

    let eval_loss = (loss_sum / eval_samples.len().max(1) as f64) as f32;
    let frame_mae = (mae_sum / active_tokens.max(1) as f64) as f32;
    let pause_acc =
        if pause_total > 0 { (pause_correct as f64 / pause_total as f64) as f32 } else { 1.0 };
    (eval_loss, frame_mae, pause_acc)
}

/// Trains a `StudentDurationModel` using multi-threaded gradient accumulation + AdamW + cosine LR.
#[optimize(size)]
pub fn train_duration_model(
    config: DurationTrainConfig,
    train_samples: &[DurationSample],
    eval_samples: &[DurationSample],
    epochs: usize,
    batch_size: usize,
    num_threads: usize,
) -> (StudentDurationModel, DurationEvalMetrics) {
    let t_start = Instant::now();
    let mut model = StudentDurationModel::new(config);

    // Initialize log1p(dur) bias to training mean for fast convergence.
    let mut sum_log_dur = 0.0f64;
    let mut active = 0usize;
    for s in train_samples {
        for &d in &s.target_durations {
            if d > 0 {
                sum_log_dur += (1.0 + d as f64).ln();
                active += 1;
            }
        }
    }
    if active > 0 {
        model.head.bias[0] = (sum_log_dur / active as f64) as f32;
    }

    let n_params = model.param_count();
    let mut flat_params = vec![0.0f32; n_params];
    model.copy_params_to(&mut flat_params);

    let mut opt = AdamW::new(n_params, 1e-2, 1e-4);
    let steps_per_epoch = train_samples.len().div_ceil(batch_size.max(1));
    let total_steps = (epochs * steps_per_epoch).max(1);
    let sched = CosineLr::new(1e-2, 2e-4, (total_steps / 10).max(1), total_steps);
    let threads = num_threads.max(1).min(default_num_threads().max(1));

    let mut indices: Vec<usize> = (0..train_samples.len()).collect();
    let mut rng_state = config.seed.wrapping_add(0xD00D_F00D_1234_5678);
    let mut step = 0usize;

    for _epoch in 0..epochs {
        for i in (1..indices.len()).rev() {
            rng_state =
                rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let j = ((rng_state >> 33) as usize) % (i + 1);
            indices.swap(i, j);
        }

        for chunk in indices.chunks(batch_size.max(1)) {
            let batch_refs: Vec<&DurationSample> =
                chunk.iter().map(|&idx| &train_samples[idx]).collect();
            let batch_refs = balance(batch_refs, threads, |s| s.token_ids.len());
            let mut res = accumulate_sample_gradients(
                &batch_refs,
                n_params,
                threads,
                true,
                || {
                    let mut m = StudentDurationModel::new(config);
                    m.copy_params_from(&flat_params);
                    m
                },
                |worker, sample, grad_acc| {
                    worker.zero_grad();
                    let n = sample.token_ids.len();
                    let mut pred = vec![0.0f32; n * 2];
                    let mut grad_out = vec![0.0f32; n * 2];
                    worker.forward(sample, &mut pred);
                    let loss = duration_joint_loss(
                        &pred,
                        &sample.target_durations,
                        &sample.is_optional_pause,
                        &mut grad_out,
                    );
                    worker.backward(sample, &grad_out);
                    worker.accumulate_grads_into(grad_acc);
                    loss
                },
            );

            clip_grad_norm(&mut [&mut res.grads[..]], 1.0);
            opt.lr = sched.lr_at(step);
            opt.step(&mut flat_params, &res.grads);
            step += 1;
        }
    }

    model.copy_params_from(&flat_params);
    let train_secs = t_start.elapsed().as_secs_f64();
    let packed_bytes = model.export_duration_section().len();
    let (eval_loss, frame_mae, pause_accuracy) = evaluate_duration_model(&mut model, eval_samples);
    (model, DurationEvalMetrics { eval_loss, frame_mae, pause_accuracy, train_secs, packed_bytes })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duration_joint_loss_matches_central_finite_differences() {
        let mut pred = vec![1.8f32, 0.3, 2.4, -0.7, 0.9, 1.1, 2.1, -0.2];
        let targets = [0u16, 8, 5, 12];
        let opt = [true, false, true, false];
        let mut grad = vec![0.0f32; pred.len()];
        let _ = duration_joint_loss(&pred, &targets, &opt, &mut grad);

        let eps = 1e-4f32;
        let mut dummy = vec![0.0f32; pred.len()];
        for i in 0..pred.len() {
            let orig = pred[i];
            pred[i] = orig + eps;
            let lp = duration_joint_loss(&pred, &targets, &opt, &mut dummy);
            pred[i] = orig - eps;
            let lm = duration_joint_loss(&pred, &targets, &opt, &mut dummy);
            pred[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!((grad[i] - num).abs() < 2e-3, "idx={i} analytic={} numeric={num}", grad[i]);
        }
    }

    #[test]
    fn student_duration_model_continuous_params_match_finite_differences() {
        let cfg = DurationTrainConfig {
            channels: 6,
            hidden_dim: 12,
            kernel_size: 3,
            num_loops: 2,
            bidirectional: true,
            seed: 7,
        };
        let sample = DurationSample {
            voice_id: 1,
            token_ids: vec![1, 8, 3, 18, 9, 2],
            stress_ids: vec![0, 1, 0, 2, 2, 0],
            target_durations: vec![4, 9, 0, 6, 8, 3],
            is_optional_pause: vec![false, false, true, false, false, false],
        };

        let mut model = StudentDurationModel::new(cfg);
        let n = sample.token_ids.len();
        let mut pred = vec![0.0f32; n * 2];
        let mut grad_out = vec![0.0f32; n * 2];
        model.zero_grad();
        model.forward(&sample, &mut pred);
        let _ = duration_joint_loss(
            &pred,
            &sample.target_durations,
            &sample.is_optional_pause,
            &mut grad_out,
        );
        model.backward(&sample, &grad_out);

        let eval_loss = |m: &mut StudentDurationModel| -> f32 {
            let mut p = vec![0.0f32; n * 2];
            let mut g = vec![0.0f32; n * 2];
            m.forward(&sample, &mut p);
            duration_joint_loss(&p, &sample.target_durations, &sample.is_optional_pause, &mut g)
        };

        let eps = 1e-3f32;
        type PerturbCheck = (&'static str, f32, Box<dyn Fn(&mut StudentDurationModel, f32)>);
        // Check head, dw_conv, rglru[0].a_param, rglru[1].w_r, and tok_emb
        let checks: [PerturbCheck; 5] = [
            ("head.weight[0]", model.head.grad_weight[0], Box::new(|m, d| m.head.weight[0] += d)),
            (
                "dw_conv.weight[2]",
                model.dw_conv.grad_weight[2],
                Box::new(|m, d| m.dw_conv.weight[2] += d),
            ),
            (
                "rglru[0].a_param[1]",
                model.rglrus[0].grad_a_param[1],
                Box::new(|m, d| m.rglrus[0].a_param[1] += d),
            ),
            (
                "rglru[1].w_r[3]",
                model.rglrus[1].grad_w_r[3],
                Box::new(|m, d| m.rglrus[1].w_r[3] += d),
            ),
            (
                "tok_emb[8*6+2]",
                model.tok_emb.grad_weight[8 * 6 + 2],
                Box::new(|m, d| m.tok_emb.weight[8 * 6 + 2] += d),
            ),
        ];

        for (name, analytic, perturb) in checks {
            let mut mp = model.clone();
            perturb(&mut mp, eps);
            let lp = eval_loss(&mut mp);

            let mut mm = model.clone();
            perturb(&mut mm, -eps);
            let lm = eval_loss(&mut mm);

            let numeric = (lp - lm) / (2.0 * eps);
            let tol = 5e-3f32.max(numeric.abs() * 5e-2);
            assert!(
                (analytic - numeric).abs() <= tol,
                "{name}: analytic={analytic} numeric={numeric} tol={tol}"
            );
        }
    }
}
