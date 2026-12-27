//! `.kkts` binary bundle exporter connecting `karikari-train` QAT models to `karikari-engine`.

use karikari_core::container::{ContainerBuilder, SectionKind};
use karikari_core::g2p::{CHIBI_STRESS_SIZE, CHIBI_VOCAB_SIZE, CHIBI_VOICES_DEFAULT};
use karikari_core::quant::{f32_to_f16, quantize_i8_per_row};
use karikari_core::{ACOUSTIC_DIM, QuantKind};
use karikari_engine::acoustic::ARCH_HYBRID_CONV_RGLRU_BIT158;

use crate::ablation::{ArchKind, StudentAcousticModel};
use crate::duration::StudentDurationModel;

/// Serializes a trained `HybridConvRgLruBit158` acoustic model into a `SectionKind::AcousticModel`
/// binary payload directly readable by `karikari_engine::AcousticModel::from_bytes`.
#[optimize(size)]
pub fn export_acoustic_section(
    model: &StudentAcousticModel,
    head_quant: QuantKind,
) -> Result<Vec<u8>, &'static str> {
    let bidirectional = match model.config.arch {
        ArchKind::HybridConvRgLruBit158 => false,
        ArchKind::HybridConvBiRgLruBit158 => true,
        _ => return Err("only the 1.58-bit models with RgLru can be exported to .kkts"),
    };
    if !matches!(head_quant, QuantKind::F16 | QuantKind::I8) {
        return Err("head_quant must be QuantKind::F16 or QuantKind::I8");
    }
    let pointwise = model.export_pointwise_ternary5().ok_or("missing Ternary5 pointwise layers")?;

    let mut out = Vec::new();
    out.extend_from_slice(&ARCH_HYBRID_CONV_RGLRU_BIT158.to_le_bytes());
    out.extend_from_slice(&(CHIBI_VOCAB_SIZE as u16).to_le_bytes());
    out.extend_from_slice(&(CHIBI_STRESS_SIZE as u16).to_le_bytes());
    out.extend_from_slice(&(CHIBI_VOICES_DEFAULT as u16).to_le_bytes());
    out.extend_from_slice(&(model.config.channels as u16).to_le_bytes());
    out.extend_from_slice(&(model.config.hidden_dim as u16).to_le_bytes());
    out.extend_from_slice(&(model.config.kernel_size as u16).to_le_bytes());
    out.extend_from_slice(&(model.config.num_loops as u16).to_le_bytes());
    out.extend_from_slice(&(ACOUSTIC_DIM as u16).to_le_bytes());
    out.push(head_quant as u8);
    out.extend_from_slice(&[model.config.num_blocks as u8, bidirectional as u8, 0, 0, 0]);

    for (expand, project) in pointwise {
        for (packed, scale) in [expand, project] {
            out.extend_from_slice(&packed);
            out.extend_from_slice(&scale.to_le_bytes());
        }
    }

    fn push_f16(out: &mut Vec<u8>, slice: &[f32]) {
        for &v in slice {
            out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
    }
    push_f16(&mut out, &model.tok_emb.weight);
    push_f16(&mut out, &model.stress_emb.weight);
    push_f16(&mut out, &model.voice_emb.weight);
    push_f16(&mut out, &model.frame_pos.weight);
    push_f16(&mut out, &model.frame_pos.bias);
    for b in &model.blocks {
        push_f16(&mut out, &b.dw_conv.weight);
        push_f16(&mut out, &b.dw_conv.bias);
    }
    for r in &model.rglrus {
        let mut tmp = vec![0.0f32; r.param_count()];
        r.copy_params_to(&mut tmp);
        push_f16(&mut out, &tmp);
    }
    for b in &model.blocks {
        push_f16(&mut out, &b.norm.gamma);
    }
    for f in &model.films {
        push_f16(&mut out, &f.gamma);
        push_f16(&mut out, &f.beta);
    }
    push_f16(&mut out, &model.out_norm.gamma);

    match head_quant {
        QuantKind::F16 => {
            push_f16(&mut out, &model.head.weight);
            push_f16(&mut out, &model.head.bias);
        }
        QuantKind::I8 => {
            let (q, scales) =
                quantize_i8_per_row(&model.head.weight, model.head.out_dim, model.head.in_dim);
            out.extend(q.iter().map(|&v| v as u8));
            push_f16(&mut out, &scales);
            push_f16(&mut out, &model.head.bias);
        }
        _ => unreachable!(),
    }

    Ok(out)
}

/// Packs acoustic, duration, optional `KKGD` dictionary, and optional metadata into a `.kkts` file.
#[optimize(size)]
pub fn export_kkts_bundle(
    acoustic: &StudentAcousticModel,
    duration: &StudentDurationModel,
    head_quant: QuantKind,
    g2p_dict_bytes: Option<Vec<u8>>,
    metadata: Option<Vec<u8>>,
) -> Result<Vec<u8>, &'static str> {
    let acoustic_sec = export_acoustic_section(acoustic, head_quant)?;
    let duration_sec = duration.export_duration_section();
    let head_flag = if head_quant == QuantKind::I8 { 1 } else { 0 };

    let mut builder = ContainerBuilder::new(QuantKind::Ternary5, head_flag as u8);
    builder.add_section(SectionKind::AcousticModel, head_flag, acoustic_sec);
    builder.add_section(SectionKind::DurationModel, 0, duration_sec);
    if let Some(dict) = g2p_dict_bytes {
        builder.add_section(SectionKind::G2pDict, 0, dict);
    }
    if let Some(meta) = metadata {
        builder.add_section(SectionKind::Metadata, 0, meta);
    }
    Ok(builder.build())
}

#[cfg(test)]
mod tests {
    use super::*;
    use karikari_core::g2p::katakana_phrases_to_chibi_input;
    use karikari_engine::TtsEngine;

    use crate::ablation::{AcousticSample, StudentConfig};
    use crate::duration::{DurationSample, DurationTrainConfig};
    use crate::teacher::UtteranceCategory;

    #[test]
    fn train_to_kkts_to_engine_exact_parity_f16_and_i8() {
        check_parity(ArchKind::HybridConvRgLruBit158, 1);
        check_parity(ArchKind::HybridConvBiRgLruBit158, 3);
    }

    fn check_parity(arch: ArchKind, num_blocks: usize) {
        let ac_cfg = StudentConfig {
            arch,
            channels: 16,
            hidden_dim: 32,
            kernel_size: 3,
            num_loops: 3,
            num_blocks,
            seed: 11,
        };
        let dur_cfg = DurationTrainConfig {
            channels: 16,
            hidden_dim: 32,
            kernel_size: 3,
            num_loops: 3,
            bidirectional: arch == ArchKind::HybridConvBiRgLruBit158,
            seed: 22,
        };

        let mut acoustic = StudentAcousticModel::new(ac_cfg);
        let mut duration = StudentDurationModel::new(dur_cfg);
        // Set realistic duration bias (~6 frames) so synthesis produces valid audio.
        duration.head.bias[0] = 1.95;

        let (toks_u16, stress_i8) =
            katakana_phrases_to_chibi_input(&[("コンニチワ", 0, None)], None);
        let dur_sample = DurationSample {
            voice_id: 0,
            token_ids: toks_u16.iter().map(|&t| t as usize).collect(),
            stress_ids: stress_i8.iter().map(|&s| s.max(0) as usize).collect(),
            target_durations: vec![6u16; toks_u16.len()],
            is_optional_pause: vec![false; toks_u16.len()],
        };
        let mut train_dur_logits = vec![0.0f32; toks_u16.len() * 2];
        duration.forward(&dur_sample, &mut train_dur_logits);

        // Build expanded sample for acoustic parity test.
        let num_frames = 12usize;
        let ac_sample = AcousticSample {
            id: 0,
            category: UtteranceCategory::Short,
            voice_id: 0,
            num_frames,
            token_ids: (0..num_frames).map(|i| toks_u16[i % toks_u16.len()] as usize).collect(),
            stress_ids: (0..num_frames)
                .map(|i| stress_i8[i % stress_i8.len()].max(0) as usize)
                .collect(),
            pos_feats: (0..num_frames)
                .flat_map(|i| {
                    let r = (i as f32 + 0.5) / num_frames as f32;
                    [r, 1.0 - r, (1.0 + num_frames as f32).ln() / 4.0]
                })
                .collect(),
            target_f16: vec![0; num_frames * ACOUSTIC_DIM],
        };
        let mut train_ac_out = vec![0.0f32; num_frames * ACOUSTIC_DIM];
        acoustic.forward(&ac_sample, &mut train_ac_out);

        for (head_quant, tol) in [(QuantKind::F16, 1.5e-2f32), (QuantKind::I8, 5e-2f32)] {
            let kkts = export_kkts_bundle(
                &acoustic,
                &duration,
                head_quant,
                None,
                Some(b"karikari-test".to_vec()),
            )
            .expect("export kkts");

            let engine = TtsEngine::from_kkts_bytes(&kkts).expect("load kkts");

            // 1. Duration parity between karikari-train and karikari-engine
            let eng_dur_logits = engine.duration.infer_logits(&toks_u16, &stress_i8, 0).unwrap();
            let max_dur_diff = train_dur_logits
                .iter()
                .zip(&eng_dur_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_dur_diff < 1e-2,
                "{head_quant:?} duration parity diff too large: {max_dur_diff}"
            );

            // 2. Acoustic parity between karikari-train and karikari-engine
            let frame_toks: Vec<u16> = ac_sample.token_ids.iter().map(|&t| t as u16).collect();
            let frame_stress: Vec<i8> = ac_sample.stress_ids.iter().map(|&s| s as i8).collect();
            let eng_ac_out = engine
                .acoustic
                .infer_frames(&frame_toks, &frame_stress, &ac_sample.pos_feats, 0)
                .unwrap();
            let mean_ac_diff =
                train_ac_out.iter().zip(&eng_ac_out).map(|(a, b)| (a - b).abs()).sum::<f32>()
                    / (train_ac_out.len() as f32);
            assert!(
                mean_ac_diff < tol,
                "{head_quant:?} acoustic parity MAE too large: {mean_ac_diff} (tol {tol})"
            );

            // 3. End-to-end Japanese text -> WAV synthesis via TtsEngine
            let (wav, info) =
                engine.synthesize_text_wav("キョウハ、ヨイテンキデスネ。", 0, 1.0, 42).unwrap();
            assert_eq!(&wav[0..4], b"RIFF");
            assert_eq!(&wav[8..12], b"WAVE");
            assert!(info.num_frames > 10);
            assert!(info.num_samples == info.num_frames * karikari_core::HOP_LENGTH);
        }
    }
}
