//! `.kkts` binary bundle exporter connecting `karikari-train` QAT models to `karikari-engine`.

use karikari_core::container::{ContainerBuilder, SectionKind};
use karikari_core::g2p::{CHIBI_STRESS_SIZE, CHIBI_VOCAB_SIZE, CHIBI_VOICES_DEFAULT};
use karikari_core::quant::{f32_to_f16, quantize_i8_per_row};
use karikari_core::{ACOUSTIC_DIM, QuantKind};
use karikari_engine::acoustic::ARCH_HYBRID_CONV_RGLRU_BIT158;
use karikari_engine::g2p::DictBuilder;

use crate::ablation::{ArchKind, StudentAcousticModel};
use crate::duration::StudentDurationModel;

/// Serializes a trained `HybridConvRgLruBit158` acoustic model into a `SectionKind::AcousticModel`
/// binary payload directly readable by `karikari_engine::AcousticModel::from_bytes`.
#[optimize(size)]
pub fn export_acoustic_section(
    model: &StudentAcousticModel,
    head_quant: QuantKind,
) -> Result<Vec<u8>, &'static str> {
    if model.config.arch != ArchKind::HybridConvRgLruBit158 {
        return Err("only HybridConvRgLruBit158 (ADR-0006) is supported for .kkts export");
    }
    if !matches!(head_quant, QuantKind::F16 | QuantKind::I8) {
        return Err("head_quant must be QuantKind::F16 or QuantKind::I8");
    }
    let ((exp_packed, exp_scale), (proj_packed, proj_scale)) =
        model.export_pointwise_ternary5().ok_or("missing Ternary5 pointwise layers")?;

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
    out.extend_from_slice(&[0u8; 5]);

    out.extend_from_slice(&exp_packed);
    out.extend_from_slice(&exp_scale.to_le_bytes());
    out.extend_from_slice(&proj_packed);
    out.extend_from_slice(&proj_scale.to_le_bytes());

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
    push_f16(&mut out, &model.dw_conv.weight);
    push_f16(&mut out, &model.dw_conv.bias);
    for r in &model.rglrus {
        let mut tmp = vec![0.0f32; r.param_count()];
        r.copy_params_to(&mut tmp);
        push_f16(&mut out, &tmp);
    }
    push_f16(&mut out, &model.norm.gamma);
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

/// Builds a compact starter `KKGD` Japanese G2P exception dictionary covering everyday kanji words,
/// greetings, weather, time, and technical/TTS terms.
#[optimize(size)]
pub fn build_starter_g2p_dict() -> Vec<u8> {
    const ENTRIES: &[(&str, &str, u8)] = &[
        ("今日", "キョウ", 1),
        ("明日", "アシタ", 3),
        ("昨日", "キノウ", 2),
        ("毎日", "マイニチ", 1),
        ("今朝", "ケサ", 1),
        ("今夜", "コンヤ", 1),
        ("天気", "テンキ", 1),
        ("良い", "ヨイ", 1),
        ("いい", "イイ", 1),
        ("晴れ", "ハレ", 2),
        ("雨", "アメ", 1),
        ("風", "カゼ", 0),
        ("気温", "キオン", 0),
        ("東京", "トウキョウ", 0),
        ("大阪", "オオサカ", 0),
        ("日本", "ニホン", 2),
        ("日本語", "ニホンゴ", 0),
        ("音声", "オンセイ", 1),
        ("音声合成", "オンセイゴウセイ", 5),
        ("合成", "ゴウセイ", 0),
        ("軽量", "ケイリョウ", 0),
        ("高速", "コウソク", 0),
        ("純", "ジュン", 1),
        ("モデル", "モデル", 1),
        ("量子化", "リョウシカ", 0),
        ("学習", "ガクシュウ", 0),
        ("推論", "スイロン", 0),
        ("速度", "ソクド", 1),
        ("品質", "ヒンシツ", 0),
        ("時間", "ジカン", 0),
        ("午前", "ゴゼン", 1),
        ("午後", "ゴゴ", 1),
        ("会議", "カイギ", 1),
        ("開始", "カイシ", 0),
        ("予定", "ヨテイ", 0),
        ("確認", "カクニン", 0),
        ("準備", "ジュンビ", 1),
        ("完了", "カンリョウ", 0),
        ("実行", "ジッコウ", 0),
        ("結果", "ケッカ", 0),
        ("報告", "ホウコク", 0),
        ("質問", "シツモン", 0),
        ("問題", "モンダイ", 0),
        ("解決", "カイケツ", 0),
        ("開発", "カイハツ", 0),
        ("設計", "セッケイ", 0),
        ("実装", "ジッソウ", 0),
        ("検証", "ケンショウ", 0),
        ("実験", "ジッケン", 0),
        ("評価", "ヒョウカ", 1),
        ("比較", "ヒカク", 0),
        ("改善", "カイゼン", 0),
        ("最適", "サイテキ", 0),
        ("最小", "サイショウ", 0),
        ("最大", "サイダイ", 0),
        ("合計", "ゴウケイ", 0),
        ("容量", "ヨウリョウ", 3),
        ("電車", "デンシャ", 0),
        ("駅", "エキ", 1),
        ("到着", "トウチャク", 0),
        ("出発", "シュッパツ", 0),
        ("散歩", "サンポ", 0),
        ("公園", "コウエン", 0),
        ("図書館", "トショカン", 2),
        ("音楽", "オンガク", 1),
        ("映画", "エイガ", 1),
        ("料理", "リョウリ", 1),
        ("朝食", "チョウショク", 0),
        ("昼食", "チュウショク", 0),
        ("夕食", "ユウショク", 0),
        ("仕事", "シゴト", 0),
        ("休み", "ヤスミ", 3),
        ("元気", "ゲンキ", 1),
        ("大丈夫", "ダイジョウブ", 3),
        ("本当", "ホントウ", 0),
        ("お願い", "オネガイ", 0),
        ("感謝", "カンシャ", 1),
        ("安心", "アンシン", 0),
        ("注意", "チュウイ", 1),
        ("重要", "ジュウヨウ", 0),
        ("必要", "ヒツヨウ", 0),
        ("可能", "カノウ", 0),
        ("簡単", "カンタン", 0),
        ("便利", "ベンリ", 1),
        ("新しい", "アタラシイ", 4),
        ("美しい", "ウツクシイ", 4),
        ("楽しい", "タノシイ", 3),
        ("美味しい", "オイシイ", 3),
        ("嬉しい", "ウレシイ", 3),
        ("寒い", "サムイ", 2),
        ("暑い", "アツイ", 2),
        ("暖かい", "アタタカイ", 4),
        ("涼しい", "スズシイ", 3),
        ("静か", "シズカ", 1),
        ("明るい", "アカルイ", 0),
        ("早い", "ハヤイ", 2),
        ("速い", "ハヤイ", 2),
        ("高い", "タカイ", 2),
        ("低い", "ヒクイ", 2),
        ("大きい", "オオキイ", 3),
        ("小さい", "チイサイ", 3),
        ("多い", "オオイ", 1),
        ("少ない", "スクナイ", 3),
        ("私", "ワタシ", 0),
        ("僕", "ボク", 1),
        ("彼", "カレ", 1),
        ("彼女", "カノジョ", 1),
        ("皆さん", "ミナサン", 2),
        ("先生", "センセイ", 3),
        ("友達", "トモダチ", 0),
        ("家族", "カゾク", 1),
        ("世界", "セカイ", 1),
        ("未来", "ミライ", 1),
        ("自然", "シゼン", 0),
        ("言葉", "コトバ", 3),
        ("声", "コエ", 1),
        ("音", "オト", 2),
        ("春", "ハル", 1),
        ("夏", "ナツ", 2),
        ("秋", "アキ", 1),
        ("冬", "フユ", 2),
        ("桜", "サクラ", 0),
        ("山", "ヤマ", 2),
        ("海", "ウミ", 1),
        ("空", "ソラ", 1),
        ("星", "ホシ", 0),
        ("花", "ハナ", 2),
        ("水", "ミズ", 0),
        ("お茶", "オチャ", 0),
        ("本", "ホン", 1),
        ("手紙", "テガミ", 0),
        ("写真", "シャシン", 0),
        ("電話", "デンワ", 0),
        ("名前", "ナマエ", 0),
        ("場所", "バショ", 0),
        ("理由", "リユウ", 0),
        ("方法", "ホウホウ", 0),
        ("意味", "イミ", 1),
        ("経験", "ケイケン", 0),
        ("目標", "モクヒョウ", 0),
        ("成功", "セイコウ", 0),
        ("挑戦", "チョウセン", 0),
        ("協力", "キョウリョク", 0),
        ("健康", "ケンコウ", 0),
        ("運動", "ウンドウ", 0),
        ("旅行", "リョコウ", 0),
        ("買い物", "カイモノ", 0),
        ("約束", "ヤクソク", 0),
        ("説明", "セツメイ", 0),
        ("連絡", "レンラク", 0),
        ("相談", "ソウダン", 0),
        ("挨拶", "アイサツ", 1),
        ("返事", "ヘンジ", 3),
    ];

    let mut builder = DictBuilder::new();
    for &(surface, kana, accent) in ENTRIES {
        builder.insert(surface, kana, accent);
    }
    builder.build()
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
        let ac_cfg = StudentConfig {
            arch: ArchKind::HybridConvRgLruBit158,
            channels: 16,
            hidden_dim: 32,
            kernel_size: 3,
            num_loops: 2,
            seed: 11,
        };
        let dur_cfg = DurationTrainConfig {
            channels: 16,
            hidden_dim: 32,
            kernel_size: 3,
            num_loops: 2,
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
            target_135: vec![0.0f32; num_frames * ACOUSTIC_DIM],
        };
        let mut train_ac_out = vec![0.0f32; num_frames * ACOUSTIC_DIM];
        acoustic.forward(&ac_sample, &mut train_ac_out);

        for (head_quant, tol) in [(QuantKind::F16, 1.5e-2f32), (QuantKind::I8, 5e-2f32)] {
            let kkts = export_kkts_bundle(
                &acoustic,
                &duration,
                head_quant,
                Some(build_starter_g2p_dict()),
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
                engine.synthesize_text_wav("今日は良い天気ですね。", 0, 1.0, 42).unwrap();
            assert_eq!(&wav[0..4], b"RIFF");
            assert_eq!(&wav[8..12], b"WAVE");
            assert!(info.num_frames > 10);
            assert!(info.num_samples == info.num_frames * karikari_core::HOP_LENGTH);
        }
    }
}
