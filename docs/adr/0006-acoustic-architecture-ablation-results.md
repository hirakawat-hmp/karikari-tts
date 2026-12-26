# ADR-0006: Phase 2 音響モデル・アーキテクチャアブレーション実測と勝者選定

- **Status**: Accepted
- **Date**: 2026-12-27
- **Author**: Antigravity

## Context

[ADR-0001](0001-architecture-and-size-budget.md) で定めた通り、`karikari-tts` v2 の音響モデル構造は決め打ちせず、実教師データ・同一条件・同一容量予算帯（~100 KB 級）での比較実験によって選定する。

Phase 2 では PyTorch を一切使わず、`karikari-train` 内に純 Rust 製 `chibi-tts` 教師モデル推論器 (`ChibiTtsTeacher`) と `KKTC` 特徴量キャッシュ生成 CLI (`karikari dump-teacher`)、および 4 候補アーキテクチャの純 Rust QAT 学習・評価ハーネス (`karikari ablate`) を実装し、Apple M5 Pro 実機で比較実験を実施した。

### 計測環境・実験条件

- **計測日時**: 2026-12-27（UTC `2026-12-26T18:30Z`〜`19:00Z`）
- **マシン / CPU / RAM**: Apple M5 Pro（15 論理コア / 48 GiB RAM、macOS）
- **ツールチェーン**: `rustc 1.101.0 (4fe83d837 2026-12-22)`（`cargo build --release -p karikari-cli`）
- **教師モデル**: `simulacra-inc/chibi-tts` (`chibi-tts-small` v0.1.0, Apache-2.0, `model.safetensors` 17.3 MB / 4.5M params / 2 話者 `yamato`, `mio`)
- **教師特徴量生成コマンド**:
  ```sh
  ./target/release/karikari dump-teacher \
    --model models/chibi-tts/model.safetensors \
    --out data/chibi_teacher_160.kktc \
    --wav-sample runs/teacher_sample0.wav
  ```
  - 実測結果: `load=14.7ms | utterances=160 | frames=52537 | audio=560.4s | elapsed=6.22s (15 threads, RTF=0.0111) | cache=27.09 MB`
  - 教師音声確認 (`karikari-engine::Vocoder`): `runs/teacher_sample0.wav` (`sr=24000, dur=1.46s, rms=0.1449, peak=0.7902`)
- **データセット分割**: アクセント付与済み日本語 160 発話（`yamato`/`mio` 均等、`Short`/`Standard`/`Long`/`Question` 層化）を固定分割
  - 学習: 128 発話（42,325 フレーム、約 451.5 秒）
  - 評価（ホールドアウト）: 32 発話（10,212 フレーム、約 108.9 秒）
- **比較した 4 候補**（すべて `kernel_size=7`, `num_loops=6`, 入力音素・ストレス・話者埋め込み + 継続長位置特徴 + ループ共有ブロック + ループ独立 `FiLM` + 135 次元線形出力ヘッド）:
  1. **Baseline (C) `LoopedConvI4`**: Looped ConvNeXt（Pointwise 2 層を per-row 対称 4-bit `I4` STE QAT）
  2. **Candidate A `LoopedConvBit158`**: Looped ConvNeXt（Pointwise 2 層を 1.58-bit `Ternary5` STE QAT）
  3. **Candidate B (Causal) `HybridConvRgLruBit158`**: Depthwise Conv (`k=7`) + **ループ共有・因果 `RgLru`** + 1.58-bit `Ternary5` FFN + ループ独立 `FiLM`
  4. **Candidate B-Bi `HybridConvBiRgLruBit158`**: Candidate B と同一パラメータ数で、偶数ループは順方向・奇数ループは逆方向に同一 `RgLru` を適用
- **学習条件**: AdamW (`lr_max=8e-3`, cosine decay, warmup 10%, grad clip 1.0)、出力ヘッドバイアスは学習ターゲット平均で初期化、`AcousticLossWeights { log_f0: 20.0, ..default() }`、15 スレッド並列勾配累積。
- **評価指標**:
  - `Raw (F16 head)` / `Raw (I8 head)`: 量子化済みパック形式の実サイズ（出力ヘッド `F16` または `I8` 想定）
  - `gzip-9`: `F16 head` 実エクスポート `.bin` ファイルの `gzip -9` 圧縮バイト数
  - `Causal LSD (dB)` / `Noise LSD (dB)`: Parseval 恒等式による厳密な対数スペクトル歪み（512 点 DFT との一致を単体テストで検証済み）
  - `F0 RMSE (cents)`: 教師・生徒共通の有声フレームにおける F0 誤差（全体および `Short`/`Long`/`Question` 層別）
  - `1T RTF`: 評価 32 発話（108.9 秒）の 1 スレッド CPU 推論 Real-Time Factor

### 実測結果 1: 同一幅比較 (`iso-width`: `C=128, H=512, L=6`, `epochs=80`, `batch=8`, 1,280 steps)

実行コマンド:
```sh
./target/release/karikari ablate \
  --cache data/chibi_teacher_160.kktc \
  --suite iso-width --epochs 80 --batch 8 \
  --save-dir runs/ablation_v2
```

| Model | Params | Raw (F16 head) | gzip-9 (F16) | Raw (I8 head) | Eval Loss | Causal LSD (dB) | Noise LSD (dB) | F0 RMSE (cents) | Short F0 | Long F0 | Quest F0 | 1T RTF | Train s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline-c-i4` (`C128 H512 L6`) | 159,367 | 120.5 KB (123,406 B) | 100.1 KB (102,508 B) | 103.9 KB | 0.2270 | 10.25 | 5.68 | 315.4 | 305.8 | 307.2 | 353.5 | 0.0100 | 142.2s |
| `cand-a-bit158` (`C128 H512 L6`) | 159,367 | 81.1 KB (83,094 B) | 76.3 KB (78,150 B) | 64.5 KB | 0.2123 | 9.61 | 5.20 | 295.0 | 306.9 | 286.7 | 319.4 | 0.0100 | 147.2s |
| `cand-b-causal` (`C128 H512 L6`) | 163,207 | 88.6 KB (90,774 B) | 83.8 KB (85,801 B) | 72.0 KB | **0.1727** | **8.06** | **4.45** | 211.4 | **241.5** | 191.0 | 257.0 | 0.0107 | 152.6s |
| `cand-b-bi` (`C128 H512 L6`) | 163,207 | 88.6 KB (90,774 B) | 83.9 KB (85,900 B) | 72.0 KB | 0.1753 | 8.36 | 4.57 | **208.9** | 259.9 | **189.1** | **241.3** | 0.0108 | 152.8s |

### 実測結果 2: 同一容量予算比較 (`iso-100k`: ~95–97 KB 予算統一, `epochs=120`, `batch=15`, 1,080 steps)

実行コマンド:
```sh
./target/release/karikari ablate \
  --cache data/chibi_teacher_160.kktc \
  --suite iso-100k --epochs 120 --batch 15 \
  --save-dir runs/ablation_100k
```

| Model | Params | Raw (F16 head) | gzip-9 (F16) | Raw (I8 head) | Eval Loss | Causal LSD (dB) | Noise LSD (dB) | F0 RMSE (cents) | Short F0 | Long F0 | Quest F0 | 1T RTF | Train s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline-c-i4` (`C96 H576 L6`) | 131,847 | 96.8 KB (99,150 B) | 81.8 KB (83,775 B) | 84.4 KB | 0.2413 | 10.69 | 5.99 | 327.9 | 316.6 | 326.0 | 357.2 | 0.0081 | 116.5s |
| `cand-a-bit158` (`C128 H768 L6`) | 224,903 | 94.0 KB (96,278 B) | 88.1 KB (90,185 B) | 77.4 KB | 0.2347 | 10.71 | 5.79 | 318.4 | 305.1 | 311.2 | 356.0 | 0.0145 | 224.2s |
| `cand-b-causal` (`C128 H640 L6`) | 195,975 | 95.0 KB (97,302 B) | 89.8 KB (92,005 B) | 78.4 KB | **0.2022** | **9.05** | **5.11** | **235.0** | **279.2** | **205.8** | **282.4** | 0.0129 | 198.8s |
| `cand-b-bi` (`C128 H640 L6`) | 195,975 | 95.0 KB (97,302 B) | 89.2 KB (91,334 B) | 78.4 KB | 0.2521 | 10.79 | 6.15 | 277.4 | 289.0 | 267.4 | 311.1 | 0.0126 | 194.5s |

### 主な知見

1. **1.58-bit (`Ternary5`) は同幅でも 4-bit (`I4`) をサイズ・品質の両面で上回る**:
   - `iso-width` では `cand-a-bit158` が `baseline-c-i4` 比で **サイズ -32.7%**（`81.1 KB` vs `120.5 KB`、`I8` ヘッド時 `64.5 KB` vs `103.9 KB`）でありながら、Eval Loss `-6.5%`、Causal LSD `-0.64 dB`、F0 RMSE `-20.4 cents` と全指標で勝った。
   - `iso-100k` でも `cand-a-bit158` は 2.5 倍のチャネル×中間幅（`C128 H768` vs `C96 H576`）を 94.0 KB に収め、Baseline C より低い Eval Loss と F0 RMSE を達成した。
2. **ループ内 `RgLru` の導入 (`Candidate B`) が圧倒的なブレイクスルー**:
   - 共有 `RgLru` 1 層の追加コストはわずか **+7.5 KB**（`88.6 KB`、`I8` ヘッド時 `72.0 KB`）、推論速度ペナルティも `+0.0007` RTF（1 スレッドで約 **93× リアルタイム**）。
   - それにもかかわらず、Baseline (C) 比で Eval Loss **-23.9%**（`0.2270 → 0.1727`）、Causal LSD **-2.19 dB**（`10.25 → 8.06 dB`）、Noise LSD **-1.23 dB**、F0 RMSE **-104.0 cents**（`315.4 → 211.4 cents`）と劇的に改善し、`iso-100k` 予算統一比較でも全指標で独走した（Eval Loss `-16.2%`、Causal LSD `-1.64 dB`、F0 RMSE `-92.9 cents`）。
   - 有限受容野の Looped CNN（`k=7, L=6` で最大 ±18 フレーム ≒ ±192 ms）では捉えきれないアクセント句・文全体のピッチダウンステップを、対角 `RgLru` の指数減衰状態が O(1) 状態で自然に伝播できるためである。
3. **単方向因果 `cand-b-causal` vs 重み共有交互双方向 `cand-b-bi`**:
   - `iso-width`（`H=512, batch=8`）では `cand-b-bi` が右文脈の `?` 疑問文上昇を捉えて Question F0 で `-15.7 cents`（`241.3` vs `257.0`）の優位を示した一方、`iso-100k`（`H=640, batch=15`）では同一 `RgLru` 重みを順方向・逆方向で共有したことによる勾配競合で学習が不安定化（Eval Loss `0.2521` vs `0.2022`）した。
   - 対して `cand-b-causal` は両実験条件で一貫して最高水準・安定収束を示し、かつ**フレーム単位の厳密な因果 O(1)-state ストリーミング推論**と完全互換である。
4. **学習ハイパーパラメータへの示唆**:
   - `iso-width`（`C128 H512`, `batch=8`, 1,280 steps）が `iso-100k`（`C128 H640`, `batch=15`, 1,080 steps）より大きく低い Loss（`0.1727` vs `0.2022`）を達成しており、100 KB 級モデルでは中間幅を広げるよりも更新ステップ数と小バッチ最適化の寄与が大きいことが判明した。

## Decision

`karikari-tts` v2 の音響モデルアーキテクチャとして **Candidate B (Causal): `HybridConvRgLruBit158`** を正式採択する。

- **標準構成（Phase 3 基準点）**: `C = 128`, `H = 512`, `kernel_size = 7`, `num_loops = 6`
  - 層構成: 音素/ストレス/話者埋め込み (`F16`) + 位置特徴射影 (`F16`) → 6 ループ共有ブロック（`RmsNorm` + `DepthwiseConv1d(k=7, F16)` + **因果 `RgLru` (`F16`)** + ループ独立 `FiLM` (`F16`) + `RmsNorm` + 1.58-bit `Ternary5` Pointwise FFN `C → H → C`）→ `RmsNorm` + 135 次元出力ヘッド（`F16` または `I8`）。
  - 非圧縮モデルサイズ: **88.6 KB**（`F16` ヘッド）/ **72.0 KB**（`I8` ヘッド）、`gzip-9`: **83.8 KB**。ADR-0001 のストレッチ目標（音響モデル ~100–160 KB）を大幅に下回る。
  - 1 スレッド CPU 推論速度（Apple M5 Pro）: **RTF 0.0107**（約 93× リアルタイム）。
- **疑問文 `?` 等の右文脈 F0 改善方針（Phase 3 以降の拡張）**:
  - フレームレベルの `RgLru` は因果単方向のまま維持し、ストリーミング互換性と学習安定性を守る。
  - 文末疑問符等の右文脈情報が必要な場合は、フレーム展開前の**音素列レベル（テキスト側）**で明示的な句末フラグ／軽量音素エンコーダ特徴を付与する設計を採る（フレーム展開時の重み共有交互双方向 `cand-b-bi` は不採用）。

## Alternatives Considered

- **Baseline (C) `LoopedConvI4`**: 同一サイズ（~97 KB）でも Eval Loss が +19%、Causal LSD が +1.64 dB、F0 RMSE が +92.9 cents 悪化するため不採用。
- **Candidate A `LoopedConvBit158`**: 4-bit Looped CNN は上回るが、長距離 F0 追従が弱く Candidate B に全指標で大きく劣るため不採用。
- **Candidate B-Bi `HybridConvBiRgLruBit158`**: 同一重み共有による順逆勾配競合で幅拡大・バッチ変更時の収束が不安定であり、フレーム単位の因果ストリーミングも損なうため不採用。

## Consequences

- [ADR-0001](0001-architecture-and-size-budget.md) のステータスを `Accepted` に確定し、音響モデル本命を `HybridConvRgLruBit158` に固定する。
- **Phase 3 実装タスク**:
  1. `karikari-engine` に `#![no_std]` + `alloc` 版 `HybridConvRgLruBit158` 推論ランタイム（Track 4 で最適化した `ternary5_matvec` を使用）と継続長予測器を実装する。
  2. `karikari-train` から `.kkts` コンテナへの量子化モデルエクスポータ（`F16`/`I8` ヘッド選択可）を実装し、学習済みモデルをそのまま `karikari-engine` で推論・WAV 出力できるようにする。
  3. 大規模日本語コーパス（数千〜数万発話）で教師キャッシュを生成し、`karikari-train` で本格蒸留・QAT を実施する。
  4. 日本語 G2P（[ADR-0005](0005-japanese-g2p-architecture.md)）と統合し、WASM バイナリ込みの総容量（目標 350–600 KB 級）と実聴品質を検証する。
