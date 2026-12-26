# ADR-0001: 全体アーキテクチャ・総容量予算・モデル構造アブレーション計画

- **Status**: Accepted（2026-12-27、[ADR-0006](0006-acoustic-architecture-ablation-results.md) のアブレーション実測により **Candidate B (Causal) `HybridConvRgLruBit158`** を採択）
- **Date**: 2026-12-26
- **Author**: Antigravity

## Context

`chibi-tts`（Apache-2.0、音声モデル 4-bit で 3.10 MB、読みモデル `chibi-yomi` 6.8 MB）を出発点として、参考実装 `mame-tts` は G2P・音響モデル・ボコーダー・ランタイムの合計を約 **634 KB**（`mame-yomi` 253 KB + `chibi-tts-looped-cnn` 202 KB + 英語 G2P 107 KB + Runtime 72 KB）まで圧縮している。

`karikari-tts` v2 では、旧 v0.1.0（`chibi-tts-rs` 依存・外部 G2P 込み約 3.5 MB）から独立し、**純 Rust 製の独自推論エンジンと独自モデル構成**を一から設計する。最大の疑問点は以下の 2 つである：

1. 音響モデルにおいて **Looped CNN (4-bit)** が最適解なのか、それとも **1.58-bit (BitNet / 3値) 混合量子化** や **極小リカレンス (RG-LRU / 因果 GRU)** の組み合わせで、さらに容量と品質・速度のパレート最適を押し広げられるか。
2. 日本語専用スコープでは G2P が全体の最大容量要因になりやすいため、音響モデルだけでなく **G2P も含めた総容量予算** をどう配分するか。

## Decision

### 1. 全体パイプラインとターゲット制約

- **対象スコープ（Phase 1）**: 日本語（`yamato` / `mio`）、24 kHz モノラル出力。英語対応・モーラ単位調声は Phase 2 以降の拡張ポイントとして中間表現（音素・継続長・F0/韻律プラン）を分離しておく。
- **音響パラメータ & ボコーダー**: `chibi-tts` 互換の 10.67 ms フレーム（`hop = 256` @ 24 kHz、[ADR-0004](0004-acoustic-params-and-vocoder.md)）・135 次元音響パラメータ＋学習パラメータ不要の **Source-Filter ボコーダー** を純 Rust (`no_std` + `alloc`) で実装する。
- **コンテナ形式**: 独自バイナリコンテナ `.kkts` (`karikari-core::container`) に G2P + 音響モデルの全セクションを同梱し、実行時の外部依存・外部ダウンロードをゼロにする。
- **ストリーミング互換性**: 音響モデルは局所受容野（または定数状態の因果/準因果リカレンス）を原則とし、将来フレーム単位の低遅延ストリーミング（TTFA ~80–100 ms）をそのまま実装できる構造にする。

### 2. 総容量予算（日本語フルバンドル、非圧縮バイト）

| コンポーネント | 予算上限 (< 1 MB 目標) | ストレッチ目標 (~450 KB 級) | 主な圧縮手段 |
|---|---:|---:|---|
| 日本語 G2P + 例外辞書 | ≤ 300 KB | ~160–200 KB | 1.58-bit 混合ニューラル G2P + 圧縮ハッシュ辞書 (MPHF / Front-coding) |
| 音響モデル + 継続長予測 | ≤ 300 KB | ~100–160 KB | 1.58-bit (5-trit/byte) 混合量子化 × 重み共有 (Looped / RG-LRU) |
| 推論ランタイム (WASM SIMD) | ≤ 100 KB | ~40–60 KB | `no_std` + `alloc`、外部依存ゼロ、Rust 1.101 `#[optimize(size/speed)]`、`trim-paths` |
| **合計** | **≤ 700 KB** | **~300–420 KB** | 配信時（brotli/gzip）は 3 値スパース性でさらに縮小 |

### 3. 混合量子化方針（1.58-bit `Ternary5` の適用ルール）

- **1.58-bit (`Ternary5`, 5 trit/byte = 1.60 bit/param)** を適用する層: パラメータ数の 90% 以上を占める Pointwise `1x1` / FFN 行列（`BitLinear` + `RmsNorm`）。
- **高精度（`F16` または `I8`）を残す層**: パラメータ数が極めて小さく量子化感度の高い Depthwise Conv、正規化係数、ループ段ごとの FiLM (scale/shift)、音素埋め込み、最終 135 次元出力ヘッド。
- 重み共有（Looped）と 1.58-bit を併用する場合は、ループ反復時の誤差増幅を抑えるため、**段ごとの独立 FiLM / ステップ埋め込み**を必須とする。

### 4. アブレーション実験計画（決め打ち禁止）

アーキテクチャの最終選定は、M5 Mac 上で同一教師データ・同一予算（例: 100 KB / 150 KB / 200 KB 帯）の比較実験を行ってから `Accepted` に確定する。

| 候補 | 構造 | 重み表現 | 検証する仮説 |
|---|---|---|---|
| **Baseline (C)** | Looped Depthwise-Separable CNN | 4-bit (`I4`) | `mame-tts` 相当の基準点 |
| **Candidate A** | Looped ConvNeXt (`BitLinear` Pointwise + `F16` Depthwise & FiLM) | 1.58-bit 混合 (`Ternary5` + `F16`) | 同品質で容量を約 1/2〜1/2.5 にできるか |
| **Candidate B** | Depthwise Conv + `BitLinear` + 極小線形リカレンス (`RG-LRU` / 因果 GRU) | 1.58-bit 混合 | 有限受容野 CNN の短文・句全体 F0 崩れを少ないパラメータで解消できるか |

#### 固定評価指標

- **サイズ**: 非圧縮バイト数 / brotli 圧縮後バイト数
- **音響品質**: 教師モデル (float32 `chibi-tts`) との対数メルスペクトル歪み (dB)、F0 誤差 (cents)、有声/無声一致率、継続長 MAE、および実聴確認（短文・長文・疑問文）
- **G2P 品質**: JSUT 等ベンチマークでの文単位読み正解率・句単位アクセント正解率
- **速度**: 1 スレッド CPU（Apple Silicon / x86-64）および WASM SIMD の RTF と TTFA

### 5. アブレーション確定結果（2026-12-27 / [ADR-0006](0006-acoustic-architecture-ablation-results.md)）

Apple M5 Pro 上で `chibi-tts` 実教師キャッシュ（160 発話 / 52,537 フレーム）を用いた同一幅 (`iso-width`)・同一予算 (`iso-100k`) アブレーションを実施し、**Candidate B (Causal): `HybridConvRgLruBit158`**（`C128 H512 L6`, 非圧縮 **88.6 KB** / `I8` ヘッド時 **72.0 KB**, 1 スレッド RTF **0.0107**）を v2 音響モデルとして採択した。4-bit Looped CNN (Baseline C) 比でサイズ -26.5%（`I8` ヘッド時 -30.7%）かつ Causal LSD **-2.19 dB**、F0 RMSE **-104.0 cents** の大幅改善を実証している。詳細は [ADR-0006](0006-acoustic-architecture-ablation-results.md) を参照。

## Alternatives Considered

- **11 層 Transformer の層削減＋3 値化（旧 v0.1.0 方式）**: 声モデルだけで 0.67 MB を消費し、Global Attention のため文内低遅延ストリーミングや短文安定性に不利。
- **外部 G2P モデル（`chibi-yomi` 6.8 MB / `LexiBit-Yomi`）前提**: 総容量 1 MB 未満の要件を満たせない。

## Consequences

- `karikari-core` に `Ternary5` と `I4` の両方を用意し、アブレーション実験を同じコードベースで公平に比較できるようにする。
- 初期実装は `karikari-core` / `karikari-engine` の量子化・コンテナ・ボコーダーと、`karikari-train` の学習器から着手し、アブレーション結果が出た段階で本 ADR を更新して勝者アーキテクチャを確定する。
