# ADR-0007: `.kkts` 統合バイナリ形式・純 Rust エンドツーエンド推論エンジン・WASM 総容量検証

- **Status**: Accepted
- **Date**: 2026-12-27
- **Author**: Antigravity

## Context

[ADR-0006](0006-acoustic-architecture-ablation-results.md) で音響モデル本命を **Candidate B (Causal): `HybridConvRgLruBit158`** に確定した。Phase 3 では、学習済みモデルを単一の `.kkts` コンテナに格納し、`#![no_std]` + `alloc`・外部クレート依存ゼロの `karikari-engine`（および `karikari-wasm`）単体で **日本語テキスト → G2P → 継続長予測 → 音響モデル → Source-Filter ボコーダー → 24 kHz WAV** までエンドツーエンド動作させ、実測総容量と推論速度を検証する。

また、今後の品質・サプライチェーン管理のため、ローカル開発環境（`mise`）および GitHub Actions CI に **`cargo-nextest`** と **`cargo-deny`** を組み込む。

## Decision

### 1. `.kkts` コンテナ v1 セクション仕様 (`karikari-core::container`)

固定 16 バイトヘッダ (`"KKTS"`, `version=1`, `default_quant`, `flags`, `section_count`, `reserved`) の直後に、`section_count × 16` バイトのセクションテーブル（`SectionKind: u32`, `flags: u32`, `offset: u32`, `length: u32`）および 4 バイト整列ペイロードを配置するゼロコピー設計とする：

| `SectionKind` | ID | 内容 |
|---|---:|---|
| `AcousticModel` | `1` | `HybridConvRgLruBit158`（24 B ヘッダ + `Ternary5` FFN + `F16` 埋め込み/DWConv/RgLru/Norm/FiLM + `F16` または per-row `I8` 135 次元出力ヘッド） |
| `DurationModel` | `2` | `DurationRgLruBit158`（24 B ヘッダ + `C32 H64 K5 L2`, `[log1p(dur), pause_present_logit]` 予測、約 **6.1 KB**） |
| `G2pDict` | `3` | ゼロコピー圧縮例外辞書 `KKGD`（[ADR-0005](0005-japanese-g2p-architecture.md)） |
| `Metadata` | `4` | 任意の UTF-8 メタデータ（話者名・構成情報等） |

### 2. 純 Rust `no_std` エンドツーエンド推論エンジン (`karikari-engine` + `karikari-wasm`)

- **`karikari-engine::AcousticModel`**: Track 4 の Method-of-Four-Russians `ternary5_matvec` をそのまま呼び出し、`RgLru` の `-8.0 * softplus(a_param)` はロード時に事前計算する。`F16` / `I8` 出力ヘッドの両方に対応。
- **`karikari-engine::DurationModel`**: 音響モデルと同一のトランク（`DWConv + 因果 RgLru + Ternary5 FFN + FiLM`）を共有し、`speed` スケーリングと `chibi-tts` 互換フレーム展開 (`expand_frames`) を内蔵する。
- **`karikari-engine::TtsEngine`**: `.kkts` バイト列 1 つから `AcousticModel`・`DurationModel`・`DictView`・`Vocoder` を一括初期化し、`synthesize_text` / `synthesize_text_wav` / `synthesize_katakana_phrases` / `synthesize_tokens` を提供する。
- **`karikari-wasm`**: 外部クレート依存ゼロ（`wasm-bindgen` 不使用）の最小 C-ABI ラッパ（`kk_alloc`, `kk_free`, `kk_engine_create`, `kk_engine_destroy`, `kk_synthesize_text_wav`）を提供し、`--profile wasm-release` (`opt-level = "z"`, `lto = "fat"`, `panic = "abort"`, `strip = "symbols"`) で極小 `.wasm` を出力する。
- **学習→推論パリティ保証**: `karikari-train::export` の単体テストで、学習器 (`StudentAcousticModel` / `StudentDurationModel`) → `.kkts` エクスポート（`F16`・`I8` 両方）→ `TtsEngine` ロード → 出力一致と日本語 WAV 生成を自動検証する。

### 3. 検証・サプライチェーン運用 (`cargo-nextest` & `cargo-deny`)

- ルート `Cargo.toml` に `[workspace.dependencies]` を定義し、全クレートが外部依存ゼロ・Apache-2.0 統一であることを `deny.toml` (`cargo deny check`) で CI ごとに自動強制する。
- CI（`.github/workflows/ci.yml`）のテスト実行を `cargo nextest run --workspace` に移行し、合わせて `karikari-wasm` の `wasm-release` ビルドチェックを毎 PR で実行する。

---

## 実測データ（Phase 3 エンドツーエンド検証）

- **計測日時**: 2026-12-27（UTC `2026-12-26T19:31Z`〜`19:35Z`）
- **マシン / CPU / RAM**: Apple M5 Pro（15 論理コア / 48 GiB RAM、macOS）
- **ツールチェーン**: `rustc 1.101.0 (4fe83d837 2026-12-22)`
- **学習・エクスポートコマンド**:
  ```sh
  ./target/release/karikari train-kkts \
    --cache data/chibi_teacher_160.kktc \
    --out runs/karikari_v2_f16.kkts \
    --out-i8 runs/karikari_v2_i8.kkts \
    --epochs 100 --dur-epochs 120 --batch 8
  ```
- **WASM ビルドコマンド**:
  ```sh
  cargo build -p karikari-wasm --target wasm32-unknown-unknown --profile wasm-release
  ```

### 1. 学習・品質実測（`train=128 utt`, `eval=32 utt`, 15 threads）

| モデル | 構成 | パックサイズ | 評価指標 | M5 学習時間 |
|---|---|---:|---|---:|
| `DurationRgLruBit158` | `C32 H64 K5 L2` | **6,212 B (6.07 KB)** | Eval Loss `0.0055`, Frame MAE **0.48 frames (5.1 ms)**, Pause Acc **100.0%** | **0.8s** (120 ep) |
| `HybridConvRgLruBit158` | `C128 H512 K7 L6` | **90,798 B (88.67 KB)** (`F16`) / **73,788 B (72.06 KB)** (`I8`) | Eval Loss **0.1545**, Causal LSD **7.62 dB**, Noise LSD **4.19 dB**, F0 RMSE **202.3 cents** | **184.6s** (100 ep) |

### 2. 総容量実測（`.kkts` + `karikari_wasm.wasm`）

| コンポーネント | 非圧縮サイズ | `gzip -9` サイズ | 内訳・備考 |
|---|---:|---:|---|
| `karikari_wasm.wasm` (`wasm-release`) | **118,134 B (115.37 KB)** | **43,974 B (42.94 KB)** | G2P 規則・`KKGD`・継続長・音響 (`ternary5_matvec`)・ボコーダー・WAV 込み（`wasm-opt` 適用前） |
| `karikari_v2_i8.kkts` (`I8` ヘッド) | **83,440 B (81.48 KB)** | **79,217 B (77.36 KB)** | 音響 `73,788 B` + 継続長 `6,212 B` + スターター `KKGD` 辞書 `3,300 B` + ヘッダ/メタ `140 B` |
| `karikari_v2_f16.kkts` (`F16` ヘッド) | **100,452 B (98.10 KB)** | **94,090 B (91.88 KB)** | 音響 `90,798 B` + 継続長 `6,212 B` + スターター `KKGD` 辞書 `3,300 B` + ヘッダ/メタ `140 B` |
| **合計（WASM + `I8` `.kkts`）** | **201,574 B (196.85 KB)** | **123,191 B (120.30 KB)** | Phase 4 で 150〜200 KB 級の実用漢字 G2P 辞書を追加しても **~350–400 KB** に収まる余裕あり |
| **合計（WASM + `F16` `.kkts`）** | **218,586 B (213.46 KB)** | **138,064 B (134.83 KB)** | |

### 3. エンドツーエンド推論速度実測（1 スレッド Apple M5 Pro、G2P + 継続長 + 音響 + ボコーダー合計）

- **ホールドアウト 32 発話一括ベンチマーク** (`audio = 108.39s`):
  - 合計処理時間: **`0.899s`** → **RTF = `0.0083`（`120.6×` リアルタイム）**
- **`karikari synth` 単発テキスト合成実測**:
  - `「今日は良い天気ですね。」` (`F16`, voice 0): `load = 0.10 ms`, `synth = 14.17 ms`, `dur = 1.71s`, **RTF = `0.0083` (`120.5×`)**, `rms = 0.1456`, `peak = 0.8170`
  - `「今日は良い天気ですね。」` (`I8`, voice 1): `load = 0.07 ms`, `synth = 15.83 ms`, `dur = 1.90s`, **RTF = `0.0083` (`119.9×`)**, `rms = 0.1195`, `peak = 0.6236`
  - `「軽量な日本語音声合成エンジンの推論速度は、120倍を超えています。」` (`I8`, voice 0): `load = 0.07 ms`, `synth = 42.37 ms`, `dur = 5.08s`, **RTF = `0.0083` (`119.8×`)**, `rms = 0.0955`, `peak = 0.9900`

## Alternatives Considered

- **`wasm-bindgen` ベースの JS バインディング**: 生成物と外部クレート依存が増え、`karikari-engine` / `karikari-wasm` のゼロ依存・極小サイズ原則に反するため不採用（薄い JS ローダから直接 `kk_alloc` / `kk_synthesize_text_wav` を呼ぶ C-ABI を採用）。
- **学習済みモデルの `.safetensors` 配布**: 3値パッキング (`Ternary5`) や `KKGD` 辞書を単一ファイルに統合できず、サイズ・ロード速度の両面で `.kkts` に劣るため不採用。

## Consequences

- `karikari-tts` v2 は、外部依存ゼロ・PyTorch 非依存の 100% 純 Rust スタックで **学習→`.kkts` 出力→120× リアルタイム音声合成→115 KB WASM ビルド** まで一気通貫で動作する状態に到達した。
- **Phase 4 の後続タスク**:
  1. 大規模日本語テキストコーパス（JSUT 等、数千〜数万発話）から `dump-teacher` で教師キャッシュを生成し、`HybridConvRgLruBit158` の本格蒸留・実聴品質仕上げを行う。
  2. 実用日本語 G2P（圧縮 `KKGD` 例外辞書拡充 + 1.58-bit 漢字読み/アクセント推定器、ADR-0005）を `.kkts` に統合する。
  3. ブラウザデモ（HTML/JS + `karikari_wasm.wasm` + `.kkts`）および `cargo-dist` / `cargo-zigbuild` を用いた v0.2.0 リリース配布を整備する。
