# ADR-0004: 135 次元音響パラメータ仕様と純 Rust (`no_std`) Source-Filter ボコーダー

- **Status**: Proposed
- **Date**: 2026-12-26
- **Author**: Antigravity (Vocoder Engineer)

## Context

ADR-0001 で定めた通り、`karikari-tts` v2 は `chibi-tts` 互換の 135 次元音響パラメータをターゲットとし、学習パラメータを持たない **Source-Filter ボコーダー** を `karikari-engine` 内に `#![no_std]` + `alloc`・外部依存ゼロで実装する。

初期ブートストラップでは `HOP_LENGTH = 240` (10.0 ms) としていたが、`chibi-tts` の正確なフレーム仕様は **24,000 Hz / `HOP_LENGTH = 256` (10.667 ms/frame)** であり、高調波 STFT (`512 / 128`, 2 サブフレーム) と雑音 STFT (`256 / 64`, 4 サブフレーム) が 2 の冪乗で整合している。教師モデル (`chibi-tts`) からの蒸留およびボコーダー単体検証を一致させるため、フレーム長・音響ベクトル配置・励振源・ケプストラムフィルタ・`no_std` 数値演算仕様を確定する必要がある。

## Decision

### 1. 基本オーディオ定数と 135 次元音響ベクトル配置 (`karikari-core`)

サンプリングレート `SAMPLE_RATE = 24_000` Hz、音響フレームホップ `HOP_LENGTH = 256` サンプル（約 10.667 ms/frame）を採用する。1 フレームあたりの 135 次元ベクトルは以下の固定レイアウトとする：

| オフセット | 次元数 | 定数名 | 内容 |
|---|---:|---|---|
| `0..80` | 80 | `CEP_CAUSAL` | 高調波フィルタの因果ケプストラム係数 (`k = 0..80`) |
| `80..96` | 16 | `CEP_ANTI` | 高調波フィルタの反因果ケプストラム係数 (`k = 1..=16`, 負クエフレンシ `-1..-16`) |
| `96..98` | 2 | `HARMONIC_STEPS` | 高調波サブフレーム対数ゲインオフセット（2 サブフレーム/フレーム） |
| `98..130` | 32 | `NOISE_CEP` | 雑音フィルタの因果ケプストラム係数 (`k = 0..32`) |
| `130..134` | 4 | `NOISE_STEPS` | 雑音サブフレーム対数ゲインオフセット（4 サブフレーム/フレーム） |
| `134` | 1 | — | 正規化対数 F0 (`ln(f0_hz / PITCH_REF_HZ)`、`PITCH_REF_HZ = 200.0`) |

- `HARMONIC_DIM = CEP_CAUSAL + CEP_ANTI + HARMONIC_STEPS = 98`
- `NOISE_DIM = NOISE_CEP + NOISE_STEPS = 36`
- `ACOUSTIC_DIM = HARMONIC_DIM + NOISE_DIM + 1 = 135`
- F0 復号時は `f0_hz = (200.0 * exp(log_f0)).clamp(F0_MIN, F0_MAX)`（`F0_MIN = 50.0` Hz, `F0_MAX = 1100.0` Hz）を用いる。

### 2. ケプストラムリフタと複素周波数応答 (`cepstrum_response`)

モデル出力のダイナミックレンジを揃えるため、以下のリフタ係数を乗じて復元する：

- **因果リフタ** (`CEP_CAUSAL = 80`, `NOISE_CEP = 32`):
  - `scale[0] = 2.0`
  - `scale[k] = 1.0 / (1.0 + k / 4.0)` (`k >= 1`)
- **反因果リフタ** (`CEP_ANTI = 16`):
  - `scale[i] = 1.0 / (1.0 + (i + 1) / 4.0)` (`i = 0..16`, クエフレンシ `k = 1..=16`)

サブフレームごとの対数ゲインオフセットを `causal[0]` に加算した後、`N` 点 FFT バッファに以下のように配置して複素周波数応答 $H[k]$ を算出する：

1. `buf[0..causal.len()] = causal`
2. `buf[N - anti.len()..N]` に `anti` を逆順配置（`buf[N - 1 - i] = anti[i]`、すなわち `anti[0]` が負クエフレンシ `-1`）
3. 実数 FFT (`rfft`) により複素対数スペクトル $C[k] = \text{re} + j\,\text{im}$ を得る
4. 各ビンを $H[k] = \exp(\text{clamp}(\text{re}, -14.0, 6.0)) \cdot e^{j\,\text{im}}$ に変換する（約 -121 dB〜+52 dB の安全域）

### 3. 帯域制限パルス列 (`pulse_train`)

- **対数領域 F0 補間**: 隣接フレーム $t \to t+1$ の F0 をサンプル単位で $\exp(\ln f_0[t] + \alpha (\ln f_0[t+1] - \ln f_0[t]))$ により滑らかに補間する（非正 F0 フレームは安全に 0 出力）。
- **固定小数点位相キャリー**: `PHASE_STEPS = 1 << 24`（24 bit 小数部）の整数位相アキュムレータをマスク `& (PHASE_STEPS - 1)` で循環させ、長時間発話での浮動小数点位相ドリフトを防ぐ。
- **閉形式 Dirichlet 高調波和 + 最上位高調波フェード**:
  - 最大高調波数 $M = \text{HARMONIC\_LIMIT} \cdot f_s / f_0$（`HARMONIC_LIMIT = 0.47`）、$N = \lfloor M \rfloor$、$\text{frac} = M - N$ とする。
  - $\sum_{k=1}^{N} \cos(k\theta) = \frac{1}{2}\left(\frac{\sin((N + 0.5)\theta)}{\sin(\theta / 2)} - 1\right)$（$|\sin(\theta/2)| < 10^{-6}$ では極限値 $N$）に $\text{frac} \cdot \cos((N+1)\theta)$ を加え、F0 遷移時の高調波出現/消失クリックを除去する。
  - $\sqrt{2 / M}$ を乗じて単位 RMS 電力（0 dB、ガウス白色雑音と同等レベル）に正規化する。

### 4. 高調波・雑音 STFT/ISTFT と 4x Overlap-Add

両ブランチとも周期 Hann 窓 $w[n] = 0.5(1 - \cos(2\pi n / N))$ を分析・合成双方に適用する centered STFT/ISTFT（前後 `fft/2` ゼロパディング、4x オーバーラップ、窓二乗和正規化）を使用する：

- **高調波ブランチ**: `SYNTH_FFT = 512`, `SYNTH_HOP = 128`（`HARMONIC_STEPS = 2` サブフレーム/フレーム）。サブフレーム 0 はフレーム $t$、サブフレーム 1 はフレーム $t$ と $t+1$ の中点ケプストラムを使用し、それぞれの `h_gain[0..2]` を `causal[0]` に加算する。
- **雑音ブランチ**: `NOISE_FFT = 256`, `NOISE_HOP = 64`（`NOISE_STEPS = 4` サブフレーム/フレーム）。決定論的 `xorshift64*` + Box-Muller 法で生成したシード付きガウス白色雑音に対し、因果 32 次ケプストラム + 各サブフレームの `n_gain[0..4]` でフィルタリングする。
- **合成とピーク制限**: 高調波出力と雑音出力を加算し、`limit_peak(&mut out, 0.99)` でピーク 0.99 を超える場合のみ全体を一律スケーリングする（非有限値は 0 にサニタイズ）。

### 5. `#![no_std]` 数値演算と自前 Radix-2 FFT

`karikari-engine` の「外部クレート依存ゼロ・WASM 最小サイズ」制約を守るため：

- **`karikari-engine::math`**: `sqrtf`, `expf`, `lnf`, `sinf`, `cosf`, `sincosf`, `floorf`, `roundf` を `f64` 範囲縮小＋多項式／Newton-Raphson 反復で純 Rust 実装する。`std` との誤差 `<= 1e-6` を単体テストで検証する。
- **`karikari-engine::fft`**: 事前計算ビット反転表・回転因子を持つ `Radix2Fft` と、半サイズ複素 FFT 変換による `RealFft`（`256` / `512` を含む任意の 2 の冪乗サイズに対応）を実装する。スクラッチバッファ受け渡し API によりフレームループ内のヒープ確保をゼロにし、往復誤差・Parseval エネルギー保存を単体テストで検証する。
- ホットループ（数値関数・FFT バタフライ・パルス列・ケプストラム応答・STFT/ISTFT ループ）には `#[optimize(speed)]`、プラン初期化・リフタ/窓生成・CLI には `#[optimize(size)]` を適用する。

## Alternatives Considered

- **`libm` や `rustfft` / `realfft` 等の外部クレートを利用する**: 実装工数は減るが、`karikari-engine` の「外部クレート依存ゼロ」原則に反し、WASM バイナリサイズの肥大化要因となる。必要な FFT サイズは `256` / `512` の 2 の冪乗に限定されるため、約 200 行の自前 Radix-2 + 半サイズ RealFFT で十分高速かつ極小に収まる。
- **`HOP_LENGTH = 240` (10 ms) を維持する**: `chibi-tts` の 256 サンプルホップと不一致となり、教師モデル特徴量の直接蒸留・聴感比較時に時間軸リサンプリング誤差が入るため棄却した。

## Consequences

- `karikari-core` の定数変更（`HOP_LENGTH: 240 -> 256`）により、今後の音響モデル・継続長予測・学習データパイプラインはすべて 256 サンプルフレーム基準に統一される。
- `karikari-engine` に依存を追加せず、`wasm32-unknown-unknown` ターゲットを含む全環境で決定論的な波形合成が可能になる。
- 音響モデル統合前の段階でも `karikari synth-test` によりボコーダー単体の品質・速度 (RTF)・WAV 出力を継続検証でき、将来プロファイル上位になった FFT / 合成ループは ADR-0003 の `blood-rust-relay` で独立最適化できる。
