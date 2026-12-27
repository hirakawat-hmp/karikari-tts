# ADR-0015: v0.2.0 の声の重み

- **Status**: Proposed
- **Date**: 2026-12-27
- **Author**: contributors

## Context

[ADR-0010](0010-corpus-distillation-and-perceptual-loss.md) のデータと損失、[ADR-0012](0012-token-encoder-and-dilation.md) の形で学習した重みを、配布できる形でリポジトリに入れる。

## Decision

`assets/ja.kkts` に、読みの辞書まで含めた 1 ファイルを置く。

- **形**: `train-kkts --arch causal --blocks 1 --dilation-cycle 3 --encoder-hidden 256`。出力ヘッドは 8-bit。
- **データ**: `dataset-v1` の学習用の全 34,026 発話。お手本は `chibi-tts` の音響モデル（Simulacra Inc.、Apache-2.0）の出力で、文は CC0-1.0。重みの出どころは [NOTICE](../../NOTICE) にも書く。
- **音響モデル**: 種 42、`--batch 16` で 40 周。1 周ごとに validation の 726 発話で損失を測り、30〜40 周目の中で損失が最も小さい 35 周目（74,445 ステップ）を選んだ。Apple M5 Pro の GPU で動く試作の学習エンジンを使ったので、main の CPU エンジンで学習し直しても、同じ重みにはならない。
- **継続長モデル**: 同じ設定で 10 周学習したもの。40 周では validation の誤差が大きくなった（0.0376 から 0.0485）。

| 中身 | 容量 |
|---|---:|
| 読みの辞書（`assets/ja.kkgd` と同じ） | 294,923 B |
| 音響モデル | 112,464 B |
| 継続長モデル | 17,444 B |
| 見出しなど | 146 B |
| **`assets/ja.kkts`** | **424,977 B** |
| 推論プログラム（WASM、`wasm-release`） | 149,803 B |
| **合計** | **574,780 B** |

## 実測

学習にも、周の選択にも使っていない test の文で測った。推論は [ADR-0016](0016-integer-kernels-and-simd-math.md) の整数の計算による。

### お手本との差

test の 199 文を 2 つの声で読ませた 398 発話。継続長はお手本のものを使った。

| 出力ヘッド | 損失 | Causal LSD | Noise LSD | F0 RMSE |
|---|---:|---:|---:|---:|
| 8-bit（配布するもの） | 1.718 | 5.95 dB | 2.80 dB | 124 cents |
| 半精度 | 1.718 | 5.95 dB | 2.80 dB | 124 cents |

### 書き起こしの誤り率

test の 199 文を 2 つの声で交互に読ませ、Whisper small に書き起こさせ、カナの文字誤り率で測った（`tools/listen/cer.py --split test --sentences 199 --from-text`）。

| 声 | 読み | 誤り率 |
|---|---|---:|
| `assets/ja.kkts` | 自分の辞書 | **2.6%** |
| お手本（`chibi-tts`） | コーパスの読み | 1.6% |

差は、文を選び直すブートストラップの 95% の範囲で +0.5〜+1.5 ポイント。お手本の側は正しい読みを受け取っているので、この差には読みの誤りも含まれる。誤り率には Whisper の聞き違いも含まれる。

## Alternatives Considered

- **半精度の出力ヘッド**: 17 KB 増えるが、上の表のとおり差がない。
- **重みをリリースにだけ置く**: リポジトリを取ってきただけでは声を試せず、テストもできない。

## Consequences

- `cargo test` が、どの環境でも配布する重みを読み込み、文を合成できることを確かめる。
- 重みを差し替えるときは、README の表と NOTICE も直す。
