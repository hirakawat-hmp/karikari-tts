# karikari-tts

> *Note: v0.1.0 (previous prototype built on `chibi-tts-rs`) is preserved at tag `v0.1.0`. `main` is the clean-slate v2 architecture.*

総容量 **1 MB 未満（目標 300〜600 KB 級）** で、日本語の読み推定（G2P）から音響モデル・波形合成までを外部依存なしで完結させる、純 Rust 製の超軽量 TTS エンジンおよび純 Rust 学習スタックです。

## 設計目標

- **総容量の極小化**: G2P + 音響モデル + ボコーダー + 推論ランタイム（WASM 含む）をすべて合わせて **< 1 MB**（理想 300〜600 KB 級）。1.58bit (BitNet / 5-trit-per-byte) 混合量子化・重み共有（Looped / 局所リカレンス）などを実測アブレーションで検証します。
- **完全純 Rust（推論 & 学習）**: 推論エンジン（ネイティブ + WASM SIMD）だけでなく、0.1M〜1M パラメータ級の蒸留・QAT 学習エンジン（`karikari-train`）も PyTorch 非依存の純 Rust で実装し、Apple Silicon (M5) 等で高速に回します。
- **Rust 1.101.0 + Blood-Rust Relay 最適化**: 関数単位の `#[optimize(size)]` / `#[optimize(speed)]` を使い分け、プロファイル上位の計算カーネルは `tools/relay/` を使ったクリーンルームのリレー式リライト（最終成果物は 100% 純 Rust）で限界まで速くします。
- **マルチエージェント協業**: Antigravity / Claude / Grok bot / Codex が [`AGENTS.md`](AGENTS.md) と [`docs/adr/`](docs/adr/) を共通仕様として協調開発します。

## 構成

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/images/overview-dark.svg">
  <img alt="karikari-tts の構成図。声のモデルは chibi-tts をお手本に学習し、ボコーダーは chibi-tts の仕組みを受け継いでいる。読みの辞書は、pyopenjtalk-plus の語と例文の統計から作った。声のモデル、ボコーダー、読みの辞書、読みのルールを組み合わせて karikari-tts にしている。小さな読みモデルは計画中" src=".github/images/overview-light.svg" width="100%">
</picture>

文章の読みとアクセントは、辞書とルールで決めます。その読みから声のモデルが音の長さ、高さ、音色を決め、ボコーダーが声の波形を作ります。chibi-tts や pyopenjtalk-plus は開発のときだけ使うもので、音声を合成するときには必要ありません。

| 部品 | 容量 | 状態 |
|---|---:|---|
| 声のモデル | 130 KB | 2つの声、yamato と mio を収録しています（[ADR-0015](docs/adr/0015-voice-weights-v0.2.0.md)） |
| 読みの辞書 | 295 KB | 約6万語を収録しています（[ADR-0009](docs/adr/0009-dictionary-lattice-g2p.md)） |
| プログラム（WASM） | 150 KB | ボコーダーと読みのルールを含みます。2023年3月以降のブラウザで動きます（Chrome 91、Firefox 89、Safari 16.4 以降） |
| 小さな読みモデル | 160 KB 以下の予定 | 計画中です。辞書にない言葉や、文脈で読みが変わる漢字を補います（[ADR-0005](docs/adr/0005-japanese-g2p-architecture.md)） |

今ある3つを合わせて 575 KB です。声のモデルと読みの辞書は、1つのファイル [`assets/ja.kkts`](assets/ja.kkts)（425 KB）にまとまっています。容量は圧縮前の値で、2026-12-27 時点のものです。もとにしたソフトとデータのライセンスは [NOTICE](NOTICE) にあります。

10秒の音声を作る時間は、Apple M5 Pro の1スレッドで約29ミリ秒、同じ機械の WASM（Node.js 26）で約44ミリ秒です（[ADR-0016](docs/adr/0016-integer-kernels-and-simd-math.md)）。

## 音声の見本

どちらも学習に使っていない文を、`assets/ja.kkts` で文章から合成したものです。

| 声 | 文 | 音声 |
|---|---|---|
| yamato（`--voice 0`） | 大雪の夜、峠の茶屋には、行き場をなくした旅人たちが、身を寄せ合っていた。 | [yamato.wav](samples/yamato.wav?raw=true) |
| mio（`--voice 1`） | 吹奏楽部の兄は、重いテューバを背負って、毎朝坂道をのぼっていく。 | [mio.wav](samples/mio.wav?raw=true) |

学習に使っていない199文を読ませて Whisper small に書き起こさせると、カナの誤り率は 2.6% でした。お手本の chibi-tts に正しい読みを渡すと 1.6% です（[測り方](docs/adr/0015-voice-weights-v0.2.0.md)）。

## ワークスペース構成

| パス | 役割 |
|---|---|
| [`AGENTS.md`](AGENTS.md) | 開発エージェント共通ルール・ブランチ/PR 運用・リレー手順 |
| [`docs/adr/`](docs/adr/) | Architecture Decision Records（設計判断の記録） |
| [`crates/karikari-core`](crates/karikari-core/) | `no_std` + `alloc` 対応の共通型・1.58bit/4bit 量子化・コンテナ形式 |
| [`crates/karikari-engine`](crates/karikari-engine/) | 外部依存ゼロの推論エンジン（ネイティブ & WASM SIMD） |
| [`crates/karikari-train`](crates/karikari-train/) | PyTorch フリーの 1D 系列学習・蒸留・QAT エンジン |
| [`crates/karikari-train-gpu`](crates/karikari-train-gpu/) | wgpu で動く GPU 版の学習エンジンの試作（ワークスペースの外、[ADR-0014](docs/adr/0014-wgpu-training-engine.md)） |
| [`crates/karikari-cli`](crates/karikari-cli/) | CLI・ベンチマーク・オラクル出力ツール |
| [`tools/relay/`](tools/relay/) | Blood-Rust Relay 用の作業領域分離・交互計測ハーネス |

## クイックスタート

```sh
# ツールチェーン確認 (mise 推奨)
mise install
rustc --version   # 1.101.0

# 文章から音声を作る (--voice は 0 が yamato、1 が mio)
cargo run --release -p karikari-cli -- synth --model assets/ja.kkts --voice 1 \
  --text "今日は良い天気ですね。" --out hello.wav

# テスト & WASM ビルド確認
cargo test --workspace
cargo check -p karikari-engine --target wasm32-unknown-unknown

# BitLinear ベースラインカーネルの計測
cargo run --release -p karikari-cli -- bench-bitlinear
```

## ライセンス

Apache License 2.0 ([LICENSE](LICENSE) / [NOTICE](NOTICE))
