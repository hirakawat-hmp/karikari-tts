<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/images/header-dark.svg">
    <img alt="karikari-tts: カリカリにチューニングした日本語音声合成。声のモデルは0.67 MBで、ブラウザでも動く" src=".github/images/header-light.svg" width="100%">
  </picture>
</h1>

<p align="center">
  <a href="https://github.com/hirakawat-hmp/karikari-tts/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/hirakawat-hmp/karikari-tts/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <a href="docs/models.md"><img alt="Voice model: 0.67 MB" src="https://img.shields.io/badge/voice_model-0.67_MB-a8341f"></a>
  <a href="docs/models.md"><img alt="Weights: 1.58 bit" src="https://img.shields.io/badge/weights-1.58_bit-c9834c"></a>
  <img alt="Rust 1.95" src="https://img.shields.io/badge/rust-1.95-b7410e?logo=rust">
  <img alt="WebAssembly SIMD" src="https://img.shields.io/badge/WebAssembly-SIMD-654ff0?logo=webassembly&logoColor=white">
</p>

*Japanese text-to-speech tuned to a crisp: a 0.67 MB voice model distilled from [chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts), running on the CPU in the command line, Rust, browsers and Node.js.*

日本語の文章を音声に変換する、小さくて速い音声合成です。[chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts) を教師モデルにして蒸留し、11層を5層に減らして、重みを3値(1.58ビット)にしました。

- 声のモデルは0.67 MBで、もとの4ビット版(3.10 MB)の約5分の1です。
- クラウドのCPUの1スレッドで、リアルタイムの232倍の速さで合成します。Node.jsでも76倍です。
- 手元のCPUだけで動きます。GPUもサーバーも不要で、入力した文章を外部に送信しません。
- 少しずつ届く文章の読み上げに対応しています。ブラウザとNode.jsでは、単語の読みも登録できます。

小さくした代わりに、短い文では発音が崩れることがあります。もとの音に近い2.49 MBの声のモデルも用意していて、差し替えて使えます。

## 音声の例

[![動画を再生する。「こんにちは。今日は朝から晴れているので、散歩に行きます。」を、もとのchibi-tts、karikari-ttsの順に読み、最後にyamatoが「カリカリに焼けたベーコンと、目玉焼きを食べました。」と話す](.github/images/speech.png)](https://cdn.jsdelivr.net/gh/hirakawat-hmp/karikari-tts@main/.github/images/speech.mp4)

画像を押すと動画が開き、同じ文章をもとのchibi-ttsとkarikari-ttsで聞き比べられます。最後の文はkarikari-ttsの `yamato` の声です(16秒)。

## 容量と速度

同じ文章(音声にして約128秒)を、同じCPUの1スレッドで合成して比べました。速度はリアルタイム比です。

| | 声のモデルの容量 | 速度(Node.js) | 速度(ネイティブ) |
|---|---:|---:|---:|
| 本家 [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime) 0.4.0 | 3.10 MB | 27倍 | - |
| [chibi-tts-rs](https://github.com/hirakawat-hmp/chibi-tts-rs)(もとの重みのまま) | 3.10 MB | 37倍 | 143倍 |
| **karikari-tts** | **0.67 MB** | **76倍** | **232倍** |

測定にはクラウドのIntel Xeon 2.30GHzを使いました(2026-12-25)。文章の読みを推定するモデルは、本家ではchibi-yomi、下の2つではLexiBit-Yomi Fastです。chibi-yomiにそろえると、chibi-tts-rsはNode.jsで31倍、ネイティブで127倍、karikari-ttsはNode.jsで51倍、ネイティブで195倍です。モデルの作り方、音の違い、ほかの条件での速度は [モデルの説明](docs/models.md) に載せています。

## 使い方

### ブラウザとNode.js

```js
import { KarikariTTS } from "karikari-runtime";

const tts = await KarikariTTS.load({
  voice: "mio",
  words: { "karikari-tts": "カリカリティーティーエス" }, // 単語の読みを登録する
});
const speech = await tts.speak("今日は雨が降っています。");
speech.toWav(); // WAVファイルの中身(Uint8Array)

// LLMの返答のように少しずつ届く文章を、順に読み上げる
for await (const speech of tts.stream(llm, { markdown: true })) play(speech);
```

ブラウザが読み込むデータは約3.5 MBです。npmには公開していません。パッケージのビルド方法は [web/](web/) に載せています。

### コマンド

ビルドにはRust([rustup](https://rustup.rs/))が必要です。推論エンジンの [chibi-tts-rs](https://github.com/hirakawat-hmp/chibi-tts-rs) をサブモジュールにしているので、`--recursive` を付けて取得します。

```sh
git clone --recursive https://github.com/hirakawat-hmp/karikari-tts && cd karikari-tts
chibi-tts-rs/scripts/fetch-models.sh models   # 読みのモデルを取得
cargo build --release                         # 初回は数分
target/release/karikari-tts -v mio -o hello.wav "今日は雨が降っています。"
```

声は `yamato` と `mio` の2種類です。ほかのオプションは `--help` で確認できます。

### Rust

```toml
[dependencies]
karikari-tts = { git = "https://github.com/hirakawat-hmp/karikari-tts" }
```

```rust
use karikari_tts::{Options, Reader};

let engine = karikari_tts::engine(Reader::from_folder("models".as_ref(), "lexibit")?)?; // 声のモデルは組み込み済み
let samples = engine.speak("今日は雨が降っています。", &Options::default())?; // 24 kHz、f32
```

少しずつ届く文章を読み上げるには `karikari_tts::Stream` を使います。x86-64では、[`.cargo/config.toml`](.cargo/config.toml) と同じ設定を自分のプロジェクトにも置くと速くなります。

## 対応環境

次の環境でテストを実行しています。x86-64のLinuxとブラウザでは変更のたびに、すべての環境ではリリースの前に実行します。

| 環境 | テストの内容 |
|---|---|
| Linux(x86-64、arm64)、macOS(Apple Silicon、Intel)、Windows(x86-64) | 2種類の声のモデルと2種類の読みのモデルでの合成、ストリーム |
| Node.js 22、26 | 読み上げ、ストリーム、単語の読みの登録 |
| Chromium、Firefox、WebKit | ページを開いて音声を合成できること |

スマートフォンの実機ではテストしていません。

## 開発

| フォルダ | 内容 |
|---|---|
| [`voice/`](voice/) | 声のモデル([作り方と音の違い](docs/models.md)) |
| [`crates/karikari-tts/`](crates/karikari-tts/) | 声のモデルを組み込んだRustのライブラリとコマンド |
| [`web/`](web/) | ブラウザとNode.js用のパッケージ |
| [`training/`](training/) | 蒸留のコード(Python) |
| [`chibi-tts-rs/`](https://github.com/hirakawat-hmp/chibi-tts-rs) | 推論エンジン(サブモジュール) |

推論の主な処理は、もとの重みを動かすchibi-tts-rsと共通です。3値の重みを読み込む処理もchibi-tts-rsにあります。

```sh
cargo test -- --include-ignored
cd web && npm run build && npm test
```

リリースするときは、`crates/karikari-tts/Cargo.toml` と `web/package.json` のバージョンを上げてから、Actionsの「Release」を `publish` を選んで実行するか、同じ番号のタグ(`v0.1.0` など)をpushします。すべての環境でテストとビルドが成功したときだけ、GitHubのReleasesに実行ファイル、npmパッケージ、声のモデルを公開します。リリースノートには、その場で測ったchibi-ttsとの容量と速度の比較も載せます。公開する前に確認するには、`publish` を選ばずに「Release」を実行します。

## ライセンス

コードと、`voice/` にある声のモデルはApache-2.0です([LICENSE](LICENSE)、[NOTICE](NOTICE))。声のモデルは、chibi-tts(Apache-2.0)の重みを変更したものです。個人による非公式の派生物で、Simulacraとは関係ありません。

読みのモデルはこのリポジトリに含まれていないので、公開元から取得します。既定のLexiBit-Yomiの重みと辞書はCC BY-SA 4.0、chibi-yomiはApache-2.0です。
