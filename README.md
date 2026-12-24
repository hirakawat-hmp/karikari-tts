<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/images/header-dark.svg">
    <img alt="karikari-tts: カリカリにチューニングした、日本語の音声合成。カリカリに焼けたベーコンと、「カリカリベーコン」と読み上げた声の波形" src=".github/images/header-light.svg" width="100%">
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

日本語の文章を音声にします。もとの [chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts) を先生役にして、11層を5層に減らし、重みを3値(1.58ビット)にしました。

- **小さい**: 声のモデルは0.67 MB。もとの4ビット版(3.10 MB)の約5分の1
- **速い**: クラウドのCPUの1スレッドで、再生時間の113倍の速さ。Node.jsでも52倍
- **手元で動く**: GPUもサーバーも要らず、文章を外に送らない
- **使いやすい**: 少しずつ届く文章の読み上げと、単語の読みの登録(ブラウザとNode.js)に対応

引き換えに、短い文では発音が崩れることがあります。もとの音に近い2.49 MBの声も入れてあり、差し替えられます。

## どのくらい小さくて速いか

同じ文章(約128秒の音声)を、同じCPUの1スレッドで合成した結果です。

| | 声のモデル | Node.js | ネイティブ |
|---|---:|---:|---:|
| 本家 [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime) 0.4.0 | 3.10 MB | 19倍速 | - |
| [chibi-tts-rs](https://github.com/hirakawat-hmp/chibi-tts-rs)(もとの重みのまま) | 3.10 MB | 27倍速 | 63倍速 |
| **karikari-tts** | **0.67 MB** | **52倍速** | **113倍速** |

クラウドのIntel Xeon 2.10GHzで測りました(2026-12-24)。読みのモデルは、本家がchibi-yomi、下の2つがLexiBit-Yomi Fastです。chibi-yomiにそろえると、chibi-tts-rsは22倍速と56倍速、karikari-ttsは38倍速と91倍速です。作り方、音の違い、ほかの条件での速さは、[モデルの説明](docs/models.md) にあります。

## 使う

### ブラウザとNode.js

```js
import { KarikariTTS } from "karikari-runtime";

const tts = await KarikariTTS.load({
  voice: "mio",
  words: { "karikari-tts": "カリカリティーティーエス" }, // 単語の読みを決める
});
const speech = await tts.speak("今日は雨が降っています。");
speech.toWav(); // WAVファイルの中身(Uint8Array)

// LLMの返答のように少しずつ届く文章を、届いたところから
for await (const speech of tts.stream(llm, { markdown: true })) play(speech);
```

ブラウザが読み込むのは約3.5 MBです。npmには公開していません。作り方は [web/](web/) にあります。

### コマンド

Rust([rustup](https://rustup.rs/))が要ります。エンジンの [chibi-tts-rs](https://github.com/hirakawat-hmp/chibi-tts-rs) をサブモジュールにしているので、`--recursive` を付けて取得します。

```sh
git clone --recursive https://github.com/hirakawat-hmp/karikari-tts && cd karikari-tts
chibi-tts-rs/scripts/fetch-models.sh models   # 読みのモデルを取得
cargo build --release                         # 初回は数分
target/release/karikari-tts -v mio -o hello.wav "今日は雨が降っています。"
```

声は `yamato` と `mio` です。ほかのオプションは `--help` で確認できます。

### Rust

```toml
[dependencies]
karikari-tts = { git = "https://github.com/hirakawat-hmp/karikari-tts" }
```

```rust
use karikari_tts::{Options, Reader};

let engine = karikari_tts::engine(Reader::from_folder("models".as_ref(), "lexibit")?)?; // 声は組み込み済み
let samples = engine.speak("今日は雨が降っています。", &Options::default())?; // 24 kHz、f32
```

少しずつ届く文章には `karikari_tts::Stream` を使います。x86-64では、[`.cargo/config.toml`](.cargo/config.toml) と同じ設定を自分のプロジェクトにも置くと速くなります。

## 対応する環境

次の環境でテストを動かしています。変更のたびにx86-64のLinuxとブラウザで、リリースの前にはすべての環境で確かめます。

| 環境 | 確かめていること |
|---|---|
| Linux(x86-64、arm64)、macOS(Apple Silicon、Intel)、Windows(x86-64) | 2つの声と2つの読みでの合成、ストリーム |
| Node.js 22、26 | 読み上げ、ストリーム、単語の読みの登録 |
| Chromium、Firefox、WebKit | ページを開いて音声ができること |

スマートフォンの実機では確かめていません。

## 中身

| フォルダ | 中身 |
|---|---|
| [`voice/`](voice/) | 声のモデル。[作り方と音の違い](docs/models.md) |
| [`crates/karikari-tts/`](crates/karikari-tts/) | 声を組み込んだRustのライブラリとコマンド |
| [`web/`](web/) | ブラウザとNode.js用のパッケージ |
| [`training/`](training/) | 蒸留のコード(Python) |
| [`chibi-tts-rs/`](https://github.com/hirakawat-hmp/chibi-tts-rs) | 推論エンジン(サブモジュール) |

計算の中心は、もとの重みを動かすchibi-tts-rsと共通です。3値の重みを読む部分もそこにあります。

```sh
cargo test -- --include-ignored
cd web && npm run build && npm test
```

リリースは、`crates/karikari-tts/Cargo.toml` と `web/package.json` のバージョンを上げてから、同じ番号のタグ(`v0.1.0` など)をpushして作ります。すべての環境でテストとビルドが通ったときだけ、GitHubのReleasesに実行ファイル、npmパッケージ、声のモデルが載ります。タグを打つ前に試すには、Actionsの「Release」を手動で実行します。

## ライセンス

コードと、`voice/` の声のモデルはApache-2.0です([LICENSE](LICENSE)、[NOTICE](NOTICE))。声のモデルは、chibi-tts(Apache-2.0)の重みを変更したものです。個人による非公式の派生物で、Simulacraとは関係ありません。

読みのモデルはこのリポジトリに入れておらず、公開元から取得します。既定のLexiBit-Yomiの重みと辞書はCC BY-SA 4.0、chibi-yomiはApache-2.0です。
