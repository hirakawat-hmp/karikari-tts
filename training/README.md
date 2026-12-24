# 蒸留のコード

[chibi-tts](https://github.com/simulacra-inc/chibi-tts) を先生役にして、層を減らし、重みを3値にしたモデルを学習するコードです。[`voice/chibi-tts-5layer-ternary.gguf`](../voice/) は、ここの `ternary5` を変換したものです。

同じ層を使い回す方法（looped transformer）も試しました。いまは、層を減らすだけの方法を使っています。

## しくみ

chibi-tts は、同じ形のブロック11個（エンコーダ4、韻律2、音響5）が全パラメータの96%を占めます。実行する回数は変えずに、いくつかのブロックで同じ重みを使います。

| `--plan` | ブロックの重みの種類 | 実行回数 | 4ビットの容量（試算） |
|---|---:|---:|---:|
| `full` | 11 | 11 | 3.10 MB |
| `loop7` | 7 | 11 | 約2.12 MB |
| `loop5` | 5 | 11 | 約1.63 MB |
| `loop3` | 3 | 11 | 約1.13 MB |
| `shallow7`（使い回さない） | 7 | 7 | 約2.05 MB |
| `shallow5`（使い回さない） | 5 | 5 | 約1.53 MB |

- 既定では大きい4つの行列だけを共有し、正規化などの小さい重みは回ごとに持ちます。`--scope block` で丸ごと共有します。
- できたモデルの重みの名前は元と同じ（使い回す重みは同じ値の写し）なので、chibi-tts でそのまま音を出せます。ファイルを実際に小さくするには、写しを省く形式をエンジンに足す必要があります。

## 結果（2026-12-23）

`distill.py` で3万ステップ（1ステップは400音素ぶん）学習し、4ビットに丸めてから（3値はそのまま）、学習に使っていない test の50文を2つの声で合成して測りました。ずれは float32 の先生との差で、小さいほど近いです。聞き取りの誤りは、Whisper large-v3-turbo に聞き取らせて、かなにそろえた文字の誤り率です。

| 構成 | 容量（試算） | 音色のずれ | 高さのずれ | 聞き取りの誤り |
|---|---:|---:|---:|---:|
| 先生（11層、float32） | - | - | - | 1.1% |
| 11層、量子化だけ | 2.49 MB | 0.59 dB | 17セント | 1.3% |
| 11層、量子化だけ | 1.99 MB | 1.23 dB | 33セント | 1.1% |
| `shallow7` | 2.05 MB | 1.28 dB | 66セント | 1.0% |
| `shallow5` | 1.53 MB | 1.60 dB | 81セント | 1.0% |
| `shallow5`、幅75% | 0.88 MB | 1.81 dB | 90セント | 1.0% |
| `shallow5`、3値 | 0.71 MB | 2.30 dB | 99セント | 0.9% |

- それぞれ1回だけの学習なので、0.3 dB 未満の差は引き分けとみなします。validation の50文でも順番は同じでした。
- 幅75%と3値は、学習済みの `shallow5` からさらに3万ステップ学習しています。`shallow5` と `shallow7` は3万ステップだけです。
- 聞き取りの誤りはどれも先生と同じくらいで、差は読み取れません。言葉が聞き取れるかの確認で、声の自然さは測っていません。
- 7層に減らしたモデルは、同じくらいの容量で11層を量子化しただけのモデルと引き分けです。
- 以前の損失は倍音の位相を見ておらず、`shallow5` は3万ステップでも2.00 dB でした。位相も合わせるように直して1.60 dB になりました。使い回す構成（`loop5`、`loop7`）は、直した損失ではまだ学習していません。

## 使い方

Python 3.11以降で、chibi-tts を入れて実行します。

```bash
pip install -r requirements.txt
hf download simulacra-inc/chibi-tts --include "base/last.pt" "base/model/*" --local-dir .
```

`base/` は、chibi-tts の学習の状態（`last.pt`）と公開モデル（`model/`）のフォルダです。

```bash
# 1. 先生役の chibi-tts に近づける。録音は使わない
python distill.py --teacher base/model --ids ids.jsonl --output runs/shallow5 --plan shallow5 --steps 30000

# 2. 先生との差を測り、聞き比べ用の音声を書き出す
python evaluate.py --teacher base/model --ids ids.jsonl --int4 --wav runs/wav runs/shallow5

# 3. 元の学習と同じ損失（波形と敵対的学習）で仕上げる
python finetune.py start --base base/last.pt --student runs/shallow5 --output runs/shallow5-start.pt
python finetune.py train --init-from runs/shallow5-start.pt --train …/train.jsonl --validation …/validation.jsonl \
    --output runs/shallow5-ft --steps 112000 --save-every 100
```

- `distill.py --match` で、途中の層の出力も先生に近づけるかを選びます。`all` はすべての層（既定）、`last` は各段の最後の層だけ、`none` は近づけません。音の長さ、高さ、強さ、スペクトルの形は、どれを選んでも近づけます。

1 MB 以下をねらう構成は、できた `shallow5` から始めます。

```bash
# 行列を3値(1.58ビット)に丸めながら学習する。約0.71 MB(試算)
python distill.py --teacher base/model --ids ids.jsonl --output runs/ternary5 --plan shallow5 --init runs/shallow5 --weights ternary --steps 30000
# 幅を75%に細くする。4ビットで約0.88 MB(試算)
python distill.py --teacher base/model --ids ids.jsonl --output runs/narrow5 --plan shallow5 --init runs/shallow5 --width 0.75 --steps 30000
```

できたモデルは、`export.py` でエンジンが読む GGUF にします。`ternary5` の実際のファイルは0.67 MB でした。

```bash
python export.py --template ../voice/chibi-tts-mixed.gguf runs/ternary5 ternary5.gguf
```

- 1.58ビットにしても、合成は遅くなりません。エンジンは3値を読み込むときに3ビットの形へ展開し、4ビットと同じ計算に流します。速さの表は [モデルの説明](../docs/models.md) にあります。
- 幅75%は、エンジンではまだ読めません。48個ごとに丸める4ビットを前提にした試算で、今の32個ごとの形式とは違います。
- `distill.py` は250ステップごとに状態とモデルを残し、同じコマンドで続きから始まります。
- `finetune.py train` の `--steps` は、`base` までのステップ数（公開モデルは110,000）を含む合計です。続きからは `--init-from` の代わりに `--resume runs/shallow5-ft/last.pt` を渡します。
- Mac の GPU では、使い終えたメモリを定期的に返します。Mac での動作と速さはまだ確かめていません。chibi-tts の元の学習は、M1 Pro で続けて動かすとメモリが36 GB まで増えました。
- T4 での実測は、400音素の `shallow5` で0.053秒/ステップ、波形の学習で約1秒/ステップです。

`ids.jsonl` は、1行に1文の `id`、`split`（train / validation / test）、`tokens`、`stress` を持つファイルです。chibi-tts の学習用の文章17,575件を chibi-yomi で読んで作りました。

## テスト

```bash
python -m pytest
```
