# 声のモデルを学習する

GitHub の Actions で [Train](../../.github/workflows/train.yml) を手動で実行すると、公開済みの[教師データ](../teacher-data/README.md)で `karikari train-kkts` を動かします。学習が終わっても、公開はしません。

| 入力 | 内容 |
|---|---|
| `dataset` | 教師データのリリース。`dataset-v1` など |
| `options` | モデルの形など、`train-kkts` にそのまま渡す引数。`--arch causal --blocks 1 --channels 160` など |
| `epochs` | データを何周するか |
| `minutes` | 1つのジョブが、次のジョブに引き継ぐまでの分数。ふだんは変えない |

ワークフローの実行画面で選んだブランチのコードで学習します。モデルの形を試すブランチでも、そのまま使えます。

1ジョブは6時間までなので、時間になると途中の状態を残して止まり、次のジョブが続きから学習します。4つのジョブでも終わらなければ、`Re-run failed jobs` を押すと続きから再開します。先に終わったときは、残りのジョブは何もしません。

## できるもの

アーティファクトの `model` に90日残ります。

- `model-f16.kkts`、`model-i8.kkts`: 辞書も入ったモデル。違いは出力ヘッドの精度
- `train.json`: 教師データの版、引数、コミットと、評価の値
- `speech/`: [`sentences.txt`](sentences.txt) を `model-i8.kkts` の2つの声で読んだ音声
- `log.txt`、`SHA256SUMS`

モデルを公開するときは、`.kkts` を PR でリポジトリに入れてから、[Release](../../.github/workflows/release.yml) を手動で実行します。`dataset` には `train.json` にある版を入れます。
