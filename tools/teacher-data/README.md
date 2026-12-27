# 教師データを作る

chibi-tts に文を読ませて、`karikari train-kkts` の教師データを作ります。GitHub の Actions で [Teacher data](../../.github/workflows/teacher-data.yml) を手動で実行すると、1台のマシンで次の順に進みます。

1. [`fetch.sh`](fetch.sh) が、公開モデルと文のリストを取得します。版と SHA-256 は固定です。
2. このフォルダの道具が、chibi-yomi で文を音素とアクセントの列 (`ids.jsonl`) にします。
3. `karikari dump-teacher` が、2つの声の教師出力を `train`、`validation`、`test` に分けて書き出します。

終わると、`dataset-v1`、`dataset-v2` と続く番号のリリースとして公開します。公開するのは main で全文を読ませたときだけです。

`limit` に数を入れると、split ごとにその数の文だけを読みます。足した文が先に入ります。試すためのもので、公開はせず、アーティファクトに7日だけ残します。

文を足す方法は [`corpus/`](corpus/README.md) にあります。モデルを [Release](../../.github/workflows/release.yml) から公開するときは、`dataset` に学習に使った版 (例: `dataset-v1`) を入れると、リリースノートからリンクします。

## 使う

1ファイルの上限が 2 GiB なので、大きいファイルは分けてあります。順につなぐと元に戻ります。

```sh
cat teacher-train.kktc.* > train.kktc
karikari train-kkts --cache train.kktc --eval-cache teacher-validation.kktc --out model.kkts
```

## 手元で作る

```sh
tools/teacher-data/make.sh out        # 全部
tools/teacher-data/make.sh out 20     # split ごとに20文だけ
```

## 本家と突き合わせる

[`compare.py`](compare.py) が、できた教師データの各文を本家 chibi-tts の PyTorch の実装でも計算し、継続長と特徴量の差を出します。継続長が違うか、差が大きければ失敗します。推論を変えたときに使います。使い方はファイルの先頭にあります。
