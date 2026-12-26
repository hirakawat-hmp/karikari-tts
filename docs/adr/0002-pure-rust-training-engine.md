# ADR-0002: PyTorch フリーの純 Rust 1D 系列学習エンジン (`karikari-train`)

- **Status**: Proposed
- **Date**: 2026-12-26
- **Author**: Antigravity

## Context

`karikari-tts` v2 で学習・蒸留するモデルは **0.1M〜1M パラメータ級の 1D 系列モデル**（音響モデル・継続長予測・小型 G2P）であり、開発マシンは **Apple Silicon M5（15 コア / 48 GB Unified Memory）** である。

このサイズ帯のモデルを PyTorch（CPU / MPS）で学習すると、以下の問題が起きる：

1. 小さなテンソル演算に対して Python ディスパッチと GPU カーネル起動のオーバーヘッドが支配的になり、ハードウェア性能を引き出しにくい。
2. 学習側（Python/PyTorch）と推論側（Rust/WASM）で量子化・パッキング・ボコーダー・前処理が二重実装になり、微妙な数値ズレ（train/inference drift）が発生しやすい。
3. 複数エージェント環境で Python 仮想環境・PyTorch バージョン・MPS 互換性の維持コストが高い。

一方、`blood-rust-relay` の事例でも 43 層 CNN の順伝播＋逆伝播を Rust で最適化して PyTorch 比 2 倍速を達成しており、小型 1D モデルに特化した純 Rust 学習器には十分な勝算がある。

## Decision

1. **PyTorch に依存しない純 Rust 学習クレート `crates/karikari-train` を構築する。**
2. **スコープを「1D 系列 TTS / G2P 特化の最小レイヤー学習器」に厳格に限定する**（汎用ディープラーニングフレームワークは作らない）。
   - 明示的な `forward` / `backward` を持つレイヤー群：`Linear`, `BitLinear` (absmean 1.58-bit STE QAT), `RmsNorm`, `DepthwiseConv1d`, `PointwiseConv1d`, `Silu`/`Gelu`, `RgLru`（実験候補）, `Embedding`
   - 最適化器：`AdamW` + Cosine LR スケジューラ + 勾配クリッピング
   - 損失関数：135 次元音響パラメータ回帰損失（スペクトル・F0・周期性・位相・継続長）および G2P 用クロスエントロピー
3. **勾配の正しさはテストで機械保証する**：
   - すべての微分可能レイヤーおよび複合ブロックに、**中心有限差分 (`(L(w+ε) - L(w-ε)) / 2ε`) との勾配一致テスト**を必須とする。
4. **学習と推論の量子化・エクスポートを完全共有する**：
   - `BitLinear::export_ternary5()` のように、`karikari-core::quant` のパッキング関数を学習クレートから直接呼び出し、`.kkts` コンテナを出力する。
5. **高速化戦略（M5 Mac 活用）**：
   - まず明快な純 Rust 参照実装で勾配テストと小規模収束を通す。
   - その後、プロファイル上位の学習カーネル（forward/backward の GEMM・1D Conv・BitLinear STE）に対して、(a) M5 の 15 コア並列化、(b) Apple Accelerate (`cblas_sgemm` / AMX) または Metal オプションバックエンド、(c) **ADR-0003 の `blood-rust-relay`** を段階的に適用する。
6. **教師データ生成（`chibi-tts` 蒸留ターゲット）**：
   - 教師モデル（`simulacra-inc/chibi-tts`, `model.safetensors`, 4.5M params）からの特徴量ダンプも、純 Rust で `safetensors` を直接読んでキャッシュバイナリを吐くローダ／推論器として実装し、エンドツーエンドで PyTorch レスを目指す。

## Alternatives Considered

- **PyTorch (MPS) で学習し、エクスポートのみ Rust 向けに行う**: 試作初速は早いが、小モデルでは MPS が遅く、量子化・ボコーダーの二重実装と環境依存が残る。
- **既存の Rust DL フレームワーク（Burn / Candle）を採用する**: 依存クレートが大きく、1.58-bit STE カスタムカーネルや `blood-rust-relay` での直接チューニングが回り道になりやすい。必要になればベンチマーク比較対象としてのみ検討する。

## Consequences

- レイヤー追加のたびに `backward` の実装と有限差分テストが必要になるが、小規模・固定プリミティブ群のため保守コストは低く抑えられる。
- 推論エンジンと学習エンジンの両方で `blood-rust-relay` の恩恵を受けられる。
- まず最初のマイルストーンとして、教師モデル読み込み＋1D Conv / BitLinear ブロックの純 Rust 学習ループを完成させ、実測ステップ時間（ms/step）をベンチマーク記録する。
