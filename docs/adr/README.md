# Architecture Decision Records (ADR)

`karikari-tts` v2 の重要な設計判断・モデル選定・最適化手法はすべてこのディレクトリに記録します。

## 一覧

| ID | タイトル | 状態 |
|---|---|---|
| [0001](0001-architecture-and-size-budget.md) | 全体アーキテクチャ・総容量予算・モデル構造アブレーション計画 | Accepted |
| [0002](0002-pure-rust-training-engine.md) | PyTorch フリーの純 Rust 1D 系列学習エンジン (`karikari-train`) | Proposed |
| [0003](0003-blood-rust-relay-workflow.md) | Blood-Rust Relay によるクリーンルーム最適化とマルチエージェント検証 | Accepted |
| [0004](0004-acoustic-params-and-vocoder.md) | `chibi-tts` 互換 135 次元音響パラメータと純 Rust `no_std` Source-Filter ボコーダー | Accepted |
| [0005](0005-japanese-g2p-architecture.md) | 超小型日本語 G2P（規則エンジン・ゼロコピー圧縮辞書 `KKGD`・1.58-bit 推定器） | Proposed (Stage 2 は 0009) |
| [0006](0006-acoustic-architecture-ablation-results.md) | Phase 2 音響モデル・アーキテクチャアブレーション実測と勝者選定 | Accepted |
| [0007](0007-kkts-bundle-and-e2e-engine-verification.md) | `.kkts` 統合バイナリ形式・純 Rust エンドツーエンド推論エンジン・WASM 総容量検証 | Accepted |
| [0008](0008-teacher-data-on-github-actions.md) | 教師データを GitHub Actions で作り、データセットとして公開する | Proposed |
| [0009](0009-dictionary-lattice-g2p.md) | 6 万語の圧縮辞書とラティス探索による日本語 G2P (`KKGD` v2) | Accepted |
| [0010](0010-corpus-distillation-and-perceptual-loss.md) | 読みつきコーパスからの蒸留と、耳に合わせた損失 | Accepted |
| [0011](0011-fast-teacher-inference.md) | 教師の推論を、元の重みと計算のまま速くする | Proposed |
| [0012](0012-token-encoder-and-dilation.md) | 文字の側の層と、間隔を広げた畳み込み | Proposed |
| [0013](0013-training-on-github-actions.md) | 声のモデルの学習を GitHub Actions で回す | Proposed |
| [0014](0014-wgpu-training-engine.md) | wgpu による GPU 学習エンジンの試作 (`karikari-train-gpu`) | Proposed |
| [0015](0015-voice-weights-v0.2.0.md) | v0.2.0 の声の重み | Proposed |
| [0016](0016-integer-kernels-and-simd-math.md) | 8ビット整数の行列計算と、まとめて計算する初等関数 | Proposed |
| [0017](0017-faster-cpu-training.md) | CPU の学習を、行列の作りと CPU の命令に合わせて速くする | Proposed |

## 運用ルール

- 新規 ADR は [`0000-template.md`](0000-template.md) をコピーして連番 (`0004-...md`) で作成する。
- 状態は `Proposed` → `Accepted` → (`Superseded by NNNN` / `Deprecated`) で遷移させる。
- 実験結果（アブレーション、ベンチマーク）が揃ったら該当 ADR に実測表を追記し、確定した方針を `Accepted` に更新する。
