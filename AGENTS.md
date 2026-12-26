# AGENTS.md — Multi-Agent Collaboration Guide

このリポジトリ (`karikari-tts` v2) は、人間と複数の AI エージェント（**Antigravity / Claude / Grok bot / Codex**）が協調して開発します。作業前に必ず本ファイルと [`docs/adr/`](docs/adr/) を読んでください。

---

## 1. ミッションと絶対ルール

1. **総容量の極小化**: 日本語 G2P・音響モデル・ボコーダー・推論ランタイム（WASM 含む）の合計を **1 MB 未満（目標 350〜600 KB 級）** に収める。
2. **完全純 Rust（推論 & 学習）**:
   - `karikari-core` / `karikari-engine` は `#![no_std]` + `alloc`、**外部クレート依存ゼロ**を維持する。
   - 学習・蒸留・QAT (`karikari-train`) も PyTorch 非依存の純 Rust で構築する（ADR-0002）。
3. **Blood は試作専用（本体混入禁止）**:
   - `blood-rust-relay` で Blood を使ってよいのはローカルの一時ディレクトリ (`relay/`、`.gitignore` 済み) のみ。
   - **最終成果物は必ず 100% 純 Rust** とし、本体コード・`Cargo.toml`・CI に Blood のコードや依存を入れない（ADR-0003）。
4. **Rust 1.101.0 基準**:
   - ツールチェーンは `mise.toml` / `rust-toolchain.toml` の `1.101.0` に揃える。
   - コールドパス（パーサ・ルール・CLI・WAV エンコーダ等）には `#[optimize(size)]`、ホットループ（量子化行列積・畳み込み・ボコーダー・学習逆伝播等）には `#[optimize(speed)]` を明示的に使い分ける。
5. **v0.1.0 の扱い**:
   - 以前の試作実装はタグ `v0.1.0` に保全されている。`main` はクリーンな v2 設計であり、旧サブモジュール (`chibi-tts-rs`) への依存は持ち込まない。

---

## 2. ブランチ・PR・役割分担

- **ブランチ命名**: `<agent>/<short-topic>` を使う。
  - 例: `antigravity/vocoder-core`, `claude/g2p-mphf`, `grok/conv1d-train`, `codex/wasm-simd-bitlinear`
- **PR 運用**:
  - `main` への直接 push / force-push は禁止。必ず feature ブランチから PR を出す。
  - 作業開始時に競合を避けるため、担当領域が重なりそうな場合は既存の Open PR・GitHub Issues を確認する。
  - 1 PR = 1 テーマ（小さく保ち、レビュー・差し戻しを容易にする）。
- **設計変更は必ず ADR に残す**:
  - アーキテクチャ、モデル構造、コンテナ形式、量子化方式、損失関数、学習基盤などの意思決定は [`docs/adr/`](docs/adr/) に ADR を追加または更新する（テンプレート: [`docs/adr/0000-template.md`](docs/adr/0000-template.md)）。
  - 数値主張（容量・精度・速度）には、**計測日時・マシン/CPU・コマンド・入力条件**を必ず添える。

---

## 3. PR 前の必須検証チェックリスト

すべての PR はマージ前に以下を通すこと：

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check -p karikari-core -p karikari-engine --target wasm32-unknown-unknown
```

追加ルール：
- `karikari-train` に新しい微分可能レイヤーや損失関数を追加したら、**中心有限差分による勾配検証テスト**を必ず同梱する。
- `karikari-core` / `karikari-engine` の推論パスに `unsafe` を入れる場合は、不変条件を `// SAFETY:` で明記し、境界外入力テストを添える。

---

## 4. Blood-Rust Relay によるカーネル最適化運用

プロファイル結果の上位ホットカーネルを最適化する際は、[`docs/adr/0003-blood-rust-relay-workflow.md`](docs/adr/0003-blood-rust-relay-workflow.md) と [`tools/relay/`](tools/relay/) に従うこと。

- **クリーンルーム引き継ぎ**: 各区間（Leg）は必ず新しいセッション（可能なら別エージェント）で行い、`tools/relay/leg.sh new` でコメント・メモ・git 履歴を一切含まない最小セット（`CONTRACT.md`、最速コード、保護された照合器・正解データ）だけを渡す。
- **区間あたりの回数・コスト上限（必須）**: 1 区間（Leg）あたりの計測イテレーションは**最大 6 回**（初期ベースライン計測除く）とし、**2 回連続で最速比 +3% 以上の改善が出なければ即座に早期終了**する。同じ案でコンパイル失敗が連続 3 回続いたらその案は打ち切る。細かい定数いじりではなく構造的な設計変更に絞る。
- **同一マシン交互計測**: `tools/relay/compare.py --rounds 5 --threshold 10` で全ラウンド勝利かつ中央値 +10% 以上を合格ラインとする。
- **独立検証（壊す係）**: 実装を書いたエージェントとは**別のエージェント**が、`RECORD.md` を見ずに乱数・境界値・SIMD 端数入力で性質テストを行い、合格後にのみ最速版を更新する。
- **本体統合**: 効いた工夫を1つずつ元の Rust 版で検証し、可読性とのトレードオフを確認してから `crates/` に組み込む。
