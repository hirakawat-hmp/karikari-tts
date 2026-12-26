# ADR-0003: Blood-Rust Relay によるクリーンルーム最適化とマルチエージェント検証

- **Status**: Accepted
- **Date**: 2026-12-26
- **Author**: Antigravity

## Context

推論エンジン（`karikari-engine`）および純 Rust 学習エンジン（`karikari-train`）では、量子化行列積（`Ternary5` / `I4`）、1D 畳み込み、Source-Filter ボコーダー、逆伝播カーネルの性能がボトルネックになる。

通常の同一セッション内での微調整は初期設計の局所解に陥りやすい。一方、**計算の重いカーネルを切り出し、記憶・コメントを引き継がない別セッションで `Rust → Rust → Blood → Rust` と設計から書き直す「リレー式リライト（blood-rust-relay）」**は、データ配置・タイリング・SIMD レイアウトの飛躍的な改善を引き出せる。また本プロジェクトには 4 体のエージェント（Antigravity / Claude / Grok bot / Codex）が参加しており、区間交代と独立検証を構造的に回せる。

## Decision

### 1. 本体との厳格な分離

- **最終成果物は必ず 100% 純 Rust とする。**
- Blood（現時点 `v0.0.23`、v0 段階）はローカルの最適化試作（`relay/`、`.gitignore` 済み）にのみ使用し、`crates/`・`Cargo.toml`・CI に Blood のコードやビルド手順を一切含めない。
- ローカルで Blood を使う場合は `mise` 経由でオンデマンド導入する（`mise install github:anomalyco/blood@0.0.23`）。

### 2. リレー適用条件

往復を始める前に必ずプロファイルを取り、以下を満たすカーネルだけを対象にする：

1. 全体時間の中で支配的な CPU 計算であること（I/O や待ちが支配的な処理は対象外）。
2. 正解出力と許容誤差を機械判定できること（例: 参照実装との最大絶対誤差 `< 1e-4` またはビット一致）。
3. 単体で数秒以内に照合＋計測が完結する独立バイナリに切り出せること。

### 3. クリーンルーム手順（`tools/relay/`）

1. **契約固定**: `tools/relay/CONTRACT.template.md` から `CONTRACT.md` を作成し、入出力形式・許容誤差・計測コマンド・合格ライン（既定: 全回勝利かつ中央値 10% 以上短縮）を固定する。設計案や過去の試行は一切書かない。
2. **区間ディレクトリ生成**: `sh tools/relay/leg.sh new CONTRACT.md relay/legs/<leg> best/kernel.rs --protect check.py fixture.bin` を使う。コードにコメントが残っていたり余分な `.md` があると停止する。
3. **往復順と回数上限（コスト制御）**:
   - Leg 0: `Rust → Rust`（まず Rust の設計刷新だけでどこまで縮むか測る）
   - Leg 1: `Rust → Blood`
   - Leg 2: `Blood → Rust`（これで 1 往復。最大 2〜3 往復）
   - **各区間（Leg）のイテレーション上限**: 初期計測を除き**最大 6 回まで**。**2 回連続で最速比 +3% 以上の改善がなければ早期終了**し、連続 3 回ビルド失敗した案は打ち切る（細かい定数調整によるトークン・時間消費を防止）。
4. **交互計測**: `python3 tools/relay/compare.py --rounds 5 --threshold 10 old='...' new='...'` で同一マシン・交互実行により合否判定する。
5. **独立検証（壊す係）**: 実装を書いたエージェントとは**別のエージェント・新しいセッション**が、`RECORD.md` を見ずに乱数・端数（空、1 件、SIMD 幅前後、非 5 の倍数、極端値）で性質テストおよび `unsafe` 境界検査を実施する。
6. **本体への統合**: 合格した工夫を往復前の Rust 版へ 1 つずつ当てて寄与を確認し、必要な `// SAFETY:` コメント等を書き直したうえで `crates/` に統合する。

## Consequences

- `tools/relay/` に `leg.sh`, `compare.py`, `CONTRACT.template.md`, `README.md` を標準装備する。
- 最初の対象カーネル候補は `karikari-engine::bitlinear::ternary5_matvec`（ベンチマーク CLI `karikari bench-bitlinear` 実装済み）、続いて 1D 畳み込み・ボコーダー・学習逆伝播カーネルとする。
- 各リレーの最終サマリー（前後時間、CPU、工夫ごとの寄与、独立検証結果）は PR 本文または対応 ADR に記録し、一時ファイル・巨大な正解バイナリはコミットしない。

## 実施記録

### #1: `ternary5_matvec`（Issue #10 / 2026-12-26〜27 / Apple M5 Pro / 1 スレッド / Rust 1.101.0 & Blood 0.0.23）

- **リレー推移（4 ケース合同フィクスチャ、`compare.py --rounds 5` 中央値）**:
  - 元ベースライン（スカラー `% 3 / 3` デコード）: `86.36 ms`
  - Leg 0 (`Rust → Rust`, 5-trit 243 状態 LUT + `BG=16` L1 タイル + 4 行アンロール): **`0.714 ms`**（**-99.2% / 121 倍速**）
  - 独立検証（壊す係、79,049 ケース性質テスト + LLVM IR 精査）: 数値精度は全件合格、最終行 `ptr::add` 末尾超過 UB と非 aarch64 index 243 未初期化の 2 件を検出・修正
  - Leg 1 (`Rust → Blood 0.0.23`): `0.734 ms`（Dual-Pipe 構成: 16B LUT + 4B NEON `sdot` を考案。27 反復で長時間消費した反省から、上記「最大 6 反復・2 回連続未改善で早期終了」ルールを導入）
  - Leg 2 (`Blood → Rust`, 上限適用・2 反復で早期終了): `0.715 ms`（Dual-Engine 24B を検証、GPR スピルにより Leg 0 と同等 → 1 往復完了で停止）
- **本体統合アブレーション（`cargo run --release -p karikari-cli -- bench-bitlinear`, 512×512×100, Apple M5 Pro, 1 スレッド）**:
  - 元のスカラー版: `best = 82.19 ms` (`median = 84.40 ms`)
  - 100% 安全 Rust 5-trit 256 要素 LUT + `BG=16` + 4 行アンロール: `best = 1.36 ms` (`median = 1.50 ms`, **60.6 倍速**)
  - + `u128` 16 バイト一括ロード & `wrapping_add`（`#![no_std]` ポータブル、`wasm32` 対応、不正バイト `>= 243` でも安全）: **`best = 0.854 ms` (`median = 0.928 ms`, 約 96 倍速)**
