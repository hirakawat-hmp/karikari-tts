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
3. **往復順（上限 2〜3 往復）**:
   - Leg 0: `Rust → Rust`（まず Rust の設計刷新だけでどこまで縮むか測る）
   - Leg 1: `Rust → Blood`
   - Leg 2: `Blood → Rust`（これで 1 往復）
4. **交互計測**: `python3 tools/relay/compare.py --rounds 5 --threshold 10 old='...' new='...'` で同一マシン・交互実行により合否判定する。
5. **独立検証（壊す係）**: 実装を書いたエージェントとは**別のエージェント・新しいセッション**が、`RECORD.md` を見ずに乱数・端数（空、1 件、SIMD 幅前後、非 5 の倍数、極端値）で性質テストおよび `unsafe` 境界検査を実施する。
6. **本体への統合**: 合格した工夫を往復前の Rust 版へ 1 つずつ当てて寄与を確認し、必要な `// SAFETY:` コメント等を書き直したうえで `crates/` に統合する。

## Consequences

- `tools/relay/` に `leg.sh`, `compare.py`, `CONTRACT.template.md`, `README.md` を標準装備する。
- 最初の対象カーネル候補は `karikari-engine::bitlinear::ternary5_matvec`（ベンチマーク CLI `karikari bench-bitlinear` 実装済み）、続いて 1D 畳み込み・ボコーダー・学習逆伝播カーネルとする。
- 各リレーの最終サマリー（前後時間、CPU、工夫ごとの寄与、独立検証結果）は PR 本文または対応 ADR に記録し、一時ファイル・巨大な正解バイナリはコミットしない。
