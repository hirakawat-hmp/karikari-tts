# Blood-Rust Relay Harness (`tools/relay/`)

`karikari-tts` の計算ボトルネックを **クリーンルームのリレー式リライト（Rust → Rust → Blood → Rust）** で最適化するためのツール一式です。詳細は [`docs/adr/0003-blood-rust-relay-workflow.md`](../../docs/adr/0003-blood-rust-relay-workflow.md) を参照してください。

## 前提ルール

- **最終成果物は必ず純 Rust**。Blood コードや Blood 依存を `crates/` や CI に入れない。
- 作業領域はリポジトリ直下の `relay/`（`.gitignore` 済み）に作成し、コミットしない。
- 各区間（Leg）は必ず新しいセッション（可能なら別エージェント）で実行し、コメント・メモ・git 履歴を引き継がない。
- 1 区間あたりの計測イテレーションは**最大 6 回**（初期計測除く）、**2 回連続で最速比 +3% 未満なら早期終了**する（ADR-0003）。

## Blood のローカル導入（任意・リレー作業者のみ）

```sh
mise install github:anomalyco/blood@0.0.23
mise exec github:anomalyco/blood@0.0.23 -- blood --version
```

## 使い方

1. `CONTRACT.template.md` を `relay/CONTRACT.md` にコピーして対象カーネルの契約を記入する。
2. クリーンな作業場所を作成する（コメントが残っていると自動で止まります）：

```sh
sh tools/relay/leg.sh new relay/CONTRACT.md relay/legs/0-rust relay/best/kernel.rs --protect relay/check.py relay/fixture.bin
```

3. 区間終了後、保護ファイルの改ざんがないか検証し、同一マシンで交互計測する：

```sh
sh tools/relay/leg.sh verify relay/legs/0-rust
python3 tools/relay/compare.py --rounds 5 --threshold 10 old='./relay/old_bin relay/fixture.bin' new='./relay/new_bin relay/fixture.bin'
```

4. 実装を書いたエージェントとは**別のエージェント**に、`RECORD.md` を渡さずに境界値・乱数入力の破壊テストを実行させる。
5. 両方合格した版のみ `relay/best/` を更新し、最終的に効いた工夫だけを純 Rust として `crates/` に統合する。
