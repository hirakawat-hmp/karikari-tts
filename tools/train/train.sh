#!/bin/bash
# 声のモデルを学習する。train.yml が使う
#   train.sh <途中の状態のフォルダ> <できたモデルのフォルダ>
# 環境変数: DATASET (dataset-v1 など)、OPTIONS (train-kkts の引数)、EPOCHS、MINUTES (この分数で止めて、続きは次の実行に任せる)
set -euo pipefail
state=$1
model=$2
[[ $DATASET =~ ^dataset-v[0-9]+$ ]] || { echo "データセットのタグではありません: $DATASET" >&2; exit 1; }
[[ $EPOCHS =~ ^[1-9][0-9]*$ ]] || { echo "周回数が正の整数ではありません: $EPOCHS" >&2; exit 1; }
[[ $MINUTES =~ ^[1-9][0-9]*$ ]] || { echo "分数が正の整数ではありません: $MINUTES" >&2; exit 1; }
[ "$MINUTES" -le 330 ] || MINUTES=330
read -ra options <<< "$OPTIONS"
start=$SECONDS
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$state" "$model"

cargo build --release --locked --manifest-path "$root/Cargo.toml" -p karikari-cli
karikari=$root/target/release/karikari

data=$(mktemp -d)
gh release download "$DATASET" --repo "$GITHUB_REPOSITORY" --dir "$data" \
  --pattern 'teacher-train.kktc*' --pattern teacher-validation.kktc --pattern SHA256SUMS
(cd "$data" && sha256sum --check --ignore-missing SHA256SUMS)
find "$data" -name 'teacher-train.kktc*' | sort | while read -r part; do
  cat "$part" >> "$data/train"
  rm "$part"
done

lscpu | sed -n 's/^Model name: *//p' >> "$state/cpus.txt"
status=0
timeout "$((MINUTES * 60 - SECONDS + start))" "$karikari" train-kkts "${options[@]}" \
  --cache "$data/train" --eval-cache "$data/teacher-validation.kktc" \
  --dict "$root/assets/ja.kkgd" --out "$model/model-f16.kkts" --out-i8 "$model/model-i8.kkts" \
  --epochs "$EPOCHS" --checkpoint "$state/checkpoint" | tee -a "$state/log.txt" || status=$?
if [ $status = 124 ]; then
  echo "時間になったので、続きは次の実行に任せます"
  exit 0
fi
[ $status = 0 ] || exit $status

# 学習の設定と評価の値。値は最後の実行のもの
values() { grep "^$1 ok | " "$state/log.txt" | tail -1; }
jq -n --arg dataset "$DATASET" --arg sums "$(sha256sum "$data/SHA256SUMS" | cut -d' ' -f1)" \
  --arg options "$OPTIONS" --argjson epochs "$EPOCHS" --arg commit "$(git -C "$root" rev-parse HEAD)" \
  --arg run "${GITHUB_SERVER_URL:-}/$GITHUB_REPOSITORY/actions/runs/${GITHUB_RUN_ID:-}" --rawfile cpus "$state/cpus.txt" \
  --arg acoustic "$(values acoustic-model)" --arg duration "$(values duration-model)" '
  def values: split(" | ")[1:] | map(capture("(?<key>[^=]+)=(?<value>.*)")) | from_entries;
  {$dataset, dataset_sha256sums: $sums, $options, $epochs, $commit, $run, cpus: ($cpus | split("\n")[:-1]),
   acoustic: ($acoustic | values), duration: ($duration | values)}' > "$model/train.json"
cp "$state/log.txt" "$model/log.txt"

mkdir -p "$model/speech"
number=0
while read -r text; do
  number=$((number + 1))
  for voice in 0 1; do
    "$karikari" synth --model "$model/model-i8.kkts" --text "$text" --voice $voice --out "$model/speech/$number-voice$voice.wav"
  done
done < "$root/tools/train/sentences.txt"
(cd "$model" && sha256sum model-*.kkts > SHA256SUMS && ls -l && cat SHA256SUMS)

touch "$state/finished"
if [ -n "${GITHUB_OUTPUT:-}" ]; then
  echo "finished=true" >> "$GITHUB_OUTPUT"
  {
    jq -r '"| | |", "|---|---|", "| dataset | \(.dataset) |", "| options | `\(.options)` |", "| epochs | \(.epochs) |",
      "| commit | \(.commit) |", (.acoustic | to_entries[] | "| \(.key) | \(.value) |"),
      (.duration | to_entries[] | "| duration: \(.key) | \(.value) |")' "$model/train.json"
    echo
    echo '```'
    (cd "$model" && ls -l model-*.kkts)
    echo '```'
  } >> "$GITHUB_STEP_SUMMARY"
fi
