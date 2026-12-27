#!/bin/sh
# 教師データを引数のフォルダに作る。2つめの引数は、各 split で読む文の数(0 か省略なら全部)
set -eu
out=$1
limit=${2:-0}
case $limit in '' | *[!0-9]*) echo "文の数が数字ではありません: $limit" >&2; exit 1 ;; esac
root=$(cd "$(dirname "$0")/../.." && pwd)
tool=$root/tools/teacher-data
inputs=$root/data/teacher-inputs
mkdir -p "$out"
[ -z "$(ls -A "$out")" ] || { echo "$out が空ではありません" >&2; exit 1; }
out=$(cd "$out" && pwd)
cd "$root"

"$tool/fetch.sh" "$inputs"
cargo build --release --locked -p karikari-cli
(cd "$tool" && cargo build --release --locked)  # .cargo/config.toml を効かせる

# 足した文が先。数を絞って試すときに、そこから読まれる
set --
for file in "$tool"/corpus/*.jsonl; do
  [ ! -f "$file" ] || set -- "$@" "$file"
done
"$tool/target/release/teacher-data" "$inputs" "$out/ids.jsonl" "$limit" "$@" "$inputs/texts.jsonl"

for split in train validation test; do
  file=$out/teacher-$split.kktc
  target/release/karikari dump-teacher --model "$inputs/model.safetensors" --corpus "$out/ids.jsonl" --split $split --out "$file"
  # リリースの添付は1ファイル 2 GiB 未満
  if [ "$(wc -c < "$file")" -gt 1900000000 ]; then
    split -b 1900000000 "$file" "$file."
    rm "$file"
  fi
done
gzip -9 -n -c "$out/ids.jsonl" > "$out/teacher-ids.jsonl.gz"
rm "$out/ids.jsonl"
ls -l "$out"
