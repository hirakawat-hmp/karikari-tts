#!/bin/sh
# 引数のフォルダの教師データを、次の番号の dataset-vN としてリリースする。teacher-data.yml が使う
set -eu
out=$1
cd "$(dirname "$0")/../.."

tags=$(gh api "repos/$GITHUB_REPOSITORY/git/matching-refs/tags/dataset-v" --jq '.[].ref')
last=$(echo "$tags" | sed -n 's|^refs/tags/dataset-v\([0-9][0-9]*\)$|\1|p' | sort -n | tail -1)
tag=dataset-v$((${last:-0} + 1))

cp LICENSE NOTICE "$out/"
(cd "$out" && sha256sum -- * > SHA256SUMS)
count() { zcat "$out/teacher-ids.jsonl.gz" | grep -c "\"split\":\"$1\""; }
cat > notes.md <<N
chibi-tts に2つの声で文を読ませた、karikari-tts の教師データです。

| split | 文の数 |
|---|---:|
| train | $(count train) |
| validation | $(count validation) |
| test | $(count test) |

使い方と作り方は [tools/teacher-data](https://github.com/$GITHUB_REPOSITORY/tree/$GITHUB_SHA/tools/teacher-data)、出典とライセンスは NOTICE にあります。
N
echo "$tag"
cat notes.md
[ -z "${DRY_RUN:-}" ] || exit 0
gh release create "$tag" "$out"/* --target "$GITHUB_SHA" --title "$tag" --notes-file notes.md --latest=false
