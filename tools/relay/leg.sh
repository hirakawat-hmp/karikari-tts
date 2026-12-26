#!/bin/sh
# 区間の作業場所を作り、照合用のファイルが変わっていないことを確かめる。
#   leg.sh new CONTRACT.md 作業場所 渡すファイル... [--protect 変えてはいけないファイル...]
#   leg.sh verify 作業場所
# 渡すコードにコメントが残っているか、契約書のほかに .md があると止まる(前の担当の考えを渡さないため)。
# ファイルは今いる場所からの相対パスで指定する。ハッシュは作業場所の外の「作業場所.sums」に置く。
set -eu
die() { echo "$*" >&2; exit 1; }
sum() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }

cmd=${1:-}
case $cmd in
new)
  [ "$#" -ge 4 ] || die "使い方: leg.sh new CONTRACT.md 作業場所 ファイル... [--protect ファイル...]"
  contract=$2; dest=${3%/}; shift 3
  [ -f "$contract" ] || die "契約書がありません: $contract"
  [ ! -e "$dest" ] || die "すでにあります: $dest"
  for f in "$@"; do
    [ "$f" = --protect ] && continue
    [ -f "$f" ] || die "ファイルではありません: $f"
    case $f in /*|../*|*/../*) die "相対パスで、今いる場所の中のファイルを指定してください: $f";; esac
  done
  for f in "$@"; do
    [ "$f" = --protect ] && break
    case $f in
    *.md) die "契約書のほかの文書は渡しません: $f";;
    *.rs|*.blood)
      if grep -nE '(^|[[:space:];{}(),])//|/\*' "$f" >&2; then die "コメントを消してから渡してください: $f"; fi;;
    esac
  done
  mkdir -p "$dest"
  cp "$contract" "$dest/CONTRACT.md"
  (cd "$dest" && sum CONTRACT.md) > "$dest.sums"
  protect=0
  for f in "$@"; do
    if [ "$f" = --protect ]; then protect=1; continue; fi
    mkdir -p "$dest/$(dirname "$f")"
    cp -p "$f" "$dest/$f"
    if [ "$protect" = 1 ]; then (cd "$dest" && sum "$f") >> "$dest.sums"; fi
  done
  find "$dest" -type f
  ;;
verify)
  [ "$#" = 2 ] || die "使い方: leg.sh verify 作業場所"
  [ -d "$2" ] || die "作業場所がありません: $2"
  dest=$(cd "$2" && pwd)
  [ -f "$dest.sums" ] || die "ハッシュがありません: $dest.sums"
  sums=$dest.sums
  cd "$dest"
  if command -v sha256sum >/dev/null 2>&1; then sha256sum -c "$sums"; else shasum -a 256 -c "$sums"; fi
  ;;
*) die "使い方: leg.sh new|verify ..." ;;
esac
