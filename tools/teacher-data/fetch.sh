#!/bin/sh
# 教師の chibi-tts、読みの chibi-yomi、文のリストを取得し、SHA-256 を確かめて、引数のフォルダに置く
set -eu
to=$1
mkdir -p "$to"

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d ' ' -f 1; }

fetch() { # ファイル名 URL SHA-256
  if [ ! -f "$to/$1" ] || [ "$(sha256 "$to/$1")" != "$3" ]; then
    curl -fL --retry 3 -sS -o "$to/$1.part" "$2"
    [ "$(sha256 "$to/$1.part")" = "$3" ] || { echo "$1 の SHA-256 が違います" >&2; exit 1; }
    mv "$to/$1.part" "$to/$1"
  fi
}

tts=https://huggingface.co/simulacra-inc/chibi-tts/resolve/f1d97065f3bd87586e2af41aef24e9acc8569c95
yomi=https://huggingface.co/simulacra-inc/chibi-yomi/resolve/d76d99c3c193db5bdd3086cb1723e80fb70749fd
corpus=https://raw.githubusercontent.com/simulacra-inc/chibi-tts/3434ee5d6ce0ce844a524ae7e73387c321b34867/src/chibi_tts/corpus
fetch model.safetensors $tts/model.safetensors 863f3fa6dce356eb328f31266a624e83976b74df57d5e5d703c78aba40eb9092
fetch chibi-tts-int4.gguf $tts/chibi-runtime/chibi-tts-int4.gguf 1679d028b8a70e3fe5838b1b96be94ec3f97dd375dfd7122b038b9cdd1004fe2
fetch chibi-yomi-int4.gguf $yomi/chibi-runtime/chibi-yomi-int4.gguf a3257c28c7c8666c9918bcd59e9865098d94382af58bb515198816bade85a873
fetch words.tsv $yomi/words.tsv 81fe65501b38d1428b8b23b721163d4cd80a2add9789f30fa1b66f799c0e5c3e
fetch texts.jsonl $corpus/texts.jsonl 297e02fb6f4f0b51d4686583a4c892672164aaa8fd7e260846cd18fe51588082
