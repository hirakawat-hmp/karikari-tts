#!/bin/sh
# npm パッケージの中身を作る。エンジンは chibi-tts-rs/web のもの、声は voice/ のもの。wasm-bindgen 0.2.130 のコマンドが要る
set -eu
cd "$(dirname "$0")/.."

../chibi-tts-rs/web/scripts/build.sh
mkdir -p runtime/js runtime/dist voice
cp ../chibi-tts-rs/web/js/* runtime/js/
cp ../chibi-tts-rs/web/dist/* runtime/dist/
cp ../voice/chibi-tts-5layer-ternary.gguf ../LICENSE ../NOTICE voice/
