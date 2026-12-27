#!/usr/bin/env bash
# Times one training step on the CPU engine, the wgpu engine and PyTorch, on the same weights and batches.
#   crates/karikari-train-gpu/bench/run.sh [--batches 16,64] [--steps 10]
# The last column must agree between the engines. Set SKIP_TORCH=1 to leave PyTorch out.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/.."
out=target/bench
mkdir -p "$out"

cargo build --release
{
    date '+%Y-%m-%d %H:%M'
    if [ "$(uname)" = Darwin ]; then
        sysctl -n machdep.cpu.brand_string
        system_profiler SPDisplaysDataType | grep -i 'total number of cores' || true
    else
        grep -m1 'model name' /proc/cpuinfo || true
    fi
    target/release/karikari-train-gpu bench --dump "$out" --notes "$out/notes.txt" "$@"
} | tee "$out/result.txt"

if [ -z "${SKIP_TORCH:-}" ]; then
    if command -v uv >/dev/null; then
        uv run --quiet "$here/torch_step.py" "$out"
    else
        [ -x "$out/venv/bin/python" ] || python3 -m venv "$out/venv"
        "$out/venv/bin/python" -c 'import torch, numpy' 2>/dev/null ||
            "$out/venv/bin/pip" install --quiet torch numpy
        "$out/venv/bin/python" "$here/torch_step.py" "$out"
    fi | tee -a "$out/result.txt"
fi
tee -a "$out/result.txt" <"$out/notes.txt"
echo
echo "saved to $PWD/$out/result.txt"
