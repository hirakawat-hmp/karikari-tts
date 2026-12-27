"""Whisper に書き起こさせて、声の聞き取りの誤り率 (カナの文字誤り率) を比べる。

    cargo build --release -p karikari-cli --example speak_corpus
    pip install faster-whisper==1.2.1 pyopenjtalk-plus==0.4.1.post11 numpy   # ほかに ffmpeg が要る
    python tools/listen/cer.py --corpus ids.jsonl --work <作業用ディレクトリ> \
        teacher=model.safetensors a=a.kkts b=b.kkts

コーパスの --split (既定は validation) から等間隔に --sentences 文を選び、2 つの声を交互に使う。継続長は
各モデルの予測を使う。.kkts の読みはコーパスのもので、--from-text を付けると .kkts の辞書で読む。教師は文を
読めないので、いつもコーパスの読みを使う。
モデルどうしの差には、文を選び直す 2,000 回のブートストラップで求めた 95% の範囲をつける。
"""

import argparse
import json
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyopenjtalk
from faster_whisper import WhisperModel


def kana(text):
    return re.sub(r"[^ァ-ヺー]", "", pyopenjtalk.g2p(text, kana=True))


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (x != y))
    return row[-1]


def load_16k(path):
    command = ["ffmpeg", "-loglevel", "error", "-i", path, "-ar", "16000", "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(command, capture_output=True, check=True).stdout, np.float32)


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--corpus", required=True)
parser.add_argument("--work", type=Path, required=True)
parser.add_argument("--speak", default="target/release/examples/speak_corpus")
parser.add_argument("--split", default="validation")
parser.add_argument("--from-text", action="store_true")
parser.add_argument("--sentences", type=int, default=100)
parser.add_argument("models", nargs="+", help="名前=ファイル")
args = parser.parse_args()
models = dict(m.split("=", 1) for m in args.models)

with open(args.corpus, encoding="utf-8") as f:
    lines = [line for line in f if json.loads(line)["split"] == args.split]
args.sentences = min(args.sentences, len(lines))
lines = [lines[int(i * (len(lines) / args.sentences))] for i in range(args.sentences)]
args.work.mkdir(parents=True, exist_ok=True)
picked = args.work / "picked.jsonl"
picked.write_text("".join(lines), encoding="utf-8")
references = [kana(json.loads(line)["text"]) for line in lines]
for name, path in models.items():
    source = "text" if args.from_text else "tokens"
    subprocess.run([args.speak, picked, args.split, source, path, args.work / name], check=True)

whisper = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=2, num_workers=2)


def transcribe(job):
    name, i = job
    segments, _ = whisper.transcribe(
        load_16k(args.work / name / f"{i}.wav"),
        language="ja",
        beam_size=5,
        condition_on_previous_text=False,
        temperature=0,
    )
    text = "".join(s.text for s in segments)
    # 同じ言葉を繰り返す書き起こしで、1 文の誤りが 100% を超えないようにする。
    return name, i, min(distance(references[i], kana(text)), len(references[i])), text


errors = {name: [0] * len(lines) for name in models}
with ThreadPoolExecutor(2) as pool, open(args.work / "transcripts.tsv", "w", encoding="utf-8") as f:
    for name, i, wrong, text in pool.map(transcribe, [(n, i) for i in range(len(lines)) for n in models]):
        errors[name][i] = wrong
        print(name, i, wrong, len(references[i]), text, sep="\t", file=f, flush=True)


def rate(name, picks):
    return 100 * sum(errors[name][i] for i in picks) / sum(len(references[i]) for i in picks)


for name in models:
    print(f"{name}\t{rate(name, range(len(lines))):.1f}%")
rng = random.Random(0)
draws = [rng.choices(range(len(lines)), k=len(lines)) for _ in range(2000)]
names = list(models)
for i, a in enumerate(names):
    for b in names[i + 1 :]:
        diffs = sorted(rate(b, d) - rate(a, d) for d in draws)
        print(f"{b} - {a}\t{diffs[50]:+.1f} .. {diffs[1949]:+.1f} ポイント")
