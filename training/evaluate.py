"""先生役との差を、学習に使っていない文で測る。

    python evaluate.py --teacher base/model --ids ids.jsonl runs/loop5 [--wav 出力先]

音色のずれは、長さと高さを先生に合わせて合成した音声の、メルスペクトルの差(dB)。高さは生徒が自分で予測した値の差で、
100セントが半音。どちらも先生(今の float32 のモデル)が基準で、小さいほど近い。3ビット化の検証と同じ定義。
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from chibi_tts import infer

import looped
from distill import collate, forward, read_ids

RATE = 24000


def mel_filters():
    f = np.linspace(0, RATE / 2, 513)
    to, back = (lambda x: 2595 * np.log10(1 + x / 700)), (lambda x: 700 * (10 ** (x / 2595) - 1))
    p = back(np.linspace(to(40), to(12000), 82))
    return np.array([np.clip(np.minimum((f - p[i]) / (p[i + 1] - p[i]), (p[i + 2] - f) / (p[i + 2] - p[i + 1])), 0, None)
                     for i in range(80)]).T


FILTERS, WINDOW = mel_filters(), np.hanning(1024)


def log_mel(x):
    x = np.pad(x, 512)
    frames = np.lib.stride_tricks.sliding_window_view(x, 1024)[::256] * WINDOW
    return 10 * np.log10((np.abs(np.fft.rfft(frames)) ** 2) @ FILTERS + 1e-3)


@torch.inference_mode()
def speak(model, batch, reference=None):
    """1文の (各値, 波形)。reference があれば、その長さと高さで合成する。"""
    out = forward(model, batch, *((reference["durations"], reference["prosody"]) if reference else (None, None)))
    prosody = (reference or out)["prosody"]
    c, lengths = model.config, out["lengths"]
    noise = infer.noise(lengths, c.hop, 0)
    wave = infer.vocode(model, out["acoustic"], model.hard_prosody(prosody), lengths, 0.0, noise, None)
    out["own"] = model.predict_durations(model.encode(batch["tokens"], batch["stress"], batch["lengths"], batch["voices"])[0],
                                         out["mask"], batch["tokens"])
    return out, wave[0].numpy()


def compare(teacher, student, rows):
    """平均のずれ。学習の途中経過にも、合否の判定にも使う。"""
    spectra, cents, voicing, changed, worst = [], [], [], [], []
    for row in rows:
        for voice in range(len(teacher.config.voices)):
            batch = collate([row], [voice])
            t, reference = speak(teacher, batch)
            s, wave = speak(student, batch, t)
            a, b = log_mel(reference), log_mel(wave)
            loud = a.max(1) > a.max() - 50
            distance = np.sqrt(((a - b)[loud] ** 2).mean(1))
            spectra.append(distance)
            worst.append(distance.mean())
            sung = t["prosody"][0, :, 1] > 0
            cents.append(((s["prosody"] - t["prosody"])[0, sung, 0] * 1200 / math.log(2)).numpy())
            voicing.append(((s["prosody"][0, :, 1] > 0) != sung).numpy())
            changed.append((s["own"] != t["own"])[0].numpy())
    return {"timbre_db": float(np.concatenate(spectra).mean()), "worst_sentence_db": float(max(worst)),
            "pitch_cents": float(np.sqrt((np.concatenate(cents) ** 2).mean())),
            "voicing_percent": 100 * float(np.concatenate(voicing).mean()),
            "durations_changed_percent": 100 * float(np.concatenate(changed).mean())}


def student(folder, int4):
    """3値で学習したモデルは、すでに丸めた値で保存してあるので、4ビットには丸めない。"""
    note = folder / "looped.json"
    rounded = note.exists() and json.loads(note.read_text()).get("weights") == "ternary"
    return looped.int4(infer.load(folder)) if int4 and not rounded else infer.load(folder)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--ids", type=Path, required=True)
    p.add_argument("--split", default="test", choices=("validation", "test"), help="構成を選ぶときは validation、最後の報告は test")
    p.add_argument("--sentences", type=int, default=50)
    p.add_argument("--wav", type=Path, help="聞き比べ用に、最初の6文を声ごとに書き出す")
    p.add_argument("--int4", action="store_true", help="生徒の行列を4ビットに丸めてから比べる")
    p.add_argument("students", type=Path, nargs="*")
    a = p.parse_args(argv)
    teacher, rows = infer.load(a.teacher), read_ids(a.ids, a.split)[:a.sentences]
    models = {folder.name: student(folder, a.int4) for folder in a.students}
    for name, model in models.items():
        print(json.dumps({"model": name, **{k: round(v, 3) for k, v in compare(teacher, model, rows).items()}}), flush=True)
    if a.wav:
        import soundfile
        a.wav.mkdir(parents=True, exist_ok=True)
        gap = np.zeros(RATE // 3, "float32")
        for name, model in {"teacher": teacher, **models}.items():
            parts = [x for v in range(len(model.config.voices)) for r in rows[:6] for x in (speak(model, collate([r], [v]))[1], gap)]
            soundfile.write(a.wav / f"{name}.wav", np.concatenate(parts), RATE)


if __name__ == "__main__":
    main()
