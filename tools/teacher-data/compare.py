#!/usr/bin/env python3
"""教師データを、本家 chibi-tts (PyTorch) の計算と突き合わせる。継続長が違うか、差が大きければ失敗する。

    git clone https://github.com/simulacra-inc/chibi-tts
    pip install torch safetensors numpy
    PYTHONPATH=chibi-tts/src compare.py MODEL_FOLDER teacher.kktc [LIMIT]

MODEL_FOLDER には本家の config.json と model.safetensors を置く。
"""
import struct
import sys

import numpy as np
import torch
from chibi_tts import infer

LARGEST = 0.02  # 値は半精度で保存していて、その丸めだけで 0.004 ほどずれる


def records(path):
    with open(path, "rb") as file:
        while head := file.read(16):
            magic, version, voice, tokens, frames = struct.unpack("<4sHHII", head)
            assert (magic, version) == (b"KKTC", 2), "KKTC v2 ではありません"
            read = lambda kind, count: np.frombuffer(file.read(count * np.dtype(kind).itemsize), kind)
            yield voice, read("<u2", tokens), read("i1", tokens), read("<u2", tokens), read("<f2", frames * 135).reshape(-1, 135)


@torch.inference_mode()
def upstream(model, voice, ids, stress):
    ids, stress = (torch.tensor(x.astype(np.int64))[None] for x in (ids, stress))
    voice, length = torch.tensor([voice]), torch.tensor([ids.shape[1]])
    hidden, mask = infer.encode(model, ids, stress, voice, length)
    durations = infer.durations(model, hidden, mask, ids, 1.0)
    frames, frame_mask, _ = infer.expand(model, hidden, durations, mask, voice)
    hidden, prosody = infer.prosody(model, frames, frame_mask, ids, durations, 1.0)
    hidden = infer.acoustic(model, hidden, prosody, frame_mask)
    heads = model.vocoder.harmonic(hidden), model.vocoder.noise(hidden), prosody[..., :1]
    return durations[0].numpy(), torch.cat(heads, dim=-1)[0].numpy()


def main(folder, path, limit=0):
    model = infer.load(folder)
    count, moved, values, equal, squares, power, largest = 0, 0, 0, 0, 0.0, 0.0, 0.0
    for record in records(path):
        if limit and count == limit:
            break
        voice, ids, stress, durations, ours = record
        count += 1
        want_durations, want = upstream(model, voice, ids, stress)
        if not np.array_equal(durations, want_durations):
            moved += 1
            continue
        off = ours.astype(np.float64) - want
        values += off.size
        equal += int((ours == want.astype(np.float16)).sum())
        squares += float((off**2).sum())
        power += float((want.astype(np.float64) ** 2).sum())
        largest = max(largest, float(np.abs(off).max()))
    print(f"文 {count}、継続長が違う文 {moved}、値 {values}")
    print(f"半精度で同じ値 {equal / values:.4%}、差の RMS {(squares / values) ** 0.5:.2e} (値の RMS {(power / values) ** 0.5:.2f})、最大の差 {largest:.2e}")
    return moved > 0 or largest > LARGEST


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0))
