"""distill.py で作ったモデルを、karikari-tts が読む GGUF にする。

    python export.py --template ../voice/chibi-tts-mixed.gguf runs/ternary5 ternary5.gguf

キーは template から写し、層の数だけを書き換える。ブロックの行列は、3値で学習したモデルなら3値(型1005)、
それ以外は4ビット(Q4_1)にする。ほかは template と同じく float16 と8ビット。
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

MATRICES = ("attention.qkv.weight", "attention.out.weight", "expand.weight", "project.weight")
EIGHT_BITS = ("tokens.weight", "duration.conv1.weight", "duration.conv2.weight")
NUMBERS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def text(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def keys(raw):
    """GGUF のキーの (名前, 型と値のバイト列)。"""
    at = 8

    def take(form):
        nonlocal at
        value, = struct.unpack_from(f"<{form}", raw, at)
        at += struct.calcsize(f"<{form}")
        return value

    def string():
        nonlocal at
        size = take("Q")
        at += size
        return raw[at - size:at].decode()

    def skip(kind):
        if kind == 9:
            inner = take("I")
            for _ in range(take("Q")):
                skip(inner)
        elif kind == 8:
            string()
        else:
            take(NUMBERS[kind])

    take("Q")
    out = {}
    for _ in range(take("Q")):
        name, start = string(), at
        skip(take("I"))
        out[name] = raw[start:at]
    return out


def half(x):
    return np.asarray(x).astype("<f2")


def eight(w):
    x = w.reshape(-1, 32)
    scale = np.maximum(half(np.abs(x).max(1) / 127), half(1e-7))
    q = np.clip(np.rint(x / scale[:, None].astype("f4")), -127, 127).astype("i1")
    return np.concatenate([scale[:, None].view("u1").reshape(-1, 2), q.view("u1")], 1).tobytes()


def four(w):
    x = w.reshape(-1, 32)
    low = half(x.min(1))
    step = np.maximum(half((x.max(1) - low) / 15), half(1e-7))
    q = np.clip(np.rint((x - low[:, None].astype("f4")) / step[:, None].astype("f4")), 0, 15).astype("u1")
    return np.concatenate([np.stack([step, low], 1).view("u1"), q[:, :16] | q[:, 16:] << 4], 1).tobytes()


def three_values(w):
    """行ごとに、float16 の a と、0、1、2 を5個ずつ3進数で1バイトに詰めた値。"""
    a = np.abs(w).max(1, keepdims=True)
    digits = np.rint(w / np.where(a > 0, a, 1)).astype("i1") + 1
    if not np.allclose((digits - 1) * a, w, rtol=1e-5, atol=1e-8):
        raise ValueError("the weights are not -a, 0 and a a row")
    fives = np.pad(digits, ((0, 0), (0, -w.shape[1] % 5))).reshape(len(w), -1, 5)
    return np.concatenate([half(a).view("u1"), (fives * [1, 3, 9, 27, 81]).sum(2).astype("u1")], 1).tobytes()


def export(folder, template):
    config, weights = json.loads((folder / "config.json").read_text()), load_file(folder / "model.safetensors")
    note = folder / "looped.json"
    ternary = note.exists() and json.loads(note.read_text()).get("weights") == "ternary"
    out = keys(template)
    for key in ("channels", "feedforward", "encoder_layers", "prosody_layers", "acoustic_layers"):
        out[f"chibi-tts.{key}"] = struct.pack("<II", 4, config[key])
    out["chibi.weights"] = struct.pack("<I", 8) + text("ternary" if ternary else "q4_1")
    # 元の公開モデルの重みを指すので、作り直したモデルには付けない。
    out.pop("chibi.checkpoint.sha256", None)
    infos, body = [], b""
    for name, w in sorted(weights.items()):
        if w.ndim == 3:     # 畳み込みは [出力, 幅, 入力]。depthwise の入力は1
            w = w.transpose(0, 2, 1).reshape(len(w), -1)
        w = w.astype("f4")
        if ".blocks." in name and name.endswith(MATRICES):
            kind, data = (1005, three_values(w)) if ternary else (3, four(w))
        elif name in EIGHT_BITS:
            kind, data = 8, eight(w)
        else:
            kind, data = 1, half(w).tobytes()
        infos.append(text(name) + struct.pack(f"<I{w.ndim}QIQ", w.ndim, *w.shape[::-1], kind, len(body)))
        body += data + bytes(-len(data) % 32)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(out)) + b"".join(text(k) + v for k, v in out.items()) + b"".join(infos)
    return head + bytes(-len(head) % 32) + body


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--template", type=Path, required=True)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    file = export(a.model, a.template.read_bytes())
    a.output.write_bytes(file)
    print(f"{a.output}: {len(file) / 1e6:.3f} MB")
