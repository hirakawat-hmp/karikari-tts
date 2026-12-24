"""distill.py のモデルを、chibi-tts の元の学習(波形の損失と敵対的学習)で仕上げる。

    python finetune.py start --base base/last.pt --student runs/shallow5 --output runs/shallow5-start.pt
    python finetune.py train --init-from runs/shallow5-start.pt --train …/train.jsonl --validation …/validation.jsonl \\
        --output runs/shallow5-ft --steps 112000
    python finetune.py train --resume runs/shallow5-ft/last.pt …    # 続きから

train の引数は `chibi-tts train` と同じ。違いは、使い回すモデルのときに層を共有させることだけ。どう共有するかは --output の隣に
`<出力先>.looped.json` として残し、続きからのときはそれを使う。識別器(critics)は base のものを引き継ぐ。
"""
import argparse
import dataclasses
import json
from pathlib import Path
import shutil
import sys

import torch

from chibi_tts import config as checkpoint
from chibi_tts import train as original

import looped
from distill import release


def beside(path):
    path = Path(path)
    return path.with_name(path.name + ".looped.json")


def start(argv):
    from safetensors.torch import load_file
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--student", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    state = original.read_state(a.base)
    note = json.loads((a.student / "looped.json").read_text())
    config, _ = checkpoint.read(a.student)
    base = checkpoint.Config.from_dict(state["config"])
    layers = {k: getattr(config, k) for k in ("encoder_layers", "prosody_layers", "acoustic_layers")}
    if dataclasses.replace(base, **layers, phase_noise=config.phase_noise) != config:
        raise SystemExit("生徒と base で、層の数のほかにも設定が違います")
    # 学習用の mel の出力層と識別器は base のものを使い、モデルだけを入れ替える。
    system = {k: v for k, v in state["system"].items() if not k.startswith("model.")}
    system.update({f"model.{k}": v for k, v in load_file(str(a.student / "model.safetensors")).items()})
    state["system"], state["config"] = system, config.to_dict()
    original.atomic_save(state, a.output)
    beside(a.output).write_text(json.dumps(note, indent=1) + "\n")


def looped_system(note):
    class LoopedSystem(original.TrainingSystem):
        def __init__(self, config):
            super().__init__(config)
            looped.tie(self.model, note["plan"], note["scope"])
    return LoopedSystem


def releasing(step_function, every=25):
    """Mac の GPU のメモリが増え続けないように、ときどき返す。"""
    count = 0

    def step(*args, **kwargs):
        nonlocal count
        count += 1
        if count % every == 0:
            release("mps" if torch.backends.mps.is_available() else "cpu")
        return step_function(*args, **kwargs)
    return step


def train(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--init-from")
    p.add_argument("--resume")
    p.add_argument("--output", required=True)
    a, _ = p.parse_known_args(argv)
    if bool(a.init_from) == bool(a.resume):
        raise SystemExit("--init-from か --resume のどちらかを指定してください")
    source = beside(a.init_from) if a.init_from else beside(a.output)
    if a.init_from:
        shutil.copy(source, beside(a.output)) if source != beside(a.output) else None
    note = json.loads(source.read_text())
    if note["plan"] in looped.PLANS:        # 層を減らしただけのモデルは、元の学習のままでよい
        original.TrainingSystem = looped_system(note)
    original.optimize_step, original.accumulate_step = releasing(original.optimize_step), releasing(original.accumulate_step)
    original.main(argv)


if __name__ == "__main__":
    commands = {"start": start, "train": train}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    commands[sys.argv[1]](sys.argv[2:])
