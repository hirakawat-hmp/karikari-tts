"""今の chibi-tts を先生役にして、層を使い回すモデルを学習する。録音は使わず、読みとアクセントの列だけで回せる。

    python distill.py --teacher base/model --ids ids.jsonl --output runs/shallow5 --plan shallow5 --steps 30000

生徒の実行回数は先生と同じなので、11個のブロックの出力を1つずつ先生に近づける。声の波形を作る部分は、スペクトルの包絡を
直接比べる。波形の生成も敵対的学習もしないので、1ステップが軽い。仕上げは finetune.py で行う。
"""
import argparse
import copy
import json
import math
from pathlib import Path
import random
import time

import torch

from chibi_tts.infer import load
from chibi_tts.train import atomic_save, default_device

import looped

DECIBEL = 20 / math.log(10)


def read_ids(path, split):
    return [row for row in map(json.loads, Path(path).open(encoding="utf-8")) if row["split"] == split]


def batches(rows, voices, tokens, seed):
    """長さの近い文を集めたバッチを、終わりなく返す。声は文ごとに無作為に選ぶ。"""
    rng = random.Random(seed)
    while True:
        order = sorted(rows, key=lambda r: len(r["tokens"]) + rng.uniform(-4, 4))
        parts, part = [], []
        for row in order:
            if part and (len(part) + 1) * max(len(row["tokens"]), len(part[-1]["tokens"])) > tokens:
                parts.append(part)
                part = []
            part.append(row)
        parts.append(part)
        rng.shuffle(parts)
        for part in parts:
            yield collate(part, [rng.randrange(voices) for _ in part])


def collate(rows, voices):
    size = max(len(r["tokens"]) for r in rows)

    def pad(key):
        return torch.tensor([r[key] + [0] * (size - len(r[key])) for r in rows])
    return {"tokens": pad("tokens"), "stress": pad("stress"), "voices": torch.tensor(voices),
            "lengths": torch.tensor([len(r["tokens"]) for r in rows])}


def forward(model, batch, durations=None, prosody=None):
    """途中の値をすべて返す。durations と prosody を渡すと、その長さと高さで続きを計算する。"""
    traces, hooks = {}, []
    for stack in looped.STACKS:
        for i, block in enumerate(getattr(model, stack).blocks):
            hooks.append(block.register_forward_hook(lambda _, __, y, key=(stack, i): traces.__setitem__(key, y)))
    try:
        hidden, mask = model.encode(batch["tokens"], batch["stress"], batch["lengths"], batch["voices"])
        duration = model.duration(hidden, mask)
        if durations is None:
            durations = model.predict_durations(hidden, mask, batch["tokens"])
        frames, frame_mask, lengths = model.expand(hidden, durations, mask, batch["voices"])
        melody, predicted = model.predict_prosody(frames, frame_mask)
        condition = model.hard_prosody(predicted if prosody is None else prosody)
        acoustic = model.decode(melody, condition, frame_mask)
    finally:
        for hook in hooks:
            hook.remove()
    return {"traces": traces, "mask": mask, "duration": duration, "durations": durations, "frame_mask": frame_mask,
            "lengths": lengths, "prosody": predicted, "acoustic": acoustic,
            "envelopes": envelopes(model.vocoder, acoustic)}


def envelopes(vocoder, acoustic):
    """倍音と雑音のケプストラム。差の二乗和が、対数振幅の差の二乗平均に等しくなるように重みを付ける(Parseval)。

    倍音は位相の差も同じように足す。振幅は causal と anti の和、位相は差で決まるので、和だけを合わせると位相が決まらず、
    音色が先生から離れたまま縮まなくなる。雑音の位相は聞こえ方に関わらないので見ない。
    """
    c = vocoder.config
    h, n = vocoder.harmonic(acoustic), vocoder.noise(acoustic)
    causal = h[..., :c.cep_causal] * vocoder.causal_lifter
    anti = h[..., c.cep_causal:c.cep_causal + c.cep_anti] * vocoder.anti_lifter
    both = torch.cat((causal[..., :1], causal[..., 1:c.cep_anti + 1] + anti, causal[..., c.cep_anti + 1:]), -1)
    phase = torch.cat((causal[..., 1:c.cep_anti + 1] - anti, causal[..., c.cep_anti + 1:]), -1)
    noise = n[..., :c.noise_cep] * vocoder.noise_lifter
    result = []
    for cepstrum, gains, odd in ((both, h[..., c.cep_causal + c.cep_anti:], [phase]), (noise, n[..., c.noise_cep:], [])):
        level = (cepstrum[..., :1] + gains) / math.sqrt(gains.shape[-1])
        result.append(torch.cat((level, *(x * math.sqrt(0.5) for x in (cepstrum[..., 1:], *odd))), -1))
    return result


def mean_over(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


def soft_cross_entropy(logit, target):
    return torch.nn.functional.binary_cross_entropy_with_logits(logit, target.sigmoid(), reduction="none")


def losses(student, teacher, pairs=None, match="all", bridges=None):
    """pairs は、先生のブロックと、それに近づける生徒のブロックの対応。なければ同じ番号どうし。
    match は、途中の層の出力も近づけるか。all はすべて、last は各段の最後の層だけ、none は近づけない。
    bridges は、幅の違う生徒の出力を先生の幅に直す学習用の行列。できたモデルには残さない。"""
    mask, frames = teacher["mask"], teacher["frame_mask"]
    terms = {}
    distances = []
    pairs = pairs or {key: key for key in teacher["traces"]}
    final = {stack: max(i for s, i in pairs if s == stack) for stack in looped.STACKS}
    for key, target in teacher["traces"].items():
        if key not in pairs or match == "none" or match == "last" and key[1] != final[key[0]]:
            continue
        stack, own = key[0], student["traces"][pairs[key]]
        if bridges is not None:
            own = bridges["_".join(map(str, pairs[key]))](own)
        m = mask if stack == "encoder" else frames
        centre = (target * m[..., None]).sum((0, 1)) / m.sum()
        spread = mean_over((target - centre).square().mean(-1), m)
        distances.append(mean_over((own - target).square().mean(-1), m) / spread)
    if distances:
        terms["layers"] = torch.stack(distances).mean()
    # 1列目は長さの対数、2列目は間を入れるかどうか。2列目は値が大きいので、そのまま引き算すると長さの学習が埋もれる。
    terms["duration"] = 5 * mean_over((student["duration"][..., 0] - teacher["duration"][..., 0]).abs(), mask)
    terms["pause"] = mean_over(soft_cross_entropy(student["duration"][..., 1], teacher["duration"][..., 1]), mask)
    (sp, tp) = student["prosody"], teacher["prosody"]
    voiced = frames * (tp[..., 1] > 0)
    terms["pitch"] = 5 * mean_over((sp[..., 0] - tp[..., 0]).abs(), voiced)
    terms["voicing"] = 0.5 * mean_over(soft_cross_entropy(sp[..., 1], tp[..., 1]), frames)
    terms["energy"] = mean_over((sp[..., 2] - tp[..., 2]).abs(), frames)
    for name, s, t in zip(("harmonic", "noise"), student["envelopes"], teacher["envelopes"]):
        terms[name] = mean_over(((s - t).square().sum(-1) + 1e-6).sqrt(), frames)
    return sum(terms.values()), terms


def bridge(pairs, keep, channels):
    """生徒の幅から先生の幅への行列。最初は、残したチャンネルをそのまま元の位置に戻す。"""
    layers = torch.nn.ModuleDict()
    for stack, i in pairs.values():
        layer = layers[f"{stack}_{i}"] = torch.nn.Linear(len(keep), channels)
        layer.weight.data.zero_()[keep.cpu(), torch.arange(len(keep))] = 1
        layer.bias.data.zero_()
    return layers


def release(device):
    """文の長さが毎回違うと、Mac の GPU は使い終えたメモリを抱え込んで増え続ける。それを返す。"""
    if str(device).startswith("mps"):
        torch.mps.empty_cache()


def write(folder, student, teacher_folder, note):
    from safetensors.torch import save_file
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_file(looped.untied(student), str(folder / "model.safetensors"))
    card = json.loads((Path(teacher_folder) / "config.json").read_text(encoding="utf-8"))
    card.update(student.config.to_dict())
    (folder / "config.json").write_text(json.dumps(card, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (folder / "looped.json").write_text(json.dumps(note, indent=1) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", type=Path, required=True, help="先生役の model.safetensors と config.json があるフォルダ")
    p.add_argument("--ids", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plan", choices=[*looped.PLANS, *looped.SHALLOW], default="loop5")
    p.add_argument("--scope", choices=looped.SCOPES, default="matrices")
    p.add_argument("--start", choices=("first", "last", "mean"), default="first")
    p.add_argument("--match", choices=("all", "last", "none"), default="all",
                   help="途中の層の出力も先生に近づけるか。すべての層、各段の最後の層だけ、近づけない")
    p.add_argument("--init", type=Path, help="先生ではなく、学習済みの生徒(同じ --plan の shallow)のフォルダから始める")
    p.add_argument("--weights", choices=("float", "ternary"), default="float", help="ternary は、ブロックの行列を3値(1.58ビット)に丸めながら学習する")
    p.add_argument("--width", type=float, default=1.0, help="生徒の幅を、この倍率に細くする")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--tokens", type=int, default=800, help="1ステップの音素の数(詰め物を含む)")
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--seconds", type=float, default=math.inf, help="この時間で止める。学習率は時間に合わせて下がる")
    p.add_argument("--save-every", type=int, default=250, help="途中の状態とモデルを残す間隔。同じコマンドで続きから始まる")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default=default_device())
    a = p.parse_args(argv)
    torch.manual_seed(a.seed)
    teacher = load(a.teacher, a.device).requires_grad_(False)
    pairs, bridges = None, None
    if a.plan not in looped.SHALLOW and (a.init or a.weights != "float" or a.width != 1):
        p.error("--init、--weights、--width は shallow のときだけ使えます")
    if a.plan in looped.SHALLOW:
        student, pairs = looped.shallow(teacher, a.plan)
        if a.init:
            student.load_state_dict(load(a.init, "cpu").state_dict())
        if a.width != 1:
            student, keep = looped.narrow(student, a.width)
            bridges = bridge(pairs, keep, teacher.config.channels).to(a.device)
        if a.weights == "ternary":
            looped.make_ternary(student)
        student = student.to(a.device).eval()
    else:
        student = copy.deepcopy(teacher)
        student.load_state_dict(looped.start(teacher.state_dict(), a.plan, a.start))
        looped.tie(student.requires_grad_(True), a.plan, a.scope)
    parameters, estimate = looped.size(student)
    note = {"plan": a.plan, "scope": a.scope, "start": a.start, "match": a.match, "weights": a.weights, "width": a.width,
            "init": a.init and a.init.name, "parameters": parameters, "bytes_estimate": estimate}
    print(json.dumps(note), flush=True)
    trained = [*student.parameters(), *(bridges.parameters() if bridges else ())]
    optimizer = torch.optim.AdamW(trained, lr=a.learning_rate, betas=(0.9, 0.99), weight_decay=0.0)
    source = batches(read_ids(a.ids, "train"), len(teacher.config.voices), a.tokens, a.seed)
    a.output.mkdir(parents=True, exist_ok=True)
    began, step, window, saved = time.monotonic(), 0, {}, a.output / "state.pt"
    settings = {k: str(v) for k, v in vars(a).items() if k not in ("output", "device", "save_every")}
    if saved.exists():
        state = torch.load(saved, map_location=a.device, weights_only=True)
        if state["settings"] != settings:
            raise SystemExit(f"{saved} は別の設定の学習です。--output を変えてください")
        student.load_state_dict(state["student"])
        if bridges:
            bridges.load_state_dict(state["bridges"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        began -= state["seconds"]
        for _ in range(step):
            next(source)
        print(f"{step} ステップから再開", flush=True)
    while True:
        done = max(step / a.steps, (time.monotonic() - began) / a.seconds)
        if done >= 1:
            break
        for group in optimizer.param_groups:
            group["lr"] = a.learning_rate * min(1, (step + 1) / 100) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * done)))
        batch = {k: v.to(a.device) for k, v in next(source).items()}
        with torch.no_grad():
            target = forward(teacher, batch)
        loss, terms = losses(forward(student, batch, target["durations"], target["prosody"]), target, pairs, a.match, bridges)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trained, 1.0, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        for key, value in terms.items():
            window.setdefault(key, []).append(value.detach())
        if step % 50 == 0:
            record = {k: round(float(torch.stack(v).mean()), 4) for k, v in window.items()}
            print(json.dumps({"step": step, "seconds": round(time.monotonic() - began, 1), **record}), flush=True)
            window = {}
        if step % 100 == 0:
            release(a.device)
        if step % a.save_every == 0:
            atomic_save({"settings": settings, "step": step, "seconds": time.monotonic() - began, "student": student.state_dict(),
                         "bridges": bridges.state_dict() if bridges else {},
                         "optimizer": optimizer.state_dict()}, saved)
            write(a.output, student, a.teacher, {**note, "steps": step, "seconds": round(time.monotonic() - began, 1)})
    write(a.output, student, a.teacher, {**note, "steps": step, "seconds": round(time.monotonic() - began, 1)})


if __name__ == "__main__":
    main()
