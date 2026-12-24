"""chibi-tts の層を使い回す(looped)ための部品。

chibi-tts は、同じ形のブロックを encoder 4、prosody_stack 2、acoustic_stack 5 の計11個持つ。ここでは実行する順番と回数を
変えずに、いくつかのブロックで同じ重みを共有する。重みの名前は元のモデルと同じなので、できたモデルは chibi-tts でも
karikari-tts でもそのまま動く。
"""
import dataclasses

import torch

from chibi_tts.model import ChibiTTS

STACKS = ("encoder", "prosody_stack", "acoustic_stack")
# 段ごとに、各ブロックが何番目の重みを使うか。
PLANS = {
    "full": ((0, 1, 2, 3), (0, 1), (0, 1, 2, 3, 4)),
    "loop5": ((0, 0, 1, 1), (0, 0), (0, 0, 0, 1, 1)),
    "loop5-cycle": ((0, 1, 0, 1), (0, 0), (0, 1, 0, 1, 0)),
    "loop7": ((0, 0, 1, 1), (0, 1), (0, 0, 1, 1, 2)),
    "loop3": ((0, 0, 0, 0), (0, 0), (0, 0, 0, 0, 0)),
}
# loop5、loop7 と同じ重みの数で、使い回さずに層を減らしたモデル。値は、元のどのブロックから始めるか。
SHALLOW = {"shallow5": ((1, 3), (1,), (2, 4)), "shallow7": ((1, 3), (0, 1), (1, 3, 4))}
MATRICES = ("attention.qkv.weight", "attention.out.weight", "expand.weight", "project.weight")
# matrices: 大きい4つの行列だけを共有し、正規化、バイアス、depthwise は回ごとに持つ。block: ブロックを丸ごと共有する。
SCOPES = ("matrices", "block")


def groups(plan):
    """段の名前と、同じ重みを使うブロックの番号の組。"""
    for stack, uses in zip(STACKS, PLANS[plan]):
        for shared in sorted(set(uses)):
            yield stack, [i for i, use in enumerate(uses) if use == shared]


def _owner(block, name):
    *path, last = name.split(".")
    for part in path:
        block = getattr(block, part)
    return block, last


def tie(model, plan, scope="matrices"):
    """model のブロックに重みを共有させる。値は組の先頭のブロックのものになる。"""
    if scope not in SCOPES:
        raise ValueError(f"scope is one of {SCOPES}")
    for stack, members in groups(plan):
        blocks = getattr(model, stack).blocks
        first = blocks[members[0]]
        names = MATRICES if scope == "matrices" else [name for name, _ in first.named_parameters()]
        for i in members[1:]:
            for name in names:
                owner, last = _owner(blocks[i], name)
                source, _ = _owner(first, name)
                setattr(owner, last, getattr(source, last))
    return model


def start(weights, plan, how="first"):
    """元の重みから初期値を作る。how は、組のどのブロックから始めるか(first、last、平均の mean)。

    行列だけを共有するときも、正規化などを含めてブロックごと揃える。元の別々のブロックの正規化に、共有した行列を
    組み合わせると、出発点が大きくずれるため。
    """
    weights = dict(weights)
    for stack, members in groups(plan):
        prefix = f"{stack}.blocks."
        for name in [k.removeprefix(f"{prefix}0.") for k in weights if k.startswith(f"{prefix}0.")]:
            values = [weights[f"{prefix}{i}.{name}"] for i in members]
            value = {"first": lambda: values[0], "last": lambda: values[-1], "mean": lambda: torch.stack(values).mean(0)}[how]()
            for i in members:
                weights[f"{prefix}{i}.{name}"] = value
    return weights


def shallow(model, plan):
    """model から SHALLOW のブロックだけを残したモデルと、各ブロックが元のどのブロックに当たるかの表。"""
    kept = dict(zip(STACKS, SHALLOW[plan]))
    config = dataclasses.replace(model.config, encoder_layers=len(kept["encoder"]), prosody_layers=len(kept["prosody_stack"]),
                                 acoustic_layers=len(kept["acoustic_stack"]))
    small = ChibiTTS(config)
    weights = {k: v for k, v in model.state_dict().items() if ".blocks." not in k}
    for stack, members in kept.items():
        for i, old in enumerate(members):
            for name, value in getattr(model, stack).blocks[old].state_dict().items():
                weights[f"{stack}.blocks.{i}.{name}"] = value
    small.load_state_dict(weights)
    return small, {(stack, old): (stack, i) for stack, members in kept.items() for i, old in enumerate(members)}


def ternary(w):
    """行ごとに {-a, 0, a} の3値に丸める。しきい値は絶対値の平均の0.75倍、a はそれを超えた値の平均(Ternary Weight Networks)。"""
    size = w.abs()
    kept = (size > 0.75 * size.mean(1, keepdim=True)).to(w.dtype)
    scale = (size * kept).sum(1, keepdim=True) / kept.sum(1, keepdim=True).clamp_min(1)
    return w.sign() * kept * scale


class TernaryLinear(torch.nn.Linear):
    """計算には3値に丸めた重みを使い、勾配は丸める前の重みにそのまま渡す。"""

    def forward(self, x):
        w = self.weight
        return torch.nn.functional.linear(x, w + (ternary(w) - w).detach(), self.bias)


def make_ternary(model):
    """ブロックの4つの行列だけを3値にする。重みの名前は変わらない。"""
    for name, module in model.named_modules():
        if ".blocks." in name and f"{name}.weight".endswith(MATRICES):
            module.__class__ = TernaryLinear
    return model


@torch.no_grad()
def narrow(model, share):
    """model の幅を share 倍に細くしたモデルと、残したチャンネルの番号。大きい重みがつながるチャンネルを残す。

    注意機構の各ヘッドは、位置の回転の速さが近い組を残す。
    """
    old = model.config
    c = dataclasses.replace(old, channels=round(old.channels * share), feedforward=round(old.feedforward * share))
    if c.channels % (2 * c.heads):
        raise ValueError("channels must be a multiple of twice the heads")
    state = model.state_dict()
    importance = torch.zeros(old.channels, device=next(model.parameters()).device)
    for name, w in state.items():
        if w.ndim < 2 or name.endswith("depthwise.weight"):
            continue
        for axis in (0, 1):     # out と project は出す側、それ以外は受ける側がチャンネル。両方とも幅と同じなら受ける側
            wanted = 0 if name.endswith(("attention.out.weight", "project.weight", "projection.weight", "position.weight")) else 1
            if axis == wanted and w.shape[axis] == old.channels:
                power = w.square().sum([d for d in range(w.ndim) if d != axis])
                importance += power / power.sum()
    keep = importance.topk(c.channels).indices.sort().values
    was, now = old.channels // old.heads, c.channels // c.heads
    pairs = torch.round(torch.arange(now // 2) * was / now).long()
    head = torch.stack((2 * pairs, 2 * pairs + 1), 1).flatten()
    heads = torch.cat([head + was * h for h in range(old.heads)]).to(keep.device)
    small, weights = ChibiTTS(c), {}
    for name, w in state.items():
        prefix, _, last = name.rpartition(".")
        if ".blocks." in name and prefix.endswith(("expand", "project")):
            block = prefix.rpartition(".")[0]
            inner = (state[f"{block}.expand.weight"].norm(dim=1) * state[f"{block}.project.weight"].norm(dim=0)).topk(c.feedforward).indices.sort().values
        if prefix.endswith("attention.qkv"):
            w = w[torch.cat([heads + old.channels * i for i in range(3)])]
            w = w[:, keep] if last == "weight" else w
        elif prefix.endswith("attention.out"):
            w = w[keep][:, heads] if last == "weight" else w[keep]
        elif prefix.endswith("expand"):
            w = w[inner][:, keep] if last == "weight" else w[inner]
        elif prefix.endswith("project"):
            w = w[keep][:, inner] if last == "weight" else w[keep]
        elif name in ("prosody_projection.weight", "frame_position.weight") or name.endswith("depthwise.weight"):
            w = w[keep]
        elif w.ndim >= 2 and w.shape[1] == old.channels:        # 埋め込み、出力の行列、長さの予測の入口
            w = w[:, keep]
        elif w.ndim == 1 and w.shape[0] == old.channels and not prefix.startswith(("duration", "vocoder")):
            w = w[keep]
        weights[name] = w
    small.load_state_dict(weights)
    return small, keep


def untied(model):
    """共有をほどいた state_dict。safetensors は、同じメモリを指すテンソルを保存できない。3値の行列は丸めた値にする。"""
    rounded = {f"{name}.weight" for name, module in model.named_modules() if isinstance(module, TernaryLinear)}
    return {name: (ternary(value) if name in rounded else value).detach().cpu().clone() for name, value in model.state_dict().items()}


HEADER = 14944
Q4_OTHERS = ("tokens.weight", "duration.conv1.weight", "duration.conv2.weight")     # ブロックの外で4ビットにする行列


def group(model):
    """4ビットで、倍率と最小値を共有する値の数。今のエンジンは32個ごと。幅が32で割り切れないモデルは48個ごとと見なす。"""
    return 32 if model.config.channels % 32 == 0 else 48


def size(model):
    """重複を除いたパラメータ数と、配るときの容量の見込み(バイト)。

    4ビットは値の組ごとに、3値は行ごとに、16ビットの倍率を持つ。3値は5個を1バイトに詰める。ほかは float32。
    """
    rounded = {id(module.weight) for module in model.modules() if isinstance(module, TernaryLinear)}
    parameters, total, bits = 0, float(HEADER), 4 + 32 / group(model)
    for name, p in model.named_parameters():        # 共有した重みは1回だけ出てくる
        parameters += p.numel()
        if id(p) in rounded:
            total += p.numel() / 5 + 2 * p.shape[0]
        elif name in Q4_OTHERS:
            total += p.numel() * 5 / 8
        else:
            total += p.numel() * (bits / 8 if ".blocks." in name and name.endswith(MATRICES) else 4)
    return parameters, round(total)


@torch.no_grad()
def int4(model):
    """ブロックの行列を、4ビット版と同じ粒度(組ごとに倍率と最小値)で丸めた値に置き換える。音の変化を見るため。"""
    for name, p in model.named_parameters():
        if ".blocks." in name and name.endswith(MATRICES):
            w = p.reshape(-1, group(model))
            low = w.amin(1, keepdim=True)
            step = ((w.amax(1, keepdim=True) - low) / 15).clamp_min(1e-8)
            p.copy_((((w - low) / step).round().clamp(0, 15) * step + low).reshape(p.shape))
    return model
