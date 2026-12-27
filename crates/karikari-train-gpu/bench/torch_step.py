# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "numpy"]
# ///
"""The training step of `karikari-train-gpu bench`, in the PyTorch that one would normally write.

Reads the weights and batches that the bench wrote, takes the same steps, and prints a line in the same
format. The losses must agree with those of the other engines: that is the check that all of them do the
same work. Sequences are padded, and the recurrence runs as a parallel prefix over time, because a Python
loop over the frames would be far slower.
"""

import argparse
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F

DIM = 135


def ternary(w):
    scale = w.abs().mean()
    q = scale * ((w >= 0.5 * scale).float() - (w <= -0.5 * scale).float())
    return w + (q - w).detach()


def rms_norm(x, gamma):
    return x * (x.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * gamma


def rglru(x, p, reverse):
    """`x` is [batch, time, channels], zero in the padding."""
    w_r, b_r, w_i, b_i, a_param = p
    if reverse:
        x = x.flip(1)
    a = torch.exp(-8.0 * F.softplus(a_param) * torch.sigmoid(w_r * x + b_r))
    h = torch.sqrt(1.0 - a * a + 1e-6) * torch.sigmoid(w_i * x + b_i) * x
    step = 1
    while step < x.shape[1]:
        h = h + a * F.pad(h[:, :-step], (0, 0, step, 0))
        a = a * F.pad(a[:, :-step], (0, 0, step, 0))
        step *= 2
    return h.flip(1) if reverse else h


class Model(torch.nn.Module):
    def __init__(self, flat, cfg):
        super().__init__()
        c, h, k, loops = cfg["channels"], cfg["hidden"], cfg["kernel"], cfg["loops"]
        at = 0

        def take(*shape):
            nonlocal at
            n = int(np.prod(shape))
            at += n
            return torch.nn.Parameter(torch.from_numpy(flat[at - n : at].copy()).reshape(shape))

        self.tokens, self.stress, self.voices = (take(n, c) for n in cfg["tables"])
        self.place, self.place_bias = take(c, 3), take(c)
        self.conv, self.conv_bias = take(k, c), take(c)
        self.recur = torch.nn.ParameterList([take(5, c) for _ in range(loops)])
        self.gamma, self.expand, self.project = take(c), take(h, c), take(c, h)
        self.films = torch.nn.ParameterList([take(2, c) for _ in range(loops)])
        self.out_gamma, self.head, self.head_bias = take(c), take(DIM, c), take(DIM)
        assert at == len(flat)

    def forward(self, tokens, stress, voices, place, mask):
        x = self.tokens[tokens] + self.stress[stress] + self.voices[voices][:, None]
        x = x + F.linear(place, self.place, self.place_bias)
        expand, project = ternary(self.expand), ternary(self.project)
        conv = self.conv.T[:, None]
        for i, (recur, film) in enumerate(zip(self.recur, self.films)):
            y = F.conv1d(
                (x * mask).transpose(1, 2),
                conv,
                self.conv_bias,
                padding=conv.shape[-1] // 2,
                groups=conv.shape[0],
            ).transpose(1, 2)
            y = y * mask
            y = rms_norm(y + rglru(y, recur, i % 2 == 1), self.gamma)
            y = F.linear(F.silu(F.linear(y, expand)), project)
            x = x + y * (1.0 + film[0]) + film[1]
        return F.linear(rms_norm(x, self.out_gamma), self.head, self.head_bias)


def acoustic_loss(pred, target, mask, lengths, lifter):
    d = (pred - target) * lifter
    level = d[..., :1] + d[..., 96:98]
    harmonic = 0.5 * level.square().sum(-1) + d[..., 1:96].square().sum(-1)
    level = d[..., 98:99] + d[..., 130:134]
    noise = 0.25 * level.square().sum(-1) + 0.5 * d[..., 99:130].square().sum(-1)
    f0 = d[..., 134].square()
    row = (harmonic + 1e-6).sqrt() + (noise + 1e-6).sqrt() + 5.0 * (f0 + 1e-6).sqrt()
    return ((row * mask[..., 0]).sum(1) / lengths).mean()


def make_lifter():
    def cepstrum(n):
        return [2.0] + [1.0 / (1.0 + k / 4.0) for k in range(1, n)]

    return torch.tensor(cepstrum(80) + cepstrum(17)[1:] + [1.0] * 2 + cepstrum(32) + [1.0] * 5)


def load(folder, name, size, lengths, device):
    """One batch, padded."""
    end = int(sum(lengths))

    def rows(part, dtype, width):
        flat = np.fromfile(folder / f"{name}.{part}", dtype).reshape(end, *width)
        parts = np.split(flat, np.cumsum(lengths)[:-1])
        out = np.zeros((size, max(lengths), *width), flat.dtype)
        for to, part in zip(out, parts):
            to[: len(part)] = part
        return torch.from_numpy(out)

    ids = rows("ids", "<u4", (3,)).long().to(device)
    place = rows("place", "<f4", (3,)).to(device)
    target = rows("target", "<f2", (DIM,)).float().to(device)
    lengths = torch.tensor(lengths, device=device)
    mask = (torch.arange(target.shape[1], device=device)[None] < lengths[:, None])[..., None]
    return ids[..., 0], ids[..., 1], ids[:, 0, 2], place, target, mask.float(), lengths.float()


def main():
    args = argparse.ArgumentParser()
    args.add_argument("folder", type=pathlib.Path)
    args.add_argument("--device")
    args = args.parse_args()
    meta = json.loads((args.folder / "meta.json").read_text())
    device = args.device or (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )

    def finish():
        if device != "cpu":
            getattr(torch, device).synchronize()

    flat = np.fromfile(args.folder / "params", "<f4")
    lifter = make_lifter().to(device)
    for batch in meta["batches"]:
        tokens, stress, voices, place, target, mask, lengths = load(
            args.folder, batch["name"], batch["size"], batch["lengths"], device
        )
        model = Model(flat, meta).to(device)
        opt = torch.optim.AdamW(
            model.parameters(), lr=meta["lr"], betas=(0.9, 0.99), weight_decay=0.0, fused=device != "cpu"
        )
        for step in range(meta["warmup"] + meta["steps"]):
            if step == meta["warmup"]:
                finish()
                start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = acoustic_loss(model(tokens, stress, voices, place, mask), target, mask, lengths, lifter)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        finish()
        ms = (time.perf_counter() - start) * 1e3 / meta["steps"]
        frames = sum(batch["lengths"])
        name = f"PyTorch {torch.__version__} ({device})"
        print(f"{name:<34} | {batch['size']:>5} | {frames:>7} | {ms:>8.1f} | {frames / ms:>9.0f} | {loss.item():.4f}")


main()
