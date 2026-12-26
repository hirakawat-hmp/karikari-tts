#!/usr/bin/env python3
"""版を交互に動かして速さを比べる。

  compare.py [--rounds 5] [--threshold 10] old='コマンド' new='コマンド' [ほかの名前='コマンド' ...]

各コマンドは、最後の行に "best_s" を含む JSON を出し、照合に落ちたら 0 以外で終了する。
old と new があれば合否も出す。合格は、new が全部の回で old より速く、短縮の中央値が threshold % 以上のとき。
終了コードは、合格か比較だけなら 0、不合格なら 1、コマンドの失敗なら 2。
"""
import argparse
import json
import platform
import statistics
import subprocess
import sys
import time


def cpu():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True) \
        if sys.platform == "darwin" else None
    return (r.stdout.strip() if r else "") or platform.processor() or "不明"


def run(name, command):
    r = subprocess.run(command, shell=True, capture_output=True, text=True)
    if r.returncode:
        print(f"{name} が失敗しました(終了コード {r.returncode})\n{r.stdout}{r.stderr}", file=sys.stderr)
        sys.exit(2)
    try:
        return float(json.loads(r.stdout.strip().splitlines()[-1])["best_s"])
    except (IndexError, KeyError, TypeError, ValueError):
        print(f"{name} の最後の行に best_s を含む JSON がありません\n{r.stdout}", file=sys.stderr)
        sys.exit(2)


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--rounds", type=int, default=5)
p.add_argument("--threshold", type=float, default=10)
p.add_argument("versions", nargs="+", metavar="名前=コマンド")
a = p.parse_args()
if a.rounds < 2:
    p.error("--rounds は 2 以上にします")
versions = {}
for v in a.versions:
    name, eq, command = v.partition("=")
    if not eq or not command or name in versions:
        p.error(f"名前=コマンド の形で、名前を重ねずに指定します: {v}")
    versions[name] = command

times = {name: [] for name in versions}
for i in range(a.rounds):
    # 後に動く版だけが熱や負荷の影響を受けないよう、1回ごとに順番を逆にする。
    order = list(versions) if i % 2 == 0 else list(reversed(versions))
    for name in order:
        times[name].append(run(name, versions[name]))

print(f"{time.strftime('%Y-%m-%d %H:%M %z')} / {cpu()} / {platform.system()} {platform.machine()} / {a.rounds} 回")
print("| 版 | 最短 (秒) | 中央値 | 最長 | ぶれ |\n|---|---|---|---|---|")
for name, t in times.items():
    print(f"| {name} | {min(t):.5g} | {statistics.median(t):.5g} | {max(t):.5g} | {(max(t) / min(t) - 1) * 100:.1f}% |")
if "old" in times and "new" in times:
    cuts = [(1 - n / o) * 100 for o, n in zip(times["old"], times["new"])]
    ok = min(cuts) > 0 and statistics.median(cuts) >= a.threshold
    print(f"\n短縮: 中央値 {statistics.median(cuts):.1f}%、範囲 {min(cuts):.1f}〜{max(cuts):.1f}%、"
          f"基準 {a.threshold:g}% → {'合格' if ok else '不合格'}")
    sys.exit(0 if ok else 1)
