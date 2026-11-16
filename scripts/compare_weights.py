"""Relative weight difference ||A - B|| / ||B|| between two checkpoints, per module group. CPU only.

Usage: python scripts/compare_weights.py CKPT_A CKPT_B   (directories with *.safetensors and *--*.pt heads)
"""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open


def load(ckpt: Path) -> dict:
    out = {}
    for f in sorted(ckpt.glob("*.safetensors")):
        handle = safe_open(str(f), framework="pt")
        out.update({k: (lambda h=handle, k=k: h.get_tensor(k)) for k in handle.keys()})
    for f in sorted(ckpt.glob("*--*.pt")):
        state = torch.load(f, map_location="cpu")
        prefix = f.name.split("--")[0]
        out.update({f"{prefix}.{k.removeprefix('module.')}": (lambda v=v: v) for k, v in state.items()})
    return out


def group(key: str) -> str:
    parts = key.split(".")
    return ".".join(parts[:2]) if parts[0] == "vision_backbone" else parts[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    args = parser.parse_args()

    a, b = load(args.a), load(args.b)
    if not a or not b:
        raise SystemExit("no weights found; expected *.safetensors in both directories")
    stats = defaultdict(lambda: {"params": 0, "num": 0.0, "den": 0.0, "same": 0, "keys": 0, "only_a": 0, "only_b": 0, "shape": 0})
    for key in sorted(a.keys() | b.keys()):
        s = stats[group(key)]
        if key not in b:
            s["only_a"] += 1
            continue
        if key not in a:
            s["only_b"] += 1
            continue
        ta, tb = a[key]().float(), b[key]().float()
        if ta.shape != tb.shape:
            s["shape"] += 1
            continue
        s["keys"] += 1
        s["params"] += tb.numel()
        s["num"] += float(((ta - tb) ** 2).sum())
        s["den"] += float((tb**2).sum())
        s["same"] += bool(torch.equal(ta, tb))

    print(f"A = {args.a}\nB = {args.b}\n")
    print(f"{'group':42s} {'params':>12s} {'rel diff':>9s} {'identical':>10s} {'only A':>7s} {'only B':>7s} {'shape':>6s}")
    for name, s in sorted(stats.items()):
        rel = (s["num"] / s["den"]) ** 0.5 if s["den"] else float("nan")
        print(f"{name:42s} {s['params']:12,d} {rel:9.2e} {s['same']:>4d}/{s['keys']:<5d} {s['only_a']:7d} {s['only_b']:7d} {s['shape']:6d}")


if __name__ == "__main__":
    main()
