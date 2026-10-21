"""Paired comparison of eval runs on shared (task, episode): success rates, exact McNemar test, gate stats.

Usage: python scripts/compare_runs.py BASE VARIANT [BASE VARIANT ...]  (job names or CSV paths in results/eval)
"""

import argparse
import csv
import statistics
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]


def load(name: str) -> dict[tuple, dict]:
    path = Path(name) if name.endswith(".csv") else ROOT / "results/eval" / f"{name}.csv"
    with open(path) as f:
        return {(int(r["task_id"]), int(r["episode"])): r for r in csv.DictReader(f)}


def gate_line(label: str, rows: list[dict]) -> str:
    if not all(r.get("gate_variation") for r in rows):
        return f"   {label:8s} no gate stats"
    v = statistics.mean(float(r["gate_variation"]) for r in rows)
    o = statistics.mean(float(r["gate_openness"]) for r in rows)
    return f"   {label:8s} V {v:.2e}  O {o:.4f}"


def compare(base_name: str, variant_name: str) -> None:
    base, variant = load(base_name), load(variant_name)
    keys = sorted(base.keys() & variant.keys())
    b = [int(base[k]["success"]) for k in keys]
    v = [int(variant[k]["success"]) for k in keys]
    base_only = sum(x and not y for x, y in zip(b, v))
    variant_only = sum(y and not x for x, y in zip(b, v))
    discordant = base_only + variant_only
    p = binomtest(variant_only, discordant).pvalue if discordant else 1.0
    n = len(keys)
    print(f"\n== {variant_name}  vs  {base_name}  ({n} paired episodes)")
    print(f"   success  base {sum(b) / n:.1%}  variant {sum(v) / n:.1%}  diff {(sum(v) - sum(b)) / n:+.1%}")
    print(f"   McNemar  base-only {base_only}, variant-only {variant_only}, exact p = {p:.3g}")
    # Episodes both solve: extra steps measure how much the variant slows the policy (e.g. lag from a frame window).
    both = [int(variant[k]["steps"]) - int(base[k]["steps"]) for i, k in enumerate(keys) if b[i] and v[i]]
    if both:
        print(f"   steps    both succeed {len(both)}, variant - base mean {statistics.mean(both):+.1f}, median {statistics.median(both):+.1f}")
    print(gate_line("base", [base[k] for k in keys]))
    print(gate_line("variant", [variant[k] for k in keys]))
    tasks = sorted({t for t, _ in keys})
    per_task = [(sum(b[i] for i, k in enumerate(keys) if k[0] == t), sum(v[i] for i, k in enumerate(keys) if k[0] == t)) for t in tasks]
    print("   per task " + "  ".join(f"{t}:{x}/{y}" for t, (x, y) in zip(tasks, per_task)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="BASE VARIANT pairs")
    args = parser.parse_args()
    if len(args.runs) % 2:
        parser.error("runs must come in BASE VARIANT pairs")
    for base, variant in zip(args.runs[::2], args.runs[1::2]):
        compare(base, variant)


if __name__ == "__main__":
    main()
