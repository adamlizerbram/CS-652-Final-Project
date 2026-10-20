"""Average a run's saved IB gates sigmoid(G) over every call of every episode, for --gate_fixed.

Usage: python scripts/mean_gate.py JOB [--out results/fixed_gates/JOB.npz]  (JOB = a logs/eval job with full gates)
"""

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    paths = sorted((ROOT / "logs/eval" / args.job / "gates").glob("gates_task*_ep*.npz"))
    if not paths:
        raise SystemExit(f"no gates_task*_ep*.npz under logs/eval/{args.job}/gates")
    total, calls = None, 0
    for path in paths:
        gates = np.load(path)["gates"].astype(np.float64)  # (calls, H, D, D)
        total = gates.sum(axis=0) if total is None else total + gates.sum(axis=0)
        calls += len(gates)
    out = (args.out or ROOT / "results/fixed_gates" / f"{args.job}.npz").resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, gate=(total / calls).astype(np.float32), episodes=len(paths), calls=calls)
    print(f"{len(paths)} episodes, {calls} calls, gate {total.shape} -> {out}")


if __name__ == "__main__":
    main()
