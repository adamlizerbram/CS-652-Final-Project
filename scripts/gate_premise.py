"""Split StableVLA's corrupted-gate error into a fixed shift and per-call flicker (project_plan.md Step 5).

wobble ~ (V_corrupt - V_clean) / 2, paired by episode; E0 = shift^2 + wobble on the first call, where both runs see one scene.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIXED = ("defocus_blur", "jpeg_compression", "gaussian_blur", "contrast", "brightness", "saturate", "pixelate", "zoom_blur")


def load_jobs(root: Path) -> dict[str, list[dict]]:
    jobs = {}
    for path in sorted((root / "results/eval").glob("*.csv")):
        if path.name == "summary.csv":
            continue
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if r.get("gate_variation")]
        if rows:
            jobs[path.stem] = rows
    return jobs


def episode_stats(rows: list[dict]) -> dict[tuple, tuple[float, float]]:
    return {(int(r["task_id"]), int(r["episode"])): (float(r["gate_openness"]), float(r["gate_variation"])) for r in rows}


def early_variation(gate_dir: Path, calls: int) -> dict[tuple, float]:
    out = {}
    path = gate_dir / "gate_calls.jsonl"
    if path.exists():
        for line in path.open():
            rec = json.loads(line)
            v = np.asarray(rec["variation"], dtype=float)[:calls]
            if v.size:
                out[(rec["task_id"], rec["episode"])] = float(v.mean())  # a rerun's later record wins
    return out


def first_call_error(gate_dir: Path, clean_dir: Path) -> list[float]:
    errs = []
    for path in sorted(gate_dir.glob("gates_task*_ep*.npz")):
        ref = clean_dir / path.name
        if ref.exists():
            a = np.load(path)["gates"][0].astype(np.float32)
            b = np.load(ref)["gates"][0].astype(np.float32)
            errs.append(float(((a - b) ** 2).mean()))
    return errs


def paired(cur: dict, ref: dict, f) -> np.ndarray:
    return np.array([f(cur[k], ref[k]) for k in sorted(cur.keys() & ref.keys())], dtype=float)


def mean_se(x: np.ndarray) -> str:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return "n/a"
    se = x.std(ddof=1) / np.sqrt(x.size) if x.size > 1 else np.nan
    return f"{x.mean():.2e} ± {se:.1e}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--early-calls", type=int, default=5, help="calls per episode for the early-window wobble")
    parser.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8], help="EMA spans for the predicted error cut")
    args = parser.parse_args()

    jobs = load_jobs(args.root)
    groups: dict[tuple, dict[str, str]] = defaultdict(dict)
    for name, rows in jobs.items():
        r = rows[0]
        groups[(r["model"], r["suite"], r["trials"], r["tag"])][r["condition"]] = name
    if not groups:
        print("no jobs with gate stats in results/eval")

    for key, conds in sorted(groups.items()):
        print(f"\n== {' / '.join(filter(None, key))}")
        if "clean" not in conds:
            # Smoothing variants run corrupted-only; their reference is the true clean gate.
            base = groups.get((*key[:3], ""), {}).get("clean")
            if base is None:
                print("   no clean job to pair with; skipped")
                continue
            conds = {**conds, "clean": base}
            print("   clean reference: untagged baseline")
        logs = args.root / "logs/eval"
        clean = conds["clean"]
        ref = episode_stats(jobs[clean])
        ref_early = early_variation(logs / clean / "gates", args.early_calls)
        v_clean = np.array([v for _, v in ref.values()])
        print(f"   clean: {len(ref)} episodes, V {mean_se(v_clean)}, O {mean_se(np.array([o for o, _ in ref.values()]))}")
        if not v_clean.any():
            print("   constant gate (V = 0); skipped")
            continue

        for cond, name in sorted(conds.items()):
            if cond == "clean":
                continue
            cur = episode_stats(jobs[name])
            dv = paired(cur, ref, lambda c, r: c[1] - r[1])
            ratio = paired(cur, ref, lambda c, r: c[1] / r[1])
            do = paired(cur, ref, lambda c, r: c[0] - r[0])
            dv_early = paired(early_variation(logs / name / "gates", args.early_calls), ref_early, lambda c, r: c - r)
            e0 = np.array(first_call_error(logs / name / "gates", logs / clean / "gates"))

            kind = "fixed" if cond.startswith(FIXED) else "resampled"
            print(f"\n   {cond} ({kind}), {dv.size} paired episodes")
            print(f"     V ratio corrupt/clean  median {np.nanmedian(ratio):.2f}  (IQR {np.nanpercentile(ratio, 25):.2f}-{np.nanpercentile(ratio, 75):.2f})")
            print(f"     dO openness shift      {mean_se(do)}")
            print(f"     wobble, all calls      {mean_se(dv / 2)}")
            print(f"     wobble, first {args.early_calls} calls  {mean_se(dv_early / 2)}  ({dv_early.size} episodes)")
            if e0.size == 0:
                print("     E0 first-call error   n/a (no matching gates_task*_ep*.npz in both jobs)")
                continue
            wobble = max(np.nanmean(dv) / 2, 0.0)
            frac = min(wobble / e0.mean(), 1.0)
            cuts = "  ".join(f"k={k}: {frac * (1 - 1 / k):.0%}" for k in args.ks)
            print(f"     E0 first-call error    {mean_se(e0)}  ({e0.size} episodes; {e0.mean() / v_clean.mean():.1f}x clean V)")
            print(f"     shift^2 ~ {max(e0.mean() - wobble, 0):.2e}   removable share wobble/E0 <= {frac:.0%}")
            print(f"     max gate-error cut by EMA  {cuts}")


if __name__ == "__main__":
    main()
