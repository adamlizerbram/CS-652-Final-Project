"""Write-up figures from results/eval CSVs, results/gate_premise_results.txt, and (on VERNE) logs/eval gate logs.

Usage: python scripts/make_figures.py [--out figures]
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, BORDER = "#1f2328", "#59636e", "#d0d7de"
BASELINE, CLEAN = "#52514e", "#898781"
# Fixed order and color per config, so a config looks the same in every figure (palette validated in this order).
CONFIGS = {
    "": ("baseline", BASELINE),
    "gema-k4": ("gate: EMA k=4", "#008300"),
    "gate-fixed": ("gate: fixed", "#6250d6"),
    "fema-k4": ("feature: EMA k=4", "#e87ba4"),
    "pix-k4-s8": ("pixel: temporal mean k=4, stride 8", "#eda100"),
    "pix-k2": ("pixel: temporal mean k=2", "#2a78d6"),
    "pix-k4": ("pixel: temporal mean k=4", "#eb6834"),
    "pix-med3": ("pixel: temporal median k=3", "#1baf7a"),
    "pix-smed3": ("pixel: spatial median 3×3", "#8a5a44"),
}
PANELS = [("spatial", "clean"), ("spatial", "impulse_noise-s5"), ("spatial", "defocus_blur-s5"),
          ("long", "clean"), ("long", "impulse_noise-s5")]
COND_LABELS = {"clean": "clean", "impulse_noise-s5": "impulse noise s5", "defocus_blur-s5": "defocus blur s5"}
BROKE, FIXED = "#e34948", "#2a78d6"
SHIFT, WOBBLE = "#2a78d6", "#eb6834"


def style(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BORDER)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8, length=0)
    ax.grid(axis=grid_axis, color=BORDER, linewidth=0.5)
    ax.set_axisbelow(True)


def title(ax, suite, cond):
    ax.set_title(f"{suite.capitalize()} · {COND_LABELS.get(cond, cond)}", fontsize=9, color=INK, loc="left")


def load_runs(root: Path) -> dict[tuple, list[dict]]:
    runs = {}
    for path in sorted((root / "results/eval").glob("*.csv")):
        if path.name == "summary.csv":
            continue
        with open(path) as f:
            rows = list(csv.DictReader(f))
        r = rows[0] if rows else {}
        if r.get("model") != "stablevla" or r.get("trials") != "20":
            continue
        if r["tag"] not in CONFIGS:
            print(f"skip {path.name}: tag {r['tag']!r} has no entry in CONFIGS")
            continue
        runs[(r["suite"], r["condition"], r["tag"])] = rows
    return runs


def panel_tags(runs, suite, cond) -> list[str]:
    return [t for t in CONFIGS if (suite, cond, t) in runs]


def panels_with_variants(runs) -> list[tuple]:
    return [(s, c) for s, c in PANELS if len(panel_tags(runs, s, c)) >= 2]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return center - half, center + half


def success_rates(runs, out: Path):
    panels = panels_with_variants(runs)
    if not panels:
        return None
    rows = max(len(panel_tags(runs, *p)) for p in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 0.42 * rows + 1.1), squeeze=False)
    for ax, (suite, cond) in zip(axes[0], panels):
        tags = panel_tags(runs, suite, cond)
        for y, tag in enumerate(tags):
            s = [int(r["success"]) for r in runs[(suite, cond, tag)]]
            k, n = sum(s), len(s)
            lo, hi = wilson(k, n)
            ax.barh(y, 100 * k / n, height=0.6, color=CONFIGS[tag][1])
            ax.plot([100 * lo, 100 * hi], [y, y], color=INK, linewidth=1)
            ax.text(min(100 * hi + 2, 101), y, f"{100 * k / n:.1f}", va="center", fontsize=7.5, color=INK)
        base = runs[(suite, cond, "")]
        ax.axvline(100 * sum(int(r["success"]) for r in base) / len(base), color=MUTED, linewidth=0.75, zorder=0)
        ax.set_yticks(range(len(tags)), [CONFIGS[t][0] for t in tags])
        ax.set_ylim(rows - 0.5, -0.5)
        ax.set_xlim(0, 110)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("success rate (%), 95% CI", fontsize=8, color=MUTED)
        style(ax)
        title(ax, suite, cond)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    return out


def paired_outcomes(runs, out: Path):
    pairs = []
    for suite, cond in PANELS:
        if (suite, cond, "") not in runs:
            continue
        base = {(r["task_id"], r["episode"]): int(r["success"]) for r in runs[(suite, cond, "")]}
        for tag in panel_tags(runs, suite, cond)[1:]:
            var = {(r["task_id"], r["episode"]): int(r["success"]) for r in runs[(suite, cond, tag)]}
            keys = base.keys() & var.keys()
            broke = sum(base[k] and not var[k] for k in keys)
            fixed = sum(var[k] and not base[k] for k in keys)
            p = binomtest(fixed, broke + fixed).pvalue if broke + fixed else 1.0
            pairs.append((f"{suite.capitalize()} · {COND_LABELS.get(cond, cond)} · {CONFIGS[tag][0]}", broke, fixed, p))
    if not pairs:
        return None
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(pairs) + 1.2))
    lim = max(max(b, f) for _, b, f, _ in pairs) * 1.25
    for y, (_, broke, fixed, p) in enumerate(pairs):
        ax.barh(y, -broke, height=0.6, color=BROKE, edgecolor="white", linewidth=1)
        ax.barh(y, fixed, height=0.6, color=FIXED, edgecolor="white", linewidth=1)
        ax.text(-broke - lim * 0.02, y, str(broke), ha="right", va="center", fontsize=7.5, color=INK)
        ax.text(fixed + lim * 0.02, y, str(fixed), ha="left", va="center", fontsize=7.5, color=INK)
        ax.text(lim * 1.05, y, f"p = {p:.2g}", ha="left", va="center", fontsize=7.5, color=MUTED)
    ax.axvline(0, color=MUTED, linewidth=0.75)
    ax.set_yticks(range(len(pairs)), [label for label, *_ in pairs])
    ax.set_ylim(len(pairs) - 0.5, -0.5)
    ax.set_xlim(-lim, lim)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{abs(x):.0f}"))
    ax.set_xlabel("discordant episodes (paired with the baseline)", fontsize=8, color=MUTED)
    fig.legend(handles=[Patch(color=BROKE, label="only baseline succeeds"), Patch(color=FIXED, label="only variant succeeds")],
               loc="upper right", ncol=2, frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(out, dpi=200)
    return out


def success_by_step(runs, out: Path):
    panels = panels_with_variants(runs)
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 2.8), squeeze=False)
    for ax, (suite, cond) in zip(axes[0], panels):
        for tag in panel_tags(runs, suite, cond):
            rows = runs[(suite, cond, tag)]
            done = np.sort([int(r["steps"]) for r in rows if r["success"] == "1"])
            limit = max(int(r["steps"]) for r in rows)
            t = np.arange(limit + 1)
            ax.step(t, 100 * np.searchsorted(done, t, side="right") / len(rows), where="post",
                    color=CONFIGS[tag][1], linewidth=2 if tag else 2.5, label=CONFIGS[tag][0])
        ax.set_ylim(0, 100)
        ax.set_xlabel("env steps", fontsize=8, color=MUTED)
        ax.set_ylabel("episodes succeeded (%)", fontsize=8, color=MUTED)
        style(ax, "y")
        title(ax, suite, cond)
    handles = {h.get_label(): h for ax in axes[0] for h in ax.get_lines()}
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(len(handles), 4), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06 * math.ceil(len(handles) / 4) + 0.04, 1, 1))
    fig.savefig(out, dpi=200)
    return out


def parse_gate_premise(path: Path, min_episodes: int = 100) -> list[dict]:
    rows, block, rec = [], None, {}
    for line in path.read_text().splitlines():
        if line.startswith("== "):
            m = re.match(r"== stablevla / (\w+) / 20(?: / (\S+))?$", line)
            block = {"suite": m[1], "tag": m[2] or ""} if m else None
        elif block is None:
            continue
        elif m := re.match(r"   (\S+) \((?:fixed|resampled)\), \d+ paired", line):
            rec = {**block, "condition": m[1]}
        elif m := re.match(r"\s+wobble, all calls\s+(\S+)", line):
            rec["wobble"] = max(float(m[1]), 0.0)
        elif m := re.match(r"\s+E0 first-call error\s+(\S+) .*\((\d+) episodes", line):
            rec["e0"], rec["n"] = float(m[1]), int(m[2])
            if rec["n"] >= min_episodes:
                rows.append(rec)
    return rows


def gate_error_split(path: Path, out: Path):
    if not path.exists():
        return None
    order = {t: i for i, t in enumerate(CONFIGS)}
    rows = sorted((r for r in parse_gate_premise(path) if r["tag"] in CONFIGS),
                  key=lambda r: (r["suite"], r["tag"] != "", r["condition"], order[r["tag"]]))
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(rows) + 1.2))
    for y, r in enumerate(rows):
        shift = max(r["e0"] - r["wobble"], 0.0)
        ax.barh(y, 100 * shift, height=0.6, color=SHIFT, edgecolor="white", linewidth=1)
        ax.barh(y, 100 * r["wobble"], left=100 * shift, height=0.6, color=WOBBLE, edgecolor="white", linewidth=1)
        ax.text(100 * r["e0"] + 0.03, y, f"{100 * r['e0']:.2f}", va="center", fontsize=7.5, color=INK)
    labels = [f"{r['suite'].capitalize()} · {COND_LABELS.get(r['condition'], r['condition'])} · {CONFIGS[r['tag']][0]}"
              for r in rows]
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel("first-call gate error E0 (×10⁻²) = fixed shift² + flicker", fontsize=8, color=MUTED)
    fig.legend(handles=[Patch(color=SHIFT, label="fixed shift² (not removable by averaging)"), Patch(color=WOBBLE, label="flicker (removable)")],
               loc="upper right", ncol=2, frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(out, dpi=200)
    return out


def per_call_variation(jsonl: Path, min_episodes: int = 20) -> tuple[np.ndarray, np.ndarray]:
    episodes = {}
    for line in jsonl.open():
        rec = json.loads(line)
        if rec["variation"]:
            episodes[(rec["task_id"], rec["episode"])] = np.asarray(rec["variation"]).mean(axis=1)  # a rerun's later record wins
    width = max(len(v) for v in episodes.values())
    mat = np.full((len(episodes), width), np.nan)
    for i, v in enumerate(episodes.values()):
        mat[i, : len(v)] = v
    count = np.isfinite(mat).sum(axis=0)
    keep = count >= min_episodes
    return np.nanmean(mat[:, keep], axis=0), np.nanstd(mat[:, keep], axis=0) / np.sqrt(count[keep])


def gate_flicker(root: Path, out: Path):
    def jsonl(cond, tag):
        name = "_".join(filter(None, ["stablevla", "spatial", cond, "n20", tag]))
        path = root / "logs/eval" / name / "gates/gate_calls.jsonl"
        return path if path.exists() else None

    left = [(label, color, jsonl(cond, "")) for label, color, cond in
            [("clean", CLEAN, "clean"), ("impulse noise s5", BASELINE, "impulse_noise-s5"),
             ("defocus blur s5", "#6250d6", "defocus_blur-s5")]]
    right = [(CONFIGS[t][0], CONFIGS[t][1], jsonl("impulse_noise-s5", t)) for t in CONFIGS if t != "gate-fixed"]
    left, right = [x for x in left if x[2]], [x for x in right if x[2]]
    if not left and not right:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9), sharey=True)
    for ax, series, name in zip(axes, (left, right), ("Spatial · baselines", "Spatial · impulse noise s5")):
        for label, color, path in series:
            mean, se = per_call_variation(path)
            x = np.arange(2, len(mean) + 2)
            ax.plot(x, mean, color=color, linewidth=2, label=label)
            ax.fill_between(x, mean - se, mean + se, color=color, alpha=0.2, linewidth=0)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 3)))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}"))
        ax.set_xlabel("model call", fontsize=8, color=MUTED)
        ax.set_title(name, fontsize=9, color=INK, loc="left")
        ax.legend(frameon=False, fontsize=7)
        style(ax, "y")
    axes[0].set_ylabel("gate change from previous call V", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.root)
    figures = {
        "success_rates.png": lambda p: success_rates(runs, p),
        "paired_outcomes.png": lambda p: paired_outcomes(runs, p),
        "success_by_step.png": lambda p: success_by_step(runs, p),
        "gate_error_split.png": lambda p: gate_error_split(args.root / "results/gate_premise_results.txt", p),
        "gate_flicker.png": lambda p: gate_flicker(args.root, p),
    }
    for name, make in figures.items():
        written = make(args.out / name)
        print(f"wrote   {written}" if written else f"skipped {name}: no input data here (gate_flicker needs logs/eval)")
        plt.close("all")


if __name__ == "__main__":
    main()
