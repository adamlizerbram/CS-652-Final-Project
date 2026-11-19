"""Write-up figures from results/eval CSVs, results/probe CSVs and results/gate_premise_results.txt.

Usage: python scripts/make_figures.py [--out figures]
"""

import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, BORDER = "#1f2328", "#59636e", "#d0d7de"
CLEAN = "#111111"
# Configs shown in the figures, one per technique; a config keeps its color in every figure.
CONFIGS = {
    "": ("baseline", "#2563eb"),
    "gema-k4": ("gate: EMA k=4", "#ec4899"),
    "gate-fixed": ("gate: fixed", "#9333ea"),
    "pix-med3": ("pixel: temporal median k=3", "#16a34a"),
    "pix-smed3": ("pixel: spatial median 3×3", "#dc2626"),
    "pix-gblur2": ("pixel: Gaussian blur σ=2", "#ea580c"),
}
# Every technique tried, by where it averages; only all_techniques shows all of them.
GROUPS = {
    "gate": ("#9333ea", {"gema-k4": "gate: EMA k=4", "gate-fixed": "gate: fixed", "ib-off": "gate: IB branch off"}),
    "projector features": ("#f59e0b", {"fema-k4": "feature: EMA k=4"}),
    "pixels, over time": ("#16a34a", {"pix-k2": "pixel: temporal mean k=2", "pix-k4": "pixel: temporal mean k=4",
                                     "pix-k4-s8": "pixel: temporal mean k=4, stride 8", "pix-med3": "pixel: temporal median k=3"}),
    "pixels, single frame": ("#dc2626", {"pix-smed3": "pixel: spatial median 3×3", "pix-gblur2": "pixel: Gaussian blur σ=2"}),
}
LABELS = {"": "baseline", **{t: label for _, tags in GROUPS.values() for t, label in tags.items()}}
GRID = [[("spatial", "clean"), ("long", "clean")],
        [("spatial", "impulse_noise-s5"), ("long", "impulse_noise-s5")],
        [("spatial", "gaussian_noise-s5"), ("spatial", "defocus_blur-s5")]]
COND_LABELS = {"clean": "clean", "impulse_noise-s5": "impulse noise s5", "gaussian_noise-s5": "gaussian noise s5",
               "defocus_blur-s5": "defocus blur s5"}
MODEL_LABELS = {"stablevla": "StableVLA", "vla-adapter-pro": "VLA-Adapter Pro"}
PROBE_STAGES = {"encoder": "encoders", "projector": "projector", "llm": "LLM states", "action": "actions"}
# (label, color, linestyle, filled marker); IB-off shares StableVLA's hue, told apart by dashes and hollow markers.
PROBE_MODELS = {
    "vla-adapter-pro": ("VLA-Adapter Pro", "#a16207", "-", True),
    "stablevla": ("StableVLA", "#2563eb", "-", True),
    "stablevla-ib-off": ("StableVLA, IB branch off", "#2563eb", "--", False),
}
BROKE, FIXED = "#dc2626", "#2563eb"
SHIFT, WOBBLE = "#2563eb", "#dc2626"


def style(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BORDER)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8, length=0)
    ax.grid(axis=grid_axis, color=BORDER, linewidth=0.5)
    ax.set_axisbelow(True)


def title(ax, suite, cond, size=9):
    ax.set_title(f"{suite.capitalize()} · {COND_LABELS.get(cond, cond)}", fontsize=size, color=INK, loc="left")


def load_runs(root: Path, model: str = "stablevla") -> dict[tuple, list[dict]]:
    runs, n50 = {}, {}
    for path in sorted((root / "results/eval").glob("*.csv")):
        if path.name == "summary.csv":
            continue
        with open(path) as f:
            rows = list(csv.DictReader(f))
        r = rows[0] if rows else {}
        if r.get("model") != model:
            continue
        if r["trials"] == "50" and not r["tag"]:
            # Deterministic eval: n50 episodes 0-19 per task are the paired n20 clean baseline.
            n50[(r["suite"], r["condition"], "")] = [x for x in rows if int(x["episode"]) < 20]
        elif r["trials"] == "20" and r["tag"] in LABELS:
            runs[(r["suite"], r["condition"], r["tag"])] = rows
    return {**n50, **runs}


def outcomes(rows) -> dict[tuple, int]:
    return {(r["task_id"], r["episode"]): int(r["success"]) for r in rows}


def rate(rows) -> float:
    return 100 * sum(int(r["success"]) for r in rows) / len(rows)


def panel_tags(runs, suite, cond) -> list[str]:
    return [t for t in CONFIGS if (suite, cond, t) in runs]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return center - half, center + half


def paired_outcomes(model_runs, out: Path):
    pairs = []
    for model, runs in model_runs.items():
        for suite, cond in [p for row in GRID for p in row if p[1] != "clean"]:
            if (suite, cond, "") not in runs:
                continue
            base, best = outcomes(runs[(suite, cond, "")]), None
            for tag in panel_tags(runs, suite, cond)[1:]:
                var = outcomes(runs[(suite, cond, tag)])
                keys = base.keys() & var.keys()
                broke = sum(base[k] and not var[k] for k in keys)
                fixed = sum(var[k] and not base[k] for k in keys)
                if best is None or fixed - broke > best[2] - best[1]:
                    best = (tag, broke, fixed)
            if best:
                tag, broke, fixed = best
                p = binomtest(fixed, broke + fixed).pvalue if broke + fixed else 1.0
                label = f"{MODEL_LABELS[model]} · {suite.capitalize()} · {COND_LABELS[cond]}\n{CONFIGS[tag][0]}"
                pairs.append((label, broke, fixed, p))
    if not pairs:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 0.55 * len(pairs) + 1))
    lim = max(max(b, f) for _, b, f, _ in pairs) * 1.25
    for y, (_, broke, fixed, p) in enumerate(pairs):
        ax.barh(y, -broke, height=0.6, color=BROKE)
        ax.barh(y, fixed, height=0.6, color=FIXED)
        ax.text(-broke - lim * 0.02, y, str(broke), ha="right", va="center", fontsize=7.5, color=INK)
        ax.text(fixed + lim * 0.02, y, str(fixed), ha="left", va="center", fontsize=7.5, color=INK)
        ax.text(lim * 1.05, y, f"p = {p:.2g}", ha="left", va="center", fontsize=7.5, color=MUTED)
    ax.axvline(0, color=MUTED, linewidth=0.75)
    ax.set_yticks(range(len(pairs)), [label for label, *_ in pairs], fontsize=7.5)
    ax.set_ylim(len(pairs) - 0.5, -0.5)
    ax.set_xlim(-lim, lim)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{abs(x):.0f}"))
    ax.set_xlabel("discordant episodes (paired with the unfiltered run)", fontsize=8, color=MUTED)
    fig.legend(handles=[Patch(color=BROKE, label="only baseline succeeds"), Patch(color=FIXED, label="only fix succeeds")],
               loc="upper right", ncol=2, frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(out, dpi=200)
    return out


def success_by_step(runs, out: Path):
    if not any(panel_tags(runs, *p) for row in GRID for p in row):
        return None
    fig, axes = plt.subplots(len(GRID), 2, figsize=(7, 2.3 * len(GRID) + 0.6))
    for ax, (suite, cond) in zip(axes.flat, [p for row in GRID for p in row]):
        for tag in panel_tags(runs, suite, cond):
            rows = runs[(suite, cond, tag)]
            done = np.sort([int(r["steps"]) for r in rows if r["success"] == "1"])
            t = np.arange(max(int(r["steps"]) for r in rows) + 1)
            ax.step(t, 100 * np.searchsorted(done, t, side="right") / len(rows), where="post",
                    color=CONFIGS[tag][1], linewidth=1.8, label=CONFIGS[tag][0])
        ax.set_ylim(0, 100)
        if ax in axes[-1]:
            ax.set_xlabel("env steps", fontsize=11, color=MUTED)
        if ax in axes[:, 0]:
            ax.set_ylabel("succeeded (%)", fontsize=11, color=MUTED)
        style(ax, "y")
        ax.tick_params(labelsize=10.5)
        title(ax, suite, cond, size=12.5)
    handles = {h.get_label(): h for ax in axes.flat for h in ax.get_lines()}
    handles = {CONFIGS[t][0]: handles[CONFIGS[t][0]] for t in CONFIGS if CONFIGS[t][0] in handles}
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=2, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.3 * math.ceil(len(handles) / 2) / fig.get_figheight(), 1, 1))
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


def all_techniques(runs, out: Path, suite: str = "spatial", cond: str = "impulse_noise-s5"):
    rows = [(t, label, color) for color, tags in GROUPS.values() for t, label in tags.items() if (suite, cond, t) in runs]
    if not rows or (suite, cond, "") not in runs:
        return None
    base = outcomes(runs[(suite, cond, "")])
    fig, ax = plt.subplots(figsize=(6.5, 0.38 * len(rows) + 1.3))
    for y, (tag, label, color) in enumerate(rows):
        var = outcomes(runs[(suite, cond, tag)])
        lo, hi = wilson(sum(var.values()), len(var))
        sr = 100 * sum(var.values()) / len(var)
        delta = sr - 100 * sum(base.values()) / len(base)
        ax.barh(y, sr, height=0.6, color=color)
        ax.plot([100 * lo, 100 * hi], [y, y], color=INK, linewidth=1)
        ax.text(103, y, f"{sr:.1f} ({delta:+.1f})", va="center", fontsize=7.5, color=INK)
    ax.axvline(rate(runs[(suite, cond, "")]), color=CONFIGS[""][1], linewidth=1.2, linestyle="--", label=f"baseline, {COND_LABELS[cond]}")
    ax.axvline(rate(runs[(suite, "clean", "")]), color=CLEAN, linewidth=1.2, linestyle="--", label="baseline, clean")
    ax.set_yticks(range(len(rows)), [label for _, label, _ in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, 125)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("success rate (%), Wilson 95% CI; label: rate (Δ vs. baseline)", fontsize=8, color=MUTED)
    ax.set_title(f"StableVLA · {suite.capitalize()} · {COND_LABELS[cond]}", fontsize=9, color=INK, loc="left")
    handles = [Patch(color=c, label=g) for g, (c, _) in GROUPS.items()]
    fig.legend(handles=handles + ax.get_lines()[-2:], loc="upper center", ncol=3, frameon=False, fontsize=7.5)
    style(ax)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()))
    fig.savefig(out, dpi=200)
    return out


def gate_error_split(path: Path, out: Path):
    if not path.exists():
        return None
    order = ["impulse_noise-s5", "gaussian_noise-s5", "defocus_blur-s5"]
    sums = {c: np.zeros(4) for c in order}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["suite"] == "spatial" and r["condition"] in sums:
                sums[r["condition"]] += [float(r["e0"]), float(r["shift2"]), float(r["var"]), 1]
    rows = [(c, s[:3] / s[3]) for c, s in sums.items() if s[3]]
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(rows) + 1.2))
    for y, (c, (e0, shift, var)) in enumerate(rows):
        ax.barh(y, 100 * shift, height=0.6, color=SHIFT, edgecolor="white", linewidth=1)
        ax.barh(y, 100 * var, left=100 * shift, height=0.6, color=WOBBLE, edgecolor="white", linewidth=1)
        ax.text(100 * e0 + 0.03, y, f"{100 * e0:.2f} · {shift / e0:.0%} shift", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(rows)), [COND_LABELS[c] for c, _ in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, 100 * max(e0 for _, (e0, _, _) in rows) * 1.3)
    ax.set_xlabel("first-call gate error E0 (×10⁻²) = fixed shift² + noise variance", fontsize=8, color=MUTED)
    fig.legend(handles=[Patch(color=SHIFT, label="fixed shift² (not removable by averaging)"), Patch(color=WOBBLE, label="noise variance (removable)")],
               loc="upper right", ncol=2, frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(out, dpi=200)
    return out


def gate_error_vs_success(runs, path: Path, out: Path, cond: str = "impulse_noise-s5"):
    if not path.exists():
        return None
    e0 = {r["tag"]: r["e0"] for r in parse_gate_premise(path) if r["suite"] == "spatial" and r["condition"] == cond}
    e0["gate-fixed"] = 0.0  # identical gate under clean and corrupted input
    tags = [t for t in panel_tags(runs, "spatial", cond) if t in e0]
    if len(tags) < 2:
        return None
    fig, (left, right) = plt.subplots(1, 2, figsize=(7, 0.45 * len(tags) + 1.3), sharey=True)
    for y, tag in enumerate(tags):
        sr = rate(runs[("spatial", cond, tag)])
        left.barh(y, 100 * e0[tag], height=0.6, color=CONFIGS[tag][1])
        left.text(100 * e0[tag] + 0.04, y, f"{100 * e0[tag]:.2f}", va="center", fontsize=7.5, color=INK)
        right.barh(y, sr, height=0.6, color=CONFIGS[tag][1])
        right.text(sr + 1.5, y, f"{sr:.1f}", va="center", fontsize=7.5, color=INK)
    right.axvline(rate(runs[("spatial", "clean", "")]), color=CLEAN, linewidth=1, linestyle="--", label="clean baseline")
    left.set_yticks(range(len(tags)), [CONFIGS[t][0] for t in tags])
    left.set_ylim(len(tags) - 0.5, -0.5)
    left.set_xlabel("gate error vs. clean, E0 (×10⁻²)", fontsize=8, color=MUTED)
    right.set_xlim(0, 110)
    right.set_xlabel("success rate (%)", fontsize=8, color=MUTED)
    fig.legend(frameon=False, fontsize=7.5, loc="upper right")
    for ax in (left, right):
        style(ax)
    fig.suptitle(f"Spatial · {COND_LABELS[cond]}: less gate error ≠ more success", fontsize=9, color=INK, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    return out


def horizon_gap(runs, out: Path, cond: str = "impulse_noise-s5"):
    suites = ("spatial", "long")
    tags = [t for t in CONFIGS if all((s, c, t) in runs for s in suites for c in ("clean", cond))]
    if len(tags) < 2:
        return None
    fig, ax = plt.subplots(figsize=(5, 3))
    width = 0.8 / len(tags)
    for i, tag in enumerate(tags):
        for x, suite in enumerate(suites):
            clean, corr = outcomes(runs[(suite, "clean", tag)]), outcomes(runs[(suite, cond, tag)])
            d = np.array([clean[k] - corr[k] for k in clean.keys() & corr.keys()])
            gap, se = 100 * d.mean(), 100 * d.std(ddof=1) / math.sqrt(len(d))
            xi = x + (i - (len(tags) - 1) / 2) * width
            ax.bar(xi, gap, width=width * 0.9, color=CONFIGS[tag][1], label=CONFIGS[tag][0] if x == 0 else None)
            ax.plot([xi, xi], [gap - 1.96 * se, gap + 1.96 * se], color=INK, linewidth=1)
            ax.text(xi, max(gap + 1.96 * se, 0) + 1.5, f"{gap:.1f}", ha="center", fontsize=7.5, color=INK)
    ax.axhline(0, color=MUTED, linewidth=0.75)
    ax.set_xticks(range(len(suites)), [s.capitalize() for s in suites])
    ax.set_ylabel(f"clean − {cond.replace('-', '_')} (points)", fontsize=8, color=MUTED)
    ax.set_title("Robustness Gap", fontsize=9, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)
    style(ax, "y")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    return out


def filter_vs_training(model_runs, out: Path, suites=("spatial", "long"), cond: str = "impulse_noise-s5", tag: str = "pix-smed3"):
    need = lambda runs, suite: all((suite, c, t) in runs for c, t in ((cond, ""), (cond, tag), ("clean", "")))
    suites = [s for s in suites if sum(need(runs, s) for runs in model_runs.values()) >= 2]
    if not suites:
        return None
    models = [m for m, runs in model_runs.items() if all(need(runs, s) for s in suites)]
    fig, axes = plt.subplots(1, len(suites), figsize=(4.2 * len(suites), 0.9 * len(models) + 1), sharey=True, squeeze=False)
    bars = [("", "no filter", CONFIGS[""][1]), (tag, CONFIGS[tag][0], CONFIGS[tag][1])]
    for j, (ax, suite) in enumerate(zip(axes[0], suites)):
        for y, model in enumerate(models):
            runs = model_runs[model]
            for i, (t, label, color) in enumerate(bars):
                s = [int(r["success"]) for r in runs[(suite, cond, t)]]
                lo, hi = wilson(sum(s), len(s))
                yi = y + (i - 0.5) * 0.36
                ax.barh(yi, 100 * sum(s) / len(s), height=0.32, color=color, label=label if y == 0 and j == 0 else None)
                ax.plot([100 * lo, 100 * hi], [yi, yi], color=INK, linewidth=1)
                ax.text(min(100 * hi + 2, 101), yi, f"{100 * sum(s) / len(s):.1f}", va="center", fontsize=7.5, color=INK)
            ax.plot([rate(runs[(suite, "clean", "")])] * 2, [y - 0.38, y + 0.38], color=CLEAN, linewidth=1.5, linestyle="--",
                    label="clean, no filter" if y == 0 and j == 0 else None)
        ax.set_yticks(range(len(models)), [MODEL_LABELS.get(m, m) for m in models])
        ax.set_ylim(len(models) - 0.5, -0.5)
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("success rate (%), 95% CI", fontsize=8, color=MUTED)
        title(ax, suite, cond)
        style(ax)
    fig.legend(loc="upper right", ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
    fig.savefig(out, dpi=200)
    return out


def stage_distortion(path: Path, out: Path, cond: str = "impulse_noise-s5"):
    if not path.exists():
        return None
    vals: dict[tuple, list[float]] = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["condition"] == cond:
                vals.setdefault((r["model"], r["suite"], r["stage"]), []).append(float(r["scene"]))
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.6), sharey=True)
    x = np.arange(len(PROBE_STAGES))
    top = 0.0
    for ax, suite in zip(axes, ("spatial", "long")):
        ax.axhline(1, color=CLEAN, linewidth=1.5, linestyle=":")
        for i, (model, (label, color, ls, filled)) in enumerate(PROBE_MODELS.items()):
            if not all((model, suite, s) in vals for s in PROBE_STAGES):
                continue
            med, lo, hi = [], [], []
            for s in PROBE_STAGES:
                v = np.array(vals[(model, suite, s)])
                boot = np.median(rng.choice(v, (2000, len(v))), axis=1)
                med.append(np.median(v))
                lo.append(np.percentile(boot, 2.5))
                hi.append(np.percentile(boot, 97.5))
            med = np.array(med)
            top = max(top, *hi)
            ax.errorbar(x + (i - 1) * 0.09, med, yerr=[med - lo, np.array(hi) - med], color=color, linestyle=ls,
                        linewidth=2, marker="o", markersize=5, markerfacecolor=color if filled else "white",
                        markeredgewidth=1.5, elinewidth=1, capsize=0, label=label)
        ax.set_xticks(x, list(PROBE_STAGES.values()))
        style(ax, "y")
        ax.tick_params(labelsize=8.5)
        title(ax, suite, cond, size=9.5)
    axes[0].set_ylim(0, top * 1.05)
    axes[0].set_ylabel("distortion / scene change", fontsize=9, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out, dpi=200)
    return out


def architecture(out: Path):
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    ax.set_xlim(-0.5, 100.5)
    ax.set_ylim(0, 33)
    ax.axis("off")

    def box(x, y, w, h, text, edge=INK, fill="white", size=7.5, weight="normal", dashed=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", linewidth=1,
                                    edgecolor=edge, facecolor=fill, linestyle="--" if dashed else "-"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, weight=weight)

    def arrow(x0, y0, x1, y1, color=INK, dashed=False):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1,
                                                            linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))

    mid = 21
    box(0, mid - 5, 11, 10, "camera\nframes\n(3rd-person\n+ wrist)", size=7)
    box(14, mid - 4, 10, 8, "corruption\n$c(o_t;\\xi_t)$", edge=MUTED, dashed=True)
    box(28, mid - 5, 12, 10, "DINOv2\n+ SigLIP\n(LoRA-tuned)", size=7)
    ax.add_patch(FancyBboxPatch((44, mid - 9.5), 26, 19, boxstyle="round,pad=0,rounding_size=1.2", linewidth=1,
                                edgecolor=INK, facecolor="#f6f8fa"))
    ax.text(57, mid + 11, "projector (IB-Adapter)", ha="center", va="bottom", fontsize=7.5, color=INK, weight="bold")
    box(47, mid + 2.5, 13, 5, "MLP", size=7)
    box(47, mid - 7.5, 13, 6.5, "IB gate\n$A_h=\\tau_h\\,\\sigma(G_h)$", size=7)
    ax.text(65, mid, "$\\oplus$", ha="center", va="center", fontsize=13, color=INK)
    arrow(60, mid + 5, 64, mid + 1)
    arrow(60, mid - 4.25, 64, mid - 1)
    ax.text(61, mid - 5.2, "$\\times\\tanh(\\lambda)$", ha="left", va="top", fontsize=6.5, color=MUTED)
    box(74, mid - 5, 11, 10, "Qwen2.5\n0.5B LLM\n+ action\nqueries", size=7)
    box(89, mid - 5, 11, 10, "policy net\n$\\to$ 8-step\naction\nchunk", size=7)

    arrow(11, mid, 14, mid)
    arrow(24, mid, 28, mid)
    arrow(40, mid, 44, mid)
    arrow(44, mid, 47, mid + 5)
    arrow(44, mid, 47, mid - 4.25)
    arrow(66.2, mid, 74, mid)
    arrow(85, mid, 89, mid)

    tags = [  # (tag center x, tag text, group, point it attaches to)
        (12, "temporal mean $k{=}2,4$ (stride 1, 8)\ntemporal median $k{=}3$", "pixels, over time", (25.5, mid)),
        (33, "spatial median\n$3{\\times}3$", "pixels, single frame", (26.5, mid)),
        (53.5, "gate EMA $k{=}4$, fixed gate\nIB branch off ($\\lambda{=}0$)", "gate", (53.5, mid - 7.5)),
        (75, "feature EMA $k{=}4$", "projector features", (71.5, mid)),
    ]
    for x, text, group, (px, py) in tags:
        color = GROUPS[group][0]
        ax.text(x, 3, text, ha="center", va="center", fontsize=6.8, color=INK,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=color, linewidth=1.3))
        arrow(x, 6.3, px, py - 0.6, color=color)
        ax.plot(px, py, "o", color=color, markersize=4, zorder=5)
    fig.tight_layout(pad=0.2)
    fig.savefig(out, dpi=200)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model_runs = {m: load_runs(args.root, m) for m in MODEL_LABELS}
    runs = model_runs["stablevla"]
    gate_premise = args.root / "results/gate_premise_results.txt"
    figures = {
        "architecture.png": architecture,
        "success_by_step.png": lambda p: success_by_step(runs, p),
        "all_techniques.png": lambda p: all_techniques(runs, p),
        "paired_outcomes.png": lambda p: paired_outcomes(model_runs, p),
        "horizon_gap.png": lambda p: horizon_gap(runs, p),
        "filter_vs_training.png": lambda p: filter_vs_training(model_runs, p),
        "gate_error_split.png": lambda p: gate_error_split(args.root / "results/probe/gate_noise_draws.csv", p),
        "gate_error_vs_success.png": lambda p: gate_error_vs_success(runs, gate_premise, p),
        "stage_distortion.png": lambda p: stage_distortion(args.root / "results/probe/stage_distortion.csv", p),
    }
    for name, make in figures.items():
        written = make(args.out / name)
        print(f"wrote   {written}" if written else f"skipped {name}: no input data")
        plt.close("all")


if __name__ == "__main__":
    main()
