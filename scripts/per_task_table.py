"""Per-task successes (out of 20 episodes) for the main comparisons, as a LaTeX table the paper inputs.

Usage: python scripts/per_task_table.py [--out CS_652_Final_Project/per_task_table.tex]
"""

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EPISODES = 20
# (header, run name without suite); clean n50 runs are cut to their first 20 episodes, as in the paired tests.
COLUMNS = [
    ("SV clean", "stablevla_{suite}_clean_n50"),
    ("SV impulse", "stablevla_{suite}_impulse_noise-s5_n20"),
    ("SV IB off", "stablevla_{suite}_impulse_noise-s5_n20_ib-off"),
    ("SV + median", "stablevla_{suite}_impulse_noise-s5_n20_pix-smed3"),
    ("Pro impulse", "vla-adapter-pro_{suite}_impulse_noise-s5_n20"),
    ("Pro + median", "vla-adapter-pro_{suite}_impulse_noise-s5_n20_pix-smed3"),
]


def per_task(path: Path) -> list[int] | None:
    if not path.exists():
        return None
    counts = [0] * 10
    with open(path) as f:
        for r in csv.DictReader(f):
            if int(r["episode"]) < EPISODES:
                counts[int(r["task_id"])] += int(r["success"])
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "CS_652_Final_Project/per_task_table.tex")
    args = parser.parse_args()

    blocks = []
    for suite in ("spatial", "long"):
        cols = [(h, c) for h, n in COLUMNS if (c := per_task(ROOT / "results/eval" / f"{n.format(suite=suite)}.csv"))]
        blocks.append((suite, cols))
    headers = [h for h, _ in COLUMNS]
    lines = [r"\begin{tabular}{ll" + "r" * len(headers) + "}", r"\toprule", "Suite & Task & " + " & ".join(headers) + r" \\"]
    for suite, cols in blocks:
        have = dict(cols)
        lines.append(r"\midrule")
        for t in range(10):
            cells = [str(have[h][t]) if h in have else "--" for h in headers]
            lines.append(f"{suite.capitalize() if t == 0 else ''} & {t} & " + " & ".join(cells) + r" \\")
        totals = [f"{sum(have[h]) / (10 * EPISODES):.1%}".replace("%", r"\%") if h in have else "--" for h in headers]
        lines.append(r"\cmidrule{2-" + str(len(headers) + 2) + "}")
        lines.append(" & all & " + " & ".join(totals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    args.out.write_text("\n".join(lines) + "\n")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
