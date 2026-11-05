"""Render the eval corruptions on one LIBERO frame, plus how much each changes between two calls.

Usage: python scripts/corruption_gallery.py FRAME [--out figures/corruptions.png]
FRAME is a 256x256 image or a rollout MP4 (its --frame-index frame is used).
"""

import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from imagecorruptions import corrupt

sys.path.insert(0, str(Path(__file__).parent))
from run_evals import CORRUPTIONS

INK, MUTED, BORDER = "#1f2328", "#59636e", "#d0d7de"


def load_frame(path: Path, index: int) -> np.ndarray:
    frame = (
        imageio.get_reader(path).get_data(index)
        if path.suffix == ".mp4"
        else imageio.imread(path)
    )
    frame = np.asarray(frame)[..., :3]
    # fog's plasma fractal is 256x256, so larger frames fail.
    assert frame.shape[:2] == (256, 256), (
        f"expected a 256x256 LIBERO frame, got {frame.shape}"
    )
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("frame", type=Path)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("figures/corruptions.png"))
    parser.add_argument("--corruptions", nargs="+", default=CORRUPTIONS)
    args = parser.parse_args()

    np.random.seed(7)
    frame = load_frame(args.frame, args.frame_index)
    cols = [
        "Clean",
        "Severity 3",
        "Severity 5, call 1",
        "Severity 5, call 2",
        "|call 1 − call 2|",
    ]
    fig, axes = plt.subplots(
        len(args.corruptions),
        len(cols),
        figsize=(2.4 * len(cols), 2.5 * len(args.corruptions)),
    )
    axes = np.atleast_2d(axes)

    for row, name in zip(axes, args.corruptions):
        s3 = corrupt(frame, corruption_name=name, severity=3)
        s5a = corrupt(frame, corruption_name=name, severity=5)
        s5b = corrupt(frame, corruption_name=name, severity=5)
        diff = np.abs(s5a.astype(int) - s5b.astype(int)).mean(-1)
        resampled = diff.mean() > 0
        for ax, img in zip(row, [frame, s3, s5a, s5b]):
            ax.imshow(img)
        row[4].imshow(diff, cmap="Greys", vmin=0, vmax=255)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(ax is row[4])
                spine.set_color(BORDER)
        kind = "nondeterministic" if resampled else "deterministic"
        row[0].set_ylabel(f"{name.replace('_', ' ')}\n({kind})", color=INK, fontsize=15)
        row[4].text(
            4,
            248,
            f"mean {diff.mean():.1f}",
            color=MUTED,
            fontsize=13,
            va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
        )

    for ax, title in zip(axes[0], cols):
        ax.set_title(title, color=INK, fontsize=15)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
