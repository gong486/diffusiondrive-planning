"""Generate the two README figures from the released CSVs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis import groups, read, run

INK, GREEN, RED, GRAY = "#132d43", "#007e79", "#c04b2b", "#708297"
plt.rcParams.update({"text.color": INK, "axes.labelcolor": GRAY, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False,
                     "axes.edgecolor": "#dce4ec", "xtick.color": GRAY, "ytick.color": INK,
                     "xtick.major.size": 0, "ytick.major.size": 0, "font.size": 11})


def canvas(title, detail):
    fig = plt.figure(figsize=(11, 4.6))
    fig.text(.05, .88, title, weight="bold", size=18)
    fig.text(.05, .805, detail, color=GRAY)
    return fig


def ranking(out, metrics, candidates):
    fig = canvas("Trajectory error  /  Six candidates per frame",
                 "nuScenes mini_val     •     69 complete horizons     •     3 seconds at 2 Hz")
    left = fig.add_axes([.145, .25, .32, .40])
    right = fig.add_axes([.59, .17, .34, .51])
    fig.text(.05, .69, "01    Mean error decomposition", weight="bold")
    fig.text(.55, .69, "02    Frame 10   /   fine-tuned", weight="bold")
    for r in (row for row in metrics if row["scene"] == "all"):
        y = 1 if r["model"] == "official" else 0
        for x, width, color in [(0, r["min_ade"], GREEN), (r["min_ade"], r["gap"], RED)]:
            left.barh(y, width, left=x, height=.55, color=color)
            left.text(x+width/2, y, f"{width:.3f}", ha="center", va="center", color="white")
        left.text(r["ade"]+.025, y, f'{r["ade"]:.3f}', va="center", weight="bold")
    left.set(yticks=[0, 1], yticklabels=["Fine-tuned", "Official"], xticks=[], xlim=(0, 1.15),
             ylim=(-.6, 1.6))
    left.spines["bottom"].set_visible(False)
    fig.text(.05, .16, "Best ADE", color=GREEN, weight="bold")
    fig.text(.15, .16, "+   Selection gap", color=RED, weight="bold")
    fig.text(.306, .16, "=   Selected ADE (m)", weight="bold")
    for r in candidates:
        if r["model"] != "finetuned" or int(r["frame"]) != 10:
            continue
        j = int(r["mode"])
        ade = np.mean([float(r[f"err_{k}"]) for k in range(1, 7)])
        color = {1: GREEN, 2: RED}.get(j, "#cad6e0")
        right.barh(j, ade, color=color, height=.58)
        right.text(ade+.15, j, f"{ade:.2f} " + {1: " best", 2: " selected"}.get(j, ""),
                   va="center", color=INK, fontsize=10)
    right.set(yticks=range(6), yticklabels=[f"M{i}" for i in range(6)],
              xlim=(0, 8.9), ylim=(5.7, -.7), xlabel="Mean distance to reference (m)")
    fig.savefig(out / "ranking.png", dpi=160)
    plt.close(fig)


def intervention(out, speed):
    fig = canvas("Endpoint shift  /  Cached speed +2 m/s",
                 "Fine-tuned planner     •     67 paired frames per seed     •     distance from the same-run baseline")
    for i, ((seed,), rows) in enumerate(groups([r for r in speed if r["case"] == "cache+2"], "seed").items()):
        ax = fig.add_axes([.075 + i*.485, .19, .403, .46])
        ax.set_title(f"Seed {seed}", loc="left", weight="bold", fontsize=12, pad=11)
        ax.axhline(1, ls="--", lw=1, color=GRAY)
        ax.axvspan(34, 40, color="#eef3f7")
        for r in rows:
            x, y = int(r["frame"]), float(r["end_m"])
            diff = r["base_mode"] != r["mode"]
            ax.scatter(x, y, marker="D" if diff else "o", s=27, color=RED if diff else GREEN)
            if x == 21:
                ax.scatter(x, y, s=100, facecolors="none", edgecolors=INK)
                ax.annotate(f"F21   {y:.2f} m", (x, y), (x+4, y+.95 if i == 0 else y-.15),
                            fontsize=10, weight="bold")
        ax.set(xlim=(-1, 76), ylim=(-.18, 5.2), xticks=[1, 10, 20, 30, 41, 50, 60, 70],
               ylabel="Shift (m)" if not i else "", xlabel="Validation frame index")
    fig.text(.679, .69, "●  Same mode", color=GREEN, weight="bold")
    fig.text(.831, .69, "◆  Mode switch", color=RED, weight="bold")
    fig.savefig(out / "speed.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    _, metrics, speed, _ = run(Path("data"), args.out)
    ranking(args.out, metrics, read(Path("data/candidates.csv")))
    intervention(args.out, speed)
