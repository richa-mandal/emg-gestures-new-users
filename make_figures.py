"""Draw the two figures in the README from results/per_person.csv."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
OWN, BOTH, OTHERS = "LDA, own data only", "Boosting, other people + own data", "Boosting, other people"


def tidy(axis):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(colors=MUTED, length=0)
    axis.set_axisbelow(True)


def calibration_figure(scores, random_split):
    table = scores.pivot_table(index="person", columns=["method", "calibration_cycles"], values="accuracy") * 100
    mean = table.mean()
    margin = 1.96 * table.std() / np.sqrt(len(table))          # 95% range of the mean
    both = [(OTHERS, 0), (BOTH, 1), (BOTH, 2), (BOTH, 4)]
    own = [(OWN, 1), (OWN, 2), (OWN, 4)]
    figure, axis = plt.subplots(figsize=(8, 4.4), dpi=150)
    for keys, color, label in ((own, BLUE, "Only the new person's data"), (both, ORANGE, "20 other people's data\n+ the new person's")):
        x = [cycles for _, cycles in keys]
        axis.errorbar(x, mean[keys], margin[keys], color=color, linewidth=2, marker="o", markersize=6, capsize=3)
        axis.annotate(label, (x[-1], mean[keys[-1]]), xytext=(12, 0), textcoords="offset points",
                      va="center", fontsize=9, color=INK)
    axis.plot([-0.2, 4.1], [random_split * 100] * 2, color=MUTED, linewidth=1, linestyle="--")
    axis.text(0, random_split * 100 + 1.2, "What a random split of the windows would report", fontsize=8.5, color=MUTED)
    axis.set_xticks([0, 1, 2, 4], ["none", "55 s", "110 s", "220 s"])
    axis.set_xlim(-0.2, 5.6)
    axis.set_ylim(0, 100)
    axis.set_xlabel("Labelled calibration data from the new person", color=MUTED)
    axis.set_ylabel("Gestures recognised (%)", color=MUTED)
    axis.set_title("One minute of calibration beats 20 other people's data", loc="left", fontsize=11.5, color=INK, pad=12)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    tidy(axis)
    figure.tight_layout()
    figure.savefig("results/calibration.png")


def person_figure(scores):
    table = scores.pivot_table(index="person", columns=["method", "calibration_cycles"], values="accuracy") * 100
    before, after = table[(OTHERS, 0)], table[(OWN, 1)]
    order = before.sort_values().index
    y = np.arange(len(order))
    figure, axis = plt.subplots(figsize=(8, 5), dpi=150)
    axis.hlines(y, before[order], after[order], color=GRID, linewidth=3, zorder=1)
    axis.scatter(before[order], y, color=ORANGE, s=36, zorder=2, label="No calibration (model from other people)")
    axis.scatter(after[order], y, color=BLUE, s=36, zorder=2, label="55 s of the person's own data")
    axis.set_yticks(y, [f"person {p}" for p in order], fontsize=7.5)
    axis.set_xlim(0, 100)
    axis.set_xlabel("Gestures recognised (%)", color=MUTED)
    axis.set_title("Every person gains from 55 seconds of their own data", loc="left", fontsize=11.5, color=INK, pad=28)
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, fontsize=8.5, handletextpad=0.3)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    tidy(axis)
    figure.tight_layout()
    figure.savefig("results/people.png")


if __name__ == "__main__":
    scores = pd.read_csv("results/per_person.csv")
    traps = pd.read_csv("results/evaluation_traps.csv", index_col=0).accuracy
    calibration_figure(scores, traps["random split of windows"])
    person_figure(scores)
