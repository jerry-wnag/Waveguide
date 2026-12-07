"""Plot one fixed dynamical fixture and its recorded predictions."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score


COLORS = np.array(["#C54638", "#178886", "#4C5397"])


def match_palette(labels, truth):
    found = np.unique(labels[labels >= 0])
    table = np.asarray([[np.sum((truth == i) & (labels == j)) for j in found] for i in range(3)])
    reference, estimated = linear_sum_assignment(-table)
    palette = {found[j]: COLORS[i] for i, j in zip(reference, estimated)}
    return np.asarray([palette.get(label, "#C9C0B1") for label in labels])


def render(source, destination):
    with np.load(source, allow_pickle=False) as data:
        points, truth = data["points"], data["truth"]
        foreground = truth >= 0
        centered = points - points[foreground].mean(axis=0)
        _, _, frame = np.linalg.svd(centered[foreground], full_matrices=False)
        xyz = centered @ frame[:3].T
        views = [("Reference", truth), ("Waveguide-HD portable", data["Waveguide-HD portable"]),
                 ("HDBSCAN", data["HDBSCAN"])]
    limits = [(float(lo), float(hi)) for lo, hi in zip(xyz.min(axis=0), xyz.max(axis=0))]
    fig = plt.figure(figsize=(12, 4.4), layout="constrained", facecolor="#FBFAF8")
    for i, (method, labels) in enumerate(views, 1):
        ax = fig.add_subplot(1, 3, i, projection="3d", facecolor="#FBFAF8")
        background = labels < 0
        ax.scatter(*xyz[background].T, s=3, c="#858A93", alpha=.18, linewidths=0)
        ax.scatter(*xyz[~background].T, s=6, c=match_palette(labels, truth)[~background],
                   alpha=.76, linewidths=0)
        ax.set(xlim=limits[0], ylim=limits[1], zlim=limits[2])
        ax.set_box_aspect([hi - lo for lo, hi in limits])
        ax.view_init(elev=26, azim=-60)
        ax.set_axis_off()
        value = adjusted_rand_score(truth[foreground], labels[foreground])
        subtitle = f"Foreground ARI {value:.3f}" if i != 1 else "Limit cycle · Torus · Solid set"
        ax.set_title(f"{method}\n{subtitle}", color="#21242B", fontsize=11)
    fig.suptitle(f"Dense dynamics observed in {points.shape[1]}D", color="#21242B",
                 fontsize=15, fontweight="bold")
    fig.legend(
        [Line2D([], [], linestyle="", marker="o", color=c)
         for c in (*COLORS, "#858A93", "#C9C0B1")],
        ["1D instance", "2D instance", "3D instance", "Rejected", "Other clusters"],
        loc="outside lower center", ncols=5, frameon=False, fontsize=9,
        title="Common 3D PCA view of the full-dimensional predictions",
    )
    fig.savefig(destination, dpi=220)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.prediction, args.output)


if __name__ == "__main__":
    main()
