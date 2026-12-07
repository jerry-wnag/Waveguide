"""Plot the V1 compatibility and support-oracle comparisons."""
from argparse import ArgumentParser
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(root, file):
    with (root / file).open(newline="") as stream:
        return list(csv.DictReader(stream))


def group_mean(rows, field, **match):
    return mean(float(row[field]) for row in rows if all(row[k] == v for k, v in match.items()))


def render(root):
    clean = load(root, "clean.csv")
    clutter = load(root, "clutter.csv")
    attached = load(root, "attached.csv")
    hopkins = load(root, "hopkins/hopkins.csv")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9ba8b3", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.3), layout="constrained")
    fig.suptitle("Waveguide-HD on the V1 codebase", fontsize=20, weight="semibold")
    palette = ("#167084", "#b26438", "#8a939f")

    def panel(ax, title, categories, series, labels):
        ax.set_title(title, loc="left", fontsize=12, weight="semibold")
        ax.set_ylim(0., 1.26)
        ax.set_yticks([0, .25, .50, .75, 1.])
        ax.grid(axis="y", color="#dce5e9", linewidth=.8)
        ax.set_axisbelow(True)
        x = np.arange(len(categories))
        width = .76 / len(series)
        for j, (numbers, label) in enumerate(zip(series, labels)):
            group = ax.bar(x + (j - (len(series) - 1) / 2) * width, numbers, width * .91,
                           color=palette[j], label=label)
            ax.bar_label(group, [f"{number:.3f}" for number in numbers], padding=3, fontsize=8)
        ax.set_xticks(x, categories)
        ax.legend(ncol=len(labels), fontsize=8, frameon=False, loc="upper right",
                  borderaxespad=.45)

    a = axes[0, 0]
    modes = (("3", "compat_clean"), ("50", "default"), ("50", "portable_clean"))
    panel(a, "Clean V1 regression and isometric lift",
          ("3D native", "50D compatibility", "50D portable"),
          [[group_mean(clean, metric, ambient=dim, method=method) for dim, method in modes]
           for metric in ("ari_all", "line_iou")], ("ARI", "1D instance IoU"))

    a = axes[0, 1]
    panel(a, "Uniform clutter in matched isometric lifts",
          ("30% clutter", "50% clutter"),
          [[group_mean(clutter, metric, ambient="3", method="default", noise_fraction=f)
            for f in ("0.3", "0.5")] for metric in ("noise_f1", "ari_foreground")],
          ("Noise F1", "Foreground ARI"))

    a = axes[1, 0]
    panel(a, "50D attached noise with 50% clutter",
          ("Foreground ARI", "Dimension macro F1"),
          [[group_mean(attached, metric, kind="attached_hard", method=method)
            for metric in ("ari_foreground", "dim_macro_f1")]
           for method in ("default", "smooth_normal")],
          ("Ray centroids", "Add normal contraction"))

    a = axes[1, 1]
    panel(a, "Hopkins 155 subset with 20% uniform outliers",
          ("Noise F1", "Foreground ARI"),
          [[group_mean(hopkins, metric, noise="uniform", method=method)
            for metric in ("noise_f1", "ari_foreground")]
           for method in ("Waveguide-HD", "HDBSCAN raw")],
          ("Waveguide-HD", "HDBSCAN"))

    fig.get_layout_engine().set(rect=(.025, .075, .950, .875), h_pad=.10)
    fig.text(.5, .031, "Synthetic means over six matched scenes. Hopkins means over two real sequences.",
             ha="center", fontsize=8.8, color="#536773")
    for suffix in ("png", "pdf"):
        fig.savefig(root / f"Waveguide_HD_V1_results.{suffix}", dpi=170)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results_hd"))
    render(parser.parse_args().results)


if __name__ == "__main__":
    main()
