"""Plot the verified matched comparisons as publication-ready vector art."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
INK = "#1E3440"
MUTED = "#526877"
GRID = "#DEE6EA"
WG = "#087968"
DENSE = "#3C6B9C"
ANGLE = "#785CA1"
TANGENT = "#AA5D32"
PALE = "#A8BDC9"
GRAY = "#5B677A"


with (ROOT / "results/summary.csv").open() as f:
    TABLE = list(csv.DictReader(f))


def value(suite, method, metric, **keys):
    rows = [r for r in TABLE if r["suite"] == suite and r["method"] == method
            and all(r[k] == str(v) for k, v in keys.items())]
    if suite == "paths":
        rows = [r for r in rows if not r["angle_deg"]]
    assert len(rows) == 1, (suite, method, keys, len(rows))
    return float(rows[0][metric])


def style(ax, title, subtitle, x=None, y=None, grid="y"):
    ax.grid(axis=grid, color=GRID, lw=.75)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(PALE)
    ax.tick_params(axis="both", color=PALE, labelcolor=MUTED, length=3)
    ax.text(0, 1.15, title, transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK)
    ax.text(0, 1.055, subtitle, transform=ax.transAxes, fontsize=8.6, color=MUTED)
    if x:
        ax.set_xlabel(x, color=INK)
    if y:
        ax.set_ylabel(y, color=INK)


def bars(ax, groups, series):
    positions = np.arange(len(groups))
    width = min(.26, .74 / len(series))
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2) * width
    for (name, color, values), position in zip(series, offsets):
        blocks = ax.bar(positions + position, values, width * .90, color=color, label=name, zorder=3)
        ax.bar_label(blocks, labels=[f"{v:.3f}" for v in values], padding=3, fontsize=7.6, color=INK)
    ax.set_xticks(positions, groups)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, .25, .5, .75, 1.])


def abc(ax):
    style(ax, "A  ABC regular voxels", "60 parts · fixed geometry affinities", "Mixed-instance ARI", grid="x")
    lo = ["PCA spectral auto", "TWO-NN auto", "Tensor Voting"]
    hi = ["PCA spectral wide", "TWO-NN spectral wide", "Tensor Voting spectral wide"]
    for i, (old, wide) in enumerate(zip(lo, hi)):
        x1, x2 = [value("abc", m, "instance_ari", pose="grid") for m in (old, wide)]
        ax.plot([x1, x2], [i, i], color=PALE, lw=1.1, zorder=3)
        ax.scatter(x1, i, color=GRAY, s=47, label="2–8 candidate clusters" if i == 0 else None)
        ax.scatter(x2, i, color=TANGENT, marker="D", s=40,
                   label="Wider eigengap search" if i == 0 else None)
    score = value("abc", "Waveguide V1", "instance_ari", pose="grid")
    ax.scatter(score, 3, color=WG, marker="D", s=53)
    ax.text(score - .007, 3, f"{score:.4f}", ha="right", va="center", color=WG, fontweight="bold", fontsize=9)
    ax.set_xlim(0, .222)
    ax.set_ylim(3.6, -.55)
    ax.set_yticks(range(4), ["PCA + SC", "TWO-NN + SC", "Tensor Voting + SC", "Waveguide V1"])
    ax.legend(loc="upper right", frameon=False, fontsize=7.7)


def contacts(ax):
    style(ax, "B  Mixed-dimensional contact", "12 ABC-derived solid, cable and sheet scenes",
          "Full-instance ARI", "1D instance IoU", grid="both")
    methods = [
        ("Waveguide V1", WG, "D", (-10, 8), "right", "Waveguide"),
        ("PCA tangent graph + HDBSCAN", TANGENT, "s", (-9, -24), "right", "Tangent graph + HDBSCAN"),
        ("Tensor Voting", ANGLE, "^", (9, -6), "left", "Tensor Voting + SC"),
        ("HDBSCAN", DENSE, "o", (10, 3), "left", "HDBSCAN"),
    ]
    for method, color, marker, offset, align, text in methods:
        arg = [value("contacts", method, key, pose="contact") for key in ("instance_ari", "iou_d1")]
        ax.scatter(*arg, color=color, marker=marker, edgecolor="white", lw=.6, s=61, zorder=3)
        ax.annotate(text, arg, xytext=offset, textcoords="offset points", ha=align, fontsize=8.1, color=color,
                    arrowprops=dict(arrowstyle="-", color=PALE, lw=.6, shrinkA=2, shrinkB=4))
    ax.set_xlim(.23, .9)
    ax.set_ylim(.16, 1.04)


def paths(ax):
    style(ax, "C  Same-dimensional crossings in 50D", "Mean over eight trials per intrinsic dimension",
          y="Instance ARI")
    series = []
    for method, label, color in [("Waveguide-HD", "Waveguide-HD", WG),
                                  ("LAPD (known d)", "LAPD · given d", ANGLE)]:
        vals = [value("paths", method, "foreground_ari", ambient=50, common_intrinsic_dimension=d) for d in (1, 2)]
        series.append((label, color, vals))
    bars(ax, ["Curves", "Surfaces"], series)
    ax.legend(loc="upper right", frameon=False, fontsize=8)


def coil(ax):
    style(ax, "D  COIL-20 real images", "1,440 images · 20 object identities", y="Instance ARI")
    for method, name, color, marker, dash in [
        ("Waveguide-HD", "Waveguide-HD", WG, "D", "-"),
        ("SSC-local", "SSC-local", DENSE, "o", "-"),
        ("SMCE-local", "SMCE-local", TANGENT, "s", "-"),
        ("LAPD (known d, K=20)", "LAPD · given d and K", ANGLE, "^", "--"),
    ]:
        values = [value("coil", method, "foreground_ari", ambient=ambient) for ambient in (32, 128, 1024)]
        ax.plot(range(3), values, dash, color=color, marker=marker, ms=5, lw=1.7, zorder=3, label=name)
    ax.set_xticks(range(3), ["32D PCA", "128D PCA", "1,024D pixels"])
    ax.set_ylim(.20, 1.01)
    ax.legend(loc="lower left", fontsize=7.5, frameon=False, ncol=2, columnspacing=.75)


def highdim(ax, foreground):
    suite = "dynamics_foreground" if foreground else "dynamics"
    if foreground:
        style(ax, "F  Shared foreground control", "True foreground given to all methods", y="Foreground ARI")
        selected = [("Waveguide-HD", WG), ("Local PCA + SC", TANGENT), ("Local PCA + SC (K=3)", ANGLE)]
    else:
        style(ax, "E  Mixed 1D/2D/3D dynamics", "Nonlinear features · 30% uniform clutter", y="Foreground ARI")
        selected = [("Waveguide-HD", WG), ("HDBSCAN", DENSE), ("Local PCA + SC", TANGENT)]
    series = [(method, color, [value(suite, method, "foreground_ari", ambient=ambient) for ambient in (50, 100)])
              for method, color in selected]
    bars(ax, ["50D", "100D"], series)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.31), fontsize=7.5, frameon=False,
              ncol=2 if foreground else 3, columnspacing=1.)


def main():
    plt.rcParams.update({
        "font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 8.8, "figure.facecolor": "white",
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 9.0))
    fig.subplots_adjust(left=.095, right=.967, top=.822, bottom=.155, wspace=.45, hspace=.63)
    fig.text(.095, .954, "Waveguide geometry and high-dimensional comparisons", fontsize=21, color=INK,
             fontweight="bold", va="top")
    fig.text(.095, .903, "Frozen Waveguide · matched coordinates within each benchmark", color=MUTED, fontsize=10.3)
    abc(axes[0, 0])
    contacts(axes[0, 1])
    paths(axes[0, 2])
    coil(axes[1, 0])
    highdim(axes[1, 1], False)
    highdim(axes[1, 2], True)
    fig.text(.095, .052, "LAPD results use the Python reproduction. The COIL-20 dashed line uses the known object count."
             " Panel F includes an additional known-K diagnostic.", fontsize=8.2, color=MUTED)
    base = ROOT / "Waveguide_Geometry_HD_Comparison"
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".svg"))
    fig.savefig(base.with_suffix(".png"), dpi=260)


if __name__ == "__main__":
    main()
