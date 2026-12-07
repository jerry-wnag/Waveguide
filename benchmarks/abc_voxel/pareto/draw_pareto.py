"""Draw vector and raster figures for the supplied Waveguide comparisons."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
INK = "#16303C"
MUTED = "#536675"
GRID = "#DFE7EC"
EDGE = "#AEBDC6"
PRIMARY = "#00796D"
FRONT = "#426484"
PALE = "#A7B4BE"
NEUTRAL = "#D4DDE2"
AMBER = "#A44D22"
PAPER = "#FFFFFF"

NAME = {
    "wg": "Waveguide v1.0",
    "wg_uniform": "Waveguide · uniform",
    "hdb": "HDBSCAN",
    "tv": "Tensor Voting + SC",
    "two": "TWO-NN + SC",
    "pca": "PCA SC (Auto-K)",
    "smce": "SMCE-local",
    "local_pca": "Pointwise PCA",
}

JOINT_STYLE = {
    "wg": (PRIMARY, "D"),
    "tv": ("#3668A6", "s"),
    "pca": ("#7D59A4", "^"),
    "two": ("#B86221", "o"),
    "smce": ("#86596B", "v"),
}


@dataclass(frozen=True)
class Point:
    method: str
    seconds: float | None = None
    ari: float | None = None
    line_iou: float | None = None
    false_3d_pct: float | None = None
    recall_3d_pct: float | None = None
    dimension_macro_f1: float | None = None


def read_points(path):
    with path.open() as f:
        return [Point(row.pop("method"), **{k: float(v) if v else None for k, v in row.items()})
                for row in csv.DictReader(f)]


def has_metrics(point, fields):
    return all(getattr(point, key) is not None for key in fields)


def pareto(points, objectives):
    """Output the points for which no other point is weakly better on every axis."""
    fields = [key for key, _ in objectives]
    eligible = [p for p in points if has_metrics(p, fields)]
    values = np.array([[sense * getattr(p, key) for key, sense in objectives] for p in eligible])
    return [p for i, p in enumerate(eligible)
            if not np.any(np.all(values >= values[i], axis=1) & np.any(values > values[i], axis=1))]


TIME_ARI = (("seconds", -1), ("ari", 1))
FPR_RECALL = (("false_3d_pct", -1), ("recall_3d_pct", 1))
JOINT = TIME_ARI + (("dimension_macro_f1", 1),) + FPR_RECALL


def write_membership(output, synthetic, abc):
    modes = (
        ("synthetic_time_ari", synthetic, TIME_ARI),
        ("abc_voxel_time_ari", abc, TIME_ARI),
        ("abc_voxel_false3d_recall", abc, FPR_RECALL),
        ("abc_voxel_joint", abc, JOINT),
    )
    with (output / "pareto_membership.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("comparison", "method", "status"))
        writer.writeheader()
        for name, points, goals in modes:
            keys = [key for key, _ in goals]
            front = {p.method for p in pareto(points, goals)}
            for p in points:
                if p.method in front:
                    status = "nondominated"
                elif has_metrics(p, keys):
                    status = "dominated"
                else:
                    status = "missing metric"
                writer.writerow(dict(comparison=name, method=NAME[p.method], status=status))


def axis_style(ax):
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=.72)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(EDGE)
    ax.spines[["bottom", "left"]].set_linewidth(.75)
    ax.tick_params(length=3, width=.7, color=EDGE, labelcolor=MUTED, pad=4)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def log_time(ax, limits, ticks):
    ax.set_xscale("log")
    ax.set_xlim(limits)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_locator(NullLocator())


def guide(ax, front, x, y, label="Pareto front"):
    ordered = sorted(front, key=lambda p: getattr(p, x))
    return ax.plot([getattr(p, x) for p in ordered], [getattr(p, y) for p in ordered],
                   color=FRONT, lw=1.15, ls=(0, (4, 3)), zorder=2, label=label)[0]


def dot(ax, p, x, y, front, area=52, marker="o"):
    emphasized = p.method == "wg"
    on_front = p.method in front
    face = PRIMARY if emphasized else FRONT if on_front else NEUTRAL
    edge = PAPER if emphasized or on_front else PALE
    ax.scatter(getattr(p, x), getattr(p, y), s=area, marker=marker, facecolor=face,
               edgecolor=edge, linewidth=.9, zorder=5 if on_front else 4)


def label(ax, p, x, y, xytext, name=None, *, ha="left", fs=9, faint=False, boxed=False):
    color = PRIMARY if p.method.startswith("wg") else MUTED if faint else INK
    ax.annotate(name or NAME[p.method], (getattr(p, x), getattr(p, y)), xytext, textcoords="data",
                ha=ha, va="center", fontsize=fs, color=color,
                fontweight="semibold" if p.method.startswith("wg") else "normal",
                arrowprops=dict(arrowstyle="-", color=PALE, lw=.68, shrinkA=3, shrinkB=7),
                bbox=dict(facecolor=PAPER, edgecolor="none", pad=1.5, alpha=.95) if boxed else None,
                zorder=6)


def plot_synthetic(ax, points, compact=False):
    axis_style(ax)
    log_time(ax, (.017, .52), [.02, .05, .10, .20, .40])
    ax.set_ylim(.832, 1.017)
    ax.set_yticks([.85, .90, .95, 1.00])
    ax.set_xlabel("Median time (s, log scale) ↓")
    ax.set_ylabel("Full instance ARI ↑")
    front = pareto(points, TIME_ARI)
    ids = {p.method for p in front}
    guide(ax, front, "seconds", "ari")
    layout = {
        "wg": (.263, 1.008, "right"),
        "hdb": (.0285, .971, "left"),
        "tv": (.097, .911, "left"),
        "two": (.048, .894, "right"),
        "pca": (.057, .872, "right"),
        "smce": (.318, .848, "center"),
    }
    scale = 235 if compact else 255
    for p in points:
        dot(ax, p, "seconds", "ari", ids, area=scale * p.line_iou)
        x, y, side = layout[p.method]
        label(ax, p, "seconds", "ari", (x, y), ha=side, fs=8.2 if compact else 9,
              faint=p.method not in ids)
    sizes = [0.25, 0.60, 1.00]
    handles = [ax.scatter([], [], s=scale * s, facecolor=PAPER, edgecolor=PALE, linewidth=.85) for s in sizes]
    ax.legend(handles, [f"{s:.2f}" for s in sizes], title="Bubble area ∝ 1D IoU", ncol=3,
              bbox_to_anchor=(.985, .555), loc="center right", frameon=True, edgecolor="none", facecolor=PAPER,
              framealpha=.94, fontsize=7.2 if compact else 7.8, title_fontsize=7.5 if compact else 8.2,
              handletextpad=.3, columnspacing=.65, borderpad=.25, labelcolor=MUTED)
    ax.add_artist(Line2D([.764, .816], [.70, .70], transform=ax.transAxes,
                         color=FRONT, lw=1.15, ls=(0, (4, 3)), clip_on=False))
    ax.text(.835, .70, "Pareto front", transform=ax.transAxes, color=MUTED, fontsize=8.1, va="center")


def plot_shift(ax, points, start, compact=False):
    axis_style(ax)
    log_time(ax, (.058, 25), [.08, .2, .5, 1, 2, 5, 10, 20])
    ax.set_ylim(-.006, .231)
    ax.set_yticks([0., .05, .10, .15, .20])
    ax.set_xlabel("Median fit CPU time (s, log scale) ↓")
    ax.set_ylabel("Mixed-instance ARI ↑")
    front = pareto(points, TIME_ARI)
    ids = {p.method for p in front}
    line = guide(ax, front, "seconds", "ari", "Voxel Pareto front")
    finish = next(p for p in points if p.method == "wg")
    ax.annotate("", (finish.seconds, finish.ari), (start.seconds, start.ari),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=14, linewidth=1.75,
                                linestyle=(0, (5, 3)), color=PRIMARY, shrinkA=6, shrinkB=7), zorder=3)
    ax.scatter(start.seconds, start.ari, marker="D", s=58, edgecolor=PRIMARY, facecolor=PAPER,
               linewidth=1.35, zorder=5)
    places = {
        "hdb": (.069, .055, "left"),
        "pca": (.12, .098, "left"),
        "two": (.155, .013, "left"),
        "tv": (.27, .079, "left"),
        "smce": (.79, .043, "left"),
        "wg": (6.15, .217, "right"),
    }
    for p in points:
        x, y, side = places[p.method]
        dot(ax, p, "seconds", "ari", ids, area=76 if p.method == "wg" else 48, marker="D" if p.method == "wg" else "o")
        label(ax, p, "seconds", "ari", (x, y), ha=side, fs=8.2 if compact else 9, faint=p.method not in ids,
              name="Waveguide · voxel" if p.method == "wg" else None)
    label(ax, start, "seconds", "ari", (19.8, .016), ha="right", fs=8.2 if compact else 9)
    ax.text(8.45, .126, "+0.1552 ARI\n2.03× paired speedup", ha="right", va="center", color=PRIMARY,
            fontsize=8.5 if compact else 9.4, fontweight="semibold", linespacing=1.4,
            bbox=dict(facecolor=PAPER, edgecolor="none", pad=2, alpha=.96), zorder=6)
    ax.legend(handles=[line], loc="upper left", bbox_to_anchor=(.01, .985), frameon=False,
              fontsize=8.3, labelcolor=MUTED, handlelength=2.6)


def plot_dimension(ax, points, compact=False):
    axis_style(ax)
    ax.set_xlim(-3, 105)
    ax.set_ylim(-3, 105)
    if not compact:
        ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_xlabel("Edge/face points labeled 3D (%) ↓")
    ax.set_ylabel("3D interior recall (%) ↑")
    ax.plot([0, 100], [0, 100], color=PALE, lw=.9, ls=(0, (2, 3)), zorder=1)
    ax.text(34, 34, r"$y=x$", rotation=28 if compact else 45, va="center", ha="center", color=MUTED, fontsize=8,
            bbox=dict(facecolor=PAPER, edgecolor="none", alpha=.93, pad=.9), zorder=3)
    front = pareto(points, FPR_RECALL)
    ids = {p.method for p in front}
    guide(ax, front, "false_3d_pct", "recall_3d_pct")
    wg_label_x, wg_label_y = (28, 62) if compact else (24, 67)
    names = {
        "tv": (14, 2, "Tensor Voting + SC"),
        "smce": (20.0, 12.7, "SMCE-local"),
        "wg": (wg_label_x, wg_label_y, "Waveguide v1.0\nTPR − FPR  +22.98 pp\nMacro F1  0.3686"),
    }
    for p in points:
        dot(ax, p, "false_3d_pct", "recall_3d_pct", ids, area=75 if p.method == "wg" else 29,
            marker="D" if p.method == "wg" else "o")
        if p.method in names:
            gx, gy, name = names[p.method]
            label(ax, p, "false_3d_pct", "recall_3d_pct", (gx, gy), name,
                  fs=7.7 if compact else 8.7, boxed=p.method == "wg")

    bounds = (84.7, 91.4, 88.4, 97.3)
    ax.add_patch(Rectangle((bounds[0], bounds[2]), bounds[1] - bounds[0], bounds[3] - bounds[2],
                           fill=False, ec=PALE, lw=.7, ls=(0, (3, 2)), zorder=3))
    inset = ax.inset_axes((.58, .082, .40, .325), zorder=9)
    inset.set_facecolor(PAPER)
    inset.set_xlim(bounds[:2])
    inset.set_ylim(bounds[2:])
    inset.plot([84.7, 91.4], [84.7, 91.4], color=PALE, lw=.62, ls=(0, (2, 3)), zorder=1)
    inset.set_xticks([85, 88, 91])
    inset.set_yticks([89, 93, 97])
    inset.tick_params(axis="both", labelsize=6.1 if compact else 6.7, length=2, color=EDGE, labelcolor=MUTED, pad=1.6)
    inset.set_title("High-recall region", fontsize=7 if compact else 8, color=MUTED, loc="left", pad=3)
    for spine in inset.spines.values():
        spine.set_color(EDGE)
        spine.set_linewidth(.6)
    labels = {"pca": (84.98, 93.02, "left", "PCA SC"), "local_pca": (91.14, 89.07, "right", "Pointwise PCA"),
              "two": (90.98, 96.35, "right", "TWO-NN")}
    for p in points:
        if p.method in labels:
            px, py, align, text = labels[p.method]
            dot(inset, p, "false_3d_pct", "recall_3d_pct", ids, area=25)
            label(inset, p, "false_3d_pct", "recall_3d_pct", (px, py), text,
                  ha=align, fs=6.25 if compact else 6.9, faint=p.method not in ids)


def plot_failures(ax, depth, compact=False):
    axis_style(ax)
    ax.xaxis.grid(False)
    counts = [sum(x < 1.0 for x in depth), sum(1.0 <= x < 1.5 for x in depth)]
    total = len(depth)
    assert sum(counts) == total
    cumulative = np.cumsum(counts)
    ax.bar([0, 1], counts, width=.48, color=("#426C83", "#8CAABD"), zorder=3)
    ax.set_xlim(-.56, 1.59)
    ax.set_ylim(0, 1.1 * total)
    ax.set_yticks([0, 5, 10, 15, 20, 25, total])
    ax.set_xticks([0, 1], ["Shallow depth\n" + r"$d_{90}/p_0 < 1.0$",
                           "Critical depth\n" + r"$1.0 \leq d_{90}/p_0 < 1.5$"])
    ax.tick_params(axis="x", length=0, pad=7)
    ax.set_ylabel("Parts with zero 3D recall")
    right = ax.secondary_yaxis("right", functions=(lambda count: 100 * count / total,
                                                   lambda pct: total * pct / 100))
    right.set_yticks([0, 20, 40, 60, 80, 100])
    right.set_ylabel("Cumulative share (%)", color=AMBER)
    right.tick_params(axis="y", length=3, color=EDGE, labelcolor=AMBER)
    right.spines[["top", "bottom", "left"]].set_visible(False)
    right.spines["right"].set_color(EDGE)
    ax.axhline(.8 * total, lw=.85, ls=(0, (4, 3)), color=AMBER, alpha=.55, zorder=2)
    ax.plot([0, 1], cumulative, color=AMBER, lw=1.65, marker="o", markersize=5.3,
            markeredgecolor=PAPER, markeredgewidth=.7, zorder=5)
    for i, (count, running_total) in enumerate(zip(counts, cumulative)):
        ax.text(i, count + .47, f"{count}", ha="center", va="bottom", color=INK,
                fontsize=10.2 if compact else 11, fontweight="semibold")
        pct = "100%" if running_total == total else f"{100 * running_total / total:.1f}%"
        ax.annotate(pct, (i, running_total), xytext=(14, 9), textcoords="offset points", ha="left",
                    va="bottom", color=AMBER, fontsize=8.1 if compact else 9, fontweight="semibold",
                    zorder=6, bbox=dict(facecolor=PAPER, edgecolor="none", alpha=.96, pad=.65))


def headline(fig, title, subtitle, footnote, left=.124):
    fig.text(left, .942, title, fontweight="semibold", fontsize=16, color=INK, va="top")
    fig.text(left, .883, subtitle, fontsize=9.4, color=MUTED, va="top")
    if footnote:
        fig.text(left, .042, footnote, fontsize=7.6, color=MUTED, va="bottom", linespacing=1.35)


def independent(title, sub, note, plot, *, right=.965, bottom=.194):
    fig, ax = plt.subplots(figsize=(7.6, 4.88))
    fig.subplots_adjust(left=.124, right=right, top=.810, bottom=bottom)
    headline(fig, title, sub, note)
    plot(ax)
    return fig


def plot_joint(voxel):
    keys = [key for key, _ in JOINT]
    complete = [p for p in voxel if has_metrics(p, keys)]
    front = {p.method for p in pareto(complete, JOINT)}
    ordered = sorted(complete, key=lambda p: -p.ari)
    values = np.array([[getattr(p, k) for k in keys] for p in ordered])
    oriented = values.copy()
    oriented[:, 0] = np.log10(oriented[:, 0])
    oriented *= [sense for _, sense in JOINT]
    scaled = (oriented - oriented.min(axis=0)) / np.ptp(oriented, axis=0)

    fig = plt.figure(figsize=(9.3, 5.85))
    fig.text(.091, .949, "Joint ABC Pareto comparison", color=INK, fontsize=17.5,
             fontweight="semibold", va="top")
    fig.text(.935, .936, "SUPPLEMENTARY FIGURE", ha="right", va="top", color=MUTED, fontsize=8.3)
    fig.text(.091, .894, f"Five objectives on the same 60 voxel inputs · {len(front)}/{len(complete)} complete methods are non-dominated",
             color=MUTED, fontsize=9.8, va="top")
    ax = fig.add_axes((.14, .448, .76, .306))
    axis_positions = np.arange(len(keys))
    ax.set_xlim(-.12, axis_positions[-1] + .12)
    ax.set_ylim(-.035, 1.045)
    ax.spines[:].set_visible(False)
    ax.yaxis.set_visible(False)
    ax.set_xticks(axis_positions, ["CPU time ↓\n(log scale)", "Instance ARI ↑", "Dimension\nmacro F1 ↑",
                                  "False 3D labels ↓", "3D recall ↑"])
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=13, labelcolor=INK, labelsize=9.0)
    ax.axhspan(.985, 1.012, color=GRID, alpha=.65, zorder=0)
    ax.axhspan(-.012, .015, color=GRID, alpha=.65, zorder=0)
    ax.vlines(axis_positions, 0, 1, color=EDGE, linewidth=.9, zorder=2)
    ax.text(-.085, .996, "Better", color=MUTED, ha="right", va="center", fontsize=8)
    ax.text(-.085, .003, "Worse", color=MUTED, ha="right", va="center", fontsize=8)
    for p, levels in zip(ordered[::-1], scaled[::-1]):
        color, marker = JOINT_STYLE[p.method]
        ax.plot(axis_positions, levels, color=color, marker=marker, lw=2.25 if p.method == "wg" else 1.35,
                alpha=1. if p.method in front else .35, markersize=6.3, markeredgecolor=PAPER,
                markeredgewidth=.85, zorder=5 if p.method == "wg" else 4)

    table = fig.add_axes((.091, .118, .84, .265))
    table.set_xlim(0, 1)
    table.set_ylim(-.4, 6.2)
    table.axis("off")
    positions = (.06, .43, .555, .695, .84, .985)
    headers = ("Method", "CPU time (s)", "Instance ARI", "Dim. macro F1", "False 3D (%)", "3D recall (%)")
    for i, (x, h) in enumerate(zip(positions, headers)):
        table.text(x, 5.85, h, ha="left" if i == 0 else "right", va="center", fontsize=8.55,
                   fontweight="semibold", color=INK)
    table.hlines(5.4, 0, 1, color=EDGE, linewidth=.8)
    for i, p in enumerate(ordered):
        y = 4.89 - i * 1.05
        color, marker = JOINT_STYLE[p.method]
        if i % 2 == 0:
            table.axhspan(y - .43, y + .43, color="#F2F6F7", zorder=0)
        table.scatter(.031, y, s=28, marker=marker, facecolor=color, edgecolor=PAPER, linewidth=.72, zorder=5)
        data = (NAME[p.method], f"{p.seconds:.4f}", f"{p.ari:.4f}", f"{p.dimension_macro_f1:.4f}",
                f"{p.false_3d_pct:.2f}", f"{p.recall_3d_pct:.2f}")
        for j, (x, text) in enumerate(zip(positions, data)):
            table.text(x, y, text, ha="left" if j == 0 else "right", va="center", fontsize=8.8,
                       color=color if j == 0 else INK, fontweight="semibold" if p.method == "wg" else "normal")
    fig.text(.091, .069, "HDBSCAN lacks dimension predictions. Pointwise PCA lacks instance labels.",
             color=MUTED, fontsize=8.1)
    fig.text(.091, .038, "Axes use observed ranges with the better end at the top. Lines connect a method across different objectives.",
             color=MUTED, fontsize=8.1)
    return fig


def plot_atlas(plots):
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))
    fig.subplots_adjust(left=.099, right=.925, top=.828, bottom=.140, wspace=.34, hspace=.55)
    fig.text(.099, .960, "Waveguide Pareto atlas", fontsize=22, color=INK, fontweight="semibold", va="top")
    fig.text(.099, .909, "Synthetic benchmark and the matched 60-part ABC voxel study", fontsize=12, color=MUTED, va="top")
    panel_titles = ("A  Runtime, ARI and thin-structure IoU", "B  Shift from uniform to voxel sampling",
                    "C  3D recall and boundary mislabeling", "D  Depth groups among missed volumes")
    for ax, name, draw in zip(axes.flat, panel_titles, plots):
        ax.text(0, 1.052, name, transform=ax.transAxes, fontsize=12.2, color=INK,
                fontweight="semibold", va="bottom")
        draw(ax, compact=True)
    fig.text(.099, .076, "A–C  Dashed blue lines trace the measured non-dominated points.  B  The 2.03× speedup is the median of per-part ratios.",
             color=MUTED, fontsize=8.65)
    fig.text(.099, .053, "B  ABC reference IDs distinguish B-rep entities, including smoothly joined faces (median 54 entities per part).",
             color=MUTED, fontsize=8.65)
    fig.text(.099, .030, r"D  $d_{90}$ is P90 interior depth and $p_0$ is nominal voxel spacing. The bars describe all 29 zero-recall parts.",
             color=MUTED, fontsize=8.65)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "figures")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 9.1,
                         "axes.labelsize": 9.2, "xtick.labelsize": 8.25, "ytick.labelsize": 8.25,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "axes.facecolor": PAPER, "figure.facecolor": PAPER, "savefig.facecolor": PAPER})
    synthetic = read_points(DATA / "synthetic.csv")
    abc_input = read_points(DATA / "abc.csv")
    start = next(p for p in abc_input if p.method == "wg_uniform")
    abc_voxel = [p for p in abc_input if p.method != "wg_uniform"]
    times = [p for p in abc_voxel if has_metrics(p, ("seconds", "ari"))]
    dimensions = [p for p in abc_voxel if has_metrics(p, ("false_3d_pct", "recall_3d_pct"))]
    with (DATA / "abc_zero_recall_depth.csv").open() as f:
        depth = [float(row["depth_p90_over_nominal"]) for row in csv.DictReader(f)]
    write_membership(args.out, synthetic, abc_voxel)

    plots = (lambda ax, compact: plot_synthetic(ax, synthetic, compact),
             lambda ax, compact: plot_shift(ax, times, start, compact),
             lambda ax, compact: plot_dimension(ax, dimensions, compact),
             lambda ax, compact: plot_failures(ax, depth, compact))
    atlas = plot_atlas(plots)
    atlas.savefig(args.out / "Waveguide_Pareto_Atlas.png", dpi=245)
    atlas.savefig(args.out / "Waveguide_Pareto_Atlas.pdf")
    atlas.savefig(args.out / "Waveguide_Pareto_Atlas.svg")

    standalone = [
        ("01_Synthetic_Bubble_Pareto", independent(
            "Speed, clustering and thin-structure recovery", "Six synthetic mixed-dimensional validation cases",
            "Timing medians follow the supplied figure specification. The frontier uses time and ARI only.",
            lambda ax: plot_synthetic(ax, synthetic))),
        ("02_ABC_Sampling_Shift_Pareto", independent(
            "A shift in the speed–accuracy trade-off", "ABC 60-part mixed-input benchmark · uniform to regular voxel centers",
            "The arrow connects medians of fit CPU time. The 2.03× speedup is the median of per-part time ratios.",
            lambda ax: plot_shift(ax, times, start))),
        ("03_ABC_Dimension_Pareto", independent(
            "3D recall and boundary mislabeling", "ABC 60-part regular-voxel benchmark · fixed operating points",
            "The diagonal marks equal recall and false-3D rates. The inset separates the high-recall methods.",
            lambda ax: plot_dimension(ax, dimensions), bottom=.175)),
        ("04_ABC_Zero_Recall_Depth_Pareto", independent(
            "Depth groups among zero-recall parts", "29 zero-recall parts in the ABC regular-voxel benchmark",
            r"$d_{90}$ is the 90th-percentile interior depth. $p_0$ is the nominal voxel spacing.",
            lambda ax: plot_failures(ax, depth), right=.860, bottom=.193)),
        ("05_ABC_Joint_Pareto", plot_joint(abc_voxel)),
    ]
    with PdfPages(args.out / "Waveguide_Pareto_Figures.pdf", metadata={"Title": "Waveguide Pareto figures"}) as pdf:
        pdf.savefig(atlas)
        plt.close(atlas)
        for name, fig in standalone:
            for extension in ("pdf", "svg", "png"):
                fig.savefig(args.out / f"{name}.{extension}", dpi=300)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Rendered five single figures, a four-panel overview and a six-page vector PDF to {args.out}")


if __name__ == "__main__":
    main()
