"""Produce the manuscript's vector figures from staged evidence."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon
import numpy as np
import pandas as pd


INK = "#20343c"
MUTED = "#637781"
GRID = "#d8e3e7"
BLUE = "#236b91"
GREEN = "#118372"
ORANGE = "#b8512d"
PURPLE = "#7b528f"
GREY = "#a5afb3"


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": MUTED,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .72,
        "axes.titleweight": "semibold",
    })
    ART.mkdir(parents=True, exist_ok=True)


def export(fig, name):
    for extension in ("pdf", "svg"):
        fig.savefig(ART / f"{name}.{extension}", bbox_inches="tight", pad_inches=.07)
    plt.close(fig)


def arrow(ax, a, b, color=INK):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11,
                                 color=color, lw=1.15, shrinkA=0, shrinkB=0, zorder=6))


def operator():
    fig, axes = plt.subplots(1, 3, figsize=(8.65, 2.75), layout="constrained")
    for ax, title in zip(axes, ("A  Directional step", "B  Chord support", "C  Interior witnesses")):
        ax.set_title(title, loc="left", fontsize=10.3)
        ax.set_aspect("equal")
        ax.set_axis_off()

    ax = axes[0]
    rng = np.random.default_rng(391)
    samples = np.linspace(.12, 4.55, 38)
    curve = lambda x: .23 + .082 * x*x
    cloud = curve(samples) + rng.normal(0., .086, len(samples))
    ax.scatter(samples, cloud, s=11, color=BLUE, alpha=.72, edgecolors="none")
    along = np.linspace(.24, 2.2, 29)
    ax.plot(along, curve(along), lw=1.8, color=BLUE, zorder=3)
    center = np.array([2.2, curve(2.2)])
    direction = np.array([1., .164 * center[0]])
    direction /= np.linalg.norm(direction)
    lateral = np.array([-direction[1], direction[0]])
    window = np.vstack((center, center + 1.72 * direction + .50 * lateral,
                        center + 1.72 * direction - .50 * lateral))
    ax.add_patch(Polygon(window, closed=True, facecolor=GREEN, alpha=.11, edgecolor=GREEN, lw=1.0))
    arrow(ax, center, center + 1.05 * direction, GREEN)
    anchor = np.array([2.27, curve(2.27) - .13])
    ax.scatter(*center, color=GREEN, s=24, zorder=8, edgecolor="white", linewidth=.5)
    ax.scatter(*anchor, color=INK, s=13, zorder=8)
    ax.annotate(r"center $z_t$", center, xytext=(.86, .93),
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=.65), fontsize=8.5)
    ax.annotate(r"anchor $a_t$", anchor, xytext=(2.15, .02),
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=.65), fontsize=8.5)
    ax.text(3.10, .58, r"heading $v_t$", color=GREEN, fontsize=8.5)
    ax.annotate("forward corridor", center + 1.28*direction+.36*lateral,
                xytext=(2.05, 1.69), arrowprops=dict(arrowstyle="-", color=GREEN, lw=.65),
                color=GREEN, fontsize=8.3)
    ax.set(xlim=(-.02, 4.65), ylim=(-.10, 2.08))

    ax = axes[1]
    a = np.array([.65, .36])
    b = np.array([1.23, -.15])
    c = np.array([1.39, 1.16])
    seed = np.array([.96, .48])
    p = np.array([.30, 1.01])
    q = np.array([1.73, .38])
    r = np.array([1.57, -.28])
    patch = np.array([p, q, r, [.13, .28]])
    wall = np.array([[.81, -.16], [1.64, .30], [1.41, 1.53], [.59, 1.04]])
    ax.add_patch(Polygon(wall, facecolor=ORANGE, alpha=.12, edgecolor=ORANGE, lw=.9))
    ax.add_patch(Polygon(patch, facecolor=BLUE, alpha=.17, edgecolor=BLUE, lw=.9))
    for v, color in ((a, BLUE), (b, BLUE), (c, ORANGE)):
        arrow(ax, seed, v, color)
        ax.scatter(*v, s=21, color=color, zorder=7)
    ax.scatter(*seed, s=29, color=INK, zorder=7)
    ax.plot([a[0], b[0]], [a[1], b[1]], c=GREEN, lw=1.5, zorder=5)
    ax.plot([a[0], c[0]], [a[1], c[1]], c=ORANGE, lw=1.25, ls="--", zorder=5)
    ts = np.array([.25, .5, .75])
    supported = (1 - ts[:, None])*a + ts[:, None]*b
    missing = (a+c)/2
    ax.scatter(*supported.T, color=GREEN, zorder=7, s=17, linewidth=.4, edgecolor="white")
    ax.scatter(*missing, marker="x", zorder=7, color=ORANGE, s=26, linewidth=1.2)
    ax.text(.055, -.22, "supported chord", color=GREEN, fontsize=8.3, ha="left")
    ax.text(.08, 1.29, "unsupported query", color=ORANGE, fontsize=8.2)
    ax.set(xlim=(-.10, 1.91), ylim=(-.35, 1.72))

    ax = axes[2]
    vertex = np.vstack((np.zeros(3), np.eye(3)))
    screen = np.array([[1., -.90, -.06], [.0, -.55, 1.05]])
    ortho = np.linalg.qr(screen.T)[0].T
    # Match the screen orientations while retaining an orthonormal projection.
    ortho *= np.sign(np.sum(ortho*screen, axis=1))[:, None]
    proj = lambda v: np.asarray(v) @ ortho.T
    v = proj(vertex)
    face = v[[0, 1, 3]]
    ax.add_patch(Polygon(face, facecolor=BLUE, edgecolor="none", alpha=.09))
    for i in range(4):
        for j in range(i+1, 4):
            xy = v[[i, j]]
            ax.plot(*xy.T, c=BLUE, lw=.88, alpha=.8, zorder=2,
                    linestyle="--" if (i, j) == (1, 2) else "-")
    rho = 1/(3+np.sqrt(3))
    center = proj(np.full(3, rho))
    ax.add_patch(plt.Circle(center, rho, facecolor=GREEN, alpha=.14, edgecolor=GREEN, lw=1.15, zorder=4))
    azimuth = np.arange(28)*np.pi*(3-np.sqrt(5))
    z = 1-2*(np.arange(28)+.5)/28
    dirs = np.column_stack((np.sqrt(1-z*z)*np.cos(azimuth), np.sqrt(1-z*z)*np.sin(azimuth), z))
    checks = center + .96*rho*proj(dirs)
    ax.scatter(*checks.T, s=6.5, color=GREEN, zorder=5, edgecolor="none")
    ax.scatter(*v.T, color=BLUE, s=21, zorder=6, edgecolor="white", linewidth=.42)
    ax.annotate("inball stencil", center + [.04, .07], xytext=(.25, .78),
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=.65), color=GREEN, fontsize=8.6)
    ax.annotate("probe simplex", v[2], xytext=(-.68, -.63),
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=.65), fontsize=8.6)
    ax.set(xlim=(-.92, .91), ylim=(-.74, 1.03))
    export(fig, "operator")


def cad():
    geometry = json.loads((DATA / "cad_section.json").read_text())
    frame = geometry["plot_section"]
    basis = np.array([frame[k] for k in ("horizontal", "vertical", "slice_normal")])
    cut_center = np.array(geometry["rod_tip_contact_mm"])
    with np.load(DATA / "cad_grid_contact_0.npz", allow_pickle=False) as cloud:
        truth = cloud["truth"]
        xy = (cloud["canonical"] - cut_center) @ basis.T
        labels = [truth, cloud["Waveguide_labels"], cloud["HDBSCAN_labels"]]
    view = (truth != 1) & (np.abs(xy[:, 2]) <= 7.5)
    stats = pd.read_csv(DATA / "cad_assembly.csv").query(
        "sampling == 'grid' and pose == 'contact' and trial == 0").set_index("method")
    fig, axes = plt.subplots(1, 3, figsize=(8.65, 3.15), sharey=True, layout="constrained")
    for index, (ax, predicted) in enumerate(zip(axes, labels)):
        name = ("CAD reference", "Waveguide", "HDBSCAN")[index]
        for key in ("base", "rod_contact"):
            for edge in frame[key]:
                ax.plot(*np.asarray(edge).T, color=MUTED, lw=.64, zorder=1, alpha=.72)
        if index == 0:
            color = np.where(truth == 0, ORANGE, BLUE)
        else:
            row = stats.loc[name]
            rod, body = int(row.rod_main_label), int(row.base_main_label)
            color = np.full(len(predicted), GREY, dtype="<U7")
            if rod == body:
                color[predicted == rod] = PURPLE
            else:
                color[predicted == rod] = ORANGE
                color[predicted == body] = BLUE
        for group, size in ((2, 10), (0, 18)):
            select = view & (truth == group)
            ax.scatter(*xy[select, :2].T, c=color[select], s=size, ec="none", alpha=.91,
                       zorder=2 + (group == 0))
        ax.set(xlim=(-14, 38), ylim=(-23, 31), xticks=(-10, 0, 15, 30), yticks=(-20, 0, 20))
        ax.axhline(0, color=GRID, lw=.63, zorder=0)
        ax.set_title(f"{'ABC'[index]}  {name}", fontsize=10.1, loc="left")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Section coordinate (mm)", fontsize=8.7)
    axes[0].set_ylabel("Section coordinate (mm)", fontsize=8.7)
    handles = [Line2D([], [], marker="o", linestyle="none", color=k, label=l, ms=5)
               for k, l in ((ORANGE, "Rod instance"), (BLUE, "Base instance"),
                            (PURPLE, "Combined instance"), (GREY, "Other label"))]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, fontsize=8.2, frameon=False,
               handletextpad=.26, columnspacing=1.3)
    export(fig, "cad_contact")


def mixed_contacts():
    contact = pd.read_csv(DATA / "mixed_contact.csv").query("pose == 'contact'")
    compare = ("Waveguide V1", "PCA tangent graph + HDBSCAN")
    paired = contact.pivot(index="id", columns="method", values="line_near_in_solid_cluster")
    paired = paired.loc[:, compare].sort_values(compare[1])
    boot = pd.read_csv(DATA / "geometry_pair_tests.csv")
    boot = boot.query("suite == 'contacts' and pose == 'contact'").set_index(["comparator", "metric"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.55, 2.85), layout="constrained",
                               gridspec_kw={"width_ratios": [1, 1.43]})
    offsets = np.linspace(-.08, .08, len(paired))
    for i, row in enumerate(paired.to_numpy()):
        x = np.array([0, 1]) + offsets[i]
        a.plot(x, 100*row, color=GREY, lw=.75, alpha=.8, zorder=2)
        a.scatter(x, 100*row, s=19, c=[GREEN, BLUE], edgecolor="white", linewidth=.3, zorder=3)
    a.set_title("A  Near-end merge error by body", loc="left", fontsize=10.2)
    a.set(xticks=(0,1), xticklabels=("Waveguide", "Tangent graph\n+ HDBSCAN"),
          xlim=(-.30,1.33), ylim=(-7,106), yticks=(0,25,50,75,100))
    a.set_ylabel("Near-end samples merged (%)")
    a.set_axisbelow(True)
    a.grid(axis="y", color=GRID, lw=.7)
    metrics = ["instance_ari", "line_near_in_solid_cluster"]
    yy = [1, 0]
    for y, metric, color in zip(yy, metrics, (BLUE, GREEN)):
        row = boot.loc[("PCA tangent graph + HDBSCAN", metric)]
        diff, low, high = row.mean_delta, row.ci95_low, row.ci95_high
        b.errorbar(diff, y, xerr=[[diff-low],[high-diff]], fmt="o", color=color,
                   elinewidth=1.7, capsize=3.4, markersize=5)
    b.set_title("B  Paired differences", loc="left", fontsize=10.2)
    b.axvline(0, color=MUTED, lw=.85, linestyle="--", zorder=0)
    b.set(xlim=(-.74,.25), ylim=(-.44,1.47), yticks=yy,
          yticklabels=("Instance ARI", "Near-end error fraction"), xlabel="Waveguide minus tangent-graph baseline")
    b.set_axisbelow(True)
    b.grid(axis="x", color=GRID, lw=.7)
    export(fig, "mixed_contact")


def abc():
    p = pd.read_csv(DATA / "abc_parts.csv")
    p = p.query("method == 'Waveguide V1'").pivot(index="id", columns="sampler", values="instance_ari")
    table = pd.read_csv(DATA / "abc_sampling.csv")
    benchmark = pd.read_csv(DATA / "abc_benchmark.csv")
    grid = benchmark.query("suite == 'abc' and sampler == 'grid'").set_index("method")
    means = table.query("method == 'Waveguide V1'").set_index("sampler")
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.95), layout="constrained",
                             gridspec_kw={"width_ratios": [1.,1.21,.94]})
    a, b, c = axes
    lim = max(.40, 1.035 * float(p[["uniform","grid"]].max().max()))
    low = min(-.03, float(p[["uniform","grid"]].min().min())-.01)
    a.plot([low,lim], [low,lim], color=MUTED, linestyle="--", lw=.8)
    a.scatter(p.uniform, p.grid, color=GREEN, alpha=.70, s=17, linewidth=.30, edgecolor="white")
    a.set_xlim(low, lim)
    a.set_ylim(low, lim)
    a.set_title("A  Paired instance scores", loc="left", fontsize=10.2)
    a.set(xlabel="Uniform-interior ARI", ylabel="Grid-interior ARI")
    a.set_aspect("equal", adjustable="box")
    options = [
        ("Waveguide V1", "WG", GREEN, "D", (6, -3)),
        ("Tensor Voting", "Tensor voting", BLUE, "o", (7, 0)),
        ("SMCE-local", "SMCE", PURPLE, "s", (9, 5)),
        ("PCA spectral auto", "PCA spectral", ORANGE, "o", (-71, -12)),
        ("TWO-NN auto", "TWO-NN", "#976a27", "^", (-52, 5)),
    ]
    for method, label, col, marker, offset in options:
        r = grid.loc[method]
        pair = (100 * r.false_3d_boundary_rate, 100 * r.recall_d3)
        b.scatter(*pair, marker=marker, color=col, s=35, edgecolor="white", linewidth=.45, zorder=5)
        b.annotate(label, pair, xytext=offset, textcoords="offset points", color=col, fontsize=8.2)
    b.plot([0,100],[0,100], color=MUTED, ls="--", lw=.75, alpha=.85)
    b.set(xlim=(-3,104), ylim=(-4,108), xlabel="Edge/face points labeled 3D (%)",
          ylabel="Volume recall (%)", xticks=(0,25,50,75,100), yticks=(0,25,50,75,100))
    b.set_title("B  Volume discrimination", loc="left", fontsize=10.2)
    order = ["uniform", "grid", "jitter"]
    height = means.loc[order, "recall_d3"].to_numpy()*100
    c.bar(np.arange(3), height, width=.59, color=[GREY, GREEN, "#60a698"], zorder=3)
    for j, val in enumerate(height):
        c.text(j, val+1.65, f"{val:.1f}", ha="center", color=INK, fontsize=8.6)
    c.set(xticks=range(3), xticklabels=("Uniform","Grid","Jittered\ngrid"),
          ylim=(0,47), yticks=(0,10,20,30,40), ylabel="WG volume recall (%)")
    c.set_title("C  Coverage sensitivity", loc="left", fontsize=10.2)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.68)
        ax.tick_params(labelsize=8.4)
    export(fig, "abc_sampling")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="Extracted source/data directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    DATA, ART = args.evidence, args.out
    setup()
    operator()
    cad()
    mixed_contacts()
    abc()
