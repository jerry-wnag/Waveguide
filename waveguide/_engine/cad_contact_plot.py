"""Render the same CAD contact section against the two instance predictions."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from waveguide._engine.cad_contact_geometry import OUT


ROD = "#c64927"
BASE = "#1b6d96"
MIXED = "#75449c"
OTHER = "#9b9da5"
SLAB_HALF_WIDTH_MM = 7.5


def plot(directory):
    geometry = json.loads((directory / "contact_geometry.json").read_text())
    frame = geometry["plot_section"]
    center = np.asarray(geometry["rod_tip_contact_mm"])
    section = np.array([frame["horizontal"], frame["vertical"], frame["slice_normal"]])
    with (directory / "contact_metrics.csv").open() as stream:
        metrics = {
            (row["pose"], row["method"]): row for row in csv.DictReader(stream)
            if row["sampling"] == "grid" and row["trial"] == "0"
        }
    plt.rcParams.update({"font.size": 10.7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#9a9ba2",
                         "pdf.fonttype": 42, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(2, 3, figsize=(10.3, 9.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=.13, right=.97, bottom=.14, top=.86, wspace=.14, hspace=.30)
    fig.text(.13, .955, "FreeCAD assembly contact", ha="left", fontsize=21, weight="bold")
    fig.text(.13, .923, "Same 5,404 samples and frozen parameters in both poses",
             ha="left", fontsize=11.3, color="#455260")

    for i, pose in enumerate(("separated", "contact")):
        with np.load(directory / f"grid_{pose}_0.npz", allow_pickle=False) as z:
            canonical = z["canonical"]
            truth = z["truth"]
            coordinates = (canonical - center) @ section.T
            view = (truth != 1) & (np.abs(coordinates[:, 2]) <= SLAB_HALF_WIDTH_MM)
            tip = (np.asarray(geometry[f"rod_tip_{pose}_mm"]) - center) @ section.T
            t2 = "Separated" if pose == "separated" else "Tangent"
            key = f"{pose}_rod_to_base_mm"
            fig.text(.047, .68 - i * .414, t2, rotation=90, va="center", ha="center",
                     fontsize=11, weight="bold")
            for j, method in enumerate(("CAD reference", "Waveguide", "HDBSCAN")):
                ax = axes[i, j]
                ax.set_aspect("equal", adjustable="box")
                ax.set_facecolor("#f8fafb")
                ax.set(xlim=(-18, 43), ylim=(-27, 38), xticks=[-15, 0, 15, 30],
                       yticks=[-20, 0, 20, 35])
                ax.tick_params(length=2.5, color="#727581", labelsize=8.6)
                ax.axhline(0, color="#e1e5eb", lw=.7, zorder=0)
                if i == 0:
                    ax.set_title(method, loc="left", weight="semibold", fontsize=12.2)
                for kind in ("base", f"rod_{pose}"):
                    for edge in frame[kind]:
                        xy = np.asarray(edge)
                        ax.plot(*xy.T, color="#8e9ba3", lw=.72, zorder=1)
                if method == "CAD reference":
                    colors = np.where(truth == 0, ROD, BASE)
                    note = f"Solid gap {geometry[key]:.2f} mm"
                    sample_distance = float(metrics[pose, "Waveguide"]["sample_gap_mm"])
                    subnote = f"Sample gap {sample_distance:.2f} mm"
                else:
                    labels = z[f"{method}_labels"]
                    row = metrics[pose, method]
                    rod_label = int(row["rod_main_label"])
                    base_label = int(row["base_main_label"])
                    colors = np.full(len(labels), OTHER)
                    if rod_label == base_label:
                        colors[labels == rod_label] = MIXED
                    else:
                        colors[labels == rod_label] = ROD
                        colors[labels == base_label] = BASE
                    note = f"Rod IoU {float(row['line_iou']):.3f}"
                    subnote = f"{row['clusters']} clusters in full cloud"
                for component, size in ((2, 13), (0, 23)):
                    select = view & (truth == component)
                    ax.scatter(*coordinates[select, :2].T, s=size, c=colors[select],
                               zorder=3 + (component == 0), linewidths=0, alpha=.93)
                if j == 0:
                    ax.scatter(tip[0], tip[1], s=72, marker="+", c="#1b2029", linewidth=.9, zorder=5)
                ax.text(.04, .05, f"{note}\n{subnote}", transform=ax.transAxes,
                        fontsize=9, va="bottom", ha="left", linespacing=1.35,
                        bbox=dict(facecolor="white", edgecolor="none", boxstyle="round,pad=.3",
                                  alpha=.9), zorder=6)
                if i == 1:
                    ax.set_xlabel("Section coordinate (mm)", fontsize=8.8)
    handles = [
        Line2D([], [], marker="o", linestyle="", color=color, label=label, markersize=6)
        for color, label in ((ROD, "Rod axis / main cluster"), (BASE, "Base / main cluster"),
                             (MIXED, "Merged main cluster"), (OTHER, "Other label"))
    ]
    handles.append(Line2D([], [], color="#8e9ba3", lw=.8, label="CAD section"))
    fig.legend(handles=handles, loc="lower center", ncols=3, frameon=False,
               bbox_to_anchor=(.53, .039), fontsize=9)
    fig.text(.13, .024, "Trial 0 without jitter. Points within 7.5 mm of the section are projected onto it.",
             fontsize=8.6, color="#455260", ha="left")
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"Waveguide_CAD_contact.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    plot(parser.parse_args().out)


if __name__ == "__main__":
    main()
