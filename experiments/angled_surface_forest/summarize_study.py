"""Summarize saved predictions without rerunning or tuning inference."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data_metrics import score
from .run_study import ARMS, digest_array, serializable, write_json, write_flat_csv


METRICS = ("ari", "macro_matched_iou", "near_crossing_matched_accuracy",
           "pair_merge_false_positive_rate", "pair_split_false_negative_rate",
           "n_clusters", "n_clusters_ge_2pct", "significant_fragmentation_count",
           "dim2_fraction", "false_volume_fraction", "wall_seconds", "cpu_seconds",
           "rays", "seeds", "frame_ray_wrong_anchor_fraction")


def mean_metrics(group):
    out = {}
    for key in METRICS:
        values = [r[key] for r in group if r.get(key) is not None]
        out[key] = float(np.mean(values)) if values else None
        if key in ("wall_seconds", "cpu_seconds", "rays", "seeds"):
            out[key + "_median"] = float(np.median(values)) if values else None
    return out


def paired(group, baseline="frozen_native"):
    by_case = {}
    for r in group:
        by_case.setdefault(r["case"], {})[r["arm"]] = r
    deltas, ratios, ray_ratios = [], [], []
    for case in by_case.values():
        if baseline not in case or "path_history" not in case:
            continue
        a, b = case[baseline], case["path_history"]
        deltas.append(b["ari"] - a["ari"])
        ratios.append(b["wall_seconds"] / a["wall_seconds"])
        ray_ratios.append(b["rays"] / a["rays"])
    d = np.asarray(deltas)
    return dict(n_cases=len(deltas), baseline=baseline,
                mean_ari_delta=float(d.mean()), median_ari_delta=float(np.median(d)),
                wins=int((d > 1e-10).sum()), ties=int((np.abs(d) <= 1e-10).sum()),
                losses=int((d < -1e-10).sum()), min_delta=float(d.min()), max_delta=float(d.max()),
                paired_wall_ratio_median=float(np.median(ratios)),
                paired_ray_ratio_median=float(np.median(ray_ratios)))


def validate(folder, rows):
    checks = 0
    for r in rows:
        with np.load(folder / "inputs" / (r["case"] + ".npz"), allow_pickle=False) as a:
            points, truth = a["points"], a["truth"]
            meta = json.loads((folder / "inputs" / (r["case"] + ".json")).read_text())
            meta["distance_to_intersection"] = a["distance_to_intersection"]
        with np.load(folder / "predictions" / (r["case"] + "__" + r["arm"] + ".npz"),
                     allow_pickle=False) as a:
            labels = a["labels"]
        assert digest_array(points) == r["input_sha256"]
        assert digest_array(labels) == r["prediction_sha256"]
        result = score(truth, labels, meta)
        for key in ("ari", "macro_matched_iou", "near_crossing_matched_accuracy",
                    "pair_merge_false_positive_rate", "pair_split_false_negative_rate"):
            assert abs(result[key] - r[key]) <= 1e-12, (r["case"], r["arm"], key)
        checks += 1
    return checks


def make_plot(rows, output):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7), sharex=True, sharey=True,
                             constrained_layout=True)
    colors = {"frozen_native": "#555555", "frozen_python": "#a3a3a3", "path_history": "#146cbd"}
    names = {"frozen_native": "Frozen WG (native)", "frozen_python": "Frozen WG (Python)",
             "path_history": "Path-conditioned prototype"}
    angles = [10, 20, 45, 90]
    for i, geometry in enumerate(("planes", "curved")):
        for j, noise in enumerate((0.0, 0.1)):
            ax = axes[i, j]
            for arm in ARMS:
                values = [[r["ari"] for r in rows if r["geometry"] == geometry
                           and r["noise_ratio"] == noise and r["angle_deg"] == angle
                           and r["arm"] == arm] for angle in angles]
                mean = np.asarray([np.mean(v) for v in values])
                ax.plot(angles, mean, marker="o", color=colors[arm], label=names[arm],
                        linestyle=":" if arm == "frozen_python" else "-",
                        linewidth=1.5 if arm == "frozen_python" else 2)
                if arm != "frozen_python":
                    for angle, points in zip(angles, values):
                        ax.scatter(np.full(len(points), angle), points, s=17,
                                   color=colors[arm], alpha=0.32)
            ax.set_title(f"{'Two planes' if geometry == 'planes' else 'Two curved developable strips'} | RMS noise {noise:g}h")
            ax.set_xticks(angles)
            ax.set_ylim(-0.025, 1.025)
            ax.grid(alpha=0.16)
            if i == 1:
                ax.set_xlabel("Intersection angle (degrees)")
            if j == 0:
                ax.set_ylabel("Full-cloud ARI")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("WG angled-surface feasibility | 80 paired inputs, five seeds per condition\nLines: means; dots: individual seeds. Hypothesis H1 only.", fontsize=13)
    fig.savefig(output / "ari_by_angle.png", dpi=180)
    fig.savefig(output / "ari_by_angle.svg")
    plt.close(fig)


def pack_arrays(folder, rows):
    """Lossless compact archive of exact observations and predictions.

    Clean geometry and true normals are deterministically regenerated from the
    published generator. Observed inputs, truth, latent coordinates and all
    saved label/dimension arrays are included verbatim in this archive.
    """
    by_case = {r["case"]: r for r in rows}
    cases = sorted(by_case)
    data = {"case_names": np.array(cases), "arms": np.array(ARMS)}
    for i, name in enumerate(cases):
        with np.load(folder / "inputs" / (name + ".npz"), allow_pickle=False) as a:
            for key in ("points", "truth", "latent_uv", "distance_to_intersection", "near_crossing_mask"):
                data[f"c{i:03d}_{key}"] = a[key]
        for j, arm in enumerate(ARMS):
            with np.load(folder / "predictions" / (name + "__" + arm + ".npz"), allow_pickle=False) as a:
                for key in a.files:
                    data[f"c{i:03d}_a{j}_{key}"] = a[key]
    destination = folder / "evidence.npz"
    np.savez_compressed(destination, **data)
    return dict(path=destination.name, bytes=destination.stat().st_size,
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                n_cases=len(cases), arms=list(ARMS),
                key_convention="cNNN uses case_names[NNN]; aJ uses arms[J]; all arrays in original observed input order except root_ids (sorted unique order)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    folder = args.folder
    manifest = json.loads((folder / "manifest.json").read_text())
    if not manifest["complete"] or not manifest["source_unchanged_during_run"]:
        raise RuntimeError("Only summarize a completed unchanged-code study")
    rows = [json.loads(s) for s in (folder / "cases.jsonl").read_text().splitlines() if s]
    if len(rows) != 240 or len({r["case"] for r in rows}) != 80:
        raise RuntimeError("Expected preregistered 80 x 3 matrix")
    groups = {}
    for geometry in ("all", "planes", "curved"):
        sub = rows if geometry == "all" else [r for r in rows if r["geometry"] == geometry]
        groups[geometry] = {arm: mean_metrics([r for r in sub if r["arm"] == arm]) for arm in ARMS}
        groups[geometry]["paired_vs_native"] = paired(sub)
        groups[geometry]["paired_vs_python"] = paired(sub, "frozen_python")
    per_angle = []
    for geometry in ("planes", "curved"):
        for angle in (90, 45, 20, 10):
            subset = [r for r in rows if r["geometry"] == geometry and r["angle_deg"] == angle]
            out = {"geometry": geometry, "angle_deg": angle, **paired(subset)}
            for arm in ARMS:
                out[f"{arm}_ari"] = np.mean([r["ari"] for r in subset if r["arm"] == arm])
            per_angle.append(out)
    groups["angles_pooled_noise"] = per_angle
    groups["validation"] = {"recomputed_rows": validate(folder, rows),
                            "source_code_commit": manifest["code_commit"]}
    groups["archive"] = pack_arrays(folder, rows)
    write_json(folder / "analysis.json", groups)
    write_flat_csv(per_angle, folder / "angle_comparison.csv")
    make_plot(rows, folder)
    print(json.dumps(groups, indent=2, default=serializable))


if __name__ == "__main__":
    main()
