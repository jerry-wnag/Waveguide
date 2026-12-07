"""Paired separated and tangent poses with frozen clustering on a FreeCAD assembly."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import HDBSCAN
from sklearn.metrics import confusion_matrix

from waveguide._engine.cad_benchmark import geometry_summary, rotated
from waveguide._engine.cad_contact_geometry import OUT
from waveguide._engine.evaluate import score, write_csv
from waveguide._engine.external import natural_label
from waveguide._engine.native import compile_kernel
from waveguide._engine.solid import compile_geometry
from waveguide._engine.verify import fit


REFERENCE = Path("submission_results/cad")
CONFIG = Path("v1_results/external/config.json")
CONTACT_NEIGHBORHOOD_MM = 12.0


def build_poses(points, truth, dimension, geometry, witnesses):
    separated = points.copy()
    if witnesses:
        separated = np.vstack((separated, geometry["rod_tip_separated_mm"],
                               geometry["base_contact_witness_mm"]))
        truth = np.r_[truth, 0, 2]
        dimension = np.r_[dimension, 1, 3]
    contact = separated.copy()
    contact[truth == 0] += np.asarray(geometry["rod_translation_mm"])
    assert np.array_equal(contact[truth != 0], separated[truth != 0])
    assert np.allclose(contact[truth == 0] - separated[truth == 0],
                       geometry["rod_translation_mm"], atol=1e-9, rtol=0)
    if witnesses:
        assert np.allclose(contact[-2], geometry["rod_tip_contact_mm"], atol=1e-9, rtol=0)
    return (("separated", separated), ("contact", contact)), truth, dimension


def sample_gap(points, truth):
    return float(cKDTree(points[truth == 2]).query(points[truth == 0])[0].min())


def rod_base_readout(labels, truth):
    rod, rod_count = np.unique(labels[(truth == 0) & (labels >= 0)], return_counts=True)
    base, base_count = np.unique(labels[(truth == 2) & (labels >= 0)], return_counts=True)
    common, i, j = np.intersect1d(rod, base, return_indices=True)
    count = int(rod_count[i] @ base_count[j])
    rod_main = int(rod[rod_count.argmax()]) if len(rod) else -1
    base_main = int(base[base_count.argmax()]) if len(base) else -1
    return {
        "mixed_clusters": len(common),
        "cross_pairs": count,
        "cross_pair_fraction": count / (int((truth == 0).sum()) * int((truth == 2).sum())),
        "rod_points_in_mixed_clusters": int(rod_count[i].sum()),
        "base_points_in_mixed_clusters": int(base_count[j].sum()),
        "rod_main_label": rod_main,
        "base_main_label": base_main,
        "share_main_label": int(rod_main >= 0 and rod_main == base_main),
        "rod_points_in_base_main": int(((truth == 0) & (labels == base_main)).sum())
        if base_main >= 0 else 0,
        "base_points_in_rod_main": int(((truth == 2) & (labels == rod_main)).sum())
        if rod_main >= 0 else 0,
    }


def local_readout(canonical, truth, labels, dimensions, whole, pose, geometry):
    locations = {
        0: np.asarray(geometry[f"rod_tip_{pose}_mm"]),
        2: np.asarray(geometry["rod_tip_contact_mm"]),
    }
    stats = {}
    for part, name in ((0, "rod"), (2, "base")):
        near = (truth == part) & (
            np.linalg.norm(canonical - locations[part], axis=1) <= CONTACT_NEIGHBORHOOD_MM
        )
        stats[f"local_{name}_points"] = int(near.sum())
        stats[f"local_{name}_points_in_main"] = int(
            (near & (labels == whole[f"{name}_main_label"])).sum()
        )
        stats[f"local_{name}_correct_dimensions"] = None if dimensions is None else int(
            (near & (dimensions == part + 1)).sum()
        )
        stats[f"{name}_correct_dimensions"] = None if dimensions is None else int(
            ((truth == part) & (dimensions == part + 1)).sum()
        )
    return stats


def run_trial(canonical_input, truth, dimension, index, directory, config):
    points, truth, dimension, canonical = rotated(canonical_input, truth, dimension, index)
    _, _, wave, wave_seconds, _ = fit("v1_indexed", points, 59111 + index, directory)
    size, sample, selection = config
    started = perf_counter()
    hdb_raw = HDBSCAN(min_cluster_size=size, min_samples=sample, n_jobs=1, copy=False,
                      cluster_selection_method=selection).fit_predict(points)
    hdb, _ = natural_label(hdb_raw, points)
    hdb_seconds = perf_counter() - started
    return (
        points, truth, dimension, canonical,
        (("Waveguide", wave.labels, wave.dimensions, wave.labels, wave_seconds, wave.stats),
         ("HDBSCAN", hdb, None, hdb_raw, hdb_seconds, {})),
    )


def verify_separated(trial, directory, previous, previous_metrics):
    points, truth, dimension, canonical, runs = trial
    with np.load(directory / f"trial_{previous}.npz", allow_pickle=False) as archive:
        records = dict(zip(("points", "truth", "truth_dim", "canonical"), trial[:4]))
        records.update(labels=runs[0][1], dimensions=runs[0][2])
        for key, values in records.items():
            np.testing.assert_array_equal(archive[key], values, err_msg=f"CAD reference {key}")
    for method, labels, types, _, _, _ in runs:
        row = previous_metrics[previous, method]
        values = score(labels, types, truth, dimension)
        for key in ("ari", "macro_f1", "clusters", "line_iou", "sheet_iou", "body_iou"):
            if values[key] is not None:
                assert float(row[key]) == values[key], (method, key, values[key], row[key])


def group_summary(rows):
    keys = ("ari", "macro_f1", "clusters", "line_iou", "sheet_iou", "body_iou", "body_lcr",
            "rod_correct_dimensions", "base_correct_dimensions",
            "rod_points_in_base_main", "base_points_in_rod_main",
            "local_rod_points", "local_rod_points_in_main", "local_rod_correct_dimensions",
            "local_base_points", "local_base_points_in_main", "local_base_correct_dimensions",
            "share_main_label", "cross_pairs", "cross_pair_fraction", "raw_cross_pairs",
            "raw_unassigned", "raw_rod_unassigned", "raw_base_unassigned", "sample_gap_mm")
    grouped = {}
    for sampling in ("grid", "contact_witnesses"):
        for pose in ("separated", "contact"):
            for method in ("Waveguide", "HDBSCAN"):
                trials = [row for row in rows if (row["sampling"], row["pose"], row["method"])
                          == (sampling, pose, method)]
                values = {}
                for key in keys:
                    data = [row[key] for row in trials if row[key] is not None]
                    values[key] = dict(mean=mean(data), minimum=min(data), maximum=max(data)) if data else None
                values["n"] = len(trials)
                values["median_seconds"] = median(row["seconds"] for row in trials)
                values["runs_any_cross_pairs"] = sum(row["cross_pairs"] > 0 for row in trials)
                values["runs_any_raw_cross_pairs"] = sum(row["raw_cross_pairs"] > 0 for row in trials)
                grouped.setdefault(sampling, {}).setdefault(pose, {})[method] = values
    return grouped


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--trials", type=int, default=6, choices=range(1, 7))
    args = parser.parse_args(argv)
    directory = args.out.resolve()
    geometry = json.loads((directory / "contact_geometry.json").read_text())
    original = np.loadtxt(args.reference / "cad_coordinates.csv", delimiter=",", skiprows=1)
    x, y, d = original[:, :3], original[:, 3].astype(int), original[:, 4].astype(int)
    config = json.loads(args.config.read_text())["HDBSCAN"]
    with (args.reference / "metrics.csv").open() as stream:
        previous = {(int(r["trial"]), r["method"]): r for r in csv.DictReader(stream)}
    compile_kernel(directory / "trace.so")
    compile_geometry(directory / "geometry.so")
    rows = []
    sampling_geometry = {}
    for sampling in ("grid", "contact_witnesses"):
        poses, types, dims = build_poses(x, y, d, geometry, sampling == "contact_witnesses")
        for pose, cloud in poses:
            sampling_geometry.setdefault(sampling, {})[pose] = geometry_summary(cloud, types)
            for index in range(args.trials):
                trial = run_trial(cloud, types, dims, index, directory, config)
                points, truth, dimension, canonical, runs = trial
                if pose == "separated" and sampling == "grid":
                    verify_separated(trial, args.reference, index, previous)
                gap = sample_gap(points, truth)
                archive = dict(points=points, truth=truth, dim=dimension, canonical=canonical)
                for method, ids, local_dims, raw, elapsed, fit_stats in runs:
                    assert len(ids) == len(points) and np.all(ids >= 0)
                    stats = rod_base_readout(ids, truth)
                    raw_stats = rod_base_readout(raw, truth)
                    values = score(ids, local_dims, truth, dimension)
                    confusion = None if local_dims is None else confusion_matrix(
                        dimension, local_dims, labels=[0, 1, 2, 3]
                    ).tolist()
                    rows.append({
                        "sampling": sampling, "pose": pose, "trial": index,
                        "perturbation": "grid" if index < 3 else "bounded jitter",
                        "method": method, "seconds": elapsed, "points": len(points),
                        "sample_gap_mm": gap,
                        "raw_unassigned": int((raw < 0).sum()),
                        "raw_rod_unassigned": int(((raw < 0) & (truth == 0)).sum()),
                        "raw_base_unassigned": int(((raw < 0) & (truth == 2)).sum()),
                        "dimension_confusion": json.dumps(confusion),
                        "waveguide_seeds": fit_stats.get("seeds"),
                        "waveguide_volume_channels": fit_stats.get("volume_channels"),
                        "waveguide_chord_checks": fit_stats.get("chord_checks"),
                        "waveguide_chord_rejected": fit_stats.get("chord_rejected"),
                        "waveguide_claimed_volume": fit_stats.get("claimed_volume"),
                        **values, **stats, **local_readout(
                            canonical, truth, ids, local_dims, stats, pose, geometry
                        ),
                        **{f"raw_{key}": value for key, value in raw_stats.items()},
                    })
                    archive[f"{method}_labels"] = ids
                    if local_dims is not None:
                        archive[f"{method}_dims"] = local_dims
                    if method == "HDBSCAN":
                        archive[f"{method}_raw"] = raw
                np.savez_compressed(directory / f"{sampling}_{pose}_{index}.npz", **archive)
                print(sampling, pose, index, "gap", round(gap, 3),
                      [(r["method"], round(r["ari"], 4), r["clusters"], r["cross_pairs"])
                       for r in rows[-2:]], flush=True)
    write_csv(directory / "contact_metrics.csv", rows)
    summary = {
        "separated_grid_matches_previous": args.trials,
        "hdbscan_config": config,
        "local_neighborhood_radius_mm": CONTACT_NEIGHBORHOOD_MM,
        "sampling_geometry": sampling_geometry,
        "results": group_summary(rows),
    }
    (directory / "contact_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
