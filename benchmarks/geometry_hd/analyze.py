"""Verify saved predictions and aggregate matched comparisons."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import adjusted_rand_score


ROOT = Path(__file__).resolve().parent / "results"
SUITES = {
    "abc": (60, 240), "contacts": (24, 216), "contacts_known_k": (24, 72),
    "paths": (32, 208), "coil": (3, 24), "dynamics": (6, 30),
    "dynamics_foreground": (6, 48),
}
FIELDS = ("instance_ari", "foreground_ari", "all_point_ari", "accuracy", "dimension_macro_f1",
          "mean_instance_iou", "dim_balanced_iou", "iou_d1", "iou_d2", "iou_d3",
          "recall_d3", "cross_merge_rate", "line_near_in_solid_cluster",
          "noise_f1", "predicted_clusters", "clusters", "cpu_seconds")


def read(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def write(path, rows):
    names = list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w", newline="") as destination:
        out = csv.DictWriter(destination, fieldnames=names)
        out.writeheader()
        out.writerows(rows)


def cache_name(row):
    return row["dataset"] if "dataset" in row else f"{row['id']}_{row['pose']}"


def verify(suite, rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[cache_name(row)].append(row)
    assert (len(grouped), len(rows)) == SUITES[suite], suite
    for name, part in grouped.items():
        with np.load(ROOT / suite / "details" / f"{name}.npz", allow_pickle=False) as archive:
            truth = archive["truth"]
            for row in part:
                pred = archive[f"{row['method']} labels"]
                fg = truth >= 0
                assert len(pred) == len(truth) == int(row["n"])
                if "ambient" not in row:
                    assert (pred >= 0).all()
                score = adjusted_rand_score(truth[fg], pred[fg])
                assert np.isclose(score, float(row.get("foreground_ari", row.get("instance_ari")))), (suite, name, row["method"])
            if "ambient" in part[0]:
                assert len({row["feature_sha256"] for row in part}) == 1


def rollup(suite, rows, keys):
    groups = defaultdict(list)
    for row in rows:
        for group_keys in keys:
            groups[tuple((k, row[k]) for k in (*group_keys, "method"))].append(row)
    table = []
    for ident, parts in sorted(groups.items()):
        entry = dict(suite=suite, n_cases=len(parts), **dict(ident))
        for metric in FIELDS:
            values = [float(r[metric]) for r in parts if r.get(metric) not in ("", None)]
            if values:
                entry[metric] = (median if metric == "cpu_seconds" else mean)(values)
        table.append(entry)
    return table


def paired(suite, rows, pose, champion, challenger, metric):
    observed = defaultdict(dict)
    for r in rows:
        if r["pose"] == pose and r["method"] in (champion, challenger) and r.get(metric) not in ("", None):
            observed[r["id"]][r["method"]] = float(r[metric])
    assert observed and all(len(v) == 2 for v in observed.values())
    change = np.array([v[champion] - v[challenger] for v in observed.values()])
    draws = np.random.default_rng(48552).choice(change, (20000, len(change)), replace=True).mean(1)
    low, high = np.quantile(draws, [.025, .975])
    return dict(suite=suite, pose=pose, method=champion, comparator=challenger, metric=metric,
                n=len(change), mean_delta=change.mean(), ci95_low=low, ci95_high=high,
                positive=int(np.sum(change > 1e-12)), equal=int(np.sum(np.abs(change) <= 1e-12)),
                negative=int(np.sum(change < -1e-12)))


def contact_geometry(rows):
    checks = []
    for model in sorted({r["id"] for r in rows}):
        root = ROOT / "contacts" / "details"
        with np.load(root / f"{model}_contact.npz", allow_pickle=False) as contact, \
             np.load(root / f"{model}_gap.npz", allow_pickle=False) as gap:
            dims = contact["dims"]
            assert np.array_equal(dims, gap["dims"])
            shifts = np.linalg.norm(contact["points"] - gap["points"], axis=1)
            assert np.array_equal(shifts[dims == 3], np.zeros(1280))
            assert np.allclose(shifts[dims < 3], 4.)
            t = cKDTree(contact["points"][dims == 3])
            row = {"id": model}
            for mode, inp in (("touch", contact), ("gap", gap)):
                for dim in (1, 2):
                    row[f"{mode}_d{dim}_nearest_body_grid_steps"] = float(t.query(inp["points"][dims == dim])[0].min())
            checks.append(row)
    return checks


def main():
    data = {}
    for suite in SUITES:
        rows = read(ROOT / suite / "scores.csv")
        verify(suite, rows)
        data[suite] = rows
    original = read(ROOT / "abc" / "archived_grid.csv")
    assert len(original) == 420 and all(row["status"] == "ok" for row in original)
    for row in original:
        row["pose"] = row["sampler"]
    abc = [*original, *data["abc"]]
    summary = rollup("abc", abc, [("pose",)])
    for suite in ("contacts", "contacts_known_k"):
        summary.extend(rollup(suite, data[suite], [("pose",)]))
    summary.extend(rollup("paths", data["paths"], [
        ("ambient", "common_intrinsic_dimension"),
        ("ambient", "common_intrinsic_dimension", "angle_deg", "noise_rms_over_h"),
    ]))
    for suite in ("coil", "dynamics", "dynamics_foreground"):
        summary.extend(rollup(suite, data[suite], [("ambient",)]))
    write(ROOT / "summary.csv", summary)

    differences = [paired("abc", abc, "grid", "Waveguide V1", competitor, "instance_ari")
                   for competitor in ["Tensor Voting", "PCA spectral wide", "Tensor Voting spectral wide",
                                      "PCA tangent graph + HDBSCAN"]]
    comparisons = [*data["contacts"], *data["contacts_known_k"]]
    differences.extend(paired("contacts", comparisons, "contact", "Waveguide V1", competitor, key)
                       for competitor in ["HDBSCAN", "PCA tangent graph + HDBSCAN", "Tensor Voting",
                                          "PCA spectral (K=3)", "Tensor Voting spectral (K=3)"]
                       for key in ("instance_ari", "iou_d1", "line_near_in_solid_cluster"))
    write(ROOT / "paired_differences.csv", differences)
    write(ROOT / "contact_input_geometry.csv", contact_geometry(data["contacts"]))
    limits = [int(r["k_search_upper"]) for r in data["abc"] if r.get("k_search_upper")]
    counts = {method: sum(int(r["predicted_clusters"]) > 8 for r in data["abc"] if r["method"] == method)
              for method in ["PCA spectral wide", "TWO-NN spectral wide", "Tensor Voting spectral wide"]}
    (ROOT / "checks.json").write_text(json.dumps({
        "cases_and_fits": SUITES, "verified_new_fit_rows": sum(n for _, n in SUITES.values()),
        "archived_abc_rows": len(original), "abc_search_bounds": [min(limits), max(limits)],
        "abc_cases_selecting_above_eight": counts,
    }, indent=2) + "\n")
    print("Checked all archived score tables and recalculated ARI on every new prediction.")
    print("ABC widened cap range", min(limits), max(limits), counts)


if __name__ == "__main__":
    main()
