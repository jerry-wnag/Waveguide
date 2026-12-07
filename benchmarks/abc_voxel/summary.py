"""Aggregate matched CAD results by source part and compute paired intervals."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from .metrics import METHODS, write_csv


SAMPLERS = ("uniform", "grid", "jitter")
METRICS = ("instance_ari", "dimension_macro_f1", "recall_d1", "recall_d2", "recall_d3", "iou_d1", "iou_d3",
           "boundary_only_ari", "dimension_accuracy", "cpu_seconds", "predicted_clusters", "same_entity_split_rate",
           "pre_reassignment_fraction")


def number(row, key):
    value = row.get(key)
    return float(value) if value not in (None, "") else np.nan


def summarize(group):
    out = {"n_parts": len(group)}
    for key in METRICS:
        values = np.array([number(row, key) for row in group])
        values = values[np.isfinite(values)]
        if len(values):
            stat = np.median if key in ("cpu_seconds", "predicted_clusters") else np.mean
            out[key] = float(stat(values))
    if "recall_d3" in out:
        out["correct_3d"] = sum(int(r["dim_3_as_3"]) for r in group)
        out["predicted_3d"] = sum(int(r["predicted_3d"]) for r in group)
        out["n_3d"] = sum(int(r["n_body"]) for r in group)
        out["parts_3d_any"] = sum(number(r, "recall_d3") > 0 for r in group)
        out["precision_3d_pooled"] = out["correct_3d"] / out["predicted_3d"] if out["predicted_3d"] else None
        out["false_3d_boundary"] = sum(int(r["false_3d_boundary"]) for r in group)
        out["n_boundary"] = sum(int(r["n_boundary"]) for r in group)
        out["false_3d_boundary_rate"] = out["false_3d_boundary"] / out["n_boundary"]
    return out


def paired(a, b, metrics):
    left, right = ({r["id"]: r for r in rows} for rows in (a, b))
    ids = sorted(left.keys() & right.keys())
    for k in metrics:
        value = np.array([number(right[i], k) - number(left[i], k) for i in ids])
        value = value[np.isfinite(value)]
        if not len(value):
            continue
        rng = np.random.default_rng(624401)
        sample = rng.choice(value, size=(12000, len(value)), replace=True)
        lo, hi = np.quantile(sample.mean(axis=1), [.025, .975])
        yield dict(metric=k, n=len(value), mean=float(value.mean()), ci_low=float(lo), ci_high=float(hi),
                   higher=int((value > 0).sum()), lower=int((value < 0).sum()), equal=int((value == 0).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    with (root / "per_part.csv").open() as file:
        rows = list(csv.DictReader(file))
    meta = json.loads((root / "metadata.json").read_text())
    ids = {r["id"] for r in rows}
    assert len(ids) == meta["parts"] == 60
    trials = Counter((r["sampler"], r["method"], r["id"]) for r in rows)
    assert len(rows) == len(trials) == 60 * len(METHODS) * len(SAMPLERS)
    success = [r for r in rows if r["status"] == "ok"]
    groups = {(s, m): [r for r in success if r["sampler"] == s and r["method"] == m] for s in SAMPLERS for m in METHODS}
    results = [dict(sampler=s, method=m, **summarize(groups[s, m])) for s in SAMPLERS for m in METHODS]
    write_csv(root / "summary.csv", results)
    deltas = []
    for s in ("grid", "jitter"):
        for method in METHODS:
            for row in paired(groups["uniform", method], groups[s, method], METRICS):
                deltas.append(dict(comparison="sampler_minus_uniform", sampler=s, method=method, **row))
        for method in METHODS[1:]:
            for row in paired(groups[s, method], groups[s, "Waveguide V1"], METRICS):
                deltas.append(dict(comparison="waveguide_minus_comparator", sampler=s, method=method, **row))
    write_csv(root / "paired.csv", deltas)
    uniform = [r for r in success if r["sampler"] == "uniform"]
    diagnostics = {"errors": [r for r in rows if r["status"] != "ok"], "archive_agreement": {}}
    for method in METHODS:
        data = [r for r in uniform if r["method"] == method]
        diagnostics["archive_agreement"][method] = {k: dict(n=sum(r.get(k) in ("True", "False") for r in data),
                                                           equal=sum(r.get(k) == "True" for r in data))
              for k in ("uniform_archive_labels_equal", "uniform_archive_dimensions_equal")}
    (root / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    print("Verified", len(rows), "part-method-input combinations and", len(rows) - len(success), "failed runs")


if __name__ == "__main__":
    main()
