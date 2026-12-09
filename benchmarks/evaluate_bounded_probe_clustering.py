"""Score actual bounded-probe label outputs against an exact frozen WG replay.

The five diagnostic witness-search arms share the captured production output;
they are not five new label predictors.  This evaluator retains that distinction
and never turns an offline premise mask or a witness into a predicted label.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_mutual_info_score, adjusted_rand_score, f1_score,
    normalized_mutual_info_score,
)
from sklearn.metrics.cluster import contingency_matrix


CLUSTER_KEYS = (
    "ari_all", "nmi_all", "ami_all", "pair_precision_all", "pair_recall_all",
    "pair_f1_all", "false_merge_pair_rate_all", "false_split_pair_rate_all",
    "ari_foreground", "nmi_foreground", "ami_foreground",
    "pair_precision_foreground", "pair_recall_foreground", "pair_f1_foreground",
    "false_merge_pair_rate_foreground", "false_split_pair_rate_foreground",
)
RATE_KEYS = CLUSTER_KEYS + (
    "dim_accuracy_all", "dim_accuracy_foreground", "dim_macro_f1_foreground_present",
    "dim_macro_f1_all_present", "body_3d_precision", "body_3d_recall",
    "body_not3d_rate", "body_as2d_rate", "sheet_as3d_rate", "sheet_2d_recall",
    "line_1d_recall", "body_boundary_3d_recall", "body_interior_3d_recall",
    "hungarian_object_iou_mean", "hungarian_object_iou_min", "object_lcr_mean",
    "object_lcr_min", "noise_assigned_rate", "noise_as3d_rate",
    "noise_in_foreground_cluster_rate", "noise_rejection_precision",
    "noise_rejection_recall", "noise_rejection_f1", "foreground_rejection_rate",
    "unassigned_rate", "covered_rate", "nominal_certified_rate",
)
ARM_LABEL_SOURCE = {
    "baseline": "baseline",
    "cheap_unpruned": "capture",
    "cheap": "capture",
    "reuse": "capture",
    "uniform": "capture",
    "directed": "capture",
}


def ratio(a, b):
    return float(a / b) if b else None


def cluster_scores(truth, labels, suffix):
    truth, labels = np.asarray(truth), np.asarray(labels)
    if len(truth) == 0:
        return {key: None for key in CLUSTER_KEYS if key.endswith("_" + suffix)}
    table = contingency_matrix(truth, labels)
    choose2 = lambda x: np.asarray(x, dtype=np.int64) * (np.asarray(x, dtype=np.int64) - 1) // 2
    tp = int(choose2(table).sum())
    truth_pairs = int(choose2(table.sum(axis=1)).sum())
    predicted_pairs = int(choose2(table.sum(axis=0)).sum())
    scores = {
        "ari": float(adjusted_rand_score(truth, labels)),
        "nmi": float(normalized_mutual_info_score(truth, labels, average_method="arithmetic")),
        "ami": float(adjusted_mutual_info_score(truth, labels, average_method="arithmetic")),
        "pair_precision": ratio(tp, predicted_pairs),
        "pair_recall": ratio(tp, truth_pairs),
        "pair_f1": (2. * tp / (predicted_pairs + truth_pairs)
                    if predicted_pairs + truth_pairs else 1.),
        "false_merge_pair_rate": ratio(predicted_pairs - tp, predicted_pairs),
        "false_split_pair_rate": ratio(truth_pairs - tp, truth_pairs),
        "pair_tp_count": tp,
        "predicted_same_pair_count": predicted_pairs,
        "truth_same_pair_count": truth_pairs,
        "false_merge_pair_count": predicted_pairs - tp,
        "false_split_pair_count": truth_pairs - tp,
    }
    return {key + "_" + suffix: value for key, value in scores.items()}


def score_arrays(truth, true_dimensions, labels, dimensions, covered=None,
                 nominal_certified=None, body_boundary=None, body_interior=None):
    """Return label/geometry metrics without modifying, filtering or matching labels.

    Foreground clustering is an additional declared subset, not an oracle-cleaned
    replacement output. Hungarian IoU is an evaluation correspondence only;
    predicted cluster sizes include noise, so absorbed noise reduces IoU.
    """
    truth = np.asarray(truth, dtype=np.int64)
    true_dimensions = np.asarray(true_dimensions, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    dimensions = np.asarray(dimensions, dtype=np.int64)
    if not (truth.shape == true_dimensions.shape == labels.shape == dimensions.shape):
        raise ValueError("Truth and prediction arrays must have matching shapes")
    if truth.ndim != 1:
        raise ValueError("Point-level inputs must be one-dimensional")
    n = len(truth)
    foreground, noise = true_dimensions > 0, true_dimensions == 0
    body, sheet, line = (true_dimensions == d for d in (3, 2, 1))
    predicted3, rejected = dimensions == 3, labels < 0
    counts = {
        "points_count": n,
        "foreground_count": int(foreground.sum()), "noise_count": int(noise.sum()),
        "body_count": int(body.sum()), "sheet_count": int(sheet.sum()),
        "line_count": int(line.sum()), "predicted3_count": int(predicted3.sum()),
        "body_as3d_count": int((body & predicted3).sum()),
        "body_not3d_count": int((body & ~predicted3).sum()),
        "body_as2d_count": int((body & (dimensions == 2)).sum()),
        "sheet_as3d_count": int((sheet & predicted3).sum()),
        "sheet_as2d_count": int((sheet & (dimensions == 2)).sum()),
        "line_as1d_count": int((line & (dimensions == 1)).sum()),
        "noise_as3d_count": int((noise & predicted3).sum()),
        "noise_assigned_count": int((noise & ~rejected).sum()),
        "noise_rejected_count": int((noise & rejected).sum()),
        "foreground_rejected_count": int((foreground & rejected).sum()),
        "unassigned_count": int(rejected.sum()),
        "dimension_correct_count": int((dimensions == true_dimensions).sum()),
        "foreground_dimension_correct_count": int((foreground & (dimensions == true_dimensions)).sum()),
        "true_clusters_all": int(np.unique(truth).size),
        "true_clusters_foreground": int(np.unique(truth[foreground]).size),
        "predicted_clusters_all": int(np.unique(labels[~rejected]).size),
        "predicted_clusters_foreground": int(np.unique(labels[foreground & ~rejected]).size),
    }
    foreground_cluster_ids = np.unique(labels[foreground & ~rejected])
    counts["noise_in_foreground_cluster_count"] = int(
        (noise & np.isin(labels, foreground_cluster_ids)).sum())
    for td in range(4):
        for pd in range(4):
            counts[f"dimension_{td}_to_{pd}_count"] = int(
                ((true_dimensions == td) & (dimensions == pd)).sum())
    if not np.all(np.isin(true_dimensions, [0, 1, 2, 3])) or not np.all(np.isin(dimensions, [0, 1, 2, 3])):
        raise ValueError("Unexpected dimension value outside 0,1,2,3")
    result = {**counts, **cluster_scores(truth, labels, "all"),
              **cluster_scores(truth[foreground], labels[foreground], "foreground")}
    result.update({
        "dim_accuracy_all": ratio(counts["dimension_correct_count"], n),
        "dim_accuracy_foreground": ratio(counts["foreground_dimension_correct_count"], counts["foreground_count"]),
        "dim_macro_f1_foreground_present": float(f1_score(
            true_dimensions[foreground], dimensions[foreground],
            labels=np.unique(true_dimensions[foreground]), average="macro", zero_division=0)) if foreground.any() else None,
        "dim_macro_f1_all_present": float(f1_score(
            true_dimensions, dimensions, labels=np.unique(true_dimensions),
            average="macro", zero_division=0)) if n else None,
        "body_3d_precision": ratio(counts["body_as3d_count"], counts["predicted3_count"]),
        "body_3d_recall": ratio(counts["body_as3d_count"], counts["body_count"]),
        "body_not3d_rate": ratio(counts["body_not3d_count"], counts["body_count"]),
        "body_as2d_rate": ratio(counts["body_as2d_count"], counts["body_count"]),
        "sheet_as3d_rate": ratio(counts["sheet_as3d_count"], counts["sheet_count"]),
        "sheet_2d_recall": ratio(counts["sheet_as2d_count"], counts["sheet_count"]),
        "line_1d_recall": ratio(counts["line_as1d_count"], counts["line_count"]),
        "noise_assigned_rate": ratio(counts["noise_assigned_count"], counts["noise_count"]),
        "noise_as3d_rate": ratio(counts["noise_as3d_count"], counts["noise_count"]),
        "noise_in_foreground_cluster_rate": ratio(counts["noise_in_foreground_cluster_count"], counts["noise_count"]),
        "noise_rejection_precision": ratio(counts["noise_rejected_count"], counts["unassigned_count"]),
        "noise_rejection_recall": ratio(counts["noise_rejected_count"], counts["noise_count"]),
        "noise_rejection_f1": ratio(2 * counts["noise_rejected_count"],
                                    counts["noise_count"] + counts["unassigned_count"]),
        "foreground_rejection_rate": ratio(counts["foreground_rejected_count"], counts["foreground_count"]),
        "unassigned_rate": ratio(counts["unassigned_count"], n),
    })
    for name, supplied in (("body_boundary", body_boundary), ("body_interior", body_interior)):
        mask = np.zeros(n, dtype=bool) if supplied is None else np.asarray(supplied, dtype=bool) & body
        result[name + "_count"] = int(mask.sum())
        result[name + "_as3d_count"] = int((mask & predicted3).sum())
        result[name + "_3d_recall"] = ratio(result[name + "_as3d_count"], result[name + "_count"])
    for name, supplied in (("covered", covered), ("nominal_certified", nominal_certified)):
        result[name + "_count"] = int(np.asarray(supplied, dtype=bool).sum()) if supplied is not None else None
        result[name + "_rate"] = ratio(result[name + "_count"], n) if supplied is not None else None
    # A single one-to-one correspondence avoids giving two merged truth objects
    # the same predicted cluster as if both had been recovered independently.
    object_ids = np.unique(truth[foreground])
    cluster_ids, cluster_sizes = np.unique(labels[~rejected], return_counts=True)
    intersections = np.asarray([
        [np.count_nonzero(foreground & (truth == obj) & (labels == cluster))
         for cluster in cluster_ids] for obj in object_ids], dtype=np.int64)
    object_sizes = np.asarray([np.count_nonzero(foreground & (truth == obj)) for obj in object_ids])
    matched = np.zeros(len(object_ids), dtype=float)
    lcr = np.zeros(len(object_ids), dtype=float)
    if len(object_ids) and len(cluster_ids):
        unions = object_sizes[:, None] + cluster_sizes[None, :] - intersections
        ious = intersections / unions
        row_ids, col_ids = linear_sum_assignment(ious, maximize=True)
        matched[row_ids] = ious[row_ids, col_ids]
        lcr = intersections.max(axis=1) / object_sizes
    result.update({
        "hungarian_object_iou_mean": float(matched.mean()) if len(matched) else None,
        "hungarian_object_iou_min": float(matched.min()) if len(matched) else None,
        "object_lcr_mean": float(lcr.mean()) if len(lcr) else None,
        "object_lcr_min": float(lcr.min()) if len(lcr) else None,
    })
    return result


def file_sha256(path):
    state = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            state.update(chunk)
    return state.hexdigest()


def verified_manifest(root, frozen=False):
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    if manifest.get("completed") is not True:
        raise AssertionError(f"Incomplete source manifest: {path}")
    expected = manifest.get("case_sha256", {})
    actual = {str(p.relative_to(root)) for p in (root / "cases").glob("*.npz")}
    if not expected or actual != set(expected):
        raise AssertionError(f"Case files do not exactly match manifest: {root}")
    if frozen:
        if manifest.get("frozen_commit") != "d9c8900c7872a5870e236983bc48337bdcf7dc74":
            raise AssertionError("Frozen replay was not executed from the pinned v1.0.0 commit")
        if manifest.get("completed_cases") != len(expected) or manifest.get("expected_cases") != len(expected):
            raise AssertionError("Frozen completed/expected case counts disagree")
    else:
        scenes = manifest["arguments"]["scenes"]
        seeds, ratios = manifest["seeds"], manifest["ratios"]
        grid = {f"cases/{scene}_s{seed}_u{round(1000 * noise):03d}.npz"
                for scene in scenes for seed in seeds for noise in ratios}
        if grid != actual:
            raise AssertionError("Source does not contain its full scene/seed/noise grid")
    return manifest


def _groups(rows):
    groups = [("overall", "all", np.arange(len(rows)))]
    for subset in ("multi_object", "single_object"):
        select = np.asarray([(r["true_clusters_foreground"] >= 2) == (subset == "multi_object") for r in rows])
        groups.append(("subset", subset, np.flatnonzero(select)))
    for scene in sorted({r["scene"] for r in rows}):
        groups.append(("scene", scene, np.asarray([i for i, r in enumerate(rows) if r["scene"] == scene])))
    for noise in sorted({r["ratio"] for r in rows}):
        groups.append(("ratio", str(noise), np.asarray([i for i, r in enumerate(rows) if r["ratio"] == noise])))
        for subset in ("multi_object", "single_object"):
            select = [i for i, r in enumerate(rows) if r["ratio"] == noise and
                      ((r["true_clusters_foreground"] >= 2) == (subset == "multi_object"))]
            groups.append(("ratio_subset", f"{noise}:{subset}", np.asarray(select)))
    for scene in sorted({r["scene"] for r in rows}):
        for noise in sorted({r["ratio"] for r in rows}):
            select = [i for i, r in enumerate(rows) if r["scene"] == scene and r["ratio"] == noise]
            groups.append(("scene_ratio", f"{scene}:{noise}", np.asarray(select)))
    return groups


def aggregate(rows, seeds, draws):
    groups = {}
    for kind, name, indices in _groups(rows):
        selected = [rows[int(i)] for i in indices]
        values = np.asarray([[np.nan if r[k] is None else r[k] for k in RATE_KEYS] for r in selected], dtype=float)
        valid = np.isfinite(values)
        seed_sums = np.zeros((len(seeds), len(RATE_KEYS)))
        seed_counts = np.zeros_like(seed_sums)
        for index, seed in enumerate(seeds):
            mask = np.asarray([r["seed"] == seed for r in selected])
            seed_sums[index] = np.where(valid[mask], values[mask], 0).sum(axis=0)
            seed_counts[index] = valid[mask].sum(axis=0)
        draw_sums, draw_counts = draws @ seed_sums, draws @ seed_counts
        boots = np.divide(draw_sums, draw_counts, out=np.full_like(draw_sums, np.nan), where=draw_counts > 0)
        summaries = {}
        for j, key in enumerate(RATE_KEYS):
            finite = values[valid[:, j], j]
            if not len(finite):
                summaries[key] = {"mean": None, "eligible_cases": 0, "ci95": None}
            else:
                sampled = boots[np.isfinite(boots[:, j]), j]
                summaries[key] = {
                    "mean": float(finite.mean()), "median": float(np.median(finite)),
                    "min": float(finite.min()), "max": float(finite.max()),
                    "eligible_cases": len(finite),
                    "ci95": np.quantile(sampled, [.025, .975]).tolist(),
                }
        total_keys = [k for k in selected[0] if k.endswith("_count") or "_count_" in k]
        totals = {k: sum(r[k] for r in selected if r[k] is not None) for k in total_keys}
        # These are point-pooled rates, distinct from the macro average over cases.
        pooled = {
            "body_3d_recall": ratio(totals["body_as3d_count"], totals["body_count"]),
            "body_3d_precision": ratio(totals["body_as3d_count"], totals["predicted3_count"]),
            "sheet_as3d_rate": ratio(totals["sheet_as3d_count"], totals["sheet_count"]),
            "body_not3d_rate": ratio(totals["body_not3d_count"], totals["body_count"]),
            "noise_as3d_rate": ratio(totals["noise_as3d_count"], totals["noise_count"]),
            "noise_in_foreground_cluster_rate": ratio(totals["noise_in_foreground_cluster_count"], totals["noise_count"]),
            "dim_accuracy_foreground": ratio(totals["foreground_dimension_correct_count"], totals["foreground_count"]),
            "unassigned_rate": ratio(totals["unassigned_count"], totals["points_count"]),
            "covered_rate": ratio(totals["covered_count"], totals["points_count"]),
            "nominal_certified_rate": ratio(totals["nominal_certified_count"], totals["points_count"]),
        }
        dimension_confusion = np.asarray([[totals[f"dimension_{td}_to_{pd}_count"] for pd in range(4)] for td in range(4)])
        dimension_foreground = dimension_confusion[1:, :]
        class_f1 = []
        for d in (1, 2, 3):
            tp = int(dimension_confusion[d, d])
            denom = int(dimension_confusion[d, :].sum() + dimension_foreground[:, d].sum())
            class_f1.append(2 * tp / denom if denom else 0.)
        pooled["dim_macro_f1_foreground_fixed123"] = float(np.mean(class_f1))
        groups.setdefault(kind, {})[name] = {
            "cases": len(selected), "metrics": summaries, "totals": totals,
            "pooled_rates": pooled, "dimension_confusion_true_rows_pred_columns_0_1_2_3": dimension_confusion.tolist(),
        }
    return groups


def paired_summary(current, frozen, seeds, draws):
    frozen_by_case = {r["case"]: r for r in frozen}
    paired = []
    for row in current:
        base = frozen_by_case[row["case"]]
        delta = {k: row[k] - base[k] if row[k] is not None and base[k] is not None else None for k in RATE_KEYS}
        # Keep group metadata and counts, replacing only score fields by paired differences.
        paired.append({**row, **delta})
    result = aggregate(paired, seeds, draws)
    for kind, groups in result.items():
        for name, group in groups.items():
            del group["totals"]
            del group["pooled_rates"]
            del group["dimension_confusion_true_rows_pred_columns_0_1_2_3"]
    for kind, name, indices in _groups(paired):
        for key in RATE_KEYS:
            values = [paired[int(i)][key] for i in indices if paired[int(i)][key] is not None]
            result[kind][name]["metrics"][key].update({
                "positive_delta_cases": sum(v > 0 for v in values),
                "negative_delta_cases": sum(v < 0 for v in values),
                "zero_delta_cases": sum(v == 0 for v in values),
            })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, default=Path("/tmp/wg-bounded-probe-full"))
    parser.add_argument("--ci", type=Path, default=Path("/tmp/wg-bounded-probe-ci"))
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--out-prefix", type=Path, default=Path("experiments/six_local_fixes/results/bounded_probe_clustering"))
    parser.add_argument("--bootstrap", type=int, default=4000)
    args = parser.parse_args()
    started = perf_counter()
    rows, integrity, parity = [], {}, {}
    manifests = {"local": verified_manifest(args.local), "ci": verified_manifest(args.ci)}
    if manifests["local"]["source_sha256"] != manifests["ci"]["source_sha256"]:
        raise AssertionError("Local and CI experiments did not execute identical source files")
    if args.frozen is not None:
        manifests["frozen"] = verified_manifest(args.frozen, frozen=True)
        if manifests["frozen"]["input_manifest_sha256"] != file_sha256(args.local / "manifest.json"):
            raise AssertionError("Frozen replay references a different local input manifest")
        if set(manifests["frozen"]["case_sha256"]) != set(manifests["local"]["case_sha256"]):
            raise AssertionError("Frozen/local case sets differ")
        integrity["frozen"] = {
            "root": str(args.frozen), "cases": len(manifests["frozen"]["case_sha256"]),
            "manifest_sha256": file_sha256(args.frozen / "manifest.json"),
            "git_commit": manifests["frozen"]["frozen_commit"],
            "source_sha256": manifests["frozen"]["source_sha256"],
            "case_archive_sha256": {},
        }
    for source, root in (("local", args.local), ("ci", args.ci)):
        paths = sorted((root / "cases").glob("*.npz"))
        if not paths:
            raise ValueError(f"No cases in {root}")
        integrity[source] = {"root": str(root), "cases": len(paths), "case_archive_sha256": {},
                             "manifest_sha256": file_sha256(root / "manifest.json"),
                             "git_commit": manifests[source]["git_commit"],
                             "source_sha256": manifests[source]["source_sha256"],
                             "scientific_combined_sha256": manifests[source]["scientific_combined_sha256"]}
        parity[source] = {"labels_equal_cases": 0, "dimensions_equal_cases": 0, "labels_changed_points": 0, "dimensions_changed_points": 0}
        for path in paths:
            integrity[source]["case_archive_sha256"][path.name] = file_sha256(path)
            if integrity[source]["case_archive_sha256"][path.name] != manifests[source]["case_sha256"][str(path.relative_to(root))]:
                raise AssertionError("Case archive SHA256 does not match source manifest: " + str(path))
            with np.load(path, allow_pickle=False) as archive:
                raw = json.loads(str(archive["rows_json"]))
                if not all(r["production_output_parity"] for r in raw):
                    raise AssertionError("Original paired runner did not assert production output parity")
                meta = {"source": source, "case": path.stem, "scene": raw[0]["scene"],
                        "seed": int(raw[0]["seed"]), "ratio": float(raw[0]["ratio"])}
                for key in ("labels", "dimensions"):
                    changed = int(np.count_nonzero(archive["baseline_" + key] != archive["capture_" + key]))
                    parity[source][key + "_equal_cases"] += int(changed == 0)
                    parity[source][key + "_changed_points"] += changed
                shared = {"truth": archive["truth"], "true_dimensions": archive["true_dimensions"],
                          "body_boundary": archive["body_boundary"], "body_interior": archive["body_strict_interior"]}
                for variant in ("baseline", "capture"):
                    metrics = score_arrays(**shared, labels=archive[variant + "_labels"],
                                           dimensions=archive[variant + "_dimensions"],
                                           covered=archive["baseline_covered"],
                                           nominal_certified=archive["baseline_nominal_certified"])
                    rows.append({**meta, "variant": variant, **metrics})
                if source == "local" and args.frozen is not None:
                    frozen_path = args.frozen / "cases" / path.name
                    with np.load(frozen_path, allow_pickle=False) as frozen:
                        if str(frozen["input_case_sha256"]) != integrity[source]["case_archive_sha256"][path.name]:
                            raise AssertionError("Frozen replay used a different input case: " + path.name)
                        observed_sha = hashlib.sha256(np.asarray(archive["observed"], dtype="<f8").tobytes()).hexdigest()
                        if str(frozen["observed_sha256"]) != observed_sha:
                            raise AssertionError("Frozen replay observed-coordinate hash differs: " + path.name)
                        if observed_sha != raw[0]["observed_sha256"]:
                            raise AssertionError("Saved observed array differs from runner metadata: " + path.name)
                        if (str(frozen["scene"]), int(frozen["seed"]), float(frozen["ratio"])) != (meta["scene"], meta["seed"], meta["ratio"]):
                            raise AssertionError("Frozen/local scene, seed or noise ratio mismatch: " + path.name)
                        frozen_sha = file_sha256(frozen_path)
                        if frozen_sha != manifests["frozen"]["case_sha256"][str(frozen_path.relative_to(args.frozen))]:
                            raise AssertionError("Frozen archive SHA256 does not match its manifest: " + path.name)
                        integrity["frozen"]["case_archive_sha256"][path.name] = frozen_sha
                        metrics = score_arrays(**shared, labels=frozen["labels"], dimensions=frozen["dimensions"],
                                               covered=frozen["covered"], nominal_certified=frozen["nominal_certified"])
                        frozen_row = {**meta, "variant": "frozen", **metrics}
                        rows.append(frozen_row)
                        checks = parity.setdefault("local_capture_vs_frozen", {"cases": 0, "case_details": []})
                        case_checks = {"case": path.stem}
                        for key, current_key in (("labels", "capture_labels"), ("dimensions", "capture_dimensions"),
                                                 ("covered", "baseline_covered"), ("nominal_certified", "baseline_nominal_certified")):
                            changed = int(np.count_nonzero(frozen[key] != archive[current_key]))
                            case_checks[key + "_changed_points"] = changed
                            checks[key + "_changed_points"] = checks.get(key + "_changed_points", 0) + changed
                            checks[key + "_equal_cases"] = checks.get(key + "_equal_cases", 0) + int(changed == 0)
                        checks["cases"] += 1
                        if any(case_checks[k] for k in case_checks if k.endswith("_changed_points")):
                            checks["case_details"].append(case_checks)
            if len(integrity[source]["case_archive_sha256"]) % 350 == 0:
                print(f"scored {source} {len(integrity[source]['case_archive_sha256'])}/{len(paths)}", flush=True)
    seeds = sorted({r["seed"] for r in rows})
    rng = np.random.default_rng(80261209)
    draws = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=args.bootstrap)
    by_source = {}
    for source in ("local", "ci"):
        by_source[source] = {}
        for variant in ("frozen", "baseline", "capture"):
            selected = [r for r in rows if r["source"] == source and r["variant"] == variant]
            if selected:
                by_source[source][variant] = aggregate(selected, seeds, draws)
    comparisons = {}
    frozen = [r for r in rows if r["source"] == "local" and r["variant"] == "frozen"]
    if frozen:
        for variant in ("baseline", "capture"):
            current = [r for r in rows if r["source"] == "local" and r["variant"] == variant]
            comparisons[variant + "_minus_exact_frozen"] = paired_summary(current, frozen, seeds, draws)
    summary = {
        "completed": True, "elapsed_seconds": perf_counter() - started,
        "frozen_comparison_completed": bool(frozen),
        "frozen_reference": "d9c8900c7872a5870e236983bc48337bdcf7dc74",
        "evaluator_sha256": file_sha256(Path(__file__)),
        "arm_label_source": ARM_LABEL_SOURCE,
        "arms_are_independent_label_algorithms": False,
        "capture_covered_and_nominal_certified_source": "baseline arrays; equality asserted by the original paired runner; captured copies not stored",
        "bootstrap": {"replicates": args.bootstrap, "seed": 80261209, "unit": "whole seed block, keeping all scenes/noise levels paired", "seeds": seeds,
                      "interval": "pointwise 95% percentile; no multiplicity correction"},
        "definitions": {
            "foreground": "true_dimensions > 0; noise is true_dimensions == 0, not truth < 0",
            "all_point_truth": "original per-point truth IDs, including one distinct identity per isolated flypoint",
            "main_comparison": "actual full production labels; no witness/ground-truth filtering or relabeling",
            "ari_subsets": "multi_object means at least two foreground truth IDs; single-object ARI is 0 for any nontrivial split, 1 for one exact cluster",
            "nmi_ami": "scikit-learn arithmetic normalization; identical constant partitions score 1",
            "pair_metrics": "unordered distinct point pairs; precision TP/predicted same pairs, recall TP/true same pairs, F1=2TP/(predicted+true same pairs)",
            "pair_zero_denominator": "precision/recall/rates null when their denominator is zero; F1=1 when both partitions have no same-cluster pair",
            "negative_labels": "raw negative labels, if any, retain ordinary partition semantics in ARI/NMI/AMI; explicit unassigned/noise rates are reported separately",
            "false_merge_pair_rate": "different-truth pairs / predicted-same-cluster pairs; equals 1-pair precision",
            "object_iou": "Hungarian one-to-one maximum total IoU over foreground truth objects and all nonnegative predicted clusters; predicted sizes include noise; unmatched truth objects score 0",
            "object_lcr": "per foreground truth object, largest predicted cluster intersection / truth object size; averaged equally across objects",
            "dimension_f1": "primary per-case macro F1 averages foreground true dimension classes present in that case, zero_division=0; pooled fixed 1/2/3 F1 separately reported",
            "covered": "original WG geometric execution coverage, not full-label assignment and not robust point membership",
            "nominal_certified": "original nominal WG flag, not bounded-noise certification",
            "body_boundary": "generator-marked boundary/contact face, not every geometric boundary point; intersected with true_dimensions == 3",
            "aggregation": "per-case macro means unless pooled_rates is named; null metrics excluded with eligible_cases reported",
            "ci_vs_local": "CI absolute results reported independently; exact frozen replay is compared only to local outputs in the same environment",
        },
        "integrity": integrity, "output_parity": parity, "by_source": by_source,
        "paired_comparisons": comparisons,
    }
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    with Path(str(args.out_prefix) + "_cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    Path(str(args.out_prefix) + "_summary.json").write_text(json.dumps(summary, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({"completed": True, "rows": len(rows), "frozen_comparison": bool(frozen),
                      "elapsed_seconds": perf_counter() - started, "output_parity": {k: {a: b for a, b in v.items() if a != "case_details"} for k, v in parity.items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
