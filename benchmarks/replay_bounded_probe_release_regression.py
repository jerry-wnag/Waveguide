"""Replay the published native suite in exact frozen and experimental checkouts.

This is a clustering-quality regression, not a new label-producing probe arm.
Each checkout runs in a separate Python process and compiles its own native
kernels. The 18 original archive inputs and 24 published CAD variants are
generated once and supplied unchanged to both sources. No old prediction file
or quality score chooses a parameter, label, or stopping point.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


FROZEN_COMMIT = "d9c8900c7872a5870e236983bc48337bdcf7dc74"


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_digest(array):
    import numpy as np
    value = np.ascontiguousarray(array)
    state = hashlib.sha256()
    for text in (value.dtype.str, json.dumps(value.shape)):
        state.update(text.encode() + b"\0")
    state.update(value.tobytes(order="C"))
    return state.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")


def source_manifest(source):
    files = sorted(p for suffix in ("*.py", "*.c", "*.cpp")
                   for p in (source / "waveguide").rglob(suffix))
    return {
        "root": str(source),
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=source, text=True).strip(),
        "production_diff": subprocess.check_output(
            ["git", "diff", "--", "waveguide"], cwd=source, text=True),
        "source_sha256": {str(p.relative_to(source)): file_digest(p) for p in files},
    }


def make_inputs(repo, out):
    import numpy as np
    sys.path.insert(0, str(repo))
    from waveguide._engine.cad_benchmark import rotated
    from waveguide._engine.cad_contact_benchmark import build_poses
    from waveguide._engine.evaluate import archive_specs

    inputs = out / "inputs"
    inputs.mkdir(parents=True)
    rows = []
    for case, phase, seed in archive_specs(repo / "benchmarks/data/archive"):
        source = repo / "benchmarks/data/archive" / (case + ".npz")
        with np.load(source, allow_pickle=False) as item:
            values = {"observed": item["points"], "truth": item["truth"],
                      "true_dimensions": item["true_dimension"]}
        name = "native_" + case
        np.savez_compressed(inputs / (name + ".npz"), **values)
        rows.append({"case": name, "suite": "native18", "phase": phase,
                     "seed": seed, "source_file": str(source.relative_to(repo)),
                     "source_sha256": file_digest(source)})

    cad = repo / "benchmarks/data/cad"
    matrix = np.loadtxt(cad / "cad_coordinates.csv", delimiter=",", skiprows=1)
    points = matrix[:, :3]
    truth, dimension = matrix[:, 3].astype(int), matrix[:, 4].astype(int)
    geometry = json.loads((cad / "contact_geometry.json").read_text())
    for sampling in ("grid", "contact_witnesses"):
        poses, types, dims = build_poses(points, truth, dimension, geometry,
                                        sampling == "contact_witnesses")
        for pose, cloud in poses:
            for trial in range(6):
                moved, y, d, _ = rotated(cloud, types, dims, trial)
                name = f"cad_{sampling}_{pose}_{trial}"
                np.savez_compressed(inputs / (name + ".npz"), observed=moved,
                                    truth=y, true_dimensions=d)
                rows.append({"case": name, "suite": "cad24", "phase": "published",
                             "sampling": sampling, "pose": pose, "trial": trial,
                             "perturbation": "grid" if trial < 3 else "bounded jitter",
                             "seed": 59111 + trial})
    for row in rows:
        path = inputs / (row["case"] + ".npz")
        row["input_file_sha256"] = file_digest(path)
        with np.load(path, allow_pickle=False) as item:
            row["input_array_sha256"] = {key: array_digest(item[key]) for key in item.files}
            row["points"] = len(item["observed"])
    dump(out / "inputs.json", rows)
    return rows


def worker(source, inputs, out):
    # Import no waveguide module before placing the requested checkout first.
    import numpy as np
    import scipy
    import sklearn
    sys.path.insert(0, str(source))
    import waveguide
    from waveguide._engine.evaluate import score
    from waveguide._engine.native import compile_kernel
    from waveguide._engine.solid import compile_geometry
    from waveguide._engine.verify import fit

    if not Path(waveguide.__file__).resolve().is_relative_to(source):
        raise RuntimeError("Waveguide import did not come from requested checkout")
    out.mkdir(parents=True)
    (out / "cases").mkdir()
    (out / "kernels").mkdir()
    manifest = source_manifest(source)
    if manifest["production_diff"]:
        raise RuntimeError("Requested production checkout contains edits")
    manifest.update(
        started_at_utc=datetime.now(timezone.utc).isoformat(),
        versions={"python": platform.python_version(), "numpy": np.__version__,
                  "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        input_manifest_sha256=file_digest(inputs / "inputs.json"),
        imported_package=str(Path(waveguide.__file__).resolve()),
        thread_environment={key: os.environ.get(key) for key in
                            ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        parameters={"method": "v1_indexed", "fit_seed": "case seed + 2718",
                    "refinement": "SurfaceStage()", "inball_ratio": 1.18,
                    "fallback": None, "worker_configuration": "official verify.fit default"},
    )
    dump(out / "manifest.json", manifest)
    compile_kernel(out / "kernels/trace.so")
    compile_geometry(out / "kernels/geometry.so")
    rows = json.loads((inputs / "inputs.json").read_text())
    results = []
    for row in rows:
        path = inputs / "inputs" / (row["case"] + ".npz")
        if file_digest(path) != row["input_file_sha256"]:
            raise AssertionError("Input archive changed")
        with np.load(path, allow_pickle=False) as item:
            x, truth, dims = item["observed"], item["truth"], item["true_dimensions"]
        _, raw, result, seconds, cpu = fit("v1_indexed", x, row["seed"], out / "kernels")
        arrays = {"labels": result.labels, "dimensions": result.dimensions,
                  "covered": result.covered, "nominal_certified": result.certified,
                  "raw_labels": raw.labels, "raw_dimensions": raw.dimensions}
        target = out / "cases" / (row["case"] + ".npz")
        np.savez_compressed(target, **arrays)
        values = score(result.labels, result.dimensions, truth, dims)
        results.append({**row, "metrics": values,
                        "fg_ari": values["ari"],  # all published native/CAD points are foreground
                        "coverage": float(result.covered.mean()),
                        "label_coverage": float(np.mean(result.labels >= 0)),
                        "nominal_certified_fraction": float(result.certified.mean()),
                        "dimension_confusion_0_1_2_3": sklearn.metrics.confusion_matrix(
                            dims, result.dimensions, labels=[0, 1, 2, 3]).tolist(),
                        "seconds_diagnostic_only": seconds, "cpu_seconds_diagnostic_only": cpu,
                        "output_file_sha256": file_digest(target),
                        "output_array_sha256": {key: array_digest(value) for key, value in arrays.items()}})
        print(json.dumps({"source": manifest["commit"][:10], "case": row["case"],
                          "complete": len(results), "total": len(rows), "ari": values["ari"]}),
              flush=True)
    manifest.update(completed=True, completed_at_utc=datetime.now(timezone.utc).isoformat(),
                    cases=results)
    dump(out / "manifest.json", manifest)


def partition_equal(a, b):
    import numpy as np
    def canonical(values):
        _, index, inv = np.unique(values, return_index=True, return_inverse=True)
        return index[inv]
    return bool(np.array_equal(canonical(a), canonical(b)))


def summarize(out, destination):
    import numpy as np
    from benchmarks.evaluate_bounded_probe_clustering import score_arrays
    runs = {arm: json.loads((out / arm / "manifest.json").read_text())
            for arm in ("frozen", "current")}
    if runs["frozen"]["commit"] != FROZEN_COMMIT:
        raise AssertionError("Frozen checkout is not the immutable baseline")
    frozen = {row["case"]: row for row in runs["frozen"]["cases"]}
    rows = []
    for row in runs["current"]["cases"]:
        old = frozen[row["case"]]
        if old["input_array_sha256"] != row["input_array_sha256"]:
            raise AssertionError("Two source runs did not receive byte-identical inputs")
        paired = {key: value for key, value in row.items() if key in
                  ("case", "suite", "phase", "sampling", "pose", "trial", "points", "seed")}
        for key in ("ari", "macro_f1", "line_iou", "sheet_iou", "body_iou", "rare_iou",
                    "body_lcr", "mean_object_lcr", "min_object_lcr", "clusters"):
            paired["frozen_" + key] = old["metrics"].get(key)
            paired["current_" + key] = row["metrics"].get(key)
            paired["delta_" + key] = (row["metrics"][key] - old["metrics"][key]
                                    if row["metrics"].get(key) is not None else None)
        for key in ("coverage", "label_coverage", "nominal_certified_fraction"):
            paired["frozen_" + key] = old[key]
            paired["current_" + key] = row[key]
            paired["delta_" + key] = row[key] - old[key]
        for prefix, item in (("frozen", old), ("current", row)):
            confusion = np.asarray(item["dimension_confusion_0_1_2_3"])
            paired[prefix + "_body_3d_recall"] = float(confusion[3, 3] / confusion[3].sum())
            paired[prefix + "_body_not3d_count"] = int(confusion[3].sum() - confusion[3, 3])
            paired[prefix + "_sheet_as3d_count"] = int(confusion[2, 3])
        for key in ("body_3d_recall", "body_not3d_count", "sheet_as3d_count"):
            paired["delta_" + key] = paired["current_" + key] - paired["frozen_" + key]
        with np.load(out / "frozen/cases" / (row["case"] + ".npz"), allow_pickle=False) as left, \
                np.load(out / "current/cases" / (row["case"] + ".npz"), allow_pickle=False) as right, \
                np.load(out / "inputs" / (row["case"] + ".npz"), allow_pickle=False) as supplied:
            for key in left.files:
                paired[key + "_differing_points"] = int(np.count_nonzero(left[key] != right[key]))
            paired["partition_equal"] = partition_equal(left["labels"], right["labels"])
            if not np.all(supplied["true_dimensions"] > 0):
                raise AssertionError("Published-suite foreground ARI equality no longer applies")
            shared_metrics = {}
            for arm, values in (("frozen", left), ("current", right)):
                shared_metrics[arm] = score_arrays(
                    supplied["truth"], supplied["true_dimensions"], values["labels"],
                    values["dimensions"], values["covered"], values["nominal_certified"])
            for key in ("ari_foreground", "nmi_all", "ami_all", "pair_precision_all",
                        "pair_recall_all", "pair_f1_all", "hungarian_object_iou_mean"):
                for arm in ("frozen", "current"):
                    paired[arm + "_" + key] = shared_metrics[arm][key]
                paired["delta_" + key] = paired["current_" + key] - paired["frozen_" + key]
        rows.append(paired)
    groupings = {
        "native18_all": [r for r in rows if r["suite"] == "native18"],
        "native_development12": [r for r in rows if r["phase"] == "development"],
        "native_validation6": [r for r in rows if r["phase"] == "validation"],
        **{f"cad_{sampling}_{pose}": [r for r in rows if r.get("sampling") == sampling
                                      and r.get("pose") == pose]
           for sampling in ("grid", "contact_witnesses") for pose in ("separated", "contact")},
    }
    groups = {}
    for name, group in groupings.items():
        if not group:
            raise AssertionError(f"No records in declared group {name}")
        value = {"cases": len(group)}
        for key in sorted({k for r in group for k in r if k.startswith(("frozen_", "current_", "delta_"))}):
            present = [r[key] for r in group if r.get(key) is not None]
            value[key + "_mean"] = float(np.mean(present)) if present else None
            value[key + "_min"] = float(np.min(present)) if present else None
            value[key + "_max"] = float(np.max(present)) if present else None
        value["all_arrays_equal"] = all(r[k] == 0 for r in group
                                        for k in r if k.endswith("_differing_points"))
        value["worst_ari_case"] = min(group, key=lambda r: r["frozen_ari"])
        value["worst_dimension_f1_case"] = min(group, key=lambda r: r["frozen_macro_f1"])
        value["worst_body_recall_case"] = min(group, key=lambda r: r["frozen_body_3d_recall"])
        groups[name] = value
    repo = Path(runs["current"]["root"])
    reference_native = {"native_" + row["case"]: row for row in csv.DictReader(
        (repo / "benchmarks/reference/v1/waveguide.csv").open())}
    reference_cad = {f"cad_{row['sampling']}_{row['pose']}_{row['trial']}": row for row
        in csv.DictReader((repo / "benchmarks/reference/cad/contact_metrics.csv").open())
        if row["method"] == "Waveguide"}
    historical_differences = []
    for row in rows:
        archived = (reference_native if row["suite"] == "native18" else reference_cad)[row["case"]]
        changes = {key: row["frozen_" + key] - float(archived[key])
                   for key in ("ari", "macro_f1", "line_iou", "sheet_iou", "body_iou")
                   if abs(row["frozen_" + key] - float(archived[key])) > 1e-12}
        if changes:
            historical_differences.append({"case": row["case"], "metric_delta_to_historical": changes})
    result = {
        "completed": True, "cases": len(rows), "source_commits": {arm: value["commit"]
            for arm, value in runs.items()},
        "scope": "18 published native inputs plus 24 published CAD variants, paired exact sources",
        "candidate_status": "Current production defaults; new bounded searches produce no label arm",
        "all_arrays_equal": all(v["all_arrays_equal"] for v in groups.values()),
        "all_partition_equal": all(r["partition_equal"] for r in rows),
        "max_absolute_ari_delta": max(abs(r["delta_ari"]) for r in rows),
        "point_totals": sum(r["points"] for r in rows),
        "runner_replay_sha256": file_digest(out / "executed_replay_script.py"),
        "analysis_runner_sha256": file_digest(__file__),
        "common_metric_script_sha256": file_digest(repo / "benchmarks/evaluate_bounded_probe_clustering.py"),
        "historical_reference_comparison": {
            "fields": ["ari", "macro_f1", "line_iou", "sheet_iou", "body_iou"],
            "absolute_tolerance": 1e-12, "matching_cases": len(rows) - len(historical_differences),
            "different_cases": historical_differences,
            "native_reference_sha256": file_digest(repo / "benchmarks/reference/v1/waveguide.csv"),
            "cad_reference_sha256": file_digest(repo / "benchmarks/reference/cad/contact_metrics.csv")},
        "differing_points": {key: sum(row[key] for row in rows) for key in rows[0]
                             if key.endswith("_differing_points")},
        "groups": groups, "rows": rows,
        "notes": ["Quality-only replay; elapsed seconds are not a new performance result.",
                  "The native archive has 12 development and 6 validation inputs, not 18 fresh tests.",
                  "All 42 inputs contain foreground objects; foreground ARI equals all-point ARI.",
                  "Instance IoU uses the published score: dominant predicted cluster per true object, not Hungarian IoU.",
                  "No ABC, high-dimensional, Hopkins, LiDAR, or cosmology re-evaluation is claimed."],
        "input_manifest": json.loads((out / "inputs.json").read_text()),
        "source_manifests": runs,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    dump(destination.with_suffix(".json"), result)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with destination.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({key: result[key] for key in ("cases", "all_arrays_equal", "point_totals",
                                                   "max_absolute_ari_delta", "differing_points")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("/tmp/wg-bounded-probe-release-regression"))
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--worker-source", type=Path)
    parser.add_argument("--worker-out", type=Path)
    args = parser.parse_args()
    if args.worker_source is not None:
        worker(args.worker_source.resolve(), args.out.resolve(), args.worker_out.resolve())
        return
    args.repo, args.frozen, args.out = args.repo.resolve(), args.frozen.resolve(), args.out.resolve()
    if args.out.exists():
        parser.error("Output directory already exists; choose a fresh directory")
    args.out.mkdir(parents=True)
    (args.out / "executed_replay_script.py").write_bytes(Path(__file__).read_bytes())
    make_inputs(args.repo, args.out)
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for arm, source in (("frozen", args.frozen), ("current", args.repo)):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--frozen", str(args.frozen),
                        "--out", str(args.out), "--worker-source", str(source), "--worker-out",
                        str(args.out / arm)], check=True, env=environment, cwd=source)
    destination = args.destination or args.repo / (
        "experiments/six_local_fixes/results/bounded_probe_release_regression")
    summarize(args.out, destination)


if __name__ == "__main__":
    main()
