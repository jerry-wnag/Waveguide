"""Six frozen verification inputs and worker-count controls for the pilot.

Run only after other timing jobs have stopped. All cases, arms and repeats are
executed serially; workers=4 parallelizes only one estimator's seed batch.
Compilation and one warm fit per timed arm/worker configuration are excluded.
Every recorded timing includes point-tree/chart construction, fit and refine.
Ground truth and stored historical predictions never enter inference.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import scipy
import sklearn
from sklearn.metrics import adjusted_rand_score, f1_score
from threadpoolctl import threadpool_info, threadpool_limits

from waveguide._engine.baseline.waveguide import Waveguide as BaseWaveguide
from waveguide._engine.evaluate import archive_specs

from .data_metrics import make_scene, score
from .run_study import (
    ARMS, BASE_SHA, ROOT, build_kernels, digest_array, fit_arm, serializable,
    source_manifest, write_flat_csv, write_json,
)


VERIFY_NAMES = {
    "verify_density_2", "verify_density_5", "verify_elbow",
    "verify_oblique", "verify_rare", "verify_tight_sheet",
}
PARALLEL_ARMS = ("frozen_native", "path_history")
REPEATS = 3
WORKERS = (1, 4)
FIELDS = ("labels", "dimensions", "covered", "certified")


def sources():
    result = source_manifest()
    path = Path(__file__).resolve()
    result[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def canonical_partition(labels):
    """Represent each cluster by its first input-row index, ignoring label IDs."""
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    return first[inverse]


def prediction(result, raw):
    arrays = {key: np.asarray(getattr(result, key)).copy() for key in FIELDS}
    arrays.update({f"raw_{key}": np.asarray(getattr(raw, key)).copy() for key in FIELDS})
    return arrays


def compare(left, right, prefix):
    """Separate exact label-ID equality from equality up to a relabeling."""
    result = {}
    for stage in ("", "raw_"):
        a, b = left[f"{stage}labels"], right[f"{stage}labels"]
        result[f"{prefix}_{stage}partition_equal"] = bool(np.array_equal(
            canonical_partition(a), canonical_partition(b)))
        for key in FIELDS:
            name = f"{stage}{key}"
            same = np.asarray(left[name]) == np.asarray(right[name])
            result[f"{prefix}_{name}_equal"] = bool(np.all(same))
            result[f"{prefix}_{name}_mismatch_count"] = int(np.count_nonzero(~same))
    return result


def fit_and_record(points, kernels, arm, seed, workers, out, case, repeat):
    # fit_arm starts its timer before construct(); no geometry is reused across
    # recorded fits. Disable optional trace-capture hooks in every control arm.
    model, raw, result, _, _, wall, cpu = fit_arm(
        points, kernels, arm, seed, workers=workers, capture=False)
    arrays = prediction(result, raw)
    filename = f"{case}__{arm}__w{workers}__r{repeat}.npz"
    np.savez_compressed(out / "predictions" / filename, **arrays)
    row = {
        "case": case, "arm": arm, "seed": int(seed), "workers": workers,
        "batch_size": 8, "repeat": repeat, "points": len(points),
        "input_sha256": digest_array(points),
        "prediction_sha256": digest_array(result.labels),
        "partition_sha256": digest_array(canonical_partition(result.labels)),
        "wall_seconds": float(wall), "process_cpu_seconds": float(cpu),
        "cpu_seconds": float(cpu), "capture": False,
        "prediction_file": f"predictions/{filename}",
        "seeds": result.stats.get("seeds"), "rays": result.stats.get("rays"),
        "raw_n_clusters": int(len(np.unique(raw.labels))),
        "stats": result.stats,
    }
    # The returned model is intentionally not reused in another recorded fit.
    del model
    return row, arrays


def append_rows(rows, section, out):
    with (out / f"{section}.jsonl").open("a") as stream:
        for row in rows:
            stream.write(json.dumps(row, default=serializable, allow_nan=False) + "\n")
        stream.flush()


def base_manifest(section, configurations):
    default_batch = inspect.signature(BaseWaveguide.fit).parameters["batch_size"].default
    if default_batch != 8:
        raise RuntimeError("The required frozen batch size is no longer 8")
    changed = subprocess.check_output(
        ["git", "diff", BASE_SHA, "--", "waveguide"], cwd=ROOT, text=True)
    if changed:
        raise RuntimeError("Frozen engine differs from v1.0.0")
    return {
        "section": section, "base_sha": BASE_SHA,
        "code_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": sources(), "configurations": configurations,
        "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
        "sklearn": sklearn.__version__, "platform": platform.platform(),
        "command": " ".join(sys.argv), "batch_size": 8,
        "case_execution": "serial; no concurrent cases, arms or repeats",
        "inference_inputs": "observed XYZ only plus prescribed fit random state",
        "capture": False,
        "timing_scope": "construct point tree/charts + fit + final SurfaceStage refine; scoring and serialization excluded",
        "cpu_definition": "time.process_time, including CPU consumed by this process's worker threads",
        "warmup": "build/load both compiled kernels, then one excluded full fit per timed arm/worker configuration",
        "threadpool_limits": 1, "threadpool_state": threadpool_info(),
        "environment_thread_settings": {k: os.environ.get(k) for k in (
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "comparison_definitions": {
            "partition_equal": "exact equality of cluster partitions, invariant to cluster-ID permutation",
            "labels_equal": "exact equality of integer label IDs in original input order",
            "dimensions_equal": "exact per-point intrinsic-dimension equality",
            "covered_equal": "exact per-point covered mask equality",
            "certified_equal": "exact per-point certified mask equality",
            "raw_prefix": "same tests before final SurfaceStage refinement",
        },
        "complete": False,
    }


def prepare(out, section):
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("jsonl", "csv"):
        if (out / f"{section}.{suffix}").exists():
            raise FileExistsError(f"{section} output exists; select a fresh --out")
    (out / "predictions").mkdir(exist_ok=True)


def finish(out, section, manifest, rows, summary):
    write_flat_csv(rows, out / f"{section}.csv")
    write_json(out / f"{section}_summary.json", summary)
    write_flat_csv(summary, out / f"{section}_summary.csv")
    manifest["finished_rows"] = len(rows)
    manifest["source_unchanged_during_run"] = manifest["source_sha256"] == sources()
    manifest["complete"] = (
        len(rows) == manifest["expected_rows"] and manifest["source_unchanged_during_run"])
    write_json(out / f"{section}_manifest.json", manifest)
    if not manifest["source_unchanged_during_run"]:
        raise RuntimeError("Sources changed during controls; replay is required")


def run_regression(out, kernels):
    section = "regression"
    prepare(out, section)
    archive = ROOT / "benchmarks" / "data" / "archive"
    specs = [(name, phase, seed) for name, phase, seed in archive_specs(archive)
             if name in VERIFY_NAMES]
    if len(specs) != 6 or {x[0] for x in specs} != VERIFY_NAMES:
        raise RuntimeError("Expected exactly the original six verification inputs")
    configs = [{"case": name, "phase": phase, "seed": seed,
                "input_file": str((archive / f"{name}.npz").relative_to(ROOT)),
                "input_file_sha256": hashlib.sha256((archive / f"{name}.npz").read_bytes()).hexdigest()}
               for name, phase, seed in specs]
    manifest = base_manifest(section, configs)
    manifest.update(arms=list(ARMS), workers=[1], measured_repeats=1,
                    expected_rows=18,
                    historical_prediction_note="Only points/truth/true_dimension are read. The archive's prediction fields are not used as a v1.0.0 reference; comparisons use the paired native frozen rerun.",
                    preservation_reference="same input and original fit seed; frozen_native rerun")
    write_json(out / f"{section}_manifest.json", manifest)
    with np.load(archive / f"{specs[0][0]}.npz", allow_pickle=False) as saved:
        warm_points = saved["points"].copy()
    for arm in ARMS:
        fit_arm(warm_points, kernels, arm, specs[0][2], workers=1, capture=False)
    rows = []
    for index, (name, phase, seed) in enumerate(specs):
        with np.load(archive / f"{name}.npz", allow_pickle=False) as saved:
            points = saved["points"].copy()
            truth = saved["truth"].copy()
            true_dimension = saved["true_dimension"].copy()
        native = None
        # Native first provides a paired reference. The two intervention arms
        # alternate order; these single fits are precision regressions, not a
        # repeated runtime benchmark.
        order = (ARMS[0], *ARMS[1:]) if index % 2 == 0 else (ARMS[0], *ARMS[:0:-1])
        case_rows = []
        for arm in order:
            row, arrays = fit_and_record(points, kernels, arm, seed, 1, out, name, 1)
            if native is None:
                native = arrays
            row.update(phase=phase, **score(truth, arrays["labels"]))
            row["raw_ari"] = float(adjusted_rand_score(truth, arrays["raw_labels"]))
            row["dimension_macro_f1"] = float(f1_score(
                true_dimension, arrays["dimensions"], labels=np.unique(true_dimension),
                average="macro", zero_division=0))
            row["dimension_accuracy"] = float(np.mean(true_dimension == arrays["dimensions"]))
            row.update(compare(arrays, native, "vs_native"))
            case_rows.append(row)
            print(json.dumps({"section": section, "case": name, "arm": arm,
                              "ari": row["ari"], "wall_seconds": row["wall_seconds"],
                              "partition_equal": row["vs_native_partition_equal"]}), flush=True)
        append_rows(case_rows, section, out)
        rows.extend(case_rows)
        write_flat_csv(rows, out / f"{section}.csv")
    summary = []
    for arm in ARMS:
        part = [r for r in rows if r["arm"] == arm]
        summary.append({"arm": arm, "n_cases": len(part),
                        **{key: float(np.mean([r[key] for r in part])) for key in
                           ("ari", "macro_matched_iou", "dimension_macro_f1", "wall_seconds", "process_cpu_seconds")},
                        **{f"{key}_cases": sum(bool(r[f"vs_native_{key}"]) for r in part)
                           for key in ("partition_equal", "labels_equal", "dimensions_equal",
                                       "covered_equal", "certified_equal")}})
    finish(out, section, manifest, rows, summary)


def parallel_configurations():
    return [dict(geometry=geometry, angle_deg=angle, noise_ratio=0.1,
                 sampling="uniform", seed=81002, n_per_surface=600)
            for geometry, angle in itertools.product(("planes", "curved"), (90, 20))]


def run_parallel(out, kernels):
    section = "parallel"
    prepare(out, section)
    configs = parallel_configurations()
    manifest = base_manifest(section, configs)
    manifest.update(arms=list(PARALLEL_ARMS), workers=list(WORKERS),
                    measured_repeats=REPEATS, expected_rows=48,
                    preservation_reference="same arm and same repeat with workers=1; repeated fits also compared to same-arm same-worker repeat 1",
                    timing_note="Three full fresh fits per arm/worker/case. Compare per-case medians; worker creation and synchronization remain inside every timing. No claim of cross-machine speedup.")
    write_json(out / f"{section}_manifest.json", manifest)
    warm_points, _, _ = make_scene(**configs[0])
    combinations = list(itertools.product(PARALLEL_ARMS, WORKERS))
    for arm, workers in combinations:
        fit_arm(warm_points, kernels, arm, 81002, workers=workers, capture=False)
    rows = []
    for index, config in enumerate(configs):
        points, truth, metadata = make_scene(**config)
        name = f"parallel_{config['geometry']}_a{config['angle_deg']:02d}_noise0.10_s81002"
        case_rows, predictions = [], {}
        for repeat in range(1, REPEATS + 1):
            offset = (index + repeat - 1) % len(combinations)
            order = combinations[offset:] + combinations[:offset]
            for arm, workers in order:
                row, arrays = fit_and_record(
                    points, kernels, arm, config["seed"], workers, out, name, repeat)
                row.update(config)
                row.update(score(truth, arrays["labels"], metadata))
                predictions[arm, workers, repeat] = arrays
                case_rows.append(row)
                print(json.dumps({"section": section, "case": name, "arm": arm,
                                  "workers": workers, "repeat": repeat,
                                  "ari": row["ari"], "wall_seconds": row["wall_seconds"],
                                  "process_cpu_seconds": row["process_cpu_seconds"]}), flush=True)
        # All pairs now exist even when worker=4 was counterbalanced first.
        for row in case_rows:
            arm, workers, repeat = row["arm"], row["workers"], row["repeat"]
            arrays = predictions[arm, workers, repeat]
            row.update(compare(arrays, predictions[arm, 1, repeat], "vs_worker1_same_repeat"))
            row.update(compare(arrays, predictions[arm, workers, 1], "vs_same_worker_repeat1"))
            row.update(compare(arrays, predictions[arm, 1, 1], "vs_worker1_repeat1"))
        append_rows(case_rows, section, out)
        rows.extend(case_rows)
        write_flat_csv(rows, out / f"{section}.csv")
    summary = []
    for case, arm in sorted({(r["case"], r["arm"]) for r in rows}):
        serial = [r for r in rows if r["case"] == case and r["arm"] == arm and r["workers"] == 1]
        parallel = [r for r in rows if r["case"] == case and r["arm"] == arm and r["workers"] == 4]
        sw = float(np.median([r["wall_seconds"] for r in serial]))
        pw = float(np.median([r["wall_seconds"] for r in parallel]))
        sc = float(np.median([r["process_cpu_seconds"] for r in serial]))
        pc = float(np.median([r["process_cpu_seconds"] for r in parallel]))
        summary.append({"case": case, "arm": arm, "repeats_per_worker": REPEATS,
                        "worker1_wall_median": sw, "worker4_wall_median": pw,
                        "wall_speedup_1_over_4": sw / pw,
                        "worker1_cpu_median": sc, "worker4_cpu_median": pc,
                        "cpu_ratio_4_over_1": pc / sc,
                        **{f"parallel_{key}_all_repeats": all(r[f"vs_worker1_same_repeat_{key}"] for r in parallel)
                           for key in ("partition_equal", "labels_equal", "dimensions_equal",
                                       "covered_equal", "certified_equal")},
                        "serial_repeat_partition_stable": all(r["vs_same_worker_repeat1_partition_equal"] for r in serial),
                        "parallel_repeat_partition_stable": all(r["vs_same_worker_repeat1_partition_equal"] for r in parallel)})
    finish(out, section, manifest, rows, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=("regression", "parallel", "all"), default="all")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    # Limit BLAS arithmetic, not the estimator's explicitly requested workers.
    # Record effective threadpool state in each section manifest.
    with threadpool_limits(limits=1):
        kernels = build_kernels()
        if args.section in ("regression", "all"):
            run_regression(args.out, kernels)
        if args.section in ("parallel", "all"):
            run_parallel(args.out, kernels)


if __name__ == "__main__":
    main()
