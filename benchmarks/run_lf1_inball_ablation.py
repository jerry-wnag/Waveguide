"""Paired LF1 inball-threshold ablation on FreeCAD and geometric controls.

This is deliberately a threshold-sensitivity pilot, not a claim that QR search or
hysteresis has been validated. It runs only from the isolated LF experiment branch. The frozen implementation already enumerates all
3-cliques in the observed chord graph and sorts candidate tetrahedra by inradius.
"""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import zipfile
from statistics import mean
from time import perf_counter, process_time

import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.metrics import confusion_matrix

from waveguide._engine import verify
from waveguide._engine.chords import ChordProbe, auxiliary, chord_decode
from waveguide._engine.evaluate import score
from waveguide._engine.native import compile_kernel
from waveguide._engine.pressure import fixture
from waveguide._engine.solid import SphericalHash, compile_geometry
from waveguide._engine.release import WaveguideV1
from waveguide._engine.waveguide_v02 import directions


THRESHOLDS = (1.18, 1.10, 1.00, 0.90)


def array_sha256(value, dtype):
    return hashlib.sha256(np.asarray(value, dtype=dtype).tobytes(order="C")).hexdigest()


def save_case_input(out, case, points, truth, dimension, metadata):
    """Persist each ordered input once, independently of the prediction arms."""
    path = out / "pointwise" / "inputs" / f"{case}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            for key, value in (("points", points), ("truth", truth),
                               ("true_dimensions", dimension)):
                np.testing.assert_array_equal(saved[key], value, err_msg=f"{case}: {key}")
        return
    np.savez_compressed(
        path, points=points, truth=truth, true_dimensions=dimension,
        xyz_sha256=array_sha256(points, "<f8"),
        truth_sha256=array_sha256(truth, "<i8"),
        dimensions_sha256=array_sha256(dimension, "<i8"),
        metadata_json=json.dumps(metadata, sort_keys=True),
    )


def save_prediction(out, arm, case, raw, result, config):
    path = out / "pointwise" / arm / f"{case}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, labels=result.labels, dimensions=result.dimensions,
        raw_labels=raw.labels, raw_dimensions=raw.dimensions,
        labels_sha256=array_sha256(result.labels, "<i8"),
        dimensions_sha256=array_sha256(result.dimensions, "<i8"),
        config_json=json.dumps(config, sort_keys=True),
        stats_json=json.dumps(result.stats, sort_keys=True),
        raw_stats_json=json.dumps(raw.stats, sort_keys=True),
    )
    return path


def assert_prediction_equal(path, raw, result, context):
    """Require exact point order and numeric labels, including the pre-refine result."""
    with np.load(path, allow_pickle=False) as expected:
        comparisons = (("labels", result.labels), ("dimensions", result.dimensions),
                       ("raw_labels", raw.labels), ("raw_dimensions", raw.dimensions))
        for key, actual in comparisons:
            if not np.array_equal(actual, expected[key]):
                mismatches = int(np.count_nonzero(actual != expected[key]))
                raise AssertionError(f"{context}: {key} differs at {mismatches} points")


def threshold_arm(threshold):
    return f"threshold_{threshold:.2f}".replace(".", "p")


def prediction_config(record, threshold, fallback=None, **extra):
    return {
        "method": "v1_indexed", "inball_min_ratio": threshold,
        "inball_fallback_ratio": fallback,
        "fit_random_state": int(record["seed"]) + 2718, "workers": 1,
        "probe_config": asdict(verify.ProbeConfig()),
        "fit_surface_stage": asdict(verify.SurfaceStage(False, False)),
        "refinement_surface_stage": asdict(verify.SurfaceStage()),
        "volume_aabb": True, "reuse_relay_geometry": True,
        "xyz_sha256": record["xyz_sha256"], **extra,
    }


def write_provenance(args, *, complete=False):
    root = Path(__file__).resolve().parents[1]

    def git(*arguments):
        return subprocess.check_output(["git", *arguments], cwd=root, text=True).strip()

    path = args.out / "provenance.json"
    if complete:
        provenance = json.loads(path.read_text(encoding="utf-8"))
        provenance["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        provenance["peak_process_rss_kib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        provenance["pointwise_files"] = {
            str(p.relative_to(args.out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((args.out / "pointwise").rglob("*.npz"))
        }
        provenance["completed"] = True
    else:
        source_paths = sorted(set(
            list((root / "waveguide").rglob("*.py"))
            + list((root / "waveguide").rglob("*.c"))
            + list((root / "waveguide").rglob("*.cpp"))
            + [Path(__file__).resolve(), root / ".github/workflows/wg-lf1-ablation.yml"]
        ))
        provenance = {
            "started_at_utc": datetime.now(timezone.utc).isoformat(), "completed": False,
            "git_commit": git("rev-parse", "HEAD"),
            "git_status": git("status", "--porcelain"),
            "git_diff_sha256": hashlib.sha256(
                subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=root)
            ).hexdigest(),
            "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in source_paths},
            "python": sys.version, "platform": platform.platform(),
            "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
            "thread_environment": {key: os.environ.get(key) for key in
                                   ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "arguments": {key: str(value) if isinstance(value, Path) else value
                          for key, value in vars(args).items()},
            "input_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in (args.cad_data, args.contact_geometry, args.cad_archive)
                             if p is not None},
            "pointwise_schema": {
                "inputs": "points/truth/true_dimensions in the exact evaluated order; one NPZ per case",
                "predictions": "labels/dimensions and raw_labels/raw_dimensions before refinement",
                "comparison": "np.array_equal; no relabeling, tolerance, or aggregate-metric substitute",
            },
        }
    path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rotate_cad(x, y, d, index):
    """Match the repository's six-trial CAD design, including its 8% jitter arm."""
    rng = np.random.default_rng(59111 + index)
    points = x.copy()
    if index >= 3:
        magnitude = .08 * np.asarray([1.6, 2.1, 4.])[y] * rng.uniform(0, 1, len(points))
        axis = rng.normal(size=points.shape)
        points += axis / np.linalg.norm(axis, axis=1, keepdims=True) * magnitude[:, None]
    matrix = np.eye(3) if index == 0 else Rotation.random(random_state=rng).as_matrix()
    order = rng.permutation(len(points))
    return points[order] @ matrix.T, y[order], d[order]


def run_cad(data_path, out, cad_trials):
    matrix = np.loadtxt(data_path, delimiter=",", skiprows=1)
    x, y, d = matrix[:, :3], matrix[:, 3].astype(int), matrix[:, 4].astype(int)
    trace = compile_kernel(out / "trace.so")
    geometry = compile_geometry(out / "geometry.so")
    rows = []
    for index in range(cad_trials):
        points, truth, dimension = rotate_cad(x, y, d, index)
        seed = 59111 + index
        case = f"cad_pilot_{index}"
        save_case_input(out, case, points, truth, dimension, {"trial": index, "seed": seed})
        for threshold in THRESHOLDS:
            model = WaveguideV1(
                points, kernel=trace, geometry_kernel=geometry, frame_kernel=geometry,
                volume_aabb=True, reuse_relay_geometry=True,
                inball_min_ratio=threshold,
            )
            wall, cpu = perf_counter(), process_time()
            result = model.fit(random_state=seed + 2718, workers=1)
            wall, cpu = perf_counter() - wall, process_time() - cpu
            save_prediction(out, threshold_arm(threshold), case, result, result, {
                "call": "WaveguideV1.fit", "post_fit_refine": False,
                "inball_min_ratio": threshold, "inball_fallback_ratio": None,
                "fit_random_state": seed + 2718, "workers": 1,
                "volume_aabb": True, "reuse_relay_geometry": True,
                "xyz_sha256": array_sha256(points, "<f8"),
            })
            metrics = score(result.labels, result.dimensions, truth, dimension)
            cm = confusion_matrix(dimension, result.dimensions, labels=[0, 1, 2, 3])
            rows.append({
                "trial": index,
                "sampling": "clean" if index < 3 else "bounded_8pct_jitter",
                "threshold": threshold,
                "points": len(points),
                **metrics,
                "base_3d_recall": float(cm[3, 3] / max(1, cm[3].sum())),
                "base_3d_precision": float(cm[3, 3] / max(1, cm[:, 3].sum())),
                "dimension_confusion": json.dumps(cm.tolist()),
                "seconds": wall,
                "cpu_seconds": cpu,
                "chord_checks": result.stats.get("chord_checks", 0),
                "chord_rejected": result.stats.get("chord_rejected", 0),
                "chord_split_channels": result.stats.get("chord_split_channels", 0),
                "inball_candidate_count": result.stats.get("inball_candidate_count", 0),
                "inball_eligible_count": result.stats.get("inball_eligible_count", 0),
                "inball_candidates_tested": result.stats.get("inball_candidates_tested", 0),
                "inball_occupancy_passes": result.stats.get("inball_occupancy_passes", 0),
                "inball_max_radius_ratio": result.stats.get("inball_max_radius_ratio", 0.),
                "hard_shell_points": result.stats.get("hard_shell_points", 0),
                "shell_overrides": result.stats.get("shell_overrides", 0),
                "shell_added": result.stats.get("shell_added", 0),
            })
            print(json.dumps(rows[-1]), flush=True)
    write_csv(out / "cad_thresholds.csv", rows)
    return rows


def control_cloud(geometry, sampling, seed):
    rng = np.random.default_rng(seed)
    if geometry in ("sheets", "cube_corner"):
        xyz = fixture(geometry, sampling, rng)
    else:
        xyz = auxiliary(geometry)
    rotation = Rotation.random(random_state=np.random.default_rng(seed + 500)).as_matrix()
    return xyz @ rotation.T


def run_controls(out, control_trials, intersection_trials):
    kernel = compile_geometry(out / "control_geometry.so")
    specs = (
        ("sheets", "uniform", False),
        ("sheets", "jitter", False),
        ("cube_corner", "uniform", True),
        ("cube_corner", "jitter", True),
        ("sphere_shell_9", "uniform", False),
        ("flat_corner", "uniform", False),
        ("bent_sheet", "uniform", False),
    )
    rows = []
    for geometry, sampling, expected_solid in specs:
        trial_count = intersection_trials if geometry in ("sheets", "cube_corner") else control_trials
        for trial in range(trial_count):
            seed = 72031 + 1000 * len(rows) + trial
            points = control_cloud(geometry, sampling, seed)
            model = ChordProbe(points)
            origin = int(np.linalg.norm(model.points, axis=1).argmin())
            bank = model.probe(origin, directions(64))
            pitch = float(np.median(model.spacing))
            with SphericalHash(kernel, model.points, pitch) as grid:
                for threshold in THRESHOLDS:
                    diagnostics = {}
                    wall = perf_counter()
                    solid, planes, logs = chord_decode(
                        model, origin, readout=bank, grid=grid, test_inball=True,
                        short_circuit=True, min_radius_ratio=threshold,
                        diagnostics=diagnostics,
                    )
                    elapsed = perf_counter() - wall
                    rows.append({
                        "geometry": geometry,
                        "sampling": sampling,
                        "trial": trial,
                        "threshold": threshold,
                        "expected_solid": expected_solid,
                        "predicted_solid": bool(solid),
                        "correct": bool(solid) == expected_solid,
                        "plane_modes": len(planes),
                        "radius_candidates": diagnostics.get("inball_candidate_count", 0),
                        "eligible_candidates": diagnostics.get("inball_eligible_count", 0),
                        "tested_candidates": diagnostics.get("inball_candidates_tested", 0),
                        "occupancy_passes": diagnostics.get("inball_occupancy_passes", 0),
                        "max_radius_over_eps": diagnostics.get("inball_max_radius_ratio", 0.),
                        "seconds": elapsed,
                        "shell_log": json.dumps(logs),
                    })
    write_csv(out / "geometric_controls.csv", rows)
    return rows


def build_cad_poses(points, truth, dimension, geometry, witnesses):
    """Local copy of the deterministic pose constructor; avoids importing plotting dependencies."""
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


def archived_records(archive):
    main_records = json.loads(archive.read("inputs/cases.json"))
    main_records = [r for r in main_records if r.get("role") == "evaluation"]
    validation_records = json.loads(archive.read("validation_inputs/cases.json"))
    return main_records + validation_records


def reconstruct_archived_case(record, source, geometry):
    source_points, source_truth, source_dim = source
    poses, truth, dimension = build_cad_poses(
        source_points, source_truth, source_dim, geometry,
        record["sampling"] != "grid",
    )
    canonical = poses[1][1]
    trial = int(record["trial"])
    seed = 59111 + trial
    rng = np.random.default_rng(seed)
    jitter_rng = rng if trial >= 3 else np.random.default_rng(seed + 10000)
    sizes = jitter_rng.uniform(0, 1, len(canonical))
    axis = jitter_rng.normal(size=canonical.shape)
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    rotation = np.eye(3) if trial == 0 else Rotation.random(random_state=rng).as_matrix()
    order = rng.permutation(len(canonical))
    pitch = np.asarray([1.6, 2.1, 4.0])[truth]
    magnitude = (float(record["jitter_percent"]) / 100.0) * pitch * sizes
    points = (canonical + axis * magnitude[:, None])[order] @ rotation.T
    truth, dimension = truth[order], dimension[order]
    digest = hashlib.sha256(points.astype("<f8").tobytes(order="C")).hexdigest()
    if digest != record["xyz_sha256"]:
        raise AssertionError(f"Reconstructed coordinate hash mismatch for {record['name']}")
    return points, truth, dimension


def verify_saved_archived_inputs(archive, records, source, geometry):
    members = set(archive.namelist())
    for record in records:
        for prefix in ("inputs", "validation_inputs"):
            path = f"{prefix}/{record['name']}.npz"
            if path not in members:
                continue
            points, truth, dimension = reconstruct_archived_case(record, source, geometry)
            with np.load(io.BytesIO(archive.read(path)), allow_pickle=False) as data:
                np.testing.assert_array_equal(points, data["points"], err_msg=path)
                np.testing.assert_array_equal(truth, data["truth"], err_msg=path)
                np.testing.assert_array_equal(dimension, data["dimensions"], err_msg=path)


def run_original_failure_replays(archive_path, out, cad_data, contact_geometry,
                                thresholds=THRESHOLDS):
    """Run the full 84-case evaluation and 36-case holdout from the archived CAD audit."""
    source_matrix = np.loadtxt(cad_data, delimiter=",", skiprows=1)
    source = (source_matrix[:, :3], source_matrix[:, 3].astype(int),
              source_matrix[:, 4].astype(int))
    geometry = json.loads(contact_geometry.read_text(encoding="utf-8"))
    kernel_dir = out / "archive_kernels"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    compile_kernel(kernel_dir / "trace.so")
    compile_geometry(kernel_dir / "geometry.so")
    rows = []
    with zipfile.ZipFile(archive_path) as archive:
        records = archived_records(archive)
        verify_saved_archived_inputs(archive, records, source, geometry)
        frozen_reference = {
            row["name"]: row
            for row in csv.DictReader(io.StringIO(archive.read("results/frozen.csv").decode("utf-8")))
        }
        for record in records:
            points, truth, dimension = reconstruct_archived_case(record, source, geometry)
            save_case_input(out, record["name"], points, truth, dimension, record)
            for threshold in thresholds:
                _, raw, result, elapsed, cpu = verify.fit(
                    "v1_indexed", points, int(record["seed"]), kernel_dir,
                    inball_min_ratio=threshold,
                )
                save_prediction(out, threshold_arm(threshold), record["name"], raw, result,
                                prediction_config(record, threshold))
                metrics = score(result.labels, result.dimensions, truth, dimension)
                cm = confusion_matrix(dimension, result.dimensions, labels=[0, 1, 2, 3])
                body = dimension == 3
                rod = truth == 0
                base = truth == 2
                rod_labels, rod_counts = np.unique(result.labels[rod], return_counts=True)
                base_labels, base_counts = np.unique(result.labels[base], return_counts=True)
                rod_main = int(rod_labels[rod_counts.argmax()])
                base_main = int(base_labels[base_counts.argmax()])
                common = np.intersect1d(rod_labels, base_labels)
                cross_pairs = sum(
                    int(np.count_nonzero(result.labels[rod] == label)
                        * np.count_nonzero(result.labels[base] == label))
                    for label in common
                )
                baseline_match = None
                baseline_ari_delta = None
                baseline_recall_delta = None
                if threshold == 1.18 and record["name"] in frozen_reference:
                    ref = frozen_reference[record["name"]]
                    baseline_ari_delta = abs(float(ref["ari"]) - float(metrics["ari"]))
                    baseline_recall_delta = abs(
                        float(ref["body_dimension_recall"])
                        - float(np.mean(result.dimensions[body] == 3))
                    )
                    baseline_match = baseline_ari_delta <= 1e-4 and baseline_recall_delta <= 1e-9
                row = {
                    "case": record["name"],
                    "role": record.get("role", "validation"),
                    "sampling": record["sampling"],
                    "trial": record["trial"],
                    "seed": record["seed"],
                    "jitter_percent": record["jitter_percent"],
                    "threshold": threshold,
                    "points": len(points),
                    "xyz_sha256": record["xyz_sha256"],
                    "frozen_reference_match": baseline_match,
                    "baseline_ari_abs_delta": baseline_ari_delta,
                    "baseline_3d_recall_abs_delta": baseline_recall_delta,
                    **metrics,
                    "base_3d_recall": float(np.mean(result.dimensions[body] == 3)),
                    "base_3d_precision": float(cm[3, 3] / max(1, cm[:, 3].sum())),
                    "dimension_confusion": json.dumps(cm.tolist()),
                    "nonbase_as3d": int(np.count_nonzero((dimension != 3) & (result.dimensions == 3))),
                    "rod_base_share_main_label": int(rod_main == base_main),
                    "cross_pair_fraction": float(cross_pairs / max(1, int(rod.sum()) * int(base.sum()))),
                    "seconds": elapsed,
                    "cpu_seconds": cpu,
                    "chord_checks": result.stats.get("chord_checks", 0),
                    "chord_rejected": result.stats.get("chord_rejected", 0),
                    "volume_channels": result.stats.get("volume_channels", 0),
                    "inball_candidate_count": result.stats.get("inball_candidate_count", 0),
                    "inball_eligible_count": result.stats.get("inball_eligible_count", 0),
                    "inball_candidates_tested": result.stats.get("inball_candidates_tested", 0),
                    "inball_occupancy_passes": result.stats.get("inball_occupancy_passes", 0),
                    "inball_max_radius_ratio": result.stats.get("inball_max_radius_ratio", 0.),
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
    write_csv(out / "original_failure_replays.csv", rows)
    return rows


def run_conditional_fallback(archive_path, out, cad_data, contact_geometry, low_ratio=0.90):
    """High-threshold first pass; retry low only if every volume candidate was rejected."""
    source_matrix = np.loadtxt(cad_data, delimiter=",", skiprows=1)
    source = (source_matrix[:, :3], source_matrix[:, 3].astype(int),
              source_matrix[:, 4].astype(int))
    geometry = json.loads(contact_geometry.read_text(encoding="utf-8"))
    kernel_dir = out / "fallback_kernels"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    compile_kernel(kernel_dir / "trace.so")
    compile_geometry(kernel_dir / "geometry.so")
    rows = []
    with zipfile.ZipFile(archive_path) as archive:
        records = archived_records(archive)
        for record in records:
            points, truth, dimension = reconstruct_archived_case(record, source, geometry)
            save_case_input(out, record["name"], points, truth, dimension, record)
            _, base_raw, base_result, base_wall, base_cpu = verify.fit(
                "v1_indexed", points, int(record["seed"]), kernel_dir,
                inball_min_ratio=1.18,
            )
            save_prediction(out, "external_base", record["name"], base_raw, base_result,
                            prediction_config(record, 1.18))
            assert_prediction_equal(
                out / "pointwise" / threshold_arm(1.18) / f"{record['name']}.npz",
                base_raw, base_result, f"{record['name']}: independently repeated high pass",
            )
            checks = int(base_result.stats.get("chord_checks", 0))
            rejected = int(base_result.stats.get("chord_rejected", 0))
            tried = (int(base_result.stats.get("volume_channels", 0)) == 0
                     and checks > 0 and rejected == checks)
            final_result = base_result
            final_raw = base_raw
            retry_wall = retry_cpu = 0.
            adopted = False
            if tried:
                _, retry_raw, retry_result, retry_wall, retry_cpu = verify.fit(
                    "v1_indexed", points, int(record["seed"]), kernel_dir,
                    inball_min_ratio=low_ratio,
                )
                save_prediction(out, "external_retry", record["name"], retry_raw, retry_result,
                                prediction_config(record, low_ratio))
                adopted = int(retry_result.stats.get("volume_channels", 0)) > 0
                if adopted:
                    final_result = retry_result
                    final_raw = retry_raw
            save_prediction(out, "external_final", record["name"], final_raw, final_result,
                            prediction_config(record, low_ratio if adopted else 1.18,
                                              policy_high_ratio=1.18, policy_low_ratio=low_ratio,
                                              fallback_tried=tried, fallback_adopted=adopted))
            base_metrics = score(base_result.labels, base_result.dimensions, truth, dimension)
            final_metrics = score(final_result.labels, final_result.dimensions, truth, dimension)
            body = dimension == 3
            rod = truth == 0
            base = truth == 2
            labels, counts = np.unique(final_result.labels[rod], return_counts=True)
            rod_main = int(labels[counts.argmax()])
            labels, counts = np.unique(final_result.labels[base], return_counts=True)
            base_main = int(labels[counts.argmax()])
            common = np.intersect1d(np.unique(final_result.labels[rod]),
                                    np.unique(final_result.labels[base]))
            cross_pairs = sum(
                int(np.count_nonzero(final_result.labels[rod] == label)
                    * np.count_nonzero(final_result.labels[base] == label))
                for label in common
            )
            row = {
                "case": record["name"], "role": record.get("role", "validation"),
                "sampling": record["sampling"], "trial": record["trial"],
                "seed": record["seed"], "jitter_percent": record["jitter_percent"],
                "xyz_sha256": record["xyz_sha256"], "high_ratio": 1.18, "low_ratio": low_ratio,
                "fallback_tried": int(tried), "fallback_adopted": int(adopted),
                "base_pointwise_matches_threshold": 1,
                "base_seconds": base_wall, "retry_seconds": retry_wall,
                "total_seconds": base_wall + retry_wall,
                "base_cpu_seconds": base_cpu, "retry_cpu_seconds": retry_cpu,
                "base_ari": base_metrics["ari"], "final_ari": final_metrics["ari"],
                "base_macro_f1": base_metrics["macro_f1"], "final_macro_f1": final_metrics["macro_f1"],
                "base_3d_recall": float(np.mean(base_result.dimensions[body] == 3)),
                "final_3d_recall": float(np.mean(final_result.dimensions[body] == 3)),
                "final_body_iou": final_metrics["body_iou"],
                "final_nonbase_as3d": int(np.count_nonzero(
                    (dimension != 3) & (final_result.dimensions == 3))),
                "rod_base_share_main_label": int(rod_main == base_main),
                "cross_pair_fraction": float(cross_pairs / max(1, int(rod.sum()) * int(base.sum()))),
                "base_volume_channels": int(base_result.stats.get("volume_channels", 0)),
                "final_volume_channels": int(final_result.stats.get("volume_channels", 0)),
                "base_chord_checks": checks, "base_chord_rejected": rejected,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    write_csv(out / "conditional_fallback.csv", rows)
    return rows


def run_integrated_fallback(archive_path, out, cad_data, contact_geometry,
                            baseline_rows, external_rows, low_ratio=0.90):
    """Validate the optional WaveguideV1 fallback against the external paired retry."""
    source_matrix = np.loadtxt(cad_data, delimiter=",", skiprows=1)
    source = (source_matrix[:, :3], source_matrix[:, 3].astype(int),
              source_matrix[:, 4].astype(int))
    geometry = json.loads(contact_geometry.read_text(encoding="utf-8"))
    kernel_dir = out / "integrated_kernels"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    compile_kernel(kernel_dir / "trace.so")
    compile_geometry(kernel_dir / "geometry.so")
    baseline = {r["case"]: r for r in baseline_rows if r["threshold"] == 1.18}
    external = {r["case"]: r for r in external_rows}
    rows = []
    with zipfile.ZipFile(archive_path) as archive:
        for record in archived_records(archive):
            points, truth, dimension = reconstruct_archived_case(record, source, geometry)
            save_case_input(out, record["name"], points, truth, dimension, record)
            _, raw, result, elapsed, cpu = verify.fit(
                "v1_indexed", points, int(record["seed"]), kernel_dir,
                inball_min_ratio=1.18, inball_fallback_ratio=low_ratio,
            )
            save_prediction(out, "integrated", record["name"], raw, result,
                            prediction_config(record, 1.18, low_ratio))
            assert_prediction_equal(
                out / "pointwise" / "external_final" / f"{record['name']}.npz",
                raw, result, f"{record['name']}: integrated versus fresh external retry",
            )
            metrics = score(result.labels, result.dimensions, truth, dimension)
            body = dimension == 3
            rod = truth == 0
            base = truth == 2
            labels, counts = np.unique(result.labels[rod], return_counts=True)
            rod_main = int(labels[counts.argmax()])
            labels, counts = np.unique(result.labels[base], return_counts=True)
            base_main = int(labels[counts.argmax()])
            common = np.intersect1d(np.unique(result.labels[rod]),
                                    np.unique(result.labels[base]))
            cross_pairs = sum(
                int(np.count_nonzero(result.labels[rod] == label)
                    * np.count_nonzero(result.labels[base] == label))
                for label in common
            )
            base_row = baseline[record["name"]]
            external_row = external[record["name"]]
            tried = int(result.stats.get("inball_fallback_tried", 0))
            adopted = int(result.stats.get("inball_fallback_adopted", 0))
            if not tried:
                assert_prediction_equal(
                    out / "pointwise" / threshold_arm(1.18) / f"{record['name']}.npz",
                    raw, result, f"{record['name']}: untriggered fallback versus high pass",
                )
            final_recall = float(np.mean(result.dimensions[body] == 3))
            final_nonbase_as3d = int(np.count_nonzero(
                (dimension != 3) & (result.dimensions == 3)))
            matches_external = (
                tried == int(external_row["fallback_tried"])
                and adopted == int(external_row["fallback_adopted"])
                and abs(float(metrics["ari"]) - float(external_row["final_ari"])) <= 1e-10
                and abs(final_recall - float(external_row["final_3d_recall"])) <= 1e-10
                and abs(float(metrics["macro_f1"]) - float(external_row["final_macro_f1"])) <= 1e-10
                and final_nonbase_as3d == int(external_row["final_nonbase_as3d"])
            )
            if not matches_external:
                raise AssertionError(f"Integrated fallback differs from paired external retry: {record['name']}")
            row = {
                "case": record["name"], "role": record.get("role", "validation"),
                "sampling": record["sampling"], "trial": record["trial"],
                "jitter_percent": record["jitter_percent"],
                "threshold": 1.18, "fallback_ratio": low_ratio,
                "fallback_tried": tried, "fallback_adopted": adopted,
                "matches_external_retry": int(matches_external),
                "pointwise_matches_external_retry": 1,
                "untriggered_pointwise_matches_baseline": int(not tried),
                "base_ari": base_row["ari"], "final_ari": metrics["ari"],
                "base_macro_f1": base_row["macro_f1"], "final_macro_f1": metrics["macro_f1"],
                "base_3d_recall": base_row["base_3d_recall"],
                "final_3d_recall": final_recall,
                "final_body_iou": metrics["body_iou"],
                "final_nonbase_as3d": final_nonbase_as3d,
                "rod_base_share_main_label": int(rod_main == base_main),
                "cross_pair_fraction": float(cross_pairs / max(1, int(rod.sum()) * int(base.sum()))),
                "base_seconds": base_row["seconds"], "total_seconds": elapsed,
                "retry_seconds": result.stats.get("inball_fallback_seconds", 0.),
                "cpu_seconds": cpu,
                "base_volume_channels": base_row["volume_channels"],
                "final_volume_channels": result.stats.get("volume_channels", 0),
                "base_chord_checks": base_row["chord_checks"],
                "base_chord_rejected": base_row["chord_rejected"],
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    write_csv(out / "integrated_fallback.csv", rows)
    return rows


def summarize(cad_rows, control_rows, out, archive_rows=None, fallback_rows=None,
              integrated_rows=None):
    summary = {}
    for sampling in ("clean", "bounded_8pct_jitter"):
        subset = [r for r in cad_rows if r["sampling"] == sampling]
        summary[sampling] = {}
        for threshold in THRESHOLDS:
            group = [r for r in subset if r["threshold"] == threshold]
            if not group:
                continue
            summary[sampling][str(threshold)] = {
                "n": len(group),
                "mean_ari": mean(r["ari"] for r in group),
                "mean_macro_f1": mean(r["macro_f1"] for r in group),
                "mean_base_3d_recall": mean(r["base_3d_recall"] for r in group),
                "mean_base_iou": mean(r["body_iou"] for r in group),
                "mean_seconds": mean(r["seconds"] for r in group),
                "mean_chord_rejected": mean(r["chord_rejected"] for r in group),
            }
    summary["controls"] = {}
    if fallback_rows:
        summary["conditional_fallback"] = {
            "n": len(fallback_rows),
            "fallback_tried": sum(r["fallback_tried"] for r in fallback_rows),
            "fallback_adopted": sum(r["fallback_adopted"] for r in fallback_rows),
            "mean_base_3d_recall": mean(r["base_3d_recall"] for r in fallback_rows),
            "mean_final_3d_recall": mean(r["final_3d_recall"] for r in fallback_rows),
            "mean_base_ari": mean(r["base_ari"] for r in fallback_rows),
            "mean_final_ari": mean(r["final_ari"] for r in fallback_rows),
            "false_3d_assignments": sum(r["final_nonbase_as3d"] for r in fallback_rows),
            "rod_base_main_merges": sum(r["rod_base_share_main_label"] for r in fallback_rows),
            "cases": {r["case"]: {
                "fallback_tried": r["fallback_tried"],
                "fallback_adopted": r["fallback_adopted"],
                "base_3d_recall": r["base_3d_recall"],
                "final_3d_recall": r["final_3d_recall"],
                "base_ari": r["base_ari"],
                "final_ari": r["final_ari"],
                "final_macro_f1": r["final_macro_f1"],
                "final_nonbase_as3d": r["final_nonbase_as3d"],
            } for r in fallback_rows},
        }
    if integrated_rows:
        summary["integrated_fallback"] = {
            "n": len(integrated_rows),
            "fallback_tried": sum(r["fallback_tried"] for r in integrated_rows),
            "fallback_adopted": sum(r["fallback_adopted"] for r in integrated_rows),
            "matches_external_retry": sum(r["matches_external_retry"] for r in integrated_rows),
            "pointwise_matches_external_retry": sum(
                r["pointwise_matches_external_retry"] for r in integrated_rows),
            "untriggered_cases": sum(not r["fallback_tried"] for r in integrated_rows),
            "untriggered_pointwise_matches_baseline": sum(
                r["untriggered_pointwise_matches_baseline"] for r in integrated_rows),
            "mean_base_3d_recall": mean(r["base_3d_recall"] for r in integrated_rows),
            "mean_final_3d_recall": mean(r["final_3d_recall"] for r in integrated_rows),
            "mean_base_ari": mean(r["base_ari"] for r in integrated_rows),
            "mean_final_ari": mean(r["final_ari"] for r in integrated_rows),
            "mean_base_macro_f1": mean(r["base_macro_f1"] for r in integrated_rows),
            "mean_final_macro_f1": mean(r["final_macro_f1"] for r in integrated_rows),
            "false_3d_assignments": sum(r["final_nonbase_as3d"] for r in integrated_rows),
            "rod_base_main_merges": sum(r["rod_base_share_main_label"] for r in integrated_rows),
            "mean_total_seconds": mean(r["total_seconds"] for r in integrated_rows),
            "mean_base_seconds": mean(r["base_seconds"] for r in integrated_rows),
        }
    if archive_rows:
        reference_rows = [r for r in archive_rows if r["frozen_reference_match"] is not None]
        summary["baseline_replay_check"] = {
            "reference_rows": len(reference_rows),
            "within_tolerance": sum(bool(r["frozen_reference_match"]) for r in reference_rows),
            "max_abs_ari_delta": max((r["baseline_ari_abs_delta"] or 0.) for r in reference_rows)
                                  if reference_rows else None,
            "max_abs_3d_recall_delta": max((r["baseline_3d_recall_abs_delta"] or 0.)
                                           for r in reference_rows) if reference_rows else None,
        }
        summary["original_failure_replays"] = {}
        for threshold in THRESHOLDS:
            group = [r for r in archive_rows if r["threshold"] == threshold]
            if not group:
                continue
            summary["original_failure_replays"][str(threshold)] = {
                "n": len(group),
                "cases": {
                    r["case"]: {
                        "base_3d_recall": r["base_3d_recall"],
                        "body_iou": r["body_iou"],
                        "ari": r["ari"],
                        "nonbase_as3d": r["nonbase_as3d"],
                        "rod_base_share_main_label": r["rod_base_share_main_label"],
                        "cross_pair_fraction": r["cross_pair_fraction"],
                        "inball_max_radius_ratio": r["inball_max_radius_ratio"],
                        "inball_eligible_count": r["inball_eligible_count"],
                    } for r in group
                },
                "mean_base_3d_recall": mean(r["base_3d_recall"] for r in group),
                "false_3d_assignments": sum(r["nonbase_as3d"] for r in group),
                "rod_base_main_merges": sum(r["rod_base_share_main_label"] for r in group),
            }
    for threshold in THRESHOLDS:
        group = [r for r in control_rows if r["threshold"] == threshold]
        by_geometry = {}
        for name in sorted({r["geometry"] for r in group}):
            part = [r for r in group if r["geometry"] == name]
            by_geometry[name] = {
                "n": len(part),
                "accuracy": mean(float(r["correct"]) for r in part),
                "false_solid": sum(r["predicted_solid"] and not r["expected_solid"] for r in part),
                "missed_solid": sum(not r["predicted_solid"] and r["expected_solid"] for r in part),
            }
        summary["controls"][str(threshold)] = by_geometry
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cad-data", type=Path, default=Path("benchmarks/data/cad/cad_coordinates.csv"))
    parser.add_argument("--cad-archive", type=Path)
    parser.add_argument("--contact-geometry", type=Path,
                        default=Path("benchmarks/data/cad/contact_geometry.json"))
    parser.add_argument("--out", type=Path, default=Path("/tmp/wg-lf1-results"))
    parser.add_argument("--cad-trials", type=int, default=6)
    parser.add_argument("--control-trials", type=int, default=8)
    parser.add_argument("--intersection-trials", type=int, default=216)
    parser.add_argument("--acceptance-only", action="store_true",
                        help="Run the 120 high-threshold, external, and integrated comparisons; "
                             "skip the already separate threshold/control sweep")
    args = parser.parse_args()
    if args.acceptance_only and args.cad_archive is None:
        parser.error("--acceptance-only requires --cad-archive")
    if (args.out / "pointwise").exists() or (args.out / "provenance.json").exists():
        parser.error("Choose a fresh --out directory; pointwise/provenance output already exists")
    args.out.mkdir(parents=True, exist_ok=True)
    write_provenance(args)
    cad_rows = [] if args.acceptance_only else run_cad(args.cad_data, args.out, args.cad_trials)
    control_rows = ([] if args.acceptance_only else
                    run_controls(args.out, args.control_trials, args.intersection_trials))
    archive_rows = (run_original_failure_replays(
        args.cad_archive, args.out, args.cad_data, args.contact_geometry,
        thresholds=(1.18,) if args.acceptance_only else THRESHOLDS)
        if args.cad_archive else [])
    fallback_rows = (run_conditional_fallback(
        args.cad_archive, args.out, args.cad_data, args.contact_geometry)
        if args.cad_archive else [])
    integrated_rows = (run_integrated_fallback(
        args.cad_archive, args.out, args.cad_data, args.contact_geometry,
        archive_rows, fallback_rows)
        if args.cad_archive else [])
    summary = summarize(cad_rows, control_rows, args.out, archive_rows,
                        fallback_rows, integrated_rows)
    summary["mode"] = "acceptance_only" if args.acceptance_only else "full_ablation"
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_provenance(args, complete=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
