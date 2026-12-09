"""Development-only, matched-launch diagnostic of H1 path continuation.

This is not an equal-total-work experiment or a whole-cloud clustering test.
The two Python steppers receive the same observed cloud, roots, directions,
initial charts, 40-step limit and 20-root-spacing length limit. Actual inspected
candidates, conditional chart fits, and elapsed CPU work can differ. No model
parameter is selected here. Seed 81002 is separate from the study's evaluation
seeds. Run with ``python -m experiments.angled_surface_forest.path_diagnostic
--out runs/angled_surface_path_diagnostic`` after locking the source.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from .data_metrics import make_scene
from .run_study import (BASE_SHA, ROOT, build_kernels, case_name, construct,
                        digest_array, serializable, source_manifest,
                        write_flat_csv, write_json)


ARMS = ("frozen_python", "path_history")
DEVELOPMENT_SEED = 81002
N_PER_SURFACE = 600
ROOT_COUNT = 24
DIRECTION_COUNT = 8
STEP_LIMIT = 40
LENGTH_SPACINGS = 20.0
ROOT_SELECTION_SALT = 19573


def diagnostic_sources():
    """Core inference sources plus this diagnostic's own scoring protocol."""
    sources = source_manifest()
    path = Path(__file__).resolve()
    sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return sources


def configurations():
    return [dict(angle_deg=angle, geometry=geometry, noise_ratio=noise,
                 sampling="uniform", seed=DEVELOPMENT_SEED,
                 n_per_surface=N_PER_SURFACE)
            for geometry, angle, noise in itertools.product(
                ("planes", "curved"), (90, 20), (0.0, 0.1))]


def _counter_snapshot(model):
    with model._path_count_lock:
        return dict(model._path_counts)


def trace_case(points, kernels, seed, case_index=0):
    """Inference-only: observed coordinates and an RNG seed, no references.

    Returns the models, launches, and rays for subsequent retrospective scoring.
    Calling the stepper directly avoids adaptive whole-cloud root scheduling.
    The initial observed LocalFrame is constructed identically in both arms.
    """
    models, construction = {}, {}
    for arm in ARMS:
        wall, cpu = time.perf_counter(), time.process_time()
        models[arm] = construct(points, kernels, arm)
        construction[arm] = {
            "construction_wall_seconds": time.perf_counter() - wall,
            "construction_cpu_seconds": time.process_time() - cpu,
        }
    reference = models["frozen_python"]
    alternative = models["path_history"]
    for field in ("points", "inverse", "spacing"):
        if not np.array_equal(getattr(reference, field), getattr(alternative, field)):
            raise RuntimeError(f"Unmatched inference field: {field}")
    for field in ("planar", "tangent", "normal", "hessian", "width"):
        if not np.array_equal(getattr(reference.chart, field),
                              getattr(alternative.chart, field)):
            raise RuntimeError(f"Unmatched initial chart: {field}")
    eligible = np.flatnonzero(reference.chart.planar)
    root_rng = np.random.default_rng([int(seed), ROOT_SELECTION_SALT])
    roots = root_rng.choice(eligible, size=min(ROOT_COUNT, len(eligible)),
                           replace=False)
    launches = []
    for root_rank, root in enumerate(roots):
        tangent = reference.chart.tangent[root]
        for direction_index in range(DIRECTION_COUNT):
            theta = 2.0 * np.pi * direction_index / DIRECTION_COUNT
            direction = (np.cos(theta) * tangent[:, 0]
                         + np.sin(theta) * tangent[:, 1])
            direction /= np.linalg.norm(direction)
            launches.append({
                "launch_id": root_rank * DIRECTION_COUNT + direction_index,
                "root_rank": root_rank,
                "root_unique_index": int(root),
                "direction_index": direction_index,
                "direction": direction,
                "cap": LENGTH_SPACINGS * float(reference.spacing[root]),
                "root_observed_spacing": float(reference.spacing[root]),
            })

    records = []
    for launch in launches:
        # Counterbalance arm order without changing any launch or initial state.
        order = ARMS if (case_index + launch["launch_id"]) % 2 == 0 else ARMS[::-1]
        for arm in order:
            model = models[arm]
            before = _counter_snapshot(model)
            wall, cpu = time.perf_counter(), time.process_time()
            ray = model._python_darboux(
                launch["root_unique_index"], launch["direction"].copy(),
                STEP_LIMIT, launch["cap"])
            elapsed, cpu_elapsed = time.perf_counter() - wall, time.process_time() - cpu
            after = _counter_snapshot(model)
            delta = {key: int(after.get(key, 0) - before.get(key, 0))
                     for key in set(before) | set(after)}
            if len(ray.anchors) != len(ray.samples) + 1:
                raise RuntimeError("Unexpected ray anchor/step alignment")
            if len(ray.triads) != len(ray.anchors):
                raise RuntimeError("Unexpected ray normal/anchor alignment")
            records.append({"arm": arm, "launch": launch, "ray": ray,
                            "work": delta, "wall_seconds": elapsed,
                            "cpu_seconds": cpu_elapsed})
    schedule = np.asarray([
        [x["root_unique_index"], x["direction_index"], *x["direction"], x["cap"]]
        for x in launches], dtype=float).reshape((-1, 6))
    receipt = {
        "eligible_planar_roots": int(len(eligible)),
        "selected_roots": int(len(roots)),
        "launches_per_arm": len(launches),
        "launch_schedule_sha256": digest_array(schedule),
        "root_selection_rule": "uniform without replacement among observed chart.planar roots",
        "initial_charts_identical": True,
        "construction": construction,
    }
    return models, records, receipt


def _angles_deg(predicted, expected):
    predicted = np.asarray(predicted, dtype=float)
    expected = np.asarray(expected, dtype=float)
    cosine = np.abs(np.einsum("ij,ij->i", predicted, expected))
    denominator = (np.linalg.norm(predicted, axis=1)
                   * np.linalg.norm(expected, axis=1))
    if np.any(denominator <= 0):
        raise RuntimeError("Zero normal in diagnostic")
    return np.rad2deg(np.arccos(np.clip(cosine / denominator, 0.0, 1.0)))


def _root_surface_normals(u, root_truth, metadata):
    """Analytic root-sheet continuation at anchor u; evaluation only.

    This remains a root-sheet reference even if a ray has switched sheets.
    It therefore complements errors against each anchor's actual true normal.
    """
    a = float(metadata["curvature_parameter"])
    n = np.column_stack((-2.0 * a * u, np.zeros_like(u), np.ones_like(u)))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    phi = (-1.0 if int(root_truth) == 0 else 1.0) * np.deg2rad(metadata["angle_deg"]) / 2.0
    normals = np.cos(phi) * n - np.sin(phi) * np.array([0.0, 1.0, 0.0])
    return normals @ np.asarray(metadata["rotation_matrix"]).T


def _score_ray(record, model, truth, metadata):
    """References are used only after the full launch set has been traced."""
    _, first = np.unique(model.inverse, return_index=True)
    unique_truth = truth[first]
    unique_uv = metadata["latent_uv"][first]
    unique_normals = metadata["true_normals"][first]
    unique_distance = metadata["distance_to_intersection"][first]
    ray, launch, work = record["ray"], record["launch"], record["work"]
    anchors = np.asarray(ray.anchors, dtype=np.int64)
    root = int(anchors[0])
    root_truth = int(unique_truth[root])
    wrong = unique_truth[anchors[1:]] != root_truth
    opposite_v = unique_uv[anchors[1:], 1] * unique_uv[root, 1] < 0.0
    same_object_crossing = opposite_v & ~wrong
    first_wrong = int(np.flatnonzero(wrong)[0]) if wrong.any() else len(wrong)
    normal_errors_actual = _angles_deg(ray.triads[:, 2], unique_normals[anchors])
    normal_errors_root = _angles_deg(
        ray.triads[:, 2],
        _root_surface_normals(unique_uv[anchors, 0], root_truth, metadata))
    captured = np.concatenate(ray.samples) if ray.samples else np.empty(0, dtype=np.int64)
    captured_wrong = unique_truth[captured] != root_truth
    epsilon = float(metadata["intersection_exclusion_epsilon"])
    width = float(metadata["near_crossing_width"])
    steps = len(ray.samples)
    conditional_solves = int(work.get("condition_solver_calls", 0))
    row = {
        "arm": record["arm"],
        "launch_id": launch["launch_id"],
        "root_rank": launch["root_rank"],
        "direction_index": launch["direction_index"],
        "root_unique_index": root,
        "root_input_index": int(first[root]),
        "root_truth_for_evaluation": root_truth,
        "root_near_crossing": bool(epsilon < unique_distance[root] <= width),
        "root_distance_to_intersection": float(unique_distance[root]),
        "root_observed_spacing": launch["root_observed_spacing"],
        "step_limit": STEP_LIMIT,
        "length_cap": float(launch["cap"]),
        "direction_x": float(launch["direction"][0]),
        "direction_y": float(launch["direction"][1]),
        "direction_z": float(launch["direction"][2]),
        "steps": steps,
        "length": float(ray.length),
        "length_over_cap": float(ray.length / launch["cap"]),
        "length_in_root_spacings": float(ray.length / launch["root_observed_spacing"]),
        "cap_reached": bool(ray.length >= launch["cap"]),
        "step_limit_reached": bool(steps >= STEP_LIMIT),
        "no_admissible_next_step": bool(steps < STEP_LIMIT and ray.length < launch["cap"]),
        "evaluated_anchor_count": len(wrong),
        "wrong_anchor_count": int(wrong.sum()),
        "wrong_anchor_fraction": float(wrong.mean()) if len(wrong) else None,
        "has_wrong_anchor": bool(wrong.any()),
        "crossed_v_sign_any_object": bool(opposite_v.any()),
        "same_object_opposite_v_reached": bool(same_object_crossing.any()),
        "faithful_crossing": bool(opposite_v.any() and not wrong.any()),
        "faithful_crossing_before_first_wrong": bool(opposite_v[:first_wrong].any()),
        "captured_point_exposures": len(captured),
        "captured_wrong_point_exposures": int(captured_wrong.sum()),
        "captured_wrong_fraction": float(captured_wrong.mean()) if len(captured) else None,
        "initial_normal_error_deg": float(normal_errors_root[0]),
        "normal_error_anchor_surface_mean_deg": float(normal_errors_actual[1:].mean()) if steps else None,
        "normal_error_root_surface_mean_deg": float(normal_errors_root[1:].mean()) if steps else None,
        "normal_error_root_surface_max_deg": float(normal_errors_root[1:].max()) if steps else None,
        "normal_error_root_surface_final_deg": float(normal_errors_root[-1]) if steps else None,
        "conditional_linear_solves": conditional_solves,
        "condition_updates": int(work.get("condition_updates", 0)),
        "step_candidates": int(work.get("step_candidates", 0)),
        "condition_candidates": int(work.get("condition_candidates", 0)),
        "darboux_attempts": int(work.get("darboux_attempts", 0)),
        "wall_seconds": float(record["wall_seconds"]),
        "cpu_seconds": float(record["cpu_seconds"]),
        "anchor_unique_indices": anchors.tolist(),
        "anchor_input_indices": first[anchors].tolist(),
        "carried_normals": np.asarray(ray.triads[:, 2]).tolist(),
        "normal_errors_root_surface_deg": normal_errors_root.tolist(),
        "normal_errors_anchor_surface_deg": normal_errors_actual.tolist(),
        "work_counts": work,
    }
    return row


def summarize(rows, case_receipts):
    groups = {}
    for row in rows:
        scopes = ["all", "near_crossing_roots" if row["root_near_crossing"] else "away_roots"]
        for scope in scopes:
            groups.setdefault((row["case"], row["arm"], scope), []).append(row)
    summaries = []
    average_fields = (
        "steps", "length", "length_over_cap", "length_in_root_spacings",
        "wrong_anchor_fraction", "captured_wrong_fraction", "initial_normal_error_deg",
        "normal_error_anchor_surface_mean_deg", "normal_error_root_surface_mean_deg",
        "normal_error_root_surface_max_deg", "normal_error_root_surface_final_deg",
        "wall_seconds", "cpu_seconds")
    event_fields = ("has_wrong_anchor", "crossed_v_sign_any_object",
                    "same_object_opposite_v_reached", "faithful_crossing",
                    "faithful_crossing_before_first_wrong", "cap_reached",
                    "step_limit_reached", "no_admissible_next_step")
    summed_fields = ("evaluated_anchor_count", "wrong_anchor_count",
                     "captured_point_exposures", "captured_wrong_point_exposures",
                     "conditional_linear_solves", "condition_updates", "step_candidates", "condition_candidates",
                     "darboux_attempts")
    for (case, arm, scope), group in sorted(groups.items()):
        first = group[0]
        out = {"case": case, "arm": arm, "scope": scope,
               "geometry": first["geometry"], "angle_deg": first["angle_deg"],
               "noise_ratio": first["noise_ratio"], "rays": len(group),
               "distinct_roots": len({r["root_unique_index"] for r in group}),
               "launch_schedule_sha256": case_receipts[case]["launch_schedule_sha256"]}
        for field in average_fields:
            values = [r[field] for r in group if r[field] is not None]
            out[f"mean_{field}"] = float(np.mean(values)) if values else None
        for field in event_fields:
            out[f"{field}_count"] = int(sum(r[field] for r in group))
            out[f"{field}_fraction"] = out[f"{field}_count"] / len(group)
        for field in summed_fields:
            out[field] = int(sum(r[field] for r in group))
        denominator = out["evaluated_anchor_count"]
        out["pooled_wrong_anchor_fraction"] = out["wrong_anchor_count"] / denominator if denominator else None
        denominator = out["captured_point_exposures"]
        out["pooled_captured_wrong_fraction"] = out["captured_wrong_point_exposures"] / denominator if denominator else None
        out.update(case_receipts[case]["construction"][arm])
        summaries.append(out)
    return summaries


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for filename in ("manifest.json", "rays.jsonl", "rays.csv", "summary.json"):
        if (out / filename).exists():
            raise FileExistsError("Use a fresh output directory; diagnostic outputs are not overwritten")
    if subprocess.check_output(["git", "diff", BASE_SHA, "--", "waveguide"], cwd=ROOT, text=True):
        raise RuntimeError("Frozen source changed; refuse mislabeled baseline")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    sources = diagnostic_sources()
    configs = configurations()
    manifest = {
        "protocol": "H1 development matched launches, version 1",
        "status": "running", "complete": False,
        "base_sha": BASE_SHA, "code_commit": commit, "source_sha256": sources,
        "configs": configs, "arms": list(ARMS),
        "roots_per_case": ROOT_COUNT, "directions_per_root": DIRECTION_COUNT,
        "step_limit": STEP_LIMIT, "length_cap_in_root_spacings": LENGTH_SPACINGS,
        "root_selection_seed": [DEVELOPMENT_SEED, ROOT_SELECTION_SALT],
        "execution": "serial, direct _python_darboux calls; no full fit or assembly",
        "inference_inputs": "observed XYZ and root RNG seed only",
        "ground_truth_usage": "retrospective scoring after all rays of both arms for a case have finished",
        "budget_note": "Same launches and upper limits. Actual candidate reads, solves, steps and CPU work differ; this is not equal-total-budget evidence.",
        "normal_error_note": "Sign-invariant angular error against actual-anchor surface and separately against root-surface analytic continuation at the anchor u.",
        "crossing_note": "faithful_crossing requires reaching opposite latent v sign and zero wrong-object anchors over the entire recorded ray; root selection is never truth-stratified.",
        "solves_note": "Per-ray conditional_linear_solves reads the condition_solver_calls counter incremented at each actual solve; condition_updates counts chart updates. Shared initial chart construction is reported separately.",
        "timing_note": "One observation per ray; development diagnostic, not a stable speed benchmark.",
        "python": sys.version, "platform": platform.platform(),
        "blas_threads": {k: os.environ.get(k) for k in
                         ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "command": " ".join(sys.argv),
    }
    write_json(out / "manifest.json", manifest)
    kernels = build_kernels()
    rows, case_receipts = [], {}
    for index, config in enumerate(configs):
        name = case_name(config)
        points, truth, metadata = make_scene(**config)
        models, records, receipt = trace_case(points, kernels, config["seed"], index)
        receipt["input_sha256"] = digest_array(points)
        case_receipts[name] = receipt
        for record in records:
            row = {"case": name, **config,
                   "input_sha256": receipt["input_sha256"],
                   "launch_schedule_sha256": receipt["launch_schedule_sha256"],
                   **_score_ray(record, models[record["arm"]], truth, metadata)}
            rows.append(row)
            with (out / "rays.jsonl").open("a") as handle:
                handle.write(json.dumps(row, default=serializable, allow_nan=False) + "\n")
        print(json.dumps({"case": name, "cases_completed": index + 1,
                          "roots": receipt["selected_roots"],
                          "launches_per_arm": receipt["launches_per_arm"]}), flush=True)
    write_flat_csv(rows, out / "rays.csv")
    summary = summarize(rows, case_receipts)
    write_json(out / "summary.json", summary)
    write_flat_csv(summary, out / "summary.csv")
    manifest["case_receipts"] = case_receipts
    manifest["finished_ray_rows"] = len(rows)
    manifest["source_unchanged_during_run"] = sources == diagnostic_sources()
    manifest["complete"] = (len(case_receipts) == len(configs)
                            and manifest["source_unchanged_during_run"])
    manifest["status"] = "complete" if manifest["complete"] else "source_changed"
    write_json(out / "manifest.json", manifest)
    if not manifest["complete"]:
        raise RuntimeError("Diagnostic source changed during run; repeat with locked sources")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.out)


if __name__ == "__main__":
    main()
