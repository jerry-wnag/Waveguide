"""Paired whole-cloud feasibility study; ground truth is used only after fit."""
from __future__ import annotations

import argparse
import csv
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
import scipy
import sklearn
from sklearn.metrics import adjusted_rand_score

from waveguide._engine.frames import FrameRay
from waveguide._engine.native import Kernel, compile_kernel
from waveguide._engine.release import WaveguideV1 as FrozenEstimator
from waveguide._engine.solid import GeometryKernel, compile_geometry
from waveguide._engine.surface import SurfaceStage
from waveguide._engine.waveguide_v1 import build_kernel

from .data_metrics import make_scene, score
from .prototype import make_model

ROOT = Path(__file__).resolve().parents[2]
BASE_SHA = "d9c8900c7872a5870e236983bc48337bdcf7dc74"
ARMS = ("frozen_native", "frozen_python", "path_history")


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                               default=serializable, allow_nan=False) + "\n")


def digest_array(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str((a.dtype.str, a.shape)).encode() + a.tobytes()).hexdigest()


def source_manifest():
    paths = sorted((ROOT / "waveguide").rglob("*.py"))
    paths += sorted((ROOT / "waveguide").rglob("*.c"))
    paths += sorted((ROOT / "waveguide").rglob("*.cpp"))
    paths += [Path(__file__).parent / name for name in
              ("prototype.py", "data_metrics.py", "run_study.py")]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths}


def build_kernels():
    cache = ROOT / "runs" / "angled_surface_forest_kernels"
    cache.mkdir(parents=True, exist_ok=True)
    return (
        build_kernel("native_trace.c", cache, compile_kernel, Kernel),
        build_kernel("spatial.cpp", cache, compile_geometry, GeometryKernel),
    )


def construct(points, kernels, arm):
    if arm == "frozen_native":
        trace, geometry = kernels
        return FrozenEstimator(
            points, kernel=trace, geometry_kernel=geometry, frame_kernel=geometry,
            stage=SurfaceStage(False, False), volume_aabb=True,
            reuse_relay_geometry=True, soft_shell=False, intersection_fragments=False,
        )
    if arm not in ARMS:
        raise ValueError(arm)
    return make_model(points, kernels, history=(arm == "path_history"))


def trace_diagnostics(records, truth_unique, latent_unique):
    """Retrospective scoring; these arrays never enter model or tracer."""
    anchors_count = wrong = rays = changed = crossing = faithful_crossing = 0
    for anchors in records:
        if len(anchors) < 2:
            continue
        start = anchors[0]
        reference = truth_unique[start]
        disagree = truth_unique[anchors[1:]] != reference
        anchors_count += len(disagree)
        wrong += int(disagree.sum())
        rays += 1
        changed += int(disagree.any())
        crosses = bool(np.any(latent_unique[anchors, 1] * latent_unique[start, 1] < 0))
        crossing += int(crosses)
        faithful_crossing += int(crosses and not disagree.any())
    return {
        "logged_frame_rays_with_step": rays,
        "frame_ray_wrong_anchor_fraction": wrong / anchors_count if anchors_count else None,
        "frame_rays_with_cross_object_anchor": changed,
        "frame_rays_crossing_parametric_seam": crossing,
        "frame_rays_crossing_without_wrong_object": faithful_crossing,
        "frame_ray_evaluated_anchors": anchors_count,
        "frame_ray_wrong_anchors": wrong,
    }


def fit_arm(points, kernels, arm, seed, workers=1, capture=True):
    # Start before constructing the point tree and LocalFrame. Compilation and
    # imports are warmed separately; post-fit metric computation is not timed.
    wall, cpu = time.perf_counter(), time.process_time()
    model = construct(points, kernels, arm)
    records, seed_ids = [], []
    original_trace, original_seed = model.trace, model.seed

    def observed_trace(origin, direction, target=None):
        ray = original_trace(origin, direction, target)
        if isinstance(ray, FrameRay):
            records.append(np.asarray(ray.anchors, dtype=np.int64))
        return ray

    def observed_seed(origin):
        seed_ids.append(int(origin))
        return original_seed(origin)

    if capture:
        model.trace, model.seed = observed_trace, observed_seed
    raw = model.fit(random_state=int(seed) + 2718, workers=workers)
    result = model.refine(raw, SurfaceStage())
    elapsed, cpu_elapsed = time.perf_counter() - wall, time.process_time() - cpu
    return model, raw, result, records, seed_ids, elapsed, cpu_elapsed


def configurations(phase, n_per_surface):
    if phase == "pilot":
        angles, noises, seeds = (90, 30), (0.0,), (81001,)
    else:
        angles, noises, seeds = (90, 45, 20, 10), (0.0, 0.1), range(91001, 91006)
    for geometry, angle, noise, seed in itertools.product(
            ("planes", "curved"), angles, noises, seeds):
        yield dict(angle_deg=angle, geometry=geometry, noise_ratio=noise,
                   sampling="uniform", seed=int(seed), n_per_surface=n_per_surface)


def case_name(config):
    return (f"{config['geometry']}_a{config['angle_deg']:02d}_"
            f"noise{config['noise_ratio']:.2f}_s{config['seed']}")


def write_flat_csv(rows, path):
    flat = [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in rows]
    keys = list(dict.fromkeys(k for r in flat for k in r))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(flat)


def grouped_summary(rows):
    groups = {}
    metrics = ["ari", "macro_matched_iou", "near_crossing_matched_accuracy",
               "pair_merge_false_positive_rate", "pair_split_false_negative_rate",
               "n_clusters", "significant_fragmentation_count", "wall_seconds",
               "cpu_seconds", "rays", "seeds", "frame_ray_wrong_anchor_fraction"]
    for r in rows:
        key = (r["geometry"], r["angle_deg"], r["noise_ratio"], r["arm"])
        groups.setdefault(key, []).append(r)
    result = []
    for key, group in sorted(groups.items()):
        out = dict(zip(("geometry", "angle_deg", "noise_ratio", "arm"), key))
        out["n_cases"] = len(group)
        for metric in metrics:
            values = [r[metric] for r in group if r.get(metric) is not None]
            out[metric] = float(np.mean(values)) if values else None
        result.append(out)
    return result


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "inputs").mkdir(exist_ok=True)
    (args.out / "predictions").mkdir(exist_ok=True)
    configs = list(configurations(args.phase, args.n_per_surface))
    if args.max_cases:
        configs = configs[:args.max_cases]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    unchanged = subprocess.check_output(["git", "diff", BASE_SHA, "--", "waveguide"],
                                        cwd=ROOT, text=True)
    if unchanged:
        raise RuntimeError("Frozen engine has changed; refuse mislabeled baseline")
    manifest = dict(
        phase=args.phase, configs=configs, arms=list(ARMS), base_sha=BASE_SHA,
        code_commit=head, source_sha256=source_manifest(),
        python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
        sklearn=sklearn.__version__, platform=platform.platform(),
        command=" ".join(sys.argv), workers_per_fit=1, case_execution="serial",
        blas_threads={k: os.environ.get(k) for k in
                      ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        complete=False, timing_repeats=1,
        timing_note="Single observed fit per arm/case, not a stable runtime benchmark; includes equal trace-capture instrumentation. Metrics outside timing.",
        budget_note="Identical input and initial random state; adaptive roots/rays can differ. This is not an equal-total-budget comparison.",
    )
    rows = []
    output = args.out / "cases.jsonl"
    if output.exists() and not args.resume:
        raise FileExistsError("Use a new output directory or --resume")
    if output.exists():
        previous = json.loads((args.out / "manifest.json").read_text())
        for key in ("phase", "configs", "arms", "base_sha", "source_sha256",
                    "workers_per_fit", "case_execution", "blas_threads"):
            if previous[key] != manifest[key]:
                raise RuntimeError(f"Cannot resume after changing {key}")
        manifest = previous
        rows = [json.loads(line) for line in output.read_text().splitlines() if line]
    write_json(args.out / "manifest.json", manifest)
    kernels = build_kernels()
    completed = {(r["case"], r["arm"]) for r in rows}
    for index, config in enumerate(configs):
        name = case_name(config)
        points, truth, metadata = make_scene(**config)
        prior_rows = [r for r in rows if r["case"] == name]
        if any(r["input_sha256"] != digest_array(points) for r in prior_rows):
            raise RuntimeError(f"Refusing to replace mismatched input {name}")
        arrays = {k: v for k, v in metadata.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(args.out / "inputs" / f"{name}.npz", points=points,
                            truth=truth, **arrays)
        small_metadata = {k: v for k, v in metadata.items() if not isinstance(v, np.ndarray)}
        write_json(args.out / "inputs" / f"{name}.json", small_metadata)
        # Counterbalance execution order, while keeping every arm on every XYZ.
        offset = index % len(ARMS)
        order = ARMS[offset:] + ARMS[:offset]
        for arm in order:
            if (name, arm) in completed:
                continue
            model, raw, result, records, roots, wall, cpu = fit_arm(
                points, kernels, arm, config["seed"])
            _, first = np.unique(model.inverse, return_index=True)
            truth_unique = truth[first]
            scores = score(truth, result.labels, metadata)
            row = {"case": name, "arm": arm, **config, **scores,
                   "input_sha256": digest_array(points),
                   "prediction_sha256": digest_array(result.labels),
                   "wall_seconds": wall, "cpu_seconds": cpu,
                   "raw_ari": float(adjusted_rand_score(truth, raw.labels)),
                   "raw_n_clusters": int(len(np.unique(raw.labels))),
                   "dim2_fraction": float(np.mean(result.dimensions == 2)),
                   "false_volume_fraction": float(np.mean(result.dimensions == 3)),
                   "root_schedule_sha256": digest_array(np.asarray(roots, dtype=np.int64)),
                   **trace_diagnostics(records, truth_unique, metadata["latent_uv"][first]),
                   **result.stats}
            np.savez_compressed(args.out / "predictions" / f"{name}__{arm}.npz",
                                labels=result.labels, dimensions=result.dimensions,
                                covered=result.covered, certified=result.certified,
                                raw_labels=raw.labels, raw_dimensions=raw.dimensions,
                                root_ids=np.asarray(roots, dtype=np.int64))
            with output.open("a") as handle:
                handle.write(json.dumps(row, default=serializable, allow_nan=False) + "\n")
                handle.flush()
            rows.append(row)
            print(json.dumps({"progress": f"{index+1}/{len(configs)}", "case": name,
                              "arm": arm, "ari": scores["ari"],
                              "iou": scores["macro_matched_iou"],
                              "clusters": scores["n_clusters"], "seconds": round(wall, 3),
                              "rays": result.stats.get("rays")}), flush=True)
    write_flat_csv(rows, args.out / "cases.csv")
    summary = grouped_summary(rows)
    write_json(args.out / "summary.json", summary)
    write_flat_csv(summary, args.out / "summary.csv")
    manifest["complete"] = len(rows) == len(configs) * len(ARMS)
    manifest["finished_rows"] = len(rows)
    manifest["source_unchanged_during_run"] = manifest["source_sha256"] == source_manifest()
    if not manifest["source_unchanged_during_run"]:
        raise RuntimeError("Source changed during run; results require a clean replay")
    write_json(args.out / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pilot", "evaluation"), default="pilot")
    parser.add_argument("--n-per-surface", type=int, default=600)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
