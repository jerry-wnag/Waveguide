"""Run the frozen public estimator and the archived intermediate shell on identical inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from .metrics import instance_scores, intrinsic_scores, near_other_dimension, write_csv
from waveguide import WaveguideV1
from waveguide._engine.chords import (
    GEOMETRIC_EPS, RADII, endpoints, fill_test, indexed_triangles, query_graph,
)
from waveguide._engine.hybrid import ChordSurface
from waveguide._engine.release import WaveguideV1 as NativeV1
from waveguide._engine.solid import GeometryKernel, compile_geometry
from waveguide._engine.surface import SurfaceStage
from waveguide._engine.waveguide_v1 import Kernel, build_kernel, compile_kernel


SAMPLERS = ("uniform", "grid", "jitter")
STATISTICS = ("seeds", "rays", "channels", "volume_channels", "chord_checks", "chord_rejected",
              "hard_shell_points", "intermediate_checks", "intermediate_passes")
MIDDLE = .7 * RADII[-1]


class IntermediateRadius(NativeV1):
    """Adapt the archived VolumeReview intermediate-only mode to the public V1 base."""

    def fit(self, **kwargs):
        self.intermediate_checks = 0
        self.intermediate_passes = 0
        result = super().fit(**kwargs)
        result.stats.update(intermediate_checks=self.intermediate_checks,
                            intermediate_passes=self.intermediate_passes)
        return result

    def _is_volume(self, axes, halves, spans, sectors, seed, shoot):
        candidate = super()._is_volume(axes, halves, spans, sectors, seed, shoot)
        checked = self.local_buffers.chord_result
        if candidate is not None or checked is None:
            return candidate
        bank, surfaces = checked
        probe = self.chord_probe
        origin = probe.points[seed]
        h = float(probe.spacing[seed])
        epsilon, radius = GEOMETRIC_EPS * h, MIDDLE * h
        near = self.chord_grid.query
        q = endpoints(probe, seed, bank, radius)
        if len(q):
            q = q[near(origin + q, epsilon)]
        graph = query_graph(near, q, origin, epsilon)
        triangles = indexed_triangles(graph)
        _, certified = fill_test(near, q, origin, triangles, epsilon, radius, test_inball=True)
        with self._volume_lock:
            self.intermediate_checks += 1
        if not certified:
            return None
        original = super(ChordSurface, self)._is_volume(axes, halves, spans, sectors, seed, shoot)
        if original is None:
            raise RuntimeError("intermediate shell did not have an original volume candidate")
        self.local_buffers.chord_result = (bank, [])
        with self._volume_lock:
            self.intermediate_passes += 1
            self.chord_rejected -= 1
            self.chord_split_channels -= len(surfaces)
        return original


def load_kernels(cache):
    trace = build_kernel("native_trace.c", cache, compile_kernel, Kernel)
    geometry = build_kernel("spatial.cpp", cache, compile_geometry, GeometryKernel)
    return trace, geometry


def fit_radius(x, seed, cache):
    trace, geometry = load_kernels(cache)
    model = IntermediateRadius(x, kernel=trace, geometry_kernel=geometry, frame_kernel=geometry,
                               stage=SurfaceStage(False, False), volume_aabb=True, reuse_relay_geometry=True)
    raw = model.fit(random_state=seed + 2718, workers=1)
    return model.refine(raw, SurfaceStage())


def fit_once(x, seed, cache, stage):
    start, cpu = perf_counter(), process_time()
    result = fit_radius(x, seed, cache) if stage == "radius" else WaveguideV1(cache=cache).fit(x, seed=seed)
    timings = dict(seconds=perf_counter() - start, cpu_seconds=process_time() - cpu)
    return result, timings


def case(task):
    row, source, root, stage, check_zero = task
    abc_id = row["id"]
    directory = root / stage
    output = directory / f"{abc_id}.json"
    if output.exists():
        return json.loads(output.read_text())
    with np.load(source / "cohort" / "clouds" / f"{abc_id}.npz", allow_pickle=False) as stream:
        original, y, d = (stream[key] for key in ("points", "truth", "true_dimension"))
    with np.load(root / "volumes" / f"{abc_id}.npz", allow_pickle=False) as stream:
        internal = {"uniform": original[d == 3], "grid": stream["grid"], "jitter": stream["jitter"]}
        depth = {sampler: stream[f"depth_{sampler}"] for sampler in SAMPLERS}
    meta = json.loads((root / "volumes" / f"{abc_id}.json").read_text())
    volume = d == 3
    seed = 73019 + int(abc_id)
    order = np.random.default_rng(58277 + int(abc_id)).permutation(SAMPLERS).tolist()
    previous, v1_predictions = {}, {}
    if stage == "radius":
        order.reverse()
        previous = {r["sampler"]: r for r in json.loads((root / "v1" / f"{abc_id}.json").read_text())}
        with np.load(root / "v1" / f"{abc_id}.npz", allow_pickle=False) as data:
            v1_predictions = {name: data[name] for name in data.files}
    results, predictions = [], {}
    for sampler in order:
        old = previous.get(sampler)
        if old and old["chord_rejected"] == 0 and not check_zero:
            # The extra shell executes only at an original chord rejection. With none,
            # every V1 seed and assignment is also reached unchanged by the radius mode.
            updates = dict(stage=stage, execution="unreachable_recheck", seconds=None, cpu_seconds=None)
            results.append(dict(old, **updates))
            for key in (f"{sampler}_labels", f"{sampler}_dimensions"):
                predictions[key] = v1_predictions[key]
            continue
        interior = internal[sampler]
        if interior.shape != (1280, 3) or len(np.unique(interior, axis=0)) != 1280:
            raise ValueError(f"wrong number of distinct interior points for {abc_id} {sampler}")
        x = original.copy()
        x[volume] = interior
        if not np.array_equal(x[~volume], original[~volume]):
            raise ValueError("boundary changed")
        points = interior if stage == "interior" else x
        record = dict(id=abc_id, candidate_rank=row["candidate_rank"], n=len(points), faces=row["faces"],
                      bbox_fill=row["bbox_fill"], depth_p90_over_nominal=meta["depth_p90_over_nominal"],
                      sampler=sampler, stage=stage, execution="fitted")
        result, timings = fit_once(points, seed, root / "cache", stage)
        labels, dimensions = result.labels, result.dimensions
        if len(labels) != len(points) or len(dimensions) != len(points) or (labels < 0).any():
            raise ValueError(f"invalid predictions on {abc_id}, {stage}, {sampler}")
        if old and old["chord_rejected"] == 0:
            np.testing.assert_array_equal(labels, v1_predictions[f"{sampler}_labels"])
            np.testing.assert_array_equal(dimensions, v1_predictions[f"{sampler}_dimensions"])
            assert result.stats["intermediate_checks"] == 0
        predictions[f"{sampler}_labels"] = labels
        predictions[f"{sampler}_dimensions"] = dimensions
        record.update(timings)
        record.update({key: int(result.stats.get(key, 0)) for key in STATISTICS})
        on_body = np.ones(len(points), dtype=bool) if stage == "interior" else volume
        b_labels, b_3d = labels[on_body], dimensions[on_body] == 3
        nearest = cKDTree(interior).query(interior, k=2)[0][:, -1]
        margins = depth[sampler]
        record.update(volume_recall=float(b_3d.mean()), body_correct=int(b_3d.sum()),
                      largest_body_cluster_fraction=float(np.bincount(b_labels).max() / len(interior)),
                      largest_predicted_3d_body_fraction=float(np.bincount(b_labels[b_3d]).max() / len(interior))
                      if b_3d.any() else 0.,
                      unassigned=int((labels < 0).sum()),
                      nn_p10_over_nominal=float(np.quantile(nearest, .1) / meta["normalized_nominal_pitch"]),
                      nn_p50_over_nominal=float(np.median(nearest) / meta["normalized_nominal_pitch"]),
                      nn_p90_over_nominal=float(np.quantile(nearest, .9) / meta["normalized_nominal_pitch"]),
                      recall_below_one_pitch=float(b_3d[margins < 1].mean()) if (margins < 1).any() else None,
                      recall_beyond_one_pitch=float(b_3d[margins >= 1].mean()) if (margins >= 1).any() else None)
        if stage != "interior":
            near = near_other_dimension(x, d)
            record.update(instance_scores(y, d, labels))
            record.update(intrinsic_scores(d, dimensions, near))
            record.update(boundary_only_ari=adjusted_rand_score(y[~volume], labels[~volume]),
                          false_3d_boundary=int(np.count_nonzero(dimensions[~volume] == 3)),
                          false_3d_edge=int(np.count_nonzero(dimensions[d == 1] == 3)),
                          false_3d_face=int(np.count_nonzero(dimensions[d == 2] == 3)))
        if sampler == "uniform" and stage == "v1":
            prior = source / "results" / "predictions" / f"{abc_id}__edges_faces_solid.npz"
            if prior.is_file():
                with np.load(prior, allow_pickle=False) as expected:
                    record["historical_labels_equal"] = bool(np.array_equal(labels, expected["Waveguide V1__labels"]))
                    record["historical_dimensions_equal"] = bool(np.array_equal(dimensions, expected["Waveguide V1__dim"]))
        results.append(record)
    np.savez_compressed(directory / f"{abc_id}.npz", **predictions)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(results) + "\n")
    temporary.replace(output)
    return results


def run(args):
    source, root = args.source.resolve(), args.root.resolve()
    (root / "cache").mkdir(parents=True, exist_ok=True)
    (root / args.stage).mkdir(exist_ok=True)
    load_kernels(root / "cache")
    selected = json.loads((source / "cohort" / "selected.json").read_text())[:args.limit]
    missing = [row["id"] for row in selected if not (root / "volumes" / f"{row['id']}.json").is_file()]
    if args.available:
        selected = [row for row in selected if row["id"] not in missing]
    elif missing:
        raise ValueError(f"sampled volumes not ready for {missing}")
    by_id = {}
    done = 0
    with threadpool_limits(limits=1), ProcessPoolExecutor(args.workers) as executor:
        futures = [executor.submit(case, (row, source, root, args.stage, i < 6)) for i, row in enumerate(selected)]
        for future in as_completed(futures):
            rows = future.result()
            by_id[rows[0]["id"]] = rows
            done += 1
            info = [(r["sampler"], round(r["volume_recall"], 3),
                     round(r["cpu_seconds"], 2) if r["cpu_seconds"] is not None else "unreachable")
                    for r in sorted(rows, key=lambda r: SAMPLERS.index(r["sampler"]))]
            print(args.stage, f"{done}/{len(selected)}", rows[0]["id"], info, flush=True)
    results = [line for row in selected for line in by_id[row["id"]]]
    write_csv(root / f"{args.stage}_per_part.csv", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stage", choices=("v1", "interior", "radius"), default="v1")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--available", action="store_true", help="Evaluate completed samples while other STEP jobs run")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / f"{args.stage}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)


if __name__ == "__main__":
    main()
