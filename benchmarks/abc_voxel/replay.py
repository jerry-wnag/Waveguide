"""Re-evaluate the frozen ABC baselines on the exact voxel experiment inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from .metrics import METHODS, fit, instance_scores, intrinsic_scores, near_other_dimension, write_csv


SAMPLERS = ("uniform", "grid", "jitter")


def case(task):
    model, sampler, source, voxel, output, config = task
    abc_id = model["id"]
    path = output / "predictions" / f"{abc_id}__{sampler}"
    record_file = path.with_suffix(".json")
    if record_file.exists():
        return json.loads(record_file.read_text())
    with np.load(source / "cohort" / "clouds" / f"{abc_id}.npz", allow_pickle=False) as cloud:
        original, truth, d = (cloud[key] for key in ("points", "truth", "true_dimension"))
    volume = d == 3
    x = original.copy()
    if sampler != "uniform":
        with np.load(voxel / "volumes" / f"{abc_id}.npz", allow_pickle=False) as cloud:
            x[volume] = cloud[sampler]
    assert int(volume.sum()) == 1280 and len(x) == model["n"]
    assert np.array_equal(x[~volume], original[~volume])
    near = near_other_dimension(x, d)
    old = {}
    historical = source / "results" / "predictions" / f"{abc_id}__edges_faces_solid.npz"
    if sampler == "uniform" and historical.is_file():
        with np.load(historical, allow_pickle=False) as archive:
            old = {key: archive[key] for key in archive.files}
    v1 = next(row for row in json.loads((voxel / "v1" / f"{abc_id}.json").read_text()) if row["sampler"] == sampler)
    with np.load(voxel / "v1" / f"{abc_id}.npz", allow_pickle=False) as archive:
        wave_labels = archive[f"{sampler}_labels"]
        wave_dimension = archive[f"{sampler}_dimensions"]
    rows, predictions = [], {}

    for method in METHODS:
        row = dict(id=abc_id, sampler=sampler, method=method, candidate_rank=model["candidate_rank"],
                   n=len(x), true_entities=len(np.unique(truth)), n_body=int(volume.sum()),
                   n_boundary=int((~volume).sum()), status="ok")
        try:
            if method == "Waveguide V1":
                labels, dimensions = wave_labels, wave_dimension
                row.update(seconds=v1["seconds"], cpu_seconds=v1["cpu_seconds"], timing_source="voxel_v1_replay")
            else:
                before, cpu = perf_counter(), process_time()
                labels, dimensions, detail = fit(method, x, output / "cache", 73019 + int(abc_id), config)
                row.update(seconds=perf_counter() - before, cpu_seconds=process_time() - cpu,
                           timing_source="baseline_replay", **detail)
            if labels is not None:
                if labels.shape != truth.shape or (labels < 0).any():
                    raise ValueError("expected a nonnegative cluster label for every point")
                key = f"{method}__labels"
                predictions[key] = labels
                row.update(instance_scores(truth, d, labels))
                row["boundary_only_ari"] = adjusted_rand_score(truth[~volume], labels[~volume])
                if key in old:
                    row["uniform_archive_labels_equal"] = bool(np.array_equal(labels, old[key]))
            if dimensions is not None:
                if dimensions.shape != d.shape or not np.isin(dimensions, (1, 2, 3)).all():
                    raise ValueError("expected one predicted dimension 1–3 per point")
                key = f"{method}__dim"
                predictions[key] = dimensions
                row.update(intrinsic_scores(d, dimensions, near))
                row["false_3d_boundary"] = int(((dimensions == 3) & ~volume).sum())
                row["predicted_3d"] = int((dimensions == 3).sum())
                if key in old:
                    row["uniform_archive_dimensions_equal"] = bool(np.array_equal(dimensions, old[key]))
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            row.update(status="error", error=f"{type(exc).__name__}: {exc}")
        rows.append(row)

    np.savez_compressed(path.with_suffix(".npz"), **predictions)
    temporary = record_file.with_suffix(".tmp")
    temporary.write_text(json.dumps(rows) + "\n")
    temporary.replace(record_file)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original ABC evaluation directory")
    parser.add_argument("voxel", type=Path, help="Completed Waveguide voxel run directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    source, voxel, output = args.source.resolve(), args.voxel.resolve(), args.output.resolve()
    (output / "predictions").mkdir(parents=True, exist_ok=True)
    config_path = Path(__file__).resolve().parents[1] / "data/v1_baselines.json"
    config = json.loads(config_path.read_text())
    models = json.loads((source / "cohort/selected.json").read_text())
    tasks = [(model, sampler, source, voxel, output, config) for model in models for sampler in SAMPLERS]
    results = {}
    with threadpool_limits(limits=1), ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(case, task) for task in tasks]
        for i, pending in enumerate(as_completed(futures), 1):
            rows = pending.result()
            model, sampler = rows[0]["id"], rows[0]["sampler"]
            results[model, sampler] = rows
            errors = [(r["method"], r["error"]) for r in rows if r["status"] != "ok"]
            if errors or i % 10 == 0:
                print(f"{i}/{len(tasks)}", model, sampler, errors, flush=True)
    all_rows = [r for model in models for sampler in SAMPLERS for r in results[model["id"], sampler]]
    write_csv(output / "per_part.csv", all_rows)
    metadata = dict(parts=len(models), modes=SAMPLERS, methods=METHODS, rows=len(all_rows), config=config,
                    release="d9c8900c7872a5870e236983bc48337bdcf7dc74")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
