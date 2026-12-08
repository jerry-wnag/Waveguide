"""Repeat the four additional ABC comparators used in Table 4."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from benchmarks.abc_voxel.metrics import near_other_dimension


ROOT = Path(__file__).resolve().parents[3]
ABC = ROOT / "benchmarks" / "abc_voxel"
SAMPLERS = ("uniform", "grid")
KEYS = ["suite", "sampler", "id", "method"]


def replay(job):
    part, sampler, cohort, voxels = job
    # geometry_abc reads the frozen baseline configuration at import time.
    os.environ["WG_REPO_DIR"] = str(ROOT)
    from benchmarks.geometry_hd import geometry_abc as geometry

    with np.load(cohort / "clouds" / f"{part}.npz", allow_pickle=False) as cloud:
        points, truth, dimensions = (
            cloud[key] for key in ("points", "truth", "true_dimension")
        )
    if sampler == "grid":
        with np.load(voxels / "volumes" / f"{part}.npz", allow_pickle=False) as cloud:
            points[dimensions == 3] = cloud["grid"]
    near = near_other_dimension(points, dimensions)
    context = dict(id=part, suite="abc", sampler=sampler, n=len(points), timing="fresh")
    rows = []
    with threadpool_limits(limits=1):
        for method, graph, local_rank, graph_cpu in geometry.affinities(points):
            if method == "PCA":
                start = process_time()
                labels, _ = geometry.graph_density(graph, points)
                elapsed = process_time() - start + graph_cpu
                rows.append(score(geometry, context, "PCA tangent graph + HDBSCAN",
                                  elapsed, truth, dimensions, near, labels, local_rank))
            start = process_time()
            labels, cap = geometry.wide_partition(graph)
            elapsed = process_time() - start + graph_cpu
            row = score(geometry, context, f"{method} spectral wide",
                        elapsed, truth, dimensions, near, labels, local_rank)
            rows.append(dict(row, k_search_upper=cap))
    return rows


def score(geometry, context, method, elapsed, truth, dimensions, near, labels, local_rank):
    ranks = geometry.consensus_dimension(labels, local_rank)
    return dict(
        context,
        method=method,
        cpu_seconds=elapsed,
        false_3d_boundary_rate=float((ranks[dimensions < 3] == 3).mean()),
        **geometry.score(truth, dimensions, labels, ranks, near, None),
    )


def archived_rows(path, parts):
    rows = pd.read_csv(path, dtype={"id": str})
    rows = rows[rows.id.isin(parts) & rows.sampler.isin(SAMPLERS)].copy()
    if len(rows) != 14 * len(parts) or rows.duplicated(["sampler", "id", "method"]).any():
        raise ValueError("Expected seven archived methods per part and sampler")
    rows["suite"] = "abc"
    rows["timing"] = "archived"
    rows["false_3d_boundary_rate"] = (rows.dim_1_as_3 + rows.dim_2_as_3) / rows.n_boundary
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--voxels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", nargs="+", help="Run only the selected ABC part IDs")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--archive", type=Path, default=ABC / "reference" / "per_part.csv")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    selected = {row["id"] for row in json.loads((ABC / "data" / "selected.json").read_text())}
    parts = sorted(set(args.part) if args.part else selected)
    if set(parts) - selected:
        parser.error("--part must contain IDs from the published cohort")
    for part in parts:
        for path in (args.cohort / "clouds" / f"{part}.npz",
                     args.voxels / "volumes" / f"{part}.npz"):
            if not path.is_file():
                parser.error(f"Missing {path}. Prepare the ABC inputs first using benchmarks/abc_voxel.")
    previous = archived_rows(args.archive, parts)
    jobs = [(part, sampler, args.cohort.resolve(), args.voxels.resolve())
            for part in parts for sampler in SAMPLERS]
    fresh = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job, rows in zip(jobs, pool.map(replay, jobs)):
            fresh.extend(rows)
            print(job[0], job[1], flush=True)
    combined = pd.concat([previous, pd.DataFrame(fresh)], ignore_index=True).sort_values(KEYS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.out, index=False)
    print(f"{len(combined)} part-level scores written to {args.out}")


if __name__ == "__main__":
    main()
