"""Paired checks for the portable branch on the archived V1 scenes."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from waveguide._engine.evaluate import archive_specs, write_csv
from benchmarks._helpers.noise_selfcheck import FIXTURES, construct
from waveguide._engine.hd.geometry import Neighborhood
from waveguide._engine.hd.metrics import metrics
from waveguide._engine.hd.oracle import RobustDistanceOracle
from waveguide._engine.hd.pipeline import GeometricCore, WaveguideHD


def run_job(task):
    name, seed, ambient, kind, fraction, out, historical = task
    with np.load(FIXTURES / "archive" / f"{name}.npz") as data:
        xyz, y, d = (data[k] for k in ("points", "truth", "true_dimension"))
    points, truth, dims, _, _ = construct(xyz, y, d, ambient, fraction, seed, kind)
    cases = [("historical", True)] if historical else [("portable", True)]
    if not historical and ambient == 50:
        cases.append(("without_line_recovery", True))
    if not historical and kind in ("clean", "clutter"):
        cases.append(("compatibility", False))
    rows = []
    output = {"truth": truth, "truth_dimensions": dims}
    for method, portable in cases:
        start = perf_counter()
        options = {"line_continuation": method != "without_line_recovery"} if not historical else {}
        core = GeometricCore(out / "kernels", xyz_compatibility=not portable,
                             keep_xyz=(kind == "clean"), **options)
        oracle = RobustDistanceOracle(reject=fraction > 0., centroids=fraction > 0.)
        estimator = WaveguideHD(core, oracle, smooth=kind.startswith("attached"),
                                index_factory=lambda x: Neighborhood(x, backend="block"))
        prediction = estimator.fit(points, seed=seed)
        elapsed = perf_counter() - start
        if ambient == 3 and kind == "clean" and not portable:
            with np.load(FIXTURES / "archive_reference" / f"{name}.npz") as reference:
                np.testing.assert_array_equal(prediction.labels, reference["v1_labels"])
                np.testing.assert_array_equal(prediction.dimensions, reference["v1_dimensions"])
        output[method + "_labels"] = prediction.labels
        output[method + "_dimensions"] = prediction.dimensions
        line = dims == 1
        stats = metrics(prediction.labels, truth, prediction.dimensions, dims)
        rows.append({"scene": name, "seed": seed, "ambient": ambient, "kind": kind,
                     "clutter": fraction, "method": method, "seconds": elapsed,
                     "path": prediction.stats.get("core_path"),
                     "line_relays": prediction.stats.get("line_relays"),
                     "line_corner_relays": prediction.stats.get("line_corner_relays"),
                     "line_terminal_runs": prediction.stats.get("line_terminal_runs"),
                     "line_promotions": prediction.stats.get("line_promotions"),
                     "true_line_points": int(line.sum()),
                     "line_rejected": int((line & (prediction.labels == -1)).sum()),
                     "line_misranked": int((line & (prediction.labels >= 0)
                                             & (prediction.dimensions != 1)).sum()), **stats})
    np.savez_compressed(out / "predictions" / f"{name}_{ambient}_{kind}_{fraction:g}.npz", **output)
    return rows


def check_lifts(out, rows):
    paired = {}
    for row in rows:
        if row["kind"] in ("clean", "clutter") and row["method"] == "portable":
            key = (row["scene"], row["kind"], row["clutter"])
            paired.setdefault(key, []).append(row["ambient"])
    comparisons = []
    for (scene, kind, clutter), ambient in paired.items():
        if 3 not in ambient:
            continue
        path = "{scene}_{ambient}_{kind}_{clutter:g}.npz"
        with np.load(out / "predictions" / path.format(scene=scene, ambient=3,
                                                       kind=kind, clutter=clutter)) as base:
            for d in sorted(set(ambient) - {3}):
                with np.load(out / "predictions" / path.format(scene=scene, ambient=d,
                                                               kind=kind, clutter=clutter)) as other:
                    key = (scene, kind, clutter, d)
                    np.testing.assert_array_equal(base["truth"], other["truth"], err_msg=str(key))
                    comparisons.append({"scene": scene, "kind": kind, "clutter": clutter,
                                        "ambient": d, **{f"{name}_differences": int(np.count_nonzero(
                                            base[f"portable_{name}"] != other[f"portable_{name}"]))
                                            for name in ("labels", "dimensions")}})
    return comparisons


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results_portable"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--historical", action="store_true",
                        help="Run against the source at the archived HD commit")
    args = parser.parse_args()
    out = args.out.resolve()
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    positions = [(d, kind, fraction) for d in (3, 20, 50)
                 for kind, fraction in (("clean", 0.), ("clutter", .3), ("clutter", .5))]
    positions += [(50, "attached", .5), (50, "attached_hard", .5)]
    if args.historical:
        positions = [pos for pos in positions if pos[0] == 50]
    tasks = [(name, seed, ambient, kind, fraction, out, args.historical)
             for (name, phase, seed), (ambient, kind, fraction) in product(
                 archive_specs(FIXTURES / "archive"), positions)
             if phase == "validation" or (not args.historical and ambient == 3 and kind == "clean")]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, results in enumerate(pool.map(run_job, tasks), 1):
            rows.extend(results)
            if i % 6 == 0:
                print(f"Finished {i}/{len(tasks)} matched fixtures", flush=True)
    write_csv(out / "regression.csv", rows)
    comparisons = check_lifts(out, rows)
    if comparisons:
        write_csv(out / "isometry.csv", comparisons)


if __name__ == "__main__":
    main()
