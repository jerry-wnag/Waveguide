"""Matched V1 mixed-geometry tests with Poisson-position clutter and attached noise."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from waveguide._engine.evaluate import archive_specs, write_csv
from waveguide._engine.hd.geometry import Neighborhood
from waveguide._engine.hd.metrics import metrics
from waveguide._engine.hd.model import Config, Waveguide
from waveguide._engine.hd.oracle import RobustDistanceOracle
from waveguide._engine.hd.pipeline import GeometricCore, WaveguideHD
from waveguide._engine.pressure import fixture


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "benchmarks" / "data"


def construct(x, y, dim, ambient, fraction, seed, kind):
    rng = np.random.default_rng(seed + 82111)
    count = round(len(x) * fraction / (1. - fraction))
    pitch = float(np.median(cKDTree(x).query(x, k=3)[0][:, -1]))
    margin = .12 * np.ptp(x, axis=0)
    clutter = rng.uniform(x.min(axis=0) - margin, x.max(axis=0) + margin, (count, 3))
    canonical = np.vstack((x, clutter))
    truth = np.r_[y, np.full(count, -1)]
    dimensions = np.r_[dim, np.zeros(count, dtype=int)]
    if kind == "clean":
        order = np.arange(len(canonical))
    else:
        order = rng.permutation(len(canonical))
    canonical, truth, dimensions = canonical[order], truth[order], dimensions[order]
    if ambient == 3:
        return canonical, truth, dimensions, canonical, pitch
    lifts = np.random.default_rng(seed + 573 * ambient)
    basis, _ = np.linalg.qr(lifts.normal(size=(ambient, ambient)))
    pristine = canonical @ basis[:, :3].T
    moved = pristine.copy()
    if kind.startswith("attached"):
        normal = f"{kind}".endswith("hard")
        q = ambient - 3
        shape = (len(canonical), q)
        if normal:
            scale = .15 * pitch
        else:
            scale = .55 * pitch / np.sqrt(q)
        noise = lifts.normal(0., scale, shape)
        noisy_clutter = (truth < 0)
        noise[noisy_clutter] = lifts.uniform(-1., 1., (noisy_clutter.sum(), q))
        noise[noisy_clutter] *= 8. * pitch / np.sqrt(q)
        moved += noise @ basis[:, 3:].T
    return moved, truth, dimensions, pristine, pitch


def run_job(task):
    name, seed, ambient, fraction, kind, out = task
    with np.load(FIXTURES / "archive" / f"{name}.npz") as data:
        points, y, d = (data[key] for key in ("points", "truth", "true_dimension"))
    x, truth, dim, clean, pitch = construct(points, y, d, ambient, fraction, seed, kind)
    context = {"scene": name, "ambient": ambient, "kind": kind, "noise_fraction": fraction,
               "points": len(x), "seed": seed}
    experiments = [("default", True, True, False, False)]
    if kind == "clean":
        experiments = [("compat_clean", False, False, False, False),
                       ("default", True, True, False, False),
                       ("portable_clean", False, False, False, True)]
    elif kind == "clutter" and ambient == 3:
        experiments.append(("unfiltered", False, False, False, False))
    elif kind.startswith("attached"):
        experiments.append(("no_centroid", True, False, False, True))
        experiments.append(("smooth_normal", True, True, True, True))
        if ambient == 50 and fraction == .5:
            experiments.append(("unfiltered", False, False, False, True))
    rows = []
    outputs = {"truth": truth, "truth_dims": dim}
    for mode, reject, centroids, smooth, portable in experiments:
        start = perf_counter()
        core = GeometricCore(out / "kernels", xyz_compatibility=not portable and
                             not kind.startswith("attached"),
                             keep_xyz=(kind == "clean" and not reject))
        oracle = RobustDistanceOracle(reject=reject, centroids=centroids)
        model = WaveguideHD(core, oracle, smooth=smooth,
                            index_factory=lambda q: Neighborhood(q, backend="block"))
        guess = model.fit(x, seed=seed)
        elapsed = perf_counter() - start
        if kind == "clean" and ambient == 3 and mode == "compat_clean":
            with np.load(FIXTURES / "archive_reference" / f"{name}.npz") as reference:
                np.testing.assert_array_equal(guess.labels, reference["v1_labels"])
                np.testing.assert_array_equal(guess.dimensions, reference["v1_dimensions"])
        foreground = truth >= 0
        before = np.sqrt(np.mean(np.sum((x[foreground] - clean[foreground]) ** 2, axis=1))) / pitch
        after = np.sqrt(np.mean(np.sum((guess.coordinates[foreground] - clean[foreground]) ** 2, axis=1))) / pitch
        rows.append({**context, "method": mode, "seconds": elapsed,
                     "path": guess.stats.get("core_path"), "before_rms_over_h": before,
                     "after_rms_over_h": after,
                     "rays": guess.stats.get("rays"), "relay_edges": guess.stats.get("relay_edges"),
                     **metrics(guess.labels, truth, guess.dimensions, dim)})
        outputs[mode + "_labels"] = guess.labels
        outputs[mode + "_dims"] = guess.dimensions
    archive = out / "predictions" / f"{name}_{ambient}_{kind}_{fraction}.npz"
    np.savez_compressed(archive, **outputs)
    return rows


def pressure_job(task):
    shape, sampling, base, trial, ambient = task
    seed = base + 100 * ("uniform", "uneven", "jitter").index(sampling) + trial
    x = fixture(shape, sampling, np.random.default_rng(seed))
    rot = Rotation.random(random_state=np.random.default_rng(seed + 500)).as_matrix()
    x = np.unique(x @ rot.T, axis=0)
    if ambient > 3:
        axis, _ = np.linalg.qr(np.random.default_rng(seed + 871).normal(size=(ambient, 3)))
        x = x @ axis.T
    model = Waveguide(x, Config(max_rank=4, local_neighbors=12, dimension_ratio=.10),
                      oracle=RobustDistanceOracle(reject=False, centroids=False))
    p = int(np.linalg.norm(x, axis=1).argmin())
    _, certs, stats = model.probe(p)
    return {"geometry": shape, "sampling": sampling, "base": base, "trial": trial,
            "ambient": ambient, "volume": any(c.dimension >= 3 for c in certs),
            "plane_count": len(model.independent_planes(p, certs)), **stats}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results_hd")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--part", choices=("clean", "clutter", "attached", "pressure", "all"), default="all")
    args = parser.parse_args()
    out = args.out.resolve()
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    cases = [(case, seed) for case, phase, seed in archive_specs(FIXTURES / "archive")
             if phase == "validation"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.part in ("pressure", "all"):
            tasks = [p for p in product(("sheets", "cube_corner"), ("uniform", "uneven", "jitter"),
                                        (15000, 51031, 72031), range(24), (3, 50))
                     if p[-1] == 3 or (p[-3] == 15000 and p[-2] < 12)]
            checks = list(pool.map(pressure_job, tasks, chunksize=4))
            write_csv(out / "pressure.csv", checks)
            print("Pressure", len(checks), flush=True)
        for mode in ("clean", "clutter", "attached"):
            if args.part not in (mode, "all"):
                continue
            if mode == "clean":
                spec = list(product((3, 20, 50), (0.,), ("clean",)))
            elif mode == "clutter":
                spec = list(product((3, 20, 50), (.3, .5), ("clutter",)))
            else:
                spec = [(d, rate, "attached") for d, rate in product((20, 50), (.3, .5))]
                spec += [(50, .5, "attached_hard")]
            tasks = [(name, seed, d, rate, kind, out) for (name, seed), (d, rate, kind) in product(
                cases, spec)]
            rows = []
            for i, trial in enumerate(pool.map(run_job, tasks)):
                rows.extend(trial)
                if (i + 1) % 6 == 0:
                    print(mode, i + 1, "/", len(tasks), flush=True)
            write_csv(out / f"{mode}.csv", rows)


if __name__ == "__main__":
    main()
