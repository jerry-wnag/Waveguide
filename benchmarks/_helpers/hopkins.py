"""Hopkins trajectories, explicit rejection and matched sparse-clustering controls."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from sklearn.cluster import HDBSCAN

from waveguide._engine.evaluate import write_csv
from waveguide._engine.hd.baselines import sparse_affinity, spectral
from waveguide._engine.hd.geometry import Neighborhood
from waveguide._engine.hd.metrics import metrics
from waveguide._engine.hd.oracle import RobustDistanceOracle
from waveguide._engine.hd.pipeline import GeometricCore, WaveguideHD


def sequences(directory):
    for path in sorted(directory.rglob("*")):
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as sample:
                yield path.stem, sample["points"], sample["truth"]
        elif path.name.endswith("_truth.mat"):
            sample = loadmat(path)
            x = sample["x"][:2].transpose(1, 2, 0).reshape(sample["x"].shape[1], -1)
            yield path.stem.removesuffix("_truth"), x, sample["s"].ravel()


def add_clutter(points, truth, kind, seed):
    if kind == "original":
        return points, truth
    rng = np.random.default_rng(seed)
    count = round(len(points) / 4)  # approximately 20% of the combined input
    if kind == "uniform":
        noise = rng.uniform(points.min(axis=0), points.max(axis=0), (count, points.shape[1]))
    else:
        a = rng.integers(len(points), size=count)
        b = [rng.choice(np.flatnonzero(truth != truth[i])) for i in a]
        width = points.shape[1] // 2
        portion = np.clip((np.linspace(0., 1., width) - .28) / .44, 0., 1.)
        portion = np.repeat(portion ** 2 * (3. - 2. * portion), 2)
        noise = (1. - portion) * points[a] + portion * points[b]
    order = rng.permutation(len(points) + count)
    return np.vstack((points, noise))[order], np.r_[truth.astype(int), np.full(count, -1)][order]


class TightChordOracle(RobustDistanceOracle):
    """A reference hook override. The standard experiment uses the default oracle."""

    def supports(self, query, evidence, epsilon):
        return super().supports(query, evidence, .90 * epsilon)


def run_case(points, truth, out, strict):
    started = perf_counter()
    oracle = TightChordOracle() if strict else RobustDistanceOracle()
    model = WaveguideHD(GeometricCore(out / "kernels"), oracle, smooth=True)
    fitted = model.fit(points, seed=37301)
    yield "Waveguide-HD", fitted.labels, perf_counter() - started
    started = perf_counter()
    hdb = HDBSCAN(min_cluster_size=8, min_samples=8, copy=False, n_jobs=1).fit_predict(points)
    yield "HDBSCAN raw", hdb, perf_counter() - started
    for foreground_only in (False, True):
        ids = np.flatnonzero(fitted.seed_mask) if foreground_only else np.arange(len(points))
        if len(ids) < 3:
            continue
        info = Neighborhood(points[ids])
        for name, smce, k, penalty in (("SMCE-local", True, 32, .35),
                                       ("SSC-local", False, 56, .18)):
            started = perf_counter()
            graph, _ = sparse_affinity(info, k=k, regularization=penalty, manifold=smce)
            label = np.full(len(points), -1)
            label[ids] = spectral(graph)
            tag = " + shared seed filter" if foreground_only else ""
            yield name + tag, label, perf_counter() - started


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("data"))
    parser.add_argument("--out", type=Path, default=Path("results_hd/hopkins"))
    parser.add_argument("--strict-chord", action="store_true")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, points, truth in sequences(args.data):
        for kind in ("original", "uniform", "splice"):
            x, y = add_clutter(points, truth, kind, 93721)
            answers = {"points": x, "truth": y}
            for method, labels, elapsed in run_case(x, y, args.out, args.strict_chord):
                rows.append({"sequence": name, "D": x.shape[1], "points": len(x),
                             "noise": kind, "method": method, "seconds": elapsed,
                             **metrics(labels, y)})
                answers[method] = labels
            np.savez_compressed(args.out / f"{name}_{kind}.npz", **answers)
    if not rows:
        parser.error("The data folder contains no Hopkins sequence")
    write_csv(args.out / "hopkins.csv", rows)
    print(f"Scored {len(rows)} matched method runs", flush=True)


if __name__ == "__main__":
    main()
