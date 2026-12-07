"""Run a high-dimensional observation of densely sampled dynamical states."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.cluster import HDBSCAN

from waveguide._engine.evaluate import write_csv
from waveguide._engine.hd.baselines import sparse_affinity, spectral
from waveguide._engine.hd.geometry import Neighborhood, unit
from waveguide._engine.hd.metrics import metrics
from waveguide._engine.hd.pipeline import GeometricCore, WaveguideHD


def sample(seed, dimension, clutter, noise):
    """One limit cycle, one invariant torus, and ensemble states of a solid invariant set."""
    rng = np.random.default_rng(seed)
    phase = 2 * np.pi * (np.arange(120) + rng.uniform(.15, .85, 120)) / 120
    # The cycle crosses the (y = 0) meridian of the torus twice orthogonally.
    center_x = 5.6 + np.hypot(6.3, 2.0)
    cycle = np.column_stack((center_x + 6.3 * np.cos(phase),
                            np.zeros(len(phase)), 6.3 * np.sin(phase)))

    theta, phi = np.meshgrid(np.arange(56) / 56, np.arange(24) / 24, indexing="ij")
    theta = 2 * np.pi * (theta.ravel() + rng.uniform(.12, .88, theta.size) / 56)
    phi = 2 * np.pi * (phi.ravel() + rng.uniform(.12, .88, phi.size) / 24)
    ring = 5.6 + 2.0 * np.cos(phi)
    torus = np.column_stack((ring * np.cos(theta), ring * np.sin(theta), 2.0 * np.sin(phi)))

    grid = .61 * np.arange(-6, 7)
    solid = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(-1, 3)
    solid += rng.uniform(-.055, .055, solid.shape)
    solid = solid[np.linalg.norm(solid, axis=1) < 2.85]
    points = np.vstack((cycle, torus, solid))
    labels = np.repeat(np.arange(3), [len(cycle), len(torus), len(solid)])
    dims = labels + 1

    # Smooth observations of the latent state. Unlike a linear lift, the
    # nonlinear feature columns are independent of the original coordinates.
    harmonics = unit(rng.normal(size=(dimension - 3, 3)))
    harmonics *= rng.uniform(.23, .90, size=(dimension - 3, 1))
    offset = rng.uniform(0., 2 * np.pi, dimension - 3)
    features = np.cos(points @ harmonics.T + offset) * .65 / np.sqrt(dimension - 3)
    observed = np.column_stack((points, features))
    rotation, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    clean = observed @ rotation
    index = Neighborhood(clean)
    h = float(np.median(index.pitch))
    observed = clean + rng.normal(0., noise * h / np.sqrt(dimension), clean.shape)
    count = round(len(points) * clutter / (1. - clutter))
    background = rng.uniform(clean.min(axis=0), clean.max(axis=0), (count, dimension))
    order = rng.permutation(len(points) + count)
    observed = np.vstack((observed, background))[order]
    truth = np.r_[labels, np.full(count, -1)][order]
    truth_dims = np.r_[dims, np.zeros(count, dtype=int)][order]
    rank = np.linalg.matrix_rank(clean - clean.mean(axis=0), tol=1e-6)
    return observed, truth, truth_dims, int(rank), h


def run(seed, dimension, clutter, noise, out):
    points, truth, dims, rank, h = sample(seed, dimension, clutter, noise)
    rows = []
    output = {"points": points, "truth": truth, "truth_dimensions": dims}
    context = {"seed": seed, "ambient": dimension, "affine_rank": rank, "points": len(points),
               "noise_rms_over_h": noise, "background_fraction": clutter, "median_pitch": h}

    start = perf_counter()
    engine = WaveguideHD(GeometricCore(out / "kernels", xyz_compatibility=False), smooth=True)
    fitted = engine.fit(points, seed=seed)
    rows.append({**context, "method": "Waveguide-HD portable", "seconds": perf_counter() - start,
                 **metrics(fitted.labels, truth, fitted.dimensions, dims)})
    output["Waveguide-HD portable"] = fitted.labels
    output["predicted_dimensions"] = fitted.dimensions
    output["seed_mask"] = fitted.seed_mask

    start = perf_counter()
    hdb = HDBSCAN(min_cluster_size=8, min_samples=8, n_jobs=1, copy=False).fit_predict(points)
    rows.append({**context, "method": "HDBSCAN", "seconds": perf_counter() - start,
                 **metrics(hdb, truth, truth_dimensions=dims)})
    output["HDBSCAN"] = hdb

    start = perf_counter()
    affinity, _ = sparse_affinity(Neighborhood(points), k=32, regularization=.35, manifold=True)
    smce = spectral(affinity)
    rows.append({**context, "method": "SMCE-local", "seconds": perf_counter() - start,
                 **metrics(smce, truth, truth_dimensions=dims)})
    output["SMCE-local"] = smce
    np.savez_compressed(out / f"dynamics_{seed}_{dimension}_{clutter:g}_{noise:g}.npz", **output)
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results_hd/dynamics"))
    parser.add_argument("--ambient", type=int, default=50, choices=(20, 50))
    parser.add_argument("--seed", type=int, nargs="+", default=[60217, 60223, 60251])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seed:
        for clutter, noise in ((0., 0.), (.2, .30), (.3, .30)):
            rows.extend(run(seed, args.ambient, clutter, noise, args.out))
        print(f"Finished dynamical states for seed {seed}", flush=True)
    write_csv(args.out / "dynamics.csv", rows)


if __name__ == "__main__":
    main()
