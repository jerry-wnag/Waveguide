"""Same-dimensional geometry controls and mixed-dimensional high-D comparisons."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, f1_score
from sklearn.metrics.cluster import contingency_matrix
from threadpoolctl import threadpool_limits

from benchmarks.abc_voxel.metrics import write_csv
from waveguide import WaveguideHD, WaveguideV1
from waveguide._engine.external import natural_label
from waveguide._engine.hd.baselines import local_pca, sparse_affinity, spectral
from waveguide._engine.hd.geometry import Neighborhood

from simplex_paths import lapd


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "kernels"
DYNAMICS = import_module("examples.02_hd_50d_attractors")


def confidence_scores(truth, predicted, dims, predicted_dims):
    foreground = truth >= 0
    reference, assigned = truth[foreground], predicted[foreground]
    contingency = contingency_matrix(reference, assigned)
    assigned_ids, assigned_counts = np.unique(predicted, return_counts=True)
    label_ids = np.unique(assigned)
    total_assigned = assigned_counts[np.searchsorted(assigned_ids, label_ids)]
    denom = contingency.sum(axis=1, keepdims=True) + total_assigned - contingency
    iou = np.divide(contingency, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
    valid = label_ids >= 0
    hits = np.max(iou[:, valid], axis=1) if np.any(valid) else np.zeros(len(contingency))
    matched = contingency[:, valid]
    ii, jj = linear_sum_assignment(matched, maximize=True)
    rowsum = contingency.sum(axis=1)
    row = dict(foreground_ari=adjusted_rand_score(reference, assigned),
               all_point_ari=adjusted_rand_score(truth, predicted),
               accuracy=float(matched[ii, jj].sum() / foreground.sum()),
               mean_instance_iou=float(hits.mean()),
               smallest_instance_iou=float(hits[np.argmin(rowsum)]),
               clusters=int(np.count_nonzero(assigned_ids >= 0)),
               rejected_fraction=float(np.mean(predicted < 0)))
    if dims is not None:
        _, ix = np.unique(reference, return_index=True)
        object_dim = dims[foreground][ix]
        for d in np.unique(object_dim):
            row[f"iou_d{d}"] = float(hits[object_dim == d].mean())
        if predicted_dims is not None:
            row["dimension_macro_f1"] = float(f1_score(dims[foreground], predicted_dims[foreground],
                                                    labels=np.unique(dims[foreground]), average="macro",
                                                    zero_division=0))
    if not foreground.all():
        row["noise_f1"] = float(f1_score(~foreground, predicted < 0, zero_division=0))
    return row


def crossing(seed, intrinsic, angle, ambient, noise):
    rng = np.random.default_rng(seed)
    if intrinsic == 1:
        s = np.linspace(-6., 6., 181)
        a = s + rng.uniform(-.021, .021, size=s.shape)
        b = s + rng.uniform(-.021, .021, size=s.shape)
        first = np.column_stack([a, np.zeros_like(a), .035 * a ** 2])
        second = np.column_stack([b, np.zeros_like(b), -.03 * b ** 2])
        axis = np.array([[np.cos(angle), np.sin(angle), 0.],
                        [-np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
    else:
        u, v = np.meshgrid(np.linspace(-4., 4., 23), np.linspace(-3., 3., 17), indexing="ij")
        jitter = rng.uniform(-.10, .10, (2, 2, u.size))
        pa = u.ravel() + jitter[0, 0]
        qa = v.ravel() + jitter[0, 1]
        pb = u.ravel() + jitter[1, 0]
        qb = v.ravel() + jitter[1, 1]
        first = np.column_stack([pa, qa, .028 * pa ** 2])
        second = np.column_stack([pb, qb, -.020 * pb ** 2])
        axis = np.array([[1., 0., 0.], [0., np.cos(angle), np.sin(angle)],
                        [0., -np.sin(angle), np.cos(angle)]])
    source = np.vstack([first, second @ axis])
    y = np.repeat([0, 1], [len(first), len(second)])
    h = float(np.median(Neighborhood(source).pitch))
    rotation, _ = np.linalg.qr(rng.normal(size=(ambient, 3)))
    x = source @ rotation.T
    if noise:
        x += rng.normal(0., noise * h / np.sqrt(ambient), x.shape)
    order = np.random.default_rng(seed + 451).permutation(len(x))
    return x[order], y[order], np.full(len(y), intrinsic)


def known_data(suite, config):
    if suite == "paths":
        seed, rank, angle_deg, ambient, noise = config
        x, y, d = crossing(seed, rank, np.deg2rad(angle_deg), ambient, noise)
        name = f"crossing_d{rank}_{angle_deg}deg_D{ambient}_noise{noise}_s{seed}"
        info = dict(noise_rms_over_h=noise, angle_deg=angle_deg, common_intrinsic_dimension=rank)
    elif suite == "coil":
        ambient, = config
        seed = 141021
        source = loadmat(ROOT / "inputs" / "coil20.mat", variable_names=["X", "labelsGT"])
        original = source["X"]
        if ambient == original.shape[1]:
            x = original
        else:
            x = PCA(n_components=ambient, svd_solver="randomized", random_state=seed,
                    iterated_power=5, whiten=False).fit_transform(original)
        y = source["labelsGT"].ravel().astype(int) - 1
        d = None
        name = f"COIL20_D{ambient}"
        noise = 0.
        info = dict(representation="pixels" if ambient == 1024 else "unwhitened PCA")
    elif suite in ("dynamics", "dynamics_foreground"):
        seed, ambient = config
        noise = .30
        x, y, d, rank, pitch = DYNAMICS.sample(seed, ambient, .30, noise)
        name = f"dynamics_D{ambient}_s{seed}"
        info = dict(affine_rank=rank, noise_rms_over_h=noise, background_fraction=.30, median_pitch=pitch)
        if suite == "dynamics_foreground":
            foreground = y >= 0
            x, y, d = x[foreground], y[foreground], d[foreground]
            name += "_foreground"
            info.update(background_fraction=0., supplied_foreground_mask=True)
    else:
        raise ValueError(suite)
    return name, np.ascontiguousarray(x), y, d, seed, noise, info


def fit_comparator(method, x, seed, noise, rank=None):
    dims = None
    options = {}
    if method == "Waveguide-HD":
        r = WaveguideHD(cache=CACHE, portable=True, smooth=noise > 0,
                        reject_noise=rank == "clutter").fit(x, seed=seed)
        labels, dims = r.labels, r.dimensions
    elif method == "Waveguide V1":
        r = WaveguideV1(cache=CACHE).fit(x, seed=seed)
        labels, dims = r.labels, r.dimensions
    elif method.startswith("LAPD"):
        image = rank == "image"
        labels, options = lapd(x, 1 if image else rank, band=22 if image else 25,
                               inner=0. if image else None, two_sided=image,
                               known_k=20 if "K=20" in method else None, seed=seed)
        options["given_intrinsic_dim"] = 1 if image else rank
        options["given_k"] = 20 if "K=20" in method else None
    elif method == "HDBSCAN":
        labels = HDBSCAN(min_cluster_size=8, min_samples=8, n_jobs=1, copy=False).fit_predict(x)
        if rank != "clutter":
            labels, rejected = natural_label(labels, x)
            options["pre_reassignment_fraction"] = rejected
    elif method.startswith("Local PCA + SC"):
        known = 3 if "(K=3)" in method else None
        affinity, local_dims = local_pca(Neighborhood(x), 16, .90, 4., max_rank=4)
        labels = spectral(affinity, true_k=known, max_k=32)
        options["given_k"] = known
        dims = local_dims
    elif method.startswith(("SMCE-local", "SSC-local")):
        known = 3 if "(K=3)" in method else None
        affinity, _ = sparse_affinity(Neighborhood(x), k=32, regularization=.35,
                                      manifold=method.startswith("SMCE-local"))
        labels = spectral(affinity, true_k=known, max_k=32)
        options["given_k"] = known
    elif method == "K-means (K=20)":
        labels = KMeans(n_clusters=20, n_init=20, random_state=seed).fit_predict(x)
        options["given_k"] = 20
    else:
        raise ValueError(method)
    return labels, dims, options


def job(task):
    suite, config, output = task
    name, x, truth, dims, seed, noise, info = known_data(suite, config)
    jpath = output / "details" / f"{name}.json"
    options = dict(dataset=name, suite=suite, ambient=x.shape[1], n=len(x), seed=seed,
                   feature_sha256=sha256(x.tobytes()).hexdigest(), **info)
    base = ["Waveguide-HD", "HDBSCAN", "Local PCA + SC", "SMCE-local", "SSC-local"]
    if suite == "paths":
        methods = base + ["LAPD (known d)"]
        if x.shape[1] == 3:
            methods += ["Waveguide V1"]
        rank = info["common_intrinsic_dimension"]
    elif suite == "coil":
        rank = "image"
        lapd_rows = ["LAPD (known d)", "LAPD (known d, K=20)"]
        methods = base + lapd_rows + ["K-means (K=20)"]
    elif suite == "dynamics_foreground":
        methods = base + [f"{method} (K=3)" for method in ("Local PCA + SC", "SMCE-local", "SSC-local")]
        rank = None
    else:
        methods = base
        rank = "clutter"
    if jpath.exists():
        cached = json.loads(jpath.read_text())
        if {row["method"] for row in cached} == set(methods):
            return cached

    rows = []
    predictions = dict(truth=truth)
    if dims is not None:
        predictions["truth dimensions"] = dims
    for method in methods:
        start = process_time()
        pred, pred_dims, extra = fit_comparator(method, x, seed, noise, rank)
        elapsed = process_time() - start
        rows.append(dict(options, method=method, cpu_seconds=elapsed, **extra,
                         **confidence_scores(truth, pred, dims, pred_dims)))
        predictions[f"{method} labels"] = pred
        if pred_dims is not None:
            predictions[f"{method} dimensions"] = pred_dims
    np.savez_compressed(jpath.with_suffix(".npz"), **predictions)
    temporary = jpath.with_suffix(".tmp")
    temporary.write_text(json.dumps(rows, allow_nan=False) + "\n")
    temporary.replace(jpath)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=("paths", "coil", "dynamics", "dynamics_foreground"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    out = ROOT / "results" / args.suite
    (out / "details").mkdir(parents=True, exist_ok=True)
    if args.suite == "paths":
        configs = [(s, d, a, ambient, noise) for s in (141101, 141116) for d in (1, 2)
                   for a in (25, 65) for ambient in (3, 50) for noise in (0., .18)]
    elif args.suite in ("dynamics", "dynamics_foreground"):
        configs = [(s, d) for s in (74041, 74059, 74077) for d in (50, 100)]
    else:
        configs = [(d,) for d in (32, 128, 1024)]
    if args.limit:
        configs = configs[:args.limit]
    rows = []
    with threadpool_limits(limits=1), ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(job, (args.suite, c, out)): c for c in configs}
        for i, f in enumerate(as_completed(jobs), 1):
            rows.extend(f.result())
            print(f"{args.suite} {i}/{len(configs)} {jobs[f]}", flush=True)
    rows.sort(key=lambda q: (q["dataset"], q["method"]))
    write_csv(out / "scores.csv", rows)


if __name__ == "__main__":
    main()
