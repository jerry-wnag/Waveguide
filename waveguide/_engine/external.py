"""Full-label HDBSCAN and local-dimension spectral baselines."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score

from waveguide._engine.evaluate import ROOT, archive_specs, run_case, score, write_csv


METHODS = ("HDBSCAN", "TWO-NN_graph", "PCA_spectral")
COUNTS = ("eigengap", 3, 4)


def natural_label(raw, points):
    known = np.flatnonzero(raw >= 0)
    missing = np.flatnonzero(raw < 0)
    labels = raw.copy()
    if len(known) and len(missing):
        near = cKDTree(points[known]).query(points[missing])[1]
        labels[missing] = raw[known[near]]
    elif not len(known):
        labels[:] = 0
    return np.unique(labels, return_inverse=True)[1], len(missing) / len(points)


def density_cluster(x, size, sample, selection):
    raw = HDBSCAN(min_cluster_size=size, min_samples=sample, n_jobs=1, copy=False,
                  cluster_selection_method=selection).fit_predict(x)
    return natural_label(raw, x)


class LocalGeometry:
    def __init__(self, x, k):
        self.x = x
        self.k = k
        self.distance, self.neighbors = cKDTree(x).query(x, k=k + 1)
        delta = x[self.neighbors] - x[:, None]
        delta -= delta.mean(axis=1, keepdims=True)
        eigenvalues, vectors = np.linalg.eigh(np.einsum("nki,nkj->nij", delta, delta))
        self.frames = vectors[:, :, ::-1]
        eigenvalues = np.maximum(eigenvalues[:, ::-1], 0)
        self.variance = np.cumsum(eigenvalues, axis=1) / np.maximum(
            eigenvalues.sum(axis=1)[:, None], 1e-20)
        pitch = np.maximum(self.distance[:, 2], 1e-12)
        graph_k = min(k, 12)
        a = np.repeat(np.arange(len(x)), graph_k)
        b = self.neighbors[:, 1:graph_k + 1].ravel()
        distance = self.distance[:, 1:graph_k + 1].ravel()
        # Reciprocal distance scaling has the same units at every density.
        self.a, self.b = a, b
        self.displacement = (x[a] - x[b]) / np.maximum(distance[:, None], 1e-12)
        self.distance_cost = 0.5 * (distance / np.sqrt(pitch[a] * pitch[b]))**2

    def dimension(self, method, retained):
        if method == "PCA_spectral":
            return np.minimum(3, 1 + np.count_nonzero(self.variance < retained, axis=1))
        r = np.maximum(1, self.distance[:, 2] / np.maximum(self.distance[:, 1], 1e-12))
        means = np.mean(np.log(r)[self.neighbors], axis=1)
        return np.rint(np.clip(1 / np.maximum(means, 1e-12), 1, 3)).astype(int)

    def embedding(self, dimension, weight):
        a, b = self.a, self.b
        masks = np.arange(3)[None, :] < dimension[:, None]
        vectors = self.frames * masks[:, None, :]
        subspace = np.einsum("nai,naj->nij", vectors[a], vectors[b])
        subspace_cost = 1 - np.sum(subspace * subspace, axis=(1, 2)) / np.maximum(
            dimension[a], dimension[b])
        tangent0 = np.einsum("ni,nij->nj", self.displacement, vectors[a])
        tangent1 = np.einsum("ni,nij->nj", self.displacement, vectors[b])
        off_axis = 1 - .5*(np.square(tangent0).sum(1) + np.square(tangent1).sum(1))
        similarity = np.exp(-self.distance_cost - weight * (subspace_cost + off_axis))
        W = coo_matrix((similarity, (a, b)), shape=(len(self.x), len(self.x))).tocsr()
        W = W.maximum(W.T) + diags(np.full(len(self.x), 1e-6))
        components = connected_components(W, return_labels=False)
        degree = np.asarray(W.sum(axis=1)).ravel()
        inv = diags(1 / np.sqrt(degree))
        scaled = inv @ W @ inv
        v0 = np.random.default_rng(4899).normal(size=len(self.x))
        values, vectors = eigsh(scaled, k=min(9, len(self.x)-1), which="LA", v0=v0, tol=8e-5)
        order = np.argsort(-values)
        return values[order], vectors[:, order], components


def partition(embedding, mode):
    eigenvalues, vectors, components = embedding
    if mode == "eigengap":
        k_candidates = np.arange(max(2, min(components, 8)), 9)
        gaps = eigenvalues[k_candidates - 1] - eigenvalues[k_candidates]
        count = int(k_candidates[gaps.argmax()])
    else:
        count = int(mode)
    x = vectors[:, :count]
    x = x / np.maximum(np.linalg.norm(x, axis=1)[:, None], 1e-14)
    return KMeans(n_clusters=count, n_init=5, random_state=314).fit_predict(x)


def consensus_dimension(labels, local):
    result = np.zeros_like(labels)
    for k in np.unique(labels):
        same = labels == k
        result[same] = np.bincount(local[same], minlength=4).argmax()
    return result


def classify(method, x, config):
    if method == "HDBSCAN":
        labels, rejected = density_cluster(x, *config)
        return labels, None, rejected
    k, retained, weight, count = config
    geometry = LocalGeometry(x, k)
    local = geometry.dimension(method, retained)
    labels = partition(geometry.embedding(local, weight), count)
    return labels, consensus_dimension(labels, local), 0.


def fitting_grid(method):
    if method == "HDBSCAN":
        return list(product((8, 16, 24, 40), (4, 8, 14), ("eom", "leaf")))
    retained = (0.90, 0.96) if method == "PCA_spectral" else (None,)
    return list(product((8, 16, 24), retained, (1., 4., 8.), COUNTS))


def select(method, development):
    configs = fitting_grid(method)
    results = {conf: [] for conf in configs}
    for x, truth in development:
        if method == "HDBSCAN":
            for config in configs:
                labels, _ = density_cluster(x, *config)
                results[config].append(adjusted_rand_score(truth, labels))
            continue
        geometry, dimensions, embeddings = {}, {}, {}
        for config in configs:
            k, retained, weight, count = config
            if k not in geometry:
                geometry[k] = LocalGeometry(x, k)
            if (k, retained) not in dimensions:
                dimensions[k, retained] = geometry[k].dimension(method, retained)
            if (k, retained, weight) not in embeddings:
                embeddings[k, retained, weight] = geometry[k].embedding(dimensions[k, retained], weight)
            labels = partition(embeddings[k, retained, weight], count)
            results[config].append(adjusted_rand_score(truth, labels))
    rows = [{"method": method, "config": json.dumps(config), "development_mean_ari": mean(runs)}
            for config, runs in results.items()]
    best = max(configs, key=lambda cfg: mean(results[cfg]))
    return best, rows


def adaptive_count_check(inputs, out):
    with (out / "development_grid.csv").open(newline="") as file:
        trials = [(row, json.loads(row["config"])) for row in csv.DictReader(file)
                  if row["method"] == "PCA_spectral"]
    _, config = max((trial for trial in trials if trial[1][3] == "eigengap"),
                    key=lambda pair: float(pair[0]["development_mean_ari"]))
    rows = []
    for name, phase, _ in archive_specs(inputs):
        with np.load(inputs / f"{name}.npz", allow_pickle=False) as data:
            x, truth, dimension = data["points"], data["truth"], data["true_dimension"]
        start = perf_counter()
        labels, types, rejected = classify("PCA_spectral", x, config)
        elapsed = perf_counter() - start
        rows.append({"case": name, "phase": phase, "method": "PCA_spectral_auto",
                     "n": len(x), "seconds": elapsed, "rejected_before_assignment": rejected,
                     **score(labels, types, truth, dimension)})
        np.savez_compressed(out / f"{name}__PCA_spectral_auto.npz", labels=labels, dimension=types)
    write_csv(out / "adaptive_count.csv", rows)
    (out / "adaptive_config.json").write_text(json.dumps(config) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "external")
    parser.add_argument("--timing-waveguide", action="store_true")
    parser.add_argument("--adaptive-count-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.adaptive_count_only:
        adaptive_count_check(args.inputs, args.out)
        return
    specs = archive_specs(args.inputs)
    clouds = {}
    for name, _, _ in specs:
        with np.load(args.inputs / (name + ".npz"), allow_pickle=False) as f:
            clouds[name] = f["points"], f["truth"], f["true_dimension"]
    dev = [clouds[name][:2] for name, phase, _ in specs if phase == "development"]
    selections = {}
    grid = []
    for method in METHODS:
        best, rows = select(method, dev)
        grid.extend(rows)
        selections[method] = best
        print(method, best, round(max(row["development_mean_ari"] for row in rows), 6), flush=True)
    write_csv(args.out / "development_grid.csv", grid)
    (args.out / "configs.json").write_text(json.dumps(selections, indent=2) + "\n")

    timing = args.out / "waveguide_timing"
    if args.timing_waveguide:
        timing.mkdir(exist_ok=True)
    rows = []
    times = []
    for name, phase, seed in specs:
        x, truth, dimension = clouds[name]
        for method, config in selections.items():
            started = perf_counter()
            labels, types, rejected = classify(method, x, config)
            elapsed = perf_counter() - started
            assert np.all(labels >= 0)
            rows.append({"case": name, "phase": phase, "method": method, "n": len(x),
                         "seconds": elapsed, "rejected_before_assignment": rejected,
                         **score(labels, types, truth, dimension)})
            if types is None:
                np.savez_compressed(args.out / f"{name}__{method}.npz", labels=labels)
            else:
                np.savez_compressed(args.out / f"{name}__{method}.npz", labels=labels, dimension=types)
        if phase == "validation" and args.timing_waveguide:
            times.extend(run_case((args.inputs, timing, (name, phase, seed))))
    write_csv(args.out / "metrics.csv", rows)
    if times:
        write_csv(timing / "metrics.csv", times)


if __name__ == "__main__":
    main()
