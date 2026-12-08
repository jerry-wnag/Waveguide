"""Repeat the paper's standalone coarse-proxy scaling experiment."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from waveguide._engine.evaluate import score, write_csv
from waveguide._engine.native import compile_kernel
from waveguide._engine.scalability import replica, resolution
from waveguide._engine.solid import compile_geometry
from waveguide._engine.verify import fit


PITCHES = (1.25, 1.75)


def representatives(points, pitch):
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Expected a positive, finite physical voxel pitch")
    field = np.floor((points - points.min(axis=0)) / pitch).astype(np.int64)
    _, assignment, count = np.unique(field, axis=0, return_inverse=True, return_counts=True)
    barycenter = np.column_stack([
        np.bincount(assignment, points[:, axis]) / count for axis in range(3)
    ])
    distance = np.sum(np.square(points - barycenter[assignment]), axis=1)
    order = np.lexsort((distance, assignment))
    first = np.r_[True, assignment[order[:-1]] != assignment[order[1:]]]
    indices = order[first]
    return points[indices], assignment


def refine_proxy(points, proxy, assignment, labels, dimension, pitch):
    """Use fine point positions to resolve competing nearby labels of the same dimension."""
    original = labels[assignment]
    if len(proxy) < 5:
        return original, dimension[assignment]
    tree = cKDTree(proxy)
    distance, candidates = tree.query(points, k=5)
    owner_dim = dimension[assignment]
    candidates_dim = dimension[candidates]
    candidate_labels = labels[candidates]
    good = (candidates_dim == owner_dim[:, None]) & (distance <= 1.6 * pitch)
    weight = np.where(good, np.reciprocal(np.square(distance + .25 * pitch)), 0.)
    pair = candidate_labels[:, :, None] == candidate_labels[:, None, :]
    support = (pair * good[:, None, :]).sum(axis=2)
    votes = (pair * weight[:, None, :]).sum(axis=2)
    chosen = np.argmax(votes, axis=1)
    ii = np.arange(len(points))
    present = (weight * (candidate_labels == original[:, None])).sum(axis=1)
    change = (support[ii, chosen] >= 3) & (votes[ii, chosen] > 1.35 * present)
    predicted = np.where(change, candidate_labels[ii, chosen], original)
    return predicted, owner_dim


def object_errors(labels, truth):
    """Co-cluster error rates with unordered same-object/cross-object denominators."""
    _, k = np.unique(truth, return_inverse=True)
    _, c = np.unique(labels, return_inverse=True)
    pairs, sizes = np.unique(np.column_stack((k, c)), axis=0, return_counts=True)
    true_sizes = np.bincount(k)
    pred_sizes = np.bincount(c)
    same = int(sizes @ (sizes - 1))
    possible = int(true_sizes @ (true_sizes - 1))
    total = len(k) * (len(k) - 1)
    false = int(pred_sizes @ (pred_sizes - 1)) - same
    return {
        "cross_object_pair_rate": false / (total - possible) if total > possible else 0.,
        "within_object_split_rate": (possible - same) / possible if possible else 0.,
    }


def scaled(out, group, n, seed):
    cloud, truth, d = (replica if group == "replicas" else resolution)(n, seed)
    _, _, frozen, seconds, _ = fit("v1_indexed", cloud, seed, out)
    context = {"group": group, "points": n, "seed": seed}
    rows = [{**context, "method": "v1", "pitch": None, "proxy_points": n,
             "seconds": seconds, **score(frozen.labels, frozen.dimensions, truth, d),
             **object_errors(frozen.labels, truth)}]
    for pitch in PITCHES:
        start = perf_counter()
        proxy, lookup = representatives(cloud, pitch)
        _, _, result, _, _ = fit("v1_indexed", proxy, seed, out)
        direct, dims = result.labels[lookup], result.dimensions[lookup]
        prediction_sec = perf_counter() - start
        refined, refined_dims = refine_proxy(cloud, proxy, lookup, result.labels, result.dimensions, pitch)
        refined_sec = perf_counter() - start
        for mode, labels, types, sec in (("proxy", direct, dims, prediction_sec),
                                        ("proxy_refine", refined, refined_dims, refined_sec)):
            rows.append({**context, "method": mode, "pitch": pitch, "proxy_points": len(proxy),
                         "seconds": sec, **score(labels, types, truth, d),
                         **object_errors(labels, truth)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Run the first archived case only")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    compile_kernel(out / "trace.so")
    compile_geometry(out / "geometry.so")
    trials = [(group, n, seed)
              for group, sizes in (("density", (2_000, 10_000, 50_000, 100_000)),
                                   ("replicas", (50_000, 100_000)))
              for n, seed in product(sizes, (90181, 90291))]
    if args.smoke:
        trials = trials[:1]
    rows = []
    with threadpool_limits(limits=1):
        for group, n, seed in trials:
            rows.extend(scaled(out, group, n, seed))
            print(group, n, seed, flush=True)
    write_csv(out / "scale.csv", rows)


if __name__ == "__main__":
    main()
