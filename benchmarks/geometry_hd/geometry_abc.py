"""Compare geometry-aware partitions on the ABC archive and new paired contact inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
from time import process_time

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.cluster import HDBSCAN, KMeans
from threadpoolctl import threadpool_limits

from benchmarks.abc_voxel.metrics import fit, instance_scores, intrinsic_scores, near_other_dimension, write_csv
from waveguide._engine.external import LocalGeometry, consensus_dimension, natural_label
from waveguide._engine.hard_baselines import tensor_field


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
REPO = Path(os.environ.get("WG_REPO_DIR", WORKSPACE / "waveguide_abc_publish"))
ORIGINAL = Path(os.environ.get("WG_ABC_COHORT", WORKSPACE / "abc_waveguide_eval" / "cohort"))
VOXEL = Path(os.environ.get("WG_ABC_VOXELS", WORKSPACE / "abc_waveguide_voxels" / "run_final"))
LEGACY = Path(os.environ.get("WG_ABC_ARCHIVE", WORKSPACE / "abc_waveguide_baselines" / "run" / "per_part.csv"))
CACHE = ROOT / "kernels"
CONFIG = json.loads((REPO / "benchmarks/data/v1_baselines.json").read_text())


def read_cloud(part):
    with np.load(ORIGINAL / "clouds" / f"{part}.npz", allow_pickle=False) as cloud:
        points, labels, dims = (cloud[key] for key in ("points", "truth", "true_dimension"))
    with np.load(VOXEL / "volumes" / f"{part}.npz", allow_pickle=False) as cloud:
        points[dims == 3] = cloud["grid"]
    return points, labels, dims


def geometry_weights(geometry, dims, weight):
    """The published position/tangent affinity with the original frozen weights."""
    a, b = geometry.a, geometry.b
    vectors = geometry.frames * (np.arange(3)[None, :] < dims[:, None])[:, None, :]
    overlap = np.einsum("nai,naj->nij", vectors[a], vectors[b])
    disagreement = 1 - np.square(overlap).sum(axis=(1, 2)) / np.maximum(dims[a], dims[b])
    forward = np.einsum("ni,nij->nj", geometry.displacement, vectors[a])
    backward = np.einsum("ni,nij->nj", geometry.displacement, vectors[b])
    off_axis = 1 - .5 * (np.square(forward).sum(1) + np.square(backward).sum(1))
    affinities = np.exp(-geometry.distance_cost - weight * (disagreement + off_axis))
    graph = coo_matrix((affinities, (a, b)), shape=(len(dims), len(dims))).tocsr()
    return graph.maximum(graph.T)


def affinities(x):
    for method, config_key in (("PCA", "PCA auto"), ("TWO-NN", "TWO-NN auto")):
        start = process_time()
        k, fraction, weight, _ = CONFIG[config_key]
        local = LocalGeometry(x, k)
        rank = local.dimension("PCA_spectral" if method == "PCA" else "TWO-NN_graph", fraction)
        graph = geometry_weights(local, rank, weight)
        yield method, graph, rank, process_time() - start
    start = process_time()
    k, radius, isotropic, penalty = CONFIG["TensorVoting"]
    local, eigenvalues = tensor_field(x, k, radius)
    volume = eigenvalues[:, 0] >= isotropic * np.maximum(eigenvalues[:, 2], 1e-15)
    ranks = np.where(eigenvalues[:, 1] - eigenvalues[:, 0] >= eigenvalues[:, 2] - eigenvalues[:, 1], 1, 2)
    ranks[volume] = 3
    graph = geometry_weights(local, ranks, penalty)
    yield "Tensor Voting", graph, ranks, process_time() - start


def eigensystem(graph, count):
    n = graph.shape[0]
    regular = graph + diags(np.full(n, 1e-6))
    scale = diags(1 / np.sqrt(np.asarray(regular.sum(axis=1)).ravel()))
    values, vectors = eigsh(scale @ regular @ scale, k=count, which="LA",
                            v0=np.random.default_rng(4899).normal(size=n), tol=8e-5)
    order = np.argsort(-values)
    return values[order], vectors[:, order]


def spectral_labels(vectors, count):
    embed = vectors[:, :count].copy()
    embed /= np.maximum(np.linalg.norm(embed, axis=1, keepdims=True), 1e-14)
    return KMeans(n_clusters=count, n_init=5, random_state=314).fit_predict(embed)


def wide_partition(graph):
    n = graph.shape[0]
    cap = min(n - 2, max(32, int(np.sqrt(2 * n))))
    components, group = connected_components(graph)
    if components > cap:
        return group, cap
    values, vectors = eigensystem(graph, cap + 1)
    counts = np.arange(max(2, components), cap + 1)
    count = int(counts[np.argmax(values[counts - 1] - values[counts])])
    return spectral_labels(vectors, count), cap


def graph_density(graph, x):
    """HDBSCAN on distances from the tangent-affinity graph, with automatic K."""
    components, group = connected_components(graph)
    labels = np.full(len(x), -1, dtype=int)
    distance = graph.copy()
    distance.data = np.maximum(-np.log(distance.data), 1e-9)
    offset = 0
    for i in range(components):
        ids = np.flatnonzero(group == i)
        if len(ids) < 8:
            continue
        component = distance[ids][:, ids]
        min_samples = min(6, int(np.diff(component.indptr).min()))
        raw = HDBSCAN(metric="precomputed", min_cluster_size=8, min_samples=min_samples, n_jobs=1, copy=False,
                      cluster_selection_method="eom", allow_single_cluster=True).fit_predict(component)
        kept = raw >= 0
        labels[ids[kept]] = offset + raw[kept]
        offset += int(raw.max()) + 1
    return natural_label(labels, x)


def contact_sample(part, pose, scene):
    x, _, dims = read_cloud(part)
    unit = json.loads((VOXEL / "volumes" / f"{part}.json").read_text())["normalized_grid_pitch"]
    body, skin = x[dims == 3], x[dims == 2]
    x0 = body.mean(axis=0)
    body, skin = (body - x0) / unit, (skin - x0) / unit
    axis = np.roll(np.eye(3), scene % 3, axis=0)
    n, u, v = axis
    projection = skin @ n
    line_anchor = skin[np.argmax(projection)]
    sheet_anchor = skin[np.argmin(projection)]
    t = np.linspace(0, 16., 65)
    line = line_anchor + t[:, None] * n + (.017 * t ** 2)[:, None] * u
    if scene % 2:
        line += (.06 * t * np.sin(t / 5))[:, None] * v
    i, j = np.meshgrid(np.arange(17) * .61, (np.arange(15) - 7) * .61, indexing="ij")
    t2, w = i.ravel(), j.ravel()
    sheet = sheet_anchor - t2[:, None] * n + w[:, None] * u + (.025 * w ** 2)[:, None] * v
    if pose == "gap":
        line += 4.0 * n
        sheet -= 4.0 * n
    near_line = np.r_[t <= 2.5, np.zeros(len(sheet) + len(body), dtype=bool)]
    coordinates = np.vstack([line, sheet, body])
    d = np.repeat([1, 2, 3], [len(line), len(sheet), len(body)])
    rng = np.random.default_rng(141007 + scene)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    order = rng.permutation(len(d))
    return (coordinates @ rotation)[order], d[order] - 1, d[order], near_line[order]


def score(truth, dims, labels, ranks, near, near_line):
    row = instance_scores(truth, dims, labels)
    if ranks is not None:
        row.update(intrinsic_scores(dims, ranks, near))
    if near_line is not None:
        ids, inverse = np.unique(labels, return_inverse=True)
        counts = np.bincount(3 * inverse + dims - 1, minlength=3 * len(ids)).reshape(-1, 3)
        major = counts.argmax(axis=1) + 1
        row["line_near_in_solid_cluster"] = float(np.mean(major[inverse[near_line]] == 3))
    return row


def evaluate(task):
    suite, part, pose, scene, output = task
    key = f"{part}_{pose}"
    path = output / "details" / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    if suite == "abc":
        x, truth, dims = read_cloud(part)
        near_line = None
    else:
        x, truth, dims, near_line = contact_sample(part, pose, scene)
    near = near_other_dimension(x, dims)
    context = {"id": part, "pose": pose, "n": len(x), "seed": 73019 + int(part)}
    scores, predictions = [], {}
    for method, graph, local_rank, graph_cpu in affinities(x):
        start = process_time()
        if suite == "contacts_known_k":
            _, vectors = eigensystem(graph, 3)
            labels = spectral_labels(vectors, 3)
            name, prior = f"{method} spectral (K=3)", dict(given_k=3)
        else:
            labels, cap = wide_partition(graph)
            name, prior = f"{method} spectral wide", dict(k_search_upper=cap)
        cpu = process_time() - start + graph_cpu
        ranks = consensus_dimension(labels, local_rank)
        scores.append(dict(context, method=name, cpu_seconds=cpu, time_scope="full fit",
                           **prior, **score(truth, dims, labels, ranks, near, near_line)))
        predictions[f"{name} labels"] = labels
        predictions[f"{name} dimensions"] = ranks
        if method == "PCA" and suite != "contacts_known_k":
            start = process_time()
            labels, fraction = graph_density(graph, x)
            cpu = process_time() - start + graph_cpu
            name = "PCA tangent graph + HDBSCAN"
            ranks = consensus_dimension(labels, local_rank)
            scores.append(dict(context, method=name, cpu_seconds=cpu, time_scope="full fit",
                               pre_reassignment_fraction=fraction, **score(truth, dims, labels, ranks, near, near_line)))
            predictions[f"{name} labels"] = labels
            predictions[f"{name} dimensions"] = ranks
    if suite == "contacts":
        for method in ("Waveguide V1", "HDBSCAN", "SMCE-local", "PCA spectral auto", "Tensor Voting"):
            start = process_time()
            labels, ranks, _ = fit(method, x, CACHE, context["seed"], CONFIG)
            cpu = process_time() - start
            scores.append(dict(context, method=method, cpu_seconds=cpu, time_scope="full fit",
                               **score(truth, dims, labels, ranks, near, near_line)))
            predictions[f"{method} labels"] = labels
            if ranks is not None:
                predictions[f"{method} dimensions"] = ranks
    np.savez_compressed(output / "details" / f"{key}.npz", points=x, truth=truth, dims=dims, **predictions)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(scores, allow_nan=False) + "\n")
    temporary.replace(path)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["abc", "contacts", "contacts_known_k"])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    output = ROOT / "results" / args.suite
    (output / "details").mkdir(parents=True, exist_ok=True)
    with LEGACY.open() as stream:
        previous = [row for row in csv.DictReader(stream) if row["sampler"] == "grid"]
    all_parts = sorted({row["id"] for row in previous})
    if args.suite == "abc":
        tasks = [(args.suite, part, "grid", i, output) for i, part in enumerate(all_parts)]
    else:
        selected = [all_parts[i] for i in range(2, len(all_parts), 5)]
        tasks = [(args.suite, part, pose, i, output)
                 for i, part in enumerate(selected) for pose in ("contact", "gap")]
        if args.suite == "contacts":
            # Warm native extensions before concurrent full fits.
            x, _, _ = read_cloud(selected[0])
            with threadpool_limits(limits=1):
                fit("Waveguide V1", x[:160], CACHE, 73019, CONFIG)
    if args.limit:
        tasks = tasks[:args.limit]
    rows = []
    with threadpool_limits(limits=1), ProcessPoolExecutor(args.workers) as pool:
        pending = {pool.submit(evaluate, t): t for t in tasks}
        for i, future in enumerate(as_completed(pending), 1):
            rows.extend(future.result())
            print(f"{args.suite} {i}/{len(tasks)} {pending[future][1:3]}", flush=True)
    rows.sort(key=lambda r: (r["id"], r["pose"], r["method"]))
    write_csv(output / "scores.csv", rows)
    if args.suite == "abc":
        selected = {task[1] for task in tasks}
        write_csv(output / "archived_grid.csv", [r for r in previous if r["id"] in selected])


if __name__ == "__main__":
    main()
