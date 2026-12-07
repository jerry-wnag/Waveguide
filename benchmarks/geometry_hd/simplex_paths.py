"""NumPy/SciPy reproduction of the shared-face LAPD filtration for d = 1 and 2.

The optional inner radius and common intrinsic dimension are explicit. This
reproduction uses a seeded finite-neighbor knee and a sparse minimum
spanning forest to represent bottleneck connectivity.
"""

from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial.distance import cdist


def simplex_set(distance, dim, band, inner):
    n = len(distance)
    order = np.argsort(distance, axis=1, kind="stable")
    if inner is None:
        # The lower radius in the reference script excludes very short edges.
        neighbor = min(n - 2, int(np.ceil(2.5 * np.log(n))) - 2)
        inner = np.quantile(distance[np.arange(n), order[:, neighbor]], .9)
    sorted_distance = np.take_along_axis(distance, order, axis=1)
    starts = (sorted_distance <= inner).sum(axis=1)
    starts = np.minimum(starts, n - band - 1)
    near = order[np.arange(n)[:, None], starts[:, None] + np.arange(band)]
    anchors = np.arange(n)
    if dim == 1:
        sequence = np.column_stack((np.repeat(anchors, band), near.ravel()))
    elif dim == 2:
        q, r = np.array(list(combinations(range(band), 2))).T
        first, second = near[:, q], near[:, r]
        length = np.stack([distance[anchors[:, None], first],
                           distance[anchors[:, None], second], distance[first, second]])
        keep = (length.min(axis=0) > 1e-12) & (length.max(axis=0) <= 1.25 * length.min(axis=0))
        u, v = np.nonzero(keep)
        sequence = np.column_stack((anchors[u], first[u, v], second[u, v]))
    else:
        raise ValueError("this benchmark only exercises d = 1 and d = 2")
    return np.unique(np.sort(sequence, axis=1), axis=0), order, float(inner)


def face_graph(x, simplices, dim, two_sided):
    n, size = len(x), len(simplices)
    simplex_ids = np.tile(np.arange(size), dim + 1)
    face = np.concatenate([np.delete(simplices, i, axis=1) for i in range(dim + 1)])
    vertex = simplices.T.ravel()
    key = face[:, 0] if dim == 1 else n * face[:, 0] + face[:, 1]
    order = np.argsort(key, kind="stable")
    face, vertex, simplex_ids = face[order], vertex[order], simplex_ids[order]
    cuts = np.r_[0, np.flatnonzero(np.diff(key[order])) + 1, len(order)]
    vectors = x[vertex] - x[face[:, 0]]
    if dim == 2:
        direction = x[face[:, 1]] - x[face[:, 0]]
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
        vectors -= np.sum(vectors * direction, axis=1, keepdims=True) * direction
    lengths = np.linalg.norm(vectors, axis=1)
    vectors /= np.maximum(lengths[:, None], 1e-12)
    rows, cols, weights = [], [], []
    pairs = {}
    for start, stop in zip(cuts[:-1], cuts[1:]):
        if stop - start < 2:
            continue
        m = stop - start
        if m not in pairs:
            pairs[m] = np.triu_indices(m, 1)
        a, b = pairs[m]
        a, b = a + start, b + start
        cosine = np.sum(vectors[a] * vectors[b], axis=1)
        angle = np.arccos(np.clip(np.abs(cosine) if two_sided else -cosine, -1, 1))
        valid = (lengths[a] > 1e-12) & (lengths[b] > 1e-12)
        if not two_sided:
            valid &= angle < 1.001 * np.pi / 2
        if valid.any():
            sa, sb = simplex_ids[a[valid]], simplex_ids[b[valid]]
            rows.append(np.minimum(sa, sb))
            cols.append(np.maximum(sa, sb))
            weights.append(np.maximum(angle[valid], 1e-8))
    if not weights:
        return coo_matrix((size, size), dtype=float).tocsr()
    graph = coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(size, size)).tocsr()
    return graph.maximum(graph.T)


def filtration(graph):
    forest = minimum_spanning_tree(graph, overwrite=False).tocoo()
    if not forest.nnz:
        return
    for theta in np.geomspace(np.quantile(graph.data, .01), 1.00001 * graph.data.max(), 100):
        use = forest.data <= theta
        g = coo_matrix((forest.data[use], (forest.row[use], forest.col[use])), shape=graph.shape).tocsr()
        _, label = connected_components(g, directed=False)
        yield theta, label, np.bincount(label)


def two_line_knee(sample):
    x = np.arange(len(sample), dtype=float)

    def fit_prefix(t, y):
        count = np.arange(1, len(y) + 1, dtype=float)
        mean_x = t.cumsum() / count
        mean_y = y.cumsum() / count
        variance = (t * t).cumsum() / count - mean_x ** 2
        covariance = (t * y).cumsum() / count - mean_x * mean_y
        slope = np.divide(covariance, variance, out=np.zeros_like(covariance), where=variance > 0)
        return slope, mean_y - slope * mean_x

    left_slope, left_offset = fit_prefix(x, sample)
    right_slope, right_offset = [a[::-1] for a in fit_prefix(x[::-1], sample[::-1])]
    errors = [
        np.abs(left_slope[i] * x[:i + 1] + left_offset[i] - sample[:i + 1]).sum()
        + np.abs(right_slope[i] * x[i:] + right_offset[i] - sample[i:]).sum()
        for i in range(1, len(sample) - 1)
    ]
    return 1 + int(np.argmin(errors))


def denoise(simplices, graph, n, seed):
    distance = np.full(len(simplices), np.inf)
    neighbors = int(np.floor(10 * np.log(n)))
    for theta, label, size in filtration(graph):
        first = np.isinf(distance) & (size[label] >= neighbors)
        distance[first] = theta
    finite = np.sort(distance[np.isfinite(distance)])
    if len(finite) < 10:
        return np.ones(len(distance), dtype=bool), None
    candidates = finite[len(finite) // 4:]
    sample = np.sort(np.random.default_rng(seed).choice(candidates, max(3, len(finite) // 10), replace=False))
    cutoff = sample[two_line_knee(sample)] * 1.01
    for candidate in np.unique(np.r_[cutoff, np.nextafter(finite[finite >= cutoff], np.inf)]):
        keep = distance < candidate
        if np.count_nonzero(keep) >= .85 * len(finite) and len(np.unique(simplices[keep])) >= .95 * n:
            return keep, float(candidate)
    return np.isfinite(distance), float(finite[-1])


def supported_partition(graph, wanted):
    scales = list(filtration(graph))
    if not scales:
        return np.zeros(graph.shape[0], dtype=int), None
    count = np.asarray([np.count_nonzero(size >= .01 * graph.shape[0]) for _, _, size in scales])
    levels, runs = np.unique(count[count > 1], return_counts=True)
    if not len(levels):
        return np.zeros(graph.shape[0], dtype=int), None
    if wanted in levels:
        k = wanted
    elif wanted is None:
        k = levels[np.argmax(runs)]
    else:
        below = np.flatnonzero(levels < wanted)
        above = np.flatnonzero(levels > wanted)
        candidates = [*below[-1:], *above[:1]]
        k = levels[max(candidates, key=lambda j: (runs[j], -levels[j]))]
    theta, labels, sizes = scales[np.flatnonzero(count == k)[-1]]
    labels[sizes[labels] < .01 * graph.shape[0]] = -1
    return labels, float(theta)


def labels_from_simplices(simplices, groups, order):
    n = len(order)
    selected = groups >= 0
    _, group = np.unique(groups[selected], return_inverse=True)
    if not len(group):
        return np.zeros(n, dtype=int), 1.
    k = group.max() + 1
    votes = np.zeros((n, k), dtype=np.int32)
    for i in range(simplices.shape[1]):
        np.add.at(votes, (simplices[selected, i], group), 1)
    labels = votes.argmax(axis=1)
    missing = np.flatnonzero(votes.sum(axis=1) == 0)
    labels[missing] = -1
    for i in missing:
        nearest = labels[order[i, :min(n // 10, 500)]]
        known = nearest[nearest >= 0][:11]
        if len(known):
            labels[i] = np.bincount(known, minlength=k).argmax()
    for i in np.flatnonzero(labels < 0):
        nearest = labels[order[i]]
        labels[i] = nearest[nearest >= 0][0]
    return np.unique(labels, return_inverse=True)[1], len(missing) / n


def lapd(x, intrinsic_dim, *, band=25, inner=None, two_sided=False, known_k=None, seed=0):
    distance = cdist(x, x)
    np.fill_diagonal(distance, np.inf)
    simplices, order, radius = simplex_set(distance, intrinsic_dim, band, inner)
    graph = face_graph(x, simplices, intrinsic_dim, two_sided)
    good, cutoff = denoise(simplices, graph, len(x), seed)
    simplices, graph = simplices[good], graph[good][:, good]
    groups, angle = supported_partition(graph, known_k)
    label, fraction = labels_from_simplices(simplices, groups, order)
    return label, dict(simplexes_retained=len(simplices), inner_radius=radius, simplex_cutoff=cutoff,
                       angle_cut=angle, pre_reassignment_fraction=fraction)
