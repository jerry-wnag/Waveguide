"""Ambient-dimension-independent search, transport, and local certificates."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.neighbors import BallTree


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-15)


class Neighborhood:
    def __init__(self, points, k=48, backend="auto"):
        self.points = np.ascontiguousarray(points, dtype=float)
        if (self.points.ndim != 2 or len(self.points) < 3 or self.points.shape[1] < 1
                or not np.isfinite(self.points).all() or k < 2):
            raise ValueError("Expected at least three finite, equal-length vectors")
        self.k = min(k, len(points) - 1)
        if backend == "auto":
            backend = ("tree" if self.points.shape[1] <= 12 else
                       "block" if len(points) <= 20_000 else "balltree")
        self.backend = backend
        if self.backend not in ("tree", "block", "balltree"):
            raise ValueError("Expected tree, block, balltree, or auto")
        self.tree = cKDTree(self.points) if self.backend == "tree" else None
        self.ball = BallTree(self.points) if self.backend == "balltree" else None
        self.distance, self.neighbors = self._knn()
        pitch = self.distance[:, min(2, self.k - 1)]
        pitch = np.maximum(pitch, np.median(pitch[pitch > 0]) * 1e-7 if (pitch > 0).any() else 1.)
        self.pitch = np.median(np.column_stack((pitch, pitch[self.neighbors[:, :3]])), axis=1)
        if self.k >= 8:
            small = self.distance[:, :8] <= .23 * self.distance[:, [7]]
            outer = np.where(~small, self.distance[:, :8], np.inf).min(axis=1)
            inner = np.where(small, self.distance[:, :8], 0.).max(axis=1)
            packets = (small.sum(axis=1) >= 2) & np.isfinite(outer) & (outer >= 4. * inner)
            packets &= self.pitch < .40 * outer
            self.pitch = np.where(packets, outer, self.pitch)

    def _knn(self):
        x, k = self.points, self.k
        n = len(x)
        if self.tree is not None or self.ball is not None:
            tree = self.tree if self.tree is not None else self.ball
            d, ids = tree.query(x, k=k + 1)
            # The query row is excluded explicitly, including coincident points.
            keep = np.arange(n)[:, None] != ids
            taken = np.argsort(~keep, axis=1, kind="stable")[:, :k]
            return (np.take_along_axis(d, taken, axis=1),
                    np.take_along_axis(ids, taken, axis=1))
        x = x - x.mean(axis=0)
        weight = np.einsum("ij,ij->i", x, x)
        tie_unit = max(weight.max(), 1e-25) * 2e-12
        neighbors = np.empty((n, k), dtype=int)
        distances = np.empty((n, k))
        tie_rank = np.arange(n) / n / 2
        block = max(8, min(384, 1400000 // n))
        for start in range(0, n, block):
            rows = np.arange(start, min(start + block, n))
            d2 = weight[rows, None] + weight[None, :] - 2. * (x[rows] @ x.T)
            key = np.rint(d2 / tie_unit) + tie_rank
            key[np.arange(len(rows)), rows] = np.inf
            sub = np.argpartition(key, k - 1, axis=1)[:, :k]
            ordered = np.argsort(np.take_along_axis(key, sub, axis=1), axis=1, kind="stable")
            ids = np.take_along_axis(sub, ordered, axis=1)
            neighbors[rows] = ids
            distances[rows] = np.linalg.norm(x[ids] - x[rows, None], axis=2)
        return distances, neighbors

    def local(self, seed, radius):
        if self.distance[seed, -1] > radius:
            ids = self.neighbors[seed, self.distance[seed] <= radius]
            return self.points[np.r_[seed, ids]]
        center = self.points[seed]
        if self.tree is not None:
            return self.points[self.tree.query_ball_point(center, radius)]
        if self.ball is not None:
            return self.points[self.ball.query_radius(center[None], r=radius)[0]]
        return self.points[np.linalg.norm(self.points - center, axis=1) <= radius]

    def knn(self, k):
        if not 1 <= k <= self.k:
            raise ValueError("Requested more neighbors than the index stores")
        return self.distance[:, :k], self.neighbors[:, :k]


def local_chart(index, neighbors, max_rank, noise_threshold=.115):
    count = min(neighbors, index.k)
    x = index.points
    rank_limit = min(max_rank, x.shape[1], count)
    directions = np.empty((len(x), x.shape[1], rank_limit))
    dimensions = np.empty(len(x), dtype=int)
    spectrum = np.zeros((len(x), min(count, x.shape[1])))
    for start in range(0, len(x), 192):
        take = slice(start, start + 192)
        local = x[index.neighbors[take, :count]] - x[take, None]
        frame = np.concatenate((local, np.zeros_like(local[:, :1])), axis=1)
        frame -= frame.mean(axis=1, keepdims=True)
        _, singular, basis = np.linalg.svd(frame, full_matrices=False)
        power = singular[:, :spectrum.shape[1]] ** 2
        spectrum[take] = power
        directions[take] = basis[:, :rank_limit].transpose(0, 2, 1)
        energy = power[:, :rank_limit]
        relative = energy >= noise_threshold * np.maximum(energy[:, :1], 1e-16)
        dimensions[take] = np.maximum(1, relative.sum(axis=1))
    return directions, dimensions, spectrum


def angular_fps(vectors, count, start=0):
    if not len(vectors) or count <= 0:
        return np.empty(0, dtype=int)
    direction = unit(vectors)
    selected = [int(start)]
    best = np.full(len(direction), -1.)
    for _ in range(1, min(count, len(vectors))):
        best = np.maximum(best, np.round(direction @ direction[selected[-1]], 12))
        best[selected] = np.inf
        candidate = int(np.argmin(best))
        if best[candidate] >= np.cos(np.deg2rad(5.)):
            break
        selected.append(candidate)
    return np.asarray(selected)


def transport(frames, previous, following):
    """Apply the proper shortest rotation to every column without forming a D by D matrix."""
    cosine = np.clip(np.einsum("nd,nd->n", previous, following), -1., 1.)
    side = following - cosine[:, None] * previous
    sine = np.linalg.norm(side, axis=1)
    axes = side / np.maximum(sine[:, None], 1e-15)
    opposite = (sine < 1e-12) & (cosine < 0)
    if opposite.any():
        a = previous[opposite]
        e = np.eye(a.shape[1])[np.abs(a).argmin(axis=1)]
        axes[opposite] = unit(e - np.einsum("nd,nd->n", a, e)[:, None] * a)
    ca = np.einsum("nd,ndk->nk", previous, frames)
    cb = np.einsum("nd,ndk->nk", axes, frames)
    return (frames + previous[:, :, None] * ((cosine[:, None] - 1.) * ca - sine[:, None] * cb)[:, None]
            + axes[:, :, None] * (sine[:, None] * ca + (cosine[:, None] - 1.) * cb)[:, None])


def certify_edges(points, origin, endpoints, epsilon, cache=None, support=None):
    """A spatial query and the endpoint graph at a single physical radius."""
    evidence = points if cache is None else cache

    def near(q):
        if not len(q):
            return np.empty(0, dtype=bool)
        if support is not None:
            return support(q, evidence, epsilon)
        return np.min(cdist(q, evidence, metric="sqeuclidean"), axis=1) <= epsilon ** 2

    a, b = np.triu_indices(len(endpoints), 1)
    direction = unit(endpoints)
    cosine = np.einsum("ij,ij->i", direction[a], direction[b])
    use = (cosine <= np.cos(np.deg2rad(26.))) & (cosine >= np.cos(np.deg2rad(120.)))
    a, b = a[use], b[use]
    t = np.asarray([.25, .5, .75])[None, :, None]
    targets = (1. - t) * endpoints[a, None] + t * endpoints[b, None]
    live = near(origin + targets.reshape(-1, points.shape[1])).reshape(-1, 3).all(axis=1)
    graph = np.zeros((len(endpoints), len(endpoints)), dtype=bool)
    graph[a[live], b[live]] = graph[b[live], a[live]] = True
    return graph, near


def bounded_cliques(adjacency, limit=112):
    """Bounded maximal-clique enumeration. Intersection vertices can belong to multiple cliques."""
    neighbors = [sum(1 << int(j) for j in np.flatnonzero(row)) for row in adjacency]
    out = []

    def walk(prefix, free, taken):
        if len(out) >= limit:
            return
        if not (free or taken):
            if len(prefix) >= 2:
                out.append(prefix)
            return
        whole = free | taken
        pivot = -1
        degree = -1
        while whole:
            bit = whole & -whole
            at = bit.bit_length() - 1
            count = (neighbors[at] & free).bit_count()
            if count > degree:
                degree, pivot = count, at
            whole ^= bit
        todo = free & ~neighbors[pivot]
        while todo and len(out) < limit:
            bit = todo & -todo
            index = bit.bit_length() - 1
            walk((*prefix, index), free & neighbors[index], taken & neighbors[index])
            free ^= bit
            taken |= bit
            todo ^= bit

    walk((), (1 << len(adjacency)) - 1, 0)
    return sorted(out, key=lambda p: (-len(p), p))


@dataclass
class Certificate:
    dimension: int
    basis: np.ndarray
    members: np.ndarray
    radius: float
    volume: float
    inradius: float


def _simplex_geometry(q):
    basis, R = np.linalg.qr(q, mode="reduced")
    dual = solve_triangular(R, np.eye(R.shape[0]))
    # Gradients of the barycentric coordinates, including the coordinate of the origin.
    reciprocal_height = np.r_[np.linalg.norm(dual, axis=1), np.linalg.norm(dual.sum(axis=0))]
    radius = 1. / reciprocal_height.sum()
    return basis, q @ (radius * reciprocal_height[:-1]), radius


def _stencil(rank):
    axes = np.eye(rank)
    corner = np.asarray(list(product((-1., 1.), repeat=rank)), dtype=float) / np.sqrt(rank)
    return np.vstack((axes, -axes, corner))


def certify_cliques(points, origin, endpoints, radius, epsilon, max_rank, *, cache=None,
                    test_inball=True, support=None):
    graph, near = certify_edges(points, origin, endpoints, epsilon, cache=cache, support=support)
    outputs = []
    directions = unit(endpoints)
    trial_count = 0
    memo = set()
    for group in bounded_cliques(graph):
        ids = np.asarray(group)
        v = directions[ids]
        _, _, order = qr(v.T, pivoting=True, mode="economic")
        # The volume pivot is the default. A few prefix pivots sample different sectors.
        orderings = [order] + [np.r_[i, order[order != i]] for i in order[1:min(4, len(order))]]
        certified = None
        for k in range(min(len(group), max_rank, v.shape[1]), 1, -1):
            for index in orderings:
                members = ids[index[:k]]
                key = tuple(sorted(members.tolist()))
                if key in memo:
                    continue
                memo.add(key)
                u = directions[members].T
                singular = np.linalg.svd(u, compute_uv=False)
                vol = float(np.prod(singular))
                if singular[-1] < .43 or vol < .65 ** (k - 1):
                    continue
                q = endpoints[members].T
                center_direction = unit(q.sum(axis=1))
                if np.linalg.norm(center_direction) < .5:
                    continue
                radial = radius * np.asarray([.50, .75, 1.])[:, None] * center_direction
                interior = (q.sum(axis=1) / (k + 1))[None]
                sample = np.vstack((radial, interior))
                trial_count += 1
                if not near(origin + sample).all():
                    continue
                frame, incenter, inradius = _simplex_geometry(q)
                if test_inball and k >= 3:
                    if inradius < 1.04 * epsilon:
                        continue
                    boundary = incenter + (.91 * inradius) * (_stencil(k) @ frame.T)
                    if not near(origin + boundary).all():
                        continue
                certified = Certificate(k, frame, ids, radius, vol, inradius)
                break
            if certified is not None:
                break
        if certified is None:
            continue
        same = [c for c in outputs if c.dimension == certified.dimension]
        if not any(np.linalg.svd(c.basis.T @ certified.basis, compute_uv=False)[-1] >= .88
                   for c in same):
            outputs.append(certified)
    return outputs, {"edges": int(graph.sum() // 2), "simplex_trials": trial_count}
