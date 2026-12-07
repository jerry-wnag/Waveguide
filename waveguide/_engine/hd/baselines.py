"""Matched spectral, sparse self-expression and density baselines."""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree
from sklearn.cluster import HDBSCAN, KMeans

from .geometry import Neighborhood, local_chart, unit


def spectral(affinity, true_k=None, max_k=12):
    weights = affinity.maximum(affinity.T).tocsr()
    n = weights.shape[0]
    if true_k == 1 or n < 3:
        return np.zeros(n, dtype=int)
    components, labels = connected_components(weights)
    if components > max_k and true_k is None:
        return labels
    degree = np.asarray(weights.sum(axis=1)).ravel()
    normalizer = diags(1. / np.sqrt(np.maximum(degree, 1.e-15)))
    normalized = normalizer @ weights @ normalizer
    count = min(n - 1, max(max_k + 1, 1 if true_k is None else true_k + 1))
    evals, vectors = eigsh(normalized, k=count, which="LA", tol=5e-6,
                           v0=np.random.default_rng(2207).normal(size=n),
                           maxiter=max(n * 8, 2000))
    order = np.argsort(-evals)
    values, vectors = evals[order], vectors[:, order]
    if true_k is None:
        candidates = np.arange(max(2, components), len(values))
        if not len(candidates):
            return labels
        true_k = int(candidates[np.argmax(values[candidates - 1] - values[candidates])])
    return KMeans(n_clusters=true_k, n_init=8, random_state=37031).fit_predict(
        unit(vectors[:, :true_k])
    )


def vertex_modes(labels, dimensions):
    output = dimensions.copy()
    for i in np.unique(labels):
        mask = labels == i
        output[mask] = np.bincount(dimensions[mask]).argmax()
    return output


def local_pca(index, neighbors, retention, tangent_weight, max_rank=5):
    frame, _, power = local_chart(index, neighbors, max_rank)
    fraction = np.cumsum(power, axis=1) / np.maximum(power.sum(axis=1, keepdims=True), 1e-20)
    d = np.clip(1 + (fraction < retention).sum(axis=1), 1, frame.shape[2])
    frame *= (np.arange(frame.shape[2])[None, :] < d[:, None])[:, None]
    k = min(12, index.k)
    x = index.points
    a = np.repeat(np.arange(len(x)), k)
    b = index.neighbors[:, :k].ravel()
    step = x[b] - x[a]
    length = np.linalg.norm(step, axis=1)
    direction = unit(step)
    overlap = frame[a].transpose(0, 2, 1) @ frame[b]
    loss = 1 - np.square(overlap).sum(axis=(1, 2)) / np.maximum(d[a], d[b])
    p = np.square(np.einsum("nd,ndk->nk", direction, frame[a])).sum(1)
    q = np.square(np.einsum("nd,ndk->nk", direction, frame[b])).sum(1)
    off = 1. - .5 * (p + q)
    smooth = np.exp(-.5 * length ** 2 / (index.pitch[a] * index.pitch[b])
                    - tangent_weight * (loss + off))
    return coo_matrix((smooth, (a, b)), shape=(len(x), len(x))).tocsr(), d


def sparse_affinity(index, *, k, regularization, manifold, iterations=260):
    """Affine L1 self-expression with a nearest-candidate dictionary."""
    x = index.points
    k = min(k, index.k)
    near = index.neighbors[:, :k]
    distances = index.distance[:, :k]
    difference = x[near] - x[:, None]
    if manifold:
        u = difference / np.maximum(distances[:, :, None], 1e-12)
        penalty = regularization * distances / np.maximum(distances.sum(1, keepdims=True), 1e-12)
    else:
        scale = np.median(index.pitch)
        u = difference / max(scale, 1e-12)
        penalty = regularization
    rho = .7
    inverse = np.linalg.inv(u @ u.transpose(0, 2, 1) + rho * np.eye(k))
    one = np.ones(k)
    guide = inverse @ one
    guide /= guide.sum(axis=1, keepdims=True)
    z = np.full((len(x), k), 1. / k)
    dual = np.zeros_like(z)
    for i in range(iterations):
        mix = (inverse @ (rho * (z - dual))[:, :, None])[:, :, 0]
        coefficient = mix + (1. - mix.sum(axis=1, keepdims=True)) * guide
        prior = z
        signal = coefficient + dual
        z = np.sign(signal) * np.maximum(np.abs(signal) - penalty / rho, 0.)
        dual += coefficient - z
        if (i + 1) % 20 == 0 and max(np.abs(z - prior).max(), np.abs(coefficient - z).max()) < 1e-4:
            break
    weights = np.abs(coefficient)
    if manifold:
        weights /= np.maximum(distances, 1e-12)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    weights[weights < .003 * weights.max(axis=1, keepdims=True)] = 0.
    a = np.repeat(np.arange(len(x)), k)
    affinity = coo_matrix((weights.ravel(), (a, near.ravel())), shape=(len(x), len(x))).tocsr()
    affinity.eliminate_zeros()
    dim = None
    if manifold:
        act = np.abs(coefficient)
        dim = np.clip((act >= .12 * act.max(axis=1, keepdims=True)).sum(axis=1) - 1, 1, 5)
    return affinity, dim


def lrr_l2(index, alpha=1.):
    """Nuclear-norm self-expression with squared reconstruction error."""
    x = index.points
    center = x - x.mean(axis=0)
    scale = np.median(np.linalg.norm(center, axis=1))
    u, singular, _ = np.linalg.svd(center / max(scale, 1e-12), full_matrices=False)
    shrink = np.maximum(0., 1 - alpha / np.maximum(singular ** 2, 1e-16))
    coef = (u * shrink) @ u.T
    weights = np.abs(coef)
    np.fill_diagonal(weights, 0.)
    weights[weights < 1e-3 * weights.max(axis=1, keepdims=True)] = 0.
    return coo_matrix(weights).tocsr()


def hdbscan(points, size, min_samples):
    raw = HDBSCAN(min_cluster_size=size, min_samples=min_samples, n_jobs=1, copy=False).fit_predict(points)
    labels = raw.copy()
    found = raw >= 0
    if not found.any():
        labels[:] = 0
    elif not found.all():
        near = cKDTree(points[found]).query(points[~found])[1]
        labels[~found] = raw[found][near]
    return np.unique(labels, return_inverse=True)[1], float((~found).mean())
