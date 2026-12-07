"""Merge witnessed same-dimension channels and optionally fill rejected points."""
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist


class PrincipalAngleMerger:
    """The core supplies edges tested in principal frames and their chord midpoint."""

    def merge(self, channels, index):
        rank = channels.dimensions
        if channels.native_labels is not None:
            return channels.native_labels.copy(), rank.copy()
        _, components = connected_components(channels.witnessed)
        count = np.bincount(components)
        base = count >= np.maximum(7, 2 * np.bincount(components, weights=rank) / count)
        if not base.any():
            base[count.argmax()] = True
        assigned = base[components]
        labels, dimensions = components.copy(), rank.copy()
        known = np.flatnonzero(assigned)
        x = index.points
        frames = channels.frames
        missing = np.flatnonzero(~assigned)
        for start in range(0, len(missing), 192):
            query = missing[start:start + 192]
            distances = cdist(x[query], x[known])
            k = min(16, len(known))
            subset = known[np.argpartition(distances, k - 1, axis=1)[:, :k]]
            deltas = x[query, None] - x[subset]
            axes = np.arange(frames.shape[-1]) < rank[subset, None]
            tangency = np.einsum("nmd,nmdk->nmk", deltas, frames[subset]) * axes
            d2 = (deltas ** 2).sum(2)
            normal = np.sqrt(np.maximum(0., d2 - (tangency ** 2).sum(2)))
            error = np.sqrt(d2) + 1.18 * normal
            host = subset[np.arange(len(query)), np.argmin(np.round(error, 12), axis=1)]
            labels[query], dimensions[query] = labels[host], dimensions[host]
        return np.unique(labels, return_inverse=True)[1], dimensions

    def assign(self, points, seed_ids, labels, dimensions, *, force=False):
        n = len(points)
        result = np.full(n, -1, dtype=int)
        types = np.zeros(n, dtype=int)
        result[seed_ids], types[seed_ids] = labels, dimensions
        if force:
            if not len(seed_ids):
                result[:] = 0
                return result, types
            missing = np.flatnonzero(result == -1)
            for start in range(0, len(missing), 192):
                rows = missing[start:start + 192]
                nearest = seed_ids[cdist(points[rows], points[seed_ids]).argmin(axis=1)]
                result[rows], types[rows] = result[nearest], types[nearest]
        return result, types
