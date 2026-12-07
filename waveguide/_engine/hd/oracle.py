"""Log local distance and corroborated forward support for a discrete point cloud."""
import numpy as np
from scipy.spatial.distance import cdist

from .protocols import Capture


class RobustDistanceOracle:
    def __init__(self, *, reject=True, centroids=True, cutoff_ratio=2.10, min_support=1):
        if cutoff_ratio <= 1. or min_support < 1:
            raise ValueError("Expected cutoff_ratio > 1 and at least one forward witness")
        self.reject = reject
        self.centroids = centroids
        self.cutoff_ratio = cutoff_ratio
        self.min_support = min_support
        self.stats = {}

    def seed_mask(self, index):
        n = len(index.points)
        core = np.ones(n, dtype=bool)
        self.stats = {"rough_reject": 0, "rescued_by_support": 0, "rejected": 0}
        if not self.reject or n < 16:
            return core
        distance, ids = index.knn(min(18, index.k))
        eighth = np.maximum(distance[:, min(7, index.k - 1)], 1e-14)
        log_distance = np.log(eighth)
        low, dense, upper = np.quantile(log_distance, [.15, .25, .43])
        cutoff = dense + max(np.log(self.cutoff_ratio), 2.75 * (upper - low))
        core = log_distance <= cutoff
        maybe = np.flatnonzero(~core)
        self.stats["rough_reject"] = len(maybe)
        self.stats["log_radius_cutoff"] = float(cutoff)
        if len(maybe) <= .04 * n:
            # In the absence of a sizeable separate distance tail, a large
            # eighth-neighbor radius alone is weak evidence of isolation.
            isolated = distance[maybe, 0] > .78 * np.exp(cutoff)
            core[maybe[~isolated]] = True
            maybe = maybe[isolated]
            self.stats["rescued_by_support"] += int((~isolated).sum())
        if not len(maybe):
            return core
        # A sparse filament can be above the density cutoff. Rescue it only
        # where a narrow axis has several close, ordered support observations.
        x = index.points
        local = x[ids[maybe, :12]] - x[maybe, None]
        _, singular, tangent = np.linalg.svd(local, full_matrices=False)
        rank_one = (singular[:, 1] <= .33 * singular[:, 0]
                    if tangent.shape[1] > 1 else np.ones(len(maybe), dtype=bool))
        axial = np.einsum("nkd,nd->nk", local, tangent[:, 0])
        residual = np.sqrt(np.maximum(0., (local ** 2).sum(axis=2) - axial ** 2))
        h = index.pitch[maybe, None]
        close = residual <= .35 * h
        close &= np.abs(axial) <= 3.4 * h
        close &= (np.abs(axial) >= .32 * h)
        positive = (close & (axial > 0))
        negative = (close & (axial < 0))
        both = (positive.sum(axis=1) >= 2) & (negative.sum(axis=1) >= 2)
        # At an open end a long one-sided ray may still be supported.
        one_side = ((positive.sum(axis=1) >= 4) | (negative.sum(axis=1) >= 4))
        links = ids[maybe, :12]
        # A distant point can see a whole compact foreground patch in one
        # narrow cone. The first step must also be local at the reached end.
        linked = (close & core[links]
                  & (distance[maybe, :12] <= 1.8 * index.pitch[links])).any(axis=1)
        take = rank_one & (both | one_side) & (linked | (eighth[maybe] <= 1.6 * np.exp(cutoff)))
        # Alternatives to PCA let a narrow run survive a few off-axis neighbors.
        successors = {}
        for start in range(0, len(maybe), 192):
            t = slice(start, start + 192)
            sample = local[t]
            direction = sample / np.maximum(np.linalg.norm(sample, axis=2)[:, :, None], 1e-15)
            projection = direction @ sample.transpose(0, 2, 1)
            squared = np.square(sample).sum(axis=2)
            orthogonal = np.sqrt(np.maximum(0., squared[:, None] - projection ** 2))
            stride = h[t, :, None]
            witness = (orthogonal <= .26 * stride) & (np.abs(projection) <= 3.6 * stride)
            witness &= np.abs(projection) >= .33 * stride
            forward = witness & (projection > 0)
            reverse = witness & (projection < 0)
            supported = (forward.sum(axis=2) >= 2) & (reverse.sum(axis=2) >= 2)
            supported &= (forward | reverse).sum(axis=2) >= 5
            take[t] |= supported.any(axis=1) & (eighth[maybe[t]] <= 1.45 * np.exp(cutoff))
            if sample.shape[1] >= 4:
                # Four observations along an axis must have successive spacing.
                # A remote, tightly packed foreground patch has a long first
                # interval followed by short ones and fails this check.
                ahead = np.where(forward, projection, np.inf)
                nearest = np.argsort(ahead, axis=2, kind="stable")[:, :, :4]
                span = np.take_along_axis(ahead, nearest, axis=2)
                finite = np.isfinite(span[:, :, -1])
                intervals = np.diff(np.pad(np.where(finite[:, :, None], span, 0.),
                                           ((0, 0), (0, 0), (1, 0))), axis=2)
                stride = np.median(intervals, axis=2)
                regular = finite & (intervals.max(axis=2) <= 1.65 * stride)
                regular &= intervals.min(axis=2) >= .45 * stride
                rows, angles = np.nonzero(regular)
                for row, predecessor in zip(rows, links[t][rows, nearest[rows, angles, 0]]):
                    successors.setdefault(predecessor, set()).add(maybe[start + row])
        core[maybe[take]] = True
        queue = [p for p in successors if core[p]]
        rescued = int(take.sum())
        while queue:
            for point in successors.get(queue.pop(), ()):
                if not core[point]:
                    core[point] = True
                    rescued += 1
                    queue.append(point)
        self.stats["rescued_by_support"] += rescued
        self.stats["rejected"] = int((~core).sum())
        return core

    def advance(self, request):
        best = np.argmin(np.where(request.valid, request.cost, np.inf), axis=1)
        rows = np.arange(len(best))
        follows = request.valid.sum(axis=1) >= self.min_support
        winner = request.candidates[rows, best].copy()
        cost = request.cost[rows, best, None]
        relative = np.linalg.norm(request.candidates - winner[:, None], axis=2)
        contributors = (
            request.valid & (relative <= .90 * request.pitch[:, None])
            & (request.cost <= cost + .43 * request.pitch[:, None])
        )
        if not self.centroids:
            contributors[:] = False
            contributors[rows[follows], best[follows]] = True
        count = contributors.sum(axis=1)
        sum_positions = (request.candidates * contributors[:, :, None]).sum(axis=1)
        centers = sum_positions / np.maximum(count[:, None], 1)
        centers[~follows] = request.previous[~follows]
        return Capture(follows, best, centers, count)

    def supports(self, query, evidence, epsilon):
        if not len(query):
            return np.empty(0, dtype=bool)
        if not len(evidence):
            return np.zeros(len(query), dtype=bool)
        distances = cdist(query, evidence, metric="sqeuclidean")
        nearest = distances.min(axis=1) <= epsilon ** 2
        if self.reject:
            nearest &= (distances <= (1.60 * epsilon) ** 2).sum(axis=1) >= 2
        return nearest
