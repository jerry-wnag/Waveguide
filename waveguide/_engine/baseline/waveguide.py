"""Waveguide v0.1 for sampled physical structures in R^3."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations, product
from math import ceil

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class ProbeConfig:
    neighbors: int = 8
    aspect: float = 10.0
    cone_degrees: float = 30.0
    minimum_gap: float | None = None


@dataclass
class Ray:
    direction: np.ndarray
    anchors: list[int]
    centers: np.ndarray
    samples: list[np.ndarray]
    length: float


@dataclass
class Channel:
    seed: int
    dimension: int
    core: np.ndarray
    distances: np.ndarray
    directions: np.ndarray
    confidence: float
    width: float
    fill_size: int = 0
    ray_size: int = 0
    filled: np.ndarray | None = None
    hard_filled: np.ndarray | None = None


@dataclass
class Fit:
    labels: np.ndarray
    dimensions: np.ndarray
    covered: np.ndarray
    certified: np.ndarray
    stats: dict


def unit(vector):
    return vector / np.linalg.norm(vector)


class Waveguide:
    def __init__(self, points, config=ProbeConfig()):
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points):
            raise ValueError("Expected a nonempty array of shape (n, 3)")
        if not np.isfinite(points).all():
            raise ValueError("Point coordinates must be finite")
        if (config.neighbors < 3 or not np.isfinite(config.aspect) or config.aspect <= 3
                or not 0 < config.cone_degrees < 45):
            raise ValueError("Expected k >= 3, aspect > 3, and a cone between 0 and 45 degrees")
        if config.minimum_gap is not None and not (
                np.isfinite(config.minimum_gap) and config.minimum_gap > 0):
            raise ValueError("A supplied minimum gap must be finite and positive")
        self.points, self.inverse = np.unique(points, axis=0, return_inverse=True)
        self.config = config
        self.cosine = np.cos(np.deg2rad(config.cone_degrees))
        self.sine = np.sqrt(1 - self.cosine**2)
        self.tree = cKDTree(self.points)
        self.n = len(self.points)
        if self.n < 3:
            return
        k = min(config.neighbors, self.n - 1)
        distances, neighbors = self.tree.query(self.points, k=k + 1)
        self.search_scale = distances[:, -1]
        pitch = distances[:, 2]
        self.spacing = np.median(pitch[neighbors[:, : min(4, k + 1)]], axis=1)
        local = self.points[neighbors] - self.points[:, None]
        local -= local.mean(axis=1, keepdims=True)
        covariance = np.einsum("nki,nkj->nij", local, local)
        eigenvalues, vectors = np.linalg.eigh(covariance / local.shape[1])
        self.frames = vectors[:, :, ::-1]
        self.planar = ((eigenvalues[:, 1] >= np.square(self.spacing * self.sine / 2))
                       & (eigenvalues[:, 0] <= self.sine**2 * eigenvalues[:, 1]))
        edge_ratio = 2.2
        reach = edge_ratio * self.spacing
        if config.minimum_gap is not None:
            reach = np.minimum(reach, np.nextafter(config.minimum_gap, 0))
        self.edges = []
        for index, ids in enumerate(self.tree.query_ball_point(self.points, reach)):
            ids = np.asarray(ids, dtype=int)
            length = np.linalg.norm(self.points[ids] - self.points[index], axis=1)
            self.edges.append(ids[(ids != index) & (length <= reach[ids])])

    def trace(self, seed, direction, target=None):
        """Advance a centroid with a separate, observed witness for every step."""
        x = self.points[seed]
        v = direction.copy()
        if self.n < 3:
            return Ray(v, [seed], x[None, :], [], 0.)
        anchors = [seed]
        centers = [x]
        samples = []
        seen = {seed}
        distance = 0.0
        cap = 2 * self.config.aspect * self.spacing[seed]
        target = cap if target is None else min(cap, target)
        for step in range(ceil(4 * self.config.aspect)):
            anchor = anchors[-1]
            pitch = self.spacing[anchor]
            guess = x + 1.3 * pitch * v
            ids = np.array([point for point in self.edges[anchor] if point not in seen], dtype=int)
            delta = self.points[ids] - x
            lengths = np.linalg.norm(delta, axis=1)
            forward = delta @ v
            error = np.linalg.norm(self.points[ids] - guess, axis=1)
            valid = ((forward >= self.cosine * lengths) & (forward > 0.12 * pitch)
                     & (error <= self.search_scale[anchor]))
            ids, error = ids[valid], error[valid]
            if not len(ids):
                break
            penalty = np.square(error / pitch)
            weight = np.exp(penalty.min() - penalty)
            cloud = self.points[ids]
            center = np.average(cloud, weights=weight, axis=0)
            witness = int(ids[np.argmin(np.linalg.norm(cloud - center, axis=1))])
            d = center - x
            stride = np.linalg.norm(d)
            v, normal = self._transport(v, anchor, witness)
            if step >= 2:
                chord = d / stride
                if normal is not None:
                    projection = chord - (chord @ normal) * normal
                    chord = unit(projection) if np.linalg.norm(projection) > 1e-12 else v
                v = unit(0.7 * v + 0.3 * chord)
            x = center
            anchors.append(witness)
            centers.append(center)
            samples.append(ids)
            seen.add(witness)
            distance += stride
            if distance >= target:
                break
        return Ray(direction, anchors, np.array(centers), samples, distance)

    def _transport(self, heading, previous, following):
        """Keep the launch yaw in a reliably observed, rotating tangent plane."""
        if not (self.planar[previous] and self.planar[following]):
            return heading, None
        old, new = self.frames[[previous, following], :, 2]
        if abs(heading @ old) > self.sine:
            return heading, None
        cosine = old @ new
        if abs(cosine) < self.cosine:
            return heading, None
        if cosine < 0:
            new = -new
        cross = np.cross(old, new)
        rotation = np.cross(cross, heading)
        return unit(heading + rotation + np.cross(cross, rotation) / (1 + abs(cosine))), new

    def _axes(self, seed, shoot):
        """Maximize bidirectional reach, first in R3 and then in its orthogonal complement."""
        frame = self.frames[seed].T
        candidates = list(frame)
        candidates.extend(unit(frame[i] + sign * frame[j])
                          for i, j in combinations(range(3), 2) for sign in (-1, 1))

        def span(direction):
            return shoot(direction).length + shoot(-direction).length

        first = max(candidates, key=span)
        other = frame[np.argmin(np.abs(frame @ first))]
        basis = unit(other - (other @ first) * first)
        cross = np.cross(first, basis)
        circle = np.arange(8) * np.pi / 8
        second = max((np.cos(angle) * basis + np.sin(angle) * cross for angle in circle),
                     key=span)
        third = unit(np.cross(first, second))
        axes = np.array([first, second, third])
        halves = [{sign: shoot(sign * axis) for sign in (-1, 1)} for axis in axes]
        spans = np.array([sum(ray.length for ray in half.values()) for half in halves])
        return axes, halves, spans

    def _supported_sectors(self, axes, halves, seed, shoot):
        active = 2.5 * self.spacing[seed]
        sectors = {}
        for i, j in combinations(range(3), 2):
            hits = set()
            for a, b in product((-1, 1), repeat=2):
                shorter = min(halves[i][a].length, halves[j][b].length)
                if shorter < active:
                    continue
                direction = unit(a * axes[i] + b * axes[j])
                threshold = max(active, 0.5 * shorter)
                if shoot(direction, threshold).length >= threshold:
                    hits.add((a, b))
            if hits:
                sectors[i, j] = hits
        return sectors

    def _is_volume(self, axes, halves, spans, sectors, seed, shoot):
        if len(sectors) != 3 or min(spans) < 3 * self.spacing[seed]:
            return None
        for signs in product((-1, 1), repeat=3):
            if any((signs[i], signs[j]) not in hits for (i, j), hits in sectors.items()):
                continue
            threshold = max(2.5 * self.spacing[seed],
                            0.5 * min(halves[i][signs[i]].length for i in range(3)))
            diagonal = shoot(unit(np.asarray(signs) @ axes), threshold)
            if diagonal.length >= threshold:
                points = self.points[diagonal.anchors[1:]] - self.points[seed]
                extent = (points @ axes.T) * signs
                joint_interior = np.count_nonzero(np.min(extent, axis=1) > 0.6 * self.spacing[seed])
                if joint_interior >= 2:
                    return diagonal
        return None

    def _width(self, rays, reference_normal=None):
        """Aggregate per-step cross-section residuals beyond the launch neighborhood."""
        widths = []
        for ray in rays:
            normals = self._path_normals(ray, reference_normal) if reference_normal is not None else None
            for t in range(2, len(ray.samples)):
                delta = self.points[ray.samples[t]] - ray.centers[t + 1]
                if reference_normal is None:
                    direction = unit(ray.centers[t + 1] - ray.centers[t - 1])
                    residual = np.linalg.norm(delta - (delta @ direction)[:, None] * direction, axis=1)
                else:
                    residual = np.abs(delta @ normals[t + 1])
                widths.append(float(np.quantile(residual, 0.9)))
        return float(np.median(widths)) if widths else 0.0

    def _path_normals(self, ray, reference):
        normal = reference
        normals = [normal]
        for anchor in ray.anchors[1:]:
            candidate = self.frames[anchor, :, 2]
            if self.planar[anchor] and abs(candidate @ normal) >= self.cosine:
                normal = candidate
            normals.append(normal)
        return normals

    def _reachable(self, allowed, anchor):
        """Check continuity inside an already proposed tube, patch, or ball."""
        unseen = set(allowed)
        unseen.discard(anchor)
        stack = [anchor]
        reached = [anchor]
        while stack:
            for q in self.edges[stack.pop()]:
                if q in unseen:
                    unseen.remove(q)
                    stack.append(q)
                    reached.append(q)
        return np.array(reached, dtype=int)

    def _line(self, seed, half, width, confidence):
        residuals = {}
        for ray in half.values():
            for t, (start, stop) in enumerate(zip(ray.centers[:-1], ray.centers[1:])):
                anchor = ray.anchors[t + 1]
                vector = stop - start
                tangent = unit(vector)
                radius = max(0.45 * self.spacing[anchor], 1.5 * width)
                ids = self.tree.query_ball_point((start + stop) / 2, np.linalg.norm(vector) / 2 + radius)
                p = self.points[ids] - start
                progress = np.clip((p @ vector) / (vector @ vector), 0, 1)
                norm = np.linalg.norm(p - progress[:, None] * vector, axis=1)
                for q, value in zip(np.asarray(ids)[norm <= radius], norm[norm <= radius] / radius):
                    if q not in residuals or value < residuals[q][0]:
                        residuals[q] = (value, tangent)
        if not residuals:
            return None
        core = self._reachable(residuals.keys(), seed)
        scores, directions = zip(*(residuals.get(q, (0., half[1].direction)) for q in core))
        return Channel(seed, 1, core, np.array(scores), np.array(directions), confidence, width)

    def _surface(self, seed, axes, rays, width, confidence):
        reference = unit(np.cross(*axes))
        residuals = {}
        centers = {seed: reference}
        for ray in rays:
            normals = self._path_normals(ray, reference)
            for t in {*range(2, len(ray.anchors), 3), len(ray.anchors) - 1} - {0}:
                centers.setdefault(ray.anchors[t], normals[t])
        for anchor, normal in sorted(centers.items()):
            pitch = self.spacing[anchor]
            width_limit = max(0.45 * pitch, 1.5 * width)
            ids = np.array(self.tree.query_ball_point(self.points[anchor], 2.4 * self.search_scale[anchor]))
            scores = np.abs((self.points[ids] - self.points[anchor]) @ normal) / width_limit
            valid = scores <= 1
            for q, value in zip(ids[valid], scores[valid]):
                if q not in residuals or value < residuals[q][0]:
                    residuals[q] = (value, normal)
        core = self._reachable(residuals.keys(), seed)
        scores, directions = zip(*(residuals[q] for q in core))
        return Channel(seed, 2, core, np.array(scores), np.array(directions), confidence, width)

    def _body(self, seed, axes, halves, diagonal):
        rays = [ray for half in halves for ray in half.values()]
        ray_points = {q for ray in rays for q in ray.anchors}
        ray_points.update(diagonal.anchors)
        # A boundary seed can have a zero outward span. Try reached interior
        # witnesses on the longest incoming chords before filling the body.
        interior = [diagonal.anchors[-1]]
        interior.extend(ray.anchors[len(ray.anchors) // 2]
                        for ray in sorted(rays, key=lambda ray: ray.length, reverse=True)[:3])
        balls = [(seed, 0.6 * min(ray.length for ray in rays))]
        recenter_rays = 0
        for center in dict.fromkeys(interior):
            if center == seed:
                continue
            halves_at_center = [self.trace(center, sign * axis)
                                for axis in axes for sign in (-1, 1)]
            recenter_rays += len(halves_at_center)
            radius = 0.6 * min(ray.length for ray in halves_at_center)
            if radius >= self.spacing[center]:
                balls.append((center, radius))
        filled = set()
        for center, radius in balls:
            nearby = self.tree.query_ball_point(self.points[center], radius)
            filled.update(self._reachable(nearby, center))
        core = self._reachable(ray_points | filled, seed)
        inside = np.isin(core, list(filled))
        scores = np.where(inside, 0.05, 0.35)
        return (Channel(seed, 3, core, scores, np.zeros((len(core), 3)), 1.0, 0.0,
                        int(inside.sum()), len(ray_points), inside), recenter_rays)

    def seed(self, point):
        """Return the hypotheses supported by this seed and the number of rays evaluated."""
        cache = {}

        def shoot(direction, target=None):
            key = (tuple(np.round(direction, 12)), target)
            if key not in cache:
                cache[key] = self.trace(point, direction, target)
            return cache[key]

        axes, halves, spans = self._axes(point, shoot)
        pitch = self.spacing[point]
        sectors = self._supported_sectors(axes, halves, point, shoot)
        diagonal = self._is_volume(axes, halves, spans, sectors, point, shoot)
        if diagonal is not None:
            channel, recenter_rays = self._body(point, axes, halves, diagonal)
            return [channel], len(cache) + recenter_rays

        channels = []
        on_surface = set()
        for i, j in sectors:
            rays = [*halves[i].values(), *halves[j].values()]
            normal = unit(np.cross(axes[i], axes[j]))
            width = self._width(rays, normal)
            ratio = min(spans[i], spans[j]) / max(pitch, width)
            if ratio > 3:
                confidence = min(1., (ratio - 3) / (self.config.aspect - 3))
                channels.append(self._surface(point, axes[[i, j]], rays, width, confidence))
                on_surface.update((i, j))
        for i in range(3):
            if i in on_surface:
                continue
            width = self._width(halves[i].values())
            ratio = spans[i] / max(pitch, width)
            if ratio > 3:
                confidence = min(1., (ratio - 3) / (self.config.aspect - 3))
                channel = self._line(point, halves[i], width, confidence)
                if channel is not None:
                    channels.append(channel)
        return channels, len(cache)

    def _merge(self, channels):
        parents = np.arange(len(channels))
        inverted = [[] for _ in range(self.n)]

        def root(index):
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        for i, channel in enumerate(channels):
            overlap = {}
            for a, q in enumerate(channel.core):
                for j, b in inverted[q]:
                    if channels[j].dimension == channel.dimension:
                        overlap.setdefault(j, []).append((a, b))
                inverted[q].append((i, a))
            for j, matches in overlap.items():
                earlier = channels[j]
                meeting = max(2, ceil(0.15 * min(len(earlier.core), len(channel.core))))
                if len(matches) < meeting:
                    continue
                if channel.dimension != 3:
                    a, b = np.array(matches).T
                    angles = np.abs(np.einsum("ij,ij->i", channel.directions[a], earlier.directions[b]))
                    if np.count_nonzero(angles >= np.cos(np.deg2rad(35))) < meeting:
                        continue
                parents[root(i)] = root(j)
        return np.array([root(i) for i in range(len(channels))])

    def _take_assignment(self,channel,cost,costs,dimension):
        return cost < costs[channel.core]

    def fit(self, *, batch_size=8, workers=1, random_state=0):
        if min(batch_size, workers) < 1:
            raise ValueError("Expected positive batch size and worker count")
        if self.n < 3:
            valid = np.zeros_like(self.inverse, dtype=bool)
            return Fit(self.inverse.copy(), np.zeros_like(self.inverse), valid, valid.copy(),
                       {"seeds": 0, "rays": 0, "channels": 0, "volume_channels": 0,
                        "ball_support": 0, "volume_ray_support": 0, "claimed_volume": 0,
                        "unique_ball_support": 0})
        rng = np.random.default_rng(random_state)
        cell_size = 6 * np.median(self.spacing)
        cells, strata = np.unique(np.floor((self.points - self.points.min(axis=0)) / cell_size),
                                  axis=0, return_inverse=True)
        jitter_order = rng.permutation(self.n)
        rank = np.empty(self.n, dtype=int)
        rank[jitter_order] = np.arange(self.n)
        cluster_order = rng.permutation(len(cells))
        cell_rank = np.empty(len(cells), dtype=int)
        cell_rank[cluster_order] = np.arange(len(cells))

        channels = []
        checked = np.zeros(self.n, dtype=bool)
        certified = np.zeros(self.n, dtype=bool)
        claimed = np.zeros(self.n, dtype=bool)
        rays = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                remaining = np.flatnonzero(~(certified | checked))
                if not len(remaining):
                    break
                ordered = remaining[np.lexsort((rank[remaining], cell_rank[strata[remaining]]))]
                head = np.r_[True, strata[ordered[1:]] != strata[ordered[:-1]]]
                selected = ordered[head][:batch_size]
                checked[selected] = True
                for candidates, count in pool.map(self.seed, selected):
                    rays += count
                    for channel in candidates:
                        channels.append(channel)
                        claimed[channel.core] = True
                        if channel.confidence >= 1.:
                            certified[channel.core] = True

        groups = self._merge(channels)
        labels = np.full(self.n, -1, dtype=int)
        dimension = np.zeros(self.n, dtype=int)
        costs = np.full(self.n, np.inf)
        surface_normals = np.zeros((self.n, 3))
        order = sorted(range(len(channels)), key=lambda i: -channels[i].dimension)
        for i in order:
            channel = channels[i]
            cost = channel.distances + (1. - channel.confidence)
            if channel.dimension == 3:
                cost = np.where(channel.filled, -0.5, -0.1)
            valid = self._take_assignment(channel,cost,costs,dimension)
            if channel.dimension == 1:
                # A tangent already witnessed as part of a certified patch can
                # be explained by that surface. A transverse strand competes.
                transverse = np.abs(np.einsum(
                    "ij,ij->i", surface_normals[channel.core], channel.directions))
                explained = ((dimension[channel.core] == 2)
                             & np.any(surface_normals[channel.core], axis=1)
                             & (transverse < self.sine))
                valid &= ~explained
            points = channel.core[valid]
            costs[points] = cost[valid]
            labels[points] = groups[i]
            dimension[points] = channel.dimension
            if channel.dimension == 2:
                normal = channel.directions[valid] if channel.confidence >= 1. else 0.
                surface_normals[points] = normal
        known = np.flatnonzero(labels >= 0)
        missing = np.flatnonzero(labels < 0)
        if len(known) and len(missing):
            nearest = cKDTree(self.points[known]).query(self.points[missing])[1]
            labels[missing] = labels[known[nearest]]
            dimension[missing] = dimension[known[nearest]]
        elif not len(known):
            labels = np.arange(self.n)
        labels = np.unique(labels, return_inverse=True)[1]
        body = [channel for channel in channels if channel.dimension == 3]
        stats = {"seeds": int(checked.sum()), "rays": rays, "channels": len(channels),
                 "volume_channels": len(body), "ball_support": sum(c.fill_size for c in body),
                 "volume_ray_support": sum(c.ray_size for c in body),
                 "claimed_volume": len(set().union(*(set(c.core) for c in body))),
                 "unique_ball_support": len(set().union(*(set(c.core[c.filled]) for c in body)))}
        return Fit(labels[self.inverse], dimension[self.inverse], claimed[self.inverse],
                   certified[self.inverse], stats)
