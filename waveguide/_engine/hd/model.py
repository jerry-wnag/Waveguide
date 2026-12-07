"""Directional probing and a dimension-compatible channel graph."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .geometry import Neighborhood, angular_fps, certify_cliques, local_chart, transport, unit
from .lines import recover_lines
from .oracle import RobustDistanceOracle
from .protocols import Channels, Forward


@dataclass(frozen=True)
class Config:
    max_rank: int = 5
    local_neighbors: int = 16
    rays: int = 32
    probe_seeds: int = 28
    steps: int = 12
    reach: float = 2.45
    dimension_ratio: float = .115
    normal_bound: float | None = None


def compatible(frame, dimension, a, b, direction, *, angle=44., off_axis=.53):
    good = np.zeros(len(a), dtype=bool)
    pi = np.empty(len(a))
    error = np.empty(len(a))
    pi.fill(0.)
    error.fill(1.)
    for k in np.unique(dimension[a]):
        match = (dimension[a] == k) & (dimension[b] == k)
        if not match.any():
            continue
        u, v = frame[a[match], :, :k], frame[b[match], :, :k]
        cross = u.transpose(0, 2, 1) @ v
        left, sigma, right = np.linalg.svd(cross, full_matrices=False)
        # Midpoint of the two principal frames. This has orthonormal columns.
        midpoint = (u @ left + v @ right.transpose(0, 2, 1)) / np.sqrt(
            2. * (1. + sigma[:, None, :])
        )
        chord = direction[match]
        p = np.einsum("ni,nik->nk", chord, midpoint)
        residual = np.sqrt(np.maximum(0., 1. - np.einsum("ni,ni->n", p, p)))
        pi[match], error[match] = sigma[:, -1], residual
        good[match] = (sigma[:, -1] >= np.cos(np.deg2rad(angle))) & (residual <= off_axis)
    return good, pi, error


class Waveguide:
    def __init__(self, points, config=Config(), backend="auto", *, index=None, oracle=None):
        self.conf = config
        if config.max_rank < 1 or config.rays < 4 or config.steps < 2:
            raise ValueError("Expected positive rank and a workable probe budget")
        self.index = index if index is not None else Neighborhood(np.asarray(points), k=60, backend=backend)
        self.oracle = oracle or RobustDistanceOracle(reject=False, centroids=False)
        self.x = self.index.points
        self.frame, self.rank, _ = local_chart(self.index, config.local_neighbors,
                                               config.max_rank, config.dimension_ratio)

    def trace(self, seed, move_frame=True):
        x, conf, index = self.x, self.conf, self.index
        r = index.pitch[seed]
        ids = index.neighbors[seed]
        use = (index.distance[seed] >= .70 * r) & (index.distance[seed] <= 3.5 * r)
        w = x[ids[use]] - x[seed]
        launch = unit(w[angular_fps(w, conf.rays)])
        paths = np.full((len(launch), conf.steps + 1), -1, dtype=int)
        coordinate_paths = np.zeros((len(launch), conf.steps + 1, x.shape[1]))
        if not len(launch):
            return paths, coordinate_paths
        paths[:, 0] = seed
        coordinate_paths[:, 0] = x[seed]
        basis = self.frame[seed, :, :self.rank[seed]]
        if x.shape[1] == 1:
            basis = launch[:, :, None]
        else:
            basis = transport(np.broadcast_to(basis, (len(launch), *basis.shape)),
                              np.broadcast_to(basis[:, 0], launch.shape), launch)
        direction = launch.copy()
        current = np.full(len(launch), seed)
        active = np.ones(len(launch), dtype=bool)
        total = np.zeros(len(launch))
        for t in range(1, conf.steps + 1):
            take = np.flatnonzero(active)
            if not len(take):
                break
            head = current[take]
            candidates = index.neighbors[head, :24]
            position = coordinate_paths[take, t - 1]
            delta = x[candidates] - position[:, None]
            local_pitch = index.pitch[head, None]
            projected = delta @ basis[take]
            forward = np.einsum("nkd,nd->nk", delta, direction[take])
            along = np.einsum("nki,nki->nk", projected, projected)
            yaw = np.sqrt(np.maximum(0., along - projected[:, :, 0] ** 2))
            perpendicular = np.sqrt(np.maximum(0., (delta * delta).sum(axis=2) - along))
            spatial_step = np.linalg.norm(delta, axis=2)
            valid = (forward >= .34 * local_pitch) & (spatial_step <= 2.45 * local_pitch)
            valid &= yaw <= .66 * forward + .15 * local_pitch
            valid &= perpendicular <= .79 * forward + .18 * local_pitch
            valid &= ~np.any(candidates[:, :, None] == paths[take, None, :t], axis=2)
            cost = .65 * np.abs(forward - 1.09 * local_pitch) + yaw + 1.12 * perpendicular
            request = Forward(position, x[candidates], valid, np.round(cost / local_pitch, 12) * local_pitch,
                              local_pitch[:, 0], x[seed], t)
            captured = self.oracle.advance(request)
            alive = captured.follows
            active[take[~alive]] = False
            if not alive.any():
                break
            rows = take[alive]
            col = captured.anchors[alive]
            current[rows] = candidates[alive, col]
            paths[rows, t] = current[rows]
            coordinate_paths[rows, t] = captured.centers[alive]
            delta_used = captured.centers[alive] - position[alive]
            total[rows] += np.linalg.norm(delta_used, axis=1)
            if t >= 2:
                observed = unit(delta_used)
                following = unit(.66 * direction[rows] + .34 * observed)
                if move_frame:
                    basis[rows] = transport(basis[rows], direction[rows], following)
                direction[rows] = following
            active[rows] &= total[rows] < 8. * r
        return paths, coordinate_paths

    def endings(self, origin, paths, trajectory, radius):
        hits, indices = [], []
        for i, row in enumerate(paths):
            used = row[row >= 0]
            if len(used) < 3:
                continue
            trace = trajectory[i, :len(used)] - origin
            distance = np.linalg.norm(trace, axis=1)
            reached = np.flatnonzero(distance >= radius)
            if len(reached):
                j = int(reached[0])
                a = trace[j - 1]
                diff = trace[j] - a
                inner = a @ diff
                denom = diff @ diff
                roots = max(0., inner ** 2 + denom * (radius ** 2 - a @ a))
                point = a + ((np.sqrt(roots) - inner) / denom) * diff
                hits.append(point)
                indices.append(i)
            elif distance[-1] >= .93 * radius:
                hits.append(trace[-1])
                indices.append(i)
        return np.asarray(hits).reshape(-1, self.x.shape[1]), np.asarray(indices, dtype=int)

    def probe(self, seed, *, move_frame=True, observed_shell=False, test_inball=True):
        if observed_shell:
            paths, centers = np.empty((0, 0), dtype=int), np.empty((0, 0, self.x.shape[1]))
        else:
            paths, centers = self.trace(seed, move_frame)
        origin = self.x[seed]
        h = float(self.index.pitch[seed])
        epsilon = .87 * h
        all_certificates = []
        totals = {"rays": len(paths), "edges": 0, "simplex_trials": 0}
        for radius in h * np.asarray([3.65, 5.05, 6.45]):
            support = self.index.local(seed, 1.10 * radius + epsilon)
            local = support - origin
            if observed_shell:
                norm = np.linalg.norm(local, axis=1)
                shell = local[(norm >= .90 * radius) & (norm <= 1.10 * radius)]
                q = shell[angular_fps(shell, self.conf.rays)]
                slots = np.full(len(q), -1, dtype=int)
            else:
                q, slots = self.endings(origin, paths, centers, radius)
                which = angular_fps(q, self.conf.rays)
                q, slots = q[which], slots[which]
            if len(q) < 2:
                continue
            t = np.asarray([.5, .75, 1.])[None, :, None]
            supported = self.oracle.supports(
                origin + (q[:, None] * t).reshape(-1, self.x.shape[1]), support, epsilon
            )
            spans = supported.reshape(len(q), 3).all(axis=1)
            found, stats = certify_cliques(self.x, origin, q[spans], radius, epsilon,
                                           self.conf.max_rank, cache=support,
                                           test_inball=test_inball, support=self.oracle.supports)
            for key, value in stats.items():
                totals[key] += value
            for certificate in found:
                if self.conf.normal_bound is not None and certificate.dimension >= 3:
                    margin = radius / np.sqrt(certificate.dimension) - epsilon - self.conf.normal_bound
                    if margin <= 0:
                        totals["unresolved_scale"] = totals.get("unresolved_scale", 0) + 1
                        continue
                certificate.members = slots[spans][certificate.members]
                all_certificates.append(certificate)
        close = []
        for certificate in sorted(all_certificates, key=lambda c: (-c.dimension, -c.volume)):
            inside = [
                np.linalg.svd(certificate.basis.T @ c.basis, compute_uv=False)[-1] >= .87
                for c in close if c.dimension >= certificate.dimension
            ]
            if not any(inside):
                close.append(certificate)
        return paths, close, totals

    def independent_planes(self, seed, certificates):
        """Select independently supported 2D branches from the chord candidates."""
        planes = [c for c in certificates if c.dimension == 2]
        if not planes or any(c.dimension > 2 for c in certificates):
            return []
        h = self.index.pitch[seed]
        origin = self.x[seed]
        shell = self.index.local(seed, 6.5 * h) - origin
        directions = unit(shell[np.linalg.norm(shell, axis=1) >= 2.5 * h])
        if len(directions) < 12:
            return []
        covered = np.zeros(len(directions), dtype=bool)
        selected = []
        angular_band = np.cos(np.deg2rad(11.)) ** 2
        minimum = max(8, .11 * len(directions))
        for _ in range(len(planes)):
            supports = [np.square(directions @ candidate.basis).sum(axis=1) >= angular_band
                        for candidate in planes]
            independent = [int((support & ~covered).sum()) for support in supports]
            winner = int(np.argmax(independent))
            if independent[winner] < minimum:
                break
            patch = directions[supports[winner] & ~covered]
            _, singular, basis = np.linalg.svd(patch, full_matrices=False)
            covered |= supports[winner]
            if singular[1] >= .4 * singular[0]:
                selected.append(basis[:2].T)
        return selected

    def members(self, a, b, threshold):
        displacement = self.x[b] - self.x[a]
        distance = np.linalg.norm(displacement, axis=1)
        scale = np.minimum(self.index.pitch[a], self.index.pitch[b])
        valid = (distance > 1e-12 * scale) & (distance <= threshold * scale)
        good, cosine, off = compatible(self.frame, self.rank, a, b, unit(displacement))
        return valid & good, cosine, off

    def _seeds(self, labels):
        selections = []
        size = np.bincount(labels)
        for label in np.argsort(-size, kind="stable"):
            ids = np.flatnonzero(labels == label)
            if len(ids) < 6:
                break
            n = min(4, max(1, int(np.ceil(len(ids) / 170))))
            x = self.x[ids]
            start = np.linalg.norm(x - x.mean(axis=0), axis=1).argmin()
            chosen = [int(start)]
            nearest = np.full(len(ids), np.inf)
            while len(chosen) < n:
                nearest = np.minimum(nearest, np.linalg.norm(x - x[chosen[-1]], axis=1))
                chosen.append(int(nearest.argmax()))
            selections.extend(ids[chosen].tolist())
            if len(selections) >= self.conf.probe_seeds:
                break
        return selections[:self.conf.probe_seeds]

    def _relay(self, paths, certs, current):
        if not len(paths):
            return np.empty((0, 2), dtype=int)
        relay = []
        for row_index, row in enumerate(paths):
            row = row[row >= 0]
            if len(row) < 3:
                continue
            members = list({c.dimension for c in certs if row_index in c.members})
            if not members and np.all(self.rank[row[:3]] == 1):
                members = [1]
            for rank in members:
                ids = np.flatnonzero(self.rank[row] == rank)
                if len(ids) < 2:
                    continue
                src, dst = row[ids[:-1]], row[ids[1:]]
                different = (current[src] != current[dst]) & (np.diff(ids) <= 2)
                src, dst = src[different], dst[different]
                if not len(src):
                    continue
                vector = self.x[dst] - self.x[src]
                distance = np.linalg.norm(vector, axis=1)
                good, _, _ = compatible(self.frame, self.rank, src, dst, unit(vector),
                                        angle=51., off_axis=.61)
                good &= distance <= 3.4 * np.minimum(self.index.pitch[src], self.index.pitch[dst])
                relay.extend(zip(src[good], dst[good]))
        return np.asarray(relay, dtype=int).reshape(-1, 2)

    @staticmethod
    def _agreed_relays(reports, labels):
        """Require evidence launched in both old components with separate endpoints."""
        candidates = {}
        for seed, edges in reports:
            origin = labels[seed]
            for a, b in edges:
                pair = tuple(sorted((int(labels[a]), int(labels[b]))))
                if origin not in pair:
                    continue
                record = candidates.setdefault(pair, {})
                record.setdefault(int(origin), set()).add(tuple(sorted((int(a), int(b)))))
        output = []
        for sides in candidates.values():
            if len(sides) < 2:
                continue
            first, second = sides.values()
            if any(len(set(a + b)) == 4 for a in first for b in second):
                output.extend(first | second)
        return np.asarray(sorted(set(output)), dtype=int).reshape(-1, 2)

    def _junctions(self):
        fine, a, _ = local_chart(self.index, 8, self.conf.max_rank, self.conf.dimension_ratio)
        coarse, b, _ = local_chart(self.index, 28, self.conf.max_rank, self.conf.dimension_ratio)
        if fine.shape[2] < 2:
            return np.zeros(len(self.x), dtype=bool)
        cross = fine[:, :, :2].transpose(0, 2, 1) @ coarse[:, :, :2]
        cosine = np.linalg.svd(cross, compute_uv=False)[:, -1]
        return (self.rank == 2) & ((a != b) | (cosine < np.cos(np.deg2rad(24.))))

    def readout(self, *, probing=True, transport_frame=True, reciprocal_relay=False,
            junction_guard=False, line_continuation=False):
        n = len(self.x)
        k = min(16, self.index.k)
        src = np.repeat(np.arange(n), k)
        dst = self.index.neighbors[:, :k].ravel()
        keep, cosine, normal = self.members(src, dst, self.conf.reach)
        excluded = self._junctions() if junction_guard else np.zeros(n, dtype=bool)
        keep &= ~excluded[src] & ~excluded[dst]

        def graph(a, b):
            w = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)).tocsr()
            return w.maximum(w.T)

        left, right = src[keep], dst[keep]
        _, initial = connected_components(graph(left, right))
        stats = {"rays": 0, "certified_channels": 0, "relay_edges": 0, "probed_seeds": 0,
                 "unresolved_scale": 0,
                 "junction_points": int(excluded.sum())}
        if probing:
            collected = []
            for seed in self._seeds(initial):
                paths, certificates, readout = self.probe(seed, move_frame=transport_frame)
                stats["probed_seeds"] += 1
                stats["rays"] += readout["rays"]
                stats["unresolved_scale"] += readout.get("unresolved_scale", 0)
                stats["certified_channels"] += len(certificates)
                relay = self._relay(paths, certificates, initial)
                relay = relay[~excluded[relay].any(axis=1)]
                collected.append((seed, relay))
            if collected:
                if reciprocal_relay:
                    relay = self._agreed_relays(collected, initial)
                else:
                    relay = np.unique(np.concatenate([edges for _, edges in collected]), axis=0)
                stats["relay_edges"] = len(relay)
                left, right = np.r_[left, relay[:, 0]], np.r_[right, relay[:, 1]]
        rank, frames = self.rank, self.frame
        if line_continuation:
            lines = recover_lines(
                self.index, self.oracle, frames, rank, left, right, initial, excluded,
                self.conf.dimension_ratio,
            )
            rank = rank.copy()
            frames = frames.copy()
            stats["line_promotions"] = int(np.sum(lines.covered & (rank != 1)))
            stats["line_relays"] = lines.relays
            stats["line_corner_relays"] = lines.corners
            stats["line_terminal_runs"] = lines.terminal_runs
            rank[lines.covered] = 1
            frames[lines.covered, :, 0] = lines.tangent[lines.covered]
            # A promoted 1D point can only inherit an edge from the new 1D
            # evidence. Retaining old sheet edges here joins T and X crossings.
            higher = (rank[left] > 1) & (rank[right] > 1)
            left = np.r_[left[higher], lines.edges[:, 0]]
            right = np.r_[right[higher], lines.edges[:, 1]]
        final_graph = graph(left, right)
        local = np.maximum(self.index.pitch[src], self.index.pitch[dst])
        radius = np.linalg.norm(self.x[src] - self.x[dst], axis=1)
        weak = .02 * np.exp(-.55 * (radius / local) ** 2 - (1. - cosine) - normal)
        affinity = coo_matrix((weak, (src, dst)), shape=(n, n)).tocsr().maximum(final_graph)
        return Channels(rank, stats, affinity=affinity.maximum(affinity.T),
                        witnessed=final_graph, frames=frames)
