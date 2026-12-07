"""Finite-horizon spherical Waveguide probes and ablation stages."""
from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from waveguide._engine.baseline.waveguide import Fit, ProbeConfig, Waveguide


@dataclass(frozen=True)
class Stage:
    seam: bool = False
    escape: bool = False
    relay: bool = False
    absorb: bool = False
    witnessed_angles: bool = False


STAGES = {
    "A": Stage(),
    "B": Stage(seam=True),
    "C": Stage(seam=True, escape=True),
    "D1": Stage(seam=True, escape=True, relay=True),
    "D": Stage(seam=True, escape=True, relay=True, absorb=True),
    "D_observed": Stage(seam=True, escape=True, relay=True, absorb=True, witnessed_angles=True),
    "D_observed_no_relay": Stage(seam=True, escape=True, absorb=True, witnessed_angles=True),
}
MAIN_STAGES = ("A", "B", "C", "D1", "D", "D_observed")
HORIZON = 18
TAU = 0.07


def directions(count=72):
    # Antipodal pairs with equal-area Fibonacci sampling over one hemisphere.
    i = np.arange(count // 2, dtype=float)
    z = (i + 0.5) / len(i)
    angle = np.pi * (3 - np.sqrt(5.)) * i
    radius = np.sqrt(1 - z * z)
    half = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))
    return np.vstack((half, -half))


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-15)


def components(unit_vectors, cosine, axial=True):
    dot = unit_vectors @ unit_vectors.T
    if axial:
        dot = np.abs(dot)
    count, label = connected_components(dot >= cosine - 1e-12, directed=False)
    return [np.flatnonzero(label == k) for k in range(count)]


def spectrum(unit_vectors, weights):
    moment = (unit_vectors.T * weights) @ unit_vectors / weights.sum()
    values, vectors = np.linalg.eigh(moment)
    return values[::-1], vectors[:, ::-1]


@dataclass
class Readout:
    launch: np.ndarray
    length: np.ndarray
    count: np.ndarray
    anchor: np.ndarray
    center: np.ndarray
    heading: np.ndarray
    normal: np.ndarray
    support: np.ndarray
    bridges: list[tuple[int, int]]
    hit_wall: np.ndarray


@dataclass
class Band:
    rays: np.ndarray
    dimension: int
    eigenvalues: np.ndarray
    axes: np.ndarray


@dataclass
class Channel:
    seed: int
    dimension: int
    ids: np.ndarray
    frame: np.ndarray
    valid_frame: np.ndarray
    ball: np.ndarray
    band: Band
    readout: Readout
    residual: np.ndarray


class SphericalWaveguide(Waveguide):
    def __init__(self, points, stage=STAGES["D"], config=ProbeConfig(aspect=5.5)):
        super().__init__(points, config)
        self._initialize_readouts(stage)

    @classmethod
    def reuse_geometry(cls,model,stage,config):
        """Share geometry when only the aspect parameter changes."""
        if model.n<3 or (config.neighbors,config.cone_degrees,config.minimum_gap)!=(
            model.config.neighbors,model.config.cone_degrees,model.config.minimum_gap
        ):
            return cls(model.points,stage,config)
        probe=cls.__new__(cls)
        for name in ("points","inverse","n","cosine","sine","tree","spacing",
                     "search_scale","frames","planar","edges"):
            setattr(probe,name,getattr(model,name))
        probe.config=config
        probe._initialize_readouts(stage)
        return probe

    def _initialize_readouts(self,stage):
        self.stage = stage
        self.launch = directions()
        self.ray_count = 0
        self.bridges = []
        if self.n < 3:
            return
        width = max(1, max(map(len, self.edges)))
        self.near = np.broadcast_to(np.arange(self.n)[:, None], (self.n, width)).copy()
        for a, neighbors in enumerate(self.edges):
            self.near[a, :len(neighbors)] = neighbors
        self._escape_neighbors = {}

    def _look_ahead(self, anchor, x, heading, visited):
        coast = 1.8 * self.search_scale[anchor]
        if anchor not in self._escape_neighbors:
            radius = 3.5 * coast
            if self.config.minimum_gap is not None:
                radius = min(radius, np.nextafter(self.config.minimum_gap, 0))
            self._escape_neighbors[anchor] = np.asarray(
                self.tree.query_ball_point(self.points[anchor], radius), dtype=int)
        q = self._escape_neighbors[anchor]
        delta = self.points[q] - x
        witness_delta = self.points[q] - self.points[anchor]
        distance = np.linalg.norm(witness_delta, axis=1)
        along = delta @ heading
        ahead = (along > 0.12 * self.spacing[anchor]) & (
            along >= self.cosine * np.linalg.norm(delta, axis=1))
        reverse = (witness_delta @ heading) >= self.cosine * distance
        mutual = ((self.search_scale[q] > self.search_scale[anchor])
                  & (distance <= 1.8 * np.maximum(self.search_scale[q], self.search_scale[anchor])))
        valid = ahead & reverse & mutual & ~np.isin(q, visited)
        if valid.any():
            return int(q[valid][np.argmin(distance[valid])])
        return None

    def _transport_batch(self, velocity, a, b, chord, step):
        old = self.frames[a, :, 2]
        new = self.frames[b, :, 2]
        cosine = np.einsum("ij,ij->i", old, new)
        same = (self.planar[a] & self.planar[b] & (np.abs(cosine) >= self.cosine)
                & (np.abs(np.einsum("ij,ij->i", old, velocity)) <= self.sine))
        if same.any():
            new = np.where((cosine < 0)[:, None], -new, new)
            cross = np.cross(old[same], new[same])
            first = np.cross(cross, velocity[same])
            velocity[same] = unit(velocity[same] + first + np.cross(cross, first)
                                  / (1 + np.abs(cosine[same, None])))
        if step >= 2:
            chord = unit(chord)
            if same.any():
                projection = chord[same] - (np.einsum(
                    "ij,ij->i", chord[same], new[same]))[:, None] * new[same]
                chord[same] = np.where((np.linalg.norm(projection, axis=1) > 1e-12)[:, None],
                                       unit(projection), velocity[same])
            velocity = unit(0.7 * velocity + 0.3 * chord)
        return velocity

    def _normal(self, delta, valid, v):
        perpendicular = unit(np.cross(v, np.eye(3)[np.argmin(np.abs(v), axis=1)]))
        cross = np.cross(v, perpendicular)
        w = unit(delta)
        a = np.einsum("ijk,ik->ij", w, perpendicular) * valid
        b = np.einsum("ijk,ik->ij", w, cross) * valid
        tensor = np.stack((np.sum(a*a, axis=1), np.sum(a*b, axis=1),
                           np.sum(a*b, axis=1), np.sum(b*b, axis=1)), axis=1).reshape(-1, 2, 2)
        eig, frame = np.linalg.eigh(tensor)
        accepted = ((valid.sum(axis=1) >= 2) & (eig[:, 1] > 1e-7)
                    & (eig[:, 0] <= TAU * eig.sum(axis=1)))
        normal = frame[:, 0, 0, None]*perpendicular + frame[:, 1, 0, None]*cross
        normal[~accepted] = 0.
        return normal

    def probe(self, seed, launch=None):
        launch = self.launch if launch is None else np.atleast_2d(launch)
        m = len(launch)
        width = self.near.shape[1]
        length = np.zeros(m)
        count = np.zeros(m, dtype=int)
        visited = np.full((m, HORIZON + 1), -1, dtype=int)
        visited[:, 0] = seed
        center = np.zeros((m, HORIZON + 1, 3))
        center[:, 0] = self.points[seed]
        heading = np.zeros_like(center)
        heading[:, 0] = launch
        normal = np.zeros_like(center)
        captured = np.full((m, HORIZON, width), -1, dtype=int)
        active = np.arange(m)
        hit_wall = np.zeros(m, dtype=bool)
        bridges = []
        self.ray_count += m
        for t in range(HORIZON):
            if not len(active):
                break
            a = visited[active, t]
            x = center[active, t]
            v = heading[active, t]
            ids = self.near[a].copy()
            delta = self.points[ids] - x[:, None]
            forward = np.einsum("ijk,ik->ij", delta, v)
            aim = x + 1.3 * self.search_scale[a, None] * v
            error = np.linalg.norm(self.points[ids] - aim[:, None], axis=2)
            already_seen = (ids[:, :, None] == visited[active, None, :t + 1]).any(axis=2)
            valid = ((forward >= self.cosine * np.linalg.norm(delta, axis=2))
                     & (forward > 0.12 * self.spacing[a, None])
                     & (error <= 1.8 * self.search_scale[a, None]) & ~already_seen)
            if self.stage.escape:
                for loc in np.flatnonzero(~valid.any(axis=1)):
                    b = self._look_ahead(a[loc], x[loc], v[loc], visited[active[loc], :t+1])
                    if b is not None:
                        ids[loc, 0] = b
                        delta[loc, 0] = self.points[b] - x[loc]
                        error[loc, 0] = np.linalg.norm(self.points[b] - aim[loc])
                        valid[loc, 0] = True
                        bridges.append((int(a[loc]), b))
            alive = valid.any(axis=1)
            hit_wall[active[~alive]] = True
            if not alive.any():
                break
            active, a, x, v = active[alive], a[alive], x[alive], v[alive]
            ids, delta, error, valid = ids[alive], delta[alive], error[alive], valid[alive]
            cost = np.where(valid, np.square(error / self.spacing[a, None]), np.inf)
            mass = np.exp(cost.min(axis=1, keepdims=True) - cost)
            xyz = self.points[ids]
            next_x = np.einsum("ij,ijk->ik", mass, xyz) / mass.sum(axis=1, keepdims=True)
            choice = np.argmin(np.where(valid, np.linalg.norm(xyz - next_x[:, None], axis=2), np.inf),
                               axis=1)
            b = ids[np.arange(len(active)), choice]
            movement = next_x - x
            length[active] += np.linalg.norm(movement, axis=1)
            count[active] += 1
            visited[active, t + 1] = b
            center[active, t + 1] = next_x
            normal[active, t + 1] = self._normal(delta, valid, v)
            heading[active, t + 1] = self._transport_batch(v, a, b, movement, t)
            captured[active, t] = np.where(valid, ids, -1)
        self.bridges.extend(bridges)
        return Readout(launch, length, count, visited, center, heading, normal, captured,
                       bridges, hit_wall)

    def _angles(self, bank):
        if not self.stage.witnessed_angles:
            return bank.launch
        index = np.minimum(bank.count, 2)
        end = bank.anchor[np.arange(len(index)), index]
        chord = unit(self.points[end] - self.points[bank.anchor[:, 0]])
        return np.where((np.linalg.norm(chord, axis=1) > 0)[:, None], chord, bank.launch)

    def decode(self, bank):
        live = np.flatnonzero((bank.count >= 2) & (bank.length >= bank.length.max() / self.config.aspect))
        angles = self._angles(bank)
        bands = []
        for local in components(angles[live], self.cosine):
            ids = live[local]
            values, axes = spectrum(angles[ids], bank.length[ids])
            bands.append(Band(ids, int(np.count_nonzero(values >= TAU)), values, axes))
        return bands

    def _ball(self, seed, bank, band):
        # v0.1 uses measured half-spans at the seed and an inland witness.
        axes = band.axes.T
        signs = np.r_[axes, -axes]
        strength = bank.launch[band.rays] @ signs.T
        span = np.where(strength >= self.cosine, bank.length[band.rays, None], 0).max(axis=0)
        candidates = [(seed, 0.6 * span.min())]
        for i in band.rays[np.argsort(-bank.length[band.rays])][:2]:
            center = int(bank.anchor[i, (bank.count[i] + 1) // 2])
            inner = self.probe(center, signs)
            candidates.append((center, 0.6 * inner.length.min()))
        filled = set()
        for center, radius in candidates:
            ids = self.tree.query_ball_point(self.points[center], radius)
            filled.update(self._reachable(ids, center))
        return np.asarray(sorted(filled), dtype=int)

    def make_channel(self, seed, bank, band, *, fill=True):
        idx = band.rays
        dimension = band.dimension
        witnesses = bank.anchor[idx]
        core = np.unique(witnesses[witnesses >= 0])
        ray_core = core.copy()
        if dimension >= 2:
            samples = bank.support[idx]
            core = np.union1d(core, samples[samples >= 0])
        ball = np.array([], dtype=int)
        if dimension == 3 and fill:
            ball = self._ball(seed, bank, band)
            core = np.union1d(core, ball)
        direction = np.zeros((len(core), 3))
        valid = np.zeros(len(core), dtype=bool)
        for i in idx[np.argsort(bank.length[idx])]:
            sequence = bank.anchor[i, :bank.count[i] + 1]
            place = np.searchsorted(core, sequence)
            vector = bank.heading[i, :len(sequence)] if dimension == 1 else bank.normal[i, :len(sequence)]
            accepted = np.linalg.norm(vector, axis=1) > 0
            direction[place[accepted]] = vector[accepted]
            valid[place[accepted]] = True
        if dimension == 1:
            direction[~valid] = band.axes[:, 0]
        if dimension == 2 and not self.stage.seam:
            direction = self.frames[core, :, 2].copy()
            valid[:] = True
        if dimension == 1:
            valid[:] = True
        path_distance = cKDTree(self.points[ray_core]).query(self.points[core])[0]
        residual = path_distance / self.spacing[core]
        if dimension == 3:
            residual = np.where(np.isin(core, ball), -0.5, -0.1)
        return Channel(seed, dimension, core, direction, valid, ball, band, bank, residual)

    def _outgoing(self, stop, incoming):
        bank = self.probe(stop)
        bands = self.decode(bank)
        if not bands or any(b.dimension != 1 for b in bands):
            return None
        live = np.concatenate([b.rays for b in bands])
        angles = self._angles(bank)
        out = live[(angles[live] @ (-incoming)) < self.cosine]
        if len(out) == 0 or len(components(angles[out], self.cosine, axial=False)) != 1:
            return None
        outward = unit(np.average(angles[out], axis=0, weights=bank.length[out]))
        if np.any(angles[live] @ outward <= -self.cosine):
            return None
        values, axes = spectrum(angles[out], bank.length[out])
        if values[1] >= TAU:
            return None
        return self.make_channel(stop, bank, Band(out, 1, values, axes))

    def _relay(self, channels):
        links = []
        examined = set()
        # Process each distinct physical terminal once on the initial channels.
        for j, channel in enumerate(list(channels)):
            if channel.dimension != 1:
                continue
            bank, idx = channel.readout, channel.band.rays
            ends = [(i, bank.anchor[i, bank.count[i]]) for i in idx if bank.hit_wall[i]]
            ordered = sorted(ends, key=lambda end: -bank.length[end[0]])
            for i, stop in ordered:
                if stop == channel.seed or stop in examined:
                    continue
                examined.add(int(stop))
                candidate = self._outgoing(stop, bank.heading[i, bank.count[i]])
                if candidate is not None:
                    links.append((j, len(channels)))
                    channels.append(candidate)
        return links

    def _merge_v02(self, channels, forced):
        parent = np.arange(len(channels))
        index = [[] for _ in range(self.n)]

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, b in forced:
            parent[root(a)] = root(b)
        for a, channel in enumerate(channels):
            overlaps = {}
            for j, q in enumerate(channel.ids):
                for b, k in index[q]:
                    if channels[b].dimension == channel.dimension:
                        overlaps.setdefault(b, []).append((j, k))
                index[q].append((a, j))
            for b, pairs in overlaps.items():
                other = channels[b]
                required = max(2, ceil(0.15 * min(len(channel.ids), len(other.ids))))
                if len(pairs) < required or root(a) == root(b):
                    continue
                if channel.dimension != 3:
                    x, y = np.asarray(pairs).T
                    valid = channel.valid_frame[x] & other.valid_frame[y]
                    if valid.sum() < 2:
                        continue
                    cosines = np.abs(np.einsum("ij,ij->i", channel.frame[x[valid]], other.frame[y[valid]]))
                    threshold = self.cosine if self.stage.seam else np.cos(np.deg2rad(35))
                    if np.median(cosines) < threshold:
                        continue
                parent[root(a)] = root(b)
        return np.array([root(i) for i in range(len(channels))])

    def fit(self, *, batch_size=8, random_state=0):
        if batch_size < 1:
            raise ValueError("Expected a positive batch size")
        if self.n < 3:
            return super().fit(batch_size=batch_size, random_state=random_state)
        self.ray_count = 0
        self.bridges.clear()
        rng = np.random.default_rng(random_state)
        cell_size = 6 * np.median(self.spacing)
        cells, strata = np.unique(np.floor((self.points - self.points.min(axis=0)) / cell_size),
                                  axis=0, return_inverse=True)
        rank = rng.permutation(self.n)
        cell_rank = rng.permutation(len(cells))
        channels = []
        claimed = np.zeros(self.n, dtype=bool)
        checked = np.zeros(self.n, dtype=bool)
        ball_owner = np.full(self.n, -1, dtype=int)
        extra = {}
        absorbed = 0
        seeds = 0
        while True:
            remaining = np.flatnonzero(~(claimed | checked))
            if not len(remaining):
                break
            ordered = remaining[np.lexsort((rank[remaining], cell_rank[strata[remaining]]))]
            first = np.r_[True, strata[ordered[1:]] != strata[ordered[:-1]]]
            selected = ordered[first][:batch_size]
            checked[selected] = True
            seeds += len(selected)
            for seed in selected:
                bank = self.probe(seed)
                bands = self.decode(bank)
                for band in bands:
                    if self.stage.absorb and band.dimension == 3:
                        witnesses = bank.anchor[band.rays, 1:]
                        witnesses = np.unique(witnesses[witnesses >= 0])
                        owner = ball_owner[witnesses]
                        valid = owner >= 0
                        if valid.any():
                            owners, counts = np.unique(owner[valid], return_counts=True)
                            best = counts.argmax()
                            if counts[best] > 0.5 * len(witnesses):
                                ball = self.tree.query_ball_point(self.points[seed], 1.8 * self.search_scale[seed])
                                core = self._reachable(ball, seed)
                                extra.setdefault(int(owners[best]), set()).update(core)
                                claimed[core] = True
                                absorbed += 1
                                continue
                    channel = self.make_channel(seed, bank, band)
                    if len(channel.ball):
                        ball_owner[channel.ball] = len(channels)
                    channels.append(channel)
                    claimed[channel.ids] = True
        initial_channels = len(channels)
        forced = self._relay(channels) if self.stage.relay else []
        groups = self._merge_v02(channels, forced)
        labels = np.full(self.n, -1, dtype=int)
        types = np.zeros(self.n, dtype=int)
        costs = np.full(self.n, np.inf)
        for i, channel in enumerate(channels):
            residual = channel.residual + 0.05 * (2 - channel.dimension)
            better = residual < costs[channel.ids]
            x = channel.ids[better]
            labels[x], types[x], costs[x] = groups[i], channel.dimension, residual[better]
            claimed[channel.ids] = True
            if i in extra:
                x = np.asarray(sorted(extra[i]))
                x = x[-0.3 < costs[x]]
                labels[x], types[x], costs[x] = groups[i], 3, -0.3
        known, unknown = np.flatnonzero(labels >= 0), np.flatnonzero(labels < 0)
        if len(known) and len(unknown):
            closest = known[cKDTree(self.points[known]).query(self.points[unknown])[1]]
            labels[unknown] = labels[closest]
            types[unknown] = types[closest]
        elif not len(known):
            labels = np.arange(self.n)
        labels = np.unique(labels, return_inverse=True)[1]
        stats = {"seeds": seeds, "rays": self.ray_count, "channels": len(channels),
                 "volume_channels": sum(c.dimension == 3 for c in channels),
                 "initial_channels": initial_channels, "relays": len(forced),
                 "absorbed": absorbed, "escape_edges": len(set(self.bridges))}
        return Fit(labels[self.inverse], types[self.inverse], claimed[self.inverse],
                   claimed[self.inverse], stats)
