"""The v0.1 estimator with an observed-direction, merge-only 1D relay."""
from dataclasses import dataclass
from math import ceil

import numpy as np

from waveguide._engine.baseline.waveguide import ProbeConfig, Waveguide, unit
from waveguide._engine.waveguide_v02 import SphericalWaveguide, Stage


@dataclass(frozen=True)
class Endpoint:
    point: int
    previous: int
    chord: tuple[float, float, float]
    length: float


@dataclass(frozen=True)
class Relay:
    start_seed: int
    terminal: int
    previous: int
    target_seed: int
    witnesses: tuple[int, int]
    launch_steps: int


class Waveguide015(Waveguide):
    """Leave v0.1 detection, coverage and assignment intact; coarsen 1D components."""

    def __init__(self,points,config=ProbeConfig(),*,reuse_relay_geometry=False,**kwargs):
        super().__init__(points,config=config,**kwargs)
        self.reuse_relay_geometry=reuse_relay_geometry

    def fit(self, **kwargs):
        self.endpoints = {}
        self.relay_proposals = []
        self.relay_stats = {"relay_checks": 0, "relay_rays": 0, "relay_edges": 0}
        result = super().fit(**kwargs)
        result.stats.update(self.relay_stats)
        return result

    def _line(self, seed, half, width, confidence):
        channel = super()._line(seed, half, width, confidence)
        if channel is None or not hasattr(self, "endpoints"):
            return channel
        accepted = set(channel.core)
        frontier = []
        max_arclength = 2 * self.config.aspect * self.spacing[seed]
        max_steps = ceil(4 * self.config.aspect)
        for ray in half.values():
            if (len(ray.anchors) < 3 or len(ray.anchors) - 1 >= max_steps
                    or ray.length >= max_arclength):
                continue
            a, b = ray.anchors[-2:]
            if a in accepted and b in accepted:
                chord = tuple(unit(self.points[b] - self.points[a]))
                frontier.append(Endpoint(b, a, chord, ray.length))
        self.endpoints[id(channel)] = frontier
        return channel

    def _merge(self, channels):
        groups = super()._merge(channels)
        if not hasattr(self, "endpoints"):
            return groups
        lines = [i for i, c in enumerate(channels) if c.dimension == 1]
        if len({groups[i] for i in lines}) < 2:
            return groups

        point_index = [{} for _ in range(self.n)]
        for i in lines:
            channel = channels[i]
            for q, tangent in zip(channel.core, channel.directions):
                point_index[q][i] = tangent

        parent = np.arange(len(channels))

        def root(index):
            index = groups[index]
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        settings = ProbeConfig(neighbors=self.config.neighbors, aspect=5.5,
                               cone_degrees=self.config.cone_degrees,
                               minimum_gap=self.config.minimum_gap)
        stage=Stage(witnessed_angles=True)
        if self.reuse_relay_geometry:
            decoder=SphericalWaveguide.reuse_geometry(self,stage,settings)
        else:
            decoder=SphericalWaveguide(self.points,stage,settings)
        seeds = [(i, stop) for i in lines for stop in self.endpoints[id(channels[i])]]
        seeds.sort(key=lambda item: (-item[1].length, item[0], item[1].point))
        cached = {}
        for i, stop in seeds:
            # Share reads across overlapping source channels near the same physical tip.
            key = (stop.previous, stop.point)
            if key not in cached:
                cached[key] = decoder._outgoing(stop.point, np.asarray(stop.chord))
                self.relay_stats["relay_checks"] += 1
            outgoing = cached[key]
            if outgoing is None:
                continue
            targets = {}
            for ray in outgoing.band.rays:
                bank = outgoing.readout
                path = bank.anchor[ray, :bank.count[ray] + 1]
                for a, b in zip(path[1:-1], path[2:]):
                    if b == stop.previous or a == stop.previous:
                        continue
                    chord = unit(self.points[b] - self.points[a])
                    for j in point_index[a].keys() & point_index[b].keys():
                        if root(i) == root(j):
                            continue
                        aligned = min(abs(point_index[a][j] @ chord), abs(point_index[b][j] @ chord))
                        if aligned >= self.cosine:
                            targets.setdefault(root(j), (j, (int(a), int(b)), int(bank.count[ray])))
            if len(targets) != 1:
                continue
            target, (j, witnesses, steps) = next(iter(targets.items()))
            parent[target] = root(i)
            self.relay_proposals.append(
                Relay(int(channels[i].seed), int(stop.point), int(stop.previous),
                      int(channels[j].seed), witnesses, steps))
        self.relay_stats["relay_rays"] = decoder.ray_count
        self.relay_stats["relay_edges"] = len(self.relay_proposals)
        return np.array([root(i) for i in range(len(channels))])
