"""Waveguide-HD as an extension of the active V1 entry point."""
from dataclasses import replace
from pathlib import Path

import numpy as np

from waveguide._engine.native import Kernel, compile_kernel
from waveguide._engine.release import WaveguideV1
from waveguide._engine.solid import GeometryKernel, compile_geometry
from waveguide._engine.surface import SurfaceStage
from waveguide._engine.waveguide_v1 import build_kernel

from .geometry import Neighborhood, local_chart
from .merge import PrincipalAngleMerger
from .model import Config, Waveguide
from .oracle import RobustDistanceOracle
from .protocols import Channels, Prediction


def exact_three_space(points, *, keep_xyz=False):
    if keep_xyz and points.shape[1] == 3:
        return points
    centered = points - points.mean(axis=0)
    _, values, axes = np.linalg.svd(centered, full_matrices=False)
    if len(values) >= 4 and values[3] > 2e-10 * max(values[0], 1e-15):
        return None
    frame = centered @ axes[:3].T
    for j in range(frame.shape[1]):
        v = frame[:, j]
        significant = np.flatnonzero(np.abs(v) >= .25 * np.abs(v).max())
        if len(significant) and v[significant[0]] < 0:
            frame[:, j] *= -1.
    # Quantize the compatibility coordinates at floating-point geometry scale,
    # so a round-trip isometry does not change an exact KD-tree distance tie.
    _, exponent = np.frexp(np.abs(frame).max())
    step = np.ldexp(1., int(exponent) - 32)
    frame = np.rint(frame / step) * step
    return np.pad(frame, ((0, 0), (0, 3 - frame.shape[1])))


def center_in_normal_space(index, max_rank, gain=.60):
    x = index.points
    frames, rank, _ = local_chart(index, min(18, index.k), max_rank, .15)
    delta = x[index.neighbors[:, :12]] - x[:, None]
    radius = np.maximum(index.pitch[:, None], 1e-14)
    weight = np.exp(-.6 * (index.distance[:, :12] / radius) ** 2)
    mean = (weight[:, :, None] * delta).sum(axis=1) / np.maximum(weight.sum(axis=1, keepdims=True), 1e-14)
    coefficient = np.einsum("nd,ndk->nk", mean, frames)
    coefficient *= np.arange(coefficient.shape[1])[None] < rank[:, None]
    normal = mean - np.einsum("nk,ndk->nd", coefficient, frames)
    length = np.linalg.norm(normal, axis=1)
    normal *= np.minimum(1., index.pitch / np.maximum(length, 1e-14))[:, None]
    return x + gain * normal


class GeometricCore:
    """R^D tracking and certified edges, with a V1 fast path in exact 3-space."""

    def __init__(self, cache, *, max_rank=4, xyz_compatibility=True, keep_xyz=False,
                 normal_bound=None, line_continuation=True):
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        if max_rank < 1 or (normal_bound is not None and
                            (normal_bound < 0 or not np.isfinite(normal_bound))):
            raise ValueError("Expected a positive rank and a finite nonnegative thickness bound")
        self.max_rank = max_rank
        self.xyz_compatibility = xyz_compatibility
        self.keep_xyz = keep_xyz
        self.normal_bound = normal_bound
        self.line_continuation = line_continuation

    def track(self, index, support, seed):
        direct_xyz = self.keep_xyz or getattr(support, "stats", {}).get("rejected", 1) == 0
        xyz = (exact_three_space(index.points, keep_xyz=direct_xyz)
               if self.xyz_compatibility and type(support) is RobustDistanceOracle
               and self.normal_bound is None else None)
        if xyz is not None:
            trace = build_kernel("native_trace.c", self.cache, compile_kernel, Kernel)
            geometry = build_kernel("spatial.cpp", self.cache, compile_geometry, GeometryKernel)
            model = WaveguideV1(xyz, kernel=trace, geometry_kernel=geometry, frame_kernel=geometry,
                                stage=SurfaceStage(False, False), volume_aabb=True,
                                reuse_relay_geometry=True)
            raw = model.fit(random_state=seed + 2718)
            result = model.refine(raw, SurfaceStage())
            stats = {**result.stats, "core_path": "V1 exact three-space"}
            return Channels(result.dimensions, stats, native_labels=result.labels)
        config = replace(Config(), max_rank=self.max_rank, local_neighbors=12, dimension_ratio=.10,
                         normal_bound=self.normal_bound)
        model = Waveguide(index.points, config, index=index, oracle=support)
        result = model.readout(reciprocal_relay=True, line_continuation=self.line_continuation)
        result.stats["core_path"] = "HD angular tracking"
        return result


class WaveguideHD:
    def __init__(self, core, support=None, merger=None, *, index_factory=None, smooth=False):
        self.core = core
        self.support = support if support is not None else RobustDistanceOracle()
        self.merger = merger if merger is not None else PrincipalAngleMerger()
        self.index_factory = index_factory if index_factory is not None else Neighborhood
        self.smooth = smooth

    def fit(self, points, *, seed=0, force_assignment=False):
        x = np.asarray(points, dtype=float)
        if (x.ndim != 2 or x.shape[1] == 0 or not len(x) or not np.isfinite(x).all()):
            raise ValueError("Expected a finite nonempty array of N by D coordinates")
        if len(x) < 3:
            labels = np.arange(len(x), dtype=int) if force_assignment else np.full(len(x), -1)
            return Prediction(labels, np.zeros(len(x), dtype=int), {}, np.zeros(len(x), dtype=bool), x)
        initial = self.index_factory(x)
        seeds = np.asarray(self.support.seed_mask(initial), dtype=bool)
        if seeds.shape != (len(x),):
            raise ValueError("SupportOracle.seed_mask must return a boolean vector of length N")
        ids = np.flatnonzero(seeds)
        stats = dict(getattr(self.support, "stats", {}))
        moved = x.copy()
        affinity = None
        if len(ids) < 3:
            ids = np.empty(0, dtype=int)
            labels, dims = np.empty(0, dtype=int), np.empty(0, dtype=int)
        else:
            index = initial if seeds.all() else self.index_factory(x[ids])
            if self.smooth and exact_three_space(index.points) is None:
                moved[ids] = center_in_normal_space(index, getattr(self.core, "max_rank", 4))
                index = self.index_factory(moved[ids])
            readout = self.core.track(index, self.support, seed)
            labels, dims = self.merger.merge(readout, index)
            stats.update(readout.stats)
            stats["index"] = index.backend
            if seeds.all():
                affinity = readout.affinity
        full, types = self.merger.assign(moved, ids, labels, dims, force=force_assignment)
        stats["foreground_seeds"] = len(ids)
        return Prediction(full, types, stats, seeds, moved, affinity=affinity)
