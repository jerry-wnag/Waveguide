"""Public entry points for the frozen native and portable engines."""

import os
from pathlib import Path

import numpy as np

from ._engine.hd.pipeline import GeometricCore, WaveguideHD as _HDPipeline
from ._engine.hd.protocols import Prediction, WaveguideCore
from ._engine.native import Kernel, compile_kernel
from ._engine.release import WaveguideV1 as _NativeEstimator
from ._engine.solid import GeometryKernel, compile_geometry
from ._engine.surface import SurfaceStage
from ._engine.waveguide_v1 import build_kernel
from .support_oracle import RobustDistanceOracle


def _cache_directory(cache):
    if cache is None:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        cache = base / "waveguide"
    path = Path(cache)
    path.mkdir(parents=True, exist_ok=True)
    return path


class WaveguideHD(_HDPipeline):
    """Fit point clouds in any ambient dimension through the HD pipeline."""

    def __init__(self, *, cache=None, portable=False, smooth=False, reject_noise=True,
                 max_rank=4, normal_bound=None, support=None, merger=None, index_factory=None):
        core = GeometricCore(_cache_directory(cache), max_rank=max_rank,
                             xyz_compatibility=not portable, keep_xyz=not reject_noise,
                             normal_bound=normal_bound)
        if support is None:
            support = RobustDistanceOracle(reject=reject_noise)
        super().__init__(core, support, merger, index_factory=index_factory, smooth=smooth)


class WaveguideV1:
    """Replay native V1 on XYZ data with full point assignment."""

    def __init__(self, *, cache=None, soft_shell=False, intersection_fragments=False):
        self.cache = _cache_directory(cache)
        self.soft_shell = soft_shell
        self.intersection_fragments = intersection_fragments

    def fit(self, points, *, seed=0, workers=1):
        xyz = np.asarray(points, dtype=float)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError("WaveguideV1 expects a nonempty, finite N by 3 point array")
        trace = build_kernel("native_trace.c", self.cache, compile_kernel, Kernel)
        geometry = build_kernel("spatial.cpp", self.cache, compile_geometry, GeometryKernel)
        model = _NativeEstimator(
            xyz, kernel=trace, geometry_kernel=geometry, frame_kernel=geometry,
            stage=SurfaceStage(False, False), volume_aabb=True, reuse_relay_geometry=True,
            soft_shell=self.soft_shell, intersection_fragments=self.intersection_fragments,
        )
        result = model.fit(random_state=seed + 2718, workers=workers)
        return model.refine(result, SurfaceStage())


Waveguide = WaveguideHD

__all__ = ["GeometricCore", "Prediction", "Waveguide", "WaveguideCore",
           "WaveguideHD", "WaveguideV1"]
