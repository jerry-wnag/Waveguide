"""Mixed-intrinsic-dimensional point-cloud clustering."""

from .channel_merger import ChannelMerger, PrincipalAngleMerger
from .core import GeometricCore, Waveguide, WaveguideCore, WaveguideHD, WaveguideV1
from .spatial_index import Neighborhood, SpatialIndex
from .support_oracle import Capture, Forward, RobustDistanceOracle, SupportOracle

__all__ = [
    "Capture", "ChannelMerger", "Forward", "GeometricCore", "Neighborhood",
    "PrincipalAngleMerger", "RobustDistanceOracle", "SpatialIndex", "SupportOracle",
    "Waveguide", "WaveguideCore", "WaveguideHD", "WaveguideV1",
]
