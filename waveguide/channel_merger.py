"""Portable assignment, with native seam and shell policies in WaveguideV1."""

from ._engine.hd.merge import PrincipalAngleMerger
from ._engine.hd.protocols import ChannelMerger
from ._engine.surface import SurfaceStage

__all__ = ["ChannelMerger", "PrincipalAngleMerger", "SurfaceStage"]
