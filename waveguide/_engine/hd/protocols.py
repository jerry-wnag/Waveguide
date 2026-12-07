"""Replaceable search, support, tracking and assignment interfaces."""
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class SpatialIndex(Protocol):
    points: np.ndarray
    neighbors: np.ndarray
    distance: np.ndarray
    pitch: np.ndarray
    k: int
    backend: str

    def knn(self, k: int) -> tuple[np.ndarray, np.ndarray]: ...
    def local(self, seed: int, radius: float) -> np.ndarray: ...


@dataclass
class Forward:
    """A batch of candidate captures that passed the inertial cone."""

    previous: np.ndarray
    candidates: np.ndarray
    valid: np.ndarray
    cost: np.ndarray
    pitch: np.ndarray
    seed_position: np.ndarray
    step_number: int


@dataclass
class Capture:
    follows: np.ndarray
    anchors: np.ndarray
    centers: np.ndarray
    counts: np.ndarray


class SupportOracle(Protocol):
    def seed_mask(self, index: SpatialIndex) -> np.ndarray: ...
    def advance(self, request: Forward) -> Capture: ...
    def supports(self, query: np.ndarray, evidence: np.ndarray, epsilon: float) -> np.ndarray: ...


@dataclass
class Channels:
    dimensions: np.ndarray
    stats: dict
    native_labels: np.ndarray | None = None
    affinity: object = None
    witnessed: object = None
    frames: np.ndarray | None = None


@dataclass
class Prediction:
    labels: np.ndarray
    dimensions: np.ndarray
    stats: dict
    seed_mask: np.ndarray
    coordinates: np.ndarray
    affinity: object = None


class WaveguideCore(Protocol):
    def track(self, index: SpatialIndex, support: SupportOracle, seed: int) -> Channels: ...


class ChannelMerger(Protocol):
    def merge(self, channels: Channels, index: SpatialIndex) -> tuple[np.ndarray, np.ndarray]: ...
    def assign(self, points: np.ndarray, seed_ids: np.ndarray, labels: np.ndarray,
               dimensions: np.ndarray, *, force: bool = False) -> tuple[np.ndarray, np.ndarray]: ...
