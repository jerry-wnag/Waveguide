"""Experimental geometric bounds for fixed-identity bounded perturbations.

These helpers do not certify a physical solid, a point's class, or a repeat run
of Waveguide.  ``U`` bounds every modeled point's Euclidean displacement; it
is not estimated from local sampling spacing.  The inequalities in the
documentation hold over exact real arithmetic.  This implementation uses
ordinary float64 arithmetic, not verified interval arithmetic.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _points(points: np.ndarray) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3 or len(array) < 3:
        raise ValueError("Expected a fixed-identity point array with shape (n, 3), n >= 3")
    if not np.isfinite(array).all():
        raise ValueError("Point coordinates must be finite")
    return array


def _budget(U: float | None) -> float:
    if U is None or not np.isscalar(U):
        raise ValueError("A known finite nonnegative displacement bound U is required")
    value = float(U)
    if not np.isfinite(value) or value < 0:
        raise ValueError("A known finite nonnegative displacement bound U is required")
    return value


def spacing_envelope(
    points: np.ndarray,
    U: float | None,
    indices: np.ndarray | None = None,
) -> dict:
    """Bound WG's default base and ChordProbe calibrated local spacing.

    Parameters
    ----------
    points
        Already distinct points with fixed correspondence under perturbation.
        Actual duplicate inputs are rejected because Waveguide removes them
        before computing spacing.  No assumption about physical occupancy is
        made.  For exact agreement with the production statistic at U=0,
        pass the model's actual ``model.points`` order (np.unique sorts it):
        cKDTree's choice among tied neighbors can depend on input order.
    U
        Known common upper bound on each point's Euclidean displacement.
        ``None`` raises ValueError so a caller can explicitly abstain.
    indices
        Optional one-dimensional integer array selecting seed identities.  The
        pitch and population checks still use the whole point cloud.

    Returns
    -------
    dict
        ``observed_base``, ``observed_calibrated``, ``lower``, ``upper``, and
        ``calibration_excluded`` are arrays in ``indices`` order.
        ``population_stable`` is one global bool: min_pair_distance > 2 * U.
        If false, the formal fixed-population bounds are still returned, but
        they are NOT bounds on a pipeline whose np.unique can merge points.
        ``indices`` and ``min_pair_distance`` record that scope explicitly.

    Notes
    -----
    The base statistic is the median of the second-other-neighbor distances
    of a seed and its nearest min(3, n-1) other points.  Individual pairwise
    distances, and hence each fixed point's ranked distances, change by at
    most 2*U.  The outer nearest-neighbor identities need not stay fixed.

    Let R be the observed third-other-neighbor distance (or the last other
    distance for n < 4).  Every possible true outer neighbor is in the
    observed ball of radius R + 4*U.  Taking the smallest/largest required
    number of pitch bounds from this superset bounds every possible median.

    ChordProbe calibration only increases the base spacing.  For n >= 9 its
    replacement is at most the eighth-other-neighbor distance.  Calibration
    is impossible if max(0, d2-2*U) > .23*(d8+2*U); otherwise the upper bound
    includes d8+2*U.  At U=0 the exact observed calibrated value is returned.
    This covers the current default spacing formulas, not arbitrary future
    changes to them or to preprocessing.
    """
    array = _points(points)
    budget = _budget(U)
    count = len(array)
    if indices is None:
        selected = np.arange(count, dtype=np.int64)
    else:
        selected = np.asarray(indices)
        if selected.ndim != 1 or selected.dtype.kind not in "iu":
            raise ValueError("indices must be a one-dimensional integer array")
        if np.any(selected < 0) or np.any(selected >= count):
            raise ValueError("indices must refer to existing point identities")
        selected = selected.astype(np.int64, copy=False)

    tree = cKDTree(array)
    distances, neighbors = tree.query(array, k=min(9, count))
    minimum = float(distances[:, 1].min())
    if minimum <= 0:
        raise ValueError("points must already be distinct; duplicate identity handling is unspecified")
    if not np.isfinite(distances).all():
        raise ValueError("Point distances exceed the supported float64 range")
    stable = bool(minimum > 2.0 * budget)
    pitch = distances[:, 2]
    outer_count = min(4, count)
    other_count = outer_count - 1
    observed_base = np.median(pitch[neighbors[:, :outer_count]], axis=1)
    observed_calibrated = observed_base.copy()
    clustered = np.zeros(count, dtype=bool)
    if count >= 9:
        small = distances <= .23 * distances[:, [-1]]
        first = np.where(~small, distances, np.inf).min(axis=1)
        last = np.where(small, distances, 0.0).max(axis=1)
        clustered = (
            (small.sum(axis=1) >= 3)
            & (first >= 4.0 * last)
            & (observed_base < .40 * first)
        )
        observed_calibrated[clustered] = first[clustered]

    if budget == 0:
        exact = observed_calibrated[selected].copy()
        return {
            "indices": selected.copy(),
            "observed_base": observed_base[selected],
            "observed_calibrated": exact.copy(),
            "lower": exact.copy(),
            "upper": exact.copy(),
            "population_stable": stable,
            "min_pair_distance": minimum,
            "calibration_excluded": ~clustered[selected],
        }

    pitch_lower = np.maximum(0.0, pitch - 2.0 * budget)
    pitch_upper = pitch + 2.0 * budget
    lower = np.empty(len(selected), dtype=np.float64)
    upper = np.empty(len(selected), dtype=np.float64)
    for row, seed in enumerate(selected):
        radius = distances[seed, other_count] + 4.0 * budget
        candidate = np.asarray(
            tree.query_ball_point(array[seed], np.nextafter(radius, np.inf)),
            dtype=np.int64,
        )
        # The union also avoids omitting an observed boundary neighbor solely
        # because query_ball_point and query rounded a distance differently.
        candidate = np.union1d(candidate, neighbors[seed, :outer_count])
        candidate = candidate[candidate != seed]
        smallest = np.sort(pitch_lower[candidate])[:other_count]
        largest = np.sort(pitch_upper[candidate])[-other_count:]
        lower[row] = np.median(np.r_[pitch_lower[seed], smallest])
        upper[row] = np.median(np.r_[pitch_upper[seed], largest])

    excluded = np.ones(len(selected), dtype=bool)
    if count >= 9:
        second_lower = np.maximum(0.0, distances[selected, 2] - 2.0 * budget)
        eighth_upper = distances[selected, 8] + 2.0 * budget
        excluded = second_lower > .23 * eighth_upper
        upper = np.where(excluded, upper, np.maximum(upper, eighth_upper))

    return {
        "indices": selected.copy(),
        "observed_base": observed_base[selected],
        "observed_calibrated": observed_calibrated[selected],
        "lower": lower,
        "upper": upper,
        "population_stable": stable,
        "min_pair_distance": minimum,
        "calibration_excluded": excluded,
    }


def tetra_geometry(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return incenter and inradius arrays for tetrahedra of shape (m, 4, 3).

    Areas opposite each vertex supply its incenter weight.  Inradius is
    abs(det(edge_vectors)) divided by the sum of doubled face areas.  A
    degenerate tetrahedron has radius zero and uses the vertex mean as an
    explicitly non-certified placeholder center.  In particular, replacing
    r-U by zero when r<U never certifies this center's membership in a true
    perturbed hull.  Coordinates are scaled internally to avoid unnecessary
    overflow, but this remains float64 computation, not an interval proof.
    """
    array = np.asarray(vertices, dtype=np.float64)
    if array.ndim != 3 or array.shape[1:] != (4, 3):
        raise ValueError("Expected tetrahedron vertices with shape (m, 4, 3)")
    if not np.isfinite(array).all():
        raise ValueError("Tetrahedron vertices must be finite")
    edges = array[:, 1:] - array[:, :1]
    if not np.isfinite(edges).all():
        raise ValueError("Tetrahedron coordinate range exceeds float64")
    scale = np.max(np.abs(edges), axis=(1, 2))
    safe_scale = np.where(scale > 0, scale, 1.0)
    normalized = edges / safe_scale[:, None, None]
    a, b, c = normalized.transpose(1, 0, 2)
    faces = np.column_stack((
        np.linalg.norm(np.cross(b - a, c - a), axis=1),
        np.linalg.norm(np.cross(b, c), axis=1),
        np.linalg.norm(np.cross(c, a), axis=1),
        np.linalg.norm(np.cross(a, b), axis=1),
    ))
    total = faces.sum(axis=1)
    determinant = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c)))
    usable = (total > 0) & (determinant > 0)
    radii = np.zeros(len(array), dtype=np.float64)
    centers = array[:, 0] + safe_scale[:, None] * normalized.sum(axis=1) / 4.0
    radii[usable] = safe_scale[usable] * determinant[usable] / total[usable]
    weights = faces[usable, 1:] / total[usable, None]
    centers[usable] = array[usable, 0] + safe_scale[usable, None] * np.einsum(
        "ni,nij->nj", weights, normalized[usable]
    )
    return centers, radii
