"""Frozen Proposition 2: directional-covering error certificate.

This module computes the exact finite-template covering cosine for the frozen
28-direction stencil and the corresponding support-function error budget.
It does not infer that witnesses belong to one physical object. That premise
must be supplied as an independently justified eta bound; synthetic truth is
used only by offline validation code to audit the premise.
"""

import numpy as np
from scipy.spatial import ConvexHull

from waveguide._engine.waveguide_v02 import directions, unit


def spherical_covering_cosine(vectors=None):
    """Return cos(delta), where delta is the spherical covering radius.

    For a finite unit-vector set whose convex hull contains the origin,
    min_{||w||=1} max_i w dot u_i is the centered inradius of that hull.
    The frozen 28-direction set has an origin-containing hull.
    """
    values = directions(28) if vectors is None else np.asarray(vectors, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or len(values) < 4:
        raise ValueError("Expected at least four 3D direction vectors")
    if not np.isfinite(values).all():
        raise ValueError("Directions must be finite")
    values = unit(values)
    hull = ConvexHull(values)
    normals = hull.equations[:, :3]
    offsets = hull.equations[:, 3]
    norm = np.linalg.norm(normals, axis=1)
    if np.any(norm <= 0) or np.any(offsets >= 0):
        raise ValueError("Direction hull must strictly contain the origin")
    cosine = float(np.min(-offsets / norm))
    if not 0.0 < cosine < 1.0:
        raise ValueError("Invalid spherical covering cosine")
    return cosine


FROZEN_28_COS_DELTA = spherical_covering_cosine()
FROZEN_28_DELTA_DEGREES = float(np.degrees(np.arccos(FROZEN_28_COS_DELTA)))


def proposition2_radius(lambda_radius, epsilon_occ, eta, r_required=0.0, cos_delta=None):
    """Worst-case guaranteed ball radius from frozen Proposition 2.

    R = lambda*cos(delta) - epsilon_occ - eta. If r_required is supplied,
    return the remaining margin above that required radius. Negative values
    mean no positive certificate at the requested radius.
    """
    lam = float(lambda_radius)
    eps = float(epsilon_occ)
    error = float(eta)
    required = float(r_required)
    cosine = FROZEN_28_COS_DELTA if cos_delta is None else float(cos_delta)
    if not np.isfinite([lam, eps, error, required, cosine]).all():
        raise ValueError("Proposition 2 inputs must be finite")
    if lam < 0 or eps < 0 or error < 0 or required < 0 or not 0 < cosine <= 1:
        raise ValueError("Invalid nonnegative radius/error or covering cosine")
    return lam * cosine - eps - error - required


def proposition2_max_error(lambda_radius, epsilon_occ, r_required=0.0, cos_delta=None):
    """Largest eta allowed by Proposition 2 for the requested ball radius."""
    return proposition2_radius(lambda_radius, epsilon_occ, 0.0,
                               r_required=r_required, cos_delta=cos_delta)

