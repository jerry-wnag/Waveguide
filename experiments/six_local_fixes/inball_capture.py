"""Read-only capture of actual Waveguide inball candidates.

This experiment module does not alter the production implementation or its
decisions.  Endpoint provenance freezes the observed segment IDs and interpolation
weights.  It describes the corresponding convex combinations under perturbation,
not the endpoints obtained by rerunning the adaptive trace.

Only one serial decode/fit worker may use a context.  A normal ``fit(workers=1)``
uses a worker thread, which is supported; another executing thread is rejected.
The context temporarily patches two functions in ``chords`` and restores them even
after an exception.  Do not use it alongside unrelated Waveguide computations.
"""
from threading import Lock, get_ident

import numpy as np

from waveguide._engine import chords


_CAPTURE_LOCK = Lock()
_ACTIVE_CAPTURE = None


def _endpoint_provenance(model, origin, bank, radius):
    """Replay the endpoint arithmetic exactly, retaining its raw-point support."""
    anchor = model.points[origin]
    hits, ids, weights, valid = [], [], [], []
    for i, count in enumerate(bank.count):
        if count < 2:
            continue
        support = bank.anchor[i, :count + 1]
        path = model.points[support] - anchor
        scale = np.linalg.norm(path, axis=1)
        crossing = np.flatnonzero(scale >= radius)
        if not len(crossing):
            continue
        j = int(crossing[0])
        if j == 0:
            continue
        a = path[j - 1]
        ds = path[j] - a
        ab = a @ ds
        c = ds @ ds
        t = (-ab + np.sqrt(max(0., ab**2 + c * (radius * radius - a @ a)))) / c
        q = a + t * ds
        if len(hits) == 0 or np.max(np.asarray(hits) @ q) < radius * radius * np.cos(np.deg2rad(5)):
            pair = np.asarray(support[j - 1:j + 1], dtype=np.int64)
            hits.append(q)
            ids.append(pair)
            weights.append(t)
            valid.append(bool(np.isfinite(t) and 0. <= t <= 1.
                              and np.all((pair >= 0) & (pair < len(model.points)))
                              and np.isfinite(q).all()))
    return (np.asarray(hits).reshape(-1, 3),
            np.asarray(ids, dtype=np.int64).reshape(-1, 2),
            np.asarray(weights, dtype=float), np.asarray(valid, dtype=bool))


def _inball_geometry(origin, tetrahedra):
    """Evaluate the same geometry as the production inball function, for all rows."""
    a, b, c = tetrahedra.transpose(1, 0, 2)
    areas = np.column_stack((np.linalg.norm(np.cross(b, c), axis=1),
                             np.linalg.norm(np.cross(c, a), axis=1),
                             np.linalg.norm(np.cross(a, b), axis=1),
                             np.linalg.norm(np.cross(b-a, c-a), axis=1)))
    total = areas.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        radii = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c))) / total
        weights = areas[:, :3] / total[:, None]
        centers = origin + np.einsum("ni,nij->nj", weights, tetrahedra)
    x = chords.unit(a)
    y = chords.unit(b - np.einsum("ij,ij->i", b, x)[:, None] * x)
    frame = np.stack((x, y, np.cross(x, y)), axis=1)
    stencil = np.einsum("ki,nij->nkj", chords.directions(28), frame)
    queries = centers[:, None] + (.96 * radii)[:, None, None] * stencil
    return centers, radii, queries


class InballCapture:
    """Capture actual candidates while preserving nominal calls and diagnostics.

    ``records`` contains one dictionary per actual ``inball_test`` invocation.
    All indices refer to the recorded ``points`` array, i.e. the probe's sorted
    unique input.  The caller owns any mapping back to an original input order.

    ``nominal_pass`` is true only for a candidate that the original invocation
    actually tested and whose original support oracle passed.  Untested candidates
    are false, even if the independent KD-tree evaluation would have passed.
    ``kd_nominal_pass`` separately describes that diagnostic evaluation of all rows.
    ``provenance_valid`` must be required by any later certificate; weights are
    never clipped into [0, 1].  This class itself issues no physical membership or
    volume certificate.
    """

    def __init__(self):
        self.records = []
        self._thread = None
        self._context = None
        self._entered = False
        self._original_endpoints = None
        self._original_inball = None

    def __enter__(self):
        global _ACTIVE_CAPTURE
        with _CAPTURE_LOCK:
            if _ACTIVE_CAPTURE is not None or self._entered:
                raise RuntimeError("InballCapture contexts cannot be nested or concurrent")
            _ACTIVE_CAPTURE = self
            self._entered = True
            self._thread = None
            self._context = None
            self._original_endpoints = chords.endpoints
            self._original_inball = chords.inball_test
            chords.endpoints = self._capture_endpoints
            chords.inball_test = self._capture_inball
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        global _ACTIVE_CAPTURE
        with _CAPTURE_LOCK:
            if self._entered:
                chords.endpoints = self._original_endpoints
                chords.inball_test = self._original_inball
                self._entered = False
                self._context = None
                _ACTIVE_CAPTURE = None
        return False

    def _check_thread(self):
        current = get_ident()
        with _CAPTURE_LOCK:
            if not self._entered or _ACTIVE_CAPTURE is not self:
                raise RuntimeError("InballCapture is not active")
            if self._thread is None:
                self._thread = current
            elif current != self._thread:
                raise RuntimeError("InballCapture requires a single serial execution thread")

    def _capture_endpoints(self, model, origin, bank, r):
        self._check_thread()
        result = self._original_endpoints(model, origin, bank, r)
        replay, ids, weights, valid = _endpoint_provenance(model, origin, bank, r)
        if not np.array_equal(result, replay, equal_nan=True):
            raise AssertionError("Endpoint provenance replay differs from the production result")
        lookup = {row.tobytes(): i for i, row in enumerate(replay)}
        if len(lookup) != len(replay):
            raise AssertionError("Endpoint provenance is not uniquely identifiable")
        self._context = {
            "points": model.points, "tree": model.tree, "seed": int(origin),
            "origin": model.points[origin].copy(), "endpoint_lookup": lookup,
            "endpoint_ids": ids, "endpoint_t": weights, "endpoint_valid": valid,
            "probe_radius": float(r),
        }
        return result

    def _capture_inball(self, near, origin, tetrahedra, eps,
                        min_radius_ratio=1.18, diagnostics=None):
        self._check_thread()
        context = self._context
        if context is None or not np.array_equal(origin, context["origin"]):
            raise RuntimeError("Inball capture requires matching endpoint provenance")
        endpoint_indices = []
        for tetrahedron in tetrahedra:
            try:
                endpoint_indices.append([context["endpoint_lookup"][row.tobytes()]
                                         for row in tetrahedron])
            except KeyError as exc:
                raise RuntimeError("Inball vertex has no captured endpoint provenance") from exc
        endpoint_indices = np.asarray(endpoint_indices, dtype=np.int64).reshape(-1, 3)

        # Preserve the actual near calls, their order and their return values.
        # No additional call to a potentially stateful support oracle is made.
        calls = []

        def observed_near(points, radius):
            result = near(points, radius)
            calls.append((np.asarray(points).copy(),
                          np.asarray(result, dtype=bool).reshape(-1, 28).all(axis=1)))
            return result

        returned_pass = self._original_inball(
            observed_near, origin, tetrahedra, eps,
            min_radius_ratio=min_radius_ratio, diagnostics=diagnostics)

        centers, radii, queries = _inball_geometry(origin, tetrahedra)
        finite_queries = np.isfinite(queries).all(axis=(1, 2))
        distances = np.full((len(tetrahedra), 28), np.inf)
        if finite_queries.any():
            distances[finite_queries] = context["tree"].query(
                queries[finite_queries].reshape(-1, 3))[0].reshape(-1, 28)
        radius_gate = radii >= min_radius_ratio * eps
        eligible = np.flatnonzero(radius_gate)
        order = eligible[np.argsort(-radii[eligible], kind="stable")]
        tested = np.zeros(len(tetrahedra), dtype=bool)
        oracle_pass = np.zeros(len(tetrahedra), dtype=bool)
        offset = 0
        for points, passed in calls:
            indices = order[offset:offset + len(passed)]
            if len(indices) != len(passed):
                raise AssertionError("Captured oracle calls do not match the candidate order")
            if not np.array_equal(points, queries[indices].reshape(-1, 3), equal_nan=True):
                raise AssertionError("Captured stencil differs from the production queries")
            tested[indices] = True
            oracle_pass[indices] = passed
            offset += len(passed)
        nominal_pass = tested & oracle_pass & radius_gate
        if bool(returned_pass) != bool(nominal_pass.any()):
            raise AssertionError("Captured actual candidate passes disagree with the original decision")

        ids = context["endpoint_ids"][endpoint_indices]
        weights = context["endpoint_t"][endpoint_indices]
        provenance_valid = context["endpoint_valid"][endpoint_indices].all(axis=1)
        vertices = np.concatenate((
            np.broadcast_to(origin, (len(tetrahedra), 1, 3)),
            origin + tetrahedra), axis=1)
        reconstruction_error = np.full((len(tetrahedra), 3), np.inf)
        if provenance_valid.any():
            pairs = context["points"][ids[provenance_valid]]
            t = weights[provenance_valid, :, None]
            reconstructed = (1. - t) * pairs[:, :, 0] + t * pairs[:, :, 1]
            reconstruction_error[provenance_valid] = np.linalg.norm(
                reconstructed - vertices[provenance_valid, 1:], axis=-1)
        self.records.append({
            "points": context["points"], "seed": context["seed"],
            "origin": np.asarray(origin).copy(), "probe_radius": context["probe_radius"],
            "candidate_ids": np.arange(len(tetrahedra), dtype=np.int64),
            "endpoint_ids": ids, "endpoint_t": weights,
            "provenance_valid": provenance_valid,
            "reconstruction_error": reconstruction_error,
            "vertices": vertices, "centers": centers, "radii": radii,
            "query_points": queries, "query_distances": distances,
            "eps": float(eps), "min_radius_ratio": float(min_radius_ratio),
            "radius_gate": radius_gate, "tested": tested,
            "oracle_pass": oracle_pass, "nominal_pass": nominal_pass,
            "kd_nominal_pass": radius_gate & (distances <= eps).all(axis=1),
            "returned_pass": bool(returned_pass),
        })
        return returned_pass
