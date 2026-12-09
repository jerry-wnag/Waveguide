"""Small observational capture and fixed-U audit for the bounded probe pilot.

The production fit and its oracle calls are preserved. Unlike InballCapture,
this observer does not issue KD queries for every untested tetrahedron. It keeps
the original ray banks/graphs and only the candidates actually accepted by the
original occupancy oracle. Physical object membership is never inferred here.
"""
from __future__ import annotations

from threading import Lock, get_ident
from time import perf_counter

import numpy as np

from experiments.six_local_fixes.inball_capture import _endpoint_provenance
from experiments.six_local_fixes.prop2_uncertainty import FROZEN_28_COS_DELTA
from experiments.six_local_fixes.uncertainty_bounds import spacing_envelope
from waveguide._engine import chords, hybrid


_LOCK = Lock()
_ACTIVE = None
ALPHA = 1.18 * chords.GEOMETRIC_EPS


def _geometry(tetrahedra, origin):
    a, b, c = tetrahedra.transpose(1, 0, 2)
    areas = np.column_stack((np.linalg.norm(np.cross(b, c), axis=1),
                             np.linalg.norm(np.cross(c, a), axis=1),
                             np.linalg.norm(np.cross(a, b), axis=1),
                             np.linalg.norm(np.cross(b-a, c-a), axis=1)))
    total = areas.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        radius = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c))) / total
        centers = origin + np.einsum("ni,nij->nj", areas[:, :3]/total[:, None], tetrahedra)
    return centers, radius


class LiteCapture:
    """Observe one serial fit; restores all wrappers on failure.

    ``regions`` has one entry per actual production chord_decode. Its scales
    retain already queried graphs; nominal retains only actually passed balls.
    No extra call to the production oracle or KD tree occurs during capture.
    It must not overlap another observer or unrelated WG computation.
    """
    def __init__(self):
        self.regions = []
        self._thread = None
        self._region = None
        self._radius = None
        self._entered = False

    def __enter__(self):
        global _ACTIVE
        from experiments.six_local_fixes import inball_capture
        with _LOCK:
            if _ACTIVE is not None or self._entered or inball_capture._ACTIVE_CAPTURE is not None:
                raise RuntimeError("LiteCapture observers cannot be nested or concurrent")
            _ACTIVE = self
            self._entered = True
            self._old = (hybrid.chord_decode, chords.chord_decode, chords.endpoints,
                         chords.query_graph, chords.inball_test)
            hybrid.chord_decode = chords.chord_decode = self._decode
            chords.endpoints = self._endpoints
            chords.query_graph = self._query_graph
            chords.inball_test = self._inball
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        global _ACTIVE
        with _LOCK:
            if self._entered:
                (hybrid.chord_decode, chords.chord_decode, chords.endpoints,
                 chords.query_graph, chords.inball_test) = self._old
                _ACTIVE = None
                self._entered = False
                self._region = None
        return False

    def _check(self):
        identity = get_ident()
        with _LOCK:
            if not self._entered or _ACTIVE is not self:
                raise RuntimeError("LiteCapture is not active")
            if self._thread is None:
                self._thread = identity
            elif identity != self._thread:
                raise RuntimeError("LiteCapture requires one serial execution thread")

    def _decode(self, model, seed, *args, **kwargs):
        self._check()
        if self._region is not None:
            raise RuntimeError("Nested chord decodes are unsupported")
        bank = kwargs.get("readout")
        if bank is None:
            bank = model.probe(seed, chords.directions(kwargs.get("launch_count", 64)))
            kwargs["readout"] = bank
        self._region = {"probe": model, "seed": int(seed), "bank": bank,
                        "scales": [], "nominal": []}
        try:
            result = self._old[1](model, seed, *args, **kwargs)
            self._region["nominal_solid"] = bool(result[0])
            self.regions.append(self._region)
            return result
        finally:
            self._region = None
            self._radius = None

    def _endpoints(self, model, seed, bank, radius):
        self._check()
        result = self._old[2](model, seed, bank, radius)
        if self._region is not None:
            self._radius = float(radius)
        return result

    def _query_graph(self, near, q, origin, eps):
        self._check()
        result = self._old[3](near, q, origin, eps)
        if self._region is not None:
            self._region["scales"].append({"radius": self._radius,
                                          "q": q.copy(), "adjacency": result.copy()})
        return result

    def _inball(self, near, origin, tetrahedra, eps, min_radius_ratio=1.18, diagnostics=None):
        self._check()
        if self._region is None:
            raise RuntimeError("Inball observation needs a matching decode")
        calls = []

        def observed_near(points, radius):
            answer = near(points, radius)
            passed = np.asarray(answer, dtype=bool).reshape(-1, 28).all(axis=1)
            calls.append((len(passed), np.flatnonzero(passed),
                          np.asarray(points).reshape(-1, 28, 3)[passed].copy()))
            return answer

        returned = self._old[4](observed_near, origin, tetrahedra, eps,
                                min_radius_ratio=min_radius_ratio, diagnostics=diagnostics)
        if not returned:
            return returned
        centers, radii = _geometry(tetrahedra, origin)
        eligible = np.flatnonzero(radii >= min_radius_ratio * eps)
        order = eligible[np.argsort(-radii[eligible], kind="stable")]
        offset = 0
        for count, passed, queries in calls:
            for j, query in zip(order[offset + passed], queries):
                self._region["nominal"].append({
                    "seed": self._region["seed"], "probe_radius": self._radius,
                    "tetrahedron": tetrahedra[j].copy(),
                    "vertices": np.vstack((origin, origin + tetrahedra[j])),
                    "center": centers[j].copy(), "radius": float(radii[j]),
                    "query_points": query, "nominal_eps": float(eps),
                })
            offset += count
        return returned


def fixed_budget_audit(capture, U, max_regions=2, prune=True):
    """Cache one spacing envelope and seek one sufficient ball per region.

    All operations depend only on observed geometry and an externally supplied
    bound. The no-pruning arm is an exact finite-pool comparison: it runs the
    same checks and order, but pays for the distances of rejected candidates.
    The output is conditional geometry, never a physical ownership label.
    """
    started = perf_counter()
    if max_regions < 0:
        raise ValueError("max_regions must be nonnegative")
    counters = {"nominal_candidates": sum(len(r["nominal"]) for r in capture.regions),
                "candidates_considered": 0, "upper_pruned": 0, "query_points": 0,
                "query_calls": 0, "invalid_provenance": 0, "spacing_envelope_calls": 0}
    result = {"witnesses": [], "difficult": [], "spacing_lower": {}, "spacing_upper": {},
              "guard": 0., "population_stable": False, "counters": counters,
              "region_accepted": [False] * len(capture.regions),
              "reason": "unresolved", "seconds": 0.}

    def finish(reason):
        result["reason"] = reason
        result["seconds"] = perf_counter() - started
        return result

    if U is None:
        return finish("unknown_error_budget")
    U = float(U)
    if not np.isfinite(U) or U < 0:
        raise ValueError("U must be a finite nonnegative displacement bound")
    if not capture.regions:
        return finish("no_production_chord_regions")
    points = capture.regions[0]["probe"].points
    guard = 128 * np.finfo(float).eps * max(1., float(np.max(np.abs(points))))
    result["guard"] = guard
    seeds = np.unique([r["seed"] for r in capture.regions])
    env = spacing_envelope(points, U, indices=seeds)
    counters["spacing_envelope_calls"] = 1
    result["spacing_lower"] = dict(zip(map(int, seeds), map(float, env["lower"])))
    result["spacing_upper"] = dict(zip(map(int, seeds), map(float, env["upper"])))
    result["population_stable"] = bool(env["population_stable"])
    result["min_pair_distance"] = float(env["min_pair_distance"])
    if not env["population_stable"]:
        return finish("population_unstable")
    priority = []
    for region_index, region in enumerate(capture.regions):
        probe, seed = region["probe"], region["seed"]
        if not np.array_equal(probe.points, points):
            raise ValueError("Capture mixes different point populations")
        lower, upper = result["spacing_lower"][seed], result["spacing_upper"][seed]
        scale = float(probe.spacing[seed])
        env_row = int(np.searchsorted(seeds, seed))
        if abs(scale - env["observed_calibrated"][env_row]) > guard:
            raise ValueError("Spacing envelope does not match the actual probe")
        provenance = {}
        nominal = sorted(enumerate(region["nominal"]), key=lambda x: (-x[1]["radius"], x[0]))
        best_upper = -np.inf
        for original_index, candidate in nominal:
            counters["candidates_considered"] += 1
            radius = candidate["radius"]
            optimistic = np.array([radius - U - ALPHA * upper,
                                   chords.GEOMETRIC_EPS * lower,
                                   .96 * radius * FROZEN_28_COS_DELTA - U])
            best_upper = max(best_upper, float(np.min(optimistic)) / max(scale, 1e-15))
            if prune and np.any(optimistic <= guard):
                counters["upper_pruned"] += 1
                continue
            distances, support = probe.tree.query(candidate["query_points"], eps=0.)
            counters["query_points"] += 28
            counters["query_calls"] += 1
            epsilon = float(np.max(distances))
            margins = optimistic - np.array([0., epsilon, epsilon])
            if not np.isfinite(margins).all() or np.any(margins <= guard):
                continue
            shell = candidate["probe_radius"]
            if shell not in provenance:
                q, ids, t, valid = _endpoint_provenance(probe, seed, region["bank"], shell)
                provenance[shell] = ({row.tobytes(): i for i, row in enumerate(q)}, ids, t, valid)
            lookup, ids, t, valid = provenance[shell]
            try:
                index = np.asarray([lookup[row.tobytes()] for row in candidate["tetrahedron"]])
            except KeyError:
                counters["invalid_provenance"] += 1
                continue
            pairs = points[ids[index]]
            reconstructed = (1 - t[index, None]) * pairs[:, 0] + t[index, None] * pairs[:, 1]
            if (not valid[index].all() or
                    np.max(np.linalg.norm(reconstructed-candidate["vertices"][1:], axis=1)) > guard):
                counters["invalid_provenance"] += 1
                continue
            witness = {k: candidate[k] for k in ("seed", "probe_radius", "vertices", "center",
                                                  "radius", "query_points")}
            witness.update(endpoint_ids=ids[index].copy(), endpoint_t=t[index].copy(),
                           query_distances=distances, support_ids=support, margins=margins,
                           source="nominal", region_index=region_index,
                           nominal_candidate_index=original_index)
            result["witnesses"].append(witness)
            result["region_accepted"][region_index] = True
            break
        if not result["region_accepted"][region_index] and any(len(s["q"]) >= 3 for s in region["scales"]):
            priority.append((-best_upper, seed, region_index))
    # Fixed observed priorities, capped before any supplementary work.
    result["difficult"] = [item[2] for item in sorted(priority)[:max_regions]]
    return finish("conditional_geometry_only")
