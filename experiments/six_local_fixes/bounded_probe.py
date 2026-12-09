"""Cost-bounded, observation-only search for conditional WG witnesses.

This is an experiment, not a production classifier.  It preserves the frozen
chord, determinant, radial, bulk, inball and finite-support requirements.  A
returned witness additionally passes fixed-U conservative margins.  Whether its
28 support identities belong to one closed convex object is deliberately NOT
inferred here; that Proposition 2 premise needs a separate justification.

The original 64-ray readout is reused.  The reuse phase gets half the candidate
and spatial-query budget, divided across the three existing probe scales.  A
single optional batch of extra rays gets the remaining budget.  Candidate
generation is lazy and capped before materializing any list of triangles.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, fields
from itertools import islice
from time import perf_counter

import numpy as np

from experiments.six_local_fixes.inball_capture import (
    _endpoint_provenance, _inball_geometry,
)
from experiments.six_local_fixes.prop2_uncertainty import FROZEN_28_COS_DELTA
from experiments.six_local_fixes.uncertainty_bounds import tetra_geometry
from waveguide._engine import chords
from waveguide._engine.waveguide_v02 import Readout, directions, unit


MIN_RADIUS_RATIO = 1.18
PREDICTION_DIRECTIONS = 128


@dataclass(frozen=True)
class Budget:
    max_regions: int = 2
    extra_rays: int = 8
    max_candidates: int = 128
    max_query_points: int = 4096

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
                    or value < 0):
                raise ValueError(f"{field.name} must be a nonnegative integer")
        if self.extra_rays > PREDICTION_DIRECTIONS:
            raise ValueError("extra_rays cannot exceed the fixed direction pool")


def cheap_margins(radius, U, spacing_lower, spacing_upper, epsilon_occ=None):
    """Three fixed-budget margins, or optimistic upper bounds before support.

    With epsilon_occ=None, epsilon_occ is replaced by its lower bound zero.
    Thus a nonpositive entry safely excludes this candidate, but cannot exclude
    a different future candidate.  No maximum-error optimization is performed.
    """
    values = np.asarray([radius, U, spacing_lower, spacing_upper], dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Radius, budget and spacing bounds must be nonnegative")
    if spacing_lower > spacing_upper:
        raise ValueError("Spacing bounds are reversed")
    epsilon = 0.0 if epsilon_occ is None else float(epsilon_occ)
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Occupancy distance must be finite and nonnegative")
    return np.array([
        radius - U - MIN_RADIUS_RATIO * chords.GEOMETRIC_EPS * spacing_upper,
        chords.GEOMETRIC_EPS * spacing_lower - epsilon,
        .96 * radius * FROZEN_28_COS_DELTA - epsilon - U,
    ], dtype=float)


def can_prune(radius, U, spacing_lower, spacing_upper, guard=0.0):
    if not np.isfinite(guard) or guard < 0:
        raise ValueError("guard must be finite and nonnegative")
    return bool(np.any(cheap_margins(radius, U, spacing_lower, spacing_upper) <= guard))


def _counters():
    return dict(candidate_evaluations=0, candidate_proposals=0,
                reuse_candidate_evaluations=0, extra_candidate_evaluations=0,
                geometry_pruned=0, determinant_rejected=0, provenance_rejected=0,
                query_points=0, endpoint_query_points=0, chord_query_points=0,
                radial_query_points=0, bulk_query_points=0, stencil_query_points=0,
                rays_added=0, prediction_evaluations=0, cached_edges_reused=0,
                scales_visited=0, extra_scales_visited=0, new_endpoints=0,
                reuse_scale_limits_reached=0, extra_scale_limits_reached=0,
                budget_stops=0)


class _LimitReached(Exception):
    pass


class _Queries:
    def __init__(self, tree, counters, limit):
        self.tree, self.counters, self.limit = tree, counters, int(limit)

    def __call__(self, points, kind):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if self.counters["query_points"] + len(points) > self.limit:
            self.counters["budget_stops"] += 1
            raise _LimitReached
        self.counters["query_points"] += len(points)
        self.counters[kind + "_query_points"] += len(points)
        if not len(points):
            return np.empty(0), np.empty(0, dtype=np.int64)
        distance, ids = self.tree.query(points)
        return np.asarray(distance), np.asarray(ids, dtype=np.int64)


def _scale_cache(probe, seed, bank, radius, observed, query, eps):
    raw, ids, weights, valid = _endpoint_provenance(probe, seed, bank, radius)
    lookup = {row.tobytes(): i for i, row in enumerate(raw)}
    if observed is not None:
        q = np.asarray(observed["q"], dtype=float).reshape(-1, 3).copy()
        try:
            chosen = np.array([lookup[row.tobytes()] for row in q], dtype=int)
        except KeyError as exc:
            raise ValueError("Observed endpoint has no original readout provenance") from exc
        adjacency = np.asarray(observed["adjacency"], dtype=bool).copy()
        if adjacency.shape != (len(q), len(q)):
            raise ValueError("Observed adjacency shape does not match endpoints")
        if not np.array_equal(adjacency, adjacency.T) or np.diag(adjacency).any():
            raise ValueError("Observed adjacency must be symmetric without self-edges")
        known = np.ones_like(adjacency)
    else:
        distance, _ = query(probe.points[seed] + raw, "endpoint")
        chosen = np.flatnonzero(distance <= eps)
        q = raw[chosen]
        adjacency = np.zeros((len(q), len(q)), dtype=bool)
        known = np.zeros_like(adjacency)
    return dict(radius=float(radius), raw=raw, q=q, ids=ids[chosen],
                weights=weights[chosen], valid=valid[chosen],
                adjacency=adjacency, known=known, old_count=len(q))


def _extend_scale(cache, probe, seed, combined, query, eps):
    raw, ids, weights, valid = _endpoint_provenance(
        probe, seed, combined, cache["radius"])
    previous = cache["raw"]
    if len(raw) < len(previous) or not np.array_equal(raw[:len(previous)], previous):
        raise AssertionError("Appending rays changed an existing endpoint")
    first = len(previous)
    distance, _ = query(probe.points[seed] + raw[first:], "endpoint")
    keep = first + np.flatnonzero(distance <= eps)
    old_count = len(cache["q"])
    new = deepcopy(cache)
    new["q"] = np.concatenate((cache["q"], raw[keep]))
    new["ids"] = np.concatenate((cache["ids"], ids[keep]))
    new["weights"] = np.concatenate((cache["weights"], weights[keep]))
    new["valid"] = np.concatenate((cache["valid"], valid[keep]))
    size = len(new["q"])
    for key in ("adjacency", "known"):
        value = np.zeros((size, size), dtype=bool)
        value[:old_count, :old_count] = cache[key]
        new[key] = value
    new["old_count"] = old_count
    return new


def _triangles(cache, require_new):
    """Yield angular-compatible triangles without building the cubic list."""
    q = cache["q"]
    vectors = unit(q)
    cosine = vectors @ vectors.T
    angular = ((cosine >= np.cos(np.deg2rad(chords.ANGLES[1])))
               & (cosine <= np.cos(np.deg2rad(chords.ANGLES[0]))))
    angular &= ~(cache["known"] & ~cache["adjacency"])
    np.fill_diagonal(angular, False)
    # Near-orthogonal pairs first, then the best-conditioned available third
    # direction.  These are bounded quadratic/angular calculations, not a
    # materialized or scored collection of all possible tetrahedra.
    pairs = np.argwhere(np.triu(angular, 1))
    if len(pairs):
        order = np.argsort(np.abs(cosine[pairs[:, 0], pairs[:, 1]]), kind="stable")
        pairs = pairs[order]
    all_ids = np.arange(len(q))
    for a, b in pairs:
        finish = np.flatnonzero(angular[a] & angular[b] & (all_ids > b))
        if require_new and b < cache["old_count"]:
            finish = finish[finish >= cache["old_count"]]
        if len(finish):
            quality = np.abs(vectors[finish] @ np.cross(vectors[a], vectors[b]))
            finish = finish[np.argsort(-quality, kind="stable")]
        for c in finish:
            yield np.array([a, b, c], dtype=np.int64)


def _chords_pass(cache, triangle, origin, eps, query, counters):
    for a, b in ((triangle[0], triangle[1]), (triangle[0], triangle[2]),
                 (triangle[1], triangle[2])):
        if cache["known"][a, b]:
            counters["cached_edges_reused"] += 1
        else:
            t = np.array([.25, .5, .75])[:, None]
            target = origin + (1. - t) * cache["q"][a] + t * cache["q"][b]
            distance, _ = query(target, "chord")
            good = bool((distance <= eps).all())
            cache["known"][a, b] = cache["known"][b, a] = True
            cache["adjacency"][a, b] = cache["adjacency"][b, a] = good
        if not cache["adjacency"][a, b]:
            return False
    return True


def _search_scale(cache, probe, seed, U, lower, upper, guard, quota,
                  query, counters, best, source):
    origin = probe.points[seed]
    eps = chords.GEOMETRIC_EPS * float(probe.spacing[seed])
    considered = 0
    for triangle in islice(_triangles(cache, source == "added"), int(quota)):
        considered += 1
        counters["candidate_proposals"] += 1
        counters["candidate_evaluations"] += 1
        counters[("extra" if source == "added" else "reuse") +
                 "_candidate_evaluations"] += 1
        q = cache["q"][triangle]
        normalized = q / cache["radius"]
        determinant = abs(float(normalized[0] @ np.cross(normalized[1], normalized[2])))
        if determinant < .40:
            counters["determinant_rejected"] += 1
            continue
        vertices = np.vstack((origin, origin + q))
        parents = cache["ids"][triangle]
        weights = cache["weights"][triangle]
        reconstructed = ((1. - weights[:, None]) * probe.points[parents[:, 0]]
                         + weights[:, None] * probe.points[parents[:, 1]])
        reconstruction_error = float(np.max(np.linalg.norm(
            reconstructed - vertices[1:], axis=1)))
        if not cache["valid"][triangle].all() or reconstruction_error > guard:
            counters["provenance_rejected"] += 1
            continue
        centers, radii = tetra_geometry(vertices[None])
        radius, center = float(radii[0]), centers[0]
        upper_margins = cheap_margins(radius, U, lower, upper)
        score = float(np.min(upper_margins))
        if best is None or score > best["score"]:
            best = dict(score=score, q=q.copy(), radius=radius,
                        probe_radius=cache["radius"])
        if radius < MIN_RADIUS_RATIO * eps or np.any(upper_margins <= guard):
            counters["geometry_pruned"] += 1
            continue
        if not _chords_pass(cache, triangle, origin, eps, query, counters):
            continue
        radial = origin + cache["radius"] * unit(q.sum(axis=0))[None] * np.array(
            [.5, .75, 1.])[:, None]
        distances, _ = query(radial, "radial")
        if not (distances <= eps).all():
            continue
        stencil_weights = np.array([[.25, .25, .25], [.40, .20, .20],
                                    [.20, .40, .20], [.20, .20, .40]])
        distances, _ = query(origin + stencil_weights @ q, "bulk")
        if not (distances <= eps).all():
            continue
        frozen_centers, frozen_radii, queries = _inball_geometry(origin, q[None])
        # The scalar geometry must agree with the actual frozen query shell.
        if (abs(float(frozen_radii[0]) - radius) > guard
                or np.linalg.norm(frozen_centers[0] - center) > guard):
            counters["provenance_rejected"] += 1
            continue
        queries = queries[0]
        distances, support = query(queries, "stencil")
        epsilon_occ = float(np.max(distances))
        margins = cheap_margins(radius, U, lower, upper, epsilon_occ)
        if not (distances <= eps).all() or not np.all(margins > guard):
            continue
        witness = dict(seed=int(seed), endpoint_ids=parents.copy(),
                       endpoint_t=weights.copy(), vertices=vertices,
                       center=center.copy(), radius=radius, query_points=queries,
                       query_distances=distances, support_ids=support,
                       margins=margins, ball_radius=float(margins[2]),
                       source=source, probe_radius=cache["radius"],
                       U=float(U), spacing_lower=float(lower), spacing_upper=float(upper),
                       guard=float(guard), epsilon_occ=epsilon_occ,
                       reconstruction_error=reconstruction_error,
                       physical_premise="unresolved")
        return witness, best
    if quota and considered >= quota:
        counters[("extra" if source == "added" else "reuse") +
                 "_scale_limits_reached"] += 1
    return None, best


def _merge_readouts(old, new):
    values = {}
    for field in fields(Readout):
        name = field.name
        values[name] = (list(old.bridges) + list(new.bridges) if name == "bridges"
                        else np.concatenate((getattr(old, name), getattr(new, name)), axis=0))
    return Readout(**values)


def _extra_directions(bank, best, number, directed, counters):
    pool = directions(PREDICTION_DIRECTIONS)
    score = np.zeros(len(pool), dtype=float)
    if directed and best is not None:
        replacement = np.broadcast_to(best["q"], (3, len(pool), 3, 3)).copy()
        for j in range(3):
            replacement[j, :, j] = best["probe_radius"] * pool
        tetrahedra = np.concatenate((np.zeros((3 * len(pool), 1, 3)),
                                    replacement.reshape(-1, 3, 3)), axis=1)
        _, radii = tetra_geometry(tetrahedra)
        score = radii.reshape(3, len(pool)).max(axis=0)
        counters["prediction_evaluations"] += len(tetrahedra)
    selected = []
    # Uniform uses farthest-point angular coverage in exactly the same fixed
    # pool.  Directed scores hypothetical replacements, then uses the same
    # angular separation.  Neither method reads labels or physical truth.
    reference = unit(np.asarray(bank.launch))
    cosine = np.max(pool @ reference.T, axis=1) if len(reference) else np.full(len(pool), -1.)
    for _ in range(min(number, len(pool))):
        available = cosine < np.cos(np.deg2rad(5.))
        if not available.any():
            break
        objective = score.copy() if directed and best is not None else -cosine
        objective[~available] = -np.inf
        index = int(np.argmax(objective))
        selected.append(pool[index])
        cosine = np.maximum(cosine, pool @ pool[index])
    return np.asarray(selected).reshape(-1, 3)


def _quotas(total, count):
    base, extra = divmod(int(total), count)
    return [base + int(i < extra) for i in range(count)]


def search_region(probe, seed, bank, U, spacing_lower, spacing_upper, guard,
                  mode="reuse", snapshot=None, config=None, observed_scales=None,
                  population_stable=False):
    """Find at most one conditional witness with explicit operation ceilings.

    ``observed_scales`` reuses the actual original decode's filtered q/A.  A
    reuse result's ephemeral ``snapshot`` can seed both extra-ray arms without
    repeating its work.  Snapshot inputs and probe state are not mutated.
    Returned counters include the shared reuse work; ``incremental_seconds``
    excludes it when a snapshot was supplied.  ``seconds`` includes it once.
    ``population_stable`` must be independently established for the whole
    fixed-identity point cloud; default False means abstention.
    """
    started = perf_counter()
    config = Budget() if config is None else config
    if not isinstance(config, Budget):
        raise TypeError("config must be a Budget")
    if mode not in ("reuse", "uniform", "directed"):
        raise ValueError("Unknown search mode")
    cheap_margins(0.0, U, spacing_lower, spacing_upper)
    if not np.isfinite(guard) or guard < 0:
        raise ValueError("guard must be finite and nonnegative")
    seed = int(seed)
    if seed < 0 or seed >= len(probe.points):
        raise ValueError("seed is outside the point cloud")
    identity = (id(probe.points), seed, float(U), float(spacing_lower),
                float(spacing_upper), float(guard), config)
    inherited_seconds = 0.0
    if snapshot is not None:
        if snapshot.get("identity") != identity:
            raise ValueError("Snapshot belongs to a different search problem")
        if snapshot.get("mode") != "reuse":
            raise ValueError("Only a reuse snapshot can start an additional search arm")
        state = deepcopy(snapshot)
        inherited_seconds = float(state["seconds"])
    else:
        state = dict(identity=identity, counters=_counters(), scales={},
                     best=None, witness=None, seconds=0.0,
                     reuse_budget_exhausted=False,
                     phase_budget_limits={
                         "reuse_candidates": config.max_candidates // 2,
                         "reuse_query_points": config.max_query_points // 2,
                         "reuse_per_scale_candidates": _quotas(
                             config.max_candidates // 2, len(chords.RADII)),
                         "total_candidates": config.max_candidates,
                         "total_query_points": config.max_query_points,
                         "extra_rays": config.extra_rays,
                     })
    state["mode"] = mode
    counters = state["counters"]
    reason = "no_witness_within_budget"
    if not population_stable:
        reason = "population_unstable_or_unknown"
    elif not config.max_regions or not config.max_candidates or not config.max_query_points:
        reason = "budget_exhausted"
    else:
        eps = chords.GEOMETRIC_EPS * float(probe.spacing[seed])
        radii = [float(probe.spacing[seed]) * factor for factor in chords.RADII]
        observations = {} if observed_scales is None else {
            float(item["radius"]): item for item in observed_scales}
        if snapshot is None:
            query = _Queries(probe.tree, counters, config.max_query_points // 2)
            quotas = _quotas(config.max_candidates // 2, len(radii))
            for radius, quota in zip(radii, quotas):
                if not quota:
                    continue
                try:
                    cache = _scale_cache(probe, seed, bank, radius,
                                         observations.get(radius), query, eps)
                    state["scales"][radius] = cache
                    counters["scales_visited"] += 1
                    witness, best = _search_scale(
                        cache, probe, seed, U, spacing_lower, spacing_upper,
                        guard, quota, query, counters, state["best"], "reuse")
                    state["best"] = best
                    state["witness"] = witness
                    if witness is not None:
                        break
                except _LimitReached:
                    continue
            state["reuse_budget_exhausted"] = bool(
                counters["reuse_scale_limits_reached"] or counters["budget_stops"])
        if (state["witness"] is None and mode != "reuse" and config.extra_rays
                and counters["candidate_evaluations"] < config.max_candidates
                and counters["query_points"] < config.max_query_points):
            launch = _extra_directions(bank, state["best"], config.extra_rays,
                                       mode == "directed", counters)
            if len(launch):
                old_count, old_bridges = probe.ray_count, probe.bridges
                old_escape = probe._escape_neighbors
                try:
                    probe.bridges = list(old_bridges)
                    probe._escape_neighbors = dict(old_escape)
                    extra = probe.probe(seed, launch)
                finally:
                    probe.ray_count, probe.bridges = old_count, old_bridges
                    probe._escape_neighbors = old_escape
                counters["rays_added"] += len(launch)
                combined = _merge_readouts(bank, extra)
                query = _Queries(probe.tree, counters, config.max_query_points)
                remaining = config.max_candidates - counters["candidate_evaluations"]
                quotas = _quotas(remaining, len(radii))
                state["phase_budget_limits"]["extra_per_scale_candidates"] = quotas
                for radius, quota in zip(radii, quotas):
                    if not quota:
                        continue
                    try:
                        if radius not in state["scales"]:
                            state["scales"][radius] = _scale_cache(
                                probe, seed, bank, radius, observations.get(radius), query, eps)
                        cache = _extend_scale(state["scales"][radius], probe,
                                              seed, combined, query, eps)
                        counters["new_endpoints"] += len(cache["q"]) - cache["old_count"]
                        counters["extra_scales_visited"] += 1
                        witness, best = _search_scale(
                            cache, probe, seed, U, spacing_lower, spacing_upper,
                            guard, quota, query, counters, state["best"], "added")
                        state["best"] = best
                        state["witness"] = witness
                        if witness is not None:
                            break
                    except _LimitReached:
                        continue
        if state["witness"] is not None:
            reason = "conditional_geometric_witness"
        elif (counters["budget_stops"] or counters["reuse_scale_limits_reached"]
              or counters["extra_scale_limits_reached"]):
            reason = "budget_limited_unresolved"
    elapsed = perf_counter() - started
    state["seconds"] = inherited_seconds + elapsed
    witness = state["witness"] if population_stable else None
    return dict(witness=witness, witnesses=[] if witness is None else [witness],
                counters=dict(counters), reason=reason, snapshot=state,
                seconds=state["seconds"], incremental_seconds=elapsed)
