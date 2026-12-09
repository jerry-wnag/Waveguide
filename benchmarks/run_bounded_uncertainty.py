"""Bounded-noise calibration of frozen WG inball witnesses, not ownership.

Production fits are observed without changing their return values. The audit
only retains witnesses actually tested and passed by that fit. Error bounds
apply to fixed input identities and frozen endpoint interpolation weights.
Neither the audit masks nor a finite occupancy stencil certify physical labels.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
from time import perf_counter

import numpy as np
import scipy
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from benchmarks.run_lf6_paired_diagnostic import canonical_scene
from experiments.six_local_fixes.inball_capture import InballCapture
from experiments.six_local_fixes.prop2_uncertainty import (
    FROZEN_28_COS_DELTA, FROZEN_28_DELTA_DEGREES, proposition2_radius,
)
from experiments.six_local_fixes.uncertainty_bounds import (
    spacing_envelope, spacing_envelope_feasible, tetra_geometry,
)
from waveguide._engine.chords import GEOMETRIC_EPS, auxiliary
from waveguide._engine.native import Kernel, compile_kernel
from waveguide._engine.pressure import fixture
from waveguide._engine.release import WaveguideV1
from waveguide._engine.solid import GeometryKernel, compile_geometry
from waveguide._engine.surface import SurfaceStage


RATIOS = (0., .025, .05, .10, .20)
SCENES = ("face45", "edge45", "concave_u45", "thin_slab45", "parallel_gap2",
          "parallel_gap4", "body_only", "orthogonal_sheets", "hollow_sphere",
          "flat_sheet", "bent_sheet", "cube_corner", "body_flypoints", "cad_grid")
MIN_RADIUS_RATIO = 1.18
PROP2_CONVEX_SCENES = frozenset({
    "face45", "edge45", "thin_slab45", "parallel_gap2", "parallel_gap4",
    "body_only", "body_flypoints", "cube_corner",
})
TRACE = GEOMETRY = None


def digest(array, dtype="<f8"):
    return hashlib.sha256(np.asarray(array, dtype=dtype).tobytes(order="C")).hexdigest()


def base_scene(name):
    """Truth is returned for scoring only; it never selects a fit or witness."""
    if name in SCENES[:7] or name == "body_flypoints":
        p, truth, dims, boundary, interior = canonical_scene(
            "body_only" if name == "body_flypoints" else name)
        if name == "body_flypoints":
            # Exactly ceil(3% * original body count), independently isolated.
            # A fixed generator seed makes the clean cloud common to all trials.
            rng = np.random.default_rng(71903)
            count = int(np.ceil(.03 * len(p)))
            extras = []
            tree = cKDTree(p)
            while len(extras) < count:
                q = rng.uniform(-11., 11., 3)
                if tree.query(q)[0] < 2.5:
                    continue
                if extras and np.min(np.linalg.norm(np.asarray(extras) - q, axis=1)) < 2.5:
                    continue
                extras.append(q)
            p = np.vstack((p, extras))
            truth = np.r_[truth, 3 + np.arange(count)]
            dims = np.r_[dims, np.zeros(count, dtype=int)]
            boundary = np.r_[boundary, np.zeros(count, dtype=bool)]
            interior = np.r_[interior, np.zeros(count, dtype=bool)]
    elif name == "cad_grid":
        data = np.loadtxt(Path(__file__).resolve().parent / "data/cad/cad_coordinates.csv",
                          delimiter=",", skiprows=1)
        p, truth, dims = data[:, :3], data[:, 3].astype(int), data[:, 4].astype(int)
        boundary = interior = np.zeros(len(p), dtype=bool)
    else:
        if name in ("orthogonal_sheets", "cube_corner"):
            p = fixture("sheets" if name == "orthogonal_sheets" else "cube_corner",
                        "uniform", np.random.default_rng(71904))
        else:
            p = auxiliary({"hollow_sphere": "sphere_shell_9", "flat_sheet": "flat_corner",
                           "bent_sheet": "bent_sheet"}[name])
        # Establish unique clean identities BEFORE adding any perturbation.
        p = np.unique(p, axis=0)
        dims = np.full(len(p), 3 if name == "cube_corner" else 2, dtype=int)
        truth = np.zeros(len(p), dtype=int)
        boundary = interior = np.zeros(len(p), dtype=bool)
    if len(np.unique(p, axis=0)) != len(p):
        raise ValueError(f"{name}: ambiguous input identities")
    # Unit is fixed from the unperturbed geometry; not a fit or label-derived U.
    reference_scale = float(np.median(cKDTree(p).query(p, k=3)[0][:, 2]))
    return p, truth, dims, boundary, interior, reference_scale


def make_cloud(name, seed, ratio):
    p, truth, dims, boundary, interior, scale = base_scene(name)
    pose = np.random.default_rng(seed + 100000)
    rotation = Rotation.random(random_state=pose).as_matrix()
    order = pose.permutation(len(p))
    clean = p[order] @ rotation.T
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=clean.shape)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    magnitude = rng.uniform(0., 1., len(p))
    budget = ratio * scale
    observed = clean + budget * magnitude[:, None] * direction
    return (clean, observed, truth[order], dims[order], boundary[order], interior[order],
            scale, budget, rotation, order)


def init_worker(kernel_dir):
    global TRACE, GEOMETRY
    TRACE = Kernel(Path(kernel_dir) / "trace.so")
    GEOMETRY = GeometryKernel(Path(kernel_dir) / "geometry.so")


def concatenate_records(records, points):
    """Keep every pre-inball candidate; only actual nominal passes are eligible."""
    if not records:
        return {
            "seed_ids": np.empty(0, dtype=int), "endpoint_ids": np.empty((0, 3, 2), dtype=int),
            "endpoint_t": np.empty((0, 3)), "vertices": np.empty((0, 4, 3)),
            "centers": np.empty((0, 3)), "radii": np.empty(0),
            "query_distances": np.empty((0, 28)), "query_points": np.empty((0, 28, 3)),
            "eps": np.empty(0), "nominal_pass": np.empty(0, dtype=bool),
            "nominal_tested": np.empty(0, dtype=bool), "call_ids": np.empty(0, dtype=int),
            "provenance_valid": np.empty(0, dtype=bool), "reconstruction_error": np.empty((0, 3)),
        }
    for record in records:
        np.testing.assert_array_equal(record["points"], points)
    out = {}
    for key in ("endpoint_ids", "endpoint_t", "vertices", "centers", "radii",
                "query_distances", "query_points", "nominal_pass", "provenance_valid",
                "reconstruction_error"):
        out[key] = np.concatenate([r[key] for r in records])
    out["nominal_tested"] = np.concatenate([r["tested"] for r in records])
    out["seed_ids"] = np.concatenate([np.full(len(r["radii"]), r["seed"], dtype=int)
                                       for r in records])
    out["eps"] = np.concatenate([np.full(len(r["radii"]), r["eps"]) for r in records])
    out["call_ids"] = np.concatenate([np.full(len(r["radii"]), i, dtype=int)
                                       for i, r in enumerate(records)])
    return out


def audit_candidates(points, candidates, budget):
    """Analytical local margins, evaluated in float64 with an engineering pad.

    Unknown U and possible point coalescence abstain. This is NOT an interval
    arithmetic implementation, a physical occupancy proof, or a label decision.
    Queries stay at their original world coordinates. Enlarging U cannot move a
    query to a more convenient support point or widen its permitted threshold.
    """
    n = len(candidates["radii"])
    guard = 128 * np.finfo(float).eps * max(1., float(np.max(np.abs(points))))
    empty = np.zeros(n, dtype=bool)
    if budget is None:
        return {"geometry_pass": empty.copy(), "support_pass": empty.copy(),
                "population_stable": False, "reason": "unknown_error_budget",
                "numerical_pad": guard}
    seeds, reverse = np.unique(candidates["seed_ids"], return_inverse=True)
    env = spacing_envelope(points, budget, indices=seeds)
    lo, hi = env["lower"][reverse], env["upper"][reverse]
    np.testing.assert_allclose(env["observed_calibrated"][reverse],
                               candidates["eps"] / GEOMETRIC_EPS, rtol=0., atol=guard)
    radius = candidates["radii"]
    radius_lower = np.maximum(0., radius - budget)
    radius_margin = radius - budget - MIN_RADIUS_RATIO * GEOMETRIC_EPS * hi
    query_shell_radius = np.max(np.linalg.norm(
        candidates["query_points"] - candidates["centers"][:, None, :], axis=2), axis=1)
    query_inside_margin = radius - budget - query_shell_radius
    query_support_margin = GEOMETRIC_EPS * lo - (
        candidates["query_distances"].max(axis=1) + budget)
    population_stable = bool(env["population_stable"])
    nominal = candidates["nominal_pass"]
    reconstruction_ok = candidates["reconstruction_error"].max(axis=1) <= guard
    geometry = (nominal & candidates["provenance_valid"] & reconstruction_ok & population_stable
                & (radius_margin > guard))
    support = geometry & (query_inside_margin > guard) & (query_support_margin > guard)
    return {"geometry_pass": geometry, "support_pass": support,
            "population_stable": population_stable,
            "reason": "local_geometry_only" if population_stable else "possible_point_coalescence",
            "numerical_pad": guard, "radius_lower": radius_lower,
            "spacing_lower": lo, "spacing_upper": hi,
            "radius_margin": radius_margin, "query_inside_margin": query_inside_margin,
            "query_support_margin": query_support_margin,
            "calibration_excluded": env["calibration_excluded"][reverse],
            "min_pair_distance": env["min_pair_distance"]}


def maximize_worst_case_budget(points, candidates):
    """Global max-min U search over all accepted, provenance-valid witnesses.

    The spacing envelope is evaluated once per bisection level for all candidate
    seeds, rather than rebuilding the full point-cloud index once per seed.
    """
    count=len(candidates["radii"])
    result={"best_witness_U":0.0,"best_candidate_index":-1,
            "accepted_witnesses":0,"eligible_witnesses":0,
            "best_radius_margin_at_U":None,"best_inside_margin_at_U":None,
            "best_support_margin_at_U":None,"population_cap_U":None}
    if not count:
        return result
    guard=128*np.finfo(float).eps*max(1.,float(np.max(np.abs(points))))
    valid=(candidates["nominal_pass"]&candidates["provenance_valid"]
           &(candidates["reconstruction_error"].max(axis=1)<=guard))
    indices=np.flatnonzero(valid)
    result["accepted_witnesses"]=int(candidates["nominal_pass"].sum())
    result["eligible_witnesses"]=int(len(indices))
    if not len(indices):
        return result
    minimum=float(cKDTree(points).query(points,k=2)[0][:,1].min())
    cap=np.nextafter(minimum/2.,0.)
    result["population_cap_U"]=cap
    seeds=np.unique(candidates["seed_ids"][indices])
    positions=np.searchsorted(seeds,candidates["seed_ids"][indices])
    radii=candidates["radii"][indices]
    query_r=np.max(np.linalg.norm(
        candidates["query_points"][indices]-candidates["centers"][indices,None,:],axis=2),axis=1)
    query_d=candidates["query_distances"][indices].max(axis=1)
    alpha=MIN_RADIUS_RATIO*GEOMETRIC_EPS

    def margins_at(U):
        env=spacing_envelope(points,float(U),seeds)
        if not env["population_stable"]:
            return None
        slo=env["lower"][positions]
        shi=env["upper"][positions]
        return np.column_stack((radii-U-alpha*shi,
                                radii-U-query_r,
                                GEOMETRIC_EPS*slo-query_d-U))

    initial=margins_at(0.)
    if initial is None or not np.any(np.all(initial>guard,axis=1)):
        return result
    lo,hi=0.,cap
    for _ in range(36):
        mid=(lo+hi)*.5
        margins=margins_at(mid)
        if margins is not None and np.any(np.all(margins>guard,axis=1)):
            lo=mid
        else:
            hi=mid
    final=margins_at(lo)
    if final is None:
        return result
    scores=np.min(final,axis=1)
    best_local=int(np.argmax(scores))
    if scores[best_local]>guard:
        result.update(best_witness_U=float(lo),
                      best_candidate_index=int(indices[best_local]),
                      best_radius_margin_at_U=float(final[best_local,0]),
                      best_inside_margin_at_U=float(final[best_local,1]),
                      best_support_margin_at_U=float(final[best_local,2]))
    return result


def maximize_prop2_error_budget(points, candidates, same_object, convexity_known, budget,
                               spacing_function=spacing_envelope):
    """Maximize U under frozen Proposition 2 and the inball/spacing gates.

    same_object is an oracle audit mask: all 28 nearest support identities must
    share the seed's known convex synthetic object. It is not an inference-time
    rule. Without an independently justified eta bound, ownership is unresolved.

    Proposition 2 contributes lambda*cos(delta)-epsilon_occ-U. Here epsilon_occ
    is the measured maximum query-to-observed-witness distance and eta=U.
    Query-shell containment in the tetrahedron is reported separately.
    """
    count=len(candidates["radii"])
    result={"prop2_theorem_Umax":0.0,"prop2_best_U":0.0,
            "prop2_best_candidate_index":-1,"prop2_eligible_candidates":0,
            "prop2_supported_candidates_at_budget":0,
            "prop2_best_ball_radius_at_budget":None,
            "prop2_best_inside_cap":None,
            "prop2_best_radius_margin_at_U":None,
            "prop2_best_support_margin_at_U":None,
            "prop2_best_ball_margin_at_U":None}
    if not count or not convexity_known:
        return result
    guard=128*np.finfo(float).eps*max(1.,float(np.max(np.abs(points))))
    same=np.asarray(same_object,dtype=bool)
    if same.shape!=(count,):
        raise ValueError("same_object must have one entry per captured candidate")
    valid=(candidates["nominal_pass"]&candidates["provenance_valid"]&same
           &(candidates["reconstruction_error"].max(axis=1)<=guard))
    indices=np.flatnonzero(valid)
    result["prop2_eligible_candidates"]=int(len(indices))
    if not len(indices):
        return result
    radii=candidates["radii"][indices]
    query_r=np.max(np.linalg.norm(
        candidates["query_points"][indices]-candidates["centers"][indices,None,:],axis=2),axis=1)
    epsilon_occ=candidates["query_distances"][indices].max(axis=1)
    prop2_limit=query_r*FROZEN_28_COS_DELTA-epsilon_occ
    result["prop2_theorem_Umax"]=float(max(0.,np.max(prop2_limit)))
    seeds=np.unique(candidates["seed_ids"][indices])
    positions=np.searchsorted(seeds,candidates["seed_ids"][indices])
    alpha=MIN_RADIUS_RATIO*GEOMETRIC_EPS
    minimum=float(cKDTree(points).query(points,k=2)[0][:,1].min())
    cap=np.nextafter(minimum/2.,0.)

    def margins_at(U):
        env=spacing_function(points,float(U),seeds)
        if not env["population_stable"]:
            return None
        slo=env["lower"][positions]
        shi=env["upper"][positions]
        return np.column_stack((radii-U-alpha*shi,
                                GEOMETRIC_EPS*slo-epsilon_occ,
                                prop2_limit-U))

    initial=margins_at(0.)
    if initial is None or not np.any(np.all(initial>guard,axis=1)):
        return result
    lo,hi=0.,cap
    for _ in range(36):
        mid=(lo+hi)*.5
        margins=margins_at(mid)
        if margins is not None and np.any(np.all(margins>guard,axis=1)):
            lo=mid
        else:
            hi=mid
    final=margins_at(lo)
    if final is None:
        return result
    feasible=np.all(final>guard,axis=1)
    scores=np.min(final,axis=1)
    max_score=float(np.max(scores[feasible]))
    tie_tol=1e-12*max(1.,abs(max_score))
    tied=np.flatnonzero(feasible&(scores>=max_score-tie_tol))
    best_local=int(tied[np.argmin(indices[tied])])
    best_index=int(indices[best_local])
    actual_ball=float(prop2_limit[best_local]-budget)
    env_actual=spacing_function(points,float(budget),seeds)
    actual_slo=env_actual["lower"][positions]
    actual_shi=env_actual["upper"][positions]
    actual_margins=np.column_stack((radii-budget-alpha*actual_shi,
                                    GEOMETRIC_EPS*actual_slo-epsilon_occ,
                                    prop2_limit-budget))
    result.update(
        prop2_best_U=float(lo),
        prop2_best_candidate_index=best_index,
        prop2_supported_candidates_at_budget=int(np.count_nonzero(
            np.all(actual_margins>guard,axis=1))),
        prop2_best_ball_radius_at_budget=actual_ball,
        prop2_best_inside_cap=float(radii[best_local]-query_r[best_local]),
        prop2_best_radius_margin_at_U=float(final[best_local,0]),
        prop2_best_support_margin_at_U=float(final[best_local,1]),
        prop2_best_ball_margin_at_U=float(final[best_local,2]))
    return result


def covered_by_balls(points, candidates, accepted, budget):
    """Conditional corresponding-point containment: distance + 2U < r_obs.

    This says nothing about object identity or whether a convex hull is filled.
    The result is used only as a coverage/contamination diagnostic.
    """
    covered = np.zeros(len(points), dtype=bool)
    guard = 128 * np.finfo(float).eps * max(1., float(np.max(np.abs(points))))
    tree = cKDTree(points)
    for i in np.flatnonzero(accepted):
        radius = float(candidates["radii"][i] - 2 * budget - guard)
        if radius <= 0:
            continue
        center = candidates["centers"][i]
        ids = np.asarray(tree.query_ball_point(center, radius), dtype=int)
        # query_ball_point includes equality, while the audit uses strict margins.
        ids = ids[np.linalg.norm(points[ids] - center, axis=1) < radius]
        covered[ids] = True
    return covered


def verify_corresponding_clean(points, clean, candidates, audit, budget):
    """Falsification check on the known generator correspondence, not the proof."""
    ids, t = candidates["endpoint_ids"], candidates["endpoint_t"]
    valid = (candidates["provenance_valid"]
             & (candidates["reconstruction_error"].max(axis=1) <= audit["numerical_pad"]))
    vertices = np.empty((int(valid.sum()), 4, 3))
    vertices[:, 0] = clean[candidates["seed_ids"][valid]]
    vertices[:, 1:] = ((1 - t[valid, ..., None]) * clean[ids[valid, ..., 0]]
                       + t[valid, ..., None] * clean[ids[valid, ..., 1]])
    clean_radii = np.full(len(valid), np.nan)
    _, clean_radii[valid] = tetra_geometry(vertices)
    guard = 100 * audit["numerical_pad"]
    vertex_move = np.linalg.norm(vertices - candidates["vertices"][valid], axis=2)
    if np.any(vertex_move > budget + guard):
        raise AssertionError("frozen convex-combination vertex exceeded its error bound")
    if np.any(clean_radii[valid] < audit["radius_lower"][valid] - guard):
        raise AssertionError("inradius lower bound violated by the corresponding clean geometry")
    seeds, reverse = np.unique(candidates["seed_ids"], return_inverse=True)
    clean_unique, clean_inverse = np.unique(clean, axis=0, return_inverse=True)
    if len(clean_unique) != len(clean):
        raise AssertionError("clean identity population changed")
    actual_scale = spacing_envelope(clean_unique, 0., indices=clean_inverse[seeds])[
        "observed_calibrated"][reverse]
    if np.any(actual_scale > audit["spacing_upper"] + guard):
        raise AssertionError("calibrated clean scale exceeds the declared envelope")
    if np.any(actual_scale < audit["spacing_lower"] - guard):
        raise AssertionError("calibrated clean scale is below the declared envelope")
    return clean_radii, actual_scale, float(np.max(vertex_move, initial=0.))


def run_case(task):
    scene, seed, ratio, out = task
    started = perf_counter()
    clean, observed, truth, dims, boundary, interior, scale, budget, rotation, order = make_cloud(
        scene, seed, ratio)
    model = WaveguideV1(
        observed, kernel=TRACE, geometry_kernel=GEOMETRY, frame_kernel=GEOMETRY,
        stage=SurfaceStage(False, False), volume_aabb=True, reuse_relay_geometry=True,
        inball_min_ratio=MIN_RADIUS_RATIO, inball_fallback_ratio=None,
    )
    with InballCapture() as capture:
        raw = model.fit(random_state=seed + 2718, workers=1)
    result = model.refine(raw, SurfaceStage())
    assert len(model.points) == len(observed)
    sorted_to_input = np.argsort(model.inverse)
    clean_sorted = clean[sorted_to_input]
    candidates = concatenate_records(capture.records, model.points)
    nominal = candidates["nominal_pass"]
    tested_indices = np.flatnonzero(candidates["nominal_tested"])
    tested_query_support_ids = np.empty((0, 28), dtype=np.int64)
    same_object = np.zeros(len(nominal), dtype=bool)
    prop2_convexity_known = scene in PROP2_CONVEX_SCENES
    if len(tested_indices):
        tested_query_support_ids = model.tree.query(
            candidates["query_points"][tested_indices].reshape(-1, 3))[1].reshape(-1, 28)
        if prop2_convexity_known:
            support_input = sorted_to_input[tested_query_support_ids]
            support_truth = truth[support_input]
            support_dims = dims[support_input]
            seed_input = sorted_to_input[candidates["seed_ids"][tested_indices]]
            seed_truth = truth[seed_input]
            seed_dims = dims[seed_input]
            same_object[tested_indices] = (
                (support_truth == seed_truth[:, None]).all(axis=1)
                & (support_dims == 3).all(axis=1) & (seed_dims == 3)
            )
    prop2_audit = maximize_prop2_error_budget(
        model.points, candidates, same_object, prop2_convexity_known, budget)
    prop2_tight_audit = maximize_prop2_error_budget(
        model.points, candidates, same_object, prop2_convexity_known, budget,
        spacing_function=spacing_envelope_feasible)
    if prop2_tight_audit["prop2_best_U"] + 1e-10 < prop2_audit["prop2_best_U"]:
        raise AssertionError("Tighter spacing envelope reduced the certified Proposition 2 budget")
    if (prop2_tight_audit["prop2_supported_candidates_at_budget"]
            < prop2_audit["prop2_supported_candidates_at_budget"]):
        raise AssertionError("Tighter spacing envelope removed a previously certified candidate")
    audited = audit_candidates(model.points, candidates, budget)
    clean_radii, clean_scales, vertex_move = verify_corresponding_clean(
        model.points, clean_sorted, candidates, audited, budget)
    np.testing.assert_array_less(
        np.linalg.norm(observed - clean, axis=1),
        np.full(len(observed), budget + 100 * audited["numerical_pad"]))
    # For ONE fixed observed fit, increasing the declared budget must only remove
    # witnesses. This is separate from how newly generated noisy fits can change.
    budgets = np.asarray(RATIOS) * scale
    monotone_geom, monotone_support = [], []
    last_g = last_s = np.ones(len(nominal), dtype=bool)
    for u in budgets:
        check = audited if u == budget else audit_candidates(model.points, candidates, float(u))
        g, s = check["geometry_pass"], check["support_pass"]
        if np.any(g & ~last_g) or np.any(s & ~last_s):
            raise AssertionError("a larger budget introduced a new retained witness")
        if np.any(g & ~nominal) or np.any(s & ~g):
            raise AssertionError("audit escaped the original tested nominal-pass set")
        monotone_geom.append(int(g.sum()))
        monotone_support.append(int(s.sum()))
        last_g, last_s = g, s
    unknown = audit_candidates(model.points, candidates, None)
    assert not unknown["support_pass"].any() and not unknown["geometry_pass"].any()
    masks = {}
    for key, accepted, u in (("nominal_ball", nominal, 0.),
                             ("geometry_ball", audited["geometry_pass"], budget),
                             ("supported_ball", audited["support_pass"], budget)):
        masks[key] = covered_by_balls(model.points, candidates, accepted, u)[model.inverse]
        masks[key + "_overlay"] = masks[key] & (result.dimensions == 3)
    assert not np.any(masks["supported_ball"] & ~masks["geometry_ball"])
    assert not np.any(masks["geometry_ball"] & ~masks["nominal_ball"])
    body, nuisance = dims == 3, dims != 3
    row = {
        "scene": scene, "seed": seed, "ratio": ratio, "reference_scale": scale,
        "U": budget, "points": len(observed), "body_points": int(body.sum()),
        "nuisance_points": int(nuisance.sum()), "outlier_points": int((dims == 0).sum()),
        "max_displacement": float(np.linalg.norm(observed - clean, axis=1).max()),
        "max_frozen_vertex_displacement": vertex_move,
        "population_stable": audited["population_stable"],
        "min_pair_distance": audited["min_pair_distance"],
        "inball_calls": len(capture.records), "candidates": len(nominal),
        "actually_tested_candidates": int(candidates["nominal_tested"].sum()),
        "invalid_provenance_candidates": int((~candidates["provenance_valid"]).sum()),
        "nominal_witnesses": int(nominal.sum()),
        **maximize_worst_case_budget(model.points, candidates),
        "prop2_convexity_known": bool(prop2_convexity_known),
        "prop2_oracle_same_object_candidates": int(np.count_nonzero(
            nominal & same_object)),
        **prop2_audit,
        **{key.replace("prop2_", "prop2_tight_", 1): value
           for key, value in prop2_tight_audit.items()},
        "geometry_witnesses": int(audited["geometry_pass"].sum()),
        "supported_witnesses": int(audited["support_pass"].sum()),
        "geometry_abstained_nominal": int((nominal & ~audited["geometry_pass"]).sum()),
        "support_abstained_geometry": int((audited["geometry_pass"] & ~audited["support_pass"]).sum()),
        "query_outside_common_ball": int((audited["geometry_pass"] &
                                           (audited["query_inside_margin"] <= audited["numerical_pad"])).sum()),
        "query_support_margin_failed": int((audited["geometry_pass"] &
                                             (audited["query_support_margin"] <= audited["numerical_pad"])).sum()),
        "baseline_3d": int((result.dimensions == 3).sum()),
        "baseline_true_body_3d": int((body & (result.dimensions == 3)).sum()),
        "baseline_false_3d": int((nuisance & (result.dimensions == 3)).sum()),
        "baseline_outlier_3d": int(((dims == 0) & (result.dimensions == 3)).sum()),
        "physical_ownership_certified": 0,
        "physical_ownership_unresolved": len(observed),
        "bounded_correspondence_checks_passed": True,
        "fixed_observation_budget_monotonicity_passed": True,
        "unknown_budget_abstains": True,
        "clean_sha256": digest(clean), "observed_sha256": digest(observed),
    }
    for key, mask in masks.items():
        row[key + "_points"] = int(mask.sum())
        row[key + "_body"] = int((mask & body).sum())
        row[key + "_nuisance"] = int((mask & nuisance).sum())
        row[key + "_outliers"] = int((mask & (dims == 0)).sum())
    row["body_abstained_by_overlay"] = int((body & ~masks["supported_ball_overlay"]).sum())
    arrays = {
        "clean": clean, "observed": observed, "truth": truth, "true_dimensions": dims,
        "body_boundary": boundary, "body_strict_interior": interior,
        "rotation": rotation, "canonical_order": order, "sorted_to_input": sorted_to_input,
        "baseline_labels": result.labels, "baseline_dimensions": result.dimensions,
        "baseline_raw_labels": raw.labels, "baseline_raw_dimensions": raw.dimensions,
        "baseline_covered": result.covered, "baseline_nominal_certified": result.certified,
        "baseline_stats_json": json.dumps(result.stats, sort_keys=True),
        "candidate_seed_ids": candidates["seed_ids"],
        "candidate_endpoint_ids": candidates["endpoint_ids"],
        "candidate_endpoint_t": candidates["endpoint_t"],
        "candidate_provenance_valid": candidates["provenance_valid"],
        "candidate_reconstruction_error": candidates["reconstruction_error"],
        "candidate_radii": candidates["radii"], "candidate_centers": candidates["centers"],
        "candidate_clean_radii": clean_radii, "candidate_clean_scales": clean_scales,
        "tested_candidate_indices": np.flatnonzero(candidates["nominal_tested"]),
        "tested_candidate_vertices": candidates["vertices"][candidates["nominal_tested"]],
        "tested_query_points": candidates["query_points"][candidates["nominal_tested"]],
        "tested_query_distances": candidates["query_distances"][candidates["nominal_tested"]],
        "tested_query_support_ids": tested_query_support_ids,
        "candidate_eps": candidates["eps"], "candidate_call_ids": candidates["call_ids"],
        "candidate_nominal_tested": candidates["nominal_tested"],
        "candidate_nominal_pass": nominal,
        "budget_sweep_U": budgets, "budget_sweep_geometry_counts": np.asarray(monotone_geom),
        "budget_sweep_support_counts": np.asarray(monotone_support),
        "physical_ownership_state": np.full(len(observed), "unresolved", dtype="U10"),
        **masks,
    }
    for key, value in audited.items():
        if isinstance(value, np.ndarray):
            arrays["audit_" + key] = value
    row["seconds"] = perf_counter() - started
    arrays["metadata_json"] = json.dumps(row, sort_keys=True)
    cloud_id = f"{scene}_s{seed}_u{int(round(ratio * 1000)):03d}"
    path = Path(out) / "cases" / (cloud_id + ".npz")
    np.savez_compressed(path, **arrays)
    row["case_file"] = str(path.relative_to(out))
    row["case_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (Path(out) / "rows" / (cloud_id + ".json")).write_text(json.dumps(row, indent=2) + "\n")
    return row


def summarize(rows):
    counts = ("points", "body_points", "nuisance_points", "candidates", "nominal_witnesses",
              "geometry_witnesses", "supported_witnesses", "baseline_3d", "baseline_true_body_3d",
              "baseline_false_3d", "baseline_outlier_3d", "geometry_abstained_nominal",
              "support_abstained_geometry", "query_outside_common_ball", "query_support_margin_failed",
              "body_abstained_by_overlay", "physical_ownership_certified", "physical_ownership_unresolved",
              "prop2_oracle_same_object_candidates", "prop2_eligible_candidates",
              "prop2_supported_candidates_at_budget", "prop2_tight_eligible_candidates",
              "prop2_tight_supported_candidates_at_budget")
    counts += tuple(key for key in rows[0] if key.startswith(("nominal_ball_", "geometry_ball_",
                                                            "supported_ball_")))
    strata = []
    for scene in dict.fromkeys(r["scene"] for r in rows):
        for ratio in RATIOS:
            group = [r for r in rows if r["scene"] == scene and r["ratio"] == ratio]
            if not group:
                continue
            best_u=np.asarray([r["best_witness_U"] for r in group],dtype=float)
            best_u_ratio=np.asarray([r["best_witness_U"]/r["reference_scale"] for r in group],dtype=float)
            prop2_u=np.asarray([r["prop2_best_U"] for r in group],dtype=float)
            prop2_tight_u=np.asarray([r["prop2_tight_best_U"] for r in group],dtype=float)
            prop2_theorem=np.asarray([r["prop2_theorem_Umax"] for r in group],dtype=float)
            prop2_ball=np.asarray([
                0. if r["prop2_best_ball_radius_at_budget"] is None
                else r["prop2_best_ball_radius_at_budget"] for r in group],dtype=float)
            positive=best_u>0.
            prop2_positive=prop2_u>0.
            prop2_tight_positive=prop2_tight_u>0.
            item = {"scene": scene, "ratio": ratio, "n_clouds": len(group),
                    **{key: sum(r[key] for r in group) for key in counts},
                    "population_unstable_clouds": sum(not r["population_stable"] for r in group),
                    "clouds_with_nominal_witness": sum(r["nominal_witnesses"] > 0 for r in group),
                    "clouds_with_geometry_witness": sum(r["geometry_witnesses"] > 0 for r in group),
                    "clouds_with_supported_witness": sum(r["supported_witnesses"] > 0 for r in group),
                    "clouds_with_positive_max_witness_U": int(positive.sum()),
                    "max_witness_U_median": float(np.median(best_u)),
                    "max_witness_U_q10": float(np.quantile(best_u,.10)),
                    "max_witness_U_q90": float(np.quantile(best_u,.90)),
                    "max_witness_U_max": float(np.max(best_u)),
                    "max_witness_U_over_reference_scale_median": float(np.median(best_u_ratio)),
                    "max_witness_U_over_reference_scale_q10": float(np.quantile(best_u_ratio,.10)),
                    "clouds_with_positive_prop2_U": int(prop2_positive.sum()),
                    "prop2_best_U_median": float(np.median(prop2_u)),
                    "prop2_best_U_q10": float(np.quantile(prop2_u,.10)),
                    "prop2_best_U_q90": float(np.quantile(prop2_u,.90)),
                    "clouds_with_positive_prop2_tight_U": int(prop2_tight_positive.sum()),
                    "prop2_tight_best_U_median": float(np.median(prop2_tight_u)),
                    "prop2_tight_best_U_q10": float(np.quantile(prop2_tight_u,.10)),
                    "prop2_tight_best_U_q90": float(np.quantile(prop2_tight_u,.90)),
                    "prop2_tight_gain_median": float(np.median(prop2_tight_u-prop2_u)),
                    "prop2_theorem_Umax_median": float(np.median(prop2_theorem)),
                    "prop2_best_ball_radius_at_budget_median": float(np.median(prop2_ball)),
                    "prop2_convexity_known_clouds": sum(bool(r["prop2_convexity_known"]) for r in group),
                    "mean_seconds": float(np.mean([r["seconds"] for r in group]))}
            for name in ("nominal_ball_overlay", "geometry_ball_overlay", "supported_ball_overlay"):
                retained = item[name + "_points"]
                item[name + "_coverage"] = retained / item["points"]
                item[name + "_empirical_contamination"] = (
                    item[name + "_nuisance"] / retained if retained else None)
                item[name + "_body_coverage"] = (
                    item[name + "_body"] / item["body_points"] if item["body_points"] else None)
            strata.append(item)
    return {"completed": True, "scope": "frozen_witness_geometry_and_finite_query_support_only",
            "end_to_end_noise_robustness_established": False,
            "physical_membership_certification_implemented": False,
            "production_algorithm_changed": False,
            "threshold": MIN_RADIUS_RATIO, "fallback_ratio": None,
            "n_clouds": len(rows), "strata": strata,
            "all_correspondence_checks_passed": all(r["bounded_correspondence_checks_passed"] for r in rows),
            "all_fixed_observation_budget_checks_passed": all(r["fixed_observation_budget_monotonicity_passed"]
                                                             for r in rows),
            "all_unknown_budget_checks_passed": all(r["unknown_budget_abstains"] for r in rows),
            "interpretation": [
                "The mathematical bounds concern convex hulls of fixed corresponding vertices.",
                "A finite nearby-support stencil is not a physical filling or membership guarantee.",
                "Overlay masks are diagnostics, not replacements for production labels.",
                "Overlay false assignments cannot increase by construction; this is not an empirical safety proof.",
                "Fresh noisy fits may change candidates; monotonicity is checked on each fixed observed fit.",
                "Floating point uses a guard but is not formally verified interval arithmetic.",
                "No radius/noise parameter is selected using test truth or post-hoc recall.",
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/tmp/wg-bounded-uncertainty"))
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--ratios", nargs="+", type=float, choices=RATIOS, default=list(RATIOS))
    args = parser.parse_args()
    if args.trials < 1 or args.jobs < 1:
        parser.error("trials and jobs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("kernels", "cases", "rows"):
        (args.out / name).mkdir(exist_ok=True)
    if list((args.out / "rows").glob("*.json")):
        parser.error("output already contains results; use a fresh directory")
    repo = Path(__file__).resolve().parents[1]
    sources = sorted(set(list((repo / "waveguide").rglob("*.py"))
                         + list((repo / "waveguide").rglob("*.c"))
                         + list((repo / "waveguide").rglob("*.cpp"))
                         + list((repo / "experiments/six_local_fixes").glob("*.py"))
                         + [Path(__file__), repo / "benchmarks/run_lf6_paired_diagnostic.py"]))
    manifest = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "completed": False,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True),
        "source_sha256": {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "seeds": list(range(73100, 73100 + args.trials)), "ratios": args.ratios,
        "uncertainty_provenance": "synthetic_bounded",
        "uncertainty_unit": "median second-other-neighbor distance of the fixed unique clean scene",
        "sampling_model": "one corresponding point per pre-deduplicated clean identity; bounded radial noise",
        "noise_pairing": "same clean pose/order, direction and radial fraction at every ratio for a seed",
        "truth_usage": "evaluation only; no candidate, bound or threshold selection",
        "candidate_population": "actual inball_test calls of unchanged nominal WaveguideV1.fit",
        "nominal_candidate_set": "actually tested and passed by original native occupancy query",
        "witness_model": "fixed endpoint raw point identities and observed convex-combination weights",
        "query_model": "fixed original 28 world-coordinate query locations; require common-ball containment",
        "ownership_policy": "unresolved for every point; geometric overlays are diagnostic only",
        "numerics": "float64, engineering margin 128*machine_epsilon*max(1,maxabs(points)); not interval proof",
        "fallback_ratio": None, "radius_ratio": MIN_RADIUS_RATIO, "geometric_eps_multiplier": GEOMETRIC_EPS,
        "thread_environment": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        "input_sha256": {"benchmarks/data/cad/cad_coordinates.csv": hashlib.sha256(
            (repo / "benchmarks/data/cad/cad_coordinates.csv").read_bytes()).hexdigest()},
        "scene_counts": {scene: {"unique_clean_points": len(base_scene(scene)[0]),
                                  "reference_scale": base_scene(scene)[-1]} for scene in args.scenes},
    }
    path = args.out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    compile_kernel(args.out / "kernels/trace.so")
    compile_geometry(args.out / "kernels/geometry.so")
    tasks = [(scene, seed, ratio, str(args.out)) for scene in args.scenes
             for seed in manifest["seeds"] for ratio in args.ratios]
    rows = []
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=init_worker,
                             initargs=(str(args.out / "kernels"),)) as pool:
        futures = {pool.submit(run_case, task): task[:3] for task in tasks}
        for future in as_completed(futures):
            rows.append(future.result())
            if len(rows) % 20 == 0 or len(rows) == len(tasks):
                print(json.dumps({"completed": len(rows), "total": len(tasks),
                                  "elapsed_seconds": round(perf_counter() - started, 2),
                                  "last": futures[future]}), flush=True)
    rows.sort(key=lambda r: (SCENES.index(r["scene"]), r["ratio"], r["seed"]))
    with (args.out / "cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summarize(rows), indent=2) + "\n")
    manifest.update(completed=True, completed_at_utc=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds=perf_counter() - started,
                    peak_children_rss_kib_linux=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                    case_sha256={r["case_file"]: r["case_sha256"] for r in rows})
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"completed": True, "clouds": len(rows), "out": str(args.out)}), flush=True)


if __name__ == "__main__":
    main()
