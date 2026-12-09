"""Independently replay stored bounded-probe witnesses and frozen WG gates.

Default verification reads completed evidence, performs exact-neighbor queries,
and recomputes geometry, conservative margins and offline premise status.  It
does not rerun fits.  The optional original-scale replay performs native fits
and should be run after timing experiments finish, without competing for CPU.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from benchmarks.run_bounded_uncertainty import PROP2_CONVEX_SCENES
from experiments.six_local_fixes.inball_capture import _endpoint_provenance, _inball_geometry
from experiments.six_local_fixes.prop2_uncertainty import FROZEN_28_COS_DELTA
from experiments.six_local_fixes.uncertainty_bounds import spacing_envelope, tetra_geometry
from waveguide._engine import chords


MODES = ("reuse", "uniform", "directed")


def key(arrays, mode, index):
    return (int(arrays[mode + "_seed"][index]),
            arrays[mode + "_vertices"][index].tobytes(),
            arrays[mode + "_query_points"][index].tobytes())


def numeric_summary(values):
    if not values:
        return {"minimum": None, "median": None, "maximum": None}
    data = np.asarray(values, dtype=float)
    return {"minimum": data.min(axis=0).tolist(),
            "median": np.median(data, axis=0).tolist(),
            "maximum": data.max(axis=0).tolist()}


def counted(values, field):
    return dict(sorted(Counter(str(value[field]) for value in values).items()))


def verify(folder, replay_original_scales=False):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    if not manifest.get("completed"):
        raise ValueError("Verification requires a completed experiment manifest")
    repo = Path(__file__).resolve().parents[1]
    for name, expected in manifest["source_sha256"].items():
        actual = hashlib.sha256((repo / name).read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"Verifier source differs from the executed source: {name}")
    if replay_original_scales:
        from benchmarks.run_bounded_probe import init_worker
        init_worker(folder / "kernels")

    maxima = dict.fromkeys(("endpoint_reconstruction", "shell_radius", "query_reconstruction",
                           "nearest_distance", "support_distance", "geometry_radius",
                           "geometry_center", "margin_reconstruction"), 0.)
    details = []
    by_mode = {mode: {"new_witnesses": 0, "new_conditional_witnesses": 0,
                      "new_geometric_seed_regions": 0, "new_conditional_seed_regions": 0,
                      "novel_over_reuse": 0, "novel_conditional_over_reuse": 0}
               for mode in MODES}
    checked_files = 0
    replay = {"enabled": bool(replay_original_scales), "clouds": 0,
              "conditional_witnesses": 0, "original_scales": Counter(),
              "new_shell_previously_unvisited": 0, "new_shell_previously_visited": 0,
              "original_region_nominal_solid": 0,
              "reuse_endpoints_replayed_from_original_bank": 0}

    for case_name, expected_hash in sorted(manifest["case_sha256"].items()):
        path = folder / case_name
        with np.load(path, allow_pickle=False) as arrays:
            cheap_keys = {key(arrays, "cheap", i) for i in range(len(arrays["cheap_seed"]))}
            reuse_keys = {key(arrays, "reuse", i) for i in range(len(arrays["reuse_seed"]))}
            selected = [(mode, i) for mode in MODES for i in range(len(arrays[mode + "_seed"]))
                        if key(arrays, mode, i) not in cheap_keys]
            if not selected:
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
                raise AssertionError(f"Stored artifact digest mismatch: {case_name}")
            checked_files += 1
            rows = json.loads(str(arrays["rows_json"]))
            scene, ratio = rows[0]["scene"], float(rows[0]["ratio"])
            original_ids = arrays["sorted_to_input"]
            points = arrays["observed"][original_ids]
            clean = arrays["clean"][original_ids]
            truth, dimensions = arrays["truth"][original_ids], arrays["true_dimensions"][original_ids]
            np.testing.assert_array_equal(np.sort(original_ids), np.arange(len(points)))
            np.testing.assert_array_equal(np.unique(arrays["observed"], axis=0), points)
            U = float(arrays["U"])
            guard = 128 * np.finfo(float).eps * max(1., float(np.max(np.abs(points))))
            if np.max(np.linalg.norm(points - clean, axis=1)) > U + guard:
                raise AssertionError(f"Actual displacement exceeds supplied U: {case_name}")
            tree = cKDTree(points)
            seeds = np.unique([int(arrays[mode + "_seed"][i]) for mode, i in selected])
            envelope = spacing_envelope(points, U, seeds)
            if not envelope["population_stable"]:
                raise AssertionError(f"A reported witness lacks population stability: {case_name}")
            unique = {}

            for mode, i in selected:
                identity = key(arrays, mode, i)
                value = lambda name: arrays[mode + "_" + name][i]
                seed = int(value("seed"))
                row = int(np.searchsorted(seeds, seed))
                scale = float(envelope["observed_calibrated"][row])
                epsilon = .94 * scale
                vertices, center = value("vertices"), value("center")
                radius, shell = float(value("radius")), float(value("probe_radius"))
                parents, weights = value("endpoint_ids"), value("endpoint_t")
                query, distance, support = value("query_points"), value("query_distances"), value("support_ids")
                margins = value("margins")
                context = f"{case_name}: {mode}: seed {seed}"

                def require(condition, message):
                    if not condition:
                        raise AssertionError(f"{context}: {message}")

                def residual(name, actual, expected):
                    error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
                    maxima[name] = max(maxima[name], error)
                    require(np.isfinite(error) and error <= guard, name + " exceeds float64 guard")

                require(parents.shape == (3, 2) and weights.shape == (3,), "endpoint provenance shape")
                require(np.all((parents >= 0) & (parents < len(points))), "endpoint ID range")
                require(np.isfinite(weights).all() and np.all((weights >= 0.) & (weights <= 1.)),
                        "endpoint interpolation outside [0,1]")
                require(query.shape == (28, 3) and distance.shape == (28,) and support.shape == (28,),
                        "28-point evidence shape")
                require(np.all((support >= 0) & (support < len(points))), "support ID range")
                rebuilt = ((1 - weights[:, None]) * points[parents[:, 0]]
                           + weights[:, None] * points[parents[:, 1]])
                residual("endpoint_reconstruction", rebuilt, vertices[1:])
                np.testing.assert_array_equal(points[seed], vertices[0])
                q = vertices[1:] - points[seed]
                residual("shell_radius", np.linalg.norm(q, axis=1), shell)
                centers, radii = tetra_geometry(vertices[None])
                residual("geometry_radius", radii[0], radius)
                residual("geometry_center", centers[0], center)
                _, _, expected_queries = _inball_geometry(points[seed], q[None])
                residual("query_reconstruction", expected_queries[0], query)
                nearest, _ = tree.query(query, eps=0.)
                residual("nearest_distance", nearest, distance)
                residual("support_distance", np.linalg.norm(query - points[support], axis=1), nearest)

                # Recompute every frozen nominal gate from raw coordinates.
                a, b = np.triu_indices(3, 1)
                vectors = chords.unit(q)
                cosine = (vectors @ vectors.T)[a, b]
                require(np.all(cosine >= np.cos(np.deg2rad(105.)) - guard)
                        and np.all(cosine <= np.cos(np.deg2rad(35.)) + guard), "angular gate")
                determinant = abs(float(np.linalg.det(q / shell)))
                require(determinant >= .40 - guard, "determinant gate")
                chord_t = np.array([.25, .5, .75])[None, :, None]
                chord_query = points[seed] + q[a, None] * (1 - chord_t) + q[b, None] * chord_t
                radial_query = (points[seed] + shell * chords.unit(q.sum(axis=0))[None]
                                * np.array([.5, .75, 1.])[:, None])
                bulk_query = points[seed] + np.array([
                    [.25, .25, .25], [.40, .20, .20], [.20, .40, .20], [.20, .20, .40]]) @ q
                for name, samples in (("endpoint", vertices[1:]), ("chord", chord_query.reshape(-1, 3)),
                                      ("radial", radial_query), ("bulk", bulk_query)):
                    require(np.all(tree.query(samples, eps=0.)[0] <= epsilon + guard), name + " support gate")
                require(radius >= 1.18 * epsilon - guard, "unchanged 1.18 inball gate")
                require(np.all(nearest <= epsilon + guard), "28-point nominal occupancy gate")
                epsilon_occ = float(nearest.max())
                expected_margins = np.array([
                    radius - U - 1.18 * .94 * envelope["upper"][row],
                    .94 * envelope["lower"][row] - epsilon_occ,
                    .96 * radius * FROZEN_28_COS_DELTA - epsilon_occ - U,
                ])
                residual("margin_reconstruction", expected_margins, margins)
                require(np.all(margins > guard), "strict positive conservative margins")
                same_body = bool(dimensions[seed] == 3 and np.all(dimensions[support] == 3)
                                 and np.all(truth[support] == truth[seed]))
                premise = scene in PROP2_CONVEX_SCENES and same_body
                require(bool(value("offline_premise_pass")) == premise, "offline premise flag")
                detail = dict(case_file=case_name, scene=scene, ratio=ratio, seed=seed,
                              source=str(value("source")), scale=round(shell / scale, 9),
                              radius=radius, margins=margins.tolist(), epsilon_occ=epsilon_occ,
                              conditional=premise, same_body_tags=same_body,
                              convexity_predeclared=scene in PROP2_CONVEX_SCENES,
                              support_objects=np.unique(truth[support]).tolist(),
                              support_dimensions=np.unique(dimensions[support]).tolist(),
                              modes=[mode], novel_over_reuse=identity not in reuse_keys)
                if identity in unique:
                    # Shared geometry is checked in every stored arm; deduping
                    # only the report must not bypass a corrupted arm's arrays.
                    require(unique[identity]["conditional"] == premise,
                            "shared geometry has inconsistent premise status")
                    unique[identity]["modes"].append(mode)
                else:
                    unique[identity] = detail

            # Assess all mode-specific premise flags, including shared witnesses.
            cheap_seeds = set(arrays["cheap_seed"].tolist())
            cheap_good = set(arrays["cheap_seed"][arrays["cheap_offline_premise_pass"]].tolist())
            for mode in MODES:
                selected_mode = [i for m, i in selected if m == mode]
                for i in selected_mode:
                    detail = unique[key(arrays, mode, i)]
                    if bool(arrays[mode + "_offline_premise_pass"][i]) != detail["conditional"]:
                        raise AssertionError(f"Shared witness premise differs: {case_name}: {mode}")
                good = set(arrays[mode + "_seed"][arrays[mode + "_offline_premise_pass"]].tolist())
                counts = by_mode[mode]
                counts["new_witnesses"] += len(selected_mode)
                counts["new_conditional_witnesses"] += sum(unique[key(arrays, mode, i)]["conditional"]
                                                           for i in selected_mode)
                counts["new_geometric_seed_regions"] += len(set(arrays[mode + "_seed"].tolist()) - cheap_seeds)
                counts["new_conditional_seed_regions"] += len(good - cheap_good)
                counts["novel_over_reuse"] += sum(unique[key(arrays, mode, i)]["novel_over_reuse"]
                                                   for i in selected_mode)
                counts["novel_conditional_over_reuse"] += sum(
                    unique[key(arrays, mode, i)]["novel_over_reuse"]
                    and unique[key(arrays, mode, i)]["conditional"] for i in selected_mode)

            conditional = [detail for detail in unique.values() if detail["conditional"]]
            if replay_original_scales and conditional:
                _replay(arrays, rows, unique, replay)
            details.extend(unique.values())

    conditional = [detail for detail in details if detail["conditional"]]
    replay["original_scales"] = dict(sorted(replay["original_scales"].items()))
    return {
        "completed": True, "evidence_directory": str(folder.resolve()),
        "experiment_commit": manifest["git_commit"],
        "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "executed_source_hashes_match": True, "new_witness_case_hashes_match": True,
        "experiment_clouds": len(manifest["case_sha256"]), "verified_new_witness_clouds": checked_files,
        "unique_new_witnesses": len(details), "unique_new_conditional_witnesses": len(conditional),
        "by_mode": by_mode, "conditional_ratios": counted(conditional, "ratio"),
        "conditional_scenes": counted(conditional, "scene"), "conditional_scales": counted(conditional, "scale"),
        "conditional_sources": counted(conditional, "source"),
        "conditional_margin_summary": numeric_summary([detail["margins"] for detail in conditional]),
        "maximum_recomputation_residuals": maxima, "original_scale_replay": replay,
        "all_original_nominal_gates_recomputed": True,
        "physical_label_assignment_verified": False,
        "scope": "Evidence and existing nominal gates; no physical labels and no timing claims.",
        "numerics": "Float64 recomputation with recorded coordinate-scale engineering guard; not interval proof.",
        "details": details,
    }


def _replay(arrays, rows, unique, replay):
    from benchmarks.run_bounded_probe import run_fit
    model, raw, result, capture, _ = run_fit(arrays["observed"], int(rows[0]["seed"]), True)
    for field, saved in (("labels", "baseline_labels"), ("dimensions", "baseline_dimensions"),
                         ("covered", "baseline_covered"), ("certified", "baseline_nominal_certified")):
        np.testing.assert_array_equal(getattr(result, field), arrays[saved])
    replay["clouds"] += 1
    for identity, detail in unique.items():
        if not detail["conditional"]:
            continue
        seed = detail["seed"]
        regions = [capture.regions[int(index)] for candidate_seed, index in zip(
            arrays["difficult_seed_ids"], arrays["difficult_region_indices"]) if int(candidate_seed) == seed]
        if not regions:
            raise AssertionError("A new conditional witness has no original selected region")
        mode = detail["modes"][0]
        index = next(i for i in range(len(arrays[mode + "_seed"])) if key(arrays, mode, i) == identity)
        matched = None
        for region in regions:
            if detail["source"] != "reuse":
                matched = region
                break
            _, ids, weights, valid = _endpoint_provenance(
                region["probe"], seed, region["bank"], float(arrays[mode + "_probe_radius"][index]))
            good = True
            for parents, weight in zip(arrays[mode + "_endpoint_ids"][index],
                                       arrays[mode + "_endpoint_t"][index]):
                candidates = np.flatnonzero((ids == parents).all(axis=1) & (weights == weight) & valid)
                good &= len(candidates) == 1
            if good:
                matched = region
                break
        if matched is None:
            raise AssertionError("Reuse endpoint provenance is absent from the original ray bank")
        scales = tuple(round(item["radius"] / float(matched["probe"].spacing[seed]), 9)
                       for item in matched["scales"])
        replay["conditional_witnesses"] += 1
        replay["original_scales"][str(scales)] += 1
        visited = detail["scale"] in scales
        replay["new_shell_previously_visited" if visited else "new_shell_previously_unvisited"] += 1
        replay["original_region_nominal_solid"] += int(matched["nominal_solid"])
        replay["reuse_endpoints_replayed_from_original_bank"] += int(detail["source"] == "reuse")
        detail["original_visited_scales"] = list(scales)
        detail["new_shell_previously_visited"] = visited


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replay-original-scales", action="store_true")
    args = parser.parse_args()
    result = verify(args.input, args.replay_original_scales)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    summary = {name: value for name, value in result.items() if name != "details"}
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
