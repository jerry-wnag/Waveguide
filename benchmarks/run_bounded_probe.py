"""Paired, cost-bounded WG witness-search pilot at a fixed error budget.

The production fit is unchanged.  This runner compares its execution with a
read-only capture plus diagnostic witness searches.  Object truth is unavailable
to capture, auditing, region selection, directions and stopping; it is inspected
only after every search for the cloud has finished.  Positive numerical margins
are not physical object labels.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import csv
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
import sklearn

from benchmarks.run_bounded_uncertainty import (
    MIN_RADIUS_RATIO, PROP2_CONVEX_SCENES, RATIOS, SCENES, base_scene, digest,
    make_cloud,
)
from experiments.six_local_fixes.bounded_probe import Budget, search_region
from experiments.six_local_fixes.bounded_probe_capture import (
    LiteCapture, fixed_budget_audit,
)
from waveguide._engine.native import Kernel, compile_kernel
from waveguide._engine.release import WaveguideV1
from waveguide._engine.solid import GeometryKernel, compile_geometry
from waveguide._engine.surface import SurfaceStage


MODES = ("baseline", "cheap_unpruned", "cheap", "reuse", "uniform", "directed")
TRACE = GEOMETRY = None


def init_worker(kernel_dir):
    global TRACE, GEOMETRY
    TRACE = Kernel(Path(kernel_dir) / "trace.so")
    GEOMETRY = GeometryKernel(Path(kernel_dir) / "geometry.so")


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def dump_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=json_default,
                               allow_nan=False) + "\n")


def run_fit(observed, seed, capture_enabled):
    """Time construction, normal fit, capture hooks and normal refinement."""
    started = perf_counter()
    model = WaveguideV1(
        observed, kernel=TRACE, geometry_kernel=GEOMETRY, frame_kernel=GEOMETRY,
        stage=SurfaceStage(False, False), volume_aabb=True, reuse_relay_geometry=True,
        inball_min_ratio=MIN_RADIUS_RATIO, inball_fallback_ratio=None,
    )
    context = LiteCapture() if capture_enabled else nullcontext()
    with context as capture:
        raw = model.fit(random_state=seed + 2718, workers=1)
    result = model.refine(raw, SurfaceStage())
    elapsed = perf_counter() - started
    return model, raw, result, capture, elapsed


def witness_key(witness):
    """Identity suitable for comparing pruned and unpruned deterministic audits."""
    return (int(witness["seed"]),
            np.asarray(witness["vertices"], dtype="<f8").tobytes(),
            np.asarray(witness["query_points"], dtype="<f8").tobytes())


def counter_sum(*mappings):
    result = {}
    for mapping in mappings:
        for key, value in mapping.items():
            if isinstance(value, (int, float, np.integer, np.floating)):
                result[key] = result.get(key, 0) + value
    return result


def check_search_caps(answer, config, mode):
    counters = answer["counters"]
    limits = {"candidate_evaluations": config.max_candidates,
              "candidate_proposals": config.max_candidates,
              "query_points": config.max_query_points,
              "rays_added": 0 if mode == "reuse" else config.extra_rays}
    for key, limit in limits.items():
        actual = int(counters[key])
        if not 0 <= actual <= limit:
            raise AssertionError(f"{mode}: {key}={actual} exceeds cap {limit}")


def scientific_array_digest(arrays):
    """Canonical hash of result arrays, deliberately excluding timing-bearing JSON."""
    state = hashlib.sha256()
    for key in sorted(k for k in arrays if k != "rows_json"):
        value = np.ascontiguousarray(np.asarray(arrays[key]))
        if value.dtype.hasobject:
            raise ValueError("Scientific evidence must not contain object arrays")
        for header in (key, value.dtype.str, json.dumps(value.shape)):
            state.update(header.encode("utf-8") + b"\0")
        state.update(value.tobytes(order="C"))
    return state.hexdigest()


def combined_scientific_digest(rows):
    cases = {r["case_file"]: r["scientific_sha256"] for r in rows}
    payload = "".join(name + "\0" + cases[name] + "\n" for name in sorted(cases))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def probe_states(regions):
    """Save the mutable trace cache without copying shared immutable geometry."""
    result = {}
    for region in regions:
        probe = region["probe"]
        if id(probe) not in result:
            result[id(probe)] = (probe, list(probe.bridges),
                                 dict(probe._escape_neighbors), probe.ray_count)
    return result


def restore_probe_states(states):
    for probe, bridges, neighbors, ray_count in states.values():
        probe.bridges = list(bridges)
        probe._escape_neighbors = dict(neighbors)
        probe.ray_count = ray_count


def premise_audit(witnesses, scene, truth_sorted, dims_sorted):
    """Offline premise assessment; this result must never feed the searches."""
    eligible = scene in PROP2_CONVEX_SCENES
    passed = []
    for witness in witnesses:
        seed = int(witness["seed"])
        support = np.asarray(witness["support_ids"], dtype=int)
        same = bool(eligible and dims_sorted[seed] == 3
                    and np.all(dims_sorted[support] == 3)
                    and np.all(truth_sorted[support] == truth_sorted[seed]))
        passed.append(same)
    return np.asarray(passed, dtype=bool)


def store_witnesses(arrays, mode, witnesses, premise_pass):
    """Store replayable numerical witnesses in object-free NPZ arrays."""
    count = len(witnesses)
    specs = {
        "seed": ((), np.int64), "endpoint_ids": ((3, 2), np.int64),
        "endpoint_t": ((3,), float), "vertices": ((4, 3), float),
        "center": ((3,), float), "radius": ((), float),
        "query_points": ((28, 3), float), "query_distances": ((28,), float),
        "support_ids": ((28,), np.int64), "margins": ((3,), float),
        "probe_radius": ((), float),
    }
    for key, (shape, dtype) in specs.items():
        arrays[f"{mode}_{key}"] = np.asarray(
            [w[key] for w in witnesses], dtype=dtype).reshape((count,) + shape)
    arrays[f"{mode}_source"] = np.asarray(
        [w.get("source", "nominal") for w in witnesses], dtype="U16")
    arrays[f"{mode}_ball_radius"] = np.asarray(
        [w.get("ball_radius", np.asarray(w["margins"])[2]) for w in witnesses],
        dtype=float)
    arrays[f"{mode}_offline_premise_pass"] = premise_pass


def run_case(task):
    scene, seed, ratio, out, config_dict = task
    out = Path(out)
    config = Budget(**config_dict)
    (clean, observed, truth, dims, boundary, interior, scale, budget,
     rotation, canonical_order) = make_cloud(scene, seed, ratio)
    # Balance the ordering of the two full fits over cloud seeds/ratios/scenes.
    parity = (seed + SCENES.index(scene) + RATIOS.index(ratio)) % 2
    fit_order = (False, True) if parity == 0 else (True, False)
    fits = {captured: run_fit(observed, seed, captured) for captured in fit_order}
    model, raw, result, capture, capture_seconds = fits[True]
    _, baseline_raw, baseline, _, baseline_seconds = fits[False]
    for name in ("labels", "dimensions", "covered", "certified"):
        np.testing.assert_array_equal(getattr(baseline, name), getattr(result, name))
    for name in ("labels", "dimensions"):
        np.testing.assert_array_equal(getattr(baseline_raw, name), getattr(raw, name))
    if len(model.points) != len(observed):
        raise AssertionError("Observed population unexpectedly changed during preprocessing")

    # Audit both orders, so pruning has an explicit fixed-candidate comparison.
    audits = {}
    for prune in ((False, True) if parity == 0 else (True, False)):
        started = perf_counter()
        audit = fixed_budget_audit(capture, budget, max_regions=config.max_regions,
                                   prune=prune)
        audit["measured_seconds"] = perf_counter() - started
        audits[prune] = audit
    cheap = audits[True]
    if [witness_key(w) for w in cheap["witnesses"]] != [
            witness_key(w) for w in audits[False]["witnesses"]]:
        raise AssertionError("Upper-bound pruning changed the fixed-audit witnesses")
    if cheap["difficult"] != audits[False]["difficult"]:
        raise AssertionError("Upper-bound pruning changed selected difficult regions")
    if len(cheap["difficult"]) > config.max_regions:
        raise AssertionError("Difficult-region cap exceeded")

    states = probe_states(capture.regions)
    searches = {mode: [] for mode in ("reuse", "uniform", "directed")}
    # The reuse phase is common. Each supplemental mode receives the same
    # snapshot and restored mutable probe state; neither mode sees the other's
    # new trajectories or newly populated escape-neighbor cache.
    for index in cheap["difficult"]:
        region = capture.regions[index]
        region_seed = int(region["seed"])
        answer = search_region(
            region["probe"], region_seed, region["bank"], budget,
            cheap["spacing_lower"][region_seed], cheap["spacing_upper"][region_seed],
            cheap["guard"], mode="reuse", observed_scales=region["scales"],
            population_stable=cheap["population_stable"], config=config,
        )
        check_search_caps(answer, config, "reuse")
        searches["reuse"].append(answer)
    supplemental_order = ("uniform", "directed") if parity == 0 else ("directed", "uniform")
    for mode in supplemental_order:
        restore_probe_states(states)
        for index, previous in zip(cheap["difficult"], searches["reuse"]):
            region = capture.regions[index]
            region_seed = int(region["seed"])
            answer = search_region(
                region["probe"], region_seed, region["bank"], budget,
                cheap["spacing_lower"][region_seed], cheap["spacing_upper"][region_seed],
                cheap["guard"], mode=mode, snapshot=previous["snapshot"],
                observed_scales=region["scales"],
                population_stable=cheap["population_stable"], config=config,
            )
            check_search_caps(answer, config, mode)
            searches[mode].append(answer)
    restore_probe_states(states)

    all_witnesses = {"baseline": [], "cheap_unpruned": audits[False]["witnesses"],
                     "cheap": cheap["witnesses"]}
    for mode, answers in searches.items():
        all_witnesses[mode] = list(cheap["witnesses"])
        for answer in answers:
            if answer.get("witness") is not None:
                all_witnesses[mode].append(answer["witness"])

    # Every search is now complete. Only this block can access object truth.
    sorted_to_input = np.argsort(model.inverse)
    truth_sorted, dims_sorted = truth[sorted_to_input], dims[sorted_to_input]
    premise = {mode: premise_audit(witnesses, scene, truth_sorted, dims_sorted)
               for mode, witnesses in all_witnesses.items()}
    cheap_good_seeds = {int(w["seed"]) for w, okay in
                        zip(all_witnesses["cheap"], premise["cheap"]) if okay}
    cheap_geometric_seeds = {int(w["seed"]) for w in all_witnesses["cheap"]}
    arrays = {
        "clean": clean, "observed": observed, "truth": truth, "true_dimensions": dims,
        "body_boundary": boundary, "body_strict_interior": interior,
        "rotation": rotation, "canonical_order": canonical_order,
        "sorted_to_input": sorted_to_input, "U": np.asarray(budget),
        "baseline_labels": baseline.labels, "baseline_dimensions": baseline.dimensions,
        "baseline_covered": baseline.covered, "baseline_nominal_certified": baseline.certified,
        "capture_labels": result.labels, "capture_dimensions": result.dimensions,
        "difficult_region_indices": np.asarray(cheap["difficult"], dtype=np.int64),
        "difficult_seed_ids": np.asarray([capture.regions[i]["seed"]
                                           for i in cheap["difficult"]], dtype=np.int64),
    }
    rows = []
    for mode in MODES:
        witnesses = all_witnesses[mode]
        okay = premise[mode]
        store_witnesses(arrays, mode, witnesses, okay)
        if mode == "baseline":
            audit_seconds, search_seconds, counters = 0., 0., {}
            total_seconds = baseline_seconds
        else:
            audit = audits[False] if mode == "cheap_unpruned" else cheap
            audit_seconds = audit["measured_seconds"]
            search_seconds = sum(a["seconds"] for a in searches.get(mode, []))
            counters = counter_sum(audit["counters"], *[
                a["counters"] for a in searches.get(mode, [])])
            total_seconds = capture_seconds + audit_seconds + search_seconds
        good_seeds = {int(w["seed"]) for w, valid in zip(witnesses, okay) if valid}
        geometric_seeds = {int(w["seed"]) for w in witnesses}
        row = {
            "scene": scene, "seed": seed, "ratio": ratio, "mode": mode,
            "U": budget, "reference_scale": scale, "points": len(observed),
            "body_points": int(np.count_nonzero(dims == 3)),
            "convex_premise_scene": scene in PROP2_CONVEX_SCENES,
            "population_stable": bool(cheap["population_stable"]),
            "fit_order": "baseline_capture" if parity == 0 else "capture_baseline",
            "supplemental_order": ",".join(supplemental_order),
            "baseline_seconds": baseline_seconds, "capture_seconds": capture_seconds,
            "capture_overhead_seconds": capture_seconds - baseline_seconds,
            "audit_seconds": audit_seconds, "search_seconds": search_seconds,
            "end_to_end_seconds": total_seconds,
            "time_ratio_to_baseline": total_seconds / baseline_seconds,
            "production_output_parity": True, "pruning_witness_parity": True,
            "search_cost_caps_passed": True,
            "search_regions_cap": config.max_regions if mode in searches else 0,
            "search_rays_cap_per_region": config.extra_rays if mode in ("uniform", "directed") else 0,
            "search_candidates_cap_per_region": config.max_candidates if mode in searches else 0,
            "search_query_points_cap_per_region": config.max_query_points if mode in searches else 0,
            "observed_regions": len(capture.regions),
            "selected_regions": len(cheap["difficult"]) if mode in searches else 0,
            "geometric_witnesses": len(witnesses),
            "offline_conditional_witnesses": int(okay.sum()),
            "offline_premise_failed_witnesses": (
                int((~okay).sum()) if scene in PROP2_CONVEX_SCENES else 0),
            "offline_premise_unresolved_witnesses": (
                len(witnesses) if scene not in PROP2_CONVEX_SCENES else 0),
            "new_geometric_seed_regions": len(geometric_seeds - cheap_geometric_seeds),
            "new_conditional_seed_regions": len(good_seeds - cheap_good_seeds),
            "physical_labels_assigned": 0,
            "baseline_rays": int(baseline.stats.get("rays", 0)),
            "baseline_chord_checks": int(baseline.stats.get("chord_checks", 0)),
            "baseline_inball_candidates": int(baseline.stats.get("inball_candidate_count", 0)),
            "baseline_inball_tested": int(baseline.stats.get("inball_candidates_tested", 0)),
            "search_reasons_json": json.dumps([a.get("reason", "") for a in searches.get(mode, [])]),
            "audit_reason": "not_applied" if mode == "baseline" else (
                audits[False]["reason"] if mode == "cheap_unpruned" else cheap["reason"]),
            "clean_sha256": digest(clean), "observed_sha256": digest(observed),
            **{"count_" + key: value for key, value in counters.items()},
        }
        rows.append(row)
    scientific_sha256 = scientific_array_digest(arrays)
    for row in rows:
        row["scientific_sha256"] = scientific_sha256
    arrays["rows_json"] = np.asarray(json.dumps(rows, default=json_default, allow_nan=False))
    name = f"{scene}_s{seed}_u{round(1000 * ratio):03d}"
    case_path = out / "cases" / (name + ".npz")
    np.savez_compressed(case_path, **arrays)
    checksum = hashlib.sha256(case_path.read_bytes()).hexdigest()
    for row in rows:
        row.update(case_file=str(case_path.relative_to(out)), case_sha256=checksum)
    dump_json(out / "rows" / (name + ".json"), rows)
    return rows


def group_summary(rows):
    times = np.asarray([r["end_to_end_seconds"] for r in rows])
    baseline = np.asarray([r["baseline_seconds"] for r in rows])
    result = {
        "clouds": len(rows),
        "geometric_witnesses": sum(r["geometric_witnesses"] for r in rows),
        "offline_conditional_witnesses": sum(r["offline_conditional_witnesses"] for r in rows),
        "clouds_with_geometric_witness": sum(r["geometric_witnesses"] > 0 for r in rows),
        "clouds_with_conditional_witness": sum(r["offline_conditional_witnesses"] > 0 for r in rows),
        "new_geometric_seed_regions": sum(r["new_geometric_seed_regions"] for r in rows),
        "new_conditional_seed_regions": sum(r["new_conditional_seed_regions"] for r in rows),
        "offline_premise_failed_witnesses": sum(r["offline_premise_failed_witnesses"] for r in rows),
        "offline_premise_unresolved_witnesses": sum(r["offline_premise_unresolved_witnesses"] for r in rows),
        "seconds_sum": float(times.sum()),
        "seconds_median": float(np.median(times)),
        "paired_time_ratio_median": float(np.median(times / baseline)),
        "paired_time_ratio_p90": float(np.quantile(times / baseline, .9)),
        "aggregate_time_ratio": float(times.sum() / baseline.sum()),
        "audit_seconds_sum": sum(r["audit_seconds"] for r in rows),
        "search_seconds_sum": sum(r["search_seconds"] for r in rows),
        "selected_regions": sum(r["selected_regions"] for r in rows),
    }
    for key in sorted({k for r in rows for k in r if k.startswith("count_")}):
        result[key] = sum(r.get(key, 0) for r in rows)
    return result


def summarize(rows):
    by_mode = {mode: group_summary([r for r in rows if r["mode"] == mode])
               for mode in MODES}
    strata = []
    for scene in dict.fromkeys(r["scene"] for r in rows):
        for ratio in sorted({r["ratio"] for r in rows if r["scene"] == scene}):
            for mode in MODES:
                group = [r for r in rows if (r["scene"], r["ratio"], r["mode"])
                         == (scene, ratio, mode)]
                strata.append({"scene": scene, "ratio": ratio, "mode": mode,
                               **group_summary(group)})
    return {
        "completed": True, "clouds": len(rows) // len(MODES), "rows": len(rows),
        "production_algorithm_changed": False, "production_output_parity": True,
        "pruning_witness_parity": True, "physical_labels_assigned": 0,
        "search_cost_caps_passed": all(r["search_cost_caps_passed"] for r in rows),
        "scientific_combined_sha256": combined_scientific_digest(rows),
        "baseline_witness_metrics_applicable": False,
        "by_mode": by_mode, "strata": strata,
        "interpretation": [
            "The baseline has no uncertainty audit; its zero witness fields are not an absence claim.",
            "Conditional witnesses require an offline synthetic same-convex-object premise audit.",
            "No truth guides candidate selection, direction selection, triggering or stopping.",
            "Enhanced end-to-end times include capture fit, fixed-budget audit and bounded searches.",
            "Uniform and directed modes share reuse snapshots and restore probe caches before added rays.",
            "These are paired prototype wall times, not a deployment latency guarantee.",
            "Budget exhaustion means unresolved and never implies absence of a solid.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/tmp/wg-bounded-probe"))
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--ratios", nargs="+", type=float, choices=RATIOS, default=list(RATIOS))
    args = parser.parse_args()
    if args.trials < 1 or args.jobs < 1:
        parser.error("trials and jobs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("kernels", "cases", "rows"):
        (args.out / name).mkdir(exist_ok=True)
    if list((args.out / "rows").glob("*.json")):
        parser.error("output already contains results; choose a fresh directory")
    config = Budget()
    repo = Path(__file__).resolve().parents[1]
    sources = sorted(set(list((repo / "waveguide").rglob("*.py"))
                         + list((repo / "waveguide").rglob("*.c"))
                         + list((repo / "waveguide").rglob("*.cpp"))
                         + list((repo / "experiments/six_local_fixes").glob("*.py"))
                         + [Path(__file__), repo / "benchmarks/run_bounded_uncertainty.py",
                            repo / "benchmarks/run_lf6_paired_diagnostic.py"]))
    manifest = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "completed": False,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True),
        "source_sha256": {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "arguments": vars(args), "budget": asdict(config), "modes": MODES,
        "seeds": list(range(73100, 73100 + args.trials)), "ratios": args.ratios,
        "uncertainty_provenance": "synthetic_bounded",
        "uncertainty_unit": "median second-other-neighbor distance of fixed unique clean scene",
        "noise_pairing": "fixed pose/order, direction and radial fraction across ratios for each seed",
        "truth_usage": "offline premise audit only, after all modes finish; never controls search",
        "radius_ratio": MIN_RADIUS_RATIO, "fallback_ratio": None,
        "ownership_policy": "unresolved; diagnostic witnesses never replace production labels",
        "timing_scope": "construction + fit + refine + capture hooks + audit + search; excludes truth and storage",
        "timing_limit": "single paired observation per cloud/mode; not a production latency guarantee",
        "fit_order_policy": "alternate baseline/capture order using scene, ratio and seed parity",
        "supplemental_order_policy": "alternate uniform/directed; restore shared original probe state",
        "search_cost_policy": "reuse snapshot common to uniform/direct; returned cumulative search seconds included once",
        "scientific_digest_policy": "SHA256 sorted NPZ arrays except rows_json; key+NUL+dtype.str+NUL+JSON shape+NUL+C-order bytes; case paths aggregate in sorted order",
        "numerics": "float64 with engineering guard; not formally verified interval arithmetic",
        "thread_environment": {k: os.environ.get(k) for k in
                               ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "input_sha256": {"benchmarks/data/cad/cad_coordinates.csv": hashlib.sha256(
            (repo / "benchmarks/data/cad/cad_coordinates.csv").read_bytes()).hexdigest()},
        "scene_counts": {scene: {"unique_clean_points": len(base_scene(scene)[0]),
                                  "reference_scale": base_scene(scene)[-1]} for scene in args.scenes},
    }
    manifest_path = args.out / "manifest.json"
    dump_json(manifest_path, manifest)
    compile_kernel(args.out / "kernels/trace.so")
    compile_geometry(args.out / "kernels/geometry.so")
    tasks = [(scene, seed, ratio, str(args.out), asdict(config)) for scene in args.scenes
             for seed in manifest["seeds"] for ratio in args.ratios]
    rows = []
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=init_worker,
                             initargs=(str(args.out / "kernels"),)) as pool:
        pending = {pool.submit(run_case, task): task[:3] for task in tasks}
        for done, future in enumerate(as_completed(pending), 1):
            rows.extend(future.result())
            if done % 10 == 0 or done == len(tasks):
                print(json.dumps({"completed": done, "total": len(tasks),
                                  "elapsed_seconds": round(perf_counter() - started, 2),
                                  "last": pending[future]}), flush=True)
    rows.sort(key=lambda r: (SCENES.index(r["scene"]), r["ratio"], r["seed"], MODES.index(r["mode"])))
    columns = list(rows[0]) + sorted({key for row in rows for key in row} - set(rows[0]))
    with (args.out / "cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    dump_json(args.out / "summary.json", summarize(rows))
    manifest.update(
        completed=True, completed_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=perf_counter() - started,
        peak_children_rss_kib_linux=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        case_sha256={r["case_file"]: r["case_sha256"] for r in rows},
        case_scientific_sha256={r["case_file"]: r["scientific_sha256"] for r in rows},
        scientific_combined_sha256=combined_scientific_digest(rows),
    )
    dump_json(manifest_path, manifest)
    print(json.dumps({"completed": True, "clouds": len(tasks), "rows": len(rows),
                      "out": str(args.out)}), flush=True)


if __name__ == "__main__":
    main()
