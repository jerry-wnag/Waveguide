"""Test LF1 alone against saved LF6 boundary controls.

Replay the saved baseline exactly, then enable the optional 1.18 -> 0.90
fallback only on inputs whose baseline has no volume channel. Positive baseline
volume counts prove that the remaining inputs cannot trigger this fallback.
The process exits successfully when the experiment completes; read
``summary.json:safety_gate_passed`` for the acceptance decision. No soft-shell
option, new geometric threshold, or truth-dependent algorithm gate is enabled.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess

import numpy as np
import scipy
import sklearn

from benchmarks.run_lf6_paired_diagnostic import describe, digest
from waveguide._engine import verify
from waveguide._engine.native import compile_kernel
from waveguide._engine.solid import compile_geometry


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows, fieldnames=None):
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def assert_saved_baseline(case, arrays, model, raw, result):
    hard, volume = model._volume_masks
    replay = {
        "baseline_labels": result.labels, "baseline_dimensions": result.dimensions,
        "baseline_raw_labels": raw.labels, "baseline_raw_dimensions": raw.dimensions,
        "baseline_covered": result.covered, "baseline_volume_core": volume[model.inverse],
        "baseline_hard_core": hard[model.inverse],
        "baseline_eligible": model._eligible[model.inverse],
    }
    for name, value in replay.items():
        np.testing.assert_array_equal(value, arrays[name], err_msg=f"{case}: {name}")


def run_case(record, inputs, out, kernels):
    case = record["case"]
    source_path = inputs / f"{case}.npz"
    with np.load(source_path, allow_pickle=False) as saved:
        arrays = {k: saved[k].copy() for k in saved.files
                  if not k.startswith(("soft_guard_", "soft_no_rank_"))}
    points, truth, dimensions, face, interior = (
        arrays[k] for k in ("points", "truth", "dimensions", "body_face", "body_strict_interior"))
    assert digest(points, "<f8") == record["xyz_sha256"], case
    seed = int(record["seed"])
    baseline, base_raw, base, base_wall, base_cpu = verify.fit("v1_indexed", points, seed, kernels)
    assert_saved_baseline(case, arrays, baseline, base_raw, base)
    assert int(base.stats["volume_channels"]) == 0, case
    baseline_metrics = describe(baseline, base, truth, dimensions, face, interior)
    for metric in ("ari", "sheet_as3d", "body_not3d", "sheet_body_main_merge"):
        assert abs(float(baseline_metrics[metric]) - float(record[metric])) < 1e-12, (case, metric)
    model, raw, result, wall, cpu = verify.fit(
        "v1_indexed", points, seed, kernels, inball_fallback_ratio=.90)
    assert model.soft_shell is False and model.intersection_fragments is False
    metrics = describe(model, result, truth, dimensions, face, interior)
    hard, volume = model._volume_masks
    newly_false = (truth == 1) & (result.dimensions == 3) & (arrays["baseline_dimensions"] != 3)
    newly_missed = (truth == 2) & (result.dimensions != 3) & (arrays["baseline_dimensions"] == 3)
    arrays.update(
        baseline_certified=base.certified, baseline_raw_covered=base_raw.covered,
        baseline_raw_certified=base_raw.certified,
        fallback_labels=result.labels, fallback_dimensions=result.dimensions,
        fallback_raw_labels=raw.labels, fallback_raw_dimensions=raw.dimensions,
        fallback_covered=result.covered, fallback_certified=result.certified,
        fallback_raw_covered=raw.covered, fallback_raw_certified=raw.certified,
        fallback_volume_core=volume[model.inverse], fallback_hard_core=hard[model.inverse],
        fallback_eligible=model._eligible[model.inverse], new_sheet_false3d=newly_false,
        new_body_missed=newly_missed,
    )
    adopted = int(result.stats.get("inball_fallback_adopted", 0))
    if not adopted:
        for name in ("labels", "dimensions", "raw_labels", "raw_dimensions", "covered",
                     "certified", "raw_covered", "raw_certified", "volume_core", "hard_core", "eligible"):
            np.testing.assert_array_equal(arrays["baseline_" + name], arrays["fallback_" + name],
                                          err_msg=f"{case}: unadopted retry changed {name}")
    row = {
        "case": case, "scene": record["scene"], "jitter": float(record["jitter"]),
        "trial": int(record["trial"]), "seed": seed, "fit_random_state": seed + 2718,
        "xyz_sha256": record["xyz_sha256"], "source_npz_sha256": file_sha256(source_path),
        "baseline_exact_replay": 1, "soft_shell": False, "high_ratio": 1.18, "fallback_ratio": .90,
        "fallback_tried": int(result.stats.get("inball_fallback_tried", 0)),
        "fallback_adopted": adopted, "base_chord_checks": int(base.stats.get("chord_checks", 0)),
        "base_chord_rejected": int(base.stats.get("chord_rejected", 0)),
        "new_sheet_false3d": int(newly_false.sum()), "new_body_missed": int(newly_missed.sum()),
        "new_false3d_in_volume_core": int((newly_false & volume[model.inverse]).sum()),
        "new_false3d_in_hard_core": int((newly_false & hard[model.inverse]).sum()),
        "new_false3d_eligible": int((newly_false & model._eligible[model.inverse].astype(bool)).sum()),
        "labels_changed": int(np.count_nonzero(result.labels != arrays["baseline_labels"])),
        "dimensions_changed": int(np.count_nonzero(result.dimensions != arrays["baseline_dimensions"])),
        "labels_sha256": digest(result.labels, "<i8"), "dimensions_sha256": digest(result.dimensions, "<i8"),
        "seconds": wall, "cpu_seconds": cpu, "baseline_replay_seconds": base_wall,
        "baseline_replay_cpu_seconds": base_cpu,
        "retry_seconds": float(result.stats.get("inball_fallback_seconds", 0.)),
    }
    for metric in ("ari", "body_3d_recall", "sheet_2d_recall", "sheet_as3d", "body_not3d",
                   "body_face_not3d", "body_strict_interior_not3d", "sheet_in_body_main_label",
                   "sheet_body_main_merge", "present_macro_f1", "volume_channels"):
        row["base_" + metric] = baseline_metrics[metric]
        row["final_" + metric] = metrics[metric]
        row["delta_" + metric] = metrics[metric] - baseline_metrics[metric]
    arrays.update(metadata_json=json.dumps(row, sort_keys=True),
                  baseline_stats_json=json.dumps(base.stats, sort_keys=True),
                  fallback_stats_json=json.dumps(result.stats, sort_keys=True))
    np.savez_compressed(out / f"{case}.npz", **arrays)
    (out / f"{case}.stats.json").write_text(json.dumps({"baseline": base.stats, "fallback": result.stats},
                                                    indent=2) + "\n")
    return row


def summarize(rows):
    def total(key):
        return sum(r[key] for r in rows)

    summary = {
        "selected_cases": len(rows), "baseline_exact_replays": total("baseline_exact_replay"),
        "tried": total("fallback_tried"), "adopted": total("fallback_adopted"),
        "new_sheet_false3d": total("new_sheet_false3d"),
        "cases_new_sheet_false3d": sum(r["new_sheet_false3d"] > 0 for r in rows),
        "new_body_missed": total("new_body_missed"),
        "base_body_not3d": total("base_body_not3d"), "final_body_not3d": total("final_body_not3d"),
        "base_main_merge_cases": total("base_sheet_body_main_merge"),
        "final_main_merge_cases": total("final_sheet_body_main_merge"),
        "new_main_merge_cases": sum(r["delta_sheet_body_main_merge"] > 0 for r in rows),
        "no_adoption_exact_output_cases": sum(not r["fallback_adopted"] for r in rows),
        "base_mean_ari": float(np.mean([r["base_ari"] for r in rows])) if rows else None,
        "final_mean_ari": float(np.mean([r["final_ari"] for r in rows])) if rows else None,
        "new_false3d_locations": {key: total("new_false3d_" + key)
                                  for key in ("in_volume_core", "in_hard_core", "eligible")},
        "ari_decreased_cases": [{k: r[k] for k in ("case", "base_ari", "final_ari", "delta_ari")}
                                for r in rows if r["delta_ari"] < 0],
        "strata": [],
    }
    for scene, jitter in sorted({(r["scene"], r["jitter"]) for r in rows}):
        group = [r for r in rows if (r["scene"], r["jitter"]) == (scene, jitter)]
        fields = ("fallback_tried", "fallback_adopted", "new_sheet_false3d", "base_body_not3d",
                  "final_body_not3d", "base_sheet_body_main_merge", "final_sheet_body_main_merge")
        summary["strata"].append({"scene": scene, "jitter": jitter, "n": len(group),
                                  **{key: sum(r[key] for r in group) for key in fields},
                                  "base_mean_ari": float(np.mean([r["base_ari"] for r in group])),
                                  "final_mean_ari": float(np.mean([r["final_ari"] for r in group]))})
    failures = [key for key in ("new_sheet_false3d", "new_body_missed", "new_main_merge_cases")
                if summary[key] > 0]
    summary.update(safety_gate_passed=not failures, safety_gate_failures=failures,
                   safety_scope="only the measured saved controls; no distribution-wide guarantee",
                   process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   peak_memory_scope="entire Linux process, not an isolated fit peak")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("/tmp/wg-lf6-results"))
    parser.add_argument("--out", type=Path, default=Path("/tmp/wg-lf1-boundary-results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # Do not leave an earlier acceptance decision next to an incomplete new run.
    (args.out / "summary.json").unlink(missing_ok=True)
    all_rows = [r for r in csv.DictReader((args.inputs / "metrics.csv").open())
                if r["variant"] == "baseline"]
    if not all_rows or len({r["case"] for r in all_rows}) != len(all_rows):
        parser.error("Expected one saved baseline row per input")
    selected, excluded = [], []
    for record in all_rows:
        if Path(record["case"]).name != record["case"] or int(record["volume_channels"]) < 0:
            parser.error("Invalid saved baseline case or volume count")
        with np.load(args.inputs / f"{record['case']}.npz", allow_pickle=False) as saved:
            assert digest(saved["points"], "<f8") == record["xyz_sha256"], record["case"]
        if int(record["volume_channels"]) == 0:
            selected.append(record)
        else:
            excluded.append({"case": record["case"], "scene": record["scene"], "seed": record["seed"],
                             "jitter": record["jitter"], "xyz_sha256": record["xyz_sha256"],
                             "baseline_volume_channels": int(record["volume_channels"]),
                             "reason": "positive baseline volume_channels makes fallback predicate false"})
    write_csv(args.out / "excluded_cases.csv", excluded, fieldnames=(
        "case", "scene", "seed", "jitter", "xyz_sha256", "baseline_volume_channels", "reason"))
    repo = Path(__file__).resolve().parents[1]
    files = sorted(p for p in (repo / "waveguide").rglob("*") if p.suffix in (".py", ".c", ".cpp"))
    files += [Path(__file__), repo / "benchmarks/run_lf6_paired_diagnostic.py"]
    manifest = {
        "completed": False, "purpose": "LF1 alone on independent LF6 geometric controls",
        "inputs": str(args.inputs.resolve()), "selection": "saved baseline volume_channels == 0",
        "total_baseline_inputs": len(all_rows), "selected_inputs": len(selected), "excluded_inputs": len(excluded),
        "excluded_evidence_file": "excluded_cases.csv", "all_input_coordinate_hashes_verified": True,
        "method": "v1_indexed", "inball_min_ratio": 1.18, "inball_fallback_ratio": .90,
        "soft_shell": False, "intersection_fragments": False, "workers": 1,
        "fit_seed_formula": "saved seed + 2718", "geometry": "saved NPZ; no coordinate regeneration",
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)),
        "source_sha256": {str(p.relative_to(repo)): file_sha256(p) for p in files},
        "script_sha256": file_sha256(Path(__file__)),
        "source_metrics_sha256": file_sha256(args.inputs / "metrics.csv"),
        "source_manifest_sha256": file_sha256(args.inputs / "manifest.json"),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "acceptance": "no newly false-3D sheet points, newly missed body points, or new main-label merges",
        "completion_is_not_safety_acceptance": True,
    }
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    kernels = args.out / "kernels"
    kernels.mkdir(exist_ok=True)
    compile_kernel(kernels / "trace.so")
    compile_geometry(kernels / "geometry.so")
    rows = []
    for record in selected:
        row = run_case(record, args.inputs, args.out, kernels)
        rows.append(row)
        write_csv(args.out / "metrics.csv", rows)
        print(json.dumps({k: row[k] for k in ("case", "fallback_tried", "fallback_adopted",
                                             "new_sheet_false3d", "base_body_not3d", "final_body_not3d",
                                             "base_ari", "final_ari")}), flush=True)
    summary = summarize(rows)
    summary.update(completed=True, total_baseline_inputs=len(all_rows), excluded_inputs=len(excluded),
                   excluded_outputs="not rerun; unchanged by the positive-volume trigger predicate")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    manifest.update(completed=True, safety_gate_passed=summary["safety_gate_passed"],
                    safety_gate_failures=summary["safety_gate_failures"])
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
