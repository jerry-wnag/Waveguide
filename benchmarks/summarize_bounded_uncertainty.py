"""Paired seed-level summaries of the frozen-witness uncertainty experiment.

This is postprocessing only: it reads immutable fit rows and cases.csv, writes a
separate receipt/figure, and never edits the experiment manifest.  Statistical
units are complete seeded clouds within each scene/noise stratum, not points or
overlapping inball witnesses.  All geometric overlays remain diagnostics of
conditional frozen witnesses, not physical-membership certificates.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil

import numpy as np


BOOTSTRAP_SEED = 20261209731
BOOTSTRAP_REPLICATES = 4000
ARMS = {
    "baseline_3d": ("baseline_3d", "baseline_true_body_3d", "baseline_false_3d", "baseline_outlier_3d"),
    "nominal_ball_overlay": tuple(f"nominal_ball_overlay_{x}" for x in ("points", "body", "nuisance", "outliers")),
    "geometry_ball_overlay": tuple(f"geometry_ball_overlay_{x}" for x in ("points", "body", "nuisance", "outliers")),
    "supported_ball_overlay": tuple(f"supported_ball_overlay_{x}" for x in ("points", "body", "nuisance", "outliers")),
}
COUNT_FIELDS = (
    "points", "body_points", "nuisance_points", "outlier_points", "candidates",
    "actually_tested_candidates", "invalid_provenance_candidates", "nominal_witnesses",
    "geometry_witnesses", "supported_witnesses", "geometry_abstained_nominal",
    "support_abstained_geometry", "query_outside_common_ball", "query_support_margin_failed",
    "physical_ownership_certified", "physical_ownership_unresolved",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(directory):
    """Validate a complete experiment matrix and its paired CSV identity."""
    manifest = json.loads((directory / "manifest.json").read_text())
    if not manifest.get("completed"):
        raise ValueError("The experiment manifest does not report completion")
    paths = sorted((directory / "rows").glob("*.json"))
    rows = [json.loads(path.read_text()) for path in paths]
    identity = lambda row: (row["scene"], float(row["ratio"]), int(row["seed"]))
    by_id = {identity(row): row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate scene/ratio/seed identities")
    scenes = manifest["arguments"]["scenes"]
    ratios = manifest["ratios"]
    seeds = manifest["seeds"]
    expected = {(scene, float(ratio), int(seed)) for scene in scenes for ratio in ratios for seed in seeds}
    if set(by_id) != expected:
        raise ValueError("Rows do not form the complete declared scene/noise/seed matrix")
    with (directory / "cases.csv").open(newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    csv_by_id = {identity(row): row for row in csv_rows}
    if len(csv_by_id) != len(csv_rows) or set(csv_by_id) != expected:
        raise ValueError("cases.csv identities disagree with the JSON rows")
    check_fields = set(COUNT_FIELDS)
    for fields in ARMS.values():
        check_fields.update(fields)
    for key, row in by_id.items():
        csv_row = csv_by_id[key]
        for field in check_fields:
            if int(csv_row[field]) != int(row[field]):
                raise ValueError(f"cases.csv disagrees for {key}: {field}")
        for field in ("clean_sha256", "observed_sha256", "case_sha256"):
            if csv_row[field] != row[field]:
                raise ValueError(f"cases.csv disagrees for {key}: {field}")
        if not (row["supported_witnesses"] <= row["geometry_witnesses"] <= row["nominal_witnesses"]):
            raise ValueError(f"Witness-count subset invariant fails for {key}")
        for fields in ARMS.values():
            if row[fields[0]] != row[fields[1]] + row[fields[2]]:
                raise ValueError(f"Body/non-body count decomposition fails for {key}")
        if not (row["supported_ball_overlay_points"] <= row["geometry_ball_overlay_points"]
                <= row["nominal_ball_overlay_points"] <= row["baseline_3d"]):
            raise ValueError(f"Overlay-count subset invariant fails for {key}")
    row_inventory = "".join(f"{path.name}\t{sha256(path)}\n" for path in paths)
    return rows, manifest, hashlib.sha256(row_inventory.encode()).hexdigest()


def aggregate(rows):
    totals = {field: sum(int(row[field]) for row in rows) for field in COUNT_FIELDS}
    totals["n_clouds"] = len(rows)
    totals["population_unstable_clouds"] = sum(not row["population_stable"] for row in rows)
    totals["clouds_with_supported_witness"] = sum(row["supported_witnesses"] > 0 for row in rows)
    totals["arms"] = {}
    for arm, fields in ARMS.items():
        accepted, body, nonbody, outliers = [sum(int(row[field]) for row in rows) for field in fields]
        totals["arms"][arm] = {
            "accepted_points": accepted,
            "retained_body_points": body,
            "retained_nonbody_points": nonbody,
            "retained_outlier_points": outliers,
            "body_coverage": body / totals["body_points"] if totals["body_points"] else None,
            "empirical_body_precision": body / accepted if accepted else None,
            "empirical_contamination": nonbody / accepted if accepted else None,
            "coverage_of_all_points": accepted / totals["points"] if totals["points"] else None,
        }
    supported = totals["arms"]["supported_ball_overlay"]
    baseline = totals["arms"]["baseline_3d"]
    nominal = totals["arms"]["nominal_ball_overlay"]
    totals["supported_body_retained_over_all_body"] = {
        "numerator": supported["retained_body_points"], "denominator": totals["body_points"],
        "fraction": supported["body_coverage"],
    }
    totals["supported_body_retained_over_baseline_body"] = (
        supported["retained_body_points"] / baseline["retained_body_points"]
        if baseline["retained_body_points"] else None)
    totals["supported_body_retained_over_nominal_overlay_body"] = (
        supported["retained_body_points"] / nominal["retained_body_points"]
        if nominal["retained_body_points"] else None)
    return totals


def paired_difference(values, resampling, units):
    """Mean paired difference and percentile CI over complete seeded cases."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"mean": None, "ci95": None, "n_pairs": 0, "units": units,
                "reason": "no_true_body_points_in_this_scene"}
    draws = values[resampling].mean(axis=1)
    low, high = np.quantile(draws, [.025, .975])
    return {"mean": float(values.mean()), "ci95": [float(low), float(high)],
            "n_pairs": len(values), "units": units,
            "minimum_seed_difference": float(values.min()),
            "maximum_seed_difference": float(values.max())}


def paired_stratum(rows, scene, ratio):
    rows = sorted(rows, key=lambda row: row["seed"])
    # A named independent stream per stratum preserves results if display order
    # changes; the same resampled seed indices apply to both arms of every pair.
    seed_text = f"{BOOTSTRAP_SEED}|{scene}|{float(ratio).hex()}"
    stream_seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], "little")
    rng = np.random.default_rng(stream_seed)
    samples = rng.integers(len(rows), size=(BOOTSTRAP_REPLICATES, len(rows)))
    body_total = np.array([row["body_points"] for row in rows], dtype=float)
    if np.any(body_total > 0) and not np.all(body_total > 0):
        raise ValueError("A scene's body denominator changes from absent to present across seeds")
    result = {"scene": scene, "ratio": ratio, "seeds": [row["seed"] for row in rows],
              "bootstrap_stream_seed": stream_seed, **aggregate(rows), "paired_comparisons": {}}
    supported_body = np.array([row["supported_ball_overlay_body"] for row in rows], dtype=float)
    supported_false = np.array([row["supported_ball_overlay_nuisance"] for row in rows], dtype=float)
    for comparator in ("baseline_3d", "nominal_ball_overlay"):
        _, body_field, false_field, _ = ARMS[comparator]
        body_difference = (
            (supported_body - np.array([row[body_field] for row in rows])) / body_total
            if np.all(body_total > 0) else np.empty(0))
        false_difference = supported_false - np.array([row[false_field] for row in rows])
        comparison = {
            "direction": "supported_ball_overlay minus comparator",
            "body_coverage_difference": paired_difference(body_difference, samples, "fraction_of_true_body"),
            "false3d_count_difference": paired_difference(false_difference, samples, "points_per_fit"),
            "false3d_count_difference_total": int(false_difference.sum()),
        }
        body_stats = comparison["body_coverage_difference"]
        comparison["body_coverage_difference_percentage_points"] = {
            "mean": None if body_stats["mean"] is None else 100*body_stats["mean"],
            "ci95": None if body_stats["ci95"] is None else [100*x for x in body_stats["ci95"]],
        }
        result["paired_comparisons"][comparator] = comparison
    return result


def render_figure(totals, output_stem, scene_count, seed_count):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.hashsalt": "wg-bounded-uncertainty-20261209",
    })
    x = np.array([row["ratio"] for row in totals])
    figure, axes = plt.subplots(1, 3, figsize=(15.6, 5.4))
    styles = (("Nominal", "nominal_witnesses", "nominal_ball_overlay", "#64748b", "o"),
              ("Geometry bound", "geometry_witnesses", "geometry_ball_overlay", "#2563eb", "s"),
              ("Finite support", "supported_witnesses", "supported_ball_overlay", "#16803c", "^"))
    for label, witness_field, arm, color, marker in styles:
        axes[0].plot(x, [row[witness_field] for row in totals], label=label,
                     color=color, marker=marker, linewidth=2, markersize=5)
        axes[1].plot(x, [row["arms"][arm]["body_coverage"] for row in totals],
                     label=label, color=color, marker=marker, linewidth=2, markersize=5)
        axes[2].plot(x, [row["arms"][arm]["retained_nonbody_points"] for row in totals],
                     label=label, color=color, marker=marker, linewidth=2, markersize=5)
    axes[2].plot(x, [row["arms"]["baseline_3d"]["retained_nonbody_points"] for row in totals],
                 label="Baseline 3D", color="#b45309", marker="D", linewidth=2, markersize=5)
    axes[0].set_title("A  Retained frozen witnesses", loc="left", fontweight="bold")
    axes[0].set_ylabel("Witness count (descriptive total)")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False, loc="center right", fontsize=9)
    axes[1].set_title("B  Conditional body coverage", loc="left", fontweight="bold")
    axes[1].set_ylabel("Body points retained / all true-body points")
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
    axes[1].set_ylim(bottom=0)
    axes[1].text(.98, .98, "Geometric overlays only",
                 transform=axes[1].transAxes, ha="right", va="top", fontsize=9, color="#475569")
    axes[2].set_title("C  Non-body points retained", loc="left", fontweight="bold")
    axes[2].set_ylabel("Point count (symlog scale; zero included)")
    axes[2].set_yscale("symlog", linthresh=1)
    axes[2].set_ylim(bottom=-.1)
    axes[2].legend(frameon=False, loc="center right", fontsize=9)
    for axis in axes:
        axis.set_xlabel(r"Displacement bound $U/s$")
        axis.set_xticks(x, [f"{ratio:g}" for ratio in x])
        axis.grid(alpha=.2)
        axis.set_axisbelow(True)
    figure.suptitle("Bounded-noise audit of frozen Waveguide inball witnesses",
                   fontsize=16, fontweight="bold", y=.98)
    figure.text(.5, .905,
                f"{scene_count} scenes x {seed_count} seeds per noise level | Conditional geometry; no physical-membership certificate",
                ha="center", fontsize=10.5, color="#334155")
    figure.text(.04, .070,
                f"Points and witnesses are descriptive totals, not independent samples. Paired 95% intervals in JSON resample {seed_count} seeds within each scene/noise stratum (4,000 draws).",
                fontsize=8.6, color="#475569")
    figure.text(.04, .032,
                "Zero retained at larger U means this candidate audit abstains; it does not prove data non-identifiability or establish physical purity.",
                fontsize=9, color="#475569")
    figure.subplots_adjust(left=.055, right=.985, top=.80, bottom=.23, wspace=.32)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=180,
                   metadata={"Software": "Waveguide bounded uncertainty postprocessing"})
    figure.savefig(output_stem.with_suffix(".svg"),
                   metadata={"Date": None, "Creator": "Waveguide bounded uncertainty postprocessing"})
    plt.close(figure)
    return matplotlib.__version__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("/tmp/wg-bounded-uncertainty-final"))
    parser.add_argument("--out", type=Path, default=Path("experiments/six_local_fixes/results"))
    parser.add_argument("--published-source-commit", default=None,
                        help="Published code association; does not replace the original dirty-run manifest")
    parser.add_argument("--copy-figure", type=Path, default=None)
    args = parser.parse_args()
    rows, manifest, row_hash = read_rows(args.inputs)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["scene"], float(row["ratio"]))].append(row)
    scenes = manifest["arguments"]["scenes"]
    ratios = sorted(float(value) for value in manifest["ratios"])
    strata = [paired_stratum(groups[(scene, ratio)], scene, ratio)
              for scene in scenes for ratio in ratios]
    totals = [{"ratio": ratio, **aggregate([row for row in rows if row["ratio"] == ratio])}
              for ratio in ratios]
    repo = Path(__file__).resolve().parents[1]
    local_mismatches = [relative for relative, expected in manifest["source_sha256"].items()
                        if not (repo / relative).exists() or sha256(repo / relative) != expected]
    receipt = {
        "scope": "conditional_frozen_witness_diagnostics_only",
        "physical_membership_certification": False,
        "production_algorithm_changed_by_postprocessing": False,
        "completed": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_directory": str(args.inputs.resolve()),
        "input_cases_csv_sha256": sha256(args.inputs / "cases.csv"),
        "input_manifest_sha256": sha256(args.inputs / "manifest.json"),
        "input_rows_inventory_sha256": row_hash,
        "postprocess_script_sha256": sha256(__file__),
        "experiment_run_git_commit": manifest["git_commit"],
        "experiment_run_git_status": manifest["git_status"],
        "published_source_commit": args.published_source_commit,
        "source_association_note": (
            "The original run manifest retains its checkout SHA and dirty status. The published commit is a later association, not the run's original Git state."),
        "recorded_source_files_checked_against_current_workspace": len(manifest["source_sha256"]),
        "recorded_source_files_matching_current_workspace": not local_mismatches,
        "recorded_source_mismatches": local_mismatches,
        "verification": {"complete_matrix": True, "csv_and_rows_agree": True,
                         "count_subset_invariants": True, "n_clouds": len(rows),
                         "n_scene_noise_strata": len(strata), "seeds_per_stratum": len(manifest["seeds"])},
        "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "master_seed": BOOTSTRAP_SEED,
                      "confidence_level": .95, "method": "percentile_paired_bootstrap_of_mean_differences",
                      "unit": "whole_seeded_cloud_within_one_scene_and_noise_ratio",
                      "stream": "independent deterministic SHA256-derived RNG stream for each scene/ratio",
                      "pairing": "both arms use the same cloud and the same resampled seed indices",
                      "no_point_or_candidate_resampling": True,
                      "interval_scope": "pointwise intervals per stratum/comparison; no multiple-comparison adjustment",
                      "uncertainty_scope": "seeded pose/noise variation on these fixed scenes; not a CI for unseen geometry families"},
        "interpretation": [
            "A retained point is conditionally inside a frozen convex-hull witness and is also nominally labelled 3D; this is not a physical-membership certificate.",
            "Finite support means the fixed 28 observed queries retain their support margin under the stated displacement bound; it does not prove a filled continuum.",
            "Zero retained witnesses at large U is audit abstention for this candidate/guard construction, not a proof that the data are non-identifiable.",
            "All totals over points and overlapping witnesses are descriptive. Only seeds within scene/noise strata are resampled for paired intervals.",
            "Each noise ratio has a fresh nominal fit. The plotted totals across ratios are not the separate fixed-observation monotonicity test.",
            "A negative paired difference means fewer retained body points or fewer retained non-body points, respectively. Body coverage trades off against abstention.",
            "Precision and contamination are null when an arm accepts no point. Body coverage differences are null for scenes with no true-body points.",
            "The zero-budget audit still covers only retained witness balls; it is not expected to reproduce all baseline 3D labels.",
        ],
        "ratio_totals": totals,
        "strata": strata,
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
    }
    if local_mismatches:
        raise ValueError(f"Recorded run sources differ from current files: {local_mismatches}")
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / "bounded_uncertainty_overview"
    receipt["versions"]["matplotlib"] = render_figure(totals, stem, len(scenes), len(manifest["seeds"]))
    receipt["figure_sha256"] = {suffix: sha256(stem.with_suffix(suffix)) for suffix in (".png", ".svg")}
    destination = args.out / "bounded_uncertainty_paired.json"
    destination.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    postprocess = args.inputs / "postprocess"
    postprocess.mkdir(exist_ok=True)
    for source in (destination, stem.with_suffix(".png"), stem.with_suffix(".svg"), Path(__file__)):
        shutil.copy2(source, postprocess / source.name)
    if args.copy_figure is not None:
        args.copy_figure.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(stem.with_suffix(".png"), args.copy_figure)
    print(json.dumps({"output": str(destination), "n_clouds": len(rows), "strata": len(strata),
                      "ratio_totals": [{"ratio": row["ratio"], "nominal_witnesses": row["nominal_witnesses"],
                                        "geometry_witnesses": row["geometry_witnesses"],
                                        "supported_witnesses": row["supported_witnesses"],
                                        "body_retention": row["supported_body_retained_over_all_body"],
                                        "baseline_false3d": row["arms"]["baseline_3d"]["retained_nonbody_points"],
                                        "nominal_overlay_false3d": row["arms"]["nominal_ball_overlay"]["retained_nonbody_points"],
                                        "supported_overlay_false3d": row["arms"]["supported_ball_overlay"]["retained_nonbody_points"]}
                                       for row in totals]}, indent=2))


if __name__ == "__main__":
    main()
