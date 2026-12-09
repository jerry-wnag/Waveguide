"""Paired seed-cluster summaries for the fixed-budget WG probe experiment.

Each bootstrap draw resamples whole randomized seed blocks, retaining every
scene, error ratio and mode in that block.  The fixed scene family is not sampled
again: these intervals do not describe a population of independent geometries.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


MODES = ("baseline", "cheap_unpruned", "cheap", "reuse", "uniform", "directed")
INT_FIELDS = frozenset({
    "seed", "points", "body_points", "search_regions_cap", "search_rays_cap_per_region",
    "search_candidates_cap_per_region", "search_query_points_cap_per_region",
    "observed_regions", "selected_regions", "geometric_witnesses",
    "offline_conditional_witnesses", "offline_premise_failed_witnesses",
    "offline_premise_unresolved_witnesses", "new_geometric_seed_regions",
    "new_conditional_seed_regions", "physical_labels_assigned", "baseline_rays",
    "baseline_chord_checks", "baseline_inball_candidates", "baseline_inball_tested",
})
BOOL_FIELDS = frozenset({
    "convex_premise_scene", "population_stable", "production_output_parity",
    "pruning_witness_parity", "search_cost_caps_passed",
})
FLOAT_FIELDS = frozenset({
    "ratio", "U", "reference_scale", "baseline_seconds", "capture_seconds",
    "capture_overhead_seconds", "audit_seconds", "search_seconds",
    "end_to_end_seconds", "time_ratio_to_baseline",
})
PRIMARY_COUNTERS = (
    "nominal_candidates", "candidates_considered", "upper_pruned", "query_calls",
    "query_points", "spacing_envelope_calls", "candidate_evaluations",
    "candidate_proposals", "reuse_candidate_evaluations", "extra_candidate_evaluations",
    "geometry_pruned", "rays_added", "prediction_evaluations", "cached_edges_reused",
    "new_endpoints", "budget_stops", "reuse_scale_limits_reached",
    "extra_scale_limits_reached", "endpoint_query_points", "chord_query_points",
    "radial_query_points", "bulk_query_points", "stencil_query_points",
)


def read_rows(path):
    with path.open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    rows = []
    for original in raw:
        row = {}
        for key, value in original.items():
            if key in INT_FIELDS or key.startswith("count_"):
                row[key] = int(value or 0)
            elif key in BOOL_FIELDS:
                if value not in ("True", "False"):
                    raise ValueError(f"Invalid Boolean {key}={value!r}")
                row[key] = value == "True"
            elif key in FLOAT_FIELDS:
                row[key] = float(value)
                if not np.isfinite(row[key]):
                    raise ValueError(f"Nonfinite numerical field {key}")
            else:
                row[key] = value
        rows.append(row)
    return rows


def case_key(row):
    return row["scene"], row["seed"], row["ratio"]


def combined_digest(cases):
    payload = "".join(path + "\0" + cases[path] + "\n" for path in sorted(cases))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate(rows, manifest, original_summary):
    if not manifest.get("completed") or not original_summary.get("completed"):
        raise ValueError("Only completed runs can be summarized")
    indexed = {}
    scientific = {}
    case_archives = {}
    reasons = Counter()
    for row in rows:
        if row["mode"] not in MODES:
            raise ValueError(f"Unknown mode {row['mode']}")
        key = case_key(row) + (row["mode"],)
        if key in indexed:
            raise ValueError(f"Duplicate case/mode {key}")
        indexed[key] = row
        path = row["case_file"]
        if path in scientific and scientific[path] != row["scientific_sha256"]:
            raise ValueError("Modes disagree on their cloud's scientific digest")
        if path in case_archives and case_archives[path] != row["case_sha256"]:
            raise ValueError("Modes disagree on their cloud's archive digest")
        scientific[path] = row["scientific_sha256"]
        case_archives[path] = row["case_sha256"]
        if row["end_to_end_seconds"] <= 0 or row["baseline_seconds"] <= 0:
            raise ValueError("Timing denominators must be positive")
        if not all(row[name] for name in ("production_output_parity",
                                          "pruning_witness_parity", "search_cost_caps_passed")):
            raise ValueError("Run reports a failed parity or cost assertion")
        if row["physical_labels_assigned"]:
            raise ValueError("This experiment must not assign physical labels")
        count = row["selected_regions"]
        if count > row["search_regions_cap"]:
            raise ValueError("Reported selected region cap exceeded")
        for name, cap in (("candidate_evaluations", "search_candidates_cap_per_region"),
                          ("candidate_proposals", "search_candidates_cap_per_region"),
                          ("rays_added", "search_rays_cap_per_region")):
            if row.get("count_" + name, 0) > count * row[cap]:
                raise ValueError(f"Reported aggregate search cap exceeded: {name}")
        search_queries = sum(row.get("count_" + part + "_query_points", 0)
                             for part in ("endpoint", "chord", "radial", "bulk", "stencil"))
        if search_queries > count * row["search_query_points_cap_per_region"]:
            raise ValueError("Reported aggregate search query cap exceeded")
        if (row.get("count_query_points", 0)
                != search_queries + 28 * row.get("count_query_calls", 0)):
            raise ValueError("Search and fixed-audit query accounting disagree")
        reasons.update(json.loads(row["search_reasons_json"]))
    keys = {case_key(r) for r in rows}
    for key in keys:
        if any(key + (mode,) not in indexed for mode in MODES):
            raise ValueError(f"Incomplete paired mode set for {key}")
    expected = {(scene, seed, ratio) for scene in manifest["arguments"]["scenes"]
                for seed in manifest["seeds"] for ratio in manifest["arguments"]["ratios"]}
    if keys != expected:
        raise ValueError("CSV cases do not match the complete prespecified run grid")
    value = combined_digest(scientific)
    if value != manifest["scientific_combined_sha256"] or value != original_summary[
            "scientific_combined_sha256"]:
        raise ValueError("Combined scientific digest mismatch")
    if scientific != manifest["case_scientific_sha256"]:
        raise ValueError("Per-case scientific digests disagree with manifest")
    if case_archives != manifest["case_sha256"]:
        raise ValueError("Per-case archive digests disagree with manifest")
    if len(rows) != original_summary["rows"] or len(keys) != original_summary["clouds"]:
        raise ValueError("Run counts disagree with original summary")
    return indexed, {
        "all_case_production_output_parity": True,
        "all_case_pruning_witness_parity": True,
        "all_case_reported_cost_caps_passed": True,
        "all_aggregate_cost_caps_rechecked": True,
        "all_query_point_accounting_rechecked": True,
        "all_case_digest_records_agree": True,
        "raw_npz_arrays_rehashed": False,
        "clouds": len(keys), "mode_rows": len(rows),
        "scientific_combined_sha256": value,
    }


class ClusterBootstrap:
    """One shared vector of block-resampling weights for all paired contrasts."""
    def __init__(self, seeds, replicates, random_seed):
        self.seeds = tuple(sorted(seeds))
        self.positions = {seed: i for i, seed in enumerate(self.seeds)}
        rng = np.random.default_rng(random_seed)
        n = len(self.seeds)
        self.weights = rng.multinomial(n, np.full(n, 1 / n), size=replicates)

    def sums(self, rows, getter):
        vector = np.zeros(len(self.seeds), dtype=float)
        for row in rows:
            vector[self.positions[row["seed"]]] += float(getter(row))
        return vector

    @staticmethod
    def interval(estimate, draws):
        q = np.quantile(draws, [.025, .975])
        return {"estimate": float(estimate), "ci95": [float(q[0]), float(q[1])]}

    def total(self, values):
        return self.interval(values.sum(), self.weights @ values)

    def ratio(self, numerator, denominator, offset=0.):
        den = self.weights @ denominator
        if np.any(den <= 0) or denominator.sum() <= 0:
            raise ValueError("Bootstrap ratio denominator must stay positive")
        draws = (self.weights @ numerator) / den - offset
        estimate = numerator.sum() / denominator.sum() - offset
        return self.interval(estimate, draws)


def summarize_group(group, indexed, bootstrap):
    mode = group[0]["mode"]
    time = bootstrap.sums(group, lambda r: r["end_to_end_seconds"])
    conditional = bootstrap.sums(group, lambda r: r["offline_conditional_witnesses"])
    clouds = bootstrap.sums(group, lambda r: r["offline_conditional_witnesses"] > 0)
    result = {
        "clouds": len(group), "witness_metrics_applicable": mode != "baseline",
        "geometric_witnesses": sum(r["geometric_witnesses"] for r in group),
        "offline_conditional_witnesses": bootstrap.total(conditional),
        "clouds_with_conditional_witness": bootstrap.total(clouds),
        "offline_premise_failed_witnesses": sum(r["offline_premise_failed_witnesses"] for r in group),
        "offline_premise_unresolved_witnesses": sum(r["offline_premise_unresolved_witnesses"] for r in group),
        "new_conditional_seed_regions_vs_cheap": bootstrap.total(bootstrap.sums(
            group, lambda r: r["new_conditional_seed_regions"])),
        "selected_regions": sum(r["selected_regions"] for r in group),
        "audit_reasons": dict(sorted(Counter(r["audit_reason"] for r in group).items())),
        "search_reasons": dict(sorted(Counter(reason for row in group for reason in
                                             json.loads(row["search_reasons_json"])).items())),
        "timing": {
            "end_to_end_seconds_sum": float(time.sum()),
            "end_to_end_seconds_mean": float(time.sum() / len(group)),
            "end_to_end_seconds_median": float(np.median([r["end_to_end_seconds"] for r in group])),
            "capture_seconds_sum": sum(r["capture_seconds"] for r in group),
            "audit_seconds_sum": sum(r["audit_seconds"] for r in group),
            "search_seconds_sum": sum(r["search_seconds"] for r in group),
            "paired_ratio_to_baseline_median": float(np.median([r["time_ratio_to_baseline"] for r in group])),
            "paired_ratio_to_baseline_p90": float(np.quantile([r["time_ratio_to_baseline"] for r in group], .9)),
        },
        "operations": {name: sum(r.get("count_" + name, 0) for r in group)
                       for name in PRIMARY_COUNTERS},
        "contrasts": {},
    }
    for reference in ("baseline", "cheap", "reuse") + (("uniform",) if mode == "directed" else ()):
        refrows = [indexed[case_key(row) + (reference,)] for row in group]
        denominator = bootstrap.sums(refrows, lambda r: r["end_to_end_seconds"])
        contrast = {
            "aggregate_time_ratio": bootstrap.ratio(time, denominator),
            "aggregate_extra_time_fraction": bootstrap.ratio(time, denominator, offset=1.),
            "extra_seconds_total": bootstrap.total(time - denominator),
        }
        if mode != "baseline" and reference != "baseline":
            ref_conditional = bootstrap.sums(refrows, lambda r: r["offline_conditional_witnesses"])
            ref_clouds = bootstrap.sums(refrows, lambda r: r["offline_conditional_witnesses"] > 0)
            contrast["conditional_witness_delta"] = bootstrap.total(conditional - ref_conditional)
            contrast["clouds_with_conditional_witness_delta"] = bootstrap.total(clouds - ref_clouds)
            region_delta = bootstrap.sums(group, lambda r: r["new_conditional_seed_regions"])
            region_delta -= bootstrap.sums(refrows, lambda r: r["new_conditional_seed_regions"])
            contrast["additional_conditional_seed_regions"] = bootstrap.total(region_delta)
            gains = np.zeros(len(bootstrap.seeds))
            losses = gains.copy()
            for row, ref in zip(group, refrows):
                position = bootstrap.positions[row["seed"]]
                this, previous = row["offline_conditional_witnesses"] > 0, ref["offline_conditional_witnesses"] > 0
                gains[position] += this and not previous
                losses[position] += previous and not this
            contrast["new_conditional_clouds"] = bootstrap.total(gains)
            contrast["lost_conditional_clouds"] = bootstrap.total(losses)
        result["contrasts"][reference] = contrast
    return result


def numerical_table(groups):
    rows = []
    for scope, category, mode, result in groups:
        row = {
            "scope": scope, "category": category, "mode": mode,
            "clouds": result["clouds"], "geometric_witnesses": result["geometric_witnesses"],
            "offline_conditional_witnesses": result["offline_conditional_witnesses"]["estimate"],
            "clouds_with_conditional_witness": result["clouds_with_conditional_witness"]["estimate"],
            "failed_premise_witnesses": result["offline_premise_failed_witnesses"],
            "unresolved_premise_witnesses": result["offline_premise_unresolved_witnesses"],
            "selected_regions": result["selected_regions"],
            **result["timing"], **{"count_" + k: v for k, v in result["operations"].items()},
        }
        for reference, contrast in result["contrasts"].items():
            for metric in ("aggregate_time_ratio", "aggregate_extra_time_fraction",
                           "conditional_witness_delta", "clouds_with_conditional_witness_delta",
                           "additional_conditional_seed_regions", "new_conditional_clouds",
                           "lost_conditional_clouds"):
                if metric in contrast:
                    point = contrast[metric]
                    name = metric + "_vs_" + reference
                    row[name] = point["estimate"]
                    row[name + "_ci_low"], row[name + "_ci_high"] = point["ci95"]
        rows.append(row)
    return rows


def draw_svg(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.8, 5.6), constrained_layout=True)
    colors = {"cheap_unpruned": "#8c8c8c", "cheap": "#2a6f97", "reuse": "#2c8c5d",
              "uniform": "#cc8a22", "directed": "#a94c64"}
    offsets = {"cheap_unpruned": (-78, -20), "cheap": (-40, 12), "reuse": (-25, 12),
               "uniform": (12, -23), "directed": (12, 12)}
    for mode in MODES[1:]:
        item = summary["by_mode"][mode]
        ratio = item["contrasts"]["baseline"]["aggregate_time_ratio"]
        x, y = ratio["estimate"], item["offline_conditional_witnesses"]["estimate"]
        low, high = ratio["ci95"]
        ax.errorbar([x], [y], xerr=[[x - low], [high - x]], fmt="o", color=colors[mode],
                    capsize=4, markersize=7, linewidth=1.5)
        ax.annotate(mode.replace("_", " "), (x, y), xytext=offsets[mode],
                    textcoords="offset points", fontsize=10, color=colors[mode])
    ax.set_xlabel("Total prototype time / unchanged WG baseline time")
    ax.set_ylabel("Witnesses passing the offline same-convex-object audit")
    ax.set_title("Bounded search: witness yield and measured cost")
    ax.grid(alpha=.22)
    ax.margins(x=.22, y=.22)
    fig.text(.01, -.04,
             f"{summary['validation']['clouds']} paired clouds; {summary['bootstrap']['seed_clusters']} seed clusters. "
             "Horizontal bars: paired 95% cluster-bootstrap intervals.\n"
             "Fixed scenes; conditional geometric witnesses; no physical labels assigned.", fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--svg", type=Path)
    parser.add_argument("--replicates", type=int, default=4000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261209)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("replicates must be positive")
    manifest = json.loads((args.run / "manifest.json").read_text())
    original_summary = json.loads((args.run / "summary.json").read_text())
    rows = read_rows(args.run / "cases.csv")
    indexed, validation = validate(rows, manifest, original_summary)
    bootstrap = ClusterBootstrap(manifest["seeds"], args.replicates, args.bootstrap_seed)
    scopes = [("overall", "all", rows)]
    scopes.extend(("ratio", str(ratio), [r for r in rows if r["ratio"] == ratio])
                  for ratio in manifest["arguments"]["ratios"])
    scopes.extend(("scene", scene, [r for r in rows if r["scene"] == scene])
                  for scene in manifest["arguments"]["scenes"])
    groups = []
    result = {
        "scope": "fixed_scene_observation_only_bounded_witness_search",
        "validation": validation,
        "source_run": {
            "git_commit": manifest["git_commit"], "git_status": manifest["git_status"],
            "versions": manifest["versions"], "arguments": manifest["arguments"],
            "budget": manifest["budget"], "source_sha256": manifest["source_sha256"],
            "manifest_sha256": hashlib.sha256((args.run / "manifest.json").read_bytes()).hexdigest(),
            "cases_csv_sha256": hashlib.sha256((args.run / "cases.csv").read_bytes()).hexdigest(),
            "original_summary_sha256": hashlib.sha256((args.run / "summary.json").read_bytes()).hexdigest(),
        },
        "bootstrap": {
            "seed_clusters": len(bootstrap.seeds), "seeds": bootstrap.seeds,
            "replicates": args.replicates, "random_seed": args.bootstrap_seed,
            "unit": "one randomized seed across every fixed scene, error ratio and mode",
            "pairing": "identical multinomial whole-seed weights for all modes and contrasts",
            "interval": "pointwise 2.5% and 97.5% bootstrap percentiles; no multiplicity adjustment",
            "pilot_cluster_warning": len(bootstrap.seeds) < 10,
            "scope_limit": "fixed scene family; not independent draws of new geometries or hardware",
        },
        "by_mode": {}, "by_ratio": {}, "by_scene": {},
        "interpretation": [
            "Baseline witness fields are not applicable; numerical zero is a storage placeholder.",
            "Truth enters only the offline same-convex-object audit after every search is complete.",
            "Unresolved physical premises and failed known-scene premises are reported separately.",
            "A budget-exhausted search remains unresolved; it does not establish absence of a body.",
            "Time ratios use sums of paired prototype times, including capture, fixed-budget audit and search.",
            "Uniform and directed times each include their shared reuse phase exactly once.",
            "Query-point caps cover witness search; bounded extra trace rays have their own fixed horizon and neighbor work.",
            "The reported confidence intervals concern seed-block variation within these fixed scenes.",
            "Scientific digest records are cross-checked; this summary does not rehash each raw NPZ array.",
        ],
    }
    for scope, category, selected in scopes:
        for mode in MODES:
            group = [r for r in selected if r["mode"] == mode]
            summary = summarize_group(group, indexed, bootstrap)
            groups.append((scope, category, mode, summary))
            if scope == "overall":
                result["by_mode"][mode] = summary
            else:
                result["by_" + scope].setdefault(category, {})[mode] = summary
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.table:
        table = numerical_table(groups)
        columns = list(table[0]) + sorted({k for row in table for k in row} - set(table[0]))
        args.table.parent.mkdir(parents=True, exist_ok=True)
        with args.table.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(table)
    if args.svg:
        draw_svg(result, args.svg)
    print(json.dumps({"completed": True, "clouds": validation["clouds"],
                      "seed_clusters": len(bootstrap.seeds), "replicates": args.replicates,
                      "scientific_combined_sha256": validation["scientific_combined_sha256"],
                      "out": str(args.out)}))


if __name__ == "__main__":
    main()
