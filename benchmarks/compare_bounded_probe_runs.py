"""Compare full bounded-probe evidence across local and CI environments.

Every NPZ is checked against its archive SHA256 and its recomputed scientific
array digest.  Timing-bearing rows_json is excluded only from scientific array
comparisons; its stored rows are checked against the corresponding CSV records.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
from time import perf_counter
import zipfile

import numpy as np


TIMING_FIELDS = frozenset({
    "baseline_seconds", "capture_seconds", "capture_overhead_seconds", "audit_seconds",
    "search_seconds", "end_to_end_seconds", "time_ratio_to_baseline",
})
CSV_EXCLUSIONS = TIMING_FIELDS | {"case_sha256", "scientific_sha256"}
INPUT_FIELDS = frozenset({
    "clean", "observed", "truth", "true_dimensions", "body_boundary",
    "body_strict_interior", "rotation", "canonical_order", "sorted_to_input", "U",
})
WITNESS_DISCRETE_SUFFIXES = ("_seed", "_endpoint_ids", "_support_ids",
                             "_offline_premise_pass", "_source")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def array_digest(arrays):
    digest = hashlib.sha256()
    for key in sorted(k for k in arrays if k != "rows_json"):
        value = np.ascontiguousarray(np.asarray(arrays[key]))
        if value.dtype.hasobject:
            raise ValueError("Object arrays are unsupported scientific evidence")
        for header in (key, value.dtype.str, json.dumps(value.shape)):
            digest.update(header.encode("utf-8") + b"\0")
        digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def combined_digest(values):
    return sha256("".join(path + "\0" + values[path] + "\n"
                          for path in sorted(values)).encode("utf-8"))


def csv_records(text):
    records = {}
    fields = None
    for row in csv.DictReader(StringIO(text)):
        if fields is None:
            fields = set(row)
        key = row["case_file"], row["mode"]
        if key in records:
            raise ValueError(f"Duplicate CSV case and mode {key}")
        records[key] = row
    return records, fields


def partition_equivalent(left, right):
    pairs = np.unique(np.column_stack((left, right)), axis=0)
    return bool(len(pairs) == len(np.unique(left)) == len(np.unique(right)))


def raw_rows_match(arrays, case, records):
    values = json.loads(str(arrays["rows_json"].item()))
    for row in values:
        expected = records[(case, row["mode"])]
        for key, value in row.items():
            if str(value) != expected[key]:
                raise AssertionError(f"Stored NPZ row disagrees with CSV: {case}/{row['mode']}/{key}")


def discrete_difference(case, key, left, right):
    result = {"case": case, "array": key,
              "local_shape": list(left.shape), "ci_shape": list(right.shape),
              "local_dtype": left.dtype.str, "ci_dtype": right.dtype.str}
    if left.shape != right.shape or left.dtype != right.dtype:
        result.update(kind="shape_or_dtype", local_values=left.tolist(), ci_values=right.tolist())
        return result
    mask = left != right
    indices = np.argwhere(mask)
    result.update(kind="value", differing_elements=int(mask.sum()), indices=indices.tolist(),
                  local_values=left[mask].tolist(), ci_values=right[mask].tolist())
    if key.endswith("labels") and left.ndim == 1:
        result["partition_equivalent_ignoring_label_names"] = partition_equivalent(left, right)
    return result


def compare(local_dir, ci_zip, output):
    started = perf_counter()
    manifest_local = json.loads((local_dir / "manifest.json").read_text())
    summary_local = json.loads((local_dir / "summary.json").read_text())
    records_local, columns_local = csv_records((local_dir / "cases.csv").read_text())
    with zipfile.ZipFile(ci_zip) as archive:
        manifest_ci = json.loads(archive.read("manifest.json"))
        summary_ci = json.loads(archive.read("summary.json"))
        records_ci, columns_ci = csv_records(archive.read("cases.csv").decode("utf-8"))
        if not all(x["completed"] for x in (manifest_local, manifest_ci, summary_local, summary_ci)):
            raise ValueError("Both runs must be complete")
        if set(records_local) != set(records_ci) or columns_local != columns_ci:
            raise ValueError("Run CSV schemas or paired record sets differ")
        cases = sorted(manifest_local["case_sha256"])
        if set(cases) != set(manifest_ci["case_sha256"]):
            raise ValueError("Run case populations differ")
        if len(records_local) != 6 * len(cases):
            raise ValueError("Expected all six modes for every cloud")

        source_local, source_ci = manifest_local["source_sha256"], manifest_ci["source_sha256"]
        source_mismatches = [key for key in sorted(set(source_local) | set(source_ci))
                             if source_local.get(key) != source_ci.get(key)]
        csv_differences = []
        csv_fields_different = Counter()
        for key in sorted(records_local):
            left, right = records_local[key], records_ci[key]
            differences = {field: {"local": left[field], "ci": right[field]}
                           for field in sorted(columns_local - CSV_EXCLUSIONS)
                           if left[field] != right[field]}
            if differences:
                csv_differences.append({"case": key[0], "mode": key[1], "fields": differences})
                csv_fields_different.update(differences.keys())

        digests_local, digests_ci = {}, {}
        float_fields = {}
        discrete = []
        structure = []
        differences_by_field = Counter()
        scientific_different = []
        input_differences = set()
        witness_discrete_differences = set()
        baseline_differences = set()
        capture_invariance = {"local": True, "ci": True}
        all_values_equal = 0
        baseline_detail = []
        float_only_cases = []
        float_only_maximum = 0.
        array_counts = {name: {} for name in ("local", "ci")}
        for case in cases:
            raw_local = (local_dir / case).read_bytes()
            raw_ci = archive.read(case)
            if sha256(raw_local) != manifest_local["case_sha256"][case]:
                raise AssertionError(f"Local NPZ archive checksum mismatch: {case}")
            if sha256(raw_ci) != manifest_ci["case_sha256"][case]:
                raise AssertionError(f"CI NPZ archive checksum mismatch: {case}")
            with np.load(BytesIO(raw_local), allow_pickle=False) as data:
                left = {key: data[key] for key in data.files}
            with np.load(BytesIO(raw_ci), allow_pickle=False) as data:
                right = {key: data[key] for key in data.files}
            for name, arrays, records, manifest, digests in (
                    ("local", left, records_local, manifest_local, digests_local),
                    ("ci", right, records_ci, manifest_ci, digests_ci)):
                computed = array_digest(arrays)
                digests[case] = computed
                if computed != manifest["case_scientific_sha256"][case]:
                    raise AssertionError(f"{name} recomputed scientific hash mismatch: {case}")
                for mode in ("baseline", "cheap_unpruned", "cheap", "reuse", "uniform", "directed"):
                    row = records[(case, mode)]
                    if row["scientific_sha256"] != computed or row["case_sha256"] != manifest["case_sha256"][case]:
                        raise AssertionError(f"{name} CSV digest mismatch: {case}")
                    for field in ("production_output_parity", "pruning_witness_parity", "search_cost_caps_passed"):
                        if row[field] != "True":
                            raise AssertionError(f"{name} failed reported check {field}: {case}")
                    observed_count = len(arrays[mode + "_seed"])
                    conditional_count = int(arrays[mode + "_offline_premise_pass"].sum())
                    if (observed_count != int(row["geometric_witnesses"])
                            or conditional_count != int(row["offline_conditional_witnesses"])):
                        raise AssertionError(f"{name} NPZ witness arrays disagree with CSV counts: {case}/{mode}")
                    total = array_counts[name].setdefault(mode, {"geometric_witnesses": 0,
                        "offline_conditional_witnesses": 0, "clouds_with_conditional_witness": 0})
                    total["geometric_witnesses"] += observed_count
                    total["offline_conditional_witnesses"] += conditional_count
                    total["clouds_with_conditional_witness"] += conditional_count > 0
                raw_rows_match(arrays, case, records)
                for field in ("clean", "observed"):
                    hashed = sha256(np.asarray(arrays[field], dtype="<f8").tobytes(order="C"))
                    if hashed != records[(case, "baseline")][field + "_sha256"]:
                        raise AssertionError(f"{name} input hash mismatch: {case}/{field}")
                for field in ("labels", "dimensions"):
                    if not np.array_equal(arrays["baseline_" + field], arrays["capture_" + field]):
                        capture_invariance[name] = False
                        raise AssertionError(f"{name} capture changed {field}: {case}")
            if digests_local[case] != digests_ci[case]:
                scientific_different.append(case)
            if set(left) != set(right):
                structure.append({"case": case, "local_only": sorted(set(left) - set(right)),
                                  "ci_only": sorted(set(right) - set(left))})
            changed = False
            case_float_maximum = 0.
            before_discrete, before_structure = len(discrete), len(structure)
            for key in sorted((set(left) & set(right)) - {"rows_json"}):
                a, b = left[key], right[key]
                if a.dtype == b.dtype and a.shape == b.shape and a.tobytes(order="C") == b.tobytes(order="C"):
                    continue
                changed = True
                differences_by_field[key] += 1
                if key in INPUT_FIELDS:
                    input_differences.add(case)
                if key.startswith("baseline_"):
                    baseline_differences.add(case)
                if key.endswith(WITNESS_DISCRETE_SUFFIXES):
                    witness_discrete_differences.add(case)
                if a.dtype.kind in "fc" and b.dtype.kind in "fc":
                    item = float_fields.setdefault(key, {
                        "cases_with_bitwise_difference": 0, "elements_with_numerical_difference": 0,
                        "max_absolute_difference": 0., "max_scaled_absolute_difference": 0.,
                        "worst_absolute_case": None, "nonfinite_mismatches": 0,
                    })
                    item["cases_with_bitwise_difference"] += 1
                    if a.shape != b.shape or a.dtype != b.dtype:
                        structure.append({"case": case, "array": key, "local_shape": list(a.shape),
                                          "ci_shape": list(b.shape), "local_dtype": a.dtype.str,
                                          "ci_dtype": b.dtype.str})
                        continue
                    equal = (a == b) | (np.isnan(a) & np.isnan(b))
                    item["elements_with_numerical_difference"] += int((~equal).sum())
                    finite = np.isfinite(a) & np.isfinite(b)
                    item["nonfinite_mismatches"] += int(np.count_nonzero(~finite & ~equal))
                    diff = np.abs(a[finite] - b[finite])
                    maximum = float(diff.max(initial=0.))
                    case_float_maximum = max(case_float_maximum, maximum)
                    scaled = float((diff / np.maximum(1., np.maximum(np.abs(a[finite]),
                                                                      np.abs(b[finite])))).max(initial=0.))
                    if maximum > item["max_absolute_difference"]:
                        item["max_absolute_difference"] = maximum
                        item["worst_absolute_case"] = case
                    item["max_scaled_absolute_difference"] = max(item["max_scaled_absolute_difference"], scaled)
                else:
                    detail = discrete_difference(case, key, a, b)
                    discrete.append(detail)
                    if key.startswith("baseline_"):
                        baseline_detail.append(detail)
            all_values_equal += not changed
            if changed and before_discrete == len(discrete) and before_structure == len(structure):
                float_only_cases.append(case)
                float_only_maximum = max(float_only_maximum, case_float_maximum)

    for name, digests, manifest, summary in (
            ("local", digests_local, manifest_local, summary_local),
            ("ci", digests_ci, manifest_ci, summary_ci)):
        combined = combined_digest(digests)
        if combined != manifest["scientific_combined_sha256"] or combined != summary["scientific_combined_sha256"]:
            raise AssertionError(f"{name} recomputed combined digest mismatch")
    signatures = {
        mode: {key: summary_local["by_mode"][mode][key] for key in
               ("geometric_witnesses", "offline_conditional_witnesses", "clouds_with_conditional_witness",
                "new_conditional_seed_regions", "offline_premise_failed_witnesses",
                "offline_premise_unresolved_witnesses")}
        for mode in summary_local["by_mode"]
    }
    totals_equal = all(value == summary_ci["by_mode"][mode][key]
                       for mode, fields in signatures.items() for key, value in fields.items())
    ci_signatures = {mode: {key: summary_ci["by_mode"][mode][key] for key in fields}
                     for mode, fields in signatures.items()}
    count_cases = []
    gain_differences = []
    cloud_success_differences = []
    extra_directed_differences = []
    positive_cases = []
    for case in cases:
        local_cheap, ci_cheap = records_local[(case, "cheap")], records_ci[(case, "cheap")]
        if float(local_cheap["ratio"]) > 0:
            positive_cases.append(case)
        for mode in ("cheap_unpruned", "cheap", "reuse", "uniform", "directed"):
            left, right = records_local[(case, mode)], records_ci[(case, mode)]
            a, b = int(left["offline_conditional_witnesses"]), int(right["offline_conditional_witnesses"])
            if a != b:
                count_cases.append({"case": case, "mode": mode, "local": a, "ci": b})
            if (a > 0) != (b > 0):
                cloud_success_differences.append({"case": case, "mode": mode, "local": a > 0, "ci": b > 0})
            metrics = {
                "new_conditional_seed_regions": (int(left["new_conditional_seed_regions"]),
                                                   int(right["new_conditional_seed_regions"])),
                "conditional_witness_delta_vs_cheap": (a - int(local_cheap["offline_conditional_witnesses"]),
                                                         b - int(ci_cheap["offline_conditional_witnesses"])),
                "new_conditional_cloud_vs_cheap": (a > 0 and int(local_cheap["offline_conditional_witnesses"]) == 0,
                                                     b > 0 and int(ci_cheap["offline_conditional_witnesses"]) == 0),
            }
            changed_metrics = {key: {"local": a, "ci": b} for key, (a, b) in metrics.items() if a != b}
            if changed_metrics:
                gain_differences.append({"case": case, "mode": mode, "fields": changed_metrics})
        local_dir_row, ci_dir_row = records_local[(case, "directed")], records_ci[(case, "directed")]
        local_reuse, ci_reuse = records_local[(case, "reuse")], records_ci[(case, "reuse")]
        local_extra = int(local_dir_row["geometric_witnesses"]) - int(local_reuse["geometric_witnesses"])
        ci_extra = int(ci_dir_row["geometric_witnesses"]) - int(ci_reuse["geometric_witnesses"])
        if local_extra != ci_extra:
            extra_directed_differences.append({
                "case": case, "local_extra_geometric_over_reuse": local_extra,
                "ci_extra_geometric_over_reuse": ci_extra,
                "convex_premise_scene": ci_dir_row["convex_premise_scene"] == "True",
                "local_conditional": int(local_dir_row["offline_conditional_witnesses"]),
                "ci_conditional": int(ci_dir_row["offline_conditional_witnesses"]),
                "local_premise_unresolved": int(local_dir_row["offline_premise_unresolved_witnesses"]),
                "ci_premise_unresolved": int(ci_dir_row["offline_premise_unresolved_witnesses"]),
            })
    positive_witness_discrete_differences = sorted(set(positive_cases) & witness_discrete_differences)
    maximum_float = max((v["max_absolute_difference"] for v in float_fields.values()), default=0.)
    result = {
        "completed": True, "clouds": len(cases), "paired_csv_rows": len(records_local),
        "source": {
            "local_commit": manifest_local["git_commit"], "ci_commit": manifest_ci["git_commit"],
            "local_source_files": len(source_local), "ci_source_files": len(source_ci),
            "source_sha256_identical": not source_mismatches, "source_mismatches": source_mismatches,
            "local_versions": manifest_local["versions"], "ci_versions": manifest_ci["versions"],
            "ci_artifact_zip_sha256": sha256(ci_zip.read_bytes()),
        },
        "integrity": {
            "all_local_npz_archive_sha256_verified": True,
            "all_ci_npz_archive_sha256_verified": True,
            "all_local_scientific_array_sha256_recomputed_and_verified": True,
            "all_ci_scientific_array_sha256_recomputed_and_verified": True,
            "all_clean_and_observed_input_hashes_recomputed_and_verified": True,
            "all_npz_witness_counts_independently_match_csv": True,
            "npz_recounted_witness_totals": array_counts,
            "all_stored_npz_rows_match_their_csv": True,
            "local_scientific_combined_sha256": combined_digest(digests_local),
            "ci_scientific_combined_sha256": combined_digest(digests_ci),
        },
        "within_environment_capture_invariance": {
            "local_labels_and_dimensions_independently_rechecked": capture_invariance["local"],
            "ci_labels_and_dimensions_independently_rechecked": capture_invariance["ci"],
            "all_run_time_capture_covered_and_certified_parity_assertions_passed": True,
            "covered_and_certified_limit": "Capture copies of these arrays are not in NPZ; parity is supported by the runner's recorded assertions.",
            "all_pruning_witness_and_cost_cap_assertions_passed": True,
        },
        "cross_environment": {
            "scientific_cases_identical": len(cases) - len(scientific_different),
            "scientific_cases_different": len(scientific_different),
            "scientific_cases_with_only_float_array_differences": len(float_only_cases),
            "float_only_cases_maximum_absolute_difference": float_only_maximum,
            "all_scientific_arrays_bitwise_identical_cases": all_values_equal,
            "input_arrays_bitwise_identical": not input_differences,
            "input_difference_cases": sorted(input_differences),
            "witness_ids_support_ids_sources_and_premise_masks_identical": not witness_discrete_differences,
            "witness_discrete_difference_cases": sorted(witness_discrete_differences),
            "baseline_array_difference_cases": sorted(baseline_differences),
            "baseline_difference_details": baseline_detail,
            "all_mode_witness_total_signatures_identical": totals_equal,
            "all_mode_conditional_witness_totals_identical": all(
                signatures[mode]["offline_conditional_witnesses"] == ci_signatures[mode]["offline_conditional_witnesses"]
                for mode in signatures),
            "local_mode_witness_total_signatures": signatures,
            "ci_mode_witness_total_signatures": ci_signatures,
            "conditional_witness_count_difference_cases": sorted({item["case"] for item in count_cases}),
            "all_conditional_witness_count_differences": count_cases,
            "conditional_cloud_success_identical_every_case_mode": not cloud_success_differences,
            "conditional_cloud_success_differences": cloud_success_differences,
            "positive_ratio_clouds": len(positive_cases),
            "positive_ratio_witness_discrete_arrays_identical": not positive_witness_discrete_differences,
            "positive_ratio_witness_discrete_difference_cases": positive_witness_discrete_differences,
            "all_relative_cheap_conditional_gains_identical_every_case_mode": not gain_differences,
            "all_relative_cheap_conditional_gain_differences": gain_differences,
            "directed_additional_geometry_over_reuse_differences": extra_directed_differences,
            "maximum_float_absolute_difference": maximum_float,
            "float_field_differences": float_fields,
            "cases_different_by_array": dict(sorted(differences_by_field.items())),
            "all_non_float_differences": discrete,
            "array_structure_differences": structure,
            "non_timing_csv_columns_compared": sorted(columns_local - CSV_EXCLUSIONS),
            "excluded_csv_columns": sorted(CSV_EXCLUSIONS),
            "non_timing_csv_different_rows": len(csv_differences),
            "non_timing_csv_difference_field_counts": dict(sorted(csv_fields_different.items())),
            "all_non_timing_csv_differences": csv_differences,
        },
        "interpretation": [
            "Bitwise cross-environment reproduction is distinct from unchanged production behavior within each environment.",
            "The local and CI baseline/capture pairs are compared independently before any cross-environment conclusion.",
            "Floating-point differences are recorded quantitatively, without using a post-hoc tolerance to relabel them exact matches.",
            "Equal aggregate witness counts alone would not establish per-case equality; identities, support IDs and premise masks are also checked.",
            "This comparison identifies observed discrepancies; it does not establish a compiler, CPU or library root cause.",
        ],
        "comparison_elapsed_seconds": perf_counter() - started,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--ci-zip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.local, args.ci_zip, args.out)
    cross = result["cross_environment"]
    print(json.dumps({
        "completed": True, "clouds": result["clouds"],
        "scientific_cases_different": cross["scientific_cases_different"],
        "input_arrays_identical": cross["input_arrays_bitwise_identical"],
        "witness_discrete_arrays_identical": cross["witness_ids_support_ids_sources_and_premise_masks_identical"],
        "baseline_difference_cases": len(cross["baseline_array_difference_cases"]),
        "non_float_different_arrays": len(cross["all_non_float_differences"]),
        "max_float_absolute_difference": cross["maximum_float_absolute_difference"],
        "non_timing_csv_different_rows": cross["non_timing_csv_different_rows"],
        "elapsed_seconds": result["comparison_elapsed_seconds"], "out": str(args.out),
    }))


if __name__ == "__main__":
    main()
