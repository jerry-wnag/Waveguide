"""Score the merge-only transplant against archived and external full-label inputs."""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from sklearn.metrics import adjusted_rand_score, f1_score

from waveguide._engine.baseline.waveguide import Waveguide
from waveguide._engine.waveguide_v015 import Waveguide015


ROOT = Path(__file__).resolve().parent


def archive_specs(inputs):
    script = ast.parse((ROOT / "baseline/benchmark.py").read_text(encoding="utf-8"))
    rows = next(node.value for node in script.body
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "CASES" for t in node.targets))
    seeds = {case[0]: case[-1] for case in ast.literal_eval(rows)}
    with (inputs / "metrics.csv").open(newline="") as f:
        meta = list(csv.DictReader(f))
    return [(row["case"], row["phase"], int(seeds[row["case"]])) for row in meta]


def score(labels, types, truth, dimension):
    out = {"ari": adjusted_rand_score(truth, labels),
           "macro_f1": None if types is None else f1_score(
               dimension, types, labels=[1, 2, 3], average="macro", zero_division=0),
           "clusters": int(len(np.unique(labels))), "truth_clusters": int(len(np.unique(truth)))}
    total = []
    for obj, name in enumerate(("line", "sheet", "body", "rare")):
        mask = truth == obj
        if mask.any():
            fit, counts = np.unique(labels[mask], return_counts=True)
            best = counts.argmax()
            predicted = labels == fit[best]
            lcr = int(counts[best]) / int(mask.sum())
            iou = np.count_nonzero(predicted & mask) / np.count_nonzero(predicted | mask)
            total.append(lcr)
            out[name + "_lcr"], out[name + "_iou"] = lcr, iou
        else:
            out[name + "_lcr"], out[name + "_iou"] = None, None
    out["mean_object_lcr"] = np.mean(total).item()
    out["min_object_lcr"] = min(total)
    return out


def run_case(task):
    inputs, output, (name, phase, seed) = task
    with np.load(inputs / (name + ".npz"), allow_pickle=False) as f:
        x, truth, dimensions = f["points"], f["truth"], f["true_dimension"]
        archive_labels, archive_types = f["prediction"], f["dimension"]
        archive_covered, archive_certified = f["covered"], f["certified"]

    data = {}
    rows = []
    for method, estimator in (("v01", Waveguide), ("v015", Waveguide015)):
        before = perf_counter()
        cpu_before = process_time()
        model = estimator(x)
        result = model.fit(random_state=seed + 2718)
        run_time = perf_counter() - before
        cpu = process_time() - cpu_before
        assert np.all(result.labels >= 0)
        np.testing.assert_array_equal(result.dimensions, archive_types)
        np.testing.assert_array_equal(result.covered, archive_covered)
        np.testing.assert_array_equal(result.certified, archive_certified)
        if method == "v01":
            np.testing.assert_array_equal(result.labels, archive_labels)
        else:
            for cluster in np.unique(archive_labels):
                assert len(np.unique(result.labels[archive_labels == cluster])) == 1
            for d in (2, 3):
                mask = archive_types == d
                old, new = archive_labels[mask], result.labels[mask]
                assert len(np.unique(old)) == len(np.unique(new))
        edges = getattr(model, "relay_proposals", ())
        _, lookup = np.unique(x, axis=0, return_index=True)
        diagnostics = []
        for edge in edges:
            row = asdict(edge)
            row["source_truth"] = int(truth[lookup[edge.start_seed]])
            row["previous_truth"] = int(truth[lookup[edge.previous]])
            row["witness_truth"] = [int(truth[lookup[i]]) for i in edge.witnesses]
            row["target_seed_truth"] = int(truth[lookup[edge.target_seed]])
            diagnostics.append(row)

        rows.append({"case": name, "phase": phase, "method": method, "n": len(x),
                     "seconds": run_time, "cpu_seconds": cpu, **score(
                         result.labels, result.dimensions, truth, dimensions),
                     "coverage": result.covered.mean().item(),
                     "relay_checks": result.stats.get("relay_checks", 0),
                     "relay_rays": result.stats.get("relay_rays", 0),
                     "relay_edges": len(edges),
                     "relay_cross_object": sum(
                        any(z != e["previous_truth"] for z in e["witness_truth"])
                        for e in diagnostics)})
        data[method] = result.labels
        if method == "v015":
            (output / f"{name}_relay.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    np.savez_compressed(output / f"{name}.npz", dimension=archive_types,
                        covered=archive_covered, **data)
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "transplant")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = [(args.inputs, args.out, case) for case in archive_specs(args.inputs)
             if not args.cases or case[0] in args.cases]
    if not tasks:
        parser.error("No matching input cases")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run_case, tasks):
            rows.extend(result)
            print(json.dumps(result), flush=True)
    write_csv(args.out / "metrics.csv", rows)


if __name__ == "__main__":
    main()
