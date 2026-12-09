"""Verify the published compact evidence without refitting an estimator."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np

from .data_metrics import score
from .run_study import digest_array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path,
                        default=Path(__file__).parent / "results" / "evaluation")
    args = parser.parse_args()
    rows = [json.loads(s) for s in (args.folder / "cases.jsonl").read_text().splitlines() if s]
    records = {(r["case"], r["arm"]): r for r in rows}
    if len(records) != 240:
        raise AssertionError("Expected 240 unique predictions")
    checked = 0
    with np.load(args.folder / "evidence.npz", allow_pickle=False) as arrays:
        for i, case in enumerate(arrays["case_names"].tolist()):
            prefix = f"c{i:03d}_"
            points, truth = arrays[prefix + "points"], arrays[prefix + "truth"]
            # The stored mask fixes the evaluated subset. Its boolean values
            # are encoded as synthetic distances solely for score's mask API.
            mask = arrays[prefix + "near_crossing_mask"]
            metadata = {"distance_to_intersection": np.where(mask, 1.0, 10.0),
                        "near_crossing_width": 2.0, "reference_spacing_h": 1.0,
                        "intersection_exclusion_epsilon": 0.0}
            for j, arm in enumerate(arrays["arms"].tolist()):
                record = records[case, arm]
                labels = arrays[prefix + f"a{j}_labels"]
                assert digest_array(points) == record["input_sha256"]
                assert digest_array(labels) == record["prediction_sha256"]
                recomputed = score(truth, labels, metadata)
                for key in ("ari", "nmi", "macro_matched_iou", "macro_best_iou",
                            "pair_merge_false_positive_rate", "pair_split_false_negative_rate",
                            "near_crossing_matched_accuracy", "near_crossing_ari"):
                    a, b = recomputed[key], record[key]
                    if a is None or b is None:
                        assert a is b, (case, arm, key)
                    else:
                        assert abs(a-b) <= 1e-12, (case, arm, key, a, b)
                checked += 1
    print(json.dumps({"verified_predictions": checked, "verified_inputs": 80,
                      "all_hashes_and_scores_match": True}))


if __name__ == "__main__":
    main()
