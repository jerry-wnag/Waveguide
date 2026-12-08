"""Check file digests and headline statistics in the paper evidence archive."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd


def table(data, file):
    return pd.read_csv(data / file)


def check_evidence(data):
    scores = table(data, "synthetic_wg.csv").query("phase == 'validation'")
    assert len(scores) == 6 and round(scores.ari.mean(), 4) == .9994
    assert round(scores.line_iou.mean(), 4) == .9893
    contact = table(data, "cad_assembly.csv").query("pose == 'contact'")
    assert len(contact) == 24
    share = contact.groupby("method").share_main_label.sum()
    assert share["Waveguide"] == 0 and share["HDBSCAN"] == 12
    failure = table(data, "cad_failure_replay.csv")
    assert list(failure.body_recall.mul(100).round(2)) == [0, 99.11, 0, 99.08]
    assert list(failure.chord_rejected) == [3, 0, 5, 3]
    abc = table(data, "abc_sampling.csv").query("method == 'Waveguide V1'")
    assert abc.n_parts.eq(60).all()
    assert round(abc.set_index("sampler").loc["grid", "recall_d3"] * 100, 2) == 39.62
    compared = table(data, "abc_benchmark_per_case.csv")
    assert compared.suite.eq("abc").all() and "Waveguide + coverage" not in compared.method.values
    part_counts = compared.groupby(["sampler", "method"]).id.nunique()
    assert part_counts.eq(60).all()
    grid = table(data, "abc_benchmark.csv").query("sampler == 'grid'").set_index("method")
    wide = ["PCA spectral wide", "TWO-NN spectral wide", "Tensor Voting spectral wide",
            "PCA tangent graph + HDBSCAN"]
    assert list(grid.loc[wide, "instance_ari"].round(4)) == [.0333, .0312, .0433, .0053]
    assert round(grid.loc["Waveguide V1", "false_3d_boundary_rate"] * 100, 2) == 17.80
    assert round(grid.loc["Waveguide V1", "cpu_seconds"], 3) == 6.321
    obs = table(data, "operator_ablation.csv")
    assert len(obs) == 60 and obs[["ari", "dimension_f1", "line_iou"]].notna().all().all()
    early = table(data, "extension_early.csv")
    assert early.coordinate_sha256.nunique() == 24 and set(early.ambient) == {20, 50}
    values = early.groupby(["rank", "method"]).foreground_ari.mean().round(3)
    assert list(values.loc[:, "Waveguide-HD"]) == [.681, .251]
    assert list(values.loc[:, "Waveguide + continuation"]) == [.791, .570]
    assert list(values.loc[:, "Local charts + continuation"]) == [.425, .570]
    regression_hashes = set()
    for subset, count in (("controls", 54), ("contacts", 24), ("mixed", 6)):
        replay = table(data, f"extension_{subset}.csv")
        base = replay.query("method == 'Waveguide-HD'")
        plugin = replay.query("method == 'Waveguide + continuation'")
        hashes = set(plugin.coordinate_sha256)
        assert len(base) == len(plugin) == len(hashes) == count
        assert hashes == set(base.coordinate_sha256) and regression_hashes.isdisjoint(hashes)
        assert plugin.ari_against_frozen_labels.eq(1).all()
        assert plugin.same_dimensions_as_frozen.eq(True).all()
        regression_hashes.update(hashes)
    assert len(regression_hashes) == 84 and regression_hashes.isdisjoint(early.coordinate_sha256)
    scale = table(data, "index_timing.csv").query("family == 'replicas' and method == 'v1_indexed'")
    times = scale.groupby("n").seconds.median()
    assert list(times.loc[[50000, 100000]].round(3)) == [7.003, 14.121]
    proxy = table(data, "coarse_proxy.csv").query(
        "points == 100000 and (method == 'v1' or (method == 'proxy' and pitch == 1.75))"
    )
    median = proxy.groupby(["group", "method"]).seconds.median().unstack().round(2)
    assert list(median.loc["density", ["v1", "proxy"]]) == [11.10, .83]
    assert list(median.loc["replicas", ["v1", "proxy"]]) == [13.23, 13.27]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="Extracted source/data directory")
    args = parser.parse_args()
    data = args.evidence
    provenance = json.loads((data / "provenance.json").read_text())
    for name, record in provenance.items():
        path = data / name
        if sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Evidence digest differs for {path}")
    check_evidence(data)
    print(f"Verified {len(provenance)} evidence files and the paper's headline statistics.")


if __name__ == "__main__":
    main()
