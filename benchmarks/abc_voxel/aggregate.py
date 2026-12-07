"""Summarize exact 60-part pairings and verify their point-level inputs and outputs."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


SAMPLERS = ("uniform", "grid", "jitter")
STAGES = ("v1", "radius", "interior")
LABEL = {"uniform": "Independent uniform", "grid": "Voxel centers", "jitter": "Jittered voxel centers"}


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metric(rows, key):
    return np.array([float(row[key]) if row.get(key) not in (None, "") else np.nan for row in rows])


def bootstrap(values, median=False):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0}
    rng = np.random.default_rng(870037)
    aggregate = np.median if median else np.mean
    samples = rng.choice(values, (12_000, len(values)), replace=True)
    lo, hi = np.quantile(aggregate(samples, axis=1), [.025, .975])
    return dict(n=len(values), estimate=float(aggregate(values)), ci_low=float(lo), ci_high=float(hi))


def summarize(groups):
    summary = []
    for stage in STAGES:
        for sampler in SAMPLERS:
            rows = groups[stage, sampler]
            recall = metric(rows, "volume_recall")
            cpu = metric(rows, "cpu_seconds")
            cpu = cpu[np.isfinite(cpu)]
            summary.append(dict(stage=stage, sampler=sampler, parts=len(rows),
                volume_recall=float(recall.mean()), volume_recall_median=float(np.median(recall)),
                parts_volume_any=int((recall > 0).sum()), parts_volume_ge90=int((recall >= .9).sum()),
                parts_volume_channels_gt0=int((metric(rows, "volume_channels") > 0).sum()),
                correct_body_points=int(metric(rows, "body_correct").sum()),
                total_body_points=1280 * len(rows),
                volume_largest_cluster=float(metric(rows, "largest_body_cluster_fraction").mean()),
                volume_largest_3d_cluster=float(metric(rows, "largest_predicted_3d_body_fraction").mean()),
                parts_no_chord_candidate=int((metric(rows, "chord_checks") == 0).sum()),
                parts_any_rejection=int((metric(rows, "chord_rejected") > 0).sum()),
                parts_any_recheck=int((metric(rows, "intermediate_checks") > 0).sum()),
                parts_any_recheck_pass=int((metric(rows, "intermediate_passes") > 0).sum()),
                mid_successes=int(metric(rows, "intermediate_passes").sum()),
                directly_fitted=len(cpu), cpu_seconds_median=float(np.median(cpu)) if len(cpu) else None,
                nn_p10_over_nominal=float(metric(rows, "nn_p10_over_nominal").mean()),
                nn_p90_over_nominal=float(metric(rows, "nn_p90_over_nominal").mean())))
            if stage != "interior":
                summary[-1].update(instance_ari=float(metric(rows, "instance_ari").mean()),
                    macro_f1=float(metric(rows, "dimension_macro_f1").mean()),
                    boundary_only_ari=float(metric(rows, "boundary_only_ari").mean()),
                    edge_iou=float(metric(rows, "iou_d1").mean()), face_iou=float(metric(rows, "iou_d2").mean()),
                    body_iou=float(metric(rows, "iou_d3").mean()),
                    median_clusters=float(np.median(metric(rows, "predicted_clusters"))),
                    median_seeds=float(np.median(metric(rows, "seeds"))),
                    same_entity_split_rate=float(metric(rows, "same_entity_split_rate").mean()),
                    false_3d_boundary=int(metric(rows, "false_3d_boundary").sum()),
                    false_3d_edge=int(metric(rows, "false_3d_edge").sum()),
                    false_3d_face=int(metric(rows, "false_3d_face").sum()))
    return summary


def paired(groups):
    comparisons = []
    for stage in ("v1", "interior"):
        for sampler in ("grid", "jitter"):
            comparisons.append(((stage, "uniform"), (stage, sampler)))
    comparisons.append((("v1", "grid"), ("v1", "jitter")))
    comparisons += [(("v1", sampler), ("radius", sampler)) for sampler in SAMPLERS]
    results = []
    for base, new in comparisons:
        a, b = (groups[k] for k in (base, new))
        assert [r["id"] for r in a] == [r["id"] for r in b]
        for key in ("volume_recall", "instance_ari", "dimension_macro_f1", "boundary_only_ari",
                    "iou_d3", "false_3d_boundary", "cpu_seconds"):
            p, q = metric(a, key), metric(b, key)
            keep = np.isfinite(p) & np.isfinite(q)
            if not keep.any():
                continue
            delta = (p[keep] / q[keep]) if key == "cpu_seconds" else (q[keep] - p[keep])
            results.append(dict(base_stage=base[0], base_sampler=base[1], new_stage=new[0], new_sampler=new[1],
                                metric="paired_cpu_speedup" if key == "cpu_seconds" else key,
                                higher=int((q[keep] > p[keep]).sum()), lower=int((q[keep] < p[keep]).sum()),
                                equal=int((q[keep] == p[keep]).sum()),
                                **bootstrap(delta, median=key == "cpu_seconds")))
    return results


def verify(source, root, parts):
    sampling = json.loads((root / "sampling.json").read_text())
    assert len(sampling) == 60 and all(r["status"] == "ok" for r in sampling)
    for model in parts:
        model_id, n = model["id"], model["n"]
        with np.load(source / "cohort" / "clouds" / f"{model_id}.npz", allow_pickle=False) as prior:
            volume = prior["true_dimension"] == 3
            original = prior["points"]
        assert volume.sum() == 1280 and len(original) == n
        with np.load(root / "volumes" / f"{model_id}.npz", allow_pickle=False) as cloud:
            for sampler in ("grid", "jitter"):
                x = original.copy()
                x[volume] = cloud[sampler]
                assert np.array_equal(x[~volume], original[~volume])
                assert x.shape == (n, 3) and np.isfinite(x).all() and len(np.unique(x, axis=0)) == n
        for stage in STAGES:
            expect = 1280 if stage == "interior" else n
            with np.load(root / stage / f"{model_id}.npz", allow_pickle=False) as pred:
                assert len(pred.files) == 6
                for sampler in SAMPLERS:
                    assert pred[f"{sampler}_dimensions"].shape == (expect,)
                    labels = pred[f"{sampler}_labels"]
                    assert labels.shape == (expect,) and (labels >= 0).all()
    return sampling


def create_plot(root, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(12.0, 7.8), constrained_layout=True)
    titles = (("volume_recall", "A  Solid-interior recall", "3D recall"),
              ("instance_ari", "B  Mixed CAD instance recovery", "Adjusted Rand index"),
              ("cpu_seconds", "C  Frozen V1 runtime", "Fit CPU time (s)"))
    color = "#176177"
    for ax, (key, title, unit) in zip(axs.flat, titles):
        values = np.column_stack([metric(groups["v1", s], key) for s in SAMPLERS])
        ax.plot(np.arange(3), values.T, alpha=.13, color=color, lw=.65)
        ax.scatter(np.broadcast_to(np.arange(3), values.shape), values, color=color, alpha=.40, s=9, zorder=3)
        center = np.median(values, axis=0) if key == "cpu_seconds" else np.mean(values, axis=0)
        ax.plot(np.arange(3), center, marker="o", color="black", lw=1.7, zorder=4)
        ax.set_xticks(range(3), ["Uniform", "Voxel", "Jittered voxel"])
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(unit)
        ax.set_xlim(-.22, 2.22)
        if key == "volume_recall":
            ax.set_ylim(-.04, 1.04)
        if key == "cpu_seconds":
            ax.set_yscale("log")
    ax = axs[1, 1]
    values = np.column_stack([metric(groups["radius", s], "volume_recall") - metric(groups["v1", s], "volume_recall")
                             for s in SAMPLERS])
    ax.axhline(0., color="black", lw=1.)
    ax.scatter(np.broadcast_to(np.arange(3), values.shape), values, color=color, alpha=.28, s=11)
    ax.plot(range(3), values.mean(axis=0), color="black", marker="o", lw=0, zorder=3)
    ax.set_xticks(range(3), ["Uniform", "Voxel", "Jittered voxel"])
    ax.set_title("D  Effect of the 5.775h shell", loc="left", fontweight="bold")
    ax.set_ylabel("Change in 3D recall")
    ax.set_xlim(-.22, 2.22)
    for ax in axs.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.24)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Same 60 ABC parts and 1,280 interior points per part", fontsize=15, fontweight="bold")
    fig.savefig(root / "ABC_Waveguide_Voxel_Pairs.png", dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    opts = parser.parse_args()
    source, root = opts.source, opts.root
    parts = json.loads((source / "cohort" / "selected.json").read_text())
    rows = [r for stage in STAGES for r in read(root / f"{stage}_per_part.csv")]
    ids = [r["id"] for r in parts]
    assert len(rows) == 540 and len(ids) == len(set(ids)) == 60
    assert set(Counter((r["stage"], r["sampler"], r["id"]) for r in rows).values()) == {1}
    index = {(r["stage"], r["sampler"], r["id"]): r for r in rows}
    groups = {(stage, sampler): [index[stage, sampler, model] for model in ids]
              for stage in STAGES for sampler in SAMPLERS}
    sampling = verify(source, root, parts)
    summary = summarize(groups)
    comparisons = paired(groups)
    write(root / "per_part.csv", rows)
    write(root / "summary.csv", summary)
    write(root / "paired.csv", comparisons)
    diagnostic = dict(parts=len(parts), points_mixed=sum(r["n"] for r in parts),
                      lower_dim_points=sum(r["n"] - 1280 for r in parts),
                      grid_pool_min=min(r["grid_pool"] for r in sampling),
                      grid_pool_max=max(r["grid_pool"] for r in sampling),
                      median_grid_pool=float(np.median([r["grid_pool"] for r in sampling])),
                      jitter_fallback_points=sum(r["jitter_retained_center"] for r in sampling),
                      clipped_axes=[r["id"] for r in sampling if r["single_layer_bbox_axes"]],
                      exact_brep_fallbacks=[r["id"] for r in sampling if not r["closed_mesh"]],
                      historical_uniform_pointwise_matches=sum(
                          r.get("historical_labels_equal") == "True" and
                          r.get("historical_dimensions_equal") == "True" for r in groups["v1", "uniform"]),
                      strata=[], radius_changes=[])
    for stage in STAGES:
        for sampler in SAMPLERS:
            for split, test in (("depth_p90_lt_one_pitch", lambda p: p < 1), ("depth_p90_ge_one_pitch", lambda p: p >= 1)):
                eligible = [r for r in groups[stage, sampler] if test(float(r["depth_p90_over_nominal"]))]
                diagnostic["strata"].append(dict(stage=stage, sampler=sampler, geometry_group=split,
                    parts=len(eligible), any_volume=sum(float(r["volume_recall"]) > 0. for r in eligible),
                    volume_recall=float(metric(eligible, "volume_recall").mean()),
                    zero_chord_candidate=sum(int(r["chord_checks"]) == 0 for r in eligible)))
    for sampler in SAMPLERS:
        old, new = (groups[stage, sampler] for stage in ("v1", "radius"))
        a, b = (metric(c, "volume_recall") for c in (old, new))
        diagnostic["radius_changes"].append(dict(sampler=sampler, failed_before=int((a == 0).sum()),
            failed_no_original_chord_candidate=int(((a == 0) & (metric(old, "chord_checks") == 0)).sum()),
            exact_shortcuts=sum(r["execution"] == "unreachable_recheck" for r in new),
            no_trigger_checked_by_fit=int(sum(a["chord_rejected"] == "0" and b["execution"] == "fitted"
                                             for a, b in zip(old, new))),
            recovered_after_radius=int(((a == 0) & (b > 0)).sum()),
            stronger_after_radius=int((b > a).sum()), worse_after_radius=int((b < a).sum()),
            recheck_pass_ids=[r["id"] for r in new if int(r["intermediate_passes"]) > 0]))
    diagnostic["mean_nn_tenth_to_ninetieth_ratio"] = {
        sampler: float(np.mean(metric(groups["v1", sampler], "nn_p10_over_nominal") /
                               metric(groups["v1", sampler], "nn_p90_over_nominal"))) for sampler in SAMPLERS}
    (root / "diagnostics.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
    create_plot(root, groups)


if __name__ == "__main__":
    main()
